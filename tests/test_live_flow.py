"""The live view sends no faster than the viewer's link carries.

Over a slow link (Tailscale relayed abroad, ~1 Mbit/s) the 12 fps picture
piled up in socket buffers and ran minutes behind. A page that acknowledges
its frames (``?flow=1``) now has at most two big frames in flight, and gets a
lighter picture while most frames would be skipped.
"""

from __future__ import annotations

import json
import struct
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import storeguard.dashboard.app as dashboard_app
import storeguard.dashboard.live_flow as live_flow
from storeguard.dashboard.app import create_app
from storeguard.dashboard.live_flow import (
    BIG_IN_FLIGHT,
    LIGHT_WIDTH,
    PROBE_MIN_SEC,
    TILE_ROOM_MIN,
    LinkPacer,
    lighter_jpeg,
)
from storeguard.dashboard.pipeline import SessionStats

_RNG = np.random.default_rng(0)
_PICTURE = cv2.imencode(
    ".jpg", _RNG.integers(0, 255, (540, 960, 3), dtype=np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 85]
)[1].tobytes()


# ---------- LinkPacer ----------


def test_two_big_frames_in_flight_then_wait_for_an_ack() -> None:
    p = LinkPacer()
    for _ in range(BIG_IN_FLIGHT):
        assert p.big_room()
        p.on_send(100_000, big=True)
    assert not p.big_room()
    p.on_ack(1)
    assert p.big_room() and p.inflight_bytes == 100_000


def test_tiles_only_fit_into_a_quiet_link() -> None:
    p = LinkPacer()
    assert p.tile_room(10**9)  # nothing in flight: always
    p.on_send(120_000, big=True)
    assert p.tile_room(0) and not p.tile_room(20_000)  # 120 KB + 20 KB > one big frame
    p.on_ack(1)
    p.on_send(20_000, big=False)  # room: one big frame's worth (120 KB)
    assert p.tile_room(100_000) and not p.tile_room(100_001)
    q = LinkPacer()  # no big frame yet: TILE_ROOM_MIN
    q.on_send(20_000, big=False)
    assert q.tile_room(TILE_ROOM_MIN - 20_000) and not q.tile_room(TILE_ROOM_MIN)


_CAMERA = {"seq": 0}


def _period(p: LinkPacer, now: float, produced: int, delivered: int) -> None:
    """One evaluation period: the camera makes ``produced`` frames, ``delivered`` go out."""
    for _ in range(produced):
        _CAMERA["seq"] += 1
        p.frame_ready("a", _CAMERA["seq"])
    for _ in range(delivered):
        p.delivered()
    p.tick(now)


def test_most_frames_skipped_switches_to_the_light_picture() -> None:
    p = LinkPacer()
    p.tick(0.0)
    _period(p, 3.0, produced=36, delivered=30)  # 83%: the link keeps up
    assert not p.light
    _period(p, 6.0, produced=36, delivered=9)  # 25%: it doesn't
    assert p.light


def test_the_full_picture_is_tried_again_and_backs_off_when_it_fails() -> None:
    p = LinkPacer()
    p.tick(0.0)
    _period(p, 3.0, produced=36, delivered=9)
    assert p.light
    t = 3.0
    while p.light:  # light picture, every frame delivered
        t += 3.0
        _period(p, t, produced=36, delivered=36)
    assert t - 3.0 >= PROBE_MIN_SEC  # waited before trying
    probe_at = t
    _period(p, t + 3.0, produced=36, delivered=10)  # the full picture didn't fit
    assert p.light
    while p.light:
        t += 3.0
        _period(p, t, produced=36, delivered=36)
    assert t - (probe_at + 3.0) >= 2 * PROBE_MIN_SEC  # waited twice as long this time


def test_a_slow_camera_says_nothing_about_the_link() -> None:
    p = LinkPacer()
    p.tick(0.0)
    _period(p, 3.0, produced=2, delivered=0)
    assert not p.light


def test_lighter_jpeg_is_smaller_and_narrower() -> None:
    light = lighter_jpeg(_PICTURE, LIGHT_WIDTH)
    assert len(light) < len(_PICTURE) / 2
    assert cv2.imdecode(np.frombuffer(light, np.uint8), cv2.IMREAD_COLOR).shape[1] == LIGHT_WIDTH
    assert lighter_jpeg(b"not a jpeg", LIGHT_WIDTH) == b"not a jpeg"


# ---------- the WebSocket ----------


class _Camera:
    """Stand-in for DetectionSession: a real 960 px JPEG, 12 new frames a second."""

    def __init__(self, session_id, source, filename, detector, **kwargs) -> None:
        self.id = session_id
        self.context = kwargs.get("context")
        self.filename = filename
        self.kind = kwargs.get("kind", "")
        self.camera_id = kwargs.get("camera_id")
        self._t0 = time.monotonic()

    @property
    def stats(self) -> SessionStats:
        return SessionStats(filename=self.filename, running=True)

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def signal_stop(self) -> None:
        pass

    def peek_meta(self, after_seq: int):
        seq = 1 + int((time.monotonic() - self._t0) * 12)
        if seq <= after_seq:
            return None
        return _PICTURE, {"people": [], "counts": {"all": 0}}, seq


@pytest.fixture()
def client(monkeypatch, tmp_path) -> TestClient:
    monkeypatch.setattr(dashboard_app, "DetectionSession", _Camera)
    app = create_app(upload_dir=tmp_path / "uploads", data_dir=tmp_path / "data")
    with TestClient(app) as test_client:
        yield test_client


def _two_cameras(client: TestClient) -> tuple[str, str]:
    body = client.post(
        "/api/session/cameras", json={"urls": ["rtsp://a.local/1", "rtsp://b.local/1"]}
    ).json()
    return body["sessions"][0]["id"], body["sessions"][1]["id"]


def _queued(ws) -> int:
    """Messages the server sent that the page hasn't read yet."""
    return ws._send_rx.statistics().current_buffer_used  # noqa: SLF001


def _drain(ws) -> list[tuple[str, dict, bytes]]:
    """Every frame waiting for the page: (session id, metadata, JPEG)."""
    out = []
    while _queued(ws):
        message = ws.receive().get("bytes")
        if message is not None:
            (meta_len,) = struct.unpack(">I", message[12:16])
            meta = json.loads(message[16 : 16 + meta_len])
            out.append((message[:12].decode("ascii"), meta, message[16 + meta_len :]))
    return out


def test_a_page_that_never_acknowledges_gets_two_big_frames_not_a_backlog(client) -> None:
    a, b = _two_cameras(client)
    with client.websocket_connect("/api/ws/frames?mode=meta&flow=1") as ws:
        ws.send_text(json.dumps({"focus": a}))
        time.sleep(1.5)  # ~18 frames of camera a
        got = _drain(ws)
        assert len([m for m in got if m[0] == a]) <= BIG_IN_FLIGHT
        # Acknowledged: the next frames come, again no more than two ahead.
        ws.send_text(json.dumps({"ack": len(got)}))
        time.sleep(0.5)
        more = _drain(ws)
        assert 1 <= len([m for m in more if m[0] == a]) <= BIG_IN_FLIGHT


def test_an_older_page_without_acks_is_sent_everything_as_before(client) -> None:
    a, b = _two_cameras(client)
    with client.websocket_connect("/api/ws/frames?mode=meta") as ws:
        ws.send_text(json.dumps({"focus": a}))
        time.sleep(1.0)
        assert len([m for m in _drain(ws) if m[0] == a]) >= 8


def test_a_slow_link_gets_the_light_picture_and_later_the_full_one(client, monkeypatch) -> None:
    monkeypatch.setattr(live_flow, "EVAL_SEC", 0.5)
    monkeypatch.setattr(live_flow, "PROBE_MIN_SEC", 1.0)
    a, b = _two_cameras(client)
    with client.websocket_connect("/api/ws/frames?mode=meta&flow=1") as ws:
        ws.send_text(json.dumps({"focus": a}))
        received = 0

        def read_for(seconds: float, ack_every: float) -> list[tuple[str, dict, bytes]]:
            nonlocal received
            got, last_ack = [], 0.0
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                for m in _drain(ws):
                    got.append(m)
                    received += 1
                if time.monotonic() - last_ack >= ack_every:
                    ws.send_text(json.dumps({"ack": received}))
                    last_ack = time.monotonic()
                time.sleep(0.01)
            return got

        # A link that takes ~0.6 s per acknowledgement: ~3 of 12 frames a second.
        slow = [m for m in read_for(3.0, ack_every=0.6) if m[0] == a]
        light = [m for m in slow if m[1].get("light")]
        assert light, "the light picture never came"
        width = cv2.imdecode(np.frombuffer(light[-1][2], np.uint8), cv2.IMREAD_COLOR).shape[1]
        assert width == LIGHT_WIDTH

        # The link recovers: every frame acknowledged at once.
        fast = [m for m in read_for(3.0, ack_every=0.0) if m[0] == a]
        assert not fast[-1][1].get("light")
        assert fast[-1][2] == _PICTURE
