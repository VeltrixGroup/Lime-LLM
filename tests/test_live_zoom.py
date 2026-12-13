"""Zooming into a camera in the cabinet sends that camera at its own resolution.

The live picture is 960 px wide: zoomed in 3x it would be a blur of big
pixels, while the store's 4 MP cameras have 2560 px. While the viewer is
zoomed in ({"focus": id, "hires": true}) the focused camera comes at full
resolution; every other camera, and the same camera unzoomed, as before.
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
import storeguard.dashboard.pipeline as pipeline
from storeguard.config import DetectorCfg
from storeguard.dashboard.app import create_app
from storeguard.dashboard.pipeline import DetectionSession, SessionStats


class _LiveSession:
    """Stand-in for DetectionSession: a new analysed frame every time it is asked."""

    def __init__(self, session_id, source, filename, detector, **kwargs) -> None:
        self.id = session_id
        self.context = kwargs.get("context")
        self.filename = filename
        self.kind = kwargs.get("kind", "")
        self.camera_id = kwargs.get("camera_id")
        self._seq = 0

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
        self._seq += 1
        return b"\xff\xd8preview", {"people": [], "counts": {"all": 0}}, self._seq

    def full_jpeg(self) -> bytes:
        return b"\xff\xd8full-" + self.id.encode("ascii")


@pytest.fixture()
def client(monkeypatch, tmp_path) -> TestClient:
    monkeypatch.setattr(dashboard_app, "DetectionSession", _LiveSession)
    app = create_app(upload_dir=tmp_path / "uploads", data_dir=tmp_path / "data")
    with TestClient(app) as test_client:
        yield test_client


def _two_cameras(client: TestClient) -> tuple[str, str]:
    body = client.post(
        "/api/session/cameras", json={"urls": ["rtsp://a.local/1", "rtsp://b.local/1"]}
    ).json()
    return body["sessions"][0]["id"], body["sessions"][1]["id"]


def _pictures(ws, seconds: float) -> dict[str, set[bytes]]:
    """The distinct pictures received per session id over ``seconds``."""
    seen: dict[str, set[bytes]] = {}
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        message = ws.receive_bytes()
        sid = message[:12].decode("ascii")
        (meta_len,) = struct.unpack(">I", message[12:16])
        seen.setdefault(sid, set()).add(message[16 + meta_len :])
    return seen


def test_the_zoomed_camera_comes_at_full_resolution(client) -> None:
    a, b = _two_cameras(client)
    with client.websocket_connect("/api/ws/frames?mode=meta") as ws:
        ws.send_text(json.dumps({"focus": a, "hires": True}))
        _pictures(ws, 0.3)  # let the message arrive
        seen = _pictures(ws, 1.0)
        assert seen[a] == {b"\xff\xd8full-" + a.encode()}
        assert seen[b] == {b"\xff\xd8preview"}  # a tile: unchanged

        # zoomed back out: the normal live picture again
        ws.send_text(json.dumps({"focus": a, "hires": False}))
        _pictures(ws, 0.3)
        assert _pictures(ws, 1.0)[a] == {b"\xff\xd8preview"}


def test_hires_only_with_a_focus_and_only_when_asked(client) -> None:
    a, b = _two_cameras(client)
    with client.websocket_connect("/api/ws/frames?mode=meta") as ws:
        ws.send_text(json.dumps({"focus": a}))  # an older page: no "hires"
        _pictures(ws, 0.3)
        assert _pictures(ws, 1.0)[a] == {b"\xff\xd8preview"}
        ws.send_text(json.dumps({"focus": None, "hires": True}))  # nothing shown large
        _pictures(ws, 0.3)
        seen = _pictures(ws, 1.5)
        assert seen[a] == seen[b] == {b"\xff\xd8preview"}
        ws.send_text(json.dumps({"focus": a, "hires": "yes"}))  # junk is not a yes
        _pictures(ws, 0.3)
        assert _pictures(ws, 1.0)[a] == {b"\xff\xd8preview"}


class _Stream:
    """A live camera whose reader thread holds the newest full-size frame."""

    size = (1440, 2560)

    def __init__(self, source, *a, **k) -> None:
        self.latest_frame = None

    is_file = property(lambda self: False)
    fps = property(lambda self: 25.0)
    problem = ""

    def read(self):
        time.sleep(0.01)
        frame = np.full((*self.size, 3), 120, np.uint8)
        self.latest_frame = frame
        return frame

    def release(self) -> None:
        pass


class _Tracker:
    def __init__(self, cfg) -> None:
        pass

    def reset(self) -> None:
        pass

    def update(self, frame):
        return []


@pytest.mark.parametrize(("size", "expected"), [
    ((1440, 2560), (1440, 2560)),  # a 4 MP camera: its own resolution
    ((2160, 3840), (1440, 2560)),  # 8 MP: scaled down to 2560 px
])
def test_full_jpeg_is_the_cameras_own_picture(monkeypatch, size, expected) -> None:
    monkeypatch.setattr(_Stream, "size", size)
    monkeypatch.setattr(pipeline, "VideoStream", _Stream)
    monkeypatch.setattr(pipeline, "PersonTracker", _Tracker)
    session = DetectionSession("cam1", "rtsp://cam.local/1", "Aisle", DetectorCfg(), loop=False)
    assert session.full_jpeg() is None  # not started: nothing to show
    session.meta_viewers = 1  # the cabinet is watching: live pictures are made
    session.start()
    try:
        for _ in range(100):
            if session.stats.frame >= 3 and session.peek_meta(0):
                break
            time.sleep(0.02)
        full = session.full_jpeg()
        assert cv2.imdecode(np.frombuffer(full, np.uint8), cv2.IMREAD_COLOR).shape == (*expected, 3)
        # the normal live picture stays 960 px wide
        jpeg, _meta, _seq = session.peek_meta(0)
        assert cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR).shape[1] == 960
    finally:
        session.stop()
