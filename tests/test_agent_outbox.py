"""The edge agent keeps incidents while the cloud is unreachable, and sends them later."""

from __future__ import annotations

import numpy as np

from storeguard.edge_agent import CloudAlertSink
from storeguard.types import Event


class _Cloud:
    def __init__(self) -> None:
        self.up = False
        self.events: list[dict] = []
        self.clips: list[tuple[str, bytes]] = []
        self.clip_fails = False

    def send_event(self, kind, **kw):
        if not self.up:
            raise ConnectionError("no internet")
        self.events.append({"kind": kind, **kw})
        return {"id": f"ev{len(self.events)}"}

    def upload_clip(self, event_id, path):
        if not self.up or self.clip_fails:
            raise ConnectionError("no internet")
        self.clips.append((event_id, path.read_bytes()[:4]))


def _event(ts: float, person: str = "1") -> Event:
    return Event(kind="exit_no_pay", camera="Door", message="m", ts=ts, track_id=1,
                 score=1.0, extra={"person_id": person})


def _frames():
    return [np.zeros((48, 64, 3), np.uint8) for _ in range(5)]


def test_events_survive_an_outage_and_go_out_in_order(tmp_path) -> None:
    cloud = _Cloud()
    sink = CloudAlertSink(cloud, {"Door": "cam-1"}, clip_dir=str(tmp_path / "clips"),
                          outbox_dir=tmp_path / "outbox", start_retry=False)
    sink.handle(_event(1000.0, "1"), _frames(), fps=10)
    sink.handle(_event(1100.0, "2"), _frames(), fps=10)
    assert cloud.events == [] and sink.pending() == 2

    assert sink.retry_pending() == 0  # still offline: nothing lost
    assert sink.pending() == 2

    cloud.up = True
    assert sink.retry_pending() == 2
    assert [e["person_id"] for e in cloud.events] == ["1", "2"]  # oldest first
    assert [eid for eid, _ in cloud.clips] == ["ev1", "ev2"]
    assert sink.pending() == 0


def test_a_failed_clip_upload_keeps_the_clip_and_does_not_resend_the_event(tmp_path) -> None:
    cloud = _Cloud()
    cloud.up, cloud.clip_fails = True, True
    sink = CloudAlertSink(cloud, {}, clip_dir=str(tmp_path / "clips"),
                          outbox_dir=tmp_path / "outbox", start_retry=False)
    sink.handle(_event(2000.0), _frames(), fps=10)
    assert len(cloud.events) == 1 and sink.pending() == 1  # event sent, clip kept

    cloud.clip_fails = False
    assert sink.retry_pending() == 1
    assert len(cloud.events) == 1  # not sent twice
    assert [eid for eid, _ in cloud.clips] == ["ev1"]
