"""``storeguard run`` / the edge agent crashed on start (``Path`` not imported)."""

from __future__ import annotations

import queue
import threading

import storeguard.runner as runner
from storeguard.config import AppCfg, CameraCfg


class _Stream:
    def __init__(self, source, *a, **k) -> None:
        self.source = source

    is_file = property(lambda self: True)
    fps = property(lambda self: 25.0)

    def read(self):
        return None  # end of file straight away

    def release(self) -> None:
        pass


class _Tracker:
    def __init__(self, cfg) -> None:
        pass

    def appearance_encoder(self):
        return None


def test_a_camera_worker_starts_and_ends_cleanly(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(runner, "VideoStream", _Stream)
    monkeypatch.setattr(runner, "PersonTracker", _Tracker)
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"x")
    app = AppCfg(cameras=[CameraCfg(name="c", source=str(video))])
    runner._camera_worker(app.cameras[0], app, queue.Queue(), threading.Event(), None)
