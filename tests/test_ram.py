"""RAM per camera: few decoder threads, no extra full-size frame per live camera."""

from __future__ import annotations

import time

import cv2
import numpy as np

import storeguard.dashboard.pipeline as pipeline
import storeguard.stream as stream
from storeguard.config import DetectorCfg
from storeguard.dashboard.pipeline import DetectionSession


def test_decoders_use_two_threads_not_one_per_core(monkeypatch) -> None:
    """FFmpeg's default (one thread per core) cost ~400 MB per 4 MP camera on 28 cores."""
    monkeypatch.delenv("STOREGUARD_DECODER_THREADS", raising=False)
    params = stream._timeout_params()
    assert params[params.index(cv2.CAP_PROP_N_THREADS) + 1] == 2

    monkeypatch.setenv("STOREGUARD_DECODER_THREADS", "4")
    params = stream._timeout_params()
    assert params[params.index(cv2.CAP_PROP_N_THREADS) + 1] == 4
    monkeypatch.setenv("STOREGUARD_DECODER_THREADS", "lots")
    assert stream.decoder_threads() == 2


class _LiveStream:
    """A live camera whose reader thread holds the newest full-size frame."""

    def __init__(self, source, *a, **k) -> None:
        self.latest_frame = None

    is_file = property(lambda self: False)
    fps = property(lambda self: 25.0)
    problem = ""

    def read(self):
        time.sleep(0.01)
        frame = np.full((1440, 2560, 3), 120, np.uint8)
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


def test_live_camera_keeps_no_second_full_size_frame(monkeypatch) -> None:
    monkeypatch.setattr(pipeline, "VideoStream", _LiveStream)
    monkeypatch.setattr(pipeline, "PersonTracker", _Tracker)
    session = DetectionSession("cam1", "rtsp://cam.local/1", "Aisle", DetectorCfg(), loop=False)
    session.start()
    try:
        for _ in range(100):
            if session.stats.frame >= 5:
                break
            time.sleep(0.02)
        assert session._last_raw is None  # the reader holds the newest frame already
        snap = session.snapshot()  # still a full-size picture, taken from the reader
        assert cv2.imdecode(np.frombuffer(snap, np.uint8), cv2.IMREAD_COLOR).shape == (1440, 2560, 3)
    finally:
        session.stop()
    assert session._stream is None  # nothing kept once the camera stops
