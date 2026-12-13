"""The detector keeps the GPU fed with 15 cameras.

On a store PC the detector was "busy" 79% and resting 19% of the time while
the graphics card worked 31%: the model waited for the camera threads'
Python code, and rested for a share of that waiting too. Now the model runs
in a process of its own on an NVIDIA GPU, frames are shrunk on the cameras'
own threads, and the rest only counts the model's own time.
"""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from storeguard import detector
from storeguard.detector import _DetectionEngine, _fit, _MicroBatcher, _wants_own_process


def test_frames_are_shrunk_to_the_model_size_like_ultralytics_does() -> None:
    frame = np.zeros((1440, 2560, 3), np.uint8)
    small, sx, sy = _fit(frame, 640)
    assert small.shape == (360, 640, 3) and (sx, sy) == (4.0, 4.0)
    portrait, sx, sy = _fit(np.zeros((2592, 1944, 3), np.uint8), 640)
    assert portrait.shape == (640, 480, 3) and sx == pytest.approx(4.05) and sy == pytest.approx(4.05)
    sub = np.zeros((360, 640, 3), np.uint8)  # a sub-stream is already small enough
    assert _fit(sub, 640)[0] is sub


def test_boxes_come_back_in_the_full_frame(monkeypatch) -> None:
    seen = []

    class _Batcher:
        def submit(self, item):
            seen.append(item[0].shape)
            return np.array([[64, 36, 128, 72, 0.9, 0]], np.float32)

    eng = object.__new__(_DetectionEngine)
    eng.imgsz, eng._batcher, eng._worker = 640, _Batcher(), None
    out = eng.detect(np.zeros((1440, 2560, 3), np.uint8), (0,), 0.5)
    assert seen == [(360, 640, 3)]
    assert out[0, :4].tolist() == [256, 144, 512, 288] and out[0, 4] == pytest.approx(0.9)


def test_rest_counts_only_the_models_own_time() -> None:
    """A batch of 40 ms where the model took 4: rest 1 ms, not 10."""
    def slow(items):
        time.sleep(0.04)
        return items

    batcher = _MicroBatcher(slow, name="t", max_batch=16, rest_share=0.25, work_sec=lambda: 0.004)
    gate = threading.Barrier(4)

    def camera(n: int) -> None:
        gate.wait()
        for i in range(4):
            batcher.submit(n * 10 + i)

    threads = [threading.Thread(target=camera, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert batcher.batches < 16  # they did share batches
    assert 0 < batcher.rest_sec <= batcher.batches * 0.001 + 1e-9


def test_own_process_is_for_the_nvidia_gpu_unless_set() -> None:
    assert _wants_own_process("auto", "cuda") and _wants_own_process("auto", "cuda:0")
    assert not _wants_own_process("auto", "cpu") and not _wants_own_process("auto", "mps")
    assert _wants_own_process("on", "cpu") and not _wants_own_process("off", "cuda")


def test_engine_picks_own_process_from_the_setting(monkeypatch) -> None:
    made = []
    monkeypatch.setattr(detector, "_DetectionEngine", lambda *a, **k: made.append(k) or object())
    monkeypatch.setattr(detector, "_ENGINES", {})
    detector._get_engine("a.pt", "cuda", 640, "auto", "auto")
    detector._get_engine("b.pt", "cpu", 640, "auto", "auto")
    assert [k["own_process"] for k in made] == [True, False]


@pytest.fixture(scope="module")
def tiny_weights(tmp_path_factory) -> str:
    """An untrained nano model built from its config: no download needed."""
    from ultralytics import YOLO

    path = tmp_path_factory.mktemp("w") / "tiny.pt"
    YOLO("yolo26n.yaml").save(str(path))
    return str(path)


def test_own_process_gives_the_same_boxes_and_comes_back(tiny_weights) -> None:
    rng = np.random.default_rng(1)
    frames = [rng.integers(0, 255, (1080, 1920, 3), dtype=np.uint8) for _ in range(3)]
    here = _DetectionEngine(tiny_weights, "cpu", 320)
    own = _DetectionEngine(tiny_weights, "cpu", 320, own_process=True)
    try:
        assert own.own_process and not here.own_process and own.model is None
        for f in frames:
            a, b = here.detect(f, (0,), 0.0001), own.detect(f, (0,), 0.0001)
            assert a.shape == b.shape and np.allclose(a, b, atol=0.5)
        assert own.model_sec > 0  # the helper reports the model's own time

        # Several cameras at once: one batch, each its own answer.
        out: dict[int, np.ndarray] = {}
        threads = [threading.Thread(target=lambda i=i: out.__setitem__(i, own.detect(frames[i], (0,), 0.0001)))
                   for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)
        for i, f in enumerate(frames):
            assert np.allclose(out[i], here.detect(f, (0,), 0.0001), atol=0.5)

        # The helper dies: started again, and the batch still gets its answer.
        old = own._worker._proc
        old.kill()
        old.join(timeout=10)
        again = own.detect(frames[0], (0,), 0.0001)
        assert np.allclose(again, here.detect(frames[0], (0,), 0.0001), atol=0.5)
        assert own._worker is not None and own._worker._proc.pid != old.pid
    finally:
        if own._worker is not None:
            proc = own._worker._proc
            own._worker.close()
            assert not proc.is_alive()


def test_runs_here_when_the_process_cannot_start(monkeypatch, tiny_weights) -> None:
    def broken(*a, **k):
        raise OSError("no shared memory")

    monkeypatch.setattr(detector._ModelProcess, "__init__", broken)
    eng = _DetectionEngine(tiny_weights, "cpu", 320, own_process=True)
    assert not eng.own_process and eng.model is not None
    assert eng.detect(np.zeros((360, 640, 3), np.uint8), (0,), 0.5).shape[1] == 6


def test_many_cameras_at_once_through_the_pipeline(tiny_weights) -> None:
    """The helper batches what arrives: every camera still gets its own
    answer, and every shared-memory slot comes back afterwards."""
    rng = np.random.default_rng(2)
    frames = [rng.integers(0, 255, (360, 640, 3), dtype=np.uint8) for _ in range(12)]
    here = _DetectionEngine(tiny_weights, "cpu", 320)
    expected = [here.detect(f, (0,), 0.0001) for f in frames]
    own = _DetectionEngine(tiny_weights, "cpu", 320, own_process=True)
    worker = own._worker
    try:
        errors: list[str] = []

        def camera(i: int) -> None:
            for _ in range(6):
                got = own.detect(frames[i], (0,), 0.0001)
                if not np.allclose(got, expected[i], atol=0.5):
                    errors.append(f"camera {i} got another camera's boxes")

        threads = [threading.Thread(target=camera, args=(i,)) for i in range(12)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=120)
        assert not errors
        c = own.counters()
        assert c["frames"] == 72 and c["batches"] < 72  # they shared batches
        assert c["busy_sec"] > 0 and c["model_sec"] > 0
        free = []
        while True:
            try:
                free.append(worker._free.get_nowait())
            except Exception:  # noqa: BLE001
                break
        assert sorted(free) == list(range(detector._WORKER_SLOTS))
        for slot in free:
            worker._free.put(slot)

        # No free slot left (more cameras than slots): the frame goes as is.
        taken = []
        while True:
            try:
                taken.append(worker._free.get_nowait())
            except Exception:  # noqa: BLE001
                break
        assert np.allclose(own.detect(frames[0], (0,), 0.0001), expected[0], atol=0.5)
        for slot in taken:
            worker._free.put(slot)
    finally:
        if own._worker is not None:
            own._worker.close()


def test_helper_dies_while_cameras_wait(tiny_weights) -> None:
    """Killed in the middle of the work: no camera hangs or errors, and the
    helper is started again once (not once per camera)."""
    rng = np.random.default_rng(3)
    frames = [rng.integers(0, 255, (360, 640, 3), dtype=np.uint8) for _ in range(8)]
    own = _DetectionEngine(tiny_weights, "cpu", 320, own_process=True)
    first = own._worker
    errors: list[BaseException] = []
    stop = time.monotonic() + 4.0

    def camera(i: int) -> None:
        try:
            while time.monotonic() < stop:
                assert own.detect(frames[i], (0,), 0.0001).shape[1] == 6
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=camera, args=(i,)) for i in range(8)]
    try:
        for t in threads:
            t.start()
        time.sleep(1.0)
        first._proc.kill()
        for t in threads:
            t.join(timeout=120)
        assert not errors, errors[:1]
        assert own._worker is not None and own._worker is not first
        assert not first._proc.is_alive()
        assert own.counters()["frames"] > 0  # the first helper's totals are kept
    finally:
        if own._worker is not None:
            own._worker.close()
