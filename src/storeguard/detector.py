"""Person detection and tracking: YOLO + ByteTrack via ultralytics.

This module imports ultralytics (and transitively torch) at import time, so it
must only be imported by code that actually runs detection — never from
``storeguard.types`` / ``storeguard.config`` / ``storeguard.geometry``.

Layout:

* :class:`_DetectionEngine` — one YOLO model per (weights, device, imgsz) for
  the whole process, owned by a single worker thread. Cameras submit frames
  to it and whatever is queued at that moment runs as one batch, so N cameras
  cost roughly one batched forward pass on the GPU instead of N separate
  models fighting over it. On an NVIDIA GPU the model itself runs in a
  helper process of its own (:class:`_ModelProcess`): see there why.
* :class:`PersonTracker` — per-camera ByteTrack state on top of the shared
  engine, plus false-positive filtering (new-track score gate, min hits,
  static-object suppression).
* :class:`AppearanceEncoder` — the ReID model used to recognise the same
  person across cameras (see :mod:`storeguard.reid`).
"""

from __future__ import annotations

import concurrent.futures
import itertools
import multiprocessing
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from multiprocessing import shared_memory
from typing import Any

import cv2
import numpy as np
from rich.console import Console
from ultralytics import YOLO
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import IterableSimpleNamespace

from .config import DetectorCfg, cuda_help, nvidia_gpu_present, pick_device, resolve_model
from .faults import enable_crash_traces
from .types import Track

_console = Console()
_logged_devices: set[str] = set()

#: Detections below this score are not even handed to ByteTrack.
_LOW_CONF = 0.1
#: Largest number of queued frames run through YOLO in one batch.
_MAX_BATCH = 16
#: After a batch shared by several cameras, the detector rests for this share
#: of the time the *model* took on it (at most :data:`_MAX_REST_SEC`). With
#: many cameras it would otherwise run back to back, the GPU at 100% — and the
#: GPU also draws the screen and the browser that shows the control panel.
#: Only the model's own time counts: resting for a share of the whole batch
#: (preparing frames, waiting for Python) left a store PC's GPU at 31% with
#: the detector resting a fifth of the time and the cameras looked at half as
#: often as they could be.
_REST_SHARE = 0.25
_MAX_REST_SEC = 0.05
#: Seconds to wait for the model's process to load the model and answer.
_WORKER_START_SEC = 180.0
#: A batch that takes longer than this means the model's process hangs.
_WORKER_BATCH_SEC = 60.0
#: Frames that can wait in shared memory for the model's process at once
#: (one per camera, plus its phone check); beyond that a frame goes over the
#: pipe instead.
_WORKER_SLOTS = 2 * _MAX_BATCH


class _MicroBatcher:
    """Run ``fn(items) -> results`` on one worker thread, batching queued items.

    :meth:`submit` blocks the caller until its item's result is ready. The
    worker takes one item, then everything else already waiting (up to
    ``max_batch``), so batches form naturally when several cameras submit
    while the model is busy, and a lone camera never waits for company.
    """

    def __init__(
        self,
        fn: Callable[[list[Any]], list[Any]],
        name: str,
        max_batch: int,
        rest_share: float = 0.0,
        work_sec: Callable[[], float] | None = None,
    ) -> None:
        self._fn = fn
        self._max_batch = max_batch
        #: Rest after a shared batch, as a share of its run time (0 = never).
        self._rest_share = rest_share
        #: The part of the last batch that worked the GPU (default: all of it).
        self._work_sec = work_sec
        #: Seconds spent running batches / resting between them, and how many
        #: batches / items went through (for the load report).
        self.busy_sec = 0.0
        self.rest_sec = 0.0
        self.batches = 0
        self.items = 0
        self._q: queue.Queue[tuple[Any, concurrent.futures.Future]] = queue.Queue()
        self._thread = threading.Thread(target=self._loop, name=name, daemon=True)
        self._thread.start()

    def submit(self, item: Any) -> Any:
        fut: concurrent.futures.Future = concurrent.futures.Future()
        self._q.put((item, fut))
        return fut.result()

    def _loop(self) -> None:
        while True:
            batch = [self._q.get()]
            while len(batch) < self._max_batch:
                try:
                    batch.append(self._q.get_nowait())
                except queue.Empty:
                    break
            started = time.monotonic()
            try:
                results = self._fn([item for item, _ in batch])
            except BaseException as exc:  # noqa: BLE001 — hand it to every waiter
                for _, fut in batch:
                    fut.set_exception(exc)
                continue
            for (_, fut), result in zip(batch, results):
                fut.set_result(result)
            took = time.monotonic() - started
            self.busy_sec += took
            self.batches += 1
            self.items += len(batch)
            # One frame at a time means the model is keeping up: no rest then,
            # so a lone camera never waits.
            if self._rest_share > 0 and len(batch) > 1:
                work = took if self._work_sec is None else min(took, self._work_sec())
                rest = min(_MAX_REST_SEC, work * self._rest_share)
                if rest > 0:
                    time.sleep(rest)
                    self.rest_sec += rest


def _fit(frame: np.ndarray, imgsz: int) -> tuple[np.ndarray, float, float]:
    """``frame`` shrunk to fit ``imgsz``, and how to scale boxes back.

    The model sees ``imgsz`` pixels anyway; shrinking here, on the camera's
    own thread, lets 15 cameras do it side by side instead of the detector
    doing them one after another while the GPU waits. Same size and method
    as ultralytics' own letterbox, so it then has nothing left to resize.
    """
    h, w = frame.shape[:2]
    r = min(imgsz / h, imgsz / w)
    if r >= 1.0:
        return frame, 1.0, 1.0
    size = (max(1, round(w * r)), max(1, round(h * r)))
    small = cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)
    return small, w / size[0], h / size[1]


class _DetectionEngine:
    """One YOLO model shared by every camera in the process."""

    def __init__(
        self, weights: str, device: str, imgsz: int, optimize: str = "off", own_process: bool = False
    ) -> None:
        self.weights = weights
        self.device = device
        self.imgsz = imgsz
        self.optimize = optimize
        # Half precision only helps (and is only supported) on CUDA.
        self.half = device.startswith("cuda")
        self.runtime = "pytorch"
        #: Seconds the model itself took on the last batch run here / all of them.
        self.last_model_sec = 0.0
        self._model_sec_here = 0.0
        #: Totals of helper processes that were replaced (see :meth:`counters`).
        self._carry = dict.fromkeys(("busy_sec", "rest_sec", "model_sec", "batches", "frames"), 0.0)
        self._restart_lock = threading.Lock()
        self.model: YOLO | None = None
        self._worker: _ModelProcess | None = None
        if own_process:
            self._worker = _ModelProcess.start(weights, device, imgsz, optimize)
        if self._worker is None:
            self._load_here()
        else:
            self.runtime = self._worker.runtime
        self._batcher = _MicroBatcher(
            self._run, name=f"yolo-{weights}", max_batch=_MAX_BATCH, rest_share=_REST_SHARE,
            work_sec=lambda: self.last_model_sec,
        )

    @property
    def own_process(self) -> bool:
        return self._worker is not None

    @property
    def model_sec(self) -> float:
        """Seconds the model itself has run so far."""
        return self.counters()["model_sec"]

    def counters(self) -> dict[str, float]:
        """Running totals for the load report (see :func:`engine_stats`)."""
        b = self._batcher
        out = {
            "busy_sec": b.busy_sec, "rest_sec": b.rest_sec, "model_sec": self._model_sec_here,
            "batches": b.batches, "frames": b.items,
        }
        worker = self._worker
        for key in out:
            out[key] += self._carry[key] + (getattr(worker, key) if worker is not None else 0)
        return out

    def _load_here(self) -> None:
        self.model = YOLO(self.weights)
        self.runtime = "pytorch"
        if self.optimize == "auto":
            self._use_optimized()

    def _use_optimized(self) -> None:
        """Load the cached TensorRT engine, or build it in the background."""
        from storeguard import optimize as opt

        path = opt.cached_path(self.weights, self.device, self.imgsz)
        if path is None:
            return
        failed = opt.failed_before(self.weights, self.device, self.imgsz)
        if failed is not None and not path.exists():
            _console.print(
                f"[yellow]TensorRT engine build failed before ({failed[:160]}); detection "
                "stays on PyTorch. `storeguard optimize` (.\\make.ps1 optimize) tries again.[/yellow]"
            )
            return
        if path.exists():
            try:  # engines go stale after a TensorRT / driver update
                opt._check(path, self.device, self.imgsz)
            except Exception as exc:  # noqa: BLE001
                _console.print(f"[yellow]Cached {path.name} doesn't run ({exc}); rebuilding.[/yellow]")
                path.unlink(missing_ok=True)
                opt.build_in_background(self.weights, self.device, self.imgsz, self._swap)
                return
            self._swap(path)
        else:
            opt.build_in_background(self.weights, self.device, self.imgsz, self._swap)

    def _swap(self, path) -> None:
        try:
            from storeguard.optimize import task_of

            model = YOLO(str(path), task=task_of(path))
        except Exception as exc:  # noqa: BLE001 - keep the PyTorch model
            _console.print(f"[yellow]Could not load {path} ({exc}); staying on PyTorch.[/yellow]")
            return
        self.model = model  # picked up by the next batch
        self.runtime = "tensorrt"
        _console.print(f"[green]Detector now runs on TensorRT ({path.name}).[/green]")

    def detect(self, frame: np.ndarray, classes: tuple[int, ...], conf: float) -> np.ndarray:
        """Return an ``(N, 6)`` array ``[x1, y1, x2, y2, score, cls]`` in pixels.

        A pose model adds 51 columns: 17 keypoints as ``x, y, score`` (pixels).
        """
        small, sx, sy = _fit(frame, self.imgsz)
        if self._worker is not None:
            dets = self._detect_in_worker(small, classes, conf)
        else:
            dets = self._batcher.submit((small, classes, conf))
        if small is not frame and len(dets):
            dets = dets.copy()
            dets[:, [0, 2]] *= sx
            dets[:, [1, 3]] *= sy
            if dets.shape[1] > 6:  # keypoints: x, y, score per point
                dets[:, 6::3] *= sx
                dets[:, 7::3] *= sy
        return dets

    def _predict(self, frames: list[np.ndarray], classes: tuple[int, ...], conf: float):
        return self.model.predict(
            frames,
            classes=list(classes),
            conf=conf,
            imgsz=self.imgsz,
            device=self.device,
            # FP16 on CUDA ("half" is deprecated in Ultralytics 8.4+).
            **({"quantize": "fp16"} if self.half else {}),
            verbose=False,
        )

    def _run(self, items: list[tuple[np.ndarray, tuple[int, ...], float]]) -> list[np.ndarray]:
        """One batch on the model in this process (the batcher's worker thread)."""
        out, model_sec = self._run_here(items)
        self.last_model_sec = sec = model_sec
        self._model_sec_here += sec
        return out

    def _detect_in_worker(self, frame: np.ndarray, classes: tuple[int, ...], conf: float) -> np.ndarray:
        worker = self._worker
        assert worker is not None
        try:
            dets = worker.submit(frame, classes, conf)
        except _WorkerGone as exc:
            # Start it again (or carry on here) and retry this frame once, so
            # the camera doesn't show an error for a passing problem. The
            # first camera to notice restarts it; the others wait for that.
            with self._restart_lock:
                if self._worker is worker:
                    _console.print(f"[red]Detector process stopped ({exc}); starting it again.[/red]")
                    worker.close()
                    for key in self._carry:
                        self._carry[key] += getattr(worker, key)
                    self._worker = _ModelProcess.start(
                        self.weights, self.device, self.imgsz, self.optimize
                    )
                    if self._worker is None:
                        self._load_here()
            again = self._worker
            if again is None:
                return self._batcher.submit((frame, classes, conf))
            dets = again.submit(frame, classes, conf)
        self.runtime = self._worker.runtime if self._worker is not None else self.runtime
        return dets

    def _run_here(
        self, items: list[tuple[np.ndarray, tuple[int, ...], float]]
    ) -> tuple[list[np.ndarray], float]:
        """Run one batch on the model in this process; also the model's seconds."""
        out: list[np.ndarray | None] = [None] * len(items)
        model_ms = 0.0
        groups: dict[tuple[tuple[int, ...], float], list[int]] = {}
        for i, (_, classes, conf) in enumerate(items):
            groups.setdefault((classes, conf), []).append(i)
        for (classes, conf), idxs in groups.items():
            frames = [items[i][0] for i in idxs]
            try:
                results = self._predict(frames, classes, conf)
            except Exception as exc:  # noqa: BLE001
                if self.runtime == "pytorch":
                    raise
                # A TensorRT failure must not take every camera down.
                _console.print(f"[red]TensorRT inference failed ({exc}); back to PyTorch.[/red]")
                self.model = YOLO(self.weights)
                self.runtime = "pytorch"
                results = self._predict(frames, classes, conf)
            for i, res in zip(idxs, results):
                # ultralytics' per-frame share of the batch's model time
                model_ms += float((getattr(res, "speed", None) or {}).get("inference") or 0.0)
                boxes = res.boxes
                if boxes is None or len(boxes) == 0:
                    out[i] = np.zeros((0, 6), dtype=np.float32)
                else:
                    out[i] = _with_keypoints(boxes.data.cpu().numpy().astype(np.float32)[:, :6], res)
        return out, model_ms / 1000.0  # type: ignore[return-value]


def _with_keypoints(dets: np.ndarray, res: Any) -> np.ndarray:
    """Append a pose model's keypoints to its boxes: ``(N, 6 + 17*3)``."""
    kp = getattr(res, "keypoints", None)
    data = getattr(kp, "data", None)
    if data is None or len(data) != len(dets):
        return dets
    pts = data.cpu().numpy().astype(np.float32)
    if pts.ndim != 3 or pts.shape[2] != 3:  # (N, 17, 3): x, y, score
        return dets
    return np.concatenate([dets, pts.reshape(len(dets), -1)], axis=1)


class _WorkerGone(RuntimeError):
    """The model's process died, hung or could not be reached."""


class _ModelProcess:
    """The YOLO model in a helper process of its own.

    Why: Python runs one thread's Python code at a time. The detector thread
    shared that with every camera thread (tracking, zones, ReID, the live
    view), and in one batch it hands the lock back and waits for it again at
    every step — dozens of times. With 15 cameras busy it spent most of each
    batch waiting its turn: on a store PC the detector was "busy" 79% of the
    time while the GPU worked 31%. In its own process nobody competes.

    The helper also makes the batches: every camera hands its frame straight
    to it, and when it finishes a batch it takes everything that arrived
    meanwhile as the next one. Batching in the app instead (one batch out,
    wait for the answer, gather the next) left the GPU idle for half the
    time on the store PC while the app took its turn to send.

    A camera thread copies its frame into a free slot of shared memory itself;
    only the slot number goes over the pipe, the boxes come back over a
    second one. The helper exits when the app does: its pipe closes.
    """

    def __init__(self, weights: str, device: str, imgsz: int, optimize: str) -> None:
        ctx = multiprocessing.get_context("spawn")  # CUDA can't be forked
        self._slot = imgsz * imgsz * 3
        self._shm = shared_memory.SharedMemory(create=True, size=_WORKER_SLOTS * self._slot)
        self._free: queue.SimpleQueue[int] = queue.SimpleQueue()
        for i in range(_WORKER_SLOTS):
            self._free.put(i)
        # Two one-way pipes: frames in, boxes out (no two threads on one end).
        req_r, self._req = ctx.Pipe(duplex=False)
        self._rep, rep_w = ctx.Pipe(duplex=False)
        self._proc = ctx.Process(
            target=_model_process_main,
            args=(req_r, rep_w, self._shm.name, self._slot, weights, device, imgsz, optimize),
            name=f"storeguard-detector-{weights}",
            daemon=True,
        )
        self.runtime = "pytorch"
        #: Running totals for the load report. Busy: the helper working on a
        #: batch (as it measures it), so 100% means it never waits for frames.
        self.busy_sec = 0.0
        self.rest_sec = 0.0
        self.model_sec = 0.0
        self.batches = 0
        self.frames = 0
        self._ids = itertools.count()
        self._lock = threading.Lock()
        self._send_lock = threading.Lock()
        #: Frames handed over and not answered yet: id -> (sent at, future, slot).
        self._pending: dict[int, tuple[float, concurrent.futures.Future, int | None]] = {}
        self._dead: str | None = None
        try:
            self._proc.start()
            req_r.close()
            rep_w.close()
            if not self._rep.poll(_WORKER_START_SEC):
                raise _WorkerGone(f"no answer in {_WORKER_START_SEC:g} s")
            reply = self._rep.recv()
            if reply[0] != "ready":
                raise _WorkerGone(str(reply[1]))
            self.runtime = reply[1]
        except BaseException:
            self.close()
            raise
        threading.Thread(target=self._receive_loop, name="detector-answers", daemon=True).start()

    @classmethod
    def start(cls, weights: str, device: str, imgsz: int, optimize: str) -> _ModelProcess | None:
        """A running helper, or ``None`` (then the model runs in this process)."""
        try:
            worker = cls(weights, device, imgsz, optimize)
        except Exception as exc:  # noqa: BLE001 - detection must work regardless
            _console.print(
                f"[yellow]Could not run the detector in its own process ({exc}); "
                "it runs inside the app instead (slower with many cameras).[/yellow]"
            )
            return None
        _console.print(f"[green]Detector runs in its own process ({worker.runtime}).[/green]")
        return worker

    def submit(self, frame: np.ndarray, classes: tuple[int, ...], conf: float) -> np.ndarray:
        """Boxes for one frame (called by a camera thread; blocks until done)."""
        fut: concurrent.futures.Future = concurrent.futures.Future()
        slot = None
        if frame.dtype == np.uint8 and frame.ndim == 3 and frame.shape[2] == 3 and frame.nbytes <= self._slot:
            try:
                slot = self._free.get_nowait()
            except queue.Empty:
                slot = None  # more frames waiting than slots: send this one as is
        if slot is not None:
            np.ndarray(frame.shape, np.uint8, buffer=self._shm.buf, offset=slot * self._slot)[...] = frame
            msg = (0, slot, frame.shape, None, tuple(classes), float(conf))
        else:
            msg = (0, None, None, frame, tuple(classes), float(conf))
        with self._lock:
            if self._dead is not None:
                if slot is not None:
                    self._free.put(slot)
                raise _WorkerGone(self._dead)
            fid = next(self._ids)
            self._pending[fid] = (time.monotonic(), fut, slot)
        try:
            with self._send_lock:
                self._req.send((fid, *msg[1:]))
        except (OSError, ValueError) as exc:
            self._die(f"send: {type(exc).__name__}")
        try:
            return fut.result(timeout=2 * _WORKER_BATCH_SEC)
        except concurrent.futures.TimeoutError as exc:
            self._die("no answer")
            raise _WorkerGone("no answer") from exc

    def _receive_loop(self) -> None:
        while True:
            try:
                if not self._rep.poll(0.5):
                    with self._lock:
                        if self._dead is not None:
                            return
                        oldest = min((p[0] for p in self._pending.values()), default=None)
                    if oldest is not None and time.monotonic() - oldest > _WORKER_BATCH_SEC:
                        self._die(f"no answer to a frame in {_WORKER_BATCH_SEC:g} s")
                        self._proc.kill()
                        return
                    continue
                reply = self._rep.recv()
            except (EOFError, OSError) as exc:
                self._die(f"exit code {self._proc.exitcode}" if not self._proc.is_alive()
                          else type(exc).__name__)
                return
            if reply[0] == "ok":
                _, answers, self.runtime, model_sec, rest_sec, work_sec = reply
                self.busy_sec += work_sec
                self.model_sec += model_sec
                self.rest_sec += rest_sec
                self.batches += 1
                self.frames += len(answers)
            else:  # one bad batch: the helper carries on
                answers = [(fid, None) for fid in reply[1]]
            for fid, boxes in answers:
                with self._lock:
                    entry = self._pending.pop(fid, None)
                if entry is None:
                    continue
                _, fut, slot = entry
                if slot is not None:  # the helper is done with this frame
                    self._free.put(slot)
                if boxes is None:
                    fut.set_exception(RuntimeError(reply[2]))
                else:
                    fut.set_result(boxes)

    def _die(self, reason: str) -> None:
        """Mark the helper gone and fail every frame still waiting for it."""
        with self._lock:
            if self._dead is None:
                self._dead = reason
            entries = list(self._pending.values())
            self._pending.clear()
        for _, fut, slot in entries:
            if not fut.done():
                fut.set_exception(_WorkerGone(reason))
            if slot is not None:
                self._free.put(slot)

    def close(self) -> None:
        self._die("closed")
        try:
            with self._send_lock:
                self._req.send(None)
        except Exception:  # noqa: BLE001
            pass
        if self._proc.pid is not None:
            self._proc.join(timeout=3)
            if self._proc.is_alive():
                self._proc.kill()
                self._proc.join(timeout=3)
        self._req.close()
        self._rep.close()
        self._shm.close()
        try:
            self._shm.unlink()
        except FileNotFoundError:
            pass


def _model_process_main(req, rep, shm_name: str, slot: int, weights: str, device: str,
                        imgsz: int, optimize: str) -> None:
    """The helper process: load the model, then batch and run what arrives."""
    # A fresh interpreter (spawn): the app's crash traces don't carry over.
    # Its stderr is the app's, so a native crash here lands in the same log.
    enable_crash_traces()
    try:
        try:
            shm = shared_memory.SharedMemory(name=shm_name, track=False)
        except TypeError:  # Python < 3.13
            shm = shared_memory.SharedMemory(name=shm_name)
        engine = _DetectionEngine(weights, device, imgsz, optimize)
        if engine.device.startswith("cuda"):  # first batch at full speed
            engine._run_here([(np.zeros((imgsz, imgsz, 3), np.uint8), (0,), 0.5)])
    except BaseException as exc:  # noqa: BLE001
        rep.send(("failed", f"{type(exc).__name__}: {exc}"))
        return
    rep.send(("ready", engine.runtime))

    inbox: queue.SimpleQueue = queue.SimpleQueue()

    def read() -> None:  # frames arrive while the model runs: the next batch
        while True:
            try:
                msg = req.recv()
            except (EOFError, OSError, KeyboardInterrupt):
                msg = None  # the app is gone
            inbox.put(msg)
            if msg is None:
                return

    threading.Thread(target=read, name="frames-in", daemon=True).start()
    done = False
    while not done:
        try:
            batch = [inbox.get()]
        except KeyboardInterrupt:
            break
        if batch[0] is None:
            break
        while len(batch) < _MAX_BATCH:
            try:
                msg = inbox.get_nowait()
            except queue.Empty:
                break
            if msg is None:
                done = True
                break
            batch.append(msg)
        started = time.monotonic()
        ids = [m[0] for m in batch]
        items = []
        for _, slot_no, shape, frame, classes, conf in batch:
            if frame is None:
                frame = np.ndarray(shape, np.uint8, buffer=shm.buf, offset=slot_no * slot)
            items.append((frame, classes, conf))
        rest = 0.0
        try:
            out, model_sec = engine._run_here(items)
            # Rest after a shared batch for a share of the model's own time,
            # so the GPU still has room for the screen and the panel.
            if len(items) > 1:
                rest = min(_MAX_REST_SEC, model_sec * _REST_SHARE)
            reply: tuple = (
                "ok", list(zip(ids, out)), engine.runtime, model_sec, rest, time.monotonic() - started,
            )
        except Exception as exc:  # noqa: BLE001
            reply = ("error", ids, f"{type(exc).__name__}: {exc}")
        del items, batch
        try:
            rep.send(reply)
        except (OSError, ValueError):
            break
        if rest > 0:
            time.sleep(rest)


_ENGINES: dict[tuple[str, str, int, str], _DetectionEngine] = {}
_ENGINES_LOCK = threading.Lock()


def _wants_own_process(setting: str, device: str) -> bool:
    """``detector.own_process``: "auto" = on an NVIDIA GPU (see :class:`_ModelProcess`)."""
    setting = str(setting).strip().lower()
    if setting in ("on", "true", "yes", "1"):
        return True
    return setting == "auto" and device.startswith("cuda")


def _get_engine(
    weights: str, device: str, imgsz: int, optimize: str = "off", own_process: str = "off"
) -> _DetectionEngine:
    key = (weights, device, imgsz, optimize)
    with _ENGINES_LOCK:
        engine = _ENGINES.get(key)
        if engine is None:
            engine = _DetectionEngine(
                weights, device, imgsz, optimize, own_process=_wants_own_process(own_process, device)
            )
            _ENGINES[key] = engine
        return engine


def engine_stats() -> list[dict[str, Any]]:
    """Running totals of every shared detector in this process.

    The load report turns two readings of these into "busy 76% of the time,
    9 batches a second of 14 frames" (see :mod:`storeguard.dashboard.load`).
    """
    with _ENGINES_LOCK:
        engines = list(_ENGINES.values())
    return [
        {
            "model": engine.weights,
            "device": engine.device,
            "runtime": engine.runtime,
            "own_process": engine.own_process,
            **engine.counters(),
        }
        for engine in engines
    ]


def _log_device_once(device: str, weights: str) -> None:
    """Print the resolved inference device once per process.

    A silent "auto" fallback to CPU is the single easiest way to end up
    with a fast GPU sitting idle (e.g. a non-CUDA torch wheel installed
    by mistake) — print it so that's visible instead of discovered by
    watching the FPS counter.
    """
    if device in _logged_devices:
        return
    _logged_devices.add(device)
    if device.startswith("cuda"):
        try:
            import torch

            name = torch.cuda.get_device_name(0)
        except Exception:
            name = "unknown GPU"
        _console.print(
            f"[green]Detector device: cuda ({name}), half precision on, model {weights}[/green]"
        )
    elif device == "cpu":
        if nvidia_gpu_present():
            _console.print(
                "[bold red]Detector device: cpu — but this machine HAS an NVIDIA GPU "
                "that torch cannot use, so detection runs many times slower than it "
                f"should. {cuda_help()}[/bold red]"
            )
        else:
            _console.print(
                "[yellow]Detector device: cpu — detection will be much slower than "
                f"on a GPU (model {weights}).[/yellow]"
            )
    else:
        _console.print(f"[green]Detector device: {device}, model {weights}[/green]")


class _ProcessUniqueIdTracker(BYTETracker):
    """ByteTrack whose ids never restart.

    Ultralytics keeps the track-id counter on the class and every
    ``BYTETracker()`` / ``reset()`` sets it back to 0 — with one tracker per
    camera, connecting or resetting camera B restarted the numbering camera A
    was still using, so A could hand out an id one of its live tracks already
    had. Ids only need to be unique; never resetting the counter (and
    updating under :data:`_TRACK_LOCK`) guarantees that.
    """

    @staticmethod
    def reset_id() -> None:  # noqa: D102 — see class docstring
        pass


#: Serializes ByteTrack updates: the id counter is shared, class-level state.
_TRACK_LOCK = threading.Lock()


@dataclass
class _TrackInfo:
    """Per-track bookkeeping for the false-positive filters."""

    hits: int = 0
    first_ts: float = 0.0
    first_center: tuple[float, float] = (0.0, 0.0)
    max_shift: float = 0.0
    conf_sum: float = 0.0
    last_frame: int = 0
    static: bool = False
    suppressed: bool = False


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class PersonTracker:
    """Person detection (shared YOLO engine) + per-camera ByteTrack.

    Create one instance per video stream: the tracker keeps per-stream state,
    so sharing an instance across cameras would corrupt track identities.
    The underlying YOLO model is shared automatically.
    """

    #: Mean score below which a motionless track may be a static object.
    static_max_conf: float = 0.7
    #: How far (in box heights) a track must move to count as "moving".
    static_max_shift: float = 0.25
    #: IoU with a remembered static false positive that suppresses a new track.
    static_iou: float = 0.6

    def __init__(self, cfg: DetectorCfg) -> None:
        """Resolve the device, attach to the shared engine and set up ByteTrack.

        Args:
            cfg: Detector settings (model weights, thresholds, image size,
                device preference).
        """
        self.cfg = cfg
        self.device = pick_device(cfg.device)
        #: The general COCO model: phones, and people unless a trained
        #: person model was switched on (``storeguard model use``).
        self.weights = resolve_model(cfg.model, self.device)
        from storeguard.person_model import resolve as resolve_person_model

        self.person_weights = _people_weights(
            resolve_person_model(cfg.person_model), cfg.pose_model, self.weights
        )
        #: People come with 17 body keypoints (a pose model).
        self.has_pose = _is_pose(self.person_weights)
        self.half = self.device.startswith("cuda")
        _log_device_once(self.device, self.person_weights)
        if self.person_weights != self.weights:
            what = "pose model" if self.has_pose else "trained model"
            _console.print(f"[green]People: {what} {self.person_weights}[/green]")
        self._engine = _get_engine(
            self.person_weights, self.device, cfg.imgsz, cfg.optimize, cfg.own_process
        )
        # Loaded on first use only: the phone scenario is optional.
        self._phone_engine = self._engine if self.person_weights == self.weights else None
        self._args = IterableSimpleNamespace(
            tracker_type="bytetrack",
            track_high_thresh=float(cfg.conf),
            track_low_thresh=_LOW_CONF,
            new_track_thresh=max(float(cfg.new_track_conf), float(cfg.conf)),
            track_buffer=int(cfg.track_buffer),
            match_thresh=0.8,
            fuse_score=True,
        )
        with _TRACK_LOCK:
            self._tracker = _ProcessUniqueIdTracker(self._args)
        self._info: dict[int, _TrackInfo] = {}
        self._static_boxes: list[tuple[float, tuple[float, float, float, float]]] = []
        self._frame_no = 0
        self._clock = 0.0
        #: Did the last frame show anyone who might be a person? True for a
        #: track that isn't a suppressed static object (even before
        #: ``min_hits``) and for a fresh confident detection.
        self.saw_someone = True

    @property
    def model(self) -> YOLO | None:
        """The shared YOLO model (read-only use; inference goes through the engine).

        ``None`` while it runs in its own process.
        """
        return self._engine.model

    def reset(self) -> None:
        """Clear tracking state so the next :meth:`update` starts fresh tracks.

        Call this between independent video segments (e.g. when building a
        training dataset) so Kalman/track state from one clip cannot bleed
        into the next.
        """
        with _TRACK_LOCK:
            self._tracker.reset()
        self._info.clear()
        self._static_boxes.clear()
        self._frame_no = 0

    def update(self, frame: np.ndarray, ts: float | None = None) -> list[Track]:
        """Detect and track persons on one BGR frame.

        Args:
            frame: BGR image (as produced by OpenCV / ``VideoStream.read``).
            ts: Frame time in seconds (for the static-object filter); defaults
                to a monotonic clock.

        Returns:
            One :class:`~storeguard.types.Track` per confirmed person track in
            this frame, with pixel-coordinate boxes and integer track ids.
            Tracks younger than ``min_hits`` frames, and tracks judged to be
            static objects, are skipped.
        """
        now = time.monotonic() if ts is None else float(ts)
        dets = self._engine.detect(frame, (0,), _LOW_CONF)
        dets = self._drop_tiny(dets, frame.shape[:2])
        return self._advance(dets, frame, now)

    def skip(self, frame: np.ndarray, ts: float | None = None) -> list[Track]:
        """Account for a frame the detector was *not* shown.

        Used when a camera is idle (``DetectorCfg.skip_idle``): nobody in
        view, nothing moving. The frame counts exactly as one on which the
        detector found nobody, so lost tracks keep ageing and are forgotten
        on schedule — a track kept alive across a long idle stretch could
        hand its id (and the identity behind it) to the next person who walks
        in at the same spot.
        """
        now = time.monotonic() if ts is None else float(ts)
        return self._advance(np.zeros((0, 6), dtype=np.float32), frame, now)

    def _advance(self, dets: np.ndarray, frame: np.ndarray, now: float) -> list[Track]:
        self._frame_no += 1
        kps = dets[:, 6:].reshape(len(dets), -1, 3) if dets.shape[1] > 6 else None
        boxes = Boxes(dets[:, :6], frame.shape[:2])
        with _TRACK_LOCK:
            out = self._tracker.update(boxes, frame)

        tracks: list[Track] = []
        live = False
        for row in out:
            x1, y1, x2, y2, tid, score = (float(v) for v in row[:6])
            box = (x1, y1, x2, y2)
            info = self._observe(int(tid), box, score, now)
            live = live or not info.suppressed
            if info.suppressed or info.hits < max(1, self.cfg.min_hits):
                continue
            # ByteTrack's last column is the index of the detection it matched.
            idx = int(row[7]) if kps is not None and len(row) > 7 else -1
            points = kps[idx].copy() if 0 <= idx < len(kps) else None
            tracks.append(Track(track_id=int(tid), box=box, conf=score, keypoints=points))
        self._forget_old()
        self.saw_someone = live or self._fresh_detection(dets)
        return tracks

    def _fresh_detection(self, dets: np.ndarray) -> bool:
        """A confident detection that is not one of the remembered static objects.

        Tells "someone may be there" a frame or two before a track exists.
        A mediocre box right where a static false positive sits (a mannequin,
        a bottle) doesn't count, or such a camera would never be idle.
        """
        for row in dets:
            score = float(row[4])
            if score < float(self.cfg.conf):
                continue
            if score >= self.static_max_conf:
                return True
            box = (float(row[0]), float(row[1]), float(row[2]), float(row[3]))
            if not any(_iou(box, sbox) >= self.static_iou for _, sbox in self._static_boxes):
                return True
        return False

    def appearance_encoder(self) -> "AppearanceEncoder | None":
        """The shared cross-camera ReID encoder (``None`` if unavailable)."""
        return get_appearance_encoder(self.cfg.reid_model)

    def detect_phones(self, frame: np.ndarray) -> list[tuple[float, float, float, float]]:
        """Detect cell phones (COCO class 67) in one frame; return pixel boxes.

        Reuses the same YOLO model as person detection (no extra weights or
        training data), so the 'on phone' scenario is a pure add-on. It is a
        second forward pass, so only call it when that scenario is enabled.
        """
        # Its own threshold (DetectorCfg.phone_conf), lower than for people.
        return [b[:4] for b in self.detect_phones_scored(frame, float(self.cfg.phone_conf))]

    def detect_phones_scored(
        self, frame: np.ndarray, conf: float
    ) -> list[tuple[float, float, float, float, float]]:
        """Cell phones at least ``conf`` sure: ``(x1, y1, x2, y2, score)``."""
        if self._phone_engine is None:  # a person-only model knows no phones
            self._phone_engine = _get_engine(
                self.weights, self.device, self.cfg.imgsz, self.cfg.optimize, self.cfg.own_process
            )
        dets = self._phone_engine.detect(frame, (67,), float(conf))
        return [tuple(float(v) for v in row[:5]) for row in dets]  # type: ignore[misc]

    # -- false-positive filters -------------------------------------------

    @staticmethod
    def _drop_tiny(dets: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
        """Drop boxes too small to be a person (sensor noise, far clutter)."""
        if len(dets) == 0:
            return dets
        h, w = shape
        area = (dets[:, 2] - dets[:, 0]) * (dets[:, 3] - dets[:, 1])
        return dets[area >= 0.0004 * w * h]

    def _observe(
        self, tid: int, box: tuple[float, float, float, float], score: float, now: float
    ) -> _TrackInfo:
        cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
        info = self._info.get(tid)
        if info is None:
            info = _TrackInfo(first_ts=now, first_center=(cx, cy))
            self._info[tid] = info
            # A new track right where a static false positive used to be is
            # most likely the same object again.
            info.static = any(_iou(box, sbox) >= self.static_iou for _, sbox in self._static_boxes)
        info.hits += 1
        info.conf_sum += score
        info.last_frame = self._frame_no
        box_h = max(1.0, box[3] - box[1])
        shift = max(abs(cx - info.first_center[0]), abs(cy - info.first_center[1])) / box_h
        info.max_shift = max(info.max_shift, shift)

        if self.cfg.static_suppress_sec <= 0:
            info.suppressed = False
            return info
        still = info.max_shift < self.static_max_shift
        unsure = info.conf_sum / info.hits < self.static_max_conf
        if not info.static and still and unsure and now - info.first_ts >= self.cfg.static_suppress_sec:
            info.static = True
            self._static_boxes.append((now, box))
            del self._static_boxes[:-64]
        # Anything that moves, or that the detector is sure about, is shown.
        info.suppressed = info.static and still and unsure
        return info

    def export_static(self, w: int, h: int) -> list[list[float]]:
        """The still objects learned so far, as frame fractions ``[x1, y1, x2, y2]``."""
        return [[b[0] / w, b[1] / h, b[2] / w, b[3] / h] for _, b in self._static_boxes]

    def import_static(self, boxes: list[list[float]], w: int, h: int) -> None:
        """Still objects learned by an earlier run (frame fractions): a sock
        stand that looks like legs was a «Посетитель» again for its first 20 s
        after every restart."""
        self._static_boxes = [(0.0, (b[0] * w, b[1] * h, b[2] * w, b[3] * h)) for b in boxes][-64:]

    def _forget_old(self) -> None:
        horizon = self._frame_no - max(1, self.cfg.track_buffer) - 1
        for tid in [t for t, i in self._info.items() if i.last_frame < horizon]:
            del self._info[tid]


def _is_pose(weights: str | None) -> bool:
    from storeguard.optimize import task_of

    return bool(weights) and task_of(weights) == "pose"


def _people_weights(trained: str | None, pose_model: str, general: str) -> str:
    """Which model finds people: a trained pose model, the pose model, a trained box model, the general one.

    The shelf behaviour check needs keypoints, so with a pose model set a
    trained *box-only* model is passed over (``storeguard finetune --pose``
    trains a pose one from the same reviewed frames).
    """
    if trained and _is_pose(trained):
        return trained
    if pose_model:
        if trained:
            _console.print(
                f"[yellow]People: {pose_model} (keypoints for the shelf check) instead of the trained "
                f"box-only model {trained}; train a pose one with `storeguard finetune --pose`.[/yellow]"
            )
        return pose_model
    return trained or general


def _reid_threads() -> int:
    """CPU threads for the ReID model: a few are plenty for a handful of crops."""
    import os

    return max(1, min(4, (os.cpu_count() or 2) // 2))


def _calm_onnx_session(reid: Any) -> bool:
    """Swap the ReID model's ONNX Runtime session for one that idles quietly.

    Ultralytics opens the session with ONNX Runtime's defaults: one thread
    per CPU core, each busy-waiting ("spinning") for more work after every
    call. The ReID model is called a few times a second for a few small
    crops, so those threads spun nearly all the time — measured at half a
    CPU core for one camera and 1.5 cores for four, for no faster results.
    A small pool that sleeps between calls gives the same embeddings for a
    third of the CPU. Returns False (and keeps the original session) when
    this ultralytics / onnxruntime layout isn't the one expected.
    """
    try:
        import onnxruntime as ort

        backend = getattr(reid.model, "backend", None)
        session = getattr(backend, "session", None)
        path = getattr(session, "_model_path", None)
        if session is None or not path or getattr(backend, "use_io_binding", False):
            return False
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = _reid_threads()
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
        backend.session = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        return True
    except Exception:  # noqa: BLE001 — an optimisation only: the default session works
        return False


class AppearanceEncoder:
    """Person appearance embeddings for cross-camera re-identification.

    Wraps an ultralytics ReID model (``yolo26*-reid.onnx`` by default; the
    weights download on first use). Runs on the CPU through ONNX Runtime —
    it only sees a few person crops per frame, and staying off the GPU avoids
    needing ``onnxruntime-gpu`` with matching CUDA/cuDNN DLLs.
    """

    def __init__(self, model: str) -> None:
        from ultralytics.trackers.utils.reid import ReID

        self.model_name = model
        self._reid = ReID(model, device="cpu")
        _calm_onnx_session(self._reid)
        self._lock = threading.Lock()

    def encode(
        self, frame: np.ndarray, boxes: list[tuple[float, float, float, float]]
    ) -> list[np.ndarray]:
        """Return one L2-normalised feature vector per ``xyxy`` box."""
        if not boxes:
            return []
        xyxy = np.asarray(boxes, dtype=np.float32)
        xywh = np.empty_like(xyxy)
        xywh[:, 0] = (xyxy[:, 0] + xyxy[:, 2]) / 2.0
        xywh[:, 1] = (xyxy[:, 1] + xyxy[:, 3]) / 2.0
        xywh[:, 2] = xyxy[:, 2] - xyxy[:, 0]
        xywh[:, 3] = xyxy[:, 3] - xyxy[:, 1]
        with self._lock:
            feats = self._reid(frame, xywh)
        out = []
        for f in feats:
            f = np.asarray(f, dtype=np.float32).reshape(-1)
            n = float(np.linalg.norm(f))
            out.append(f / n if n > 1e-12 else f)
        return out


_ENCODERS: dict[str, AppearanceEncoder | None] = {}
_ENCODERS_LOCK = threading.Lock()


def get_appearance_encoder(model: str) -> AppearanceEncoder | None:
    """Shared ReID encoder for ``model``, or ``None`` if it can't be loaded.

    ``None`` makes :mod:`storeguard.reid` fall back to colour histograms, so a
    machine without internet access for the first download still runs.
    """
    if not model:
        return None
    with _ENCODERS_LOCK:
        if model in _ENCODERS:
            return _ENCODERS[model]
        try:
            encoder: AppearanceEncoder | None = AppearanceEncoder(model)
            _console.print(f"[green]Cross-camera ReID model: {model}[/green]")
        except Exception as exc:  # noqa: BLE001 — degrade, don't stop detection
            _console.print(
                f"[yellow]Could not load ReID model {model!r} ({exc}); cross-camera "
                "ids fall back to colour matching, which is much less reliable.[/yellow]"
            )
            encoder = None
        _ENCODERS[model] = encoder
        return encoder
