"""Run the YOLO detector through TensorRT on NVIDIA GPUs.

Same weights, same detections — only the runtime changes: an FP16 TensorRT
engine with a dynamic batch (all cameras are batched together), typically
2-3x faster than PyTorch FP16 on the same card. Needs the ``tensorrt``
extra (``uv sync --extra tensorrt``); without it the PyTorch FP16 model is
used as before.

Other devices keep PyTorch on purpose — measured on Apple silicon with
YOLO26s: the CoreML converter cannot handle YOLO26's attention layer, and
ONNX Runtime / OpenVINO on CPU were faster at one batch size but slower at
another, so neither was a consistent win. ``storeguard optimize`` measures
it on the actual machine.

The engine is cached in ``models/optimized/`` per model, input size and GPU,
built once per machine. Anything that goes wrong falls back to the ``.pt``.
"""

from __future__ import annotations

import json
import re
import shutil
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from rich.console import Console

_console = Console()

CACHE_DIR = Path("models") / "optimized"
#: Largest batch the exported model accepts (matches the detector's batcher).
MAX_BATCH = 16
_lock = threading.Lock()
_building: set[str] = set()


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def has_tensorrt() -> bool:
    try:
        import tensorrt  # noqa: F401
    except Exception:  # noqa: BLE001 - ImportError or a broken CUDA install
        return False
    return True


def target_format(device: str) -> str | None:
    """The export format for ``device`` (``None`` = keep the .pt)."""
    if device.startswith("cuda") and has_tensorrt():
        return "engine"
    return None


def _gpu_tag() -> str:
    try:
        import torch

        return _slug(torch.cuda.get_device_name(0))
    except Exception:  # noqa: BLE001
        return "gpu"


def task_of(weights: str | Path) -> str:
    """``"pose"`` for a pose model (``yolo26s-pose.pt``, ``pose-<stamp>.pt``, its engine), else ``"detect"``."""
    return "pose" if "pose" in Path(weights).name.lower() else "detect"


def cached_path(weights: str, device: str, imgsz: int) -> Path | None:
    """Where the optimised model for these settings lives (may not exist yet)."""
    fmt = target_format(device)
    if fmt is None:
        return None
    return CACHE_DIR / f"{Path(weights).stem}-{imgsz}-{_gpu_tag()}.engine"


def _trt_version() -> str:
    try:
        import tensorrt

        return str(tensorrt.__version__)
    except Exception:  # noqa: BLE001
        return ""


def _failed_marker(dest: Path) -> Path:
    return dest.with_name(dest.name + ".failed")


def failed_before(weights: str, device: str, imgsz: int) -> str | None:
    """Why the engine build failed last time (``None``: it didn't, or never ran).

    A failed build took ~5 minutes of the GPU at 100% — and with nothing
    remembered it was tried again on every start of the app, so every
    restart slowed all cameras to a crawl for minutes and then failed the
    same way. The automatic build now gives up after one failure per
    TensorRT version; ``storeguard optimize`` always tries again.
    """
    dest = cached_path(weights, device, imgsz)
    if dest is None:
        return None
    marker = _failed_marker(dest)
    if not marker.exists():
        return None
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "unknown error"
    if data.get("tensorrt") != _trt_version():
        marker.unlink(missing_ok=True)  # TensorRT was updated: worth another try
        return None
    return str(data.get("error") or "unknown error")


def precision() -> str | None:
    """Engine precision: FP16 on TensorRT 10, FP32 on TensorRT 11 and newer.

    TensorRT 11 dropped the FP16 builder switch; Ultralytics then bakes FP16
    into the ONNX graph with NVIDIA ModelOpt, a large extra package it tries
    to pip-install in the middle of the build (pulling onnxruntime-gpu over
    the onnxruntime StoreGuard uses). An FP32 engine needs none of that and
    still removes what makes PyTorch slow here — hundreds of small GPU calls
    per picture — while the GPU itself has plenty of room.
    """
    try:
        major = int(_trt_version().split(".")[0])
    except ValueError:
        major = 0
    return None if major >= 11 else "fp16"


def _export(weights: str, device: str, imgsz: int, dest: Path) -> Path:
    """Run the Ultralytics export and move the result to ``dest``."""
    from ultralytics import YOLO

    model = YOLO(weights)
    out = Path(
        model.export(
            format="engine", imgsz=imgsz, quantize=precision(), dynamic=True,
            batch=MAX_BATCH, device=0,
            # No workspace number: Ultralytics also multiplies the largest
            # picture the engine must accept by it — workspace=4 asked for
            # 16 pictures of 2560x2560 when the real input is 640, which made
            # the build take minutes, gigabytes of RAM, and fail.
            workspace=None, verbose=False,
        )
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        shutil.rmtree(dest) if dest.is_dir() else dest.unlink()
    shutil.move(str(out), dest)
    return dest


def _check(path: Path, device: str, imgsz: int) -> None:
    """Load the exported model and run it once on a blank frame."""
    from ultralytics import YOLO

    model = YOLO(str(path), task=task_of(path))
    frame = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    model.predict([frame, frame], imgsz=imgsz, device=device, verbose=False)


def build(
    weights: str, device: str, imgsz: int, force: bool = False, retry_failed: bool = True
) -> Path | None:
    """Export (or reuse the cached) optimised model; ``None`` on any failure.

    ``retry_failed=False`` (the automatic build) skips a build that already
    failed with this TensorRT version — see :func:`failed_before`.
    """
    dest = cached_path(weights, device, imgsz)
    if dest is None:
        return None
    if not retry_failed and not force and failed_before(weights, device, imgsz) is not None:
        return None
    with _lock:
        if dest.exists() and not force:
            return dest
        key = str(dest)
        if key in _building:
            return None
        _building.add(key)
    try:
        t0 = time.monotonic()
        _console.print(
            f"[cyan]Building a TensorRT engine for {weights} (one time, a few minutes)… "
            "detection keeps running on PyTorch meanwhile.[/cyan]"
        )
        _export(weights, device, imgsz, dest)
        _check(dest, device, imgsz)
        _failed_marker(dest).unlink(missing_ok=True)
        _console.print(f"[green]Optimised model ready: {dest} ({time.monotonic() - t0:.0f} s)[/green]")
        return dest
    except Exception as exc:  # noqa: BLE001 - never stop detection over this
        _console.print(
            f"[yellow]Model optimisation skipped ({exc}); using {weights}. It won't be tried "
            "again automatically — run `storeguard optimize` (.\\make.ps1 optimize) to retry.[/yellow]"
        )
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True) if dest.is_dir() else dest.unlink(missing_ok=True)
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            _failed_marker(dest).write_text(
                json.dumps({"tensorrt": _trt_version(), "error": str(exc)[:500], "at": time.time()}),
                encoding="utf-8",
            )
        except OSError:
            pass
        return None
    finally:
        with _lock:
            _building.discard(str(dest))


def build_in_background(
    weights: str, device: str, imgsz: int, on_ready: Callable[[Path], None]
) -> None:
    """Export on a daemon thread and call ``on_ready(path)`` when it works."""

    def _run() -> None:
        path = build(weights, device, imgsz, retry_failed=False)
        if path is not None:
            on_ready(path)

    threading.Thread(target=_run, name="yolo-optimize", daemon=True).start()


def benchmark(weights: str, device: str, imgsz: int, batch: int = 1, rounds: int = 30) -> float:
    """Frames per second of ``weights`` on ``device`` (synthetic frames)."""
    from ultralytics import YOLO

    model = YOLO(weights, task=task_of(weights))
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8) for _ in range(batch)]
    extra = {"quantize": "fp16"} if device.startswith("cuda") else {}
    for _ in range(5):  # warm-up
        model.predict(frames, imgsz=imgsz, device=device, verbose=False, **extra)
    t0 = time.perf_counter()
    for _ in range(rounds):
        model.predict(frames, imgsz=imgsz, device=device, verbose=False, **extra)
    return rounds * batch / (time.perf_counter() - t0)
