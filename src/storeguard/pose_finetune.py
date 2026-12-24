"""Fine-tune the pose model on the store's own frames, without hand labelling.

Nobody marks wrists and elbows by hand. Instead a much larger pose model
(the *teacher*, ``yolo26x-pose`` by default, run at a higher resolution with
test-time augmentation) labels frames from this store's cameras — the hard
frames the cameras already save and frames sampled from the incident clips —
and the live model (``yolo26s-pose``) is trained on those labels. It learns
these cameras' angles, lighting and shelves from a model that sees people
better but is too slow to run on 16 cameras.

Frames are only kept when the teacher is sure: a frame with a person it is
unsure about (score between :data:`UNSURE_CONF` and :data:`BOX_CONF`) is left
out, so a half-seen person is never taught as "background".

The exam: frames neither model trained on (a fixed share chosen by name, as
in :mod:`storeguard.finetune`), scored as keypoint mAP against the teacher.
That measures how close each gets to the large model on this store's
cameras — not against hand-checked truth. Candidates are saved as
``models/candidates/pose-<stamp>.pt`` and switched to with
``storeguard model use``.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from storeguard.finetune import split_of, train_yolo

TEACHER = "yolo26x-pose.pt"
TEACHER_IMGSZ = 1280
#: A person the teacher scores at least this is labelled...
BOX_CONF = 0.5
#: ...one between this and BOX_CONF makes the frame unusable.
UNSURE_CONF = 0.25
#: A keypoint the teacher scores below this is labelled "not visible".
KP_CONF = 0.5
#: Left/right swap for horizontal-flip augmentation (COCO keypoint order).
FLIP_IDX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
#: Frames without people kept as background, at most this share.
BACKGROUND_SHARE = 0.1
#: One frame every this many seconds of a clip.
CLIP_EVERY_SEC = 2.0
#: Better = keypoint mAP50-95 up by at least this on the exam frames.
BETTER_BY = 0.01
MIN_TRAIN = 200
MIN_VAL = 40


def _clip_frames(clips_dir: Path, out_dir: Path, max_frames: int) -> list[Path]:
    """One JPEG every :data:`CLIP_EVERY_SEC` from each clip under ``clips_dir``."""
    import cv2

    videos = sorted(p for p in Path(clips_dir).rglob("*") if p.suffix.lower() in (".mp4", ".avi", ".mkv"))
    if not videos:
        return []
    per_clip = max(1, max_frames // len(videos) + 1)
    out: list[Path] = []
    for v in videos:
        cap = cv2.VideoCapture(str(v))
        fps = cap.get(cv2.CAP_PROP_FPS)
        step = max(1, round((fps if 1 <= fps <= 60 else 8.0) * CLIP_EVERY_SEC))
        n = taken = 0
        while taken < per_clip:
            ok, frame = cap.read()
            if not ok:
                break
            if n % step == 0:
                name = f"{v.parent.name}__{v.stem}__{n:05d}.jpg"
                path = out_dir / name
                path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                out.append(path)
                taken += 1
            n += 1
        cap.release()
    return out


def gather_frames(hard_root: Path | None, clips_dir: Path | None, work: Path, max_frames: int) -> list[Path]:
    """Hard frames + clip frames, half each when both have enough, sampled by name."""
    hard = sorted(Path(hard_root).rglob("*.jpg")) if hard_root and Path(hard_root).is_dir() else []
    half = max_frames // 2 if hard and clips_dir else max_frames
    clips = _clip_frames(Path(clips_dir), work / "clip_frames", max(half, max_frames - len(hard))) \
        if clips_dir and Path(clips_dir).is_dir() else []

    def sample(items: list[Path], k: int) -> list[Path]:
        if len(items) <= k:
            return items
        idx = np.linspace(0, len(items) - 1, k).round().astype(int)
        return [items[i] for i in sorted(set(idx.tolist()))]

    clips = sample(clips, max(half, max_frames - len(hard)))
    return sample(hard, max_frames - len(clips)) + clips


def label_line(box: np.ndarray, kpts: np.ndarray, w: int, h: int) -> str:
    """YOLO pose label: ``0 cx cy bw bh`` then ``x y v`` per keypoint, all 0..1."""
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    vals = [0, (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h]
    for x, y, c in kpts:
        vals += [x / w, y / h, 2] if c >= KP_CONF else [0.0, 0.0, 0]
    return " ".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in vals)


@dataclass
class Dataset:
    root: Path
    yaml: Path
    train: int = 0
    val: int = 0
    persons: int = 0
    unsure: int = 0
    background: int = 0


def build_dataset(frames: list[Path], teacher: Callable[[list[Path]], list[tuple[np.ndarray, np.ndarray, tuple[int, int]]]],
                  out_dir: Path, *, batch: int = 8, log: Callable[[str], None] = print) -> Dataset:
    """Label ``frames`` with ``teacher`` → ``(boxes (N,5), keypoints (N,17,3), (w, h))`` per frame."""
    import os

    out = Path(out_dir).resolve()
    ds = Dataset(root=out, yaml=out / "data.yaml")
    empty: list[tuple[Path, str]] = []
    for start in range(0, len(frames), batch):
        chunk = frames[start:start + batch]
        for img, (boxes, kpts, (w, h)) in zip(chunk, teacher(chunk)):
            conf = boxes[:, 4] if len(boxes) else np.zeros(0)
            if np.any((conf >= UNSURE_CONF) & (conf < BOX_CONF)):
                ds.unsure += 1
                continue
            keep = conf >= BOX_CONF
            lines = [label_line(b, k, w, h) for b, k in zip(boxes[keep], kpts[keep])]
            fid = f"{img.parent.name}__{img.stem}"
            part = split_of(fid)
            if not lines:
                empty.append((img, part))
                continue
            dst = out / "images" / part / f"{fid}.jpg"
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(img, dst)
            except OSError:
                shutil.copy2(img, dst)
            lab = out / "labels" / part / f"{fid}.txt"
            lab.parent.mkdir(parents=True, exist_ok=True)
            lab.write_text("\n".join(lines) + "\n", encoding="utf-8")
            ds.persons += len(lines)
            setattr(ds, part, getattr(ds, part) + 1)
        if (start // batch) % 50 == 0:
            log(f"  labelled {min(start + batch, len(frames))}/{len(frames)} frames")
    for img, part in empty[: int(BACKGROUND_SHARE * (ds.train + ds.val))]:
        fid = f"{img.parent.name}__{img.stem}"
        dst = out / "images" / part / f"{fid}.jpg"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(img, dst)
        (out / "labels" / part).mkdir(parents=True, exist_ok=True)
        (out / "labels" / part / f"{fid}.txt").write_text("", encoding="utf-8")
        ds.background += 1
        setattr(ds, part, getattr(ds, part) + 1)
    out.mkdir(parents=True, exist_ok=True)
    ds.yaml.write_text(
        f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\n"
        f"kpt_shape: [17, 3]\nflip_idx: {FLIP_IDX}\nnames:\n  0: person\n",
        encoding="utf-8",
    )
    return ds


def yolo_teacher(weights: str, *, imgsz: int, device: str, augment: bool = True):
    """A teacher for :func:`build_dataset` from an Ultralytics pose model."""
    from ultralytics import YOLO

    from storeguard.config import pick_device

    model = YOLO(weights)
    dev = pick_device(device)

    def run(paths: list[Path]):
        out = []
        for res in model.predict([str(p) for p in paths], imgsz=imgsz, conf=UNSURE_CONF, classes=[0],
                                 augment=augment, device=dev, verbose=False):
            h, w = res.orig_shape
            if res.boxes is None or len(res.boxes) == 0 or res.keypoints is None:
                out.append((np.zeros((0, 5)), np.zeros((0, 17, 3)), (w, h)))
                continue
            out.append((res.boxes.data.cpu().numpy()[:, :5], res.keypoints.data.cpu().numpy(), (w, h)))
        return out

    return run


def yolo_exam(weights: str, data_yaml: Path, *, imgsz: int, device: str) -> dict:
    """Keypoint and box mAP of ``weights`` on the dataset's exam frames."""
    from ultralytics import YOLO

    from storeguard.config import pick_device

    m = YOLO(weights).val(data=str(data_yaml), split="val", imgsz=imgsz, device=pick_device(device),
                          batch=8, plots=False, verbose=False)
    return {"pose_map": round(float(m.pose.map), 4), "pose_map50": round(float(m.pose.map50), 4),
            "box_map50": round(float(m.box.map50), 4)}


@dataclass
class Report:
    kind: str
    stamp: str
    base: str
    teacher: str
    candidate: str
    train_frames: int
    val_frames: int
    old: dict
    new: dict
    better: bool
    settings: dict

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=1), encoding="utf-8")


class NotEnoughFrames(RuntimeError):
    pass


def current_pose_model() -> str:
    """What the cameras run for people now, if it is a pose model; else the default pose model."""
    from storeguard.config import DetectorCfg
    from storeguard.optimize import task_of
    from storeguard.person_model import resolve

    trained = resolve(DetectorCfg().person_model)
    return trained if trained and task_of(trained) == "pose" else DetectorCfg().pose_model


def finetune_pose(
    *, hard_root: str | Path | None = "data/hard_frames", clips_dir: str | Path | None = "data/events",
    base: str = "auto", teacher: str = TEACHER, teacher_imgsz: int = TEACHER_IMGSZ,
    max_frames: int = 6000, epochs: int = 30, imgsz: int = 640, device: str = "auto",
    min_train: int = MIN_TRAIN, min_val: int = MIN_VAL,
    datasets_dir: str | Path = "datasets/lime-pose", runs_dir: str | Path = "runs/finetune-pose",
    candidates_dir: str | Path = "models/candidates",
    teacher_fn: Callable | None = None, train_fn: Callable[..., Path] = train_yolo,
    exam_fn: Callable[..., dict] = yolo_exam, log: Callable[[str], None] = print,
) -> Report:
    if base == "auto":
        base = current_pose_model()
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    root = Path(datasets_dir) / stamp
    frames = gather_frames(Path(hard_root) if hard_root else None, Path(clips_dir) if clips_dir else None,
                           root / "_src", max_frames)
    log(f"Frames from this store's cameras: {len(frames)}. Labelling them with {teacher} "
        f"at {teacher_imgsz}px (slow, one time)…")
    run_teacher = teacher_fn or yolo_teacher(teacher, imgsz=teacher_imgsz, device=device)
    ds = build_dataset(frames, run_teacher, root, log=log)
    log(f"Dataset: {ds.train} training / {ds.val} exam frames, {ds.persons} people; "
        f"left out {ds.unsure} frames with an unsure person; {ds.background} empty frames as background.")
    if ds.train < min_train or ds.val < min_val:
        shutil.rmtree(root, ignore_errors=True)
        raise NotEnoughFrames(f"need at least {min_train} training and {min_val} exam frames with people, "
                              f"have {ds.train} and {ds.val}")
    shutil.rmtree(root / "_src", ignore_errors=True)
    log(f"Training from {base} for up to {epochs} epochs at {imgsz}px…")
    best = train_fn(base, ds.yaml, epochs=epochs, imgsz=imgsz, device=device, project=Path(runs_dir), name=stamp)
    cand_dir = Path(candidates_dir)
    cand_dir.mkdir(parents=True, exist_ok=True)
    candidate = cand_dir / f"pose-{stamp}.pt"
    shutil.copy2(best, candidate)
    log("Comparing the current and the new pose model on the exam frames…")
    old = exam_fn(base, ds.yaml, imgsz=imgsz, device=device)
    new = exam_fn(str(candidate), ds.yaml, imgsz=imgsz, device=device)
    report = Report(kind="pose", stamp=stamp, base=base, teacher=teacher, candidate=str(candidate),
                    train_frames=ds.train, val_frames=ds.val, old=old, new=new,
                    better=new["pose_map"] >= old["pose_map"] + BETTER_BY,
                    settings={"epochs": epochs, "imgsz": imgsz, "teacher_imgsz": teacher_imgsz,
                              "max_frames": max_frames, "dataset": str(ds.root)})
    report.save(candidate.with_suffix(".json"))
    return report
