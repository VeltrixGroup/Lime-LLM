"""Shelf behaviour: did someone take a product from a shelf and hide it?

For every tracked person the pose model gives 17 body keypoints per frame.
While a person is at a «shelf…» zone (the Shelf ROI drawn in the panel), the
last :data:`WINDOW` frames of their keypoints — always :data:`WINDOW_SEC`
seconds of time, whatever the camera's frame rate — form one *window*, and a
classifier scores it:

* **LSTM** over the 45 steps (torch), or **XGBoost** on summary statistics of
  the window. ``storeguard behavior train`` trains both on the store's own
  windows and keeps whichever scores better on windows it never saw;
* a hand-written **rule** — a hand from the shelf dips into the pocket /
  waist area and comes back out — is the bar a trained model must beat. It
  raises **no alarms**: on the store's own clips it also fired on ordinary
  shoppers walking with goods held at the waist, which look the same in a
  flat picture. Alarms start when ``storeguard behavior use`` switches on a
  model trained on this store's windows; until then the cameras only collect
  windows for training.

Training data comes from the store's own computer
(:mod:`storeguard.behavior_data`): the same windows re-made from the incident
clips it already keeps, labelled by the owner's review in the panel, plus
staged clips and the windows the live cameras log to :data:`LIVE_DIR`.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from rich.console import Console

from storeguard.types import Event

if TYPE_CHECKING:
    from storeguard.geometry import Zone
    from storeguard.types import Track

_console = Console(stderr=True)

#: Steps per window, and the seconds of video they cover.
WINDOW = 45
WINDOW_SEC = 4.5
#: Real frames a window must contain before it is scored.
MIN_SAMPLES = 15
#: Keypoints scoring below this are treated as not seen.
KP_MIN_CONF = 0.3
#: Bump when :func:`frame_features` changes: older models refuse to load.
FEATURES_VERSION = 1

# COCO keypoint order (what YOLO pose models output).
L_SH, R_SH, L_WR, R_WR, L_HIP, R_HIP = 5, 6, 9, 10, 11, 12
#: 17 points * (x, y) relative to the body + 17 scores + per wrist: in a
#: shelf zone, on the torso, distance to the torso centre, at the pockets.
N_FEATURES = 17 * 2 + 17 + 8
_SHELF = 51  # feature columns: left / right wrist in a shelf zone
_TORSO = 53  # ... on the torso
_DIST = 55  # ... distance to the torso centre (box heights)
_POCKET = 57  # ... at the pockets / waist
_WRIST_XY = ((L_WR * 2, L_WR * 2 + 1), (R_WR * 2, R_WR * 2 + 1))

#: Rule: a hand from the shelf must stay at the pockets this long for a full
#: score, and leave again within RULE_MAX_SEC (longer = carrying, not hiding).
RULE_HOLD_SEC = 0.6
RULE_MAX_SEC = 3.0

LIVE_DIR = Path("datasets/behavior/live")
POINTER = Path("models/behavior_model.json")
CANDIDATES = Path("models/behavior")
#: Live windows are kept this many days, at most this many a day (~2 KB each);
#: windows that scored high are always kept.
KEEP_DAYS = 45
MAX_PER_DAY = 40_000


# ---------------------------------------------------------------- features


def _torso(pts: np.ndarray, ok: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    """Torso polygon: shoulders and hips when seen, else the middle of the box."""
    if ok[[L_SH, R_SH, R_HIP, L_HIP]].all():
        quad = pts[[L_SH, R_SH, R_HIP, L_HIP]].astype(np.float32)
        centre = quad.mean(axis=0)
        return centre + (quad - centre) * 0.9  # a hand hanging at the side is not "on" it
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    return np.array([[x1 + 0.25 * w, y1 + 0.2 * h], [x2 - 0.25 * w, y1 + 0.2 * h],
                     [x2 - 0.25 * w, y1 + 0.6 * h], [x1 + 0.25 * w, y1 + 0.6 * h]], np.float32)


def _pockets(pts: np.ndarray, ok: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    """Pocket / waist area: from halfway down the torso to a bit below the hips, hip-wide."""
    x1, y1, x2, y2 = box
    h = y2 - y1
    if ok[[L_SH, R_SH, L_HIP, R_HIP]].all():
        sh_y = (pts[L_SH][1] + pts[R_SH][1]) / 2
        hip_y = (pts[L_HIP][1] + pts[R_HIP][1]) / 2
        xs = sorted((float(pts[L_HIP][0]), float(pts[R_HIP][0])))
        pad = max(0.15 * (xs[1] - xs[0]), 0.04 * h)
        top, bottom = (sh_y + hip_y) / 2, hip_y + 0.12 * h
        left, right = xs[0] - pad, xs[1] + pad
    else:
        w = x2 - x1
        top, bottom, left, right = y1 + 0.38 * h, y1 + 0.66 * h, x1 + 0.2 * w, x2 - 0.2 * w
    return np.array([[left, top], [right, top], [right, bottom], [left, bottom]], np.float32)


def _inside(point: np.ndarray, poly: np.ndarray) -> bool:
    import cv2

    return cv2.pointPolygonTest(poly.reshape(-1, 1, 2).astype(np.float32),
                                (float(point[0]), float(point[1])), False) >= 0


def frame_features(
    keypoints: np.ndarray, box: tuple[float, float, float, float],
    shelves: Iterable[Zone], frame_wh: tuple[int, int],
) -> np.ndarray:
    """One frame of one person as :data:`N_FEATURES` numbers.

    Positions are relative to the person (centre of the box, in box heights),
    so the same movement looks the same near the camera and far from it.
    """
    pts = np.asarray(keypoints[:, :2], np.float32)
    conf = np.asarray(keypoints[:, 2], np.float32)
    ok = conf >= KP_MIN_CONF
    x1, y1, x2, y2 = box
    h = max(float(y2 - y1), 1.0)
    rel = (pts - np.array([(x1 + x2) / 2, (y1 + y2) / 2], np.float32)) / h
    rel[~ok] = 0.0
    out = np.zeros(N_FEATURES, np.float32)
    out[:34] = rel.ravel()
    out[34:51] = conf
    shelves = list(shelves)
    torso = _torso(pts, ok, box)
    pockets = _pockets(pts, ok, box)
    centre = torso.mean(axis=0)
    w, fh = frame_wh
    for k, wr in enumerate((L_WR, R_WR)):
        if not ok[wr]:
            out[_DIST + k] = 1.0  # unknown: "far from the torso"
            continue
        p = (float(pts[wr][0]), float(pts[wr][1]))
        out[_SHELF + k] = float(any(z.contains(p, w, fh) for z in shelves))
        out[_TORSO + k] = float(_inside(pts[wr], torso))
        out[_POCKET + k] = float(_inside(pts[wr], pockets))
        out[_DIST + k] = min(1.0, float(np.linalg.norm(pts[wr] - centre)) / h)
    return out


def resample(ts: np.ndarray, feats: np.ndarray, end: float) -> tuple[np.ndarray, int]:
    """The :data:`WINDOW` steps ending at ``end`` (each the last frame at or before it).

    Returns the window and how many real frames fall inside it.
    """
    step = WINDOW_SEC / WINDOW
    want = end - WINDOW_SEC + step * np.arange(1, WINDOW + 1)
    idx = np.clip(np.searchsorted(ts, want, side="right") - 1, 0, len(ts) - 1)
    real = int(np.count_nonzero((ts > end - WINDOW_SEC) & (ts <= end)))
    return feats[idx], real


def summary_features(windows: np.ndarray) -> np.ndarray:
    """Per-window statistics for XGBoost: ``(n, 5 * N_FEATURES + 8)``."""
    w = np.asarray(windows, np.float32)
    parts = [w.mean(1), w.std(1), w.min(1), w.max(1), w[:, -1] - w[:, 0]]
    for xi, yi in _WRIST_XY:  # how fast each hand moves
        speed = np.linalg.norm(np.diff(w[:, :, [xi, yi]], axis=1), axis=2)
        parts += [speed.mean(1, keepdims=True), speed.max(1, keepdims=True)]
    for k in range(2):  # share of steps on the torso / at the pockets after the hand was in the shelf
        touched = np.maximum.accumulate(w[:, :, _SHELF + k] > 0.5, axis=1)
        parts.append((touched & (w[:, :, _TORSO + k] > 0.5)).mean(1, keepdims=True))
        parts.append((touched & (w[:, :, _POCKET + k] > 0.5)).mean(1, keepdims=True))
    return np.concatenate(parts, axis=1)


# ---------------------------------------------------------------- models


class RuleScorer:
    """A hand from the shelf dips into the pockets and comes back out.

    The baseline for the exam (at :attr:`exam_threshold`); live it never
    alarms (:attr:`threshold` is above any score).
    """

    kind = "rule"
    exam_threshold = 0.75
    threshold = 1.01

    def predict(self, windows: np.ndarray) -> np.ndarray:
        steps_per_sec = WINDOW / WINDOW_SEC
        out = np.zeros(len(windows), np.float32)
        for i, win in enumerate(np.asarray(windows)):
            for k in range(2):
                shelf = win[:, _SHELF + k] > 0.5
                if not shelf.any():
                    continue
                at_pocket = (win[:, _POCKET + k] > 0.5) & ~shelf
                at_pocket[: int(np.argmax(shelf))] = False  # only after the shelf
                for start, end in _runs(at_pocket):
                    if end >= WINDOW:  # still there: carrying, or not finished yet
                        continue
                    sec = (end - start) / steps_per_sec
                    if sec <= RULE_MAX_SEC:
                        out[i] = max(out[i], min(1.0, sec / RULE_HOLD_SEC))
        return out


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """``(start, end)`` of each run of True (end exclusive)."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _lstm_net(n_features: int, hidden: int = 64):
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lstm = nn.LSTM(n_features, hidden, num_layers=2, batch_first=True, dropout=0.2)
            self.head = nn.Linear(2 * hidden, 1)

        def forward(self, x):  # (n, WINDOW, features) -> logits (n,)
            seq, _ = self.lstm(x)
            # The last step and the strongest moment anywhere in the window.
            return self.head(torch.cat([seq[:, -1], seq.max(dim=1).values], dim=1)).squeeze(-1)

    return Net()


class LSTMModel:
    kind = "lstm"

    def __init__(self, net: Any, mean: np.ndarray, std: np.ndarray, threshold: float = 0.5) -> None:
        self.net = net.eval()
        self.mean, self.std = mean.astype(np.float32), std.astype(np.float32)
        self.threshold = threshold

    def predict(self, windows: np.ndarray) -> np.ndarray:
        import torch

        x = (np.asarray(windows, np.float32) - self.mean) / self.std
        with torch.no_grad():
            return torch.sigmoid(self.net(torch.from_numpy(x))).numpy()

    def save(self, path: Path) -> None:
        import torch

        torch.save({"kind": "lstm", "features_version": FEATURES_VERSION, "n_features": N_FEATURES,
                    "state": self.net.state_dict(), "mean": torch.from_numpy(self.mean),
                    "std": torch.from_numpy(self.std), "threshold": float(self.threshold)}, path)

    @classmethod
    def load(cls, path: Path) -> LSTMModel:
        import torch

        ck = torch.load(path, map_location="cpu", weights_only=True)
        if ck.get("features_version") != FEATURES_VERSION:
            raise ValueError(f"{path} was trained on other features; train again")
        net = _lstm_net(int(ck["n_features"]))
        net.load_state_dict(ck["state"])
        return cls(net, ck["mean"].numpy(), ck["std"].numpy(), float(ck["threshold"]))


class XGBModel:
    kind = "xgb"

    def __init__(self, booster: Any, threshold: float = 0.5) -> None:
        self.booster = booster
        self.threshold = threshold

    def predict(self, windows: np.ndarray) -> np.ndarray:
        import xgboost as xgb

        return self.booster.predict(xgb.DMatrix(summary_features(windows))).astype(np.float32)

    def save(self, path: Path) -> None:
        self.booster.save_model(str(path))
        meta = {"features_version": FEATURES_VERSION, "threshold": float(self.threshold)}
        path.with_suffix(".meta.json").write_text(json.dumps(meta), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> XGBModel:
        import xgboost as xgb

        meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        if meta.get("features_version") != FEATURES_VERSION:
            raise ValueError(f"{path} was trained on other features; train again")
        booster = xgb.Booster()
        booster.load_model(str(path))
        return cls(booster, float(meta["threshold"]))


def load_model(path: str | Path):
    p = Path(path)
    return LSTMModel.load(p) if p.suffix == ".pt" else XGBModel.load(p)


_shared: dict[str, Any] = {}
_shared_lock = threading.Lock()


def get_model(pointer: Path = POINTER):
    """The switched-on trained model, or the rule; loaded once per process."""
    with _shared_lock:
        if "model" in _shared:
            return _shared["model"]
        model: Any = RuleScorer()
        cur = active(pointer)
        if cur is not None:
            try:
                model = load_model(cur["weights"])
                _console.print(f"[green]Shelf behaviour: {model.kind} model {cur['weights']}[/green]")
            except Exception as exc:  # noqa: BLE001 - the rule still works
                _console.print(f"[yellow]Shelf behaviour model {cur.get('weights')} failed ({exc}); "
                               "using the rule.[/yellow]")
        _shared["model"] = model
        return model


# ---------------------------------------------------------------- live log


class WindowLog:
    """Scored windows, saved in chunks: ``LIVE_DIR/<day>/<time>-<n>.npz``."""

    def __init__(self, root: Path = LIVE_DIR, chunk: int = 200, every_sec: float = 60.0) -> None:
        self.root = Path(root)
        self.chunk, self.every_sec = chunk, every_sec
        self._x: list[np.ndarray] = []
        self._meta: list[dict] = []
        self._lock = threading.Lock()
        self._flushed = time.monotonic()
        self._day, self._today = "", 0

    def add(self, window: np.ndarray, meta: dict) -> None:
        day = datetime.now().strftime("%Y-%m-%d")
        with self._lock:
            if day != self._day:
                self._day, self._today = day, 0
            if self._today >= MAX_PER_DAY and float(meta.get("score", 0)) < 0.5:
                return
            self._today += 1
            self._x.append(window.astype(np.float16))
            self._meta.append(meta)
            due = len(self._x) >= self.chunk or time.monotonic() - self._flushed >= self.every_sec
        if due:
            self.flush()

    def flush(self) -> None:
        with self._lock:
            if not self._x:
                return
            x, meta = np.stack(self._x), self._meta
            self._x, self._meta = [], []
            self._flushed = time.monotonic()
        now = datetime.now()
        day = self.root / now.strftime("%Y-%m-%d")
        try:
            day.mkdir(parents=True, exist_ok=True)
            path = day / f"{now.strftime('%H%M%S-%f')}-{len(meta)}.npz"
            np.savez_compressed(path, x=x, meta=np.array(json.dumps(meta)))
            self._prune(now)
        except OSError as exc:
            _console.print(f"[yellow]Could not save behaviour windows: {exc}[/yellow]")

    def _prune(self, now: datetime) -> None:
        for d in self.root.iterdir():
            try:
                if (now - datetime.strptime(d.name, "%Y-%m-%d")).days > KEEP_DAYS:
                    for f in d.glob("*.npz"):
                        f.unlink()
                    d.rmdir()
            except (ValueError, OSError):
                continue


_log: WindowLog | None = None


def shared_log() -> WindowLog:
    global _log
    with _shared_lock:
        if _log is None:
            _log = WindowLog()
        return _log


def read_live(root: Path = LIVE_DIR) -> tuple[np.ndarray, list[dict]]:
    """Every logged window and its ``{camera, camera_id, gid, ts, score, model}``."""
    xs, metas = [], []
    for f in sorted(Path(root).glob("*/*.npz")):
        try:
            with np.load(f) as z:
                x, meta = z["x"].astype(np.float32), json.loads(str(z["meta"]))
        except (OSError, ValueError, KeyError):
            continue
        if x.ndim == 3 and x.shape[1:] == (WINDOW, N_FEATURES) and len(meta) == len(x):
            xs.append(x)
            metas += meta
    return (np.concatenate(xs) if xs else np.zeros((0, WINDOW, N_FEATURES), np.float32)), metas


# ---------------------------------------------------------------- scenario


@dataclass
class _Person:
    ts: deque = field(default_factory=lambda: deque(maxlen=4 * WINDOW))
    feats: deque = field(default_factory=lambda: deque(maxlen=4 * WINDOW))
    shelf_at: float = -1e9
    frames: int = 0
    last_alert: float = -1e9
    last_log: float = -1e9


class ShelfBehaviorScenario:
    """``pocket`` from body keypoints at the shelves (replaces the 3D-CNN one)."""

    kind: ClassVar[str] = "pocket"
    zone_prefix: ClassVar[str] = "shelf"
    cooldown_sec: ClassVar[float] = 30.0
    #: Score a person's window on every Nth analysed frame.
    score_every: ClassVar[int] = 3
    def __init__(self, camera: str, zones: list[Zone], *, camera_id: str | None = None,
                 model: Any = None, log: Any = None, log_every_sec: float = 2.0,
                 threshold: float | None = None, score_every: int | None = None) -> None:
        """``log``: anything with ``add(window, meta)`` (a :class:`WindowLog`) gets
        each person's window at most every ``log_every_sec`` seconds, and every
        window that raised an alert."""
        self.camera, self.camera_id = camera, camera_id
        self.log_every_sec = log_every_sec
        if score_every is not None:
            self.score_every = max(1, int(score_every))
        self._shelves = [z for z in zones if z.name.lower().startswith(self.zone_prefix)]
        self._model = model if model is not None else get_model()
        self._log = log
        self._threshold = float(threshold if threshold is not None else self._model.threshold)
        self._people: dict[int, _Person] = {}

    def update(self, frame: np.ndarray, tracks: list[Track], ts: float) -> list[Event]:
        if not self._shelves:
            return []
        h, w = frame.shape[:2]
        due: list[tuple[int, np.ndarray]] = []
        for t in tracks:
            if t.keypoints is None:
                continue
            p = self._people.setdefault(t.track_id, _Person())
            feat = frame_features(t.keypoints, t.box, self._shelves, (w, h))
            p.ts.append(ts)
            p.feats.append(feat)
            p.frames += 1
            if feat[_SHELF] or feat[_SHELF + 1]:
                p.shelf_at = ts
            # Only people who reached into a shelf in this window are scored.
            if ts - p.shelf_at > WINDOW_SEC or p.frames % self.score_every:
                continue
            window, real = resample(np.fromiter(p.ts, float), np.stack(p.feats), ts)
            if real >= MIN_SAMPLES:
                due.append((t.track_id, window))
        if not due:
            self._forget(ts)
            return []
        scores = self._model.predict(np.stack([win for _, win in due]))
        events: list[Event] = []
        for (gid, win), score in zip(due, scores):
            p = self._people[gid]
            score = float(score)
            alert = score >= self._threshold and ts - p.last_alert >= self.cooldown_sec
            if self._log is not None and (alert or ts - p.last_log >= self.log_every_sec):
                p.last_log = ts
                self._log.add(win, {"camera": self.camera, "camera_id": self.camera_id, "gid": gid,
                                    "ts": ts, "score": round(score, 4), "model": self._model.kind})
            if not alert:
                continue
            p.last_alert = ts
            events.append(Event(
                kind=self.kind, camera=self.camera, ts=ts, track_id=gid, score=score,
                message=f"[{self.camera}] person #{gid} may have hidden a product ({score:.2f})",
                extra={"behavior_model": self._model.kind},
            ))
        self._forget(ts)
        return events

    def _forget(self, ts: float) -> None:
        if len(self._people) > 200:
            for gid in [g for g, p in self._people.items() if p.ts and ts - p.ts[-1] > 60]:
                del self._people[gid]


# ---------------------------------------------------------------- training


#: Too few labelled thefts and a model only memorises them.
MIN_POSITIVES = 20
VAL_SHARE = 0.25
#: A trained model must beat the rule's F1 by this much to be called better.
BETTER_BY = 0.02


def split_of(group: str) -> str:
    h = int(hashlib.sha1(group.encode("utf-8")).hexdigest()[:8], 16)
    return "val" if (h % 1000) < VAL_SHARE * 1000 else "train"


def scores(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    pred = p >= threshold
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4),
            "tp": tp, "fp": fp, "fn": fn, "threshold": round(float(threshold), 3)}


def _best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """The threshold with the best F1 on ``(y, p)``, kept between 0.5 and 0.95."""
    grid = np.linspace(0.5, 0.95, 10)
    return float(max(grid, key=lambda t: (scores(y, p, t)["f1"], t)))


def train_lstm(x: np.ndarray, y: np.ndarray, *, epochs: int = 40, seed: int = 0) -> LSTMModel:
    import torch

    torch.manual_seed(seed)
    mean = x.reshape(-1, x.shape[-1]).mean(0)
    std = x.reshape(-1, x.shape[-1]).std(0) + 1e-3
    net = _lstm_net(x.shape[-1])
    xt = torch.from_numpy(((x - mean) / std).astype(np.float32))
    yt = torch.from_numpy(y.astype(np.float32))
    pos = max(float(y.sum()), 1.0)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(y) - pos) / pos))
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    net.train()
    for _ in range(epochs):
        for idx in torch.randperm(len(yt)).split(64):
            opt.zero_grad()
            loss_fn(net(xt[idx]), yt[idx]).backward()
            opt.step()
    return LSTMModel(net, mean, std)


def train_xgb(x: np.ndarray, y: np.ndarray, *, seed: int = 0, rounds: int = 300) -> XGBModel:
    import xgboost as xgb

    pos = max(float(y.sum()), 1.0)
    params = {"objective": "binary:logistic", "eval_metric": "logloss", "max_depth": 4, "eta": 0.05,
              "subsample": 0.8, "colsample_bytree": 0.5, "scale_pos_weight": (len(y) - pos) / pos,
              "seed": seed, "nthread": 2}
    booster = xgb.train(params, xgb.DMatrix(summary_features(x), label=y), num_boost_round=rounds)
    return XGBModel(booster)


@dataclass
class Example:
    """A labelled window: ``label`` 1 = hid a product, 0 = normal."""

    window: np.ndarray
    label: int
    group: str  # one clip / person / take: never split between training and the exam
    source: str  # where the label came from (see :mod:`storeguard.behavior_data`)


class NotEnoughExamples(RuntimeError):
    pass


@dataclass
class Report:
    stamp: str
    candidate: str
    kind: str
    train: dict
    val: dict
    rule: dict
    models: dict
    better: bool

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=1), encoding="utf-8")


def train(
    examples: list[Example], *, kinds: tuple[str, ...] = ("lstm", "xgb"), epochs: int = 40,
    min_positives: int = MIN_POSITIVES, candidates_dir: Path = CANDIDATES,
    log: Callable[[str], None] = print,
) -> Report:
    """Train each model kind, compare them and the rule on the exam windows, save the best."""
    tr = [e for e in examples if split_of(e.group) == "train"]
    va = [e for e in examples if split_of(e.group) == "val"]
    count = lambda xs: {"windows": len(xs), "thefts": sum(e.label for e in xs)}  # noqa: E731
    log(f"Windows: {count(tr)} for training, {count(va)} for the exam.")
    if count(tr)["thefts"] < min_positives or count(va)["thefts"] < max(3, min_positives // 4):
        raise NotEnoughExamples(
            f"need at least {min_positives} thefts to train on and {max(3, min_positives // 4)} for the exam; "
            f"have {count(tr)['thefts']} and {count(va)['thefts']}. Confirm «Товар спрятан» incidents, or "
            "record staged ones (`storeguard behavior label`)."
        )
    xt, yt = np.stack([e.window for e in tr]), np.array([e.label for e in tr])
    xv, yv = np.stack([e.window for e in va]), np.array([e.label for e in va])
    rule = RuleScorer()
    results: dict[str, dict] = {"rule": scores(yv, rule.predict(xv), rule.exam_threshold)}
    trained: dict[str, Any] = {}
    for kind in kinds:
        log(f"Training {kind}…")
        model = train_lstm(xt, yt, epochs=epochs) if kind == "lstm" else train_xgb(xt, yt)
        model.threshold = _best_threshold(yt, model.predict(xt))
        trained[kind] = model
        results[kind] = scores(yv, model.predict(xv), model.threshold)
    best = max(trained, key=lambda k: results[k]["f1"])
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    Path(candidates_dir).mkdir(parents=True, exist_ok=True)
    path = Path(candidates_dir) / f"behavior-{stamp}-{best}{'.pt' if best == 'lstm' else '.json'}"
    trained[best].save(path)
    report = Report(stamp=stamp, candidate=str(path), kind=best, train=count(tr), val=count(va),
                    rule=results["rule"], models={k: results[k] for k in trained},
                    better=results[best]["f1"] >= results["rule"]["f1"] + BETTER_BY)
    report.save(_report_path(path))
    return report


# ---------------------------------------------------------------- switching


class SwitchError(RuntimeError):
    pass


def _report_path(weights: Path) -> Path:
    return weights.with_name(weights.name.split(".")[0] + ".report.json")


def active(pointer: Path = POINTER) -> dict | None:
    try:
        return json.loads(Path(pointer).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def candidates(folder: Path = CANDIDATES) -> list[dict]:
    out = []
    for rep in sorted(Path(folder).glob("behavior-*.report.json"), reverse=True):
        try:
            out.append(json.loads(rep.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return out


def use(weights: str | Path, *, force: bool = False, pointer: Path = POINTER) -> dict:
    p = Path(weights)
    if not p.is_file():
        raise SwitchError(f"{p} not found")
    try:
        report = json.loads(_report_path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        report = None
    if not force and (report is None or not report.get("better")):
        raise SwitchError("its exam did not beat the rule — train on more examples, or pass --force")
    load_model(p)  # refuse a file that doesn't load
    entry = {"weights": str(p), "previous": active(pointer), "report": report,
             "at": datetime.now().isoformat(timespec="seconds")}
    Path(pointer).parent.mkdir(parents=True, exist_ok=True)
    Path(pointer).write_text(json.dumps(entry, ensure_ascii=False, indent=1), encoding="utf-8")
    return entry


def rollback(pointer: Path = POINTER) -> dict | None:
    cur = active(pointer)
    if cur is None:
        return None
    prev = cur.get("previous")
    if prev is None:
        Path(pointer).unlink(missing_ok=True)
    else:
        Path(pointer).write_text(json.dumps(prev, ensure_ascii=False, indent=1), encoding="utf-8")
    return prev
