"""Faces: the best photo of each person's face, and whose face it is.

* :class:`FaceDetector` — YuNet (OpenCV Zoo, MIT licence) through
  ``cv2.FaceDetectorYN``: face box, 5 landmarks and a score.
* :class:`FaceEmbedder` — AuraFace (``glintr100.onnx``, Apache-2.0, an
  ArcFace-style ResNet100) through ONNX Runtime: one 512-number vector per
  face; two photos of one person give vectors pointing the same way.
* :func:`face_quality` — how good a shot is for showing and recognising:
  size, sharpness, how frontal, detector score.
* :class:`FaceWatch` — one per store. Cameras :meth:`~FaceWatch.offer` the
  people they track (cheap: a crop of the head area is queued); a background
  thread finds the face, keeps each person's best shot and compares it with
  the employees' faces (→ "this is staff") and the stop-list (→ an alert).

Both models allow commercial use — unlike the popular InsightFace
(buffalo_l, SCRFD) and AdaFace weights, which are non-commercial. They are
downloaded once into ``models/faces/`` (checked against their SHA-256).

Ceiling cameras see faces small and from above: aisle cameras give few
usable faces, the door and the register give most. Every face is optional —
without one an incident is still raised, just without the photo.
"""

from __future__ import annotations

import hashlib
import os
import queue
import threading
import urllib.request
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from rich.console import Console

_console = Console(stderr=True)

MODELS_DIR = Path("models/faces")
#: name -> (url, sha256, size in bytes)
MODEL_FILES = {
    "face_detection_yunet_2026may.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
        "face_detection_yunet_2026may.onnx",
        "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0",
        229_738,
    ),
    "glintr100.onnx": (
        "https://huggingface.co/fal/AuraFace-v1/resolve/main/glintr100.onnx",
        "a7933ea5330113b01c9b60351d8f4c33003f145d8470ac5f0e52ee2effe25c60",
        260_694_151,
    ),
}
DETECTOR_FILE = "face_detection_yunet_2026may.onnx"
EMBEDDER_FILE = "glintr100.onnx"

#: Where ArcFace-style models expect the 5 landmarks on a 112x112 face
#: (viewer's left eye, right eye, nose tip, left and right mouth corner).
ARCFACE_DST = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float32,
)

#: Faces narrower than this (pixels of the camera frame) are ignored.
MIN_FACE_PX = 20
#: ...and narrower than this are kept as a photo but not recognised.
MIN_EMBED_PX = 28
#: A new shot replaces the kept one only if it is this much better.
IMPROVE_BY = 1.08
#: Cosine similarity for "this is employee X" / "this is someone on the stop-list".
STAFF_FACE_THRESHOLD = 0.42
STOPLIST_THRESHOLD = 0.45
#: A face must be at least this good to say whose it is (staff or stop-list)
#: or to become a reference face. Blurry, small or turned faces resemble
#: strangers too easily: a stranger taken for an employee would skip the
#: exit check, and their theft would be reported under that employee's name.
MATCH_MIN_QUALITY = 0.35
#: Each person's head area is looked at about this often (seconds).
OFFER_EVERY_SEC = 0.5
#: ...and much less often once their face is already very good.
OFFER_EVERY_GOOD_SEC = 3.0
GOOD_ENOUGH = 0.85
#: A face counts only on the person's head. With a pose model, one of the
#: person's head points (nose, eyes, ears) at least this sure must lie on
#: the face (or within HEAD_MARGIN of its size around it). The face
#: detector is just as sure of a face in a video on a phone, or of a fist,
#: as of a real one: on the overhead register cameras those won the
#: incident photo (9 of 32 on 2026-12-24/25).
HEAD_POINT_CONF = 0.3
HEAD_MARGIN = 0.25
#: ...and a face inside a phone (found this sure, in the last PHONE_MEMORY_SEC)
#: is a video. Lower than the "on the phone" threshold: a phone held still,
#: screen up, is found at 0.15-0.25 in some frames (CAM 05 replay).
PHONE_CONF = 0.15
PHONE_MEMORY_SEC = 2.0
#: A face this sure to be an employee's, and this good, is kept as one more
#: of their reference faces: the owner uploads one photo, the store's own
#: cameras add their angles and light. Strict: a stranger kept would spread.
LEARN_FACE_SIM = 0.55
LEARN_FACE_QUALITY = 0.6
#: ...only when unlike those they have (a new angle), at most this many.
LEARN_FACE_DISTINCT = 0.85
LEARN_FACE_MAX = 10
#: Not only a person's best shot is compared with the employees: from a
#: ceiling camera one shot in ten is clear enough to tell who it is, and the
#: best-looking one is often not that one. 2026-12-25, all 16 cameras: two
#: shots of one person seconds apart were 0.22-0.40 alike (median), the best
#: tenth 0.6+; matching the best shot only, 2 of 11 employees were named.
#: Other clear shots are checked at most this often per person (an embedding
#: takes ~180 ms on the store PC's CPU)...
EXTRA_CHECK_EVERY_SEC = 2.0
#: ...and they name an employee only when this many of the person's last
#: STAFF_WINDOW clear shots agree: a customer's one lookalike shot must not
#: make them staff (staff skip the exit check).
STAFF_VOTES = 4
STAFF_WINDOW = 20
#: Extra checks wait while this many offers are queued (the queue holds 48).
EXTRA_MAX_BACKLOG = 8
#: People unseen this long are forgotten (their best shot goes with them).
FORGET_AFTER_SEC = 900.0
#: A stop-list person raises one alert per this many seconds at most.
STOPLIST_REPEAT_SEC = 3600.0


def enabled() -> bool:
    """Faces are on unless ``STOREGUARD_FACES=0``."""
    return os.environ.get("STOREGUARD_FACES", "1").strip().lower() not in ("0", "false", "no", "off")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_models(models_dir: Path = MODELS_DIR, download: bool = True) -> bool:
    """Make sure both model files are present (downloading them if allowed).

    Returns ``False`` (and logs why) when a file is missing and can't be
    fetched; the rest of the app runs as before, just without faces.
    """
    models_dir = Path(models_dir)
    for name, (url, sha, size) in MODEL_FILES.items():
        path = models_dir / name
        if path.is_file() and path.stat().st_size == size:
            continue
        if not download:
            return False
        try:
            models_dir.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(path.suffix + ".part")
            _console.log(f"Faces: downloading {name} ({size / 1e6:.1f} MB)…")
            with urllib.request.urlopen(url, timeout=60) as resp, part.open("wb") as out:  # noqa: S310 - fixed https URLs
                while chunk := resp.read(1 << 20):
                    out.write(chunk)
            if _sha256(part) != sha:
                part.unlink(missing_ok=True)
                _console.log(f"[red]Faces: {name} did not match its checksum; not used.[/red]")
                return False
            part.replace(path)
        except Exception as exc:  # noqa: BLE001 - faces are optional
            _console.log(
                f"[yellow]Faces: could not download {name} ({exc}). Put it into "
                f"{models_dir}/ by hand to turn face recognition on.[/yellow]"
            )
            return False
    return True


# ---------------------------------------------------------------- models


@dataclass
class Face:
    """One face found in an image (pixels of that image)."""

    box: tuple[float, float, float, float]  # x, y, w, h
    landmarks: np.ndarray  # (5, 2)
    score: float


class FaceDetector:
    """YuNet. Thread-safe (one lock: ``cv2.FaceDetectorYN`` is not)."""

    def __init__(self, path: str | Path, score: float = 0.6) -> None:
        self._det = cv2.FaceDetectorYN.create(str(path), "", (320, 320), score, 0.3, 50)
        self._lock = threading.Lock()

    def detect(self, image: np.ndarray) -> list[Face]:
        h, w = image.shape[:2]
        if h < 10 or w < 10:
            return []
        with self._lock:
            self._det.setInputSize((w, h))
            _, rows = self._det.detect(image)
        if rows is None:
            return []
        return [
            Face(box=tuple(float(v) for v in r[:4]), landmarks=r[4:14].reshape(5, 2).astype(np.float32),
                 score=float(r[14]))
            for r in rows
        ]


class FaceEmbedder:
    """AuraFace: aligned 112x112 face -> L2-normalised 512-d vector."""

    def __init__(self, path: str | Path, threads: int = 2) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name

    def embed(self, aligned_bgr: np.ndarray) -> np.ndarray:
        """One face (and its mirror image, averaged: steadier on poor faces)."""
        rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        x = (rgb - 127.5) / 127.5
        x = x.transpose(2, 0, 1)
        out = [self._session.run(None, {self._input: v[None]})[0][0] for v in (x, x[:, :, ::-1].copy())]
        vec = out[0] + out[1]
        return (vec / max(float(np.linalg.norm(vec)), 1e-12)).astype(np.float32)


def align(image: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """Warp a face so its eyes, nose and mouth sit where the embedder expects."""
    m, _ = cv2.estimateAffinePartial2D(landmarks.astype(np.float32), ARCFACE_DST, method=cv2.LMEDS)
    if m is None:
        m = cv2.getAffineTransform(landmarks[:3].astype(np.float32), ARCFACE_DST[:3])
    return cv2.warpAffine(image, m, (112, 112), borderValue=0)


def face_quality(image: np.ndarray, face: Face, scale: float = 1.0) -> float:
    """0..1: how good this shot is to show and to recognise.

    ``scale``: how much ``image`` was enlarged from the camera frame (the
    size criterion counts camera pixels, not upscaled ones).
    """
    x, y, w, h = face.box
    width = w / scale
    size_q = float(np.clip((width - MIN_FACE_PX) / (90 - MIN_FACE_PX), 0, 1))
    lm = face.landmarks
    eye_l, eye_r, nose = lm[0], lm[1], lm[2]
    eye_dist = float(np.linalg.norm(eye_r - eye_l))
    if eye_dist < 1:
        return 0.0
    mid = (eye_l + eye_r) / 2
    yaw = abs(float(nose[0] - mid[0])) / eye_dist  # 0 frontal, ~0.5 profile
    drop = float(nose[1] - mid[1]) / eye_dist  # ~0.6 frontal; small: seen from above
    roll = abs(float(np.degrees(np.arctan2(eye_r[1] - eye_l[1], eye_r[0] - eye_l[0]))))
    frontal_q = (
        float(np.clip(1 - yaw / 0.45, 0, 1))
        * float(np.clip(drop / 0.45, 0, 1))
        * float(np.clip(1 - max(0.0, roll - 15) / 30, 0, 1))
    )
    x0, y0 = max(0, int(x)), max(0, int(y))
    crop = image[y0:int(y + h), x0:int(x + w)]
    if crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(cv2.resize(crop, (64, 64)), cv2.COLOR_BGR2GRAY)
    sharp_q = float(np.clip(cv2.Laplacian(gray, cv2.CV_32F).var() / 250.0, 0, 1))
    q = (0.35 * size_q + 0.2 * sharp_q + 0.45 * frontal_q) * min(1.0, face.score / 0.9)
    return round(float(np.clip(q, 0, 1)), 3)


def on_head(
    face: Face, scale: float, origin: tuple[int, int],
    keypoints: np.ndarray | None, phones: list | tuple = (),
) -> bool:
    """Is this face (pixels of the head crop at ``origin``, enlarged ``scale``
    times) a real one: on the person's head, not a video on a phone?"""
    x, y, w, h = face.box
    fx, fy, fw, fh = origin[0] + x / scale, origin[1] + y / scale, w / scale, h / scale
    cx, cy = fx + fw / 2, fy + fh / 2
    for px1, py1, px2, py2 in phones:
        mx, my = 0.15 * (px2 - px1), 0.15 * (py2 - py1)
        if px1 - mx <= cx <= px2 + mx and py1 - my <= cy <= py2 + my:
            return False
    if keypoints is None or len(keypoints) < 5:
        return True  # no pose model: nothing to check against
    m = HEAD_MARGIN
    return any(
        s >= HEAD_POINT_CONF
        and fx - m * fw <= kx <= fx + (1 + m) * fw
        and fy - m * fh <= ky <= fy + (1 + m) * fh
        for kx, ky, s in keypoints[:5]  # nose, eyes, ears (COCO order)
    )


def _face_jpeg(image: np.ndarray, face: Face, max_side: int = 200) -> bytes | None:
    """The head around a face (some hair and chin), as a small JPEG."""
    x, y, w, h = face.box
    cx, cy, side = x + w / 2, y + h / 2, max(w, h) * 1.7
    x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    x1, y1 = int(min(image.shape[1], cx + side / 2)), int(min(image.shape[0], cy + side / 2))
    crop = image[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    k = max_side / max(crop.shape[:2])
    if k < 1:
        crop = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    elif k > 1:
        crop = cv2.resize(crop, None, fx=min(k, 3.0), fy=min(k, 3.0), interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return buf.tobytes() if ok else None


class FaceModels:
    """Detector + embedder, loaded once per process and shared by every store."""

    def __init__(self, detector: FaceDetector, embedder: FaceEmbedder) -> None:
        self.detector = detector
        self.embedder = embedder

    def from_photo(self, jpeg: bytes) -> tuple[np.ndarray, bytes, float] | None:
        """The largest face of an uploaded photo: ``(embedding, face JPEG, quality)``."""
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return None
        # YuNet finds faces of ~10-300 px: shrink big photos, try a few sizes.
        for long_side in (640, 1024, 320):
            k = min(1.0, long_side / max(img.shape[:2]))
            small = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img
            faces = self.detector.detect(small)
            if faces:
                face = max(faces, key=lambda f: f.box[2] * f.box[3])
                if face.box[2] < MIN_EMBED_PX:
                    continue
                return (
                    self.embedder.embed(align(small, face.landmarks)),
                    _face_jpeg(small, face) or b"",
                    face_quality(small, face),
                )
        return None


_models: FaceModels | None = None
_models_state = "idle"  # idle | loading | ready | failed
_models_lock = threading.Lock()


def models_state() -> str:
    return _models_state


def get_models(wait: bool = False, models_dir: Path = MODELS_DIR) -> FaceModels | None:
    """The shared models, loading (and first downloading) them in the background.

    Returns ``None`` until they are ready, so a camera never waits for a
    261 MB download; ``wait=True`` loads in the caller's thread instead.
    """
    global _models_state
    with _models_lock:
        if _models is not None or _models_state == "failed" or not enabled():
            return _models
        if _models_state == "loading":
            return None
        _models_state = "loading"
    if wait:
        _load(models_dir)
        return _models
    threading.Thread(target=_load, args=(models_dir,), name="faces-load", daemon=True).start()
    return None


def _load(models_dir: Path) -> None:
    global _models, _models_state
    try:
        # Check the runtime before a 261 MB download it couldn't use (the
        # cloud image ships without the detection stack).
        import onnxruntime  # noqa: F401

        if not ensure_models(models_dir):
            _models_state = "failed"
            return
        _models = FaceModels(
            FaceDetector(Path(models_dir) / DETECTOR_FILE),
            FaceEmbedder(Path(models_dir) / EMBEDDER_FILE),
        )
        _models_state = "ready"
        _console.log("[green]Faces: YuNet + AuraFace loaded.[/green]")
    except Exception as exc:  # noqa: BLE001 - faces are optional
        _models_state = "failed"
        _console.log(f"[yellow]Faces: could not load the models ({exc}); running without faces.[/yellow]")


# ---------------------------------------------------------------- per store


@dataclass
class FaceShot:
    """The best face seen so far of one person."""

    jpeg: bytes
    quality: float
    width: float  # face width in camera pixels
    camera: str
    ts: float
    embedding: np.ndarray | None = None


@dataclass
class StopHit:
    """A stop-list person was seen: raised as an incident by that camera."""

    camera: str
    gid: int
    ts: float
    entry_id: str
    note: str
    similarity: float
    shot: FaceShot


@dataclass
class _Person:
    last_offer: float = -1e9
    last_seen: float = 0.0
    best: FaceShot | None = None
    staff_id: str | None = None
    #: Whose face each of the last clear shots was (employee id or None).
    recent: deque = field(default_factory=lambda: deque(maxlen=STAFF_WINDOW))
    last_extra: float = -1e9
    stop_alerted: dict = field(default_factory=dict)  # entry id -> ts
    #: Callbacks wanting a better face later (incidents raised before one).
    watchers: list = field(default_factory=list)  # [(until_ts, callback)]


@dataclass
class _Gallery:
    ids: list[str]
    names: list[str]
    owner: np.ndarray  # (n,) index into ids for each row
    bank: np.ndarray  # (n, 512)

    @classmethod
    def build(cls, items: list[tuple[str, str, list]]) -> _Gallery:
        ids, names, owner, rows = [], [], [], []
        for item_id, name, vectors in items:
            vecs = [np.asarray(v, dtype=np.float32) for v in vectors if v is not None and len(v)]
            if not vecs:
                continue
            ids.append(item_id)
            names.append(name)
            for v in vecs:
                owner.append(len(ids) - 1)
                rows.append(v / max(float(np.linalg.norm(v)), 1e-12))
        bank = np.stack(rows) if rows else np.zeros((0, 512), np.float32)
        return cls(ids, names, np.asarray(owner, dtype=np.int32), bank)

    def match(self, vec: np.ndarray) -> tuple[str, str, float] | None:
        if not len(self.bank) or self.bank.shape[1] != vec.shape[0]:
            return None
        sims = self.bank @ vec
        i = int(np.argmax(sims))
        k = int(self.owner[i])
        return self.ids[k], self.names[k], float(sims[i])


class FaceWatch:
    """Best face per person of one store, matched against staff and the stop-list.

    Args:
        models: Shared :class:`FaceModels`, or a callable returning them once
            loaded (``None`` until then — offers are ignored meanwhile).
        on_staff: ``(gid, employee_id, name, ts)``, each time a face is an employee's.
        sync: Process offers in the caller's thread (tests).
    """

    def __init__(
        self,
        models: FaceModels | Callable[[], FaceModels | None] | None,
        on_staff: Callable[[int, str, str, float], None] | None = None,
        sync: bool = False,
    ) -> None:
        self._models = models
        self.on_staff = on_staff
        self._sync = sync
        self._people: dict[int, _Person] = {}
        self._staff = _Gallery.build([])
        self._stop = _Gallery.build([])
        #: Employees from the cloud config, and faces learned from the cameras.
        self._staff_cfg: list[tuple[str, str, list]] = []
        self._learned_faces: dict[str, list[np.ndarray]] = {}
        self._hits: list[StopHit] = []
        self._lock = threading.Lock()
        self._queue: queue.Queue = queue.Queue(maxsize=48)
        self._thread: threading.Thread | None = None
        self._closing = threading.Event()

    # -- galleries --

    def load(self, cfg: dict | None) -> None:
        """``{"employees": [{"id", "name", "embeddings"}], "stoplist": [{"id", "note", "embedding"}]}``."""
        cfg = cfg or {}
        staff_cfg = [(e["id"], e.get("name", ""), list(e.get("embeddings") or []))
                     for e in cfg.get("employees") or []]
        stop = _Gallery.build(
            [(s["id"], s.get("note", ""), [s.get("embedding")]) for s in cfg.get("stoplist") or []]
        )
        with self._lock:
            self._staff_cfg, self._stop = staff_cfg, stop
            self._rebuild_staff()

    def _rebuild_staff(self) -> None:
        """Employees' photos plus the faces learned for them (lock held).

        A learned face must be like a photo the owner gave (or a card they
        accepted), not only like another learned one: such chains drift. On
        2026-12-25 four of one employee's five were 0.34-0.44 like her photo.
        """
        for i, _, vecs in self._staff_cfg:
            if i in self._learned_faces:
                own = _Gallery.build([(i, "", vecs)])
                self._learned_faces[i] = [
                    f for f in self._learned_faces[i] if (m := own.match(f)) is not None and m[2] >= LEARN_FACE_SIM]
        self._staff = _Gallery.build(
            [(i, n, vecs + self._learned_faces.get(i, [])) for i, n, vecs in self._staff_cfg]
        )

    def _learn_face(self, employee_id: str, emb: np.ndarray) -> None:
        """Keep a clear, sure face of an employee as a reference (lock held)."""
        g = self._staff
        if employee_id not in g.ids:
            return
        rows = g.bank[g.owner == g.ids.index(employee_id)]
        if len(rows) and float(np.max(rows @ emb)) >= LEARN_FACE_DISTINCT:
            return  # like one they have
        kept = self._learned_faces.get(employee_id, [])
        self._learned_faces[employee_id] = (kept + [emb.astype(np.float32)])[-LEARN_FACE_MAX:]
        self._rebuild_staff()

    def export_learned(self) -> dict:
        """Faces learned for employees, to keep across a restart (JSON-able)."""
        with self._lock:
            return {i: [[round(float(x), 5) for x in v] for v in vs] for i, vs in self._learned_faces.items() if vs}

    def import_learned(self, data: dict) -> None:
        with self._lock:
            self._learned_faces = {
                i: [np.asarray(v, dtype=np.float32) for v in vs][-LEARN_FACE_MAX:] for i, vs in (data or {}).items()
            }
            self._rebuild_staff()

    @property
    def models(self) -> FaceModels | None:
        m = self._models
        return m() if callable(m) else m

    # -- camera side (cheap) --

    def offer(
        self, camera: str, gid: int, frame: np.ndarray,
        box: tuple[float, float, float, float], ts: float,
        keypoints: np.ndarray | None = None,
        phones: list[tuple[float, float, float, float]] | tuple = (),
    ) -> None:
        """A camera sees person ``gid`` at ``box`` (x1, y1, x2, y2 of ``frame``).

        ``keypoints``: the person's 17 pose points ``(x, y, score)`` in frame
        pixels, if the detector gives them; ``phones``: phone boxes seen
        lately. A face must sit on the head and not on a phone (:func:`on_head`).
        """
        with self._lock:
            p = self._people.get(gid)
            if p is None:
                p = self._people[gid] = _Person()
            p.last_seen = ts
            every = OFFER_EVERY_GOOD_SEC if p.best and p.best.quality >= GOOD_ENOUGH else OFFER_EVERY_SEC
            if ts - p.last_offer < every:
                return
            p.last_offer = ts
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        if bh < 2 * MIN_FACE_PX or bw < MIN_FACE_PX:
            return
        # The head is at the top of the box (cameras hang high).
        hx0, hx1 = max(0, int(x1 - 0.1 * bw)), min(frame.shape[1], int(x2 + 0.1 * bw))
        hy0 = max(0, int(y1 - 0.05 * bh))
        hy1 = min(frame.shape[0], int(y1 + max(0.45 * bh, 1.6 * min(bw, bh) * 0.6)))
        head = frame[hy0:hy1, hx0:hx1]
        if head.size == 0:
            return
        kp = None if keypoints is None else np.asarray(keypoints, np.float32).copy()
        item = (camera, gid, head.copy(), (hx0, hy0), ts, kp, list(phones))
        if self._sync:
            self._process(*item)
            return
        self._ensure_thread()
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            pass  # busy: the next offer comes in half a second

    def best(self, gid: int) -> FaceShot | None:
        with self._lock:
            p = self._people.get(gid)
            return p.best if p else None

    def watch(self, gid: int, until_ts: float, callback: Callable[[FaceShot], None]) -> None:
        """Call ``callback(shot)`` whenever ``gid`` gets a better face before ``until_ts``."""
        with self._lock:
            p = self._people.setdefault(gid, _Person())
            p.watchers.append((until_ts, callback))

    def take_hits(self, camera: str) -> list[StopHit]:
        """Stop-list sightings on ``camera``, each returned once."""
        with self._lock:
            mine = [h for h in self._hits if h.camera == camera]
            if mine:
                self._hits = [h for h in self._hits if h.camera != camera]
            return mine

    # -- worker --

    def _ensure_thread(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._run, name="faces", daemon=True)
            self._thread.start()

    def close(self) -> None:
        self._closing.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass

    def _run(self) -> None:
        while not self._closing.is_set():
            item = self._queue.get()
            if item is None:
                return
            try:
                self._process(*item)
            except Exception as exc:  # noqa: BLE001 - never stop the faces thread
                _console.log(f"[yellow]Faces: {exc}[/yellow]")

    def _process(
        self, camera: str, gid: int, head: np.ndarray, origin, ts: float,
        keypoints: np.ndarray | None = None, phones: list | tuple = (),
    ) -> None:
        models = self.models
        if models is None:
            return
        # Small heads are enlarged: YuNet's own smallest faces are ~10 px.
        scale = 1.0
        if max(head.shape[:2]) < 200:
            scale = min(3.0, 200 / max(head.shape[:2]))
            head = cv2.resize(head, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        faces = [f for f in models.detector.detect(head)
                 if f.box[2] / scale >= MIN_FACE_PX and on_head(f, scale, origin, keypoints, phones)]
        if not faces:
            return
        face = max(faces, key=lambda f: f.score * f.box[2] * f.box[3])
        q = face_quality(head, face, scale)
        width = face.box[2] / scale
        with self._lock:
            p = self._people.setdefault(gid, _Person())
            if p.best is not None and q < p.best.quality * IMPROVE_BY:
                # Not their best shot, but maybe the one that shows who it is.
                extra = (
                    width >= MIN_EMBED_PX and q >= MATCH_MIN_QUALITY and len(self._staff.bank)
                    and ts - p.last_extra >= EXTRA_CHECK_EVERY_SEC
                    and (p.staff_id is None or q >= LEARN_FACE_QUALITY)
                    # Behind with the offers: best shots (incident photos,
                    # the stop-list) first.
                    and self._queue.qsize() < EXTRA_MAX_BACKLOG
                )
                if extra:
                    p.last_extra = ts
            else:
                extra = None
        if extra is not None:
            if extra:
                self._check_staff(gid, models.embedder.embed(align(head, face.landmarks)), q, ts)
            return
        jpeg = _face_jpeg(head, face)
        if jpeg is None:
            return
        emb = models.embedder.embed(align(head, face.landmarks)) if width >= MIN_EMBED_PX else None
        shot = FaceShot(jpeg=jpeg, quality=q, width=round(width, 1), camera=camera, ts=ts, embedding=emb)
        with self._lock:
            p = self._people.setdefault(gid, _Person())
            if p.best is not None and q < p.best.quality * IMPROVE_BY:
                return  # another camera's better shot won meanwhile
            if p.best is not None and emb is None and p.best.embedding is not None:
                shot.embedding = p.best.embedding  # keep a usable vector
            p.best = shot
            watchers = [cb for until, cb in p.watchers if ts <= until]
            p.watchers = [(u, cb) for u, cb in p.watchers if ts <= u]
            clear = emb is not None and q >= MATCH_MIN_QUALITY
            staff_hit = self._staff.match(emb) if clear else None
            stop_hit = self._stop.match(emb) if clear else None
            new_staff = None
            if clear:
                sure = staff_hit is not None and staff_hit[2] >= STAFF_FACE_THRESHOLD
                p.recent.append(staff_hit[0] if sure else None)
            if staff_hit is not None and staff_hit[2] >= LEARN_FACE_SIM and q >= LEARN_FACE_QUALITY:
                self._learn_face(staff_hit[0], emb)
            if staff_hit is not None and staff_hit[2] >= STAFF_FACE_THRESHOLD:
                p.staff_id = staff_hit[0]
                new_staff = staff_hit  # told every time: it is them now, in these clothes
            if (
                stop_hit is not None
                and stop_hit[2] >= STOPLIST_THRESHOLD
                and p.staff_id is None
                and ts - p.stop_alerted.get(stop_hit[0], -1e9) >= STOPLIST_REPEAT_SEC
            ):
                p.stop_alerted[stop_hit[0]] = ts
                self._hits.append(StopHit(camera, gid, ts, stop_hit[0], stop_hit[1], round(stop_hit[2], 3), shot))
            self._forget(ts)
        if new_staff is not None and self.on_staff is not None:
            self.on_staff(gid, new_staff[0], new_staff[1], ts)
        for cb in watchers:
            try:
                cb(shot)
            except Exception as exc:  # noqa: BLE001
                _console.log(f"[yellow]Faces: incident face update failed: {exc}[/yellow]")

    def _check_staff(self, gid: int, emb: np.ndarray, q: float, ts: float) -> None:
        """A clear shot that is not the person's best: whose face is it?"""
        named = None
        with self._lock:
            p = self._people.get(gid)
            if p is None:
                return
            hit = self._staff.match(emb)
            sure = hit is not None and hit[2] >= STAFF_FACE_THRESHOLD
            p.recent.append(hit[0] if sure else None)
            if not sure:
                return
            if p.staff_id is None and sum(1 for e in p.recent if e == hit[0]) >= STAFF_VOTES:
                p.staff_id = hit[0]
            if p.staff_id == hit[0]:
                named = hit
            if p.staff_id == hit[0] and hit[2] >= LEARN_FACE_SIM and q >= LEARN_FACE_QUALITY:
                self._learn_face(hit[0], emb)
        if named is not None and self.on_staff is not None:
            self.on_staff(gid, named[0], named[1], ts)

    def unname(self, gid: int) -> None:
        """``gid`` is not the employee they were taken for: look again."""
        with self._lock:
            p = self._people.get(gid)
            if p is not None:
                p.staff_id = None
                p.recent.clear()

    def _forget(self, ts: float) -> None:
        if len(self._people) < 300:
            return
        for gid in [g for g, p in self._people.items() if ts - p.last_seen > FORGET_AFTER_SEC]:
            del self._people[gid]
