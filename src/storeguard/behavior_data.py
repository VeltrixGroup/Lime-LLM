"""Training windows for the shelf behaviour model, from the store computer's own data.

Three sources, all on the store PC already or filled as the cameras run:

1. **Incident clips** the panel keeps (``data/events``). ``storeguard behavior
   dataset`` runs the pose model + ByteTrack over each clip and cuts the same
   45-step windows the live check scores, using that camera's «shelf…» zones
   from the panel (cached in :data:`CLIPS_DIR`; a clip is redone when its
   camera's shelf zones change). Labels come from the owner's review when
   training starts, so reviewing more incidents improves the next training:

   * «Товар спрятан» / «Сотрудник спрятал товар» **confirmed** → theft: the
     windows at the moment of the alert of the person scoring highest there;
   * the same, **false alarm** → normal (the most useful kind: what fooled it);
   * anything else (mostly «Попытка выноса» clips) → a pool of ordinary
     shelf visits, used as normal (thefts are a tiny share of shelf visits),
     except clips whose incident was confirmed. Windows the hand-written rule
     scores high stay in: people carrying goods at the waist are exactly what
     the model must learn is normal.

2. **Staged clips**: ``datasets/behavior/staged/theft/<camera>/*.mp4`` and
   ``.../normal/<camera>/*.mp4`` — short takes (5–15 s, one person) of staff
   hiding a product, or shopping normally, saved from the recorder. ``<camera>``
   is the camera's name in the panel or its IP address (for its shelf zones).

3. **Live windows** the cameras log (:data:`storeguard.behavior.LIVE_DIR`),
   labelled by reviewed incidents of the same person, or by
   ``storeguard behavior label`` time ranges (a take staged on a live camera).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from storeguard.behavior import (
    LIVE_DIR,
    N_FEATURES,
    WINDOW,
    WINDOW_SEC,
    Example,
    RuleScorer,
    ShelfBehaviorScenario,
    read_live,
)
from storeguard.geometry import Zone

CLIPS_DIR = Path("datasets/behavior/clips")
STAGED_DIR = Path("datasets/behavior/staged")
LABELS_FILE = Path("datasets/behavior/labels.json")
#: One window per person every this many seconds of a clip.
CLIP_STEP_SEC = 0.5
#: Alert windows sit at the end of an incident clip (it is the 15 s before it).
ALERT_TAIL_SEC = WINDOW_SEC + 2.0
#: A live window a *trained* model scored this high is never assumed normal
#: (it raised an alarm; its incident's review labels it instead).
SUSPECT_SCORE = 0.5
CONCEAL_KINDS = ("pocket", "staff_conceal")
_SKIP_KINDS = ("camera_offline",)


# ---------------------------------------------------------------- clips -> windows


class _Collect:
    def __init__(self) -> None:
        self.x: list[np.ndarray] = []
        self.meta: list[dict] = []

    def add(self, window: np.ndarray, meta: dict) -> None:
        self.x.append(window.astype(np.float16))
        self.meta.append({"gid": meta["gid"], "ts": round(float(meta["ts"]), 3),
                          "score": meta["score"]})


def windows_from_video(path: str | Path, zones: list[Zone], tracker: Any) -> dict:
    """Run the tracker over a video and cut a window per person every :data:`CLIP_STEP_SEC`.

    Window ``ts`` is seconds from the start; ``score`` is the rule's.
    """
    import cv2

    tracker.reset()
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 <= fps <= 60 else 8.0
    sink = _Collect()
    sc = ShelfBehaviorScenario("clip", zones, model=RuleScorer(), log=sink,
                               log_every_sec=CLIP_STEP_SEC, threshold=2.0, score_every=1)
    n = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts = n / fps
            sc.update(frame, tracker.update(frame, ts), ts)
            n += 1
    finally:
        cap.release()
    x = np.stack(sink.x) if sink.x else np.zeros((0, WINDOW, N_FEATURES), np.float16)
    return {"x": x, "meta": sink.meta, "duration": n / fps, "frames": n}


def _zones_key(zones: list[Zone], extra: str = "") -> str:
    raw = json.dumps([[z.name, z.points_norm] for z in zones]) + extra
    return hashlib.sha1(raw.encode()).hexdigest()[:12]


def _save(path: Path, out: dict, key: str, info: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, x=out["x"], meta=np.array(json.dumps(out["meta"])),
                        info=np.array(json.dumps({**info, "key": key, "duration": out["duration"]})))


def _load(path: Path) -> tuple[np.ndarray, list[dict], dict] | None:
    try:
        with np.load(path) as z:
            return z["x"].astype(np.float32), json.loads(str(z["meta"])), json.loads(str(z["info"]))
    except (OSError, ValueError, KeyError):
        return None


def _cached_key(path: Path) -> str | None:
    got = _load(path) if path.is_file() else None
    return got[2].get("key") if got else None


# ---------------------------------------------------------------- the panel's database


def _session(database_url: str | None):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session

    from storeguard.cloud.settings import get_settings

    return Session(create_engine(database_url or get_settings().database_url))


def shelf_zones(db) -> dict[str, list[Zone]]:
    """Each camera's «shelf…» zones: ``{camera_id: [Zone, ...]}``."""
    from sqlalchemy import select

    from storeguard.cloud.models import CameraZone

    out: dict[str, list[Zone]] = {}
    for z in db.execute(select(CameraZone)).scalars():
        if z.name.lower().startswith("shelf"):
            out.setdefault(z.camera_id, []).append(Zone(z.name, [tuple(p) for p in z.points]))
    return out


def cameras(db) -> list[tuple[str, str, str]]:
    """``(id, name, source)`` of every camera."""
    from sqlalchemy import select

    from storeguard.cloud.models import Camera

    return [(c.id, c.name, c.source) for c in db.execute(select(Camera)).scalars()]


def camera_for(folder: str, cams: list[tuple[str, str, str]]) -> str | None:
    """A staged-clip folder name → camera id (by panel name, else IP in its address)."""
    from urllib.parse import urlsplit

    f = folder.strip().lower()
    for cid, name, _ in cams:
        if name.strip().lower() == f:
            return cid
    for cid, _, source in cams:
        try:
            host = urlsplit(source).hostname
        except ValueError:
            host = None
        if f and host == f:
            return cid
    return None


def incident_rows(db, days: int | None = None) -> list[dict]:
    from sqlalchemy import select

    from storeguard.cloud.models import Event as Ev

    q = select(Ev.id, Ev.camera_id, Ev.camera_name, Ev.kind, Ev.status, Ev.ts, Ev.person_id,
               Ev.clip_path).where(Ev.kind.not_in(_SKIP_KINDS))
    if days:
        q = q.where(Ev.ts >= datetime.now(timezone.utc) - timedelta(days=days))
    return [dict(r._mapping) for r in db.execute(q.order_by(Ev.ts.desc())).all()]


# ---------------------------------------------------------------- dataset (extract)


def extract(
    tracker: Any, *, database_url: str | None = None, days: int | None = None,
    limit: int | None = None, clips_dir: Path = CLIPS_DIR, staged_dir: Path = STAGED_DIR,
    log: Callable[[str], None] = print,
) -> dict:
    """Cut windows from every incident clip and staged clip not done yet (or whose zones changed)."""
    stats = {"done": 0, "cached": 0, "no_shelf_zone": 0, "no_file": 0, "windows": 0,
             "staged": 0, "staged_unknown_camera": 0}
    tag = str(getattr(tracker, "person_weights", ""))
    with _session(database_url) as db:
        zones = shelf_zones(db)
        cams = cameras(db)
        rows = [r for r in incident_rows(db, days) if r["clip_path"]]
    jobs: list[tuple[Path, Path, list[Zone], dict]] = []
    for r in rows:
        z = zones.get(r["camera_id"] or "")
        if not z:
            stats["no_shelf_zone"] += 1
            continue
        clip = Path(r["clip_path"])
        if not clip.is_file():
            stats["no_file"] += 1
            continue
        jobs.append((clip, Path(clips_dir) / "incidents" / f"{r['id']}.npz", z,
                     {"event_id": r["id"], "camera_id": r["camera_id"]}))
    for label in ("theft", "normal"):
        for video in sorted((Path(staged_dir) / label).glob("*/*")):
            if video.suffix.lower() not in (".mp4", ".avi", ".mkv", ".mov"):
                continue
            cid = camera_for(video.parent.name, cams)
            if cid is None or not zones.get(cid):
                stats["staged_unknown_camera"] += 1
                log(f"  skip {video}: no camera named «{video.parent.name}» with a shelf zone")
                continue
            st = video.stat()
            jobs.append((video, Path(clips_dir) / "staged" / label / video.parent.name / f"{video.stem}.npz",
                         zones[cid], {"staged": label, "camera_id": cid, "file": str(video),
                                      "file_key": f"{st.st_size}-{int(st.st_mtime)}"}))
    todo = []
    for clip, out, z, info in jobs:
        key = _zones_key(z, tag + info.get("file_key", ""))
        if _cached_key(out) == key:
            stats["cached"] += 1
        else:
            todo.append((clip, out, z, info, key))
    if limit is not None:
        todo = todo[:limit]
    log(f"Clips: {len(todo)} to process, {stats['cached']} already done, "
        f"{stats['no_shelf_zone']} on cameras without a shelf zone, {stats['no_file']} files missing.")
    for i, (clip, out, z, info, key) in enumerate(todo, 1):
        got = windows_from_video(clip, z, tracker)
        _save(out, got, key, info)
        stats["done"] += 1
        stats["staged"] += int("staged" in info)
        stats["windows"] += len(got["x"])
        if i % 25 == 0 or i == len(todo):
            log(f"  {i}/{len(todo)} clips, {stats['windows']} windows")
    return stats


# ---------------------------------------------------------------- labels


def _utc(ts: Any) -> float:
    if isinstance(ts, datetime):
        return (ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)).timestamp()
    return float(ts)


def _same_camera(a: dict, b: dict) -> bool:
    if a.get("camera_id") and b.get("camera_id"):
        return a["camera_id"] == b["camera_id"]
    return bool(a.get("camera")) and a.get("camera") == b.get("camera")


def read_staged(path: Path = LABELS_FILE) -> list[dict]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def add_staged(camera: str, start: datetime, end: datetime, label: int, path: Path = LABELS_FILE) -> dict:
    """Label the live windows of ``camera`` between ``start`` and ``end`` (a staged take)."""
    entry = {"camera": camera, "from": start.timestamp(), "to": end.timestamp(), "label": int(label),
             "added": datetime.now().isoformat(timespec="seconds")}
    items = read_staged(path) + [entry]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    return entry


def label_live(x: np.ndarray, meta: list[dict], incidents: list[dict], staged: list[dict]
               ) -> tuple[list[Example], list[Example]]:
    """Live windows → (labelled, pool of probably-normal ones).

    A reviewed «Товар спрятан» incident labels the windows of that person on
    that camera ending up to :data:`WINDOW_SEC` before it (or 2 s after); a
    ``behavior label`` range labels every window of that camera inside it.
    """
    conceal = [r for r in incidents if r["kind"] in CONCEAL_KINDS and r.get("person_id")
               and r["status"] in ("confirmed", "false")]
    labelled, pool = [], []
    for i, m in enumerate(meta):
        ts = float(m["ts"])
        hit = next((r for r in conceal if _same_camera(r, m) and str(r["person_id"]) == str(m["gid"])
                    and -2.0 <= _utc(r["ts"]) - ts <= WINDOW_SEC), None)
        if hit is not None:
            labelled.append(Example(x[i], int(hit["status"] == "confirmed"), f"inc:{hit['id']}", "incident"))
            continue
        span = next((s for s in staged if s["camera"] in (m.get("camera"), m.get("camera_id"))
                     and float(s["from"]) <= ts <= float(s["to"])), None)
        if span is not None:
            labelled.append(Example(x[i], int(span["label"]),
                                    f"take:{span['camera']}:{int(float(span['from']))}", "staged-live"))
        elif m.get("model") == "rule" or float(m.get("score", 0)) < SUSPECT_SCORE:
            pool.append(Example(x[i], 0, f"live:{m.get('camera')}:{m['gid']}:{int(ts // 600)}", "pool"))
    return labelled, pool


def label_clip(x: np.ndarray, meta: list[dict], info: dict, row: dict | None
               ) -> tuple[list[Example], list[Example]]:
    """Windows of one cached clip → (labelled, pool)."""
    if "staged" in info:
        lab = int(info["staged"] == "theft")
        group = f"staged:{info['file']}"
        return [Example(x[i], lab, group, f"staged-{info['staged']}") for i in range(len(x))], []
    if row is None:  # the incident was deleted
        return [], []
    group = f"clip:{row['id']}"
    tail = [i for i, m in enumerate(meta) if float(m["ts"]) >= info["duration"] - ALERT_TAIL_SEC]
    if row["kind"] in CONCEAL_KINDS and row["status"] == "confirmed":
        if not tail:
            return [], []
        thief = max(tail, key=lambda i: float(meta[i]["score"]))
        gid = meta[thief]["gid"]
        return [Example(x[i], 1, group, "incident") for i in tail if meta[i]["gid"] == gid], []
    if row["status"] == "confirmed":
        return [], []  # a real incident of another kind: its shelf visits may hide a theft
    if row["kind"] in CONCEAL_KINDS and row["status"] == "false":
        hard = [Example(x[i], 0, group, "false-alarm") for i in tail]
        in_tail = set(tail)
        return hard, [Example(x[i], 0, group, "pool") for i in range(len(x)) if i not in in_tail]
    return [], [Example(x[i], 0, group, "pool") for i in range(len(x))]


def examples(
    *, database_url: str | None = None, clips_dir: Path = CLIPS_DIR, live_dir: Path = LIVE_DIR,
    labels_file: Path = LABELS_FILE, pool_per_positive: int = 8, seed: int = 0,
    log: Callable[[str], None] = print,
) -> list[Example]:
    """Every labelled window, plus ordinary shelf visits as normal (capped by the thefts)."""
    with _session(database_url) as db:
        rows = {r["id"]: r for r in incident_rows(db)}
    labelled: list[Example] = []
    pool: list[Example] = []
    for f in sorted(Path(clips_dir).rglob("*.npz")):
        got = _load(f)
        if got is None or not len(got[0]):
            continue
        x, meta, info = got
        a, b = label_clip(x, meta, info, rows.get(info.get("event_id", "")))
        labelled += a
        pool += b
    lx, lmeta = read_live(live_dir)
    a, b = label_live(lx, lmeta, list(rows.values()), read_staged(labels_file))
    labelled += a
    pool += b
    positives = sum(e.label for e in labelled)
    take = np.random.default_rng(seed).permutation(len(pool))[: max(positives, 1) * pool_per_positive]
    chosen = [pool[i] for i in sorted(take.tolist())]
    by_source: dict[str, list[int]] = {}
    for e in labelled + chosen:
        by_source.setdefault(e.source, [0, 0])[e.label] += 1
    for src, (neg, pos) in sorted(by_source.items()):
        log(f"  {src:13} theft {pos:6}   normal {neg:6}")
    log(f"  (ordinary shelf visits available: {len(pool)}, used {len(chosen)})")
    return labelled + chosen
