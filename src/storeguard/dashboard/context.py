"""Shared state for one store's cameras that run together.

One :class:`StoreContext` per "connect cameras" batch: every camera session
of the batch shares it, so a person keeps one id, one paid status and one
staff label across cameras, and the store's stats/feed are aggregated once.

``port`` is how the context talks to the control plane — either an
HTTP :class:`~storeguard.cloud.agent_client.CloudClient` (remote edge PC with
an agent key) or a :class:`~storeguard.cloud.direct.DirectCloud` (one-port
mode, same process). Without a port (plain standalone dashboard) everything
still works locally; nothing is reported anywhere.
"""

from __future__ import annotations

import base64
import json
import os
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Protocol

from rich.console import Console

from storeguard import faces
from storeguard.faces import FaceWatch
from storeguard.reid import IdentityRegistry
from storeguard.staff import StaffGallery, StoreActivity

_console = Console(stderr=True)

#: A still object not seen for this long is forgotten (it may have moved;
#: if it is still there the detector learns it again in 20 s).
STATIC_FORGET_SEC = 3 * 86400.0


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0

DEFAULT_RULES = {
    "phone_min": 5.0, "idle_min": 5.0, "theft": True, "cash": True, "refund": True, "clip_sec": 20,
}

#: Colours of the design (feed dots / overlay boxes).
COLOR_VISITOR = "#8AB4FF"
COLOR_STAFF = "#B6F24A"
#: The person at the cashier's spot ("Кассир"): their own colour, so the
#: register is easy to follow on a busy camera.
COLOR_CASHIER = "#C792FF"
COLOR_WARN = "#FFC53D"
COLOR_ALERT = "#FF8F5A"

#: Russian incident titles (what the panel and Telegram show).
KIND_TITLES = {
    "exit_no_pay": "Попытка выноса товара",
    "pocket": "Товар спрятан",
    "take_cash": "Деньги взяты без пробития чека",
    "pos_mismatch": "Товар передан без пробития чека",
    "staff_conceal": "Сотрудник спрятал товар",
    "stoplist": "Человек из стоп-листа",
    "on_phone": "В телефоне",
    "idle": "Бездействие",
    "camera_offline": "Камера потеряла сигнал",
}


class CloudPort(Protocol):
    def get_config(self) -> dict[str, Any]: ...
    def send_event(self, kind: str, **kw: Any) -> dict[str, Any] | None: ...
    def upload_clip(self, event_id: str, path: Any) -> Any: ...
    def set_event_face(self, event_id: str, face_jpeg_b64: str, face_embedding: Any = None) -> Any: ...
    def push_stats(self, payload: dict[str, Any]) -> None: ...
    def push_candidate(self, payload: dict[str, Any]) -> None: ...
    def checkout(self, payload: dict[str, Any]) -> Any: ...


def fmt_duration(sec: float) -> str:
    """'6 мин 12 с' / '45 с'."""
    sec = int(sec)
    m, s = divmod(sec, 60)
    return f"{m} мин {s:02d} с" if m else f"{s} с"


def mmss(sec: float) -> str:
    m, s = divmod(int(max(0, sec)), 60)
    return f"{m:02d}:{s:02d}"


def gpu_load() -> float | None:
    """Current NVIDIA GPU utilisation in %, if it can be read."""
    try:
        import torch

        if torch.cuda.is_available():
            return float(torch.cuda.utilization())
    except Exception:  # noqa: BLE001 - needs pynvml; optional
        return None
    return None


class StoreContext:
    sync_every_sec = 30.0
    config_every_sec = 60.0
    #: What the store learned by itself (cashier spots, today's looks of
    #: employees, their faces from the cameras) is saved this often, and on
    #: stop, to STOREGUARD_LEARNED_DIR/<store>.json: a restart (a deploy, a
    #: crash) used to wipe it and everyone was «Посетитель» again.
    save_every_sec = 120.0

    def __init__(
        self,
        registry: IdentityRegistry,
        port: CloudPort | None = None,
        tenant_id: str | None = None,
    ) -> None:
        self.registry = registry
        #: Stable key for per-viewer bookkeeping (``id()`` can be reused).
        self.uid = uuid.uuid4().hex
        self.port = port
        self.tenant_id = tenant_id
        self.gallery = StaffGallery()
        self.activity = StoreActivity(self.gallery)
        self.rules: dict[str, Any] = dict(DEFAULT_RULES)
        self.pos_enabled = False
        self._cameras: dict[str, bool] = {}
        self._feed: deque[dict] = deque(maxlen=60)
        self._feed_seq = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._names: dict[int, str] = {}
        #: Best face per person, matched with staff faces and the stop-list
        #: (``None`` with STOREGUARD_FACES=0). The models load in the background.
        self.faces: FaceWatch | None = None
        #: Cameras of this store with a «Место кассира» zone. While there are
        #: none, the cashier is guessed (whoever stays put; staff.CASHIER_STAY_SEC);
        #: once the owner draws one anywhere, no camera guesses any more.
        self.cashier_zone_cameras: set[str] = set()
        if faces.enabled():
            faces.get_models()
            self.faces = FaceWatch(faces.get_models, on_staff=self._staff_by_face)
            self.activity.on_unnamed = self.faces.unname
        #: Still objects the detector learned per camera (things that look
        #: like a person): ``camera -> [[learned_at, x1, y1, x2, y2], ...]``.
        self.static_boxes: dict[str, list[list[float]]] = {}
        learned_dir = Path(os.environ.get("STOREGUARD_LEARNED_DIR", "data/learned"))
        self._learned_path = learned_dir / f"{tenant_id}.json" if tenant_id else None
        self.load_learned()

    # ---- what the store learned by itself, kept across restarts ----

    def load_learned(self) -> None:
        if self._learned_path is None or not self._learned_path.is_file():
            return
        try:
            data = json.loads(self._learned_path.read_text(encoding="utf-8"))
            now = time.time()
            self.activity.import_learned(data, now)
            self.static_boxes = {
                cam: kept for cam, items in (data.get("static") or {}).items()
                if (kept := [i for i in items if now - float(i[0]) < STATIC_FORGET_SEC])
            }
            if self.faces is not None:
                self.faces.import_learned(data.get("faces") or {})
        except Exception as exc:  # noqa: BLE001 - start fresh rather than not at all
            _console.log(f"[yellow]store: learned state not loaded: {exc}[/yellow]")

    def _candidate_face(self, gid: int | None) -> dict[str, Any]:
        """The person's best clear face from the cameras, if any: accepting the
        card makes it one of the employee's faces, so the cameras compare
        their shots with a shot like theirs, not only with an uploaded photo
        (seen from above, small: 0.14 like it, 2026-12-25)."""
        if self.faces is None or gid is None:
            return {}
        shot = self.faces.best(gid)
        if shot is None or shot.embedding is None or shot.quality < faces.MATCH_MIN_QUALITY:
            return {}
        return {
            "face_embedding": [round(float(x), 6) for x in shot.embedding],
            "face_jpeg_b64": base64.b64encode(shot.jpeg).decode("ascii"),
        }

    def remember_static(self, camera: str, boxes: list[list[float]]) -> None:
        """The detector's still objects on ``camera`` now (frame fractions)."""
        now = round(time.time(), 1)
        with self._lock:
            old = self.static_boxes.get(camera, [])
            out = []
            for b in boxes:
                prev = next((o for o in old if _iou(o[1:], b) >= 0.9), None)
                out.append([prev[0] if prev else now] + [round(float(v), 4) for v in b])
            self.static_boxes[camera] = out[-64:]

    def static_for(self, camera: str) -> list[list[float]]:
        with self._lock:
            return [list(o[1:]) for o in self.static_boxes.get(camera, [])]

    def save_learned(self) -> None:
        if self._learned_path is None:
            return
        try:
            data = self.activity.export_learned()
            data["faces"] = self.faces.export_learned() if self.faces is not None else {}
            with self._lock:
                data["static"] = {cam: list(items) for cam, items in self.static_boxes.items() if items}
            if not any(data.values()) and not self._learned_path.exists():
                return  # nothing learned yet: no file
            data["saved"] = round(time.time(), 1)
            self._learned_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._learned_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self._learned_path)
        except Exception as exc:  # noqa: BLE001
            _console.log(f"[yellow]store: learned state not saved: {exc}[/yellow]")

    # ---- config ----

    def apply_config(self, cfg: dict[str, Any]) -> None:
        self.rules = {**DEFAULT_RULES, **(cfg.get("rules") or {})}
        store = cfg.get("store") or {}
        self.activity.open_time = store.get("open_time", "00:00")
        self.activity.close_time = store.get("close_time", "23:59")
        self.gallery.load(cfg.get("employees") or [])
        if self.faces is not None:
            self.faces.load(cfg.get("faces"))
        self.pos_enabled = bool(cfg.get("pos_enabled"))

    def _staff_by_face(self, gid: int, employee_id: str, name: str, ts: float) -> None:
        """A face matched an employee's photo: this person is staff."""
        self.activity.set_staff(gid, employee_id, name, ts)

    @property
    def phone_sec(self) -> float:
        return float(self.rules.get("phone_min", 5)) * 60

    @property
    def idle_sec(self) -> float:
        return float(self.rules.get("idle_min", 5)) * 60

    # ---- camera status / live feed ----

    def set_camera_online(self, camera_key: str, online: bool) -> None:
        with self._lock:
            self._cameras[camera_key] = online

    def add_feed(self, title: str, camera: str, color: str, ts: float | None = None) -> None:
        with self._lock:
            self._feed_seq += 1
            self._feed.append({
                "seq": self._feed_seq, "title": title, "cam": camera, "color": color,
                "ts": ts or time.time(),
            })

    def feed_since(self, seq: int) -> list[dict]:
        with self._lock:
            return [f for f in self._feed if f["seq"] > seq]

    def report_checkout(self, ts: float, camera_id: str | None, gid: int, register: str) -> None:
        """A customer was served at a register: ask the cloud to cross-check POS."""
        if self.port is None or not self.pos_enabled:
            return
        from datetime import datetime, timezone

        payload = {
            "ts": datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(),
            "camera_id": camera_id, "person_id": str(gid), "register": register,
        }

        def _send() -> None:
            try:
                self.port.checkout(payload)
            except Exception as exc:  # noqa: BLE001
                _console.log(f"[yellow]checkout cross-check failed: {exc}[/yellow]")

        threading.Thread(target=_send, daemon=True).start()

    # ---- background sync ----

    def start(self) -> None:
        if self.port is None or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="store-sync", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self.faces is not None:
            self.faces.close()
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
        self.sync_once()  # last deltas
        self.save_learned()

    def _run(self) -> None:
        last_cfg = 0.0
        last_save = time.monotonic()
        while True:
            now = time.monotonic()
            if now - last_save >= self.save_every_sec:
                last_save = now
                self.save_learned()
            if now - last_cfg >= self.config_every_sec:
                last_cfg = now
                try:
                    self.apply_config(self.port.get_config())
                except Exception as exc:  # noqa: BLE001
                    _console.log(f"[yellow]store sync: config refresh failed: {exc}[/yellow]")
            if self._stop.wait(self.sync_every_sec):
                return
            self.sync_once()

    def sync_once(self) -> None:
        if self.port is None:
            return
        payload = self.activity.flush()
        with self._lock:
            payload["cameras"] = [
                {"camera_id": k, "online": v} for k, v in self._cameras.items() if k
            ]
        payload["gpu"] = gpu_load()
        if payload["gpu"] is None:
            payload.pop("gpu")
        try:
            self.port.push_stats(payload)
        except Exception as exc:  # noqa: BLE001
            _console.log(f"[yellow]store sync: stats push failed, will retry: {exc}[/yellow]")
            self.activity.requeue(payload)  # don't lose this window
        for cand in self.activity.take_candidates():
            crop = cand["crop"]
            payload = {
                "person_id": cand["person_id"], "zone": cand["zone"],
                "embedding": cand["embedding"],
                "crop_jpeg_b64": base64.b64encode(crop).decode("ascii") if crop else None,
            }
            payload.update(self._candidate_face(cand.get("gid")))
            try:
                self.port.push_candidate(payload)
            except Exception as exc:  # noqa: BLE001
                _console.log(f"[yellow]store sync: candidate push failed, will retry: {exc}[/yellow]")
                self.activity.requeue_candidate(cand)
