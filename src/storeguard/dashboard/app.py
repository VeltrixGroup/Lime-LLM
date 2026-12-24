"""FastAPI app for the storeguard detection dashboard."""

from __future__ import annotations

import asyncio
import queue
import shutil
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import json
import struct
from collections.abc import Callable

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket
from fastapi.responses import Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator
from starlette.websockets import WebSocketDisconnect

from storeguard import review
from storeguard.cloud.agent_client import CloudClient
from storeguard.config import ActionCfg, DetectorCfg
from storeguard.dashboard.alerting import DashboardAlertSink, build_cloud_client, delivery_loop
from storeguard.dashboard.context import StoreContext
from storeguard.dashboard.load import LoadMonitor, one_line, write_report
from storeguard.dashboard.live_flow import (
    LIGHT_TILE_GAP,
    LIGHT_WIDTH,
    LIGHT_ZOOM_WIDTH,
    LinkPacer,
    lighter_jpeg,
)
from storeguard.dashboard.pipeline import DetectionSession, SessionStats
from storeguard.geometry import Zone
from storeguard.reid import IdentityRegistry

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov", ".webm", ".m4v"}

#: Maximum simultaneously connected cameras (sessions) per dashboard.
MAX_CAMERAS = 16

#: Session ids come from ``uuid4().hex[:12]`` — always 12 ASCII chars.  The
#: WebSocket frame protocol relies on this: every binary message is the
#: 12-byte session id followed by the JPEG bytes.
_SESSION_ID_LEN = 12

#: The load report (``storeguard load``) is refreshed this often, and written
#: to the log every :data:`_LOAD_LOG_EVERY`-th time while cameras run.
_LOAD_EVERY_SEC = 10.0
_LOAD_LOG_EVERY = 30

#: Frames per second sent for a camera the viewer only sees as a small tile.
#: The cabinet says which camera it shows large (``{"focus": id}``); only that
#: one needs every frame. Sending all of them — 16 cameras at 12 fps is ~150
#: pictures and ~20 MB a second — kept the browser busy decoding pictures
#: nobody could tell apart at tile size.
_TILE_FPS = 2.0


def _list_videos(data_dir: Path) -> list[dict[str, str | int]]:
    """Return video files under ``data_dir`` (non-recursive + one level deep)."""
    if not data_dir.is_dir():
        return []
    found: list[Path] = []
    for path in sorted(data_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in _VIDEO_EXTS:
            found.append(path)
        elif path.is_dir():
            for child in sorted(path.iterdir()):
                if child.is_file() and child.suffix.lower() in _VIDEO_EXTS:
                    found.append(child)
    items: list[dict[str, str | int]] = []
    for path in found:
        rel = path.relative_to(data_dir).as_posix()
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        items.append({"name": rel, "path": rel, "size": size})
    return items


def _resolve_data_video(data_dir: Path, rel: str) -> Path:
    """Resolve a relative path inside ``data_dir``; reject path traversal."""
    if not rel or rel.startswith("/") or ".." in Path(rel).parts:
        raise HTTPException(status_code=400, detail="invalid video path")
    root = data_dir.resolve()
    candidate = (data_dir / rel).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="path outside data dir") from exc
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail=f"video not found: {rel}")
    if candidate.suffix.lower() not in _VIDEO_EXTS:
        raise HTTPException(status_code=400, detail="unsupported video type")
    return candidate


def _clean_camera_url(raw: str) -> str:
    """Strip and validate one camera URL; raise 400 on a bad scheme."""
    url = raw.strip()
    if not url:
        return ""
    if not url.lower().startswith(("rtsp://", "http://", "https://")):
        raise HTTPException(
            status_code=400,
            detail=f"camera url must start with rtsp://, http:// or https://: {url!r}",
        )
    return url


def _zones_from_cloud(raw_zones: list[dict]) -> list[Zone]:
    """Build ``Zone`` objects from the cloud's zone dicts.

    A camera from the panel has exactly the zones drawn for it there; with
    none it gets an empty list, never the ``--config`` / ``--zones`` file's.
    Those are placeholders for a demo video (``configs/zones/hall-1.yaml``:
    "exit" is the bottom-right corner of the picture), and every camera of a
    store without drawn zones used to get them: anyone walking past the left
    of a picture and then into its bottom-right corner — on the street, in an
    aisle, at the register — was reported as "Попытка выноса товара".
    """
    return [
        Zone(z["name"], [tuple(p) for p in z["points"]])
        for z in raw_zones
        if z.get("points")
    ]


def _camera_label(url: str) -> str:
    """Short label for the HUD (hide credentials)."""
    label = url.split("@")[-1] if "@" in url else url
    if len(label) > 64:
        label = label[:61] + "..."
    return label


class LocalSessionRequest(BaseModel):
    """Open a video that already lives under the dashboard data directory."""

    path: str = Field(..., description="Relative path under data/, e.g. clip.mp4")
    process_every: int = 1
    loop: bool = True


class CameraSessionRequest(BaseModel):
    """Open a live camera / RTSP (or HTTP) stream URL."""

    url: str = Field(
        ...,
        description="Camera URL, e.g. rtsp://user:pass@192.168.1.64:554/Streaming/Channels/101",
    )
    process_every: int = 1


class ZoneSpec(BaseModel):
    """A named polygon zone with points normalized to the 0..1 range."""

    name: str = Field(min_length=1, max_length=120)
    points: list[tuple[float, float]] = Field(min_length=3)


class CameraEntry(BaseModel):
    """One camera with its cloud identity and zones (for shoplifting alerts)."""

    source: str
    name: str = ""
    camera_id: str | None = None
    zones: list[ZoneSpec] = Field(default_factory=list)


class CamerasSessionRequest(BaseModel):
    """Connect a batch of cameras (replaces all current sessions).

    ``urls`` is the plain manual-entry form (no zones, so no shoplifting
    alerts). ``cameras`` carries each camera's cloud id and zones straight
    from the cabinet, so a confirmed exit-without-paying can be attributed to
    the right camera and delivered as an alert. Either or both may be given.
    """

    urls: list[str] = Field(
        default_factory=list,
        max_length=MAX_CAMERAS,
        description=f"up to {MAX_CAMERAS} camera URLs (rtsp:// or http(s)://), no zones",
    )
    cameras: list[CameraEntry] = Field(
        default_factory=list,
        max_length=MAX_CAMERAS,
        description=f"up to {MAX_CAMERAS} cameras with their cloud id + zones",
    )
    process_every: int = 1

    @model_validator(mode="after")
    def _require_one(self) -> "CamerasSessionRequest":
        if not self.urls and not self.cameras:
            raise ValueError("either urls or cameras is required")
        return self


class CloudSessionRequest(BaseModel):
    """Pull this tenant's enabled cameras from the cloud and connect all of them."""

    #: Cloud base URL + agent token. Not needed when this dashboard runs inside
    #: the cloud process (one-port mode): the logged-in store is used instead.
    server: str = Field(default="", description="Cloud base URL, e.g. http://127.0.0.1:8000")
    token: str = Field(default="", description="Agent token from the cabinet's Edge devices")
    process_every: int = 1


def _stats_payload(session: DetectionSession) -> dict:
    """One session's stats as the JSON shape shared by all stats endpoints."""
    s: SessionStats = session.stats
    return {
        "id": session.id,
        "kind": getattr(session, "kind", "") or "",
        "filename": s.filename,
        "people": s.people,
        "fps": s.fps,
        "camera_fps": getattr(s, "camera_fps", 0.0),
        "detect_fps": getattr(s, "detect_fps", 0.0),
        "frame": s.frame,
        "total_frames": s.total_frames,
        "tracks": s.tracks,
        "people_status": [
            {"track_id": p.track_id, "status": p.status} for p in s.people_status
        ],
        "paid": s.paid,
        "not_paid": s.not_paid,
        "running": s.running,
        "error": s.error,
        "camera_id": getattr(session, "camera_id", None),
    }


class HardFrameReview(BaseModel):
    """A reviewer's decision on one hard frame (boxes: normalised x1, y1, x2, y2)."""

    id: str
    status: str
    boxes: list[list[float]] = Field(default_factory=list, max_length=200)


def create_app(
    detector: DetectorCfg | None = None,
    upload_dir: Path | None = None,
    data_dir: Path | None = None,
    zones: list[Zone] | None = None,
    checkout_dwell_sec: float = 2.0,
    agent_server: str | None = None,
    agent_key: str | None = None,
    port_factory: "Callable[[str], object] | None" = None,
    action: ActionCfg | None = None,
) -> FastAPI:
    """Build the dashboard FastAPI application.

    Args:
        detector: YOLO settings for the person tracker (defaults to DetectorCfg).
        upload_dir: Where browser uploads are stored; a temp dir is used when None.
        data_dir: Folder of local videos to list/open (default: ``./data``).
        zones: Checkout / shelf / exit polygons for paid status (optional);
            applied only to sessions that don't supply their own per-camera
            zones (see :class:`CameraEntry`).
        checkout_dwell_sec: Seconds in a checkout zone before status becomes paid.
        agent_server: Cloud base URL for pushing shoplifting events + clips
            (enables Telegram / Lime CRM notifications). Optional — clips are
            always saved locally regardless.
        agent_key: Agent token for ``agent_server``.
        port_factory: One-port mode only: ``tenant_id -> port`` that talks to
            the cloud in-process. The tenant comes from the cabinet session
            (set on the request by the cloud's ``/live`` login gate).
    """
    cfg = detector or DetectorCfg()
    own_upload_dir = upload_dir is None
    root = (
        Path(upload_dir)
        if upload_dir is not None
        else Path(tempfile.mkdtemp(prefix="storeguard-dash-"))
    )
    root.mkdir(parents=True, exist_ok=True)
    videos_root = Path(data_dir) if data_dir is not None else Path("data")
    videos_root.mkdir(parents=True, exist_ok=True)
    zone_list = list(zones or [])

    def _load_loop() -> None:
        """Keep the load report fresh (see :mod:`storeguard.dashboard.load`)."""
        monitor = LoadMonitor()
        rounds = 0
        while not app.state.load_stop.wait(_LOAD_EVERY_SEC):
            with app.state.session_lock:
                sessions = list(app.state.sessions.values())
            try:
                report = monitor.sample(sessions)
                app.state.load_report = report
                write_report(app.state.data_dir, report)
            except Exception:  # noqa: BLE001 — a report must never hurt detection
                continue
            rounds += 1
            if sessions and rounds % _LOAD_LOG_EVERY == 0:
                print(one_line(report), flush=True)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.load_stop.clear()
        load_thread = threading.Thread(target=_load_loop, name="dashboard-load", daemon=True)
        load_thread.start()
        yield
        app.state.load_stop.set()
        # Stopping sessions joins worker threads (up to 5s each); do it off the
        # event loop so shutdown doesn't block the loop.
        await run_in_threadpool(_replace_sessions, [])
        app.state.alert_queue.put(None)
        await run_in_threadpool(app.state.alert_thread.join, 5.0)
        if app.state.own_upload_dir and app.state.upload_root.exists():
            shutil.rmtree(app.state.upload_root, ignore_errors=True)

    app = FastAPI(
        title="storeguard dashboard",
        version="0.1.0",
        openapi_url="/api/openapi.json",
        docs_url="/api/docs",
        redoc_url=None,
        lifespan=lifespan,
    )
    app.state.detector = cfg
    app.state.upload_root = root
    app.state.own_upload_dir = own_upload_dir
    app.state.data_dir = videos_root
    app.state.zones = zone_list
    app.state.checkout_dwell_sec = checkout_dwell_sec
    # All live sessions keyed by id, in creation order (up to MAX_CAMERAS).
    app.state.sessions: dict[str, DetectionSession] = {}
    app.state.session_lock = threading.Lock()
    app.state.load_stop = threading.Event()
    app.state.load_report = None

    # Shoplifting-event delivery: every session hands raised events to this
    # queue; one shared thread drains it so clip encoding + cloud/Telegram
    # I/O never stalls a camera's per-frame loop. Evidence clips always land
    # under data/events/clips on this computer; the cloud push (and the
    # Telegram / Lime CRM notifications it triggers) only happens when this
    # dashboard was given cloud agent credentials.
    app.state.cloud_client = build_cloud_client(agent_server, agent_key)
    app.state.port_factory = port_factory
    # Trained pocket / take_cash classifier (used only if models/action.pt exists).
    app.state.action = action or ActionCfg()
    app.state.alert_sink = DashboardAlertSink(
        videos_root / "events" / "clips", app.state.cloud_client
    )
    app.state.alert_queue = queue.Queue(maxsize=32)
    app.state.alert_thread = threading.Thread(
        target=delivery_loop,
        args=(app.state.alert_sink, app.state.alert_queue),
        name="dashboard-alert-delivery",
        daemon=True,
    )
    app.state.alert_thread.start()

    def _make_session(
        session_id: str,
        source: str,
        filename: str,
        process_every: int,
        loop: bool,
        kind: str,
        zones: list[Zone] | None = None,
        camera_id: str | None = None,
        identities: IdentityRegistry | None = None,
        context: StoreContext | None = None,
        max_fps: float | None = None,
    ) -> DetectionSession:
        return DetectionSession(
            session_id=session_id,
            source=source,
            filename=filename,
            detector=app.state.detector,
            process_every=process_every,
            loop=loop,
            zones=zones if zones is not None else app.state.zones,
            checkout_dwell_sec=app.state.checkout_dwell_sec,
            kind=kind,
            alert_queue=app.state.alert_queue,
            camera_id=camera_id,
            identities=identities,
            context=context,
            action=app.state.action,
            max_fps=max_fps,
        )

    def _new_context(tenant_id: str | None = None, port=None) -> StoreContext:
        """Shared state for one batch of cameras, connected to the cloud if we can."""
        if port is None:
            if tenant_id and app.state.port_factory is not None:
                port = app.state.port_factory(tenant_id)
            else:
                port = app.state.cloud_client
        ctx = StoreContext(_new_registry(), port=port, tenant_id=tenant_id)
        if port is not None:
            try:
                ctx.apply_config(port.get_config())
            except Exception:  # noqa: BLE001 - detection works without cloud config
                pass
            ctx.start()
        return ctx

    def _request_tenant(request: Request | None) -> str | None:
        if request is None:
            return None
        return request.scope.get("state", {}).get("cabinet_tenant_id")

    def _new_registry() -> IdentityRegistry:
        """Global person ids for one batch of cameras connected together."""
        det: DetectorCfg = app.state.detector
        return IdentityRegistry(det.reid_threshold, det.reid_forget_sec)

    def _stop_sessions(sessions: list[DetectionSession]) -> None:
        """Stop many sessions in parallel: signal all, then join each."""
        for session in sessions:
            session.signal_stop()
        for session in sessions:
            session.stop()

    def _owner(session) -> str | None:
        """The store a session was started for (``None``: standalone use)."""
        return getattr(session, "owner", None)

    def _visible(sessions, tenant: str | None) -> list:
        """The sessions a request may see and control.

        One-port mode (the cabinet's ``/live`` gate sets the tenant) shows a
        store only its own cameras. Without a tenant (standalone dashboard,
        or the cabinet's proxy) everything is visible, as before. Every
        store's owner may open ``/live``, so without this anyone who signed
        up could list, watch and stop another store's cameras.
        """
        if tenant is None:
            return list(sessions)
        return [s for s in sessions if _owner(s) == tenant]

    def _replace_sessions(
        new: list[DetectionSession], start: bool = False, tenant: str | None = None
    ) -> None:
        """Swap the session registry: stop the old sessions, then start the new.

        Old ones first: many cameras allow only one or two viewers at a time,
        and a new connection opened while the old one is still up was
        refused — after "restart cameras" such a camera stayed black until
        a later retry happened to win.

        With ``start=True`` the new sessions are started only if they are
        still the registered ones (checked under the registry lock), so a
        concurrent replace/stop that lands in between can't leave an
        unregistered, unstoppable worker running.
        """
        for session in new:
            session.owner = tenant
        with app.state.session_lock:
            old = _visible(app.state.sessions.values(), tenant)
            gone = {s.id for s in old}
            kept = {sid: s for sid, s in app.state.sessions.items() if sid not in gone}
            app.state.sessions = {**kept, **{s.id: s for s in new}}
        _stop_sessions(old)
        with app.state.session_lock:
            remaining = list(app.state.sessions.values())
        keep = {id(s.context) for s in remaining}
        for ctx in {id(s.context): s.context for s in old}.values():
            if ctx is not None and id(ctx) not in keep:
                ctx.stop()
        if start:
            with app.state.session_lock:
                for session in new:
                    if app.state.sessions.get(session.id) is session:
                        session.start()

    @app.get("/")
    def index() -> FileResponse:
        index_path = _STATIC_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=500, detail="dashboard UI missing")
        return FileResponse(index_path)

    @app.get("/api/videos")
    def list_local_videos() -> JSONResponse:
        """List videos dropped into the ``data/`` folder."""
        items = _list_videos(app.state.data_dir)
        return JSONResponse(
            {
                "data_dir": str(app.state.data_dir.resolve()),
                "videos": items,
            }
        )

    @app.get("/api/sessions")
    def list_sessions(request: Request) -> JSONResponse:
        """This store's live sessions with their stats — the UI polls this endpoint."""
        with app.state.session_lock:
            sessions = _visible(app.state.sessions.values(), _request_tenant(request))
        return JSONResponse(
            {
                "max_cameras": MAX_CAMERAS,
                "sessions": [_stats_payload(s) for s in sessions],
            }
        )

    @app.get("/api/load")
    def load_report() -> JSONResponse:
        """The newest load reading (what ``storeguard load`` prints)."""
        return JSONResponse(app.state.load_report or {"cameras": [], "notes": ["No reading yet."]})

    @app.post("/api/sessions/stop")
    def stop_all_sessions(request: Request) -> JSONResponse:
        """Stop and remove every session (of this store, in one-port mode)."""
        _replace_sessions([], tenant=_request_tenant(request))
        return JSONResponse({"stopped": True})

    @app.post("/api/session/local")
    def create_local_session(body: LocalSessionRequest, request: Request) -> JSONResponse:
        """Open a video from ``data/`` without re-uploading through the browser."""
        video_path = _resolve_data_video(app.state.data_dir, body.path)
        session_id = uuid.uuid4().hex[:_SESSION_ID_LEN]
        session = _make_session(
            session_id=session_id,
            source=str(video_path),
            filename=body.path,
            process_every=body.process_every,
            loop=body.loop,
            kind="local",
        )
        _replace_sessions([session], tenant=_request_tenant(request))
        return JSONResponse(
            {
                "id": session_id,
                "filename": body.path,
                "process_every": session.process_every,
                "loop": body.loop,
                "source": "local",
            }
        )

    @app.post("/api/session/cameras")
    def create_camera_sessions(body: CamerasSessionRequest, request: Request) -> JSONResponse:
        """Connect up to ``MAX_CAMERAS`` cameras at once.

        Replaces all current sessions and starts detection on every camera
        immediately (unlike the single-source endpoints, which wait for an
        explicit ``/start``). Duplicate and blank sources are dropped.
        ``cameras`` entries carry their cloud id and zones through to the
        session, so a confirmed exit-without-paying can be detected and
        attributed to the right camera; plain ``urls`` get no zones (no
        shoplifting alerts, same as manual standalone entry always has).
        """
        entries: list[CameraEntry] = [
            *body.cameras,
            *(CameraEntry(source=raw) for raw in body.urls),
        ]
        seen: set[str] = set()
        cleaned: list[CameraEntry] = []
        for entry in entries:
            url = _clean_camera_url(entry.source)
            if not url or url in seen:
                continue
            seen.add(url)
            cleaned.append(entry.model_copy(update={"source": url}))
        if not cleaned:
            raise HTTPException(status_code=400, detail="no camera urls given")
        if len(cleaned) > MAX_CAMERAS:
            raise HTTPException(
                status_code=400,
                detail=f"at most {MAX_CAMERAS} cameras are supported",
            )
        ctx = _new_context(_request_tenant(request))
        sessions = [
            _make_session(
                session_id=uuid.uuid4().hex[:_SESSION_ID_LEN],
                source=entry.source,
                filename=entry.name or _camera_label(entry.source),
                process_every=body.process_every,
                loop=False,
                kind="camera",
                # A panel camera (it has an id) keeps only its own zones; a
                # hand-typed URL without zones falls back to --zones.
                zones=(
                    [Zone(z.name, z.points) for z in entry.zones]
                    if entry.camera_id
                    else [Zone(z.name, z.points) for z in entry.zones] or None
                ),
                camera_id=entry.camera_id,
                context=ctx,
            )
            for entry in cleaned
        ]
        _replace_sessions(sessions, start=True, tenant=_request_tenant(request))
        return JSONResponse(
            {
                "count": len(sessions),
                "sessions": [
                    {"id": s.id, "filename": s.filename, "source": "camera"}
                    for s in sessions
                ],
            }
        )

    @app.post("/api/session/cloud")
    def create_cloud_sessions(body: CloudSessionRequest, request: Request) -> JSONResponse:
        """Pull this tenant's enabled cameras from the cloud and connect all of them.

        Same replace-all-and-start behavior as ``/api/session/cameras``, but
        the camera list (with credentials already filled in) and each
        camera's name come straight from the cabinet instead of being
        retyped as raw URLs.
        """
        tenant_id = _request_tenant(request)
        try:
            if tenant_id and app.state.port_factory is not None:
                client = app.state.port_factory(tenant_id)
            elif body.server.strip() and body.token.strip():
                client = CloudClient(body.server.strip(), body.token.strip())
            else:
                raise HTTPException(status_code=400, detail="server and token are required")
            cfg = client.get_config()
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001 — surface any failure as a clean 400
            raise HTTPException(
                status_code=400, detail=f"could not reach the cloud: {exc}"
            ) from exc

        return JSONResponse(_start_cameras(cfg, client, tenant_id, body.process_every))

    def _start_cameras(cfg: dict, client, tenant_id: str | None, process_every: int = 1) -> dict:
        """(Re)start a store's enabled cameras from its cloud config."""
        cams = [c for c in cfg.get("cameras", []) if c.get("enabled", True)]
        if not cams:
            raise HTTPException(
                status_code=400, detail="no enabled cameras in the cloud config"
            )
        total = len(cams)
        cams = cams[:MAX_CAMERAS]
        ctx = _new_context(tenant_id, port=client)
        sessions = [
            _make_session(
                session_id=uuid.uuid4().hex[:_SESSION_ID_LEN],
                source=c["source"],
                filename=c.get("name") or _camera_label(c["source"]),
                # Each camera's own "analyse every N-th frame" from the cabinet.
                process_every=max(1, int(c.get("process_every") or process_every)),
                loop=False,
                kind="camera",
                zones=_zones_from_cloud(c.get("zones", [])),
                camera_id=c.get("id"),
                context=ctx,
                # This camera's own analysis rate from the panel (None: the default).
                max_fps=c.get("analysis_fps") or None,
            )
            for c in cams
        ]
        _replace_sessions(sessions, start=True, tenant=tenant_id)
        return {
            "count": len(sessions),
            "total_enabled": total,
            "tenant_name": cfg.get("tenant_name", ""),
            "sessions": [
                {"id": s.id, "filename": s.filename, "source": "camera", "camera_id": s.camera_id}
                for s in sessions
            ],
        }

    def start_store(tenant_id: str) -> int:
        """Start a store's cameras without a browser (one-port mode, at server start).

        Detection used to start only when someone opened the Cameras page:
        after the store PC booted, or the service restarted the app, no camera
        was analysed until then. Returns how many cameras were started.
        """
        if app.state.port_factory is None:
            return 0
        client = app.state.port_factory(tenant_id)
        try:
            return _start_cameras(client.get_config(), client, tenant_id)["count"]
        except HTTPException:
            return 0  # no enabled cameras

    app.state.start_store = start_store

    @app.get("/api/session/{session_id}/snapshot.jpg")
    def session_snapshot(session_id: str, request: Request) -> Response:
        """The newest raw frame (the "Снимок" button)."""
        jpeg = _require_session(session_id, request).snapshot()
        if jpeg is None:
            raise HTTPException(status_code=404, detail="no frame yet")
        return Response(
            content=jpeg,
            media_type="image/jpeg",
            headers={"Content-Disposition": f'attachment; filename="snapshot-{session_id}.jpg"'},
        )

    @app.get("/api/session/{session_id}/clip.mp4")
    def session_clip(session_id: str, request: Request) -> FileResponse:
        """The last ~15 s as an mp4 (the "Записать клип" button)."""
        from storeguard.alerts import write_mp4_clip

        frames, fps = _require_session(session_id, request).recent_frames()
        if not frames:
            raise HTTPException(status_code=404, detail="no frames yet")
        out = app.state.upload_root / f"clip-{session_id}-{uuid.uuid4().hex[:6]}.mp4"
        if not write_mp4_clip(out, frames, fps, fallback_fps=10.0):
            raise HTTPException(status_code=500, detail="could not encode the clip")
        return FileResponse(out, media_type="video/mp4", filename=f"clip-{session_id}.mp4")

    @app.post("/api/session/camera")
    def create_camera_session(body: CameraSessionRequest, request: Request) -> JSONResponse:
        """Open a single live RTSP/HTTP camera URL for detection."""
        url = _clean_camera_url(body.url)
        if not url:
            raise HTTPException(status_code=400, detail="no camera url given")
        session_id = uuid.uuid4().hex[:_SESSION_ID_LEN]
        label = _camera_label(url)
        session = _make_session(
            session_id=session_id,
            source=url,
            filename=label,
            process_every=body.process_every,
            loop=False,
            kind="camera",
        )
        _replace_sessions([session], tenant=_request_tenant(request))
        return JSONResponse(
            {
                "id": session_id,
                "filename": label,
                "process_every": session.process_every,
                "loop": False,
                "source": "camera",
            }
        )

    @app.post("/api/session")
    async def create_session(
        request: Request,
        file: UploadFile = File(...),
        process_every: int = Form(1),
        loop: bool = Form(True),
    ) -> JSONResponse:
        name = file.filename or "video.mp4"
        suffix = Path(name).suffix.lower()
        if suffix not in _VIDEO_EXTS:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"unsupported file type {suffix!r}; "
                    f"expected one of {sorted(_VIDEO_EXTS)}"
                ),
            )
        session_id = uuid.uuid4().hex[:_SESSION_ID_LEN]
        dest = app.state.upload_root / f"{session_id}{suffix}"
        try:
            with dest.open("wb") as out:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
        except Exception as exc:  # noqa: BLE001
            dest.unlink(missing_ok=True)
            raise HTTPException(
                status_code=500, detail=f"failed to save upload: {exc}"
            ) from exc

        session = _make_session(
            session_id=session_id,
            source=str(dest),
            filename=name,
            process_every=process_every,
            loop=loop,
            kind="upload",
        )
        # create_session is async: run the (thread-joining) swap off the loop.
        await run_in_threadpool(_replace_sessions, [session], False, _request_tenant(request))

        return JSONResponse(
            {
                "id": session_id,
                "filename": name,
                "process_every": session.process_every,
                "loop": loop,
                "source": "upload",
            }
        )

    def _require_session(session_id: str, request: Request | None = None) -> DetectionSession:
        with app.state.session_lock:
            session = app.state.sessions.get(session_id)
        tenant = _request_tenant(request)
        if session is None or (tenant is not None and _owner(session) != tenant):
            raise HTTPException(status_code=404, detail="session not found")
        return session

    @app.post("/api/session/{session_id}/start")
    def start_session(session_id: str, request: Request, process_every: int | None = None) -> JSONResponse:
        session = _require_session(session_id, request)
        if process_every is not None:
            session.set_process_every(process_every)
        session.start()
        return JSONResponse({"id": session_id, "running": True})

    @app.post("/api/session/{session_id}/stop")
    def stop_session(session_id: str, request: Request) -> JSONResponse:
        session = _require_session(session_id, request)
        session.stop()
        return JSONResponse({"id": session_id, "running": False})

    @app.delete("/api/session/{session_id}")
    def delete_session(session_id: str, request: Request) -> JSONResponse:
        """Stop one session and drop it from the registry."""
        _require_session(session_id, request)
        with app.state.session_lock:
            session = app.state.sessions.pop(session_id, None)
        if session is None:
            raise HTTPException(status_code=404, detail="session not found")
        session.stop()
        ctx = getattr(session, "context", None)
        with app.state.session_lock:
            still_used = any(s.context is ctx for s in app.state.sessions.values())
        if ctx is not None and not still_used:
            ctx.stop()  # last camera of its batch: flush and end its sync thread
        return JSONResponse({"id": session_id, "removed": True})

    @app.get("/api/session/{session_id}/stats")
    def session_stats(session_id: str, request: Request) -> JSONResponse:
        session = _require_session(session_id, request)
        return JSONResponse(_stats_payload(session))

    @app.get("/api/session/{session_id}/stream")
    def session_stream(session_id: str, request: Request) -> StreamingResponse:
        session = _require_session(session_id, request)
        boundary = "frame"

        def generate():
            seq = 0
            idle_rounds = 0
            # Counted so the pipeline only draws/encodes frames while watched.
            session.jpeg_viewers = getattr(session, "jpeg_viewers", 0) + 1
            try:
                while True:
                    result = session.wait_next_jpeg(after_seq=seq, timeout=1.0)
                    if result is None:
                        idle_rounds += 1
                        if not session.is_alive() and idle_rounds >= 2:
                            break
                        continue
                    idle_rounds = 0
                    jpeg, seq = result
                    yield (
                        b"--"
                        + boundary.encode()
                        + b"\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: "
                        + str(len(jpeg)).encode()
                        + b"\r\n\r\n"
                        + jpeg
                        + b"\r\n"
                    )
            finally:
                session.jpeg_viewers = max(0, getattr(session, "jpeg_viewers", 1) - 1)

        return StreamingResponse(
            generate(),
            media_type=f"multipart/x-mixed-replace; boundary={boundary}",
        )

    @app.websocket("/api/ws/frames")
    async def ws_frames(ws: WebSocket) -> None:
        """Multiplex the latest JPEG of every session over one socket.

        Browsers cap HTTP/1.1 connections per host (~6), so a grid of 16
        MJPEG ``<img>`` tags would stall.  Instead the UI opens this single
        WebSocket; each binary message is ``12-byte session id + JPEG``.
        """
        await ws.accept()
        ws_tenant = ws.scope.get("state", {}).get("cabinet_tenant_id")
        last_sent: dict[str, int] = {}
        thumb_sent: dict[str, int] = {}
        sent_at: dict[str, float] = {}
        # ?mode=meta: raw frames + overlay metadata (the cabinet draws boxes
        # itself), plus the live event feed as text messages.
        meta_mode = ws.query_params.get("mode") == "meta"
        # What the viewer told us it shows large, and whether it is zoomed in
        # on it ("hires": send that camera at full resolution). Until it says
        # anything (an older page), every camera is sent at full rate, as before.
        focus: dict = {"known": False, "id": None, "hires": False}
        counted: set = set()
        # Which frames this viewer needs: raw + metadata, or the annotated JPEG.
        viewer_attr = "meta_viewers" if meta_mode else "jpeg_viewers"
        feed_seq: dict[str, int] = {}
        # ?flow=1: the page acknowledges every frame, and we send no faster
        # than its link carries (storeguard.dashboard.live_flow).
        pacer = LinkPacer() if meta_mode and ws.query_params.get("flow") == "1" else None

        def _count(session, delta: int) -> None:
            setattr(session, viewer_attr, max(0, getattr(session, viewer_attr, 0) + delta))

        async def _watch_disconnect() -> None:
            # Reading is the only way to observe a client close while no frames
            # are flowing (an idle/down grid). The only message that means
            # anything is {"focus": <session id or null>, "hires": <bool>}; the
            # rest is ignored.
            try:
                while True:
                    message = await ws.receive()
                    if message.get("type") == "websocket.disconnect":
                        return
                    text = message.get("text")
                    if not text:
                        continue
                    try:
                        data = json.loads(text)
                    except ValueError:
                        continue
                    if isinstance(data, dict) and "ack" in data and pacer is not None:
                        try:
                            pacer.on_ack(int(data["ack"]))
                        except (TypeError, ValueError):
                            pass
                        continue
                    if isinstance(data, dict) and "focus" in data:
                        value = data["focus"]
                        focus["known"] = True
                        focus["id"] = value if isinstance(value, str) else None
                        focus["hires"] = data.get("hires") is True
            except Exception:  # noqa: BLE001
                return

        recv_task = asyncio.create_task(_watch_disconnect())
        try:
            while not recv_task.done():
                with app.state.session_lock:
                    sessions = _visible(app.state.sessions.values(), ws_tenant)
                live_ids = {s.id for s in sessions}
                for known in list(last_sent):
                    if known not in live_ids:
                        del last_sent[known]
                        sent_at.pop(known, None)
                        thumb_sent.pop(known, None)
                now = time.monotonic()
                sent_any = False
                for session in sessions:
                    if session not in counted:
                        counted.add(session)
                        _count(session, +1)
                for session in list(counted):
                    if session.id not in live_ids:
                        counted.discard(session)
                        _count(session, -1)
                if pacer is not None:
                    pacer.tick(now)
                light = pacer is not None and pacer.light
                tile_gap = LIGHT_TILE_GAP if light else 1.0 / _TILE_FPS
                if pacer is not None and focus["known"]:
                    # The big picture first, then the tiles that waited longest.
                    sessions = sorted(
                        sessions, key=lambda x: (x.id != focus["id"], sent_at.get(x.id, -1e9))
                    )
                if meta_mode:
                    contexts = {id(x.context): x.context for x in sessions if x.context is not None}
                    for ctx in contexts.values():
                        items = ctx.feed_since(feed_seq.get(ctx.uid, 0))
                        if items:
                            feed_seq[ctx.uid] = items[-1]["seq"]
                            await ws.send_text(json.dumps({"type": "feed", "items": items}))
                for session in sessions:
                    if meta_mode:
                        # A camera shown as a small tile gets a few frames a
                        # second; the one shown large gets every frame.
                        is_tile = focus["known"] and session.id != focus["id"]
                        focused = focus["known"] and session.id == focus["id"]
                        if is_tile and now - sent_at.get(session.id, -1e9) < tile_gap:
                            continue
                        # ...and a thumbnail is all a tile needs.
                        peek_thumb = getattr(session, "peek_thumb", None) if is_tile else None
                        if peek_thumb is not None:
                            res = peek_thumb(thumb_sent.get(session.id, 0))
                            if res is None:
                                continue
                            jpeg, meta, thumb_seq = res
                            if pacer is not None and not pacer.tile_room(len(jpeg)):
                                continue
                            thumb_sent[session.id] = thumb_seq
                            big = False
                        else:
                            res = session.peek_meta(last_sent.get(session.id, 0))
                            if res is None:
                                continue
                            jpeg, meta, seq = res
                            big = not is_tile
                            if pacer is not None:
                                if focused:
                                    pacer.frame_ready(session.id, seq)
                                if not (pacer.big_room() if big else pacer.tile_room(len(jpeg))):
                                    continue  # the link is busy: a newer frame next time
                            last_sent[session.id] = seq
                            # Zoomed in: the camera's own resolution instead
                            # of the 960 px live picture (the boxes come from
                            # the analysed frame, a moment older - unnoticeable).
                            full_jpeg = getattr(session, "full_jpeg", None)
                            if focus["hires"] and focused and full_jpeg:
                                jpeg = await asyncio.to_thread(full_jpeg) or jpeg
                                if light:
                                    jpeg = await asyncio.to_thread(lighter_jpeg, jpeg, LIGHT_ZOOM_WIDTH)
                            elif light and big:
                                jpeg = await asyncio.to_thread(lighter_jpeg, jpeg, LIGHT_WIDTH)
                            if light and big:
                                meta = {**meta, "light": True}  # the page says why
                            if pacer is not None and focused:
                                pacer.delivered()
                        sent_at[session.id] = now
                        blob = json.dumps(meta).encode("utf-8")
                        payload = (
                            session.id.encode("ascii") + struct.pack(">I", len(blob)) + blob + jpeg
                        )
                        await ws.send_bytes(payload)
                        if pacer is not None:
                            pacer.on_send(len(payload), big)
                        sent_any = True
                        continue
                    result = session.peek_jpeg(last_sent.get(session.id, 0))
                    if result is None:
                        continue
                    jpeg, seq = result
                    last_sent[session.id] = seq
                    await ws.send_bytes(session.id.encode("ascii") + jpeg)
                    sent_any = True
                await asyncio.sleep(0.02 if sent_any else 0.05)
        except WebSocketDisconnect:
            return
        except Exception:  # noqa: BLE001 — client gone mid-send; nothing to do
            return
        finally:
            recv_task.cancel()
            for session in counted:
                _count(session, -1)

    # ---- hard frames review ("Обучение ИИ", re-training step 3) ----
    # The frames live on this PC (storeguard.hard_frames); the cabinet only
    # reaches them through /live, where writing needs the "cams_edit" right.

    def _hard_root() -> Path:
        return Path(app.state.detector.hard_frames_dir or "data/hard_frames")

    @app.get("/api/hard-frames")
    def hard_frames_list(status: str = "todo", limit: int = 100) -> JSONResponse:
        if status not in ("todo", "approved", "rejected", "all"):
            raise HTTPException(status_code=422, detail="bad status")
        return JSONResponse(review.list_frames(_hard_root(), status, min(max(limit, 0), 500)))

    @app.get("/api/hard-frames/frame")
    def hard_frame(id: str) -> JSONResponse:  # noqa: A002 — the query parameter's name
        try:
            return JSONResponse(review.get_frame(_hard_root(), id))
        except review.FrameNotFound:
            raise HTTPException(status_code=404, detail="frame not found") from None

    @app.get("/api/hard-frames/image")
    def hard_frame_image(id: str) -> FileResponse:  # noqa: A002
        try:
            jpg = review.frame_path(_hard_root(), id)
        except review.FrameNotFound:
            raise HTTPException(status_code=404, detail="frame not found") from None
        return FileResponse(jpg, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})

    @app.post("/api/hard-frames/review")
    def hard_frame_review(body: HardFrameReview) -> JSONResponse:
        try:
            return JSONResponse(review.save_review(_hard_root(), body.id, body.status, body.boxes))
        except review.FrameNotFound:
            raise HTTPException(status_code=404, detail="frame not found") from None
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

    if _STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")
        # The Vue build uses a relative base ("./assets/...") so its asset
        # URLs resolve correctly both served standalone at "/" and proxied
        # under "/live/" through the cloud cabinet — either way that
        # resolves to "<prefix>/assets/...", not "/static/assets/...".
        assets_dir = _STATIC_DIR / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    return app


def serve(
    host: str = "127.0.0.1",
    port: int = 8765,
    detector: DetectorCfg | None = None,
    data_dir: str | Path | None = None,
    zones: list[Zone] | None = None,
    checkout_dwell_sec: float = 2.0,
    agent_server: str | None = None,
    agent_key: str | None = None,
    action: ActionCfg | None = None,
) -> None:
    """Run the dashboard with uvicorn (blocking)."""
    import uvicorn

    app = create_app(
        detector=detector,
        data_dir=Path(data_dir) if data_dir is not None else Path("data"),
        zones=zones,
        checkout_dwell_sec=checkout_dwell_sec,
        agent_server=agent_server,
        agent_key=agent_key,
        action=action,
    )
    uvicorn.run(app, host=host, port=port, log_level="info")
