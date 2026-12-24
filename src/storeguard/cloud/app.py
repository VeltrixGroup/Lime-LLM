"""FastAPI app factory for the storeguard cloud control plane.

Phase 0 surface: health check + email/password auth (signup, login, logout),
``/api/me``, and a tenant-scoped ``/api/org/members`` that demonstrates the
isolation guarantee.  Detection, camera config, and event storage arrive in
later phases; nothing here touches the GPU pipeline.
"""

from __future__ import annotations

import ipaddress
import re
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    HTTPException,
    Request,
    UploadFile,
)
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func, select
from sqlalchemy.orm import Session, joinedload, selectinload
from starlette.middleware.sessions import SessionMiddleware

from storeguard.cloud import lime_crm, mailer, services, telegram
from storeguard.cloud.live_proxy import LoginRequired, build_live_proxy_router
from storeguard.cloud.auth import (
    password_version,
    current_agent,
    current_membership,
    current_user,
    login_session,
    ensure_system_roles,
    logout_session,
    permissions_of,
    require_perm,
)
from storeguard.cloud.db import (
    Base,
    add_missing_columns,
    build_engine,
    build_session_factory,
    get_db,
)
from storeguard.cloud.models import (
    ROLE_OWNER,
    category_of,
    AgentKey,
    Camera,
    CameraDefaults,
    CameraZone,
    Event,
    LimeCrmConfig,
    Membership,
    PasswordResetToken,
    TelegramConfig,
    Tenant,
    User,
)
from storeguard.cloud.schemas import (
    AddMemberRequest,
    AgentConfigOut,
    AgentKeyCreated,
    AgentKeyCreateRequest,
    AgentKeyOut,
    AgentKeysOut,
    CameraCheck,
    CameraCheckOut,
    CameraDefaultsIn,
    CameraDefaultsOut,
    CameraIn,
    CameraOut,
    CamerasOut,
    CameraUpdate,
    ChangePasswordRequest,
    EventFaceIn,
    EventIn,
    EventOut,
    EventsOut,
    ForgotPasswordRequest,
    LimeCrmConfigIn,
    LimeCrmConfigOut,
    LoginRequest,
    MeOut,
    MembersOut,
    MemberOut,
    ResetPasswordRequest,
    SignupRequest,
    TelegramConfigIn,
    TelegramConfigOut,
    TenantOut,
    UpdateMemberRequest,
    UserOut,
    ZoneOut,
    ZonesIn,
    DEFAULT_STREAM_PATH,
    NoSubStream,
    build_camera_source,
    camera_ip,
    camera_label,
    camera_login,
    with_login,
    normalize_email,
    normalize_phone,
)
from storeguard.cloud.security import (
    generate_agent_token,
    generate_reset_token,
    hash_password,
    hash_token,
    verify_password,
)
from storeguard.cloud.settings import get_settings

_STATIC_DIR = Path(__file__).resolve().parent / "static"
#: Clip types the cabinet plays / shows inline.
_SAFE_CLIP_TYPES = frozenset({
    "video/mp4", "video/webm", "video/quicktime", "video/x-m4v",
    "image/jpeg", "image/png", "image/gif",
})
_CLIP_EXTS = {".mp4", ".webm", ".mov", ".m4v", ".jpg", ".jpeg", ".png", ".gif"}
def _probe_camera(source: str) -> CameraCheckOut:
    """Check a stream and say how far it got (see :mod:`storeguard.rtsp_probe`).

    Runs from wherever this cloud process is hosted — only meaningful when
    it can reach the camera's network (true for a local/on-prem instance;
    not for one hosted away from the store, where only the edge agent can
    reach the LAN). Takes at most ~20 s: RTSP answer, then one picture.
    """
    from storeguard.rtsp_probe import probe

    result = probe(source)
    return CameraCheckOut(ok=result.ok, stage=result.stage, message=result.message)


def _make_source(
    kind: str,
    defaults: CameraDefaults | None,
    *,
    ip: str | None,
    source: str | None,
    port: int | None,
    stream_path: str,
    onvif_port: int | None,
    stream: str,
    username: str,
    password: str,
) -> str:
    """The RTSP link detection opens, for a camera of ``kind``.

    "onvif" asks the camera over the network (a few seconds) and raises
    :class:`~storeguard.cloud.onvif.OnvifError` with the reason if it can't.
    """
    if kind == "rtsp":
        if not source:
            raise HTTPException(status_code=422, detail="source is required")
        return source
    if not ip:
        raise HTTPException(status_code=422, detail="ip is required")
    if kind == "hikvision":
        try:
            return build_camera_source(
                ip, defaults, port=port, stream_path=stream_path, username=username,
                password=password, stream=stream or "main",
            )
        except NoSubStream as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Не удалось определить доп. поток для пути «{exc}». Выберите основной поток "
                       "или впишите путь доп. потока в поле «Путь потока» (например /ch1/sub/av_stream).",
            ) from None
    from storeguard.cloud import onvif

    user, pw = camera_login(username, password, defaults)
    return onvif.get_rtsp_url(ip, onvif_port or onvif.DEFAULT_PORT, user, pw, stream or "main")


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    return slug[:100] or "org"


def _unique_slug(db: Session, name: str) -> str:
    """A tenant slug derived from ``name``, suffixed until unique."""
    base = _slugify(name)
    slug = base
    n = 2
    while db.scalar(select(Tenant.id).where(Tenant.slug == slug)) is not None:
        slug = f"{base}-{n}"
        n += 1
    return slug


def _me_payload(db: Session, user: User, tenant: Tenant, membership: Membership) -> MeOut:
    roles = ensure_system_roles(db, tenant.id)
    role = roles.get(membership.role)
    return MeOut(
        user=UserOut(
            id=user.id, email=user.email, full_name=user.full_name, phone=user.phone
        ),
        tenant=TenantOut(
            id=tenant.id,
            name=tenant.name,
            slug=tenant.slug,
            role=membership.role,
            role_name=role.name if role else membership.role,
            permissions=sorted(permissions_of(db, membership)),
        ),
    )


def _check_role_assignable(db: Session, tenant_id: str, role: str, actor: Membership) -> None:
    """404 for a role that doesn't exist here; only an owner may hand out "owner"."""
    roles = ensure_system_roles(db, tenant_id)
    if role not in roles:
        raise HTTPException(status_code=400, detail=f"unknown role {role!r}")
    if role == ROLE_OWNER and actor.role != ROLE_OWNER:
        raise HTTPException(status_code=403, detail="only an owner can make owners")


def _member_out(m: Membership) -> MemberOut:
    return MemberOut(
        id=m.user.id,
        email=m.user.email,
        full_name=m.user.full_name,
        role=m.role,
        phone=m.user.phone,
        last_login_at=m.user.last_login_at,
    )


def _is_ip(value: str) -> bool:
    try:
        ipaddress.ip_address(value)
    except ValueError:
        return False
    return True


def _camera_out(cam: Camera, with_source: bool = True) -> CameraOut:
    """``with_source=False`` hides the RTSP URL (it embeds the camera password)."""
    return CameraOut(
        id=cam.id,
        name=cam.name,
        source=cam.source if with_source else camera_label(cam.source),
        label=camera_label(cam.source),
        ip=camera_ip(cam.source),
        kind=cam.kind or "rtsp",
        username=cam.username or "",
        password_set=bool(cam.password),
        port=cam.port,
        stream_path=cam.stream_path or "",
        onvif_port=cam.onvif_port,
        stream=cam.stream or "main",
        process_every=cam.process_every,
        analysis_fps=cam.analysis_fps,
        enabled=cam.enabled,
        zones=[ZoneOut(id=z.id, name=z.name, points=z.points) for z in cam.zones],
    )


_CONNECTION_FIELDS = frozenset(
    {"kind", "source", "ip", "port", "stream_path", "onvif_port", "stream", "username", "password"}
)


def _update_connection(db: Session, cam: Camera, body: CameraUpdate, tenant_id: str) -> None:
    """Apply a PATCH's connection fields; rebuild the link only if something changed.

    Only a real change goes back to the camera (an ONVIF one is asked again),
    so renaming a camera or editing its zones works while it is offline.
    Older clients send just ``ip`` (rebuild from the shared login) or just
    ``source`` (a ready link): both still work.
    """
    sent = body.model_fields_set & _CONNECTION_FIELDS
    if not sent:
        return
    kind = body.kind or cam.kind or "rtsp"
    if "kind" not in sent:
        if body.ip:
            kind = cam.kind if cam.kind in ("hikvision", "onvif") else "hikvision"
        elif body.source:
            kind = "rtsp"
    username = (body.username or "") if "username" in sent else (cam.username or "")
    if body.password:
        password = body.password
    elif username and username == cam.username:
        password = cam.password  # an empty password field keeps the saved one
    else:
        password = ""
    new = {
        "kind": kind,
        "ip": body.ip or camera_ip(cam.source),
        "source": body.source if kind == "rtsp" and body.source else None,
        "port": (body.port if "port" in sent else cam.port) if kind == "hikvision" else None,
        "stream_path": ((body.stream_path or "") if "stream_path" in sent else (cam.stream_path or ""))
        if kind == "hikvision" else "",
        "onvif_port": (body.onvif_port if "onvif_port" in sent else cam.onvif_port)
        if kind == "onvif" else None,
        "stream": body.stream or cam.stream or "main",
        "username": username if kind != "rtsp" else "",
        "password": password if kind != "rtsp" and username else "",
    }
    old = {
        "kind": cam.kind, "ip": camera_ip(cam.source), "source": None,
        "port": cam.port, "stream_path": cam.stream_path or "", "onvif_port": cam.onvif_port,
        "stream": cam.stream or "main", "username": cam.username or "", "password": cam.password or "",
    }
    if new["source"] == cam.source:
        new["source"] = None
    if new == old:
        return
    from storeguard.cloud.onvif import OnvifError

    if kind == "rtsp":
        source = new["source"] or cam.source
    else:
        try:
            source = _make_source(
                kind, db.get(CameraDefaults, tenant_id), ip=new["ip"], source=None,
                port=new["port"], stream_path=new["stream_path"], onvif_port=new["onvif_port"],
                stream=new["stream"], username=new["username"], password=new["password"],
            )
        except OnvifError as exc:
            raise HTTPException(status_code=400, detail=exc.message) from None
    cam.source = source
    for field in ("kind", "port", "stream_path", "onvif_port", "stream", "username", "password"):
        setattr(cam, field, new[field])


def _get_camera(db: Session, tenant_id: str, camera_id: str) -> Camera:
    """Load a camera scoped to ``tenant_id`` (the isolation boundary), or 404."""
    cam = db.scalar(
        select(Camera)
        .where(Camera.id == camera_id, Camera.tenant_id == tenant_id)
        .options(selectinload(Camera.zones))
    )
    if cam is None:
        raise HTTPException(status_code=404, detail="camera not found")
    return cam


def _agent_key_out(k: AgentKey) -> AgentKeyOut:
    return AgentKeyOut(
        id=k.id,
        name=k.name,
        prefix=k.token_prefix,
        revoked=k.revoked,
        created_at=k.created_at,
        last_seen_at=k.last_seen_at,
    )


def _event_out(e: Event, employee_name: str | None = None) -> EventOut:
    return EventOut(
        id=e.id,
        kind=e.kind,
        message=e.message,
        camera_id=e.camera_id,
        camera_name=e.camera_name,
        person_id=e.person_id,
        track_id=e.track_id,
        score=e.score,
        ts=e.ts,
        created_at=e.created_at,
        has_clip=bool(e.clip_path),
        status=e.status or "new",
        category=category_of(e.kind),
        employee_id=e.employee_id,
        employee_name=employee_name,
        duration_sec=e.duration_sec,
    )


def create_cloud_app(
    *,
    database_url: str | None = None,
    secret_key: str | None = None,
    create_tables: bool = False,
    secure_cookies: bool | None = None,
    events_dir: str | None = None,
    live_app: FastAPI | None = None,
    start_bot: bool = False,
) -> FastAPI:
    """Build the control-plane FastAPI app.

    Args:
        database_url: SQLAlchemy URL; defaults to settings (SQLite in dev).
        secret_key: Session-signing key; defaults to settings.
        create_tables: If True, ``create_all`` the schema on startup — handy for
            tests and first-run dev.  Production uses Alembic migrations instead.
        secure_cookies: Force the Secure cookie flag; defaults to settings.
        live_app: The detection dashboard app, run in this same process and
            served under ``/live/`` (one port for everything, when cameras
            and control panel are on the same PC). Without it, ``/live/`` is
            proxied to a separate ``storeguard dashboard`` process at
            ``settings.dashboard_upstream_url``.
        start_bot: Run the Telegram bot loop (/start linking, review buttons,
            reminders) in the background. Off by default so tests stay offline.
    """
    settings = get_settings()
    database_url = database_url or settings.database_url
    secret_key = secret_key or settings.secret_key
    secure = settings.secure_cookies if secure_cookies is None else secure_cookies

    engine = build_engine(database_url)
    session_factory = build_session_factory(engine)
    if create_tables:
        Base.metadata.create_all(engine)
        added = add_missing_columns(engine)
        if added:
            from rich.console import Console

            Console(stderr=True).print(
                f"[yellow]--dev: added {len(added)} new column(s) to the existing "
                f"database: {', '.join(added)}[/yellow]"
            )

    events_root = Path(events_dir or settings.events_dir)
    events_root.mkdir(parents=True, exist_ok=True)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        poller = None
        if start_bot:
            from storeguard.cloud.tgbot import BotPoller

            poller = BotPoller(session_factory, settings.public_base_url)
            poller.start()
        try:
            # A mounted sub-app's own lifespan never runs on its own; run it
            # here so the dashboard still stops its camera threads on shutdown.
            if live_app is None:
                yield
            else:
                async with live_app.router.lifespan_context(live_app):
                    if settings.autostart_cameras:
                        threading.Thread(
                            target=_autostart_cameras, name="camera-autostart", daemon=True
                        ).start()
                    yield
        finally:
            if poller is not None:
                poller.stop()

    def _autostart_cameras() -> None:
        """Start every store's enabled cameras (see the live app's start_store)."""
        from rich.console import Console as _Console

        start_store = getattr(live_app.state, "start_store", None)
        if start_store is None:
            return
        with session_factory() as db:
            tenants = list(db.scalars(
                select(Camera.tenant_id).where(Camera.enabled.is_(True)).distinct()
            ))
        for tenant_id in tenants:
            try:
                started = start_store(tenant_id)
            except Exception as exc:  # noqa: BLE001 — the panel must start anyway
                _Console(stderr=True).print(f"[yellow]Camera autostart failed: {exc}[/yellow]")
                continue
            if started:
                _Console(stderr=True).print(f"[green]Started {started} camera(s) by itself.[/green]")

    app = FastAPI(
        title="storeguard cloud",
        version="0.1.0",
        openapi_url="/api/openapi.json",
        docs_url="/api/docs",
        redoc_url=None,
        lifespan=lifespan,
    )
    app.add_middleware(
        SessionMiddleware,
        secret_key=secret_key,
        session_cookie=settings.session_cookie,
        max_age=settings.session_max_age,
        same_site="lax",
        https_only=secure,
    )
    app.state.engine = engine
    app.state.session_factory = session_factory
    app.state.events_root = events_root
    app.state.agent_clip_max_mb = settings.agent_clip_max_mb

    def direct_port(tenant_id: str):
        """In-process agent for the embedded dashboard (one-port mode)."""
        from storeguard.cloud.direct import DirectCloud

        return DirectCloud(session_factory, tenant_id, settings.public_base_url)

    app.state.direct_port = direct_port

    from storeguard.cloud.agent_api import build_agent_router
    from storeguard.cloud.panel_api import build_panel_router

    app.include_router(build_panel_router(settings.public_base_url))
    from storeguard.cloud.faces_api import build_faces_router

    app.include_router(build_faces_router())
    app.include_router(build_agent_router(session_factory, settings.public_base_url))

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "service": "storeguard-cloud"}

    @app.post("/api/auth/signup", response_model=MeOut, status_code=201)
    def signup(
        body: SignupRequest, request: Request, db: Session = Depends(get_db)
    ) -> MeOut:
        """Create an organization + its owner user, and log them in."""
        allow = settings.allow_signup
        if allow is None:
            # A store PC serves one store: once it exists, a stranger who can
            # reach the panel must not be able to make a store of their own.
            allow = live_app is None or db.scalar(select(Tenant.id).limit(1)) is None
        if not allow:
            raise HTTPException(status_code=403, detail="signup is closed")
        email = normalize_email(body.email)
        if db.scalar(select(User.id).where(User.email == email)) is not None:
            raise HTTPException(status_code=409, detail="email already registered")
        if body.phone and db.scalar(select(User.id).where(User.phone == body.phone)):
            raise HTTPException(status_code=409, detail="phone already registered")

        tenant = Tenant(
            name=body.org_name.strip(),
            slug=_unique_slug(db, body.org_name),
            address=body.address.strip(),
        )
        user = User(
            email=email,
            password_hash=hash_password(body.password),
            full_name=body.full_name.strip(),
            phone=body.phone or None,
            last_login_at=datetime.now(timezone.utc),
        )
        db.add(tenant)
        db.add(user)
        db.flush()  # assign ids before creating the membership
        membership = Membership(user_id=user.id, tenant_id=tenant.id, role=ROLE_OWNER)
        db.add(membership)
        ensure_system_roles(db, tenant.id)
        db.commit()

        login_session(request, user.id, tenant.id, user.password_hash)
        return _me_payload(db, user, tenant, membership)

    @app.post("/api/auth/login", response_model=MeOut)
    def login(
        body: LoginRequest, request: Request, db: Session = Depends(get_db)
    ) -> MeOut:
        """Authenticate and start a session on the user's first tenant."""
        if "@" in body.email:
            user = db.scalar(select(User).where(User.email == normalize_email(body.email)))
        else:
            user = db.scalar(select(User).where(User.phone == body.email))
        # Verify even when the user is missing would let attackers time the
        # difference; a constant-ish path is fine here since bcrypt dominates.
        if user is None or not verify_password(body.password, user.password_hash):
            raise HTTPException(status_code=401, detail="invalid email or password")
        if not user.is_active:
            raise HTTPException(status_code=403, detail="account disabled")

        membership = db.scalar(
            select(Membership)
            .where(Membership.user_id == user.id)
            .order_by(Membership.created_at)
        )
        if membership is None:
            raise HTTPException(status_code=403, detail="no organization for this user")

        tenant = db.get(Tenant, membership.tenant_id)
        user.last_login_at = datetime.now(timezone.utc)
        db.commit()
        login_session(request, user.id, tenant.id, user.password_hash)
        return _me_payload(db, user, tenant, membership)

    @app.post("/api/auth/logout")
    def logout(request: Request) -> dict:
        logout_session(request)
        return {"ok": True}

    @app.get("/api/me", response_model=MeOut)
    def me(
        db: Session = Depends(get_db),
        membership: Membership = Depends(current_membership),
    ) -> MeOut:
        payload = _me_payload(db, membership.user, membership.tenant, membership)
        db.commit()  # system roles may have just been seeded
        return payload

    @app.get("/api/org/members", response_model=MembersOut)
    def org_members(
        db: Session = Depends(get_db),
        membership: Membership = Depends(current_membership),
    ) -> MembersOut:
        """List members of the caller's active tenant (tenant-scoped)."""
        rows = (
            db.scalars(
                select(Membership)
                .where(Membership.tenant_id == membership.tenant_id)
                .options(joinedload(Membership.user))
                .order_by(Membership.created_at)
            )
            .all()
        )
        return MembersOut(members=[_member_out(m) for m in rows])

    def _count_owners(db: Session, tenant_id: str) -> int:
        return (
            db.scalar(
                select(func.count())
                .select_from(Membership)
                .where(
                    Membership.tenant_id == tenant_id,
                    Membership.role == ROLE_OWNER,
                )
            )
            or 0
        )

    @app.post("/api/org/members", response_model=MemberOut, status_code=201)
    def add_member(
        body: AddMemberRequest,
        db: Session = Depends(get_db),
        owner: Membership = Depends(require_perm("users")),
    ) -> MemberOut:
        """Create a new user and add them to this tenant ("users" permission)."""
        _check_role_assignable(db, owner.tenant_id, body.role, owner)
        phone = normalize_phone(body.phone) if body.phone.strip() else None
        if phone and db.scalar(select(User.id).where(User.phone == phone)):
            raise HTTPException(status_code=409, detail="a user with this phone exists")
        email = normalize_email(body.email)
        if db.scalar(select(User.id).where(User.email == email)) is not None:
            # Cross-org invites (adding an existing account to another tenant)
            # come in a later phase; for now a member is a fresh account.
            raise HTTPException(
                status_code=409,
                detail="a user with this email already exists",
            )
        user = User(
            email=email,
            password_hash=hash_password(body.password),
            full_name=body.full_name.strip(),
            phone=phone,
        )
        db.add(user)
        db.flush()
        membership = Membership(user_id=user.id, tenant_id=owner.tenant_id, role=body.role)
        db.add(membership)
        db.commit()
        db.refresh(membership)
        return _member_out(membership)

    @app.patch("/api/org/members/{user_id}", response_model=MemberOut)
    def update_member(
        user_id: str,
        body: UpdateMemberRequest,
        db: Session = Depends(get_db),
        owner: Membership = Depends(require_perm("users")),
    ) -> MemberOut:
        """Change a member's role (can't demote the last owner)."""
        _check_role_assignable(db, owner.tenant_id, body.role, owner)
        membership = db.scalar(
            select(Membership).where(
                Membership.user_id == user_id,
                Membership.tenant_id == owner.tenant_id,
            )
        )
        if membership is None:
            raise HTTPException(status_code=404, detail="member not found")
        if (
            membership.role == ROLE_OWNER
            and body.role != ROLE_OWNER
            and _count_owners(db, owner.tenant_id) <= 1
        ):
            raise HTTPException(status_code=409, detail="cannot demote the last owner")
        if membership.role == ROLE_OWNER and owner.role != ROLE_OWNER:
            raise HTTPException(status_code=403, detail="only an owner can change owners")
        membership.role = body.role
        db.commit()
        return _member_out(membership)

    @app.delete("/api/org/members/{user_id}")
    def remove_member(
        user_id: str,
        db: Session = Depends(get_db),
        owner: Membership = Depends(require_perm("users")),
    ) -> dict:
        """Owner-only: remove a member from this tenant (not the last owner)."""
        membership = db.scalar(
            select(Membership).where(
                Membership.user_id == user_id,
                Membership.tenant_id == owner.tenant_id,
            )
        )
        if membership is None:
            raise HTTPException(status_code=404, detail="member not found")
        if membership.role == ROLE_OWNER and _count_owners(db, owner.tenant_id) <= 1:
            raise HTTPException(status_code=409, detail="cannot remove the last owner")
        if membership.role == ROLE_OWNER and owner.role != ROLE_OWNER:
            raise HTTPException(status_code=403, detail="only an owner can remove owners")
        db.delete(membership)
        db.commit()
        return {"removed": True, "user_id": user_id}

    @app.post("/api/auth/change-password")
    def change_password(
        body: ChangePasswordRequest,
        request: Request,
        db: Session = Depends(get_db),
        user: User = Depends(current_user),
    ) -> dict:
        """Change the caller's own password (verifies the current one).

        Every other login of this user ends; this one stays logged in.
        """
        if not verify_password(body.current_password, user.password_hash):
            raise HTTPException(status_code=403, detail="current password is incorrect")
        user.password_hash = hash_password(body.new_password)
        db.commit()
        request.session["pwv"] = password_version(user.password_hash)
        return {"ok": True}

    @app.post("/api/auth/forgot-password", status_code=202)
    def forgot_password(
        body: ForgotPasswordRequest, background: BackgroundTasks, db: Session = Depends(get_db)
    ) -> dict:
        """Email a reset link if the address has an account.

        Always responds the same way whether or not the email exists —
        otherwise the endpoint would let anyone probe which emails are
        registered. The actual send happens off the request so a slow SMTP
        server can't hold the connection open.
        """
        user = db.scalar(select(User).where(User.email == normalize_email(body.email)))
        if user is not None:
            raw_token = generate_reset_token()
            db.add(
                PasswordResetToken(
                    user_id=user.id,
                    token_hash=hash_token(raw_token),
                    expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
                )
            )
            db.commit()
            reset_url = f"{settings.public_base_url.rstrip('/')}/reset-password?token={raw_token}"
            background.add_task(
                mailer.send_password_reset_email,
                settings.smtp_host,
                settings.smtp_port,
                settings.smtp_username,
                settings.smtp_password,
                settings.smtp_use_tls,
                settings.smtp_from_email,
                user.email,
                reset_url,
            )
        return {"sent": True}

    @app.post("/api/auth/reset-password")
    def reset_password(body: ResetPasswordRequest, db: Session = Depends(get_db)) -> dict:
        """Set a new password from a reset-email token (single use, 1 hour)."""
        row = db.scalar(
            select(PasswordResetToken).where(
                PasswordResetToken.token_hash == hash_token(body.token)
            )
        )
        now = datetime.now(timezone.utc)
        # SQLite round-trips DateTime(timezone=True) as naive even though it
        # was written as aware UTC — normalize before comparing so this
        # doesn't blow up with "can't compare offset-naive and aware".
        expires_at = row.expires_at if row is not None else None
        if expires_at is not None and expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)
        if row is None or row.used_at is not None or expires_at < now:
            raise HTTPException(status_code=400, detail="invalid or expired reset link")
        user = db.get(User, row.user_id)
        if user is None:
            raise HTTPException(status_code=400, detail="invalid or expired reset link")
        user.password_hash = hash_password(body.new_password)
        row.used_at = now
        db.commit()
        return {"ok": True}

    # ---- cameras + zones (tenant-scoped) ----

    @app.get("/api/cameras", response_model=CamerasOut)
    def list_cameras(
        db: Session = Depends(get_db),
        membership: Membership = Depends(current_membership),
    ) -> CamerasOut:
        can_edit = "cams_edit" in permissions_of(db, membership)
        cams = (
            db.scalars(
                select(Camera)
                .where(Camera.tenant_id == membership.tenant_id)
                .options(selectinload(Camera.zones))
                .order_by(Camera.created_at)
            )
            .all()
        )
        return CamerasOut(cameras=[_camera_out(c, with_source=can_edit) for c in cams])

    @app.post("/api/cameras", response_model=CameraOut, status_code=201)
    def create_camera(
        body: CameraIn,
        db: Session = Depends(get_db),
        owner: Membership = Depends(require_perm("cams_edit")),
    ) -> CameraOut:
        from storeguard.cloud.onvif import OnvifError

        kind = body.kind or "hikvision"
        username = body.username or ""
        password = (body.password or "") if username else ""
        conn = {
            "port": body.port if kind == "hikvision" else None,
            "stream_path": (body.stream_path or "") if kind == "hikvision" else "",
            "onvif_port": body.onvif_port if kind == "onvif" else None,
            "stream": body.stream or "main",
        }
        try:
            # Hikvision / ONVIF by IP: port, path and login fall back to the
            # tenant's saved defaults; ONVIF asks the camera for its link.
            source = _make_source(
                kind, db.get(CameraDefaults, owner.tenant_id), ip=body.ip, source=body.source,
                username=username, password=password, **conn,
            )
        except OnvifError as exc:
            raise HTTPException(status_code=400, detail=exc.message) from None
        name = body.name.strip() or (body.ip or camera_label(source))[:120]
        if (
            db.scalar(
                select(Camera.id).where(
                    Camera.tenant_id == owner.tenant_id, Camera.name == name
                )
            )
            is not None
        ):
            raise HTTPException(
                status_code=409, detail="a camera with this name already exists"
            )
        cam = Camera(
            tenant_id=owner.tenant_id,
            name=name,
            source=source,
            kind=kind,
            username=username if kind != "rtsp" else "",
            password=password if kind != "rtsp" else "",
            process_every=body.process_every,
            analysis_fps=body.analysis_fps,
            enabled=body.enabled,
            **conn,
        )
        for z in body.zones:
            cam.zones.append(
                CameraZone(name=z.name, points=[list(p) for p in z.points])
            )
        db.add(cam)
        db.commit()
        return _camera_out(cam)

    @app.get("/api/cameras/{camera_id}", response_model=CameraOut)
    def get_camera(
        camera_id: str,
        db: Session = Depends(get_db),
        membership: Membership = Depends(current_membership),
    ) -> CameraOut:
        can_edit = "cams_edit" in permissions_of(db, membership)
        return _camera_out(_get_camera(db, membership.tenant_id, camera_id), with_source=can_edit)

    @app.patch("/api/cameras/{camera_id}", response_model=CameraOut)
    def update_camera(
        camera_id: str,
        body: CameraUpdate,
        db: Session = Depends(get_db),
        owner: Membership = Depends(require_perm("cams_edit")),
    ) -> CameraOut:
        cam = _get_camera(db, owner.tenant_id, camera_id)
        if body.name is not None:
            new_name = body.name.strip()
            if new_name != cam.name and (
                db.scalar(
                    select(Camera.id).where(
                        Camera.tenant_id == owner.tenant_id, Camera.name == new_name
                    )
                )
                is not None
            ):
                raise HTTPException(
                    status_code=409, detail="a camera with this name already exists"
                )
            cam.name = new_name
        _update_connection(db, cam, body, owner.tenant_id)
        if body.process_every is not None:
            cam.process_every = body.process_every
        if "analysis_fps" in body.model_fields_set:
            cam.analysis_fps = body.analysis_fps  # null: the store's default again
        if body.enabled is not None:
            cam.enabled = body.enabled
        db.commit()
        return _camera_out(cam)

    @app.delete("/api/cameras/{camera_id}")
    def delete_camera(
        camera_id: str,
        db: Session = Depends(get_db),
        owner: Membership = Depends(require_perm("cams_edit")),
    ) -> dict:
        cam = _get_camera(db, owner.tenant_id, camera_id)
        db.delete(cam)
        db.commit()
        return {"removed": True, "id": camera_id}

    @app.put("/api/cameras/{camera_id}/zones", response_model=CameraOut)
    def set_camera_zones(
        camera_id: str,
        body: ZonesIn,
        db: Session = Depends(get_db),
        owner: Membership = Depends(require_perm("cams_edit")),
    ) -> CameraOut:
        """Replace a camera's entire zone set (owner only)."""
        cam = _get_camera(db, owner.tenant_id, camera_id)
        cam.zones.clear()  # delete-orphan removes the old rows on flush
        for z in body.zones:
            cam.zones.append(
                CameraZone(name=z.name, points=[list(p) for p in z.points])
            )
        db.commit()
        return _camera_out(cam)

    @app.post("/api/cameras/{camera_id}/test")
    def test_camera(
        camera_id: str,
        db: Session = Depends(get_db),
        owner: Membership = Depends(require_perm("cams_edit")),
    ) -> dict:
        """Check the camera's saved stream: answer, login, path, one picture (owner only)."""
        cam = _get_camera(db, owner.tenant_id, camera_id)
        return _probe_camera(cam.source).model_dump()

    @app.post("/api/cameras/check", response_model=CameraCheckOut)
    def check_camera(
        body: CameraCheck,
        db: Session = Depends(get_db),
        owner: Membership = Depends(require_perm("cams_edit")),
    ) -> CameraCheckOut:
        """Check the add/edit form's settings before saving them."""
        from storeguard.cloud.onvif import OnvifError

        stored = _get_camera(db, owner.tenant_id, body.camera_id) if body.camera_id else None
        kind = body.kind or "hikvision"
        username = body.username if body.username is not None else (stored.username if stored else "")
        password = body.password or ""
        if not password and stored is not None and username and username == stored.username:
            password = stored.password  # the form leaves a saved password empty
        try:
            source = _make_source(
                kind, db.get(CameraDefaults, owner.tenant_id),
                ip=body.ip or (camera_ip(stored.source) if stored else None),
                source=body.source or (stored.source if stored and kind == "rtsp" else None),
                port=body.port,
                stream_path=body.stream_path or "",
                onvif_port=body.onvif_port,
                stream=body.stream or "main",
                username=username,
                password=password,
            )
        except OnvifError as exc:
            return CameraCheckOut(ok=False, stage=exc.stage, message=exc.message)
        return _probe_camera(source)

    # ---- camera defaults (cabinet side, owner-only) ----
    #
    # Saved once per tenant so "add camera" only needs an IP address — the
    # username/password/port/stream path are filled in from here, the same
    # way an NVR client applies one saved credential set to every channel it
    # discovers instead of asking for a full URL each time.

    def _camera_defaults_out(cfg: CameraDefaults | None) -> CameraDefaultsOut:
        if cfg is None:
            return CameraDefaultsOut(
                username="", port=554, stream_path=DEFAULT_STREAM_PATH,
                password_set=False,
            )
        return CameraDefaultsOut(
            username=cfg.username,
            port=cfg.port,
            stream_path=cfg.stream_path,
            password_set=bool(cfg.password),
        )

    @app.get("/api/settings/camera-defaults", response_model=CameraDefaultsOut)
    def get_camera_defaults(
        db: Session = Depends(get_db),
        owner: Membership = Depends(require_perm("cams_edit")),
    ) -> CameraDefaultsOut:
        return _camera_defaults_out(db.get(CameraDefaults, owner.tenant_id))

    @app.put("/api/settings/camera-defaults", response_model=CameraDefaultsOut)
    def set_camera_defaults(
        body: CameraDefaultsIn,
        db: Session = Depends(get_db),
        owner: Membership = Depends(require_perm("cams_edit")),
    ) -> CameraDefaultsOut:
        cfg = db.get(CameraDefaults, owner.tenant_id)
        if cfg is None:
            cfg = CameraDefaults(tenant_id=owner.tenant_id)
            db.add(cfg)
        cfg.username = body.username.strip()
        cfg.port = body.port
        cfg.stream_path = body.stream_path  # already normalized to a bare path
        password = body.password.strip()
        if password:  # an empty password in the request keeps the stored one
            cfg.password = password
        # Re-point the cameras that use the shared login (and, for Hikvision
        # ones, the shared port/path) so a changed password reaches all of
        # them. Cameras with their own login, and ready RTSP links, are left
        # alone — saving the shared password used to overwrite those too.
        shared_login = camera_login("", "", cfg)
        for cam in db.scalars(
            select(Camera).where(Camera.tenant_id == owner.tenant_id)
        ):
            ip = camera_ip(cam.source)
            if cam.kind == "hikvision" and ip and _is_ip(ip):
                link = dict(port=cam.port, stream_path=cam.stream_path,
                            username=cam.username, password=cam.password)
                try:
                    cam.source = build_camera_source(ip, cfg, stream=cam.stream or "main", **link)
                except NoSubStream:  # the new shared path has no known sub stream
                    cam.source = build_camera_source(ip, cfg, **link)
                    cam.stream = "main"
            elif cam.kind == "onvif" and not cam.username:
                cam.source = with_login(cam.source, *shared_login)
        db.commit()
        return _camera_defaults_out(cfg)

    # ---- agent keys (cabinet side) ----

    @app.get("/api/agent-keys", response_model=AgentKeysOut)
    def list_agent_keys(
        db: Session = Depends(get_db),
        membership: Membership = Depends(current_membership),
    ) -> AgentKeysOut:
        keys = (
            db.scalars(
                select(AgentKey)
                .where(AgentKey.tenant_id == membership.tenant_id)
                .order_by(AgentKey.created_at)
            )
            .all()
        )
        return AgentKeysOut(keys=[_agent_key_out(k) for k in keys])

    @app.post("/api/agent-keys", response_model=AgentKeyCreated, status_code=201)
    def create_agent_key(
        body: AgentKeyCreateRequest,
        db: Session = Depends(get_db),
        owner: Membership = Depends(require_perm("settings")),
    ) -> AgentKeyCreated:
        """Mint a new edge-agent token (owner only). Plaintext shown once."""
        token = generate_agent_token()
        key = AgentKey(
            tenant_id=owner.tenant_id,
            name=body.name.strip(),
            token_prefix=token[:12],
            token_hash=hash_token(token),
        )
        db.add(key)
        db.commit()
        return AgentKeyCreated(
            id=key.id, name=key.name, prefix=key.token_prefix, token=token
        )

    @app.delete("/api/agent-keys/{key_id}")
    def revoke_agent_key(
        key_id: str,
        db: Session = Depends(get_db),
        owner: Membership = Depends(require_perm("settings")),
    ) -> dict:
        key = db.scalar(
            select(AgentKey).where(
                AgentKey.id == key_id, AgentKey.tenant_id == owner.tenant_id
            )
        )
        if key is None:
            raise HTTPException(status_code=404, detail="agent key not found")
        key.revoked = True
        db.commit()
        return {"revoked": True, "id": key_id}

    # ---- events (cabinet side) ----

    @app.get("/api/events", response_model=EventsOut)
    def list_events(
        limit: int = 200,
        person_id: str | None = None,
        db: Session = Depends(get_db),
        membership: Membership = Depends(require_perm("archive")),
    ) -> EventsOut:
        """Recent events for the tenant.

        Pass ``person_id`` to get one person's trail across every camera that
        saw them — the "which cameras detected this person" view.
        """
        limit = max(1, min(limit, 500))
        query = select(Event).where(Event.tenant_id == membership.tenant_id)
        if person_id:
            query = query.where(Event.person_id == person_id)
        rows = (
            db.scalars(query.order_by(Event.created_at.desc()).limit(limit)).all()
        )
        return EventsOut(events=[_event_out(e) for e in rows])

    @app.get("/api/events/{event_id}/clip")
    def get_event_clip(
        event_id: str,
        db: Session = Depends(get_db),
        membership: Membership = Depends(require_perm("archive")),
    ) -> FileResponse:
        ev = db.scalar(
            select(Event).where(
                Event.id == event_id, Event.tenant_id == membership.tenant_id
            )
        )
        if ev is None:
            raise HTTPException(status_code=404, detail="event not found")
        if not ev.clip_path or not Path(ev.clip_path).is_file():
            raise HTTPException(status_code=404, detail="no clip for this event")
        # The type comes from whoever uploaded the clip (an agent key): served
        # as given, "text/html" made a script run in the owner's cabinet.
        # Only known video/image types are shown inline; anything else downloads.
        media_type = (ev.clip_content_type or "").split(";")[0].strip().lower()
        headers = {"X-Content-Type-Options": "nosniff"}
        if media_type not in _SAFE_CLIP_TYPES:
            media_type = "application/octet-stream"
            headers["Content-Disposition"] = "attachment"
        return FileResponse(ev.clip_path, media_type=media_type, headers=headers)

    # ---- telegram settings (cabinet side, owner-only) ----

    def _telegram_out(cfg: TelegramConfig | None) -> TelegramConfigOut:
        if cfg is None:
            return TelegramConfigOut(enabled=False, chat_id="", token_set=False)
        return TelegramConfigOut(
            enabled=cfg.enabled,
            chat_id=cfg.chat_id,
            token_set=bool(cfg.bot_token),
            bot_username=cfg.bot_username,
            format=cfg.format,
            buttons=cfg.buttons,
            include_link=cfg.include_link,
            notify_offline=cfg.notify_offline,
            remind_min=cfg.remind_min,
            quiet_enabled=cfg.quiet_enabled,
            quiet_from=cfg.quiet_from,
            quiet_to=cfg.quiet_to,
            language=cfg.language,
            last_delivered_at=cfg.last_delivered_at,
        )

    @app.get("/api/settings/telegram", response_model=TelegramConfigOut)
    def get_telegram_settings(
        db: Session = Depends(get_db),
        owner: Membership = Depends(require_perm("settings")),
    ) -> TelegramConfigOut:
        return _telegram_out(db.get(TelegramConfig, owner.tenant_id))

    @app.put("/api/settings/telegram", response_model=TelegramConfigOut)
    def set_telegram_settings(
        body: TelegramConfigIn,
        db: Session = Depends(get_db),
        owner: Membership = Depends(require_perm("settings")),
    ) -> TelegramConfigOut:
        cfg = db.get(TelegramConfig, owner.tenant_id)
        if cfg is None:
            cfg = TelegramConfig(tenant_id=owner.tenant_id)
            db.add(cfg)
        cfg.enabled = body.enabled
        cfg.chat_id = body.chat_id.strip()
        token = body.bot_token.strip()
        if token:  # an empty token in the request keeps the stored one
            if token != cfg.bot_token:
                cfg.bot_username = ""
                cfg.update_offset = 0
            cfg.bot_token = token
        for field in (
            "format", "buttons", "include_link", "notify_offline", "remind_min",
            "quiet_enabled", "quiet_from", "quiet_to", "language",
        ):
            setattr(cfg, field, getattr(body, field))
        db.commit()
        return _telegram_out(cfg)

    @app.post("/api/settings/telegram/test")
    def test_telegram_settings(
        db: Session = Depends(get_db),
        owner: Membership = Depends(require_perm("settings")),
    ) -> dict:
        cfg = db.get(TelegramConfig, owner.tenant_id)
        if cfg is None or not cfg.bot_token or not cfg.chat_id:
            raise HTTPException(
                status_code=400, detail="set a bot token and chat id first"
            )
        ok = telegram.send_message(cfg.bot_token, cfg.chat_id, services.tg_text(cfg, "test"))
        if ok:
            cfg.last_delivered_at = services.utcnow()
            db.commit()
        return {"sent": ok}

    # ---- lime crm / generic webhook settings (cabinet side, owner-only) ----

    def _lime_crm_out(cfg: LimeCrmConfig | None) -> LimeCrmConfigOut:
        if cfg is None:
            return LimeCrmConfigOut(
                enabled=False, webhook_url="", auth_header="", token_set=False
            )
        return LimeCrmConfigOut(
            enabled=cfg.enabled,
            webhook_url=cfg.webhook_url,
            auth_header=cfg.auth_header,
            token_set=bool(cfg.auth_token),
        )

    @app.get("/api/settings/lime-crm", response_model=LimeCrmConfigOut)
    def get_lime_crm_settings(
        db: Session = Depends(get_db),
        owner: Membership = Depends(require_perm("settings")),
    ) -> LimeCrmConfigOut:
        return _lime_crm_out(db.get(LimeCrmConfig, owner.tenant_id))

    @app.put("/api/settings/lime-crm", response_model=LimeCrmConfigOut)
    def set_lime_crm_settings(
        body: LimeCrmConfigIn,
        db: Session = Depends(get_db),
        owner: Membership = Depends(require_perm("settings")),
    ) -> LimeCrmConfigOut:
        cfg = db.get(LimeCrmConfig, owner.tenant_id)
        if cfg is None:
            cfg = LimeCrmConfig(tenant_id=owner.tenant_id)
            db.add(cfg)
        cfg.enabled = body.enabled
        cfg.webhook_url = body.webhook_url.strip()
        cfg.auth_header = body.auth_header.strip()
        token = body.auth_token.strip()
        if token:  # an empty token in the request keeps the stored one
            cfg.auth_token = token
        db.commit()
        return _lime_crm_out(cfg)

    @app.post("/api/settings/lime-crm/test")
    def test_lime_crm_settings(
        db: Session = Depends(get_db),
        owner: Membership = Depends(require_perm("settings")),
    ) -> dict:
        cfg = db.get(LimeCrmConfig, owner.tenant_id)
        if cfg is None or not cfg.webhook_url:
            raise HTTPException(status_code=400, detail="set a webhook URL first")
        ok = lime_crm.send_notification(
            cfg.webhook_url,
            cfg.auth_header,
            cfg.auth_token,
            {
                "kind": "test",
                "message": "storeguard: test notification",
                "tenant_id": owner.tenant_id,
            },
        )
        return {"sent": ok}

    # ---- agent-facing API (edge agent authenticates with its token) ----

    @app.get("/api/agent/config", response_model=AgentConfigOut)
    def agent_config(
        db: Session = Depends(get_db),
        agent: AgentKey = Depends(current_agent),
    ) -> AgentConfigOut:
        """The edge agent pulls its tenant's cameras (with full sources)."""
        tenant = db.get(Tenant, agent.tenant_id)
        cams = (
            db.scalars(
                select(Camera)
                .where(Camera.tenant_id == agent.tenant_id)
                .options(selectinload(Camera.zones))
                .order_by(Camera.created_at)
            )
            .all()
        )
        return AgentConfigOut(
            tenant_id=tenant.id,
            tenant_name=tenant.name,
            cameras=[_camera_out(c) for c in cams],
            **services.agent_config_extras(db, agent.tenant_id),
        )

    @app.post("/api/agent/heartbeat")
    def agent_heartbeat(agent: AgentKey = Depends(current_agent)) -> dict:
        # last_seen_at is stamped by the current_agent dependency.
        return {"ok": True, "tenant_id": agent.tenant_id}

    @app.post("/api/agent/events", response_model=EventOut, status_code=201)
    def agent_push_event(
        body: EventIn,
        background: BackgroundTasks,
        db: Session = Depends(get_db),
        agent: AgentKey = Depends(current_agent),
    ) -> EventOut:
        try:
            ev = services.record_event(
                db,
                agent.tenant_id,
                kind=body.kind,
                message=body.message,
                camera_id=body.camera_id,
                person_id=body.person_id,
                track_id=body.track_id,
                score=body.score,
                ts=body.ts,
                employee_id=body.employee_id,
                duration_sec=body.duration_sec,
                face_jpeg=services.decode_face(body.face_jpeg_b64),
                face_embedding=body.face_embedding,
                stoplist_id=body.stoplist_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if ev is None:
            # Category switched off in the store's alert rules.
            raise HTTPException(status_code=409, detail="this incident type is turned off")

        # Every detection, not just ones that end up with a clip — off the
        # request path so a slow/down receiver can't delay the agent's push.
        crm = db.get(LimeCrmConfig, agent.tenant_id)
        if crm and crm.enabled and crm.webhook_url:
            background.add_task(
                lime_crm.send_notification,
                crm.webhook_url,
                crm.auth_header,
                crm.auth_token,
                services.webhook_payload(ev),
            )
        # Delivered once the clip arrives, or without it after a short wait
        # (camera offline, no frames, failed upload).
        services.schedule_delivery(db, session_factory, ev, settings.public_base_url)
        return _event_out(ev)

    @app.post("/api/agent/events/{event_id}/face")
    def agent_event_face(
        event_id: str,
        body: EventFaceIn,
        db: Session = Depends(get_db),
        agent: AgentKey = Depends(current_agent),
    ) -> dict:
        """A better photo of the incident's person's face, found after it was raised."""
        face = services.decode_face(body.face_jpeg_b64)
        if face is None:
            raise HTTPException(status_code=400, detail="face must be a JPEG under 200 KB")
        if not services.set_event_face(db, agent.tenant_id, event_id, face, body.face_embedding):
            raise HTTPException(status_code=404, detail="event not found")
        return {"ok": True}

    @app.post("/api/agent/events/{event_id}/clip", response_model=EventOut)
    async def agent_upload_clip(
        event_id: str,
        request: Request,
        background: BackgroundTasks,
        clip: UploadFile = File(...),
        db: Session = Depends(get_db),
        agent: AgentKey = Depends(current_agent),
    ) -> EventOut:
        """Attach a short alarm clip to an event (streamed, size-capped)."""
        ev = db.scalar(
            select(Event).where(
                Event.id == event_id, Event.tenant_id == agent.tenant_id
            )
        )
        if ev is None:
            raise HTTPException(status_code=404, detail="event not found")
        suffix = Path(clip.filename or "").suffix.lower() or ".bin"
        if suffix not in _CLIP_EXTS:
            raise HTTPException(
                status_code=400, detail=f"unsupported clip type {suffix!r}"
            )
        max_mb = request.app.state.agent_clip_max_mb
        max_bytes = max_mb * 1024 * 1024
        tenant_dir = Path(request.app.state.events_root) / agent.tenant_id
        tenant_dir.mkdir(parents=True, exist_ok=True)
        dest = tenant_dir / f"{ev.id}{suffix}"
        written = 0
        try:
            with dest.open("wb") as out:
                while True:
                    chunk = await clip.read(1024 * 1024)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > max_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"clip exceeds the {max_mb} MB limit",
                        )
                    out.write(chunk)
        except HTTPException:
            dest.unlink(missing_ok=True)
            raise
        except Exception as exc:  # noqa: BLE001
            dest.unlink(missing_ok=True)
            raise HTTPException(
                status_code=500, detail=f"failed to save clip: {exc}"
            ) from exc
        ev.clip_path = str(dest)
        ev.clip_content_type = clip.content_type or "application/octet-stream"
        db.commit()

        # Telegram delivery was scheduled when the event was pushed; it picks
        # this clip up as soon as it is attached.
        return _event_out(ev)

    @app.get("/")
    def index() -> FileResponse:
        index_path = _STATIC_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=500, detail="cloud UI missing")
        return FileResponse(index_path)

    if live_app is not None:
        @app.get("/live")
        def live_redirect() -> RedirectResponse:
            # ./assets/... in the dashboard's HTML only resolves under "/live/".
            return RedirectResponse("/live/")

        app.mount("/live", LoginRequired(live_app, session_factory), name="live")
    else:
        app.include_router(build_live_proxy_router(settings.dashboard_upstream_url, session_factory))

    if _STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @app.get("/{full_path:path}")
    def spa_fallback(full_path: str) -> FileResponse:
        """Serve the SPA shell for client-side routes (history-mode routing).

        Vue Router now uses real paths (e.g. "/cameras", not "#/cameras"), so
        a hard refresh or a bookmarked link is a real request to this server
        and must resolve to the same index.html the app boots from. Routes
        registered above (api/*, live*, static/*) always match first and
        never reach here; anything else under those prefixes is a genuine
        miss, not a client route, so it 404s instead of getting masked as
        the SPA shell.
        """
        if full_path == "api" or full_path.startswith("api/") or full_path == "live" or full_path.startswith("live/"):
            raise HTTPException(status_code=404, detail="Not Found")
        index_path = _STATIC_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=500, detail="cloud UI missing")
        return FileResponse(index_path)

    return app


def serve_cloud(
    host: str = "127.0.0.1",
    port: int = 8000,
    create_tables: bool = False,
    live_app: FastAPI | None = None,
    on_app=None,
) -> None:
    """Run the control plane with uvicorn (blocking).

    Production uses Alembic-managed schema (run ``alembic upgrade head`` first);
    pass ``create_tables=True`` only for a quick local/dev run against a
    throwaway DB.  Warns loudly if the insecure dev secret is still set.
    """
    import uvicorn
    from rich.console import Console

    settings = get_settings()
    console = Console()
    if settings.is_dev_secret:
        console.print(
            "[yellow]WARNING: using the insecure default STOREGUARD_SECRET_KEY — "
            "set a real one before exposing this service.[/yellow]"
        )
    app = create_cloud_app(create_tables=create_tables, live_app=live_app, start_bot=True)
    if on_app is not None:
        on_app(app)
    console.print(
        f"[bold]storeguard cloud[/bold] — http://{host}:{port} "
        f"(db={settings.database_url})"
    )
    if live_app is not None:
        console.print(
            f"[bold]Live detection[/bold] — http://{host}:{port}/live/ "
            "(same port, after login)"
        )
    uvicorn.run(app, host=host, port=port, log_level="info")
