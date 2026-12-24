"""Request/response models for the control-plane API."""

from __future__ import annotations

import ipaddress
import re
from datetime import datetime
from urllib.parse import quote, urlsplit

from pydantic import BaseModel, Field, field_validator, model_validator

from storeguard.cloud.models import ROLE_SECURITY, ROLE_STAFF, CameraDefaults

_ROLE_KEY_RE = re.compile(r"^[a-z0-9_]{2,40}$")


def _validate_role(value: str) -> str:
    """A role key (built-in or custom); whether it exists is checked per tenant.

    The legacy ``staff`` role is accepted as an alias of ``security``.
    """
    value = value.strip().lower()
    if value == ROLE_STAFF:
        return ROLE_SECURITY
    if not _ROLE_KEY_RE.match(value):
        raise ValueError("role must be 2-40 chars of a-z, 0-9, _")
    return value


_PHONE_STRIP_RE = re.compile(r"[\s()\-]")


def normalize_phone(value: str) -> str:
    """Digits with an optional leading '+', e.g. '+79000000000'."""
    value = _PHONE_STRIP_RE.sub("", value.strip())
    if not re.fullmatch(r"\+?\d{7,15}", value):
        raise ValueError("invalid phone number")
    return value


_CAMERA_SCHEMES = ("rtsp://",)


def _validate_source(value: str) -> str:
    value = value.strip()
    if not value.lower().startswith(_CAMERA_SCHEMES):
        raise ValueError("source must start with rtsp://")
    return value


def camera_label(source: str) -> str:
    """Human label for a camera source with credentials stripped."""
    label = source.split("@")[-1] if "@" in source else source
    return label[:61] + "..." if len(label) > 64 else label


def _validate_ip(value: str) -> str:
    value = value.strip()
    try:
        ipaddress.ip_address(value)
    except ValueError as exc:
        raise ValueError("ip must be a valid IPv4 or IPv6 address") from exc
    return value


#: Stream path used when the tenant never saved one (common NVR/IP-camera main stream).
DEFAULT_STREAM_PATH = "/ch1/main/av_stream"


def normalize_stream_path(value: str) -> str:
    """Keep only the path part: ``rtsp://1.2.3.4:554/ch1/main/av_stream`` → ``/ch1/main/av_stream``.

    Owners often paste a whole RTSP URL (copied from the NVR) into the path
    field; the host and port there are an example, not this camera's.
    """
    value = value.strip()
    if "://" in value:
        parts = urlsplit(value)
        value = parts.path + (f"?{parts.query}" if parts.query else "")
    if not value:
        return DEFAULT_STREAM_PATH
    return value if value.startswith("/") else "/" + value


def camera_ip(source: str) -> str:
    """The host of an RTSP source (credentials and port stripped), or ``""``."""
    try:
        return urlsplit(source).hostname or ""
    except ValueError:
        return ""


# Main stream path -> the camera's second ("sub") stream. Hikvision: /ch1/main/
# -> /ch1/sub/, /Streaming/Channels/101 -> 102 (and NVR channel 1201 -> 1202);
# Dahua-style links: subtype=0 -> subtype=1.
_TO_SUB = (
    (re.compile(r"(/ch\d+/)main(/)", re.I), r"\g<1>sub\g<2>"),
    (re.compile(r"(/Streaming/Channels/\d*?)01(?=$|[/?])", re.I), r"\g<1>02"),
    (re.compile(r"(/Streaming/Channels/)1(?=$|[/?])", re.I), r"\g<1>2"),
    (re.compile(r"([?&]subtype=)0\b", re.I), r"\g<1>1"),
)
_IS_SUB = re.compile(r"/ch\d+/sub/|/Streaming/Channels/(\d*02|2)(?=$|[/?])|[?&]subtype=1\b", re.I)


class NoSubStream(ValueError):
    """The sub stream's path can't be worked out from this stream path."""


def sub_stream_path(path: str) -> str | None:
    """The second (smaller) stream of the camera behind ``path``; ``None`` if unknown.

    A path that already is a sub stream comes back unchanged.
    """
    p = normalize_stream_path(path)
    if _IS_SUB.search(p):
        return p
    for rx, rep in _TO_SUB:
        new, n = rx.subn(rep, p, count=1)
        if n:
            return new
    return None


def rtsp_source(ip: str, port: int, path: str, username: str = "", password: str = "") -> str:
    """``rtsp://user:pass@ip:port/path`` with the login URL-encoded."""
    auth = f"{quote(username, safe='')}:{quote(password, safe='')}@" if username else ""
    host = f"[{ip}]" if ":" in ip else ip  # IPv6 needs brackets in a URL
    return f"rtsp://{auth}{host}:{port}{normalize_stream_path(path)}"


def camera_login(username: str, password: str, defaults: CameraDefaults | None) -> tuple[str, str]:
    """The login a camera uses: its own if it has one, else the store's shared one."""
    if username.strip():
        return username.strip(), password
    if defaults is None:
        return "", ""
    # A row created in this request has its column defaults only after a flush.
    return (defaults.username or "").strip(), (defaults.password or "").strip()


def build_camera_source(
    ip: str,
    defaults: CameraDefaults | None,
    *,
    port: int | None = None,
    stream_path: str = "",
    username: str = "",
    password: str = "",
    stream: str = "main",
) -> str:
    """RTSP URL of a Hikvision-style camera: its IP plus port, path and login.

    Each of port, stream path and login is this camera's own if given, else
    the tenant's saved :class:`CameraDefaults` (or Hikvision's out-of-the-box
    values if the tenant never set any) — so "add camera" can take just an IP.
    ``stream="sub"`` switches the path to the camera's second stream
    (:func:`sub_stream_path`); raises :class:`NoSubStream` if that's unknown.
    """
    user, pw = camera_login(username, password, defaults)
    path = stream_path.strip() or (defaults.stream_path if defaults else "")
    if stream == "sub":
        sub = sub_stream_path(path)
        if sub is None:
            raise NoSubStream(path)
        path = sub
    return rtsp_source(ip, port or (defaults.port if defaults else 554), path, user, pw)


def with_login(source: str, username: str, password: str) -> str:
    """``source`` with its login replaced (or removed when ``username`` is empty)."""
    try:
        parts = urlsplit(source)
        host = parts.hostname or ""
        port = parts.port
    except ValueError:
        return source
    netloc = f"[{host}]" if ":" in host else host
    if port:
        netloc += f":{port}"
    if username:
        netloc = f"{quote(username, safe='')}:{quote(password, safe='')}@{netloc}"
    return parts._replace(netloc=netloc).geturl()


def _validate_points(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    for x, y in points:
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ValueError("zone points must be normalized to the 0..1 range")
    return points


def normalize_email(email: str) -> str:
    """Lower-case and strip an email for storage/lookup."""
    return email.strip().lower()


def _validate_email(value: str) -> str:
    value = normalize_email(value)
    local, _, domain = value.partition("@")
    if not local or "." not in domain:
        raise ValueError("invalid email address")
    return value


class SignupRequest(BaseModel):
    """Create a new organization and its first (owner) user."""

    email: str
    # bcrypt only uses the first 72 bytes; cap here so signup can't accept a
    # password longer than what actually protects the account.
    password: str = Field(min_length=8, max_length=72)
    full_name: str = ""
    org_name: str = Field(min_length=1, max_length=200)
    phone: str = ""
    address: str = Field(default="", max_length=300)

    _norm_email = field_validator("email")(_validate_email)

    @field_validator("phone")
    @classmethod
    def _norm_phone(cls, value: str) -> str:
        return normalize_phone(value) if value.strip() else ""


class LoginRequest(BaseModel):
    """Authenticate an existing user by email or phone ("Телефон или email")."""

    email: str
    password: str = Field(min_length=1, max_length=72)

    @field_validator("email")
    @classmethod
    def _norm_login(cls, value: str) -> str:
        value = value.strip()
        if "@" in value:
            return _validate_email(value)
        return normalize_phone(value)


class UserOut(BaseModel):
    id: str
    email: str
    full_name: str
    phone: str | None = None


class TenantOut(BaseModel):
    id: str
    name: str
    slug: str
    role: str
    role_name: str = ""
    permissions: list[str] = []


class MeOut(BaseModel):
    user: UserOut
    tenant: TenantOut


class MemberOut(BaseModel):
    id: str
    email: str
    full_name: str
    role: str
    phone: str | None = None
    last_login_at: datetime | None = None


class MembersOut(BaseModel):
    members: list[MemberOut]


class AddMemberRequest(BaseModel):
    """Owner creates a new user + membership in their tenant."""

    email: str
    password: str = Field(min_length=8, max_length=72)
    full_name: str = ""
    role: str = ROLE_SECURITY
    phone: str = ""

    _norm_email = field_validator("email")(_validate_email)
    _norm_role = field_validator("role")(_validate_role)


class UpdateMemberRequest(BaseModel):
    """Owner changes a member's role."""

    role: str

    _norm_role = field_validator("role")(_validate_role)


class ChangePasswordRequest(BaseModel):
    """A user changes their own password."""

    current_password: str = Field(min_length=1, max_length=72)
    new_password: str = Field(min_length=8, max_length=72)


class ForgotPasswordRequest(BaseModel):
    """Request a password-reset email."""

    email: str

    _norm_email = field_validator("email")(_validate_email)


class ResetPasswordRequest(BaseModel):
    """Set a new password using a token from a reset email."""

    token: str = Field(min_length=1)
    new_password: str = Field(min_length=8, max_length=72)


# ---------------------------------------------------------------------------
# Phase 2: cameras + zones
# ---------------------------------------------------------------------------


class ZoneIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    points: list[tuple[float, float]] = Field(min_length=3)

    _pts = field_validator("points")(_validate_points)


class ZoneOut(BaseModel):
    id: str
    name: str
    points: list[tuple[float, float]]


CAMERA_KINDS = ("hikvision", "onvif", "rtsp")


class _CameraConnection(BaseModel):
    """How to reach a camera — shared by create, check and (all optional) update."""

    #: "hikvision" (IP + port + path), "onvif" (ask the camera) or "rtsp"
    #: (a ready link in ``source``). Default: "rtsp" if a source is given,
    #: else "hikvision".
    kind: str | None = None
    source: str | None = Field(default=None, max_length=1024)
    ip: str | None = Field(default=None, max_length=64)
    #: Hikvision RTSP port / stream path; empty = the shared ones.
    port: int | None = Field(default=None, ge=1, le=65535)
    stream_path: str | None = Field(default=None, max_length=200)
    #: ONVIF port (empty = 80) and stream ("main" or "sub").
    onvif_port: int | None = Field(default=None, ge=1, le=65535)
    stream: str | None = None
    #: This camera's own login (empty = the shared login).
    username: str | None = Field(default=None, max_length=120)
    #: Its password; empty keeps the stored one.
    password: str | None = Field(default=None, max_length=200)

    @field_validator("kind")
    @classmethod
    def _kind(cls, value: str | None) -> str | None:
        if value is None:
            return value
        value = value.strip().lower()
        if value not in CAMERA_KINDS:
            raise ValueError(f"kind must be one of {', '.join(CAMERA_KINDS)}")
        return value

    @field_validator("stream")
    @classmethod
    def _stream(cls, value: str | None) -> str | None:
        if value is not None and value not in ("main", "sub"):
            raise ValueError("stream must be main or sub")
        return value

    @field_validator("source")
    @classmethod
    def _src(cls, value: str | None) -> str | None:
        return _validate_source(value) if value else None

    @field_validator("ip")
    @classmethod
    def _ip(cls, value: str | None) -> str | None:
        return _validate_ip(value) if value else None

    @field_validator("stream_path")
    @classmethod
    def _path(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return normalize_stream_path(value) if value.strip() else ""

    @field_validator("username")
    @classmethod
    def _user(cls, value: str | None) -> str | None:
        return value.strip() if value is not None else None


class CameraIn(_CameraConnection):
    """Create a camera (optionally with inline zones).

    A Hikvision or ONVIF camera needs only its ``ip``: port, stream path and
    login default to the tenant's saved :class:`CameraDefaults` (see
    :func:`build_camera_source`); give ``username``/``password`` when this
    camera's login differs. An "rtsp" camera takes a full ``source`` link.
    ``name`` defaults to the IP (or the source's host) when left blank.
    """

    name: str = Field(default="", max_length=120)
    process_every: int = Field(default=1, ge=1, le=100)
    #: Frames a second to analyse; empty = the store's default.
    analysis_fps: int | None = Field(default=None, ge=1, le=30)
    enabled: bool = True
    zones: list[ZoneIn] = Field(default_factory=list)

    @model_validator(mode="after")
    def _require_source_or_ip(self) -> "CameraIn":
        if self.kind is None:
            self.kind = "rtsp" if self.source else "hikvision"
        if self.kind == "rtsp" and not self.source:
            raise ValueError("a camera added by link needs source (rtsp://...)")
        if self.kind in ("hikvision", "onvif") and not self.ip:
            if not self.source:
                raise ValueError("either source or ip is required")
            self.kind = "rtsp"  # old clients: a source with a kind left at its default
        return self


class CameraCheck(_CameraConnection):
    """Check a connection before (or without) saving: the add/edit form's fields.

    ``camera_id``: the camera being edited — its stored password is used when
    the form leaves the password empty.
    """

    camera_id: str | None = None

    @model_validator(mode="after")
    def _require_target(self) -> "CameraCheck":
        if self.kind is None:
            self.kind = "rtsp" if self.source else "hikvision"
        if self.kind == "rtsp" and not self.source and not self.camera_id:
            raise ValueError("source is required")
        if self.kind in ("hikvision", "onvif") and not self.ip and not self.camera_id:
            raise ValueError("ip is required")
        return self


class CameraUpdate(_CameraConnection):
    """Patch a camera; every field is optional.

    Changing any connection field rebuilds the stream link (asking the camera
    again for an ONVIF one). ``username: ""`` goes back to the shared login.
    """

    name: str | None = Field(default=None, min_length=1, max_length=120)
    process_every: int | None = Field(default=None, ge=1, le=100)
    #: Sent as null: back to the store's default rate.
    analysis_fps: int | None = Field(default=None, ge=1, le=30)
    enabled: bool | None = None


class ZonesIn(BaseModel):
    """Replace the full set of zones on a camera."""

    zones: list[ZoneIn] = Field(default_factory=list)


class CameraOut(BaseModel):
    id: str
    name: str
    source: str
    label: str
    #: Camera IP/host parsed from the source ("" if it has none).
    ip: str = ""
    kind: str = "rtsp"
    #: This camera's own login ("" = the shared one); the password is never returned.
    username: str = ""
    password_set: bool = False
    port: int | None = None
    stream_path: str = ""
    onvif_port: int | None = None
    stream: str = "main"
    process_every: int
    #: Frames a second analysed; None = the store's default.
    analysis_fps: int | None = None
    enabled: bool
    zones: list[ZoneOut]


class CameraCheckOut(BaseModel):
    """Result of a connection check: how far it got, and what to do (Russian)."""

    ok: bool
    #: address | connect | rtsp | auth | path | stream | onvif | ok
    stage: str
    message: str


class CamerasOut(BaseModel):
    cameras: list[CameraOut]


class CameraDefaultsIn(BaseModel):
    """Tenant-wide camera connection defaults. An empty password keeps the stored one."""

    username: str = Field(default="", max_length=120)
    password: str = Field(default="", max_length=200)
    port: int = Field(default=554, ge=1, le=65535)
    stream_path: str = Field(default=DEFAULT_STREAM_PATH, max_length=200)

    @field_validator("stream_path")
    @classmethod
    def _path(cls, value: str) -> str:
        return normalize_stream_path(value)


class CameraDefaultsOut(BaseModel):
    """Camera defaults for display — the password is never returned."""

    username: str
    port: int
    stream_path: str
    password_set: bool


# ---------------------------------------------------------------------------
# Phase 3: edge-agent enrollment + events
# ---------------------------------------------------------------------------


class AgentKeyCreateRequest(BaseModel):
    name: str = Field(default="", max_length=120)


class AgentKeyOut(BaseModel):
    id: str
    name: str
    prefix: str
    revoked: bool
    created_at: datetime
    last_seen_at: datetime | None


class AgentKeyCreated(BaseModel):
    """Returned once, at creation — carries the plaintext token."""

    id: str
    name: str
    prefix: str
    token: str


class AgentKeysOut(BaseModel):
    keys: list[AgentKeyOut]


class AgentConfigOut(BaseModel):
    """What an edge agent pulls: its tenant's cameras (with full sources)."""

    tenant_id: str
    tenant_name: str
    cameras: list[CameraOut]
    #: Alert thresholds/toggles ("Правила срабатывания").
    rules: dict = {}
    #: Store hours: {"open_time": "09:00", "close_time": "21:00"}.
    store: dict = {}
    #: Employee gallery: [{"id", "name", "embeddings": [[float, ...], ...]}].
    employees: list[dict] = []
    #: Face galleries: {"employees": [{"id", "name", "embeddings"}],
    #: "stoplist": [{"id", "note", "embedding"}]} (see storeguard.faces).
    faces: dict = {}
    #: True once the store's POS sends receipts (enables checkout cross-checks).
    pos_enabled: bool = False


class EventIn(BaseModel):
    """An event an edge agent pushes up."""

    kind: str = Field(min_length=1, max_length=40)
    message: str = Field(default="", max_length=500)
    camera_id: str | None = None
    #: Cross-camera identity from the edge re-ID (groups a person's sightings).
    person_id: str | None = Field(default=None, max_length=64)
    track_id: int | None = None
    score: float | None = None
    ts: datetime | None = None
    employee_id: str | None = None
    duration_sec: float | None = None
    #: Best photo of the person's face (JPEG, base64) and its 512-d vector.
    face_jpeg_b64: str | None = Field(default=None, max_length=280_000)
    face_embedding: list[float] | None = Field(default=None, max_length=512)
    #: The stop-list entry a "stoplist" sighting matched.
    stoplist_id: str | None = Field(default=None, max_length=32)


class EventFaceIn(BaseModel):
    """A better face of an incident's person, sent after the incident."""

    face_jpeg_b64: str = Field(min_length=1, max_length=280_000)
    face_embedding: list[float] | None = Field(default=None, max_length=512)


class EventOut(BaseModel):
    id: str
    kind: str
    message: str
    camera_id: str | None
    camera_name: str
    person_id: str | None
    track_id: int | None
    score: float | None
    ts: datetime
    created_at: datetime
    has_clip: bool
    status: str = "new"
    category: str = "theft"
    employee_id: str | None = None
    employee_name: str | None = None
    duration_sec: float | None = None


class EventsOut(BaseModel):
    events: list[EventOut]


class TelegramConfigIn(BaseModel):
    """Set the tenant's Telegram bot. An empty bot_token keeps the stored one."""

    enabled: bool = False
    bot_token: str = Field(default="", max_length=200)
    chat_id: str = Field(default="", max_length=64)
    format: str = Field(default="clip", pattern="^(clip|photo|text)$")
    buttons: bool = True
    include_link: bool = True
    notify_offline: bool = True
    remind_min: int = Field(default=15, ge=0, le=1440)
    quiet_enabled: bool = False
    quiet_from: str = Field(default="22:00", pattern=r"^\d{2}:\d{2}$")
    quiet_to: str = Field(default="08:00", pattern=r"^\d{2}:\d{2}$")
    language: str = Field(default="ru", pattern="^(ru|uz|en)$")


class TelegramConfigOut(BaseModel):
    """Telegram config for display — the bot token is never returned."""

    enabled: bool
    chat_id: str
    token_set: bool
    bot_username: str = ""
    format: str = "clip"
    buttons: bool = True
    include_link: bool = True
    notify_offline: bool = True
    remind_min: int = 15
    quiet_enabled: bool = False
    quiet_from: str = "22:00"
    quiet_to: str = "08:00"
    language: str = "ru"
    last_delivered_at: datetime | None = None


def _validate_webhook_url(value: str) -> str:
    value = value.strip()
    if value and not value.lower().startswith(("http://", "https://")):
        raise ValueError("webhook_url must start with http:// or https://")
    return value


class LimeCrmConfigIn(BaseModel):
    """Set the tenant's outbound webhook. An empty auth_token keeps the stored one.

    Generic by design — any URL that accepts a JSON POST works, not just
    Lime CRM's; ``auth_header``/``auth_token`` cover the common "one header"
    auth schemes (``Authorization: Bearer ...``, ``X-Api-Key: ...``).
    """

    enabled: bool = False
    webhook_url: str = Field(default="", max_length=1024)
    auth_header: str = Field(default="", max_length=120)
    auth_token: str = Field(default="", max_length=500)

    _url = field_validator("webhook_url")(_validate_webhook_url)


class LimeCrmConfigOut(BaseModel):
    """Webhook config for display — the auth token is never returned."""

    enabled: bool
    webhook_url: str
    auth_header: str
    token_set: bool
