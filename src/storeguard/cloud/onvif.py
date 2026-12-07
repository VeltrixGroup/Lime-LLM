"""Ask an ONVIF camera for its RTSP address (Profile S: device + media service).

Cameras of other makes don't share Hikvision's stream paths, but nearly all
of them speak ONVIF: given the IP, the ONVIF port and a login, the camera
itself says where its video is. Three SOAP calls, no extra library:

1. ``GetSystemDateAndTime`` (no login): the camera's clock — the login token
   is time-stamped and many cameras reject one more than a few seconds off;
2. ``GetCapabilities``: the address of the media service;
3. ``GetProfiles`` + ``GetStreamUri``: the RTSP URL of the main (first) or
   sub (second) stream.

The login is sent as a WS-Security UsernameToken (password digest); a camera
that answers 401 gets HTTP Digest as well. Errors are :class:`OnvifError`
with a Russian message for the cabinet.
"""

from __future__ import annotations

import base64
import hashlib
import os
from datetime import datetime, timedelta, timezone
from urllib.parse import quote, urlsplit
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape

import httpx

#: Seconds for each ONVIF request.
TIMEOUT_SEC = 5.0
#: ONVIF port when the owner leaves it empty (some cameras: 8000, 8080, 2020).
DEFAULT_PORT = 80

_SOAP = "http://www.w3.org/2003/05/soap-envelope"
_TDS = "http://www.onvif.org/ver10/device/wsdl"
_TRT = "http://www.onvif.org/ver10/media/wsdl"
_TT = "http://www.onvif.org/ver10/schema"
_WSSE = "http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-secext-1.0.xsd"
_WSU = "http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-utility-1.0.xsd"
_DIGEST = (
    "http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-username-token-profile-1.0"
    "#PasswordDigest"
)
_B64 = (
    "http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-soap-message-security-1.0"
    "#Base64Binary"
)


class OnvifError(Exception):
    """An ONVIF step failed. ``stage``: connect | auth | onvif; ``message``: Russian."""

    def __init__(self, stage: str, message: str) -> None:
        super().__init__(message)
        self.stage = stage
        self.message = message


def _security(username: str, password: str, now: datetime) -> str:
    """WS-Security header with a UsernameToken (password digest)."""
    nonce = os.urandom(16)
    created = now.strftime("%Y-%m-%dT%H:%M:%S.000Z")
    digest = base64.b64encode(
        hashlib.sha1(nonce + created.encode() + password.encode("utf-8")).digest()  # noqa: S324
    ).decode()
    return (
        f'<s:Header><Security s:mustUnderstand="1" xmlns="{_WSSE}"><UsernameToken>'
        f"<Username>{escape(username)}</Username>"
        f'<Password Type="{_DIGEST}">{digest}</Password>'
        f'<Nonce EncodingType="{_B64}">{base64.b64encode(nonce).decode()}</Nonce>'
        f'<Created xmlns="{_WSU}">{created}</Created>'
        "</UsernameToken></Security></s:Header>"
    )


def _envelope(body: str, header: str = "") -> str:
    return (
        f'<?xml version="1.0" encoding="UTF-8"?><s:Envelope xmlns:s="{_SOAP}" '
        f'xmlns:tds="{_TDS}" xmlns:trt="{_TRT}" xmlns:tt="{_TT}">{header}'
        f"<s:Body>{body}</s:Body></s:Envelope>"
    )


def _text(root: ET.Element, path: str) -> str | None:
    node = root.find(path)
    return node.text.strip() if node is not None and node.text else None


class OnvifCamera:
    """One ONVIF device (``host``: the IP the owner typed in)."""

    def __init__(
        self,
        host: str,
        port: int = DEFAULT_PORT,
        username: str = "",
        password: str = "",
        timeout: float = TIMEOUT_SEC,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.host = host
        self.port = port or DEFAULT_PORT
        self.username = username
        self.password = password
        netloc = f"[{host}]" if ":" in host else host
        self.device_url = f"http://{netloc}:{self.port}/onvif/device_service"
        self._client = httpx.Client(timeout=timeout, transport=transport)
        self._clock_offset = timedelta(0)

    def close(self) -> None:
        self._client.close()

    # -- one SOAP call ---------------------------------------------------

    def _call(self, url: str, body: str, auth: bool = True) -> ET.Element:
        where = urlsplit(url).netloc
        header = ""
        if auth and self.username:
            header = _security(
                self.username, self.password, datetime.now(timezone.utc) + self._clock_offset
            )
        data = _envelope(body, header).encode("utf-8")
        headers = {"Content-Type": "application/soap+xml; charset=utf-8"}
        try:
            resp = self._client.post(url, content=data, headers=headers)
            if resp.status_code == 401 and auth and self.username:
                resp = self._client.post(
                    url, content=data, headers=headers,
                    auth=httpx.DigestAuth(self.username, self.password),
                )
        except httpx.ConnectError:
            raise OnvifError(
                "connect",
                f"Нет ONVIF на {where} — проверьте IP и ONVIF-порт (обычно 80, у некоторых "
                "камер 8000, 8080 или 2020) и что ONVIF включён в камере.",
            ) from None
        except httpx.TimeoutException:
            raise OnvifError(
                "connect", f"Нет ответа от {where} — камера выключена, другой IP или нет сети до неё."
            ) from None
        except httpx.HTTPError as exc:
            raise OnvifError("connect", f"Не удалось связаться с {where}: {exc}") from None

        try:
            root = ET.fromstring(resp.content)
        except ET.ParseError:
            if resp.status_code == 401:
                raise self._auth_error() from None
            raise OnvifError(
                "onvif",
                f"По адресу {where} отвечает не ONVIF (HTTP {resp.status_code}) — проверьте "
                "ONVIF-порт и что ONVIF включён в камере.",
            ) from None
        fault = root.find(".//{*}Fault")
        if fault is not None:
            text = " ".join(t.strip() for t in fault.itertext() if t.strip())
            if "notauthorized" in text.lower().replace(" ", "") or "authority" in text.lower():
                raise self._auth_error()
            raise OnvifError("onvif", f"Камера вернула ошибку ONVIF: {text[:200]}")
        if resp.status_code == 401:
            raise self._auth_error()
        if resp.status_code >= 400:
            raise OnvifError("onvif", f"Камера ответила HTTP {resp.status_code} на запрос ONVIF.")
        return root

    def _auth_error(self) -> OnvifError:
        if not self.username:
            return OnvifError("auth", "Камера требует логин и пароль ONVIF — укажите их.")
        return OnvifError(
            "auth",
            "Неверный логин или пароль ONVIF. У многих камер (и у Hikvision) пользователь "
            "ONVIF отдельный от обычного — его создают в настройках камеры, раздел ONVIF.",
        )

    # -- the steps -------------------------------------------------------

    def sync_clock(self) -> None:
        """Match the login timestamps to the camera's clock (no login needed)."""
        try:
            root = self._call(self.device_url, "<tds:GetSystemDateAndTime/>", auth=False)
        except OnvifError as exc:
            if exc.stage == "connect":
                raise
            return  # some cameras want a login even for this: use our clock
        utc = root.find(".//{*}UTCDateTime")
        if utc is None:
            return
        try:
            parts = {n: int(_text(utc, f".//{{*}}{n}") or 0) for n in
                     ("Year", "Month", "Day", "Hour", "Minute", "Second")}
            camera_now = datetime(
                parts["Year"], parts["Month"], parts["Day"],
                parts["Hour"], parts["Minute"], parts["Second"], tzinfo=timezone.utc,
            )
        except ValueError:
            return
        self._clock_offset = camera_now - datetime.now(timezone.utc)

    def on_device_port(self, url: str) -> str:
        """``url`` moved to the port the owner typed in (same path)."""
        parts = urlsplit(url)
        netloc = f"[{self.host}]" if ":" in self.host else self.host
        return f"http://{netloc}:{self.port}{parts.path}"

    def media_url(self) -> str:
        """Address of the media service (on our host: cameras behind NAT report their own)."""
        root = self._call(
            self.device_url,
            "<tds:GetCapabilities><tds:Category>Media</tds:Category></tds:GetCapabilities>",
        )
        xaddr = _text(root, ".//{*}Media/{*}XAddr")
        if not xaddr:
            return self.device_url
        parts = urlsplit(xaddr)
        netloc = f"[{self.host}]" if ":" in self.host else self.host
        return f"http://{netloc}:{parts.port or self.port}{parts.path or '/onvif/media_service'}"

    def profiles(self, media_url: str) -> list[str]:
        root = self._call(media_url, "<trt:GetProfiles/>")
        tokens = [p.get("token") for p in root.iter() if p.tag.endswith("}Profiles") and p.get("token")]
        if not tokens:
            raise OnvifError("onvif", "Камера не отдала ни одного видеопрофиля ONVIF.")
        return tokens  # type: ignore[return-value]

    def stream_uri(self, media_url: str, token: str) -> str:
        root = self._call(
            media_url,
            "<trt:GetStreamUri><trt:StreamSetup><tt:Stream>RTP-Unicast</tt:Stream>"
            "<tt:Transport><tt:Protocol>RTSP</tt:Protocol></tt:Transport></trt:StreamSetup>"
            f"<trt:ProfileToken>{escape(token)}</trt:ProfileToken></trt:GetStreamUri>",
        )
        uri = _text(root, ".//{*}MediaUri/{*}Uri")
        if not uri or not uri.lower().startswith("rtsp://"):
            raise OnvifError("onvif", "Камера не отдала RTSP-адрес видео по ONVIF.")
        return uri


def rtsp_url(uri: str, host: str, username: str, password: str) -> str:
    """The camera's RTSP ``uri`` on ``host``, with the login inserted.

    The host the camera reports is replaced by the one the owner typed in: a
    camera behind NAT (or one with a stale network setting) reports an
    address this PC can't reach.
    """
    parts = urlsplit(uri)
    netloc = f"[{host}]" if ":" in host else host
    if parts.port:
        netloc += f":{parts.port}"
    if username:
        netloc = f"{quote(username, safe='')}:{quote(password, safe='')}@{netloc}"
    url = f"rtsp://{netloc}{parts.path or '/'}"
    return url + (f"?{parts.query}" if parts.query else "")


def get_rtsp_url(
    host: str,
    port: int = DEFAULT_PORT,
    username: str = "",
    password: str = "",
    stream: str = "main",
    timeout: float = TIMEOUT_SEC,
    transport: httpx.BaseTransport | None = None,
) -> str:
    """RTSP URL (login included) of an ONVIF camera's ``main`` or ``sub`` stream."""
    cam = OnvifCamera(host, port, username, password, timeout, transport)
    try:
        cam.sync_clock()
        media = cam.media_url()
        try:
            tokens = cam.profiles(media)
        except OnvifError as exc:
            # The camera reported its media service on a port this PC can't
            # reach (port forwarding, NAT): try it on the port typed in.
            fallback = cam.on_device_port(media)
            if exc.stage != "connect" or fallback == media:
                raise
            media = fallback
            tokens = cam.profiles(media)
        token = tokens[1] if stream == "sub" and len(tokens) > 1 else tokens[0]
        return rtsp_url(cam.stream_uri(media, token), host, username, password)
    finally:
        cam.close()
