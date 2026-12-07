"""Why doesn't a camera connect? A short RTSP conversation that says which step fails.

OpenCV only reports "could not open", whatever the reason. This module talks
to the camera directly — TCP connect, then an RTSP ``DESCRIBE`` with the
login from the URL (Basic or Digest, as the camera asks) — and tells apart:

* the address doesn't answer (camera off, other IP, no network);
* the port is closed (wrong RTSP port);
* the login or password is wrong (or the camera wants one);
* the stream path is unknown to the camera (wrong channel / path);
* everything answers, but no picture can be decoded (e.g. H.265+).

No stream is set up (no ``SETUP`` / ``PLAY``), so a check doesn't take one
of the camera's few stream slots. Messages are in Russian: they are shown
as they are in the cabinet.
"""

from __future__ import annotations

import base64
import hashlib
import os
import re
import socket
import time
from dataclasses import dataclass
from urllib.parse import unquote, urlsplit

#: Seconds for the TCP connect and for each RTSP answer.
TIMEOUT_SEC = 5.0

#: Stages, in the order a connection goes through them.
STAGES = ("address", "connect", "rtsp", "auth", "path", "stream", "ok")


@dataclass
class ProbeResult:
    ok: bool
    #: One of :data:`STAGES`: where it stopped ("ok" when it didn't).
    stage: str
    #: What happened, for the cabinet (Russian).
    message: str


@dataclass
class _Target:
    host: str
    port: int
    username: str
    password: str
    url: str  # the URL without credentials, as sent in requests


def _target(url: str) -> _Target | None:
    try:
        parts = urlsplit(url)
        port = parts.port or 554
    except ValueError:
        return None
    if parts.scheme.lower() != "rtsp" or not parts.hostname:
        return None
    host = parts.hostname
    netloc = f"[{host}]" if ":" in host else host
    if parts.port:
        netloc += f":{parts.port}"
    clean = f"rtsp://{netloc}{parts.path or '/'}"
    if parts.query:
        clean += f"?{parts.query}"
    return _Target(
        host=host,
        port=port,
        username=unquote(parts.username or ""),
        password=unquote(parts.password or ""),
        url=clean,
    )


def _read_response(sock: socket.socket) -> tuple[int, str, dict[str, list[str]]]:
    """Status code, reason and headers (lower-case names) of one RTSP answer."""
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = sock.recv(4096)
        if not chunk:
            break
        data += chunk
        if len(data) > 65536:
            break
    head = data.split(b"\r\n\r\n", 1)[0].decode("latin-1", "replace")
    lines = head.split("\r\n")
    match = re.match(r"RTSP/\d\.\d\s+(\d{3})\s*(.*)", lines[0] if lines else "")
    if not match:
        raise ValueError("not an RTSP answer")
    headers: dict[str, list[str]] = {}
    for line in lines[1:]:
        name, sep, value = line.partition(":")
        if sep:
            headers.setdefault(name.strip().lower(), []).append(value.strip())
    return int(match.group(1)), match.group(2).strip(), headers


def _challenge(headers: dict[str, list[str]]) -> tuple[str, dict[str, str]] | None:
    """The best ``WWW-Authenticate`` offer: Digest if there is one, else Basic."""
    offers = headers.get("www-authenticate", [])
    parsed = []
    for offer in offers:
        scheme, _, rest = offer.partition(" ")
        params = dict(re.findall(r'(\w+)\s*=\s*"?([^",]*)"?', rest))
        parsed.append((scheme.lower(), params))
    for scheme, params in parsed:
        if scheme == "digest":
            return scheme, params
    return parsed[0] if parsed else None


def _md5(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()  # noqa: S324 — RTSP Digest is MD5


def authorization(
    method: str, url: str, username: str, password: str, scheme: str, params: dict[str, str]
) -> str:
    """The ``Authorization`` header for one request (RFC 2617 Digest or Basic)."""
    if scheme != "digest":
        token = base64.b64encode(f"{username}:{password}".encode()).decode()
        return f"Basic {token}"
    realm, nonce = params.get("realm", ""), params.get("nonce", "")
    ha1 = _md5(f"{username}:{realm}:{password}")
    ha2 = _md5(f"{method}:{url}")
    qop = params.get("qop", "")
    fields = [
        f'username="{username}"', f'realm="{realm}"', f'nonce="{nonce}"',
        f'uri="{url}"',
    ]
    if "auth" in [q.strip() for q in qop.split(",")]:
        cnonce, nc = os.urandom(8).hex(), "00000001"
        response = _md5(f"{ha1}:{nonce}:{nc}:{cnonce}:auth:{ha2}")
        fields += ["qop=auth", f"nc={nc}", f'cnonce="{cnonce}"']
    else:
        response = _md5(f"{ha1}:{nonce}:{ha2}")
    fields.append(f'response="{response}"')
    if params.get("opaque"):
        fields.append(f'opaque="{params["opaque"]}"')
    return "Digest " + ", ".join(fields)


def handshake(url: str, timeout: float = TIMEOUT_SEC) -> ProbeResult:
    """Connect and ``DESCRIBE`` ``url``; say how far it got."""
    target = _target(url)
    if target is None:
        return ProbeResult(False, "address", "Это не ссылка rtsp:// — проверьте адрес камеры.")
    where = f"{target.host}:{target.port}"
    try:
        sock = socket.create_connection((target.host, target.port), timeout=timeout)
    except socket.gaierror:
        return ProbeResult(False, "address", f"Адрес {target.host} не найден — проверьте IP камеры.")
    except ConnectionRefusedError:
        return ProbeResult(
            False, "connect",
            f"{target.host} отвечает, но порт {target.port} закрыт — проверьте порт RTSP "
            "(у Hikvision обычно 554).",
        )
    except OSError:
        return ProbeResult(
            False, "connect",
            f"Нет ответа от {where} — камера выключена, другой IP-адрес или нет сети до неё.",
        )
    try:
        sock.settimeout(timeout)
        cseq = 0

        def describe(auth: str | None) -> tuple[int, str, dict[str, list[str]]]:
            nonlocal cseq
            cseq += 1
            lines = [
                f"DESCRIBE {target.url} RTSP/1.0", f"CSeq: {cseq}",
                "Accept: application/sdp", "User-Agent: StoreGuard",
            ]
            if auth:
                lines.append(f"Authorization: {auth}")
            sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("utf-8"))
            return _read_response(sock)

        try:
            code, reason, headers = describe(None)
            if code == 401:
                offer = _challenge(headers)
                if not target.username:
                    return ProbeResult(False, "auth", "Камера требует логин и пароль — укажите их.")
                if offer is not None:
                    scheme, params = offer
                    auth = authorization(
                        "DESCRIBE", target.url, target.username, target.password, scheme, params
                    )
                    code, reason, headers = describe(auth)
        except (socket.timeout, TimeoutError):
            return ProbeResult(
                False, "rtsp",
                f"{where} принимает соединение, но не отвечает по RTSP — это точно порт RTSP?",
            )
        except (OSError, ValueError):
            return ProbeResult(
                False, "rtsp",
                f"{where} отвечает не по протоколу RTSP — проверьте порт (RTSP обычно 554).",
            )
    finally:
        sock.close()

    if code == 200:
        return ProbeResult(True, "ok", "Камера отвечает, логин и путь верные.")
    if code == 401:
        return ProbeResult(
            False, "auth",
            "Неверный логин или пароль. После нескольких неудачных попыток Hikvision "
            "временно блокирует вход — подождите 30 минут или разблокируйте в веб-интерфейсе камеры.",
        )
    if code == 403:
        return ProbeResult(False, "auth", "Этому пользователю запрещён просмотр видео — дайте права в камере.")
    if code in (404, 454):
        return ProbeResult(
            False, "path",
            "Камера не знает такой путь потока — проверьте путь или номер канала.",
        )
    return ProbeResult(False, "rtsp", f"Камера ответила «{code} {reason}».")


def first_frame(url: str, timeout: float = 10.0) -> bool:
    """Can a picture actually be decoded from ``url``? (one frame, ``timeout`` max)."""
    from storeguard.stream import _open_ffmpeg

    deadline = time.monotonic() + timeout
    cap = _open_ffmpeg(url, hw=False)
    try:
        while cap.isOpened() and time.monotonic() < deadline:
            ok, frame = cap.read()
            if ok and frame is not None:
                return True
        return False
    finally:
        cap.release()


def probe(url: str, timeout: float = TIMEOUT_SEC, frames: bool = True) -> ProbeResult:
    """Full check: the RTSP conversation, then (if it worked) one decoded picture."""
    result = handshake(url, timeout)
    if not result.ok or not frames or not url.lower().startswith("rtsp://"):
        return result
    if first_frame(url):
        return ProbeResult(True, "ok", "Камера работает: видео приходит.")
    return ProbeResult(
        False, "stream",
        "Камера отвечает и логин верный, но кадры не декодируются. Частая причина — кодек "
        "H.265+ / Smart Codec: в настройках камеры (Видео) выберите H.264 и выключите H.265+.",
    )


def explain(problem: str, url: str) -> str:
    """Why a live stream isn't delivering (``VideoStream.problem``), for the cabinet."""
    if problem == "no_frames":
        return (
            "Поток открывается, но кадры не декодируются — в настройках камеры выберите "
            "кодек H.264 (выключите H.265+ / Smart Codec)."
        )
    if url.lower().startswith("rtsp://"):
        result = handshake(url)
        if result.ok:
            return "Камера отвечает, но видео прерывается — переподключаемся."
        return result.message
    return "Нет видео с камеры."
