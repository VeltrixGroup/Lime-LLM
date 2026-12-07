"""The camera check says *why* a camera doesn't connect.

A tiny fake RTSP camera answers DESCRIBE the way Hikvision does: 401 with a
Digest challenge, then 200 for the right login and path, 401 for a wrong
login and 404 for an unknown path.
"""

from __future__ import annotations

import hashlib
import re
import socket
import threading

import pytest

from storeguard import rtsp_probe
from storeguard.rtsp_probe import authorization, handshake

_REALM, _NONCE = "IP Camera(C1234)", "abc123"


def _md5(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()


class _FakeCamera:
    """Answers RTSP DESCRIBE like a camera with one user and one stream path."""

    def __init__(self, user="admin", password="p@ss:w/rd", path="/Streaming/Channels/101",
                 scheme="digest", silent=False) -> None:
        self.user, self.password, self.path = user, password, path
        self.scheme, self.silent = scheme, silent
        self.requests: list[str] = []
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(4)
        self.port = self.sock.getsockname()[1]
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self) -> None:
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self._client, args=(conn,), daemon=True).start()

    def _client(self, conn: socket.socket) -> None:
        with conn:
            buf = b""
            while True:
                try:
                    chunk = conn.recv(4096)
                except OSError:
                    return
                if not chunk:
                    return
                buf += chunk
                while b"\r\n\r\n" in buf:
                    req, buf = buf.split(b"\r\n\r\n", 1)
                    text = req.decode()
                    self.requests.append(text)
                    if self.silent:
                        continue
                    conn.sendall(self._answer(text).encode())

    def _answer(self, req: str) -> str:
        cseq = re.search(r"CSeq: (\d+)", req).group(1)
        url = req.split(" ")[1]
        auth = re.search(r"Authorization: (.*)", req)
        if auth is None:
            challenge = (
                f'Digest realm="{_REALM}", nonce="{_NONCE}", stale="FALSE"'
                if self.scheme == "digest" else f'Basic realm="{_REALM}"'
            )
            return f"RTSP/1.0 401 Unauthorized\r\nCSeq: {cseq}\r\nWWW-Authenticate: {challenge}\r\n\r\n"
        if not self._login_ok(auth.group(1).strip(), url):
            return f"RTSP/1.0 401 Unauthorized\r\nCSeq: {cseq}\r\n\r\n"
        if not url.endswith(self.path):
            return f"RTSP/1.0 404 Stream Not Found\r\nCSeq: {cseq}\r\n\r\n"
        sdp = "v=0\r\n"
        return f"RTSP/1.0 200 OK\r\nCSeq: {cseq}\r\nContent-Length: {len(sdp)}\r\n\r\n{sdp}"

    def _login_ok(self, header: str, url: str) -> bool:
        if header.startswith("Basic "):
            import base64

            return base64.b64decode(header[6:]).decode() == f"{self.user}:{self.password}"
        fields = dict(re.findall(r'(\w+)="?([^",]*)"?', header[7:]))
        ha1 = _md5(f"{self.user}:{_REALM}:{self.password}")
        ha2 = _md5(f"DESCRIBE:{fields['uri']}")
        return fields.get("username") == self.user and fields["response"] == _md5(f"{ha1}:{_NONCE}:{ha2}")

    def url(self, user="admin", password="p%40ss%3Aw%2Frd", path="/Streaming/Channels/101") -> str:
        auth = f"{user}:{password}@" if user else ""
        return f"rtsp://{auth}127.0.0.1:{self.port}{path}"

    def close(self) -> None:
        self.sock.close()


@pytest.fixture()
def camera():
    cam = _FakeCamera()
    yield cam
    cam.close()


def test_right_login_and_path(camera) -> None:
    result = handshake(camera.url())
    assert result.ok and result.stage == "ok"
    # the login is never sent in the URL, only as a Digest answer
    assert all("p@ss" not in r and "p%40ss" not in r for r in camera.requests)


def test_wrong_password(camera) -> None:
    result = handshake(camera.url(password="nope"))
    assert not result.ok and result.stage == "auth"
    assert "логин или пароль" in result.message


def test_no_login_given(camera) -> None:
    result = handshake(camera.url(user=""))
    assert not result.ok and result.stage == "auth"
    assert "требует логин" in result.message


def test_wrong_path(camera) -> None:
    result = handshake(camera.url(path="/ch1/main/av_stream"))
    assert not result.ok and result.stage == "path"


def test_basic_auth_camera() -> None:
    cam = _FakeCamera(scheme="basic", password="pw")
    try:
        assert handshake(cam.url(password="pw")).ok
        assert handshake(cam.url(password="bad")).stage == "auth"
    finally:
        cam.close()


def test_closed_port() -> None:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()  # nothing listens there now
    result = handshake(f"rtsp://admin:pw@127.0.0.1:{port}/x")
    assert not result.ok and result.stage == "connect"
    assert f"порт {port} закрыт" in result.message


def test_accepts_but_never_answers() -> None:
    cam = _FakeCamera(silent=True)
    try:
        result = handshake(cam.url(), timeout=0.5)
        assert not result.ok and result.stage == "rtsp"
    finally:
        cam.close()


def test_not_an_rtsp_link() -> None:
    assert handshake("http://1.2.3.4/x").stage == "address"


def test_digest_with_qop_auth() -> None:
    header = authorization("DESCRIBE", "rtsp://h/x", "u", "p", "digest",
                           {"realm": "r", "nonce": "n", "qop": "auth"})
    assert "qop=auth" in header and "cnonce=" in header and 'uri="rtsp://h/x"' in header


def test_probe_reports_an_undecodable_stream(camera, monkeypatch) -> None:
    monkeypatch.setattr(rtsp_probe, "first_frame", lambda url, timeout=10.0: False)
    result = rtsp_probe.probe(camera.url())
    assert not result.ok and result.stage == "stream" and "H.264" in result.message
    monkeypatch.setattr(rtsp_probe, "first_frame", lambda url, timeout=10.0: True)
    assert rtsp_probe.probe(camera.url()).ok


def test_explain_for_a_live_camera(camera) -> None:
    assert "логин или пароль" in rtsp_probe.explain("no_connection", camera.url(password="x"))
    assert "H.264" in rtsp_probe.explain("no_frames", camera.url())
