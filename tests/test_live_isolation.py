"""One store can't see or control another store's live cameras; watchers can't stop them.

Regression tests for the review: every store's owner may open ``/live``, and
the dashboard used to keep one list of sessions for everybody — a stranger
who signed up could list, watch and stop another store's cameras. The
view-only "live" right could also stop detection or point it at any URL.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import storeguard.dashboard.app as dashboard_app
from storeguard.cloud import settings as cloud_settings
from storeguard.cloud.app import create_cloud_app
from storeguard.dashboard.app import create_app as create_dashboard_app
from storeguard.dashboard.pipeline import SessionStats


class _FakeSession:
    """Stand-in for DetectionSession (no camera, no model)."""

    def __init__(self, session_id, source, filename, detector, **kw) -> None:
        self.id = session_id
        self.source = source
        self.filename = filename
        self.kind = kw.get("kind", "")
        self.camera_id = kw.get("camera_id")
        self.context = kw.get("context")
        self.process_every = kw.get("process_every", 1)
        self.started = self.stopped = False

    @property
    def stats(self) -> SessionStats:
        return SessionStats(filename=self.filename, running=self.started and not self.stopped)

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def signal_stop(self) -> None:
        self.stopped = True

    def peek_meta(self, after_seq):
        return b"\xff\xd8x", {"people": []}, after_seq + 1  # always a new frame

    def snapshot(self):
        return b"\xff\xd8x"

    def is_alive(self) -> bool:
        return self.started and not self.stopped


@pytest.fixture()
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard_app, "DetectionSession", _FakeSession)
    # Two stores on one server (a cloud): signup stays open for this test.
    monkeypatch.setattr(cloud_settings.get_settings(), "allow_signup", True)
    monkeypatch.setattr(cloud_settings.get_settings(), "autostart_cameras", False)
    live = create_dashboard_app(upload_dir=tmp_path / "up", data_dir=tmp_path / "data")
    holder: dict = {}
    live.state.port_factory = lambda tenant: holder["app"].state.direct_port(tenant)
    app = create_cloud_app(
        database_url=f"sqlite:///{tmp_path / 'cloud.db'}", secret_key="test-secret-key",
        create_tables=True, live_app=live,
    )
    holder["app"] = app
    return app


def _owner(app, email: str, store: str) -> TestClient:
    c = TestClient(app)
    assert c.post("/api/auth/signup", json={"email": email, "password": "ownerpass1",
                                            "org_name": store}).status_code == 201
    return c


def _start_cameras(c: TestClient, *urls: str) -> list[str]:
    for i, url in enumerate(urls):
        c.post("/api/cameras", json={"name": url.rsplit("/", 1)[-1], "source": url}).raise_for_status()
    res = c.post("/live/api/session/cloud", json={})
    assert res.status_code == 200, res.text
    return [s["id"] for s in res.json()["sessions"]]


def test_a_store_sees_and_controls_only_its_own_cameras(app) -> None:
    a = _owner(app, "a@a.com", "Store A")
    b = _owner(app, "b@b.com", "Store B")
    [a_cam] = _start_cameras(a, "rtsp://10.0.0.1/a")
    [b_cam] = _start_cameras(b, "rtsp://10.0.0.2/b")

    assert [s["id"] for s in a.get("/live/api/sessions").json()["sessions"]] == [a_cam]
    assert [s["id"] for s in b.get("/live/api/sessions").json()["sessions"]] == [b_cam]
    # B can't reach A's camera by id...
    for path in (f"/live/api/session/{a_cam}/stats", f"/live/api/session/{a_cam}/snapshot.jpg"):
        assert b.get(path).status_code == 404
    assert b.delete(f"/live/api/session/{a_cam}").status_code == 404
    # ...and stopping or restarting its own cameras leaves A's running
    assert b.post("/live/api/sessions/stop").status_code == 200
    assert [s["id"] for s in a.get("/live/api/sessions").json()["sessions"]] == [a_cam]
    _start_cameras(b, "rtsp://10.0.0.3/b2")
    assert [s["id"] for s in a.get("/live/api/sessions").json()["sessions"]] == [a_cam]


def test_the_frame_socket_streams_only_own_cameras(app) -> None:
    import json

    a = _owner(app, "a@a.com", "Store A")
    b = _owner(app, "b@b.com", "Store B")
    [a_cam] = _start_cameras(a, "rtsp://10.0.0.1/a")
    [b_cam] = _start_cameras(b, "rtsp://10.0.0.2/b")
    with b.websocket_connect("/live/api/ws/frames?mode=meta") as ws:
        ws.send_text(json.dumps({"focus": None}))
        seen = {ws.receive_bytes()[:12].decode() for _ in range(3)}
    assert seen == {b_cam}


def test_watch_only_role_cannot_stop_or_reconfigure_detection(app) -> None:
    owner = _owner(app, "o@a.com", "Store A")
    _start_cameras(owner, "rtsp://10.0.0.1/a")
    owner.post("/api/org/members", json={"email": "g@a.com", "password": "guardpass1",
                                         "role": "security"}).raise_for_status()
    guard = TestClient(app)
    guard.post("/api/auth/login", json={"email": "g@a.com", "password": "guardpass1"}).raise_for_status()

    assert guard.get("/live/api/sessions").status_code == 200  # watching is fine
    assert guard.post("/live/api/sessions/stop").status_code == 401
    assert guard.post("/live/api/session/cameras", json={"urls": ["rtsp://evil/x"]}).status_code == 401
    assert guard.post("/live/api/session/camera", json={"url": "rtsp://evil/x"}).status_code == 401
    # restarting the store's own cameras from their saved settings is allowed
    assert guard.post("/live/api/session/cloud", json={}).status_code == 200
    assert len(owner.get("/live/api/sessions").json()["sessions"]) == 1


def test_signup_closes_on_a_store_pc_once_the_store_exists(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(cloud_settings.get_settings(), "allow_signup", None)
    monkeypatch.setattr(cloud_settings.get_settings(), "autostart_cameras", False)
    live = create_dashboard_app(upload_dir=tmp_path / "up", data_dir=tmp_path / "data")
    app = create_cloud_app(
        database_url=f"sqlite:///{tmp_path / 'c.db'}", secret_key="test-secret-key",
        create_tables=True, live_app=live,
    )
    first = TestClient(app).post("/api/auth/signup", json={
        "email": "o@a.com", "password": "ownerpass1", "org_name": "Store"})
    assert first.status_code == 201
    stranger = TestClient(app).post("/api/auth/signup", json={
        "email": "x@x.com", "password": "strangerpw1", "org_name": "Mine"})
    assert stranger.status_code == 403 and stranger.json()["detail"] == "signup is closed"


def test_signup_stays_open_without_live_detection(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(cloud_settings.get_settings(), "allow_signup", None)
    app = create_cloud_app(
        database_url=f"sqlite:///{tmp_path / 'c.db'}", secret_key="test-secret-key",
        create_tables=True,
    )
    for i in range(2):
        assert TestClient(app).post("/api/auth/signup", json={
            "email": f"o{i}@a.com", "password": "ownerpass1", "org_name": f"S{i}"}).status_code == 201


def test_cameras_start_by_themselves_with_the_server(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(dashboard_app, "DetectionSession", _FakeSession)
    monkeypatch.setattr(cloud_settings.get_settings(), "allow_signup", True)
    monkeypatch.setattr(cloud_settings.get_settings(), "autostart_cameras", True)
    db = f"sqlite:///{tmp_path / 'c.db'}"

    def build():
        live = create_dashboard_app(upload_dir=tmp_path / "up", data_dir=tmp_path / "data")
        holder: dict = {}
        live.state.port_factory = lambda tenant: holder["app"].state.direct_port(tenant)
        app = create_cloud_app(database_url=db, secret_key="test-secret-key",
                               create_tables=True, live_app=live)
        holder["app"] = app
        app.state.test_live = live
        return app

    app = build()
    with TestClient(app) as c:
        c.post("/api/auth/signup", json={"email": "o@a.com", "password": "ownerpass1", "org_name": "S"})
        c.post("/api/cameras", json={"name": "c1", "source": "rtsp://10.0.0.1/a", "process_every": 3})
        c.post("/api/cameras", json={"name": "off", "source": "rtsp://10.0.0.2/b", "enabled": False})

    import time

    restarted = build()  # the PC rebooted: nobody opens the Cameras page
    with TestClient(restarted) as c:
        c.post("/api/auth/login", json={"email": "o@a.com", "password": "ownerpass1"})
        for _ in range(50):
            sessions = c.get("/live/api/sessions").json()["sessions"]
            if sessions:
                break
            time.sleep(0.05)
        assert [s["filename"] for s in sessions] == ["c1"]
        [session] = restarted.state.test_live.state.sessions.values()
        assert session.started and session.process_every == 3  # the camera's own setting
