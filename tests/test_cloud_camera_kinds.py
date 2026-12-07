"""Camera types (Hikvision / ONVIF / RTSP link) and each camera's own login."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import storeguard.cloud.app as cloud_app
from storeguard.cloud import onvif
from storeguard.cloud.app import create_cloud_app
from storeguard.cloud.onvif import OnvifError
from storeguard.cloud.schemas import CameraCheckOut


@pytest.fixture()
def owner(tmp_path) -> TestClient:
    app = create_cloud_app(
        database_url=f"sqlite:///{tmp_path / 'cloud.db'}", secret_key="test-secret-key",
        create_tables=True,
    )
    c = TestClient(app)
    c.post("/api/auth/signup", json={"email": "o@a.com", "password": "ownerpass1", "org_name": "A"})
    c.put("/api/settings/camera-defaults",
          json={"username": "admin", "password": "shared", "port": 554, "stream_path": "/ch1/main/av_stream"})
    return c


@pytest.fixture()
def fake_onvif(monkeypatch):
    calls = []

    def get_rtsp_url(host, port=80, username="", password="", stream="main", **kw):
        calls.append((host, port, username, password, stream))
        if password == "wrong":
            raise OnvifError("auth", "Неверный логин или пароль ONVIF.")
        auth = f"{username}:{password}@" if username else ""
        return f"rtsp://{auth}{host}:554/{'11' if stream == 'main' else '12'}"

    monkeypatch.setattr(onvif, "get_rtsp_url", get_rtsp_url)
    return calls


def _cams(owner) -> dict[str, dict]:
    return {c["name"]: c for c in owner.get("/api/cameras").json()["cameras"]}


def test_hikvision_with_its_own_login(owner) -> None:
    cam = owner.post("/api/cameras", json={
        "name": "Склад", "kind": "hikvision", "ip": "192.168.1.20",
        "username": "viewer", "password": "p@ss", "stream_path": "/Streaming/Channels/102",
    }).json()
    assert cam["source"] == "rtsp://viewer:p%40ss@192.168.1.20:554/Streaming/Channels/102"
    assert cam["kind"] == "hikvision" and cam["username"] == "viewer" and cam["password_set"]
    assert "password" not in cam


def test_shared_login_change_leaves_own_logins_and_links_alone(owner, fake_onvif) -> None:
    owner.post("/api/cameras", json={"name": "shared", "ip": "192.168.1.10"})
    owner.post("/api/cameras", json={"name": "own", "ip": "192.168.1.11", "username": "u2", "password": "p2"})
    owner.post("/api/cameras", json={"name": "link", "source": "rtsp://x:y@192.168.1.12/cam/realmonitor?channel=1"})
    owner.post("/api/cameras", json={"name": "onvif", "kind": "onvif", "ip": "192.168.1.13"})
    owner.post("/api/cameras", json={"name": "onvif-own", "kind": "onvif", "ip": "192.168.1.14",
                                     "username": "ov", "password": "op"})

    owner.put("/api/settings/camera-defaults", json={"username": "admin", "password": "NEW", "port": 554})
    cams = _cams(owner)
    assert cams["shared"]["source"] == "rtsp://admin:NEW@192.168.1.10:554/ch1/main/av_stream"
    assert cams["own"]["source"] == "rtsp://u2:p2@192.168.1.11:554/ch1/main/av_stream"
    assert cams["link"]["source"] == "rtsp://x:y@192.168.1.12/cam/realmonitor?channel=1"
    assert cams["onvif"]["source"] == "rtsp://admin:NEW@192.168.1.13:554/11"
    assert cams["onvif-own"]["source"] == "rtsp://ov:op@192.168.1.14:554/11"
    # the shared password reached the ONVIF camera without asking it again
    assert len(fake_onvif) == 2


def test_onvif_camera_and_its_errors(owner, fake_onvif) -> None:
    cam = owner.post("/api/cameras", json={
        "name": "Вход", "kind": "onvif", "ip": "192.168.1.30", "onvif_port": 8000,
        "username": "ov", "password": "op", "stream": "sub",
    }).json()
    assert cam["source"] == "rtsp://ov:op@192.168.1.30:554/12"
    assert (cam["kind"], cam["onvif_port"], cam["stream"]) == ("onvif", 8000, "sub")
    assert fake_onvif[-1] == ("192.168.1.30", 8000, "ov", "op", "sub")

    bad = owner.post("/api/cameras", json={"kind": "onvif", "ip": "192.168.1.31",
                                           "username": "ov", "password": "wrong"})
    assert bad.status_code == 400 and "ONVIF" in bad.json()["detail"]


def test_editing_only_the_name_does_not_ask_the_camera(owner, fake_onvif) -> None:
    cam = owner.post("/api/cameras", json={"name": "a", "kind": "onvif", "ip": "192.168.1.40",
                                           "username": "ov", "password": "op"}).json()
    asked = len(fake_onvif)
    same = {"kind": "onvif", "ip": "192.168.1.40", "username": "ov", "onvif_port": None,
            "stream": "main", "password": ""}
    owner.patch(f"/api/cameras/{cam['id']}", json={"name": "b", **same})
    assert len(fake_onvif) == asked  # nothing changed in the connection
    moved = owner.patch(f"/api/cameras/{cam['id']}", json={"stream": "sub"}).json()
    assert len(fake_onvif) == asked + 1 and moved["source"].endswith("/12")
    assert fake_onvif[-1][3] == "op"  # the saved password was kept


def test_switch_type_and_back_to_the_shared_login(owner, fake_onvif) -> None:
    cam = owner.post("/api/cameras", json={"name": "c", "ip": "192.168.1.50",
                                           "username": "own", "password": "pw"}).json()
    assert cam["source"].startswith("rtsp://own:pw@")
    back = owner.patch(f"/api/cameras/{cam['id']}", json={"username": ""}).json()
    assert back["source"].startswith("rtsp://admin:shared@") and not back["password_set"]
    switched = owner.patch(f"/api/cameras/{cam['id']}", json={"kind": "onvif"}).json()
    assert switched["kind"] == "onvif" and switched["source"] == "rtsp://admin:shared@192.168.1.50:554/11"


def test_old_clients_still_work(owner) -> None:
    cam = owner.post("/api/cameras", json={"ip": "192.168.1.60"}).json()
    assert cam["kind"] == "hikvision"
    moved = owner.patch(f"/api/cameras/{cam['id']}", json={"ip": "192.168.1.61"}).json()
    assert moved["source"] == "rtsp://admin:shared@192.168.1.61:554/ch1/main/av_stream"
    linked = owner.patch(f"/api/cameras/{cam['id']}", json={"source": "rtsp://z/1"}).json()
    assert linked["kind"] == "rtsp" and linked["source"] == "rtsp://z/1"


def test_check_before_saving(owner, fake_onvif, monkeypatch) -> None:
    checked = []

    def probe(source):
        checked.append(source)
        return CameraCheckOut(ok=True, stage="ok", message="ok")

    monkeypatch.setattr(cloud_app, "_probe_camera", probe)
    res = owner.post("/api/cameras/check", json={"kind": "hikvision", "ip": "192.168.1.70",
                                                 "username": "u", "password": "p"}).json()
    assert res["ok"] and checked[-1] == "rtsp://u:p@192.168.1.70:554/ch1/main/av_stream"

    # editing a saved camera: an empty password field means "the saved one"
    cam = owner.post("/api/cameras", json={"name": "d", "ip": "192.168.1.71",
                                           "username": "u", "password": "saved"}).json()
    owner.post("/api/cameras/check", json={"camera_id": cam["id"], "kind": "hikvision",
                                           "ip": "192.168.1.71", "username": "u", "password": ""})
    assert checked[-1] == "rtsp://u:saved@192.168.1.71:554/ch1/main/av_stream"

    # an ONVIF failure is reported, not raised
    out = owner.post("/api/cameras/check", json={"kind": "onvif", "ip": "192.168.1.72",
                                                 "username": "u", "password": "wrong"}).json()
    assert out == {"ok": False, "stage": "auth", "message": "Неверный логин или пароль ONVIF."}


def test_rtsp_camera_needs_a_link(owner) -> None:
    assert owner.post("/api/cameras", json={"kind": "rtsp", "ip": "192.168.1.80"}).status_code == 422
    assert owner.post("/api/cameras", json={"kind": "dahua", "ip": "192.168.1.80"}).status_code == 422
