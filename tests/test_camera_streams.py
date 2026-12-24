"""Per-camera analysis stream (main / sub) and analysis frame rate.

The sub stream is the camera's small second stream (640x360 on the store's
Hikvisions vs 2688x1520): ~18x less to decode, too small for faces. Each
camera also gets its own analysis rate (warehouse 4, register 15...).
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from storeguard.cloud.app import create_cloud_app
from storeguard.cloud.direct import DirectCloud
from storeguard.cloud.schemas import sub_stream_path
from storeguard.config import DetectorCfg
from storeguard.dashboard.pipeline import DetectionSession


@pytest.mark.parametrize("main, sub", [
    ("/ch1/main/av_stream", "/ch1/sub/av_stream"),
    ("/ch12/main/av_stream", "/ch12/sub/av_stream"),
    ("/Streaming/Channels/101", "/Streaming/Channels/102"),
    ("/Streaming/Channels/1201", "/Streaming/Channels/1202"),  # NVR channel 12
    ("/Streaming/Channels/1", "/Streaming/Channels/2"),
    ("/cam/realmonitor?channel=1&subtype=0", "/cam/realmonitor?channel=1&subtype=1"),  # Dahua
    ("/ch1/sub/av_stream", "/ch1/sub/av_stream"),  # already the sub stream
    ("/Streaming/Channels/102", "/Streaming/Channels/102"),
])
def test_sub_stream_path(main: str, sub: str) -> None:
    assert sub_stream_path(main) == sub


def test_unknown_paths_have_no_sub_stream() -> None:
    assert sub_stream_path("/live.sdp") is None
    assert sub_stream_path("/h264_stream") is None


@pytest.fixture()
def app(tmp_path):
    return create_cloud_app(database_url=f"sqlite:///{tmp_path / 'cloud.db'}",
                            secret_key="test-secret-key", create_tables=True)


@pytest.fixture()
def owner(app) -> TestClient:
    c = TestClient(app)
    r = c.post("/api/auth/signup", json={"email": "o@a.com", "password": "ownerpass1",
                                         "org_name": "Store", "full_name": "O"})
    assert r.status_code == 201
    c.put("/api/settings/camera-defaults",
          json={"username": "admin", "password": "s3cret", "port": 554, "stream_path": "/ch1/main/av_stream"})
    return c


def test_a_hikvision_camera_on_the_sub_stream_opens_the_sub_path(owner: TestClient) -> None:
    cam = owner.post("/api/cameras", json={"name": "Склад", "kind": "hikvision", "ip": "192.168.1.93",
                                           "stream": "sub", "analysis_fps": 4}).json()
    assert cam["stream"] == "sub" and cam["analysis_fps"] == 4
    assert cam["source"] == "rtsp://admin:s3cret@192.168.1.93:554/ch1/sub/av_stream"
    # Back to the main stream; the rate goes back to the store's default.
    back = owner.patch(f"/api/cameras/{cam['id']}", json={"stream": "main", "analysis_fps": None}).json()
    assert back["source"].endswith("/ch1/main/av_stream") and back["analysis_fps"] is None
    # A rename leaves both alone.
    owner.patch(f"/api/cameras/{cam['id']}", json={"stream": "sub", "analysis_fps": 6})
    renamed = owner.patch(f"/api/cameras/{cam['id']}", json={"name": "Склад 1"}).json()
    assert renamed["source"].endswith("/ch1/sub/av_stream") and renamed["analysis_fps"] == 6


def test_a_path_with_no_known_sub_stream_is_refused_with_a_hint(owner: TestClient) -> None:
    r = owner.post("/api/cameras", json={"name": "X", "kind": "hikvision", "ip": "192.168.1.50",
                                         "stream_path": "/live.sdp", "stream": "sub"})
    assert r.status_code == 400
    assert "доп. поток" in r.json()["detail"] and "/live.sdp" in r.json()["detail"]


def test_changing_the_shared_login_keeps_sub_stream_cameras_on_the_sub_stream(owner: TestClient) -> None:
    sub = owner.post("/api/cameras", json={"name": "Касса", "kind": "hikvision", "ip": "192.168.1.3",
                                           "stream": "sub"}).json()
    main = owner.post("/api/cameras", json={"name": "Вход", "kind": "hikvision", "ip": "192.168.1.79"}).json()
    owner.put("/api/settings/camera-defaults",
              json={"username": "admin", "password": "n3w", "port": 554, "stream_path": "/Streaming/Channels/101"})
    cams = {c["id"]: c for c in owner.get("/api/cameras").json()["cameras"]}
    assert cams[sub["id"]]["source"] == "rtsp://admin:n3w@192.168.1.3:554/Streaming/Channels/102"
    assert cams[main["id"]]["source"] == "rtsp://admin:n3w@192.168.1.79:554/Streaming/Channels/101"


def test_rate_out_of_range_is_rejected(owner: TestClient) -> None:
    for bad in (0, 31):
        r = owner.post("/api/cameras", json={"name": f"C{bad}", "kind": "hikvision", "ip": "192.168.1.9",
                                             "analysis_fps": bad})
        assert r.status_code == 422


def test_the_live_app_gets_each_cameras_stream_and_rate(app, owner: TestClient) -> None:
    owner.post("/api/cameras", json={"name": "Склад", "kind": "hikvision", "ip": "192.168.1.93",
                                     "stream": "sub", "analysis_fps": 4})
    owner.post("/api/cameras", json={"name": "Вход", "kind": "hikvision", "ip": "192.168.1.79"})
    from sqlalchemy import select

    from storeguard.cloud.db import build_session_factory
    from storeguard.cloud.models import Tenant

    sf = build_session_factory(app.state.engine)
    with sf() as db:
        tenant_id = db.scalar(select(Tenant.id))
    cfg = DirectCloud(sf, tenant_id, "http://test").get_config()
    by_name = {c["name"]: c for c in cfg["cameras"]}
    assert by_name["Склад"]["analysis_fps"] == 4 and by_name["Склад"]["stream"] == "sub"
    assert by_name["Склад"]["source"].endswith("/ch1/sub/av_stream")
    assert by_name["Вход"]["analysis_fps"] is None and by_name["Вход"]["stream"] == "main"


def test_a_session_runs_at_its_cameras_own_rate() -> None:
    det = DetectorCfg(max_fps=12)
    own = DetectionSession(session_id="a", source="rtsp://cam/1", filename="A", detector=det, max_fps=4)
    default = DetectionSession(session_id="b", source="rtsp://cam/2", filename="B", detector=det)
    assert own._max_fps == 4 and own._rate == pytest.approx(4 / 25)
    assert default._max_fps == 12
    # Files are always analysed frame by frame.
    assert DetectionSession(session_id="c", source="clip.mp4", filename="C", detector=det, max_fps=4)._max_fps == 0
