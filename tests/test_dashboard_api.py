"""API tests for the multi-camera dashboard endpoints.

``DetectionSession`` is monkeypatched with a fake so no YOLO model is loaded
and no video source is opened — these tests cover the session registry, the
16-camera cap and the WebSocket frame protocol, not detection itself.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import storeguard.dashboard.app as dashboard_app
from storeguard.dashboard.app import MAX_CAMERAS, create_app
from storeguard.dashboard.pipeline import SessionStats


class _FakeSession:
    """Stand-in for DetectionSession: records lifecycle, serves one frame."""

    def __init__(
        self,
        session_id,
        source,
        filename,
        detector,
        process_every=1,
        loop=True,
        zones=None,
        checkout_dwell_sec=2.0,
        kind="",
        alert_queue=None,
        camera_id=None,
        identities=None,
        context=None,
        action=None,
        max_fps=None,
    ) -> None:
        self.id = session_id
        self.context = context
        self.max_fps = max_fps
        self.source = source
        self.filename = filename
        self.kind = kind
        self.loop = loop
        self.process_every = max(1, int(process_every))
        self.zones = zones
        self.alert_queue = alert_queue
        self.camera_id = camera_id
        self.started = False
        self.stopped = False

    @property
    def stats(self) -> SessionStats:
        return SessionStats(filename=self.filename, running=self.started and not self.stopped)

    def set_process_every(self, every: int) -> None:
        self.process_every = max(1, int(every))

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def signal_stop(self) -> None:
        self.stopped = True

    def peek_jpeg(self, after_seq: int):
        if after_seq < 1:
            return b"\xff\xd8fake-jpeg", 1
        return None

    def is_alive(self) -> bool:
        return self.started and not self.stopped


@pytest.fixture()
def client(monkeypatch, tmp_path) -> TestClient:
    monkeypatch.setattr(dashboard_app, "DetectionSession", _FakeSession)
    app = create_app(upload_dir=tmp_path / "uploads", data_dir=tmp_path / "data")
    with TestClient(app) as test_client:
        yield test_client


def _session_ids(client: TestClient) -> list[str]:
    res = client.get("/api/sessions")
    assert res.status_code == 200
    return [s["id"] for s in res.json()["sessions"]]


def test_cameras_bulk_create_starts_all(client: TestClient) -> None:
    urls = [f"rtsp://cam{i}.local/stream" for i in range(3)]
    res = client.post("/api/session/cameras", json={"urls": urls})
    assert res.status_code == 200
    body = res.json()
    assert body["count"] == 3
    assert len(body["sessions"]) == 3

    listing = client.get("/api/sessions").json()
    assert listing["max_cameras"] == MAX_CAMERAS
    assert len(listing["sessions"]) == 3
    assert all(s["running"] for s in listing["sessions"])
    assert all(s["kind"] == "camera" for s in listing["sessions"])


def test_cameras_bulk_dedupes_and_skips_blanks(client: TestClient) -> None:
    res = client.post(
        "/api/session/cameras",
        json={"urls": ["rtsp://cam.local/1", "  ", "rtsp://cam.local/1"]},
    )
    assert res.status_code == 200
    assert res.json()["count"] == 1


def test_cameras_bulk_rejects_over_max(client: TestClient) -> None:
    urls = [f"rtsp://cam{i}.local/stream" for i in range(MAX_CAMERAS + 1)]
    res = client.post("/api/session/cameras", json={"urls": urls})
    assert res.status_code == 422  # pydantic max_length on the list
    assert _session_ids(client) == []


def test_cameras_bulk_rejects_bad_scheme(client: TestClient) -> None:
    res = client.post(
        "/api/session/cameras",
        json={"urls": ["rtsp://ok.local/1", "file:///etc/passwd"]},
    )
    assert res.status_code == 400
    assert _session_ids(client) == []


def test_cameras_bulk_replaces_previous_set(client: TestClient) -> None:
    first = client.post(
        "/api/session/cameras",
        json={"urls": ["rtsp://a.local/1", "rtsp://b.local/1"]},
    ).json()
    second = client.post(
        "/api/session/cameras", json={"urls": ["rtsp://c.local/1"]}
    ).json()
    ids = _session_ids(client)
    assert ids == [s["id"] for s in second["sessions"]]
    assert not any(s["id"] in ids for s in first["sessions"])


def test_single_camera_endpoint_replaces_all(client: TestClient) -> None:
    client.post(
        "/api/session/cameras",
        json={"urls": ["rtsp://a.local/1", "rtsp://b.local/1"]},
    )
    res = client.post("/api/session/camera", json={"url": "rtsp://solo.local/1"})
    assert res.status_code == 200
    assert _session_ids(client) == [res.json()["id"]]


def test_delete_session_removes_only_that_camera(client: TestClient) -> None:
    body = client.post(
        "/api/session/cameras",
        json={"urls": ["rtsp://a.local/1", "rtsp://b.local/1"]},
    ).json()
    first_id, second_id = (s["id"] for s in body["sessions"])
    res = client.delete(f"/api/session/{first_id}")
    assert res.status_code == 200
    assert _session_ids(client) == [second_id]
    assert client.delete(f"/api/session/{first_id}").status_code == 404


def test_stop_all_clears_registry(client: TestClient) -> None:
    client.post(
        "/api/session/cameras",
        json={"urls": ["rtsp://a.local/1", "rtsp://b.local/1"]},
    )
    res = client.post("/api/sessions/stop")
    assert res.status_code == 200
    assert _session_ids(client) == []


class _FakeCloudClient:
    """Stand-in for CloudClient: returns a canned config, no real HTTP call."""

    config: dict = {}
    last_init: tuple[str, str] | None = None

    def __init__(self, server: str, token: str) -> None:
        type(self).last_init = (server, token)

    def get_config(self) -> dict:
        return type(self).config


def test_cloud_session_connects_enabled_cameras_by_name(
    client: TestClient, monkeypatch
) -> None:
    _FakeCloudClient.config = {
        "tenant_name": "Store A",
        "cameras": [
            {"id": "c1", "name": "Entrance", "source": "rtsp://a/1", "enabled": True},
            {"id": "c2", "name": "Stockroom", "source": "rtsp://b/1", "enabled": False},
        ],
    }
    monkeypatch.setattr(dashboard_app, "CloudClient", _FakeCloudClient)
    res = client.post(
        "/api/session/cloud",
        json={"server": "http://cloud.local", "token": "tok"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["count"] == 1
    assert body["tenant_name"] == "Store A"
    assert body["sessions"][0]["filename"] == "Entrance"
    assert _FakeCloudClient.last_init == ("http://cloud.local", "tok")

    listing = client.get("/api/sessions").json()
    assert len(listing["sessions"]) == 1


def test_cloud_session_no_enabled_cameras_rejected(
    client: TestClient, monkeypatch
) -> None:
    _FakeCloudClient.config = {"tenant_name": "Store A", "cameras": []}
    monkeypatch.setattr(dashboard_app, "CloudClient", _FakeCloudClient)
    res = client.post(
        "/api/session/cloud", json={"server": "http://cloud.local", "token": "tok"}
    )
    assert res.status_code == 400
    assert _session_ids(client) == []


def test_cloud_session_connection_failure_returns_400(
    client: TestClient, monkeypatch
) -> None:
    class _BrokenCloudClient:
        def __init__(self, server, token):
            pass

        def get_config(self):
            raise ConnectionError("refused")

    monkeypatch.setattr(dashboard_app, "CloudClient", _BrokenCloudClient)
    res = client.post(
        "/api/session/cloud", json={"server": "http://cloud.local", "token": "tok"}
    )
    assert res.status_code == 400
    assert "refused" in res.json()["detail"]


def test_cloud_session_caps_at_max_cameras(client: TestClient, monkeypatch) -> None:
    _FakeCloudClient.config = {
        "tenant_name": "Big Store",
        "cameras": [
            {
                "id": f"c{i}",
                "name": f"Cam {i}",
                "source": f"rtsp://cam{i}.local/1",
                "enabled": True,
            }
            for i in range(MAX_CAMERAS + 3)
        ],
    }
    monkeypatch.setattr(dashboard_app, "CloudClient", _FakeCloudClient)
    res = client.post(
        "/api/session/cloud", json={"server": "http://cloud.local", "token": "tok"}
    )
    assert res.status_code == 200
    body = res.json()
    assert body["count"] == MAX_CAMERAS
    assert body["total_enabled"] == MAX_CAMERAS + 3


def test_cameras_bulk_accepts_camera_objects_with_zones(client: TestClient) -> None:
    res = client.post(
        "/api/session/cameras",
        json={
            "cameras": [
                {
                    "source": "rtsp://a.local/1",
                    "name": "Aisle",
                    "camera_id": "cam-1",
                    "zones": [
                        {"name": "checkout", "points": [[0, 0], [1, 0], [1, 1], [0, 1]]}
                    ],
                }
            ]
        },
    )
    assert res.status_code == 200
    assert res.json()["sessions"][0]["filename"] == "Aisle"

    [session] = client.app.state.sessions.values()
    assert session.camera_id == "cam-1"
    assert [z.name for z in session.zones] == ["checkout"]


def test_cameras_bulk_mixes_urls_and_camera_objects(client: TestClient) -> None:
    res = client.post(
        "/api/session/cameras",
        json={
            "urls": ["rtsp://plain.local/1"],
            "cameras": [{"source": "rtsp://zoned.local/1", "name": "Zoned"}],
        },
    )
    assert res.status_code == 200
    assert res.json()["count"] == 2


def test_cloud_session_passes_zones_and_camera_id(
    client: TestClient, monkeypatch
) -> None:
    _FakeCloudClient.config = {
        "tenant_name": "Store A",
        "cameras": [
            {
                "id": "c1",
                "name": "Entrance",
                "source": "rtsp://a/1",
                "enabled": True,
                "analysis_fps": 4,
                "zones": [
                    {
                        "id": "z1",
                        "name": "checkout",
                        "points": [[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]],
                    }
                ],
            },
            # Older servers send no rate: the store's default.
            {"id": "c2", "name": "Hall", "source": "rtsp://a/2", "enabled": True, "zones": []},
        ],
    }
    monkeypatch.setattr(dashboard_app, "CloudClient", _FakeCloudClient)
    res = client.post(
        "/api/session/cloud", json={"server": "http://cloud.local", "token": "tok"}
    )
    assert res.status_code == 200

    by_id = {s.camera_id: s for s in client.app.state.sessions.values()}
    assert [z.name for z in by_id["c1"].zones] == ["checkout"]
    assert by_id["c1"].max_fps == 4  # this camera's own analysis rate
    assert by_id["c2"].max_fps is None


#: Like configs/zones/hall-1.yaml: zones loaded from --config / --zones.
_FILE_ZONES = [
    dashboard_app.Zone("shelf-1", [(0.05, 0.3), (0.45, 0.3), (0.45, 0.75), (0.05, 0.75)]),
    dashboard_app.Zone("exit", [(0.85, 0.6), (1.0, 0.6), (1.0, 1.0), (0.85, 1.0)]),
]


@pytest.fixture()
def file_zones_client(monkeypatch, tmp_path) -> TestClient:
    monkeypatch.setattr(dashboard_app, "DetectionSession", _FakeSession)
    app = create_app(
        upload_dir=tmp_path / "uploads", data_dir=tmp_path / "data", zones=_FILE_ZONES
    )
    with TestClient(app) as test_client:
        yield test_client


def test_store_camera_without_zones_does_not_get_the_file_zones(
    file_zones_client: TestClient, monkeypatch
) -> None:
    # The store PC runs with --config configs/example.yaml, whose demo zones
    # ("exit" = bottom-right corner) went to every camera without its own:
    # people on the street and in the aisles were reported as thieves.
    _FakeCloudClient.config = {
        "tenant_name": "Store A",
        "cameras": [
            {"id": "c1", "name": "Street", "source": "rtsp://a/1", "enabled": True, "zones": []},
            {
                "id": "c2",
                "name": "Door",
                "source": "rtsp://b/1",
                "enabled": True,
                "zones": [{"name": "exit", "points": [[0.4, 0.4], [0.6, 0.4], [0.5, 0.6]]}],
            },
        ],
    }
    monkeypatch.setattr(dashboard_app, "CloudClient", _FakeCloudClient)
    res = file_zones_client.post(
        "/api/session/cloud", json={"server": "http://cloud.local", "token": "tok"}
    )
    assert res.status_code == 200

    zones = {s.filename: s.zones for s in file_zones_client.app.state.sessions.values()}
    assert zones["Street"] == []
    assert [(z.name, z.points_norm[0]) for z in zones["Door"]] == [("exit", (0.4, 0.4))]


def test_panel_camera_object_without_zones_gets_none_from_the_file(
    file_zones_client: TestClient,
) -> None:
    res = file_zones_client.post(
        "/api/session/cameras",
        json={
            "urls": ["rtsp://typed.local/1"],
            "cameras": [{"source": "rtsp://panel.local/1", "name": "Aisle", "camera_id": "cam-1"}],
        },
    )
    assert res.status_code == 200

    zones = {s.filename: s.zones for s in file_zones_client.app.state.sessions.values()}
    assert zones["Aisle"] == []
    # A hand-typed URL is the standalone `storeguard dashboard --zones` set-up.
    [typed] = [z for name, z in zones.items() if name != "Aisle"]
    assert [z.name for z in typed] == ["shelf-1", "exit"]


def test_ws_frames_prefixes_session_id(client: TestClient) -> None:
    body = client.post(
        "/api/session/cameras", json={"urls": ["rtsp://a.local/1"]}
    ).json()
    session_id = body["sessions"][0]["id"]
    with client.websocket_connect("/api/ws/frames") as ws:
        message = ws.receive_bytes()
    assert message[:12].decode("ascii") == session_id
    assert message[12:] == b"\xff\xd8fake-jpeg"
