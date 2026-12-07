"""Regression tests for the backend bugs found in the review."""

from __future__ import annotations

import threading
import time

import pytest
from fastapi.testclient import TestClient

from storeguard.cloud import services, tgbot
from storeguard.cloud.app import create_cloud_app
from storeguard.cloud.models import TelegramConfig


@pytest.fixture()
def app(tmp_path):
    return create_cloud_app(
        database_url=f"sqlite:///{tmp_path / 'cloud.db'}", secret_key="test-secret-key",
        create_tables=True, events_dir=str(tmp_path / "events"),
    )


@pytest.fixture()
def owner(app) -> TestClient:
    c = TestClient(app)
    c.post("/api/auth/signup", json={"email": "o@a.com", "password": "ownerpass1", "org_name": "S"})
    return c


def _tenant(owner: TestClient) -> str:
    return owner.get("/api/me").json()["tenant"]["id"]


# ---- logins end when the password changes ---------------------------------------


def test_changing_the_password_logs_out_other_sessions(app, owner) -> None:
    laptop = TestClient(app)
    laptop.post("/api/auth/login", json={"email": "o@a.com", "password": "ownerpass1"}).raise_for_status()
    assert laptop.get("/api/me").status_code == 200

    res = owner.post("/api/auth/change-password",
                     json={"current_password": "ownerpass1", "new_password": "newpass123"})
    assert res.status_code == 200
    assert owner.get("/api/me").status_code == 200  # the one who changed it stays in
    assert laptop.get("/api/me").status_code == 401  # everyone else is out
    assert laptop.get("/live/api/sessions").status_code in (401, 404, 502)


def test_a_session_from_before_this_update_must_log_in_again(app, owner) -> None:
    from itsdangerous import TimestampSigner  # noqa: F401 — only to show what the cookie is

    # Simulate an old cookie: same user/tenant, no password fingerprint.
    import base64
    import json

    from itsdangerous import TimestampSigner as Signer

    me = owner.get("/api/me").json()
    payload = base64.b64encode(json.dumps({"user_id": me["user"]["id"],
                                           "tenant_id": me["tenant"]["id"]}).encode())
    cookie = Signer("test-secret-key").sign(payload).decode()
    old = TestClient(app)
    old.cookies.set("storeguard_session", cookie)
    assert old.get("/api/me").status_code == 401


# ---- clips can't run as a web page ----------------------------------------------


def _agent(app, owner) -> TestClient:
    token = owner.post("/api/agent-keys", json={"name": "pc"}).json()["token"]
    c = TestClient(app)
    c.headers.update({"Authorization": f"Bearer {token}"})
    return c


def test_uploaded_html_is_not_served_as_a_page(app, owner) -> None:
    agent = _agent(app, owner)
    ev = agent.post("/api/agent/events", json={"kind": "exit_no_pay"}).json()
    page = b"<html><script>fetch('/api/org/members')</script></html>"
    agent.post(f"/api/agent/events/{ev['id']}/clip",
               files={"clip": ("a.mp4", page, "text/html")}).raise_for_status()
    res = owner.get(f"/api/events/{ev['id']}/clip")
    assert res.status_code == 200
    assert res.headers["content-type"] == "application/octet-stream"
    assert res.headers["x-content-type-options"] == "nosniff"
    assert res.headers["content-disposition"] == "attachment"


def test_a_real_video_still_plays_inline(app, owner) -> None:
    agent = _agent(app, owner)
    ev = agent.post("/api/agent/events", json={"kind": "exit_no_pay"}).json()
    agent.post(f"/api/agent/events/{ev['id']}/clip",
               files={"clip": ("a.mp4", b"\x00\x00\x00\x18ftypmp42", "video/mp4")}).raise_for_status()
    res = owner.get(f"/api/events/{ev['id']}/clip")
    assert res.headers["content-type"] == "video/mp4"
    assert "content-disposition" not in res.headers


# ---- incident numbers never repeat -------------------------------------------------


def test_incident_numbers_are_unique_when_cameras_report_at_once(app, owner) -> None:
    tenant = _tenant(owner)
    sf = app.state.session_factory
    errors: list[Exception] = []

    def report() -> None:
        for _ in range(3):
            with sf() as db:
                try:
                    services.record_event(db, tenant, kind="camera_offline", message="x")
                except Exception as exc:  # noqa: BLE001
                    errors.append(exc)

    threads = [threading.Thread(target=report) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert errors == []
    with sf() as db:
        from sqlalchemy import select

        from storeguard.cloud.models import Event

        numbers = list(db.scalars(select(Event.number).where(Event.tenant_id == tenant)))
    assert len(numbers) == 24 and len(set(numbers)) == 24


def test_rules_and_roles_are_created_once_however_often_asked(app, owner) -> None:
    from storeguard.cloud.auth import ensure_system_roles

    tenant = _tenant(owner)
    with app.state.session_factory() as db:
        first = services.ensure_rules(db, tenant)
        again = services.ensure_rules(db, tenant)
        assert first is again
        roles = ensure_system_roles(db, tenant)
        assert set(roles) >= {"owner"} or roles  # built-in roles exist
        assert ensure_system_roles(db, tenant).keys() == roles.keys()
        db.commit()


# ---- Telegram: only the owner's group becomes the alerts group ---------------------


def _group_update(chat_id: int, at: float | None = None) -> dict:
    return {"update_id": 1, "my_chat_member": {
        "chat": {"id": chat_id, "type": "supergroup", "title": "x"},
        "date": int(at if at is not None else time.time()),
    }}


def test_a_strangers_group_does_not_get_the_alerts(app, owner) -> None:
    tenant = _tenant(owner)
    with app.state.session_factory() as db:
        cfg = TelegramConfig(tenant_id=tenant, bot_token="T", chat_id="")
        db.add(cfg)
        db.commit()
        tgbot.handle_update(db, cfg, _group_update(-100999))
        assert cfg.chat_id == ""  # nobody was linking a group


def test_the_owners_group_is_linked_while_linking(app, owner) -> None:
    tenant = _tenant(owner)
    with app.state.session_factory() as db:
        cfg = TelegramConfig(tenant_id=tenant, bot_token="T", chat_id="")
        db.add(cfg)
        db.commit()
        tgbot.open_pairing(tenant)  # "Проверить подключение" was pressed
        tgbot.handle_update(db, cfg, _group_update(-100777, at=time.time() - 3600))
        assert cfg.chat_id == ""  # an hour-old update: from before linking began
        tgbot.handle_update(db, cfg, _group_update(-100555))
        assert cfg.chat_id == "-100555"
    tgbot._pairing.pop(tenant, None)


# ---- candidates --------------------------------------------------------------------


def test_a_broken_crop_does_not_lose_the_candidate(app, owner) -> None:
    tenant = _tenant(owner)
    with app.state.session_factory() as db:
        cand = services.record_candidate(db, tenant, {
            "person_id": "run1-3", "zone": "Склад", "embedding": [0.1, 0.2], "crop_jpeg_b64": "abc",
        })
        assert cand is not None and cand.crop_jpeg is None
