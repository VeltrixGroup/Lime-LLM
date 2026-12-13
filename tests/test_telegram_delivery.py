"""Each incident records what really went to Telegram, and can be sent again by hand.

Before, the incident page said "Клип отправлен в Telegram: группа" from the
current settings — also for an incident from before the group was connected.
"""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

import storeguard.cloud.telegram as telegram_mod
from storeguard.cloud.app import create_cloud_app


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


def _incident(app, owner: TestClient, clip: bytes | None = b"\x00\x00\x00\x18ftypmp42") -> str:
    token = owner.post("/api/agent-keys", json={"name": "pc"}).json()["token"]
    agent = TestClient(app)
    agent.headers.update({"Authorization": f"Bearer {token}"})
    ev = agent.post("/api/agent/events", json={"kind": "exit_no_pay"}).json()
    if clip is not None:
        agent.post(f"/api/agent/events/{ev['id']}/clip", files={"clip": ("a.mp4", clip, "video/mp4")})
    return ev["id"]


def _wait_for_log(owner: TestClient, ev_id: str, n: int = 1) -> list[dict]:
    for _ in range(100):
        out = owner.get(f"/api/incidents/{ev_id}").json()["telegram_deliveries"]
        if len(out) >= n:
            return out
        time.sleep(0.05)
    return out


def test_an_incident_from_before_telegram_was_set_up_shows_nothing_sent(app, owner) -> None:
    ev = _incident(app, owner)
    owner.put("/api/settings/telegram", json={"enabled": True, "bot_token": "T", "chat_id": "-100"})
    assert owner.get(f"/api/incidents/{ev}").json()["telegram_deliveries"] == []


def test_automatic_delivery_is_recorded_with_what_went_out(app, owner, monkeypatch) -> None:
    sent = []
    monkeypatch.setattr(telegram_mod, "send_detail", lambda *a, **k: sent.append(k) or
                        telegram_mod.SendResult(True, "video"))
    owner.put("/api/settings/telegram", json={"enabled": True, "bot_token": "T", "chat_id": "-100"})
    ev = _incident(app, owner)
    [d] = _wait_for_log(owner, ev)
    assert (d["to"], d["ok"], d["sent_as"], d["manual"]) == ("группа", True, "video", False)
    assert sent and sent[0]["video"]


def test_a_clip_telegram_refused_is_reported(app, owner, monkeypatch) -> None:
    monkeypatch.setattr(telegram_mod, "send_detail", lambda *a, **k: telegram_mod.SendResult(
        True, "text", "клип не принят (Request Entity Too Large)"))
    owner.put("/api/settings/telegram", json={"enabled": True, "bot_token": "T", "chat_id": "-100"})
    ev = _incident(app, owner)
    [d] = _wait_for_log(owner, ev)
    assert d["sent_as"] == "text" and "Too Large" in d["note"]


def test_send_an_incident_again_by_hand(app, owner, monkeypatch) -> None:
    ev = _incident(app, owner)  # happened before Telegram was connected
    owner.put("/api/settings/telegram", json={"enabled": True, "bot_token": "T", "chat_id": "-100"})
    calls = []
    monkeypatch.setattr(telegram_mod, "send_detail", lambda *a, **k: calls.append((a, k)) or
                        telegram_mod.SendResult(True, "video"))
    res = owner.post(f"/api/incidents/{ev}/telegram")
    assert res.status_code == 200
    body = res.json()
    assert [r["to"] for r in body["results"]] == ["группа"] and body["results"][0]["manual"]
    assert body["telegram_deliveries"][0]["ok"] is True
    (args, kwargs) = calls[0]
    assert args[1] == "-100" and kwargs["video"]  # the clip went too
    assert kwargs["silent"] is False


def test_sending_by_hand_explains_why_it_cannot(app, owner) -> None:
    ev = _incident(app, owner)
    off = owner.post(f"/api/incidents/{ev}/telegram")
    assert off.status_code == 400 and "Telegram выключен" in off.json()["detail"]
    owner.put("/api/settings/telegram", json={"enabled": True, "bot_token": "T", "chat_id": ""})
    nobody = owner.post(f"/api/incidents/{ev}/telegram")
    assert nobody.status_code == 400 and "Некому отправить" in nobody.json()["detail"]


def test_only_people_who_handle_incidents_can_send(app, owner) -> None:
    ev = _incident(app, owner)
    owner.post("/api/org/members", json={"email": "a@a.com", "password": "analyst123", "role": "analyst"})
    analyst = TestClient(app)
    analyst.post("/api/auth/login", json={"email": "a@a.com", "password": "analyst123"})
    assert analyst.post(f"/api/incidents/{ev}/telegram").status_code == 403


def test_errors_never_contain_the_bot_token(monkeypatch) -> None:
    class _Resp:
        ok, status_code, content, text = False, 401, b"x", "nope"

        def json(self):
            return {"ok": False, "description": "Unauthorized for /botSECRET123/sendMessage"}

    monkeypatch.setattr(telegram_mod.requests, "post", lambda *a, **k: _Resp())
    res = telegram_mod.send_detail("SECRET123", "-100", "hi")
    assert res.ok is False and "SECRET123" not in res.note and "***" in res.note

    def boom(*a, **k):
        raise ConnectionError("Max retries exceeded with url: /botSECRET123/sendMessage")

    monkeypatch.setattr(telegram_mod.requests, "post", boom)
    res = telegram_mod.send_detail("SECRET123", "-100", "hi")
    assert res.ok is False and "SECRET123" not in res.note
