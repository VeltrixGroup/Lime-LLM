"""«Подтвердить» / «Ложная тревога» in the Telegram alerts group save the review.

Before, a press counted only from someone who had linked their Telegram to
a cabinet account; in a store's alerts group nobody had, so every press was
refused with a small "no right" pop-up. The store chose: anyone in its
alerts group may press; the incident records who did.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from storeguard.cloud import telegram as telegram_mod
from storeguard.cloud.app import create_cloud_app
from storeguard.cloud.models import Event, TelegramConfig, TelegramRecipient
from storeguard.cloud.tgbot import handle_update

GROUP = "-5286694297"


@pytest.fixture()
def calls(monkeypatch) -> dict[str, list]:
    seen: dict[str, list] = {"send": [], "answer": [], "clear": []}
    monkeypatch.setattr(telegram_mod, "send_detail", lambda *a, **k: seen["send"].append((a, k))
                        or telegram_mod.SendResult(True, "text"))
    monkeypatch.setattr(telegram_mod, "answer_callback", lambda *a, **k: seen["answer"].append(a))
    monkeypatch.setattr(telegram_mod, "clear_buttons", lambda *a, **k: seen["clear"].append(a))
    return seen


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
    c.put("/api/settings/telegram", json={"enabled": True, "bot_token": "BOT", "chat_id": GROUP})
    return c


def _incident(app, owner: TestClient) -> str:
    token = owner.post("/api/agent-keys", json={"name": "pc"}).json()["token"]
    agent = TestClient(app)
    agent.headers.update({"Authorization": f"Bearer {token}"})
    return agent.post("/api/agent/events", json={"kind": "exit_no_pay", "message": "вынос"}).json()["id"]


def _press(app, owner, action: str, ev_id: str, chat: str, person: dict) -> None:
    with app.state.session_factory() as db:
        cfg = db.get(TelegramConfig, owner.get("/api/me").json()["tenant"]["id"])
        handle_update(db, cfg, {"callback_query": {
            "id": "cb1", "data": f"{action}:{ev_id}", "from": person,
            "message": {"chat": {"id": int(chat)}, "message_id": 77},
        }})


def test_anyone_in_the_alerts_group_confirms(app, owner, calls) -> None:
    ev = _incident(app, owner)
    calls["send"].clear()
    anvar = {"id": 1001, "first_name": "Анвар", "last_name": "Каримов", "username": "anvar"}
    _press(app, owner, "ok", ev, GROUP, anvar)

    detail = owner.get(f"/api/incidents/{ev}").json()
    assert detail["status"] == "confirmed"
    assert detail["reviewed_by_name"] == "Telegram · Анвар Каримов (@anvar)"
    assert calls["answer"][0][2] == "Нарушение подтверждено"
    assert calls["clear"] == [("BOT", GROUP, 77)]  # the buttons go
    # ...and the group sees who handled it, as a quiet reply to that message
    [(args, kwargs)] = calls["send"]
    assert args[1] == GROUP and args[2] == "🔴 Нарушение подтверждено — Анвар Каримов (@anvar)"
    assert kwargs["reply_to"] == 77 and kwargs["silent"] is True


def test_false_alarm_from_the_group(app, owner, calls) -> None:
    ev = _incident(app, owner)
    _press(app, owner, "no", ev, GROUP, {"id": 1002, "username": "dilnoza"})
    detail = owner.get(f"/api/incidents/{ev}").json()
    assert detail["status"] == "false"
    assert detail["reviewed_by_name"] == "Telegram · @dilnoza"


def test_a_linked_cabinet_user_is_recorded_by_name(app, owner, calls) -> None:
    ev = _incident(app, owner)
    me = owner.get("/api/me").json()
    with app.state.session_factory() as db:
        db.add(TelegramRecipient(tenant_id=me["tenant"]["id"], user_id=me["user"]["id"],
                                 chat_id="1003", link_token="used"))
        db.commit()
    _press(app, owner, "ok", ev, GROUP, {"id": 1003, "first_name": "Shohruh"})
    name = owner.get(f"/api/incidents/{ev}").json()["reviewed_by_name"]
    assert name.endswith("· Telegram") and name != "Telegram · Shohruh"


def test_other_chats_still_need_a_linked_account(app, owner, calls) -> None:
    ev = _incident(app, owner)
    # a private chat with the bot, or some other group the bot is in
    _press(app, owner, "ok", ev, "424242", {"id": 424242, "first_name": "Kto-to"})
    _press(app, owner, "ok", ev, "-100999", {"id": 5, "first_name": "Chuzhoy"})
    assert owner.get(f"/api/incidents/{ev}").json()["status"] == "new"
    assert [a[2] for a in calls["answer"]] == ["Нет права обрабатывать инциденты"] * 2


def test_reviewing_in_the_cabinet_replaces_the_telegram_name(app, owner, calls) -> None:
    ev = _incident(app, owner)
    _press(app, owner, "ok", ev, GROUP, {"id": 1001, "first_name": "Анвар"})
    out = owner.patch(f"/api/incidents/{ev}", json={"status": "false"}).json()
    assert out["status"] == "false" and "Telegram" not in out["reviewed_by_name"]
    with app.state.session_factory() as db:
        assert db.get(Event, ev).reviewed_via is None
