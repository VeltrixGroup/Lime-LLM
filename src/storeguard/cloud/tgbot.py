"""Background Telegram bot loop for every tenant with a connected bot.

* ``/start <code>`` from the link on the Settings page binds that chat to a
  :class:`~storeguard.cloud.models.TelegramRecipient`.
* "Подтвердить" / "Ложная тревога" buttons under an incident message update
  the incident (only for recipients whose role has the ``resolve`` right).
* Incidents still "new" after ``remind_min`` minutes get one reminder.

Short-polls ``getUpdates`` (no webhook), so it works on a store PC without a
public address. One thread for all tenants; every step is best-effort.
"""

from __future__ import annotations

import secrets
import threading
import time
from datetime import timedelta

from rich.console import Console
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from storeguard.cloud import services, telegram
from storeguard.cloud.auth import permissions_of
from storeguard.cloud.models import (
    INCIDENT_CONFIRMED,
    INCIDENT_FALSE,
    INCIDENT_NEW,
    Event,
    Membership,
    TelegramConfig,
    TelegramRecipient,
)

_console = Console(stderr=True)

#: A group becomes the alerts group only while its store's owner is linking
#: one: "Проверить подключение" on the Settings page opens this window.
#: Without it, any stranger who added the (public) bot to their own group
#: got every incident clip of a store that had no group set.
PAIRING_SEC = 600
_pairing: dict[str, tuple[float, float]] = {}  # tenant -> (opened at, open until)
_pairing_lock = threading.Lock()


def open_pairing(tenant_id: str, seconds: float = PAIRING_SEC) -> None:
    """Let a group that adds / writes to the bot become this store's alerts group."""
    now = time.time()
    with _pairing_lock:
        opened, until = _pairing.get(tenant_id, (now, 0.0))
        if until < now:
            opened = now  # a new window; an open one keeps its start
        _pairing[tenant_id] = (opened, now + seconds)


def pairing_accepts(tenant_id: str, at: float | None = None) -> bool:
    """Is linking open for this store, for an update sent at ``at`` (epoch s)?"""
    now = time.time()
    with _pairing_lock:
        opened, until = _pairing.get(tenant_id, (0.0, 0.0))
    if now > until:
        return False
    return at is None or at >= opened - 5


def _update_time(upd: dict) -> float | None:
    for key in ("my_chat_member", "message"):
        date = (upd.get(key) or {}).get("date")
        if isinstance(date, (int, float)):
            return float(date)
    return None


def handle_update(db: Session, cfg: TelegramConfig, upd: dict) -> None:
    """Apply one Telegram update to the database (testable without a network)."""
    # The bot was added to (or wrote in) a group: that's the alerts group,
    # unless one is already set ("Проверить подключение" relies on this).
    member = upd.get("my_chat_member") or {}
    for chat in ((member.get("chat") or {}), ((upd.get("message") or {}).get("chat") or {})):
        if (
            chat.get("type") in ("group", "supergroup")
            and not cfg.chat_id
            and pairing_accepts(cfg.tenant_id, _update_time(upd))
        ):
            cfg.chat_id = str(chat["id"])
            db.commit()
    msg = upd.get("message") or {}
    text = (msg.get("text") or "").strip()
    if text.startswith("/start"):
        parts = text.split(maxsplit=1)
        chat_id = str((msg.get("chat") or {}).get("id", ""))
        if len(parts) == 2 and chat_id:
            rec = db.scalar(
                select(TelegramRecipient).where(
                    TelegramRecipient.tenant_id == cfg.tenant_id,
                    TelegramRecipient.link_token == parts[1].strip(),
                )
            )
            if rec is not None:
                rec.chat_id = chat_id
                # One-time link: a forwarded/leaked link can't re-bind it later.
                rec.link_token = secrets.token_urlsafe(16)
                db.commit()
                telegram.send(cfg.bot_token, chat_id, services.tg_text(cfg, "linked"))
        return

    cb = upd.get("callback_query")
    if not cb:
        return
    data = cb.get("data") or ""
    action, _, event_id = data.partition(":")
    if action not in ("ok", "no") or not event_id:
        return
    chat_id = str(((cb.get("message") or {}).get("chat") or {}).get("id", ""))
    person = cb.get("from") or {}
    from_id = str(person.get("id", ""))
    ev = db.scalar(select(Event).where(Event.id == event_id, Event.tenant_id == cfg.tenant_id))
    if ev is None:
        return
    # Who pressed it: a linked recipient (their private chat id == their user id).
    rec = db.scalar(
        select(TelegramRecipient).where(
            TelegramRecipient.tenant_id == cfg.tenant_id, TelegramRecipient.chat_id == from_id
        )
    ) if from_id else None
    member = rec and db.scalar(
        select(Membership).where(
            Membership.tenant_id == cfg.tenant_id, Membership.user_id == rec.user_id
        )
    )
    # The store chose: anyone in its alerts group may confirm / dismiss (it
    # decides who is in the group). In a private chat, only a linked account
    # with the right to handle incidents.
    in_group = bool(cfg.chat_id) and chat_id == cfg.chat_id
    if not in_group and not (member and "resolve" in permissions_of(db, member)):
        telegram.answer_callback(cfg.bot_token, cb.get("id", ""), services.tg_text(cfg, "denied"))
        return
    name = _person_name(person)
    ev.status = INCIDENT_CONFIRMED if action == "ok" else INCIDENT_FALSE
    ev.reviewed_by = rec.user_id if member else None
    ev.reviewed_via = f"Telegram · {name}"[:200]
    ev.reviewed_at = services.utcnow()
    db.commit()
    done = services.tg_text(cfg, "confirmed" if action == "ok" else "dismissed")
    telegram.answer_callback(cfg.bot_token, cb.get("id", ""), done)
    message = cb.get("message") or {}
    if message.get("message_id") and chat_id:
        telegram.clear_buttons(cfg.bot_token, chat_id, message["message_id"])
        if in_group:
            # So the rest of the group sees it's handled, and by whom.
            mark = "🔴" if action == "ok" else "🟢"
            telegram.send(
                cfg.bot_token, chat_id, f"{mark} {done} — {name}",
                reply_to=message["message_id"], silent=True,
            )


def _person_name(person: dict) -> str:
    """ "Анвар Каримов (@anvar)" from a Telegram user object."""
    full = " ".join(
        str(person.get(k) or "").strip() for k in ("first_name", "last_name")
    ).strip()
    username = str(person.get("username") or "").strip()
    if full and username:
        return f"{full} (@{username})"
    return full or (f"@{username}" if username else f"id {person.get('id', '?')}")


def send_reminders(db: Session, cfg: TelegramConfig, base_url: str) -> int:
    """One reminder per incident still "new" after ``remind_min`` minutes."""
    if not cfg.remind_min:
        return 0
    cutoff = services.utcnow() - timedelta(minutes=cfg.remind_min)
    oldest = services.utcnow() - timedelta(days=1)
    rows = db.scalars(
        select(Event).where(
            Event.tenant_id == cfg.tenant_id,
            Event.status == INCIDENT_NEW,
            Event.reminded_at.is_(None),
            Event.created_at <= cutoff,
            Event.created_at >= oldest,
            Event.kind != "camera_offline",
        )
    ).all()
    sent = 0
    for ev in rows:
        targets = services.telegram_targets(db, cfg, ev)
        text = f"⏰ {services.tg_text(cfg, 'remind')}\n" + services.incident_text(db, cfg, ev, base_url)
        markup = None
        if cfg.buttons:
            markup = telegram.review_keyboard(
                ev.id, (services.tg_text(cfg, "ok"), services.tg_text(cfg, "no"))
            )
        for chat in targets:
            telegram.send(cfg.bot_token, chat, text, reply_markup=markup, silent=services._in_quiet_hours(cfg))
        ev.reminded_at = services.utcnow()
        sent += 1
    db.commit()
    return sent


class BotPoller:
    """Runs :func:`poll_once` every ``interval`` seconds on a daemon thread."""

    def __init__(self, session_factory: sessionmaker, base_url: str, interval: float = 3.0) -> None:
        self._sf = session_factory
        self._base_url = base_url
        self._interval = interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def poll_once(self) -> None:
        with self._sf() as db:
            cfgs = db.scalars(
                select(TelegramConfig).where(
                    TelegramConfig.enabled.is_(True), TelegramConfig.bot_token != ""
                )
            ).all()
            for cfg in cfgs:
                try:
                    updates = telegram.get_updates(cfg.bot_token, cfg.update_offset)
                    for upd in updates:
                        cfg.update_offset = max(cfg.update_offset, int(upd.get("update_id", 0)) + 1)
                        handle_update(db, cfg, upd)
                    db.commit()
                    send_reminders(db, cfg, self._base_url)
                except Exception as exc:  # noqa: BLE001 - one bad tenant mustn't stop the rest
                    db.rollback()
                    _console.log(f"[red]telegram bot poll failed for a tenant: {exc}[/red]")

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                self.poll_once()
            except Exception as exc:  # noqa: BLE001
                _console.log(f"[red]telegram bot loop error: {exc}[/red]")

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="telegram-bot", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

