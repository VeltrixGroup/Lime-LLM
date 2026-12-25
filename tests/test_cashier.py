"""The cashier: whoever works the register's "Место кассира" zone.

They get their own label and colour ("Кассир"), stop counting as a visitor,
and are watched for phone use / idling like employees — so "the cashier is on
the phone for 5 minutes" reaches the owner even if nobody tagged them yet.
"""

from __future__ import annotations

import json
import queue
import time

import numpy as np
import pytest

import storeguard.dashboard.pipeline as pipeline
import storeguard.staff as staff
from storeguard.config import DetectorCfg
from storeguard.dashboard.context import COLOR_CASHIER, StoreContext
from storeguard.dashboard.pipeline import DetectionSession
from storeguard.geometry import Zone
from storeguard.reid import IdentityRegistry
from storeguard.staff import (
    CANDIDATE_AFTER_SEC,
    CASHIER_AFTER_SEC,
    LEARNED_TTL_SEC,
    SPOT_AFTER_SEC,
    SITTING_SEC,
    SPOT_CONFIRM_SEC,
    SPOTS_MAX,
    CASHIER_STAY_SEC,
    STAY_BREAK_SEC,
    Observation,
    StaffGallery,
    StoreActivity,
    zone_kind,
)
from storeguard.types import Track

ZONE = "cashier Место кассира 1"  # what the panel's «Место кассира» button names it


def _unit(seed: int, d: int = 16) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=d).astype(np.float32)
    return v / np.linalg.norm(v)


def test_cashier_zones_are_not_checkout_zones() -> None:
    # "cashier" starts with "cash" and "кассир" with "касс" (checkout prefixes).
    assert zone_kind(ZONE) == "cashier" and zone_kind("Кассир") == "cashier"
    assert zone_kind("Место кассира") == "cashier"
    assert zone_kind("checkout Касса 1") == "checkout" and zone_kind("Касса 2") == "checkout"


def _stand(act: StoreActivity, gid: int, zones: list[str], seconds: int, t0: float, **kw) -> float:
    for i in range(seconds + 1):
        act.observe([Observation(gid=gid, zones=zones, **kw)], t0 + i)
    return t0 + seconds


def test_standing_at_the_cashier_spot_makes_the_cashier_and_undoes_the_visitor() -> None:
    act = StoreActivity(StaffGallery())
    t0 = 1_000_000.0
    # Counted as a visitor first ("entered" after 3 s)...
    _stand(act, 1, [ZONE], int(CASHIER_AFTER_SEC) - 2, t0)
    assert not act.is_cashier(1)
    # ...then, long enough behind the register, the cashier: no longer a visitor.
    t = _stand(act, 1, [ZONE], 3, t0 + CASHIER_AFTER_SEC - 1)
    assert act.is_cashier(1) and not act.is_staff(1)
    entered = sum(r.get("entered", 0) for r in act.flush()["visitors"])
    assert entered == 0
    # Still the cashier after stepping into the hall.
    act.observe([Observation(gid=1, zones=["shelf-1"])], t + 1)
    assert act.is_cashier(1)


def test_a_customer_at_the_checkout_or_briefly_behind_it_is_no_cashier() -> None:
    act = StoreActivity(StaffGallery())
    _stand(act, 2, ["checkout Касса 1"], 30, 1_000_000.0)
    _stand(act, 3, [ZONE], int(CASHIER_AFTER_SEC) // 2, 1_000_000.0)
    assert not act.is_cashier(2) and not act.is_cashier(3)


def test_an_employee_at_the_cashier_spot_is_the_cashier_too() -> None:
    g = StaffGallery()
    amina = _unit(1)
    g.load([{"id": "e1", "name": "Амина К.", "embeddings": [amina.tolist()]}])
    act = StoreActivity(g)
    _stand(act, 4, [ZONE], int(CASHIER_AFTER_SEC) + 1, 1_000_000.0, feature=amina)
    assert act.is_staff(4) and act.is_cashier(4)


def test_an_untagged_cashier_becomes_a_staff_candidate() -> None:
    act = StoreActivity(StaffGallery())
    _stand(act, 5, [ZONE], int(CANDIDATE_AFTER_SEC) + 2, 1_000_000.0, feature=_unit(3))
    [cand] = act.take_candidates()
    assert cand["zone"] == ZONE and cand["person_id"].endswith("-5")


# ---------- a live session: label, colour, the phone alert ----------


class _Stream:
    def __init__(self, source, *a, **k) -> None:
        self.n = 40

    is_file = property(lambda self: False)
    fps = property(lambda self: 25.0)

    def read(self):
        if self.n <= 0:
            return None
        self.n -= 1
        time.sleep(0.005)
        return np.zeros((100, 100, 3), dtype=np.uint8)

    def release(self) -> None:
        pass


class _Register:
    """Person 1 stands behind the register, person 2 is a customer; phones optional."""

    phones = True

    def __init__(self, cfg) -> None:
        pass

    def reset(self) -> None:
        pass

    def update(self, frame):
        return [
            Track(track_id=1, box=(10.0, 10.0, 30.0, 60.0), conf=0.95),
            Track(track_id=2, box=(60.0, 10.0, 80.0, 60.0), conf=0.9),
        ]

    def detect_phones(self, frame):
        return [(15.0, 30.0, 20.0, 35.0), (65.0, 30.0, 70.0, 35.0)] if self.phones else []


def _session(monkeypatch, phones: bool, q: queue.Queue | None = None):
    monkeypatch.setattr(pipeline, "VideoStream", _Stream)
    monkeypatch.setattr(_Register, "phones", phones)
    monkeypatch.setattr(pipeline, "PersonTracker", _Register)
    monkeypatch.setattr(staff, "CASHIER_AFTER_SEC", 0.01)  # the cashier at once
    ctx = StoreContext(IdentityRegistry())
    ctx.apply_config({"rules": {"phone_min": 0.0005, "idle_min": 100}})  # ~0.03 s phone limit
    # Blank frames look alike: keep the two people apart for the ReID registry.
    monkeypatch.setattr(ctx.activity.gallery, "match", lambda f, ts=None, **kw: None)
    zone = Zone(ZONE, [(0.0, 0.4), (0.45, 0.4), (0.45, 1.0), (0.0, 1.0)])  # person 1's feet only
    s = DetectionSession("cam1", "rtsp://x/1", "Касса 2 верх", DetectorCfg(), loop=False,
                         zones=[zone], alert_queue=q, camera_id="cam-5", context=ctx)
    s.meta_viewers = 1
    return s, ctx


def test_the_cashier_on_the_phone_raises_an_alert(monkeypatch) -> None:
    q: queue.Queue = queue.Queue()
    s, ctx = _session(monkeypatch, phones=True, q=q)
    s.start()
    ev, frames, fps, cam_id, port, _on_sent = q.get(timeout=5)
    s.stop()
    assert ev.kind == "on_phone" and ev.track_id == 1 and cam_id == "cam-5"
    assert ev.message.startswith("Кассир в телефоне") and ev.extra["role"] == "cashier"
    assert ev.extra["employee_id"] is None
    _, meta, _ = s.peek_meta(0)
    by_kind = {p["kind"]: p for p in meta["people"]}
    assert by_kind["cashier"]["label"].startswith("Кассир · телефон")
    assert by_kind["visitor"]["label"].startswith("Посетитель #")  # the customer's phone doesn't count
    assert meta["counts"] == {"all": 2, "staff": 1, "visitors": 1}
    assert any(f["title"] == "Кассир взял телефон" for f in ctx.feed_since(0))
    with pytest.raises(queue.Empty):  # one alert, for the cashier only
        q.get(timeout=0.3)


def test_the_cashier_has_their_own_colour(monkeypatch) -> None:
    s, _ = _session(monkeypatch, phones=False)
    s.start()
    deadline = time.time() + 5
    cashier = None
    while time.time() < deadline and cashier is None:
        time.sleep(0.05)
        _, meta, _ = s.peek_meta(0)
        cashier = next((p for p in (meta or {}).get("people", []) if p["kind"] == "cashier"), None)
    s.stop()
    assert cashier is not None
    assert cashier["label"] == "Кассир" and cashier["color"] == COLOR_CASHIER == "#C792FF"


# -- no «Место кассира» drawn: the cashier is whoever keeps to one spot --

def _keep(act: StoreActivity, gid: int, seconds: int, t0: float, pos=(0.5, 0.9), jitter=0.0,
          auto=True, camera="CAM 05") -> float:
    rng = np.random.default_rng(gid)
    for i in range(seconds + 1):
        p = (pos[0] + rng.uniform(-jitter, jitter), pos[1] + rng.uniform(-jitter, jitter))
        act.observe([Observation(gid=gid, pos=p, auto_cashier=auto, camera=camera)], t0 + i)
    return t0 + seconds


def test_without_a_zone_whoever_stays_at_one_spot_becomes_the_cashier() -> None:
    act = StoreActivity(StaffGallery())
    t0 = 1_000_000.0
    t = _keep(act, 1, int(CASHIER_STAY_SEC) - 10, t0, jitter=0.05)  # shifting weight, a jumpy box
    assert not act.is_cashier(1)
    assert act.flush()["visitors"][0]["entered"] == 1  # a visitor so far
    t = _keep(act, 1, 15, t + 1, jitter=0.05)
    assert act.is_cashier(1)
    assert act.flush()["visitors"][0]["entered"] == -1  # not a visitor after all


def test_without_a_zone_a_customer_served_or_browsing_is_no_cashier() -> None:
    act = StoreActivity(StaffGallery())
    t0 = 1_000_000.0
    # Served at the counter for two minutes, then gone.
    _keep(act, 1, 120, t0, pos=(0.5, 0.3))
    # Walks the aisles for ten minutes, never long at one spot.
    for i in range(600):
        act.observe([Observation(gid=2, pos=((i % 120) / 120, 0.5), auto_cashier=True)], t0 + i)
    assert not act.is_cashier(1) and not act.is_cashier(2)


def test_stepping_away_briefly_keeps_the_count_but_leaving_starts_over() -> None:
    act = StoreActivity(StaffGallery())
    t0 = 1_000_000.0
    t = _keep(act, 1, 100, t0)
    t = _keep(act, 1, int(STAY_BREAK_SEC) - 5, t + 1, pos=(0.9, 0.2))  # to the shelf and back
    t = _keep(act, 1, int(CASHIER_STAY_SEC) - 95, t + 1)
    assert act.is_cashier(1)

    act = StoreActivity(StaffGallery())
    t = _keep(act, 2, 100, t0)
    t = _keep(act, 2, int(STAY_BREAK_SEC) + 5, t + 1, pos=(0.9, 0.2))  # left for good
    t = _keep(act, 2, int(CASHIER_STAY_SEC) - 95, t + 1)
    assert not act.is_cashier(2)


def test_with_a_zone_drawn_only_the_zone_makes_the_cashier() -> None:
    act = StoreActivity(StaffGallery())
    _keep(act, 1, int(CASHIER_STAY_SEC) * 2, 1_000_000.0, auto=False)
    assert not act.is_cashier(1)


def test_a_camera_without_zones_shows_the_guessed_cashier_without_alerts(monkeypatch) -> None:
    q: queue.Queue = queue.Queue()
    s, ctx = _session(monkeypatch, phones=True, q=q)
    s._zones = []  # nobody drew «Место кассира» here...
    ctx.cashier_zone_cameras.clear()  # ...or anywhere in the store
    monkeypatch.setattr(staff, "CASHIER_AFTER_SEC", 1e9)
    monkeypatch.setattr(staff, "CASHIER_STAY_SEC", 0.01)  # staying put makes the cashier at once
    s.start()
    deadline = time.time() + 2
    cashier = None
    while time.time() < deadline:
        time.sleep(0.05)
        got = s.peek_meta(0)
        cashier = next((p for p in (got[1] if got else {}).get("people", []) if p["kind"] == "cashier"),
                       None) or cashier
    s.stop()
    # Shown as a guess, her phone on the video (CAM 05, 2026-12-25: on the
    # phone and shown as nobody), but no alert until her spot is confirmed:
    # the guess picks whoever stands still (people waiting outside).
    assert cashier is not None and cashier["label"].startswith("Кассир? · телефон")
    with pytest.raises(queue.Empty):  # phones held, 0.03 s limit: still no alert
        q.get(timeout=0.3)


def test_once_her_spot_is_confirmed_the_phone_alert_comes(monkeypatch) -> None:
    q: queue.Queue = queue.Queue()
    s, ctx = _session(monkeypatch, phones=True, q=q)
    s._zones = []
    ctx.cashier_zone_cameras.clear()
    monkeypatch.setattr(staff, "CASHIER_AFTER_SEC", 1e9)
    monkeypatch.setattr(staff, "CASHIER_STAY_SEC", 0.01)
    monkeypatch.setattr(staff, "SITTING_SEC", 0.01)
    monkeypatch.setattr(staff, "SPOT_CONFIRM_SEC", 0.1)  # confirmed a few frames in
    s.start()
    ev = q.get(timeout=5)[0]
    s.stop()
    assert ev.kind == "on_phone" and ev.message.startswith("Кассир в телефоне")


def test_once_found_the_cashier_spot_works_like_a_zone() -> None:
    """The tracker gives the cashier a new id now and then: the new id is the
    cashier after SPOT_AFTER_SEC at her spot, not after the whole STAY time."""
    act = StoreActivity(StaffGallery())
    t0 = 1_000_000.0
    t = _keep(act, 1, int(CASHIER_STAY_SEC) + 1, t0, pos=(0.52, 0.99))
    assert act.is_cashier(1)
    t = _keep(act, 2, 1, t + 1, pos=(0.46, 0.98))  # same person, new id: takes over at once
    assert act.is_cashier(2)
    t = _keep(act, 5, int(SPOT_AFTER_SEC) - 2, t + 90, pos=(0.47, 0.97))  # back after a break (> HANDOVER_SEC)
    assert not act.is_cashier(5)
    t = _keep(act, 5, 3, t + 1, pos=(0.47, 0.97))  # ...the spot's own 30 s
    assert act.is_cashier(5)
    # A customer across the counter, the same spot on another camera: no.
    t = _keep(act, 3, 90, t + 1, pos=(0.5, 0.45))
    t = _keep(act, 4, 90, t + 1, pos=(0.52, 0.99), camera="CAM 02")
    assert not act.is_cashier(3) and not act.is_cashier(4)


def test_a_zone_on_any_camera_stops_the_guessing_everywhere(monkeypatch) -> None:
    """The guess (stays put = cashier) is only a fallback for a store with no
    «Место кассира» at all: a customer waiting by a display got called «Кассир»."""
    s, ctx = _session(monkeypatch, phones=False)  # this camera has the zone
    assert ctx.cashier_zone_cameras == {"Касса 2 верх"}
    floor = DetectionSession("cam2", "rtsp://x/2", "Зал", DetectorCfg(), loop=False,
                             zones=[], camera_id="cam-6", context=ctx)
    monkeypatch.setattr(staff, "CASHIER_AFTER_SEC", 1e9)
    monkeypatch.setattr(staff, "CASHIER_STAY_SEC", 0.01)
    floor.meta_viewers = 1
    floor.start()
    deadline = time.time() + 3
    kinds: set = set()
    while time.time() < deadline:
        time.sleep(0.05)
        got = floor.peek_meta(0)
        kinds |= {p["kind"] for p in (got[1] if got else {}).get("people", [])}
    floor.stop()
    assert kinds == {"visitor"}


def test_cashier_spots_do_not_pile_up() -> None:
    """Each guess used to add a spot: one customer who waited long at the
    counter made its front «the cashier's spot» for every customer after.
    Now at most SPOTS_MAX per camera; the least used goes first."""
    act = StoreActivity(StaffGallery())
    t = 1_000_000.0
    for gid, pos in enumerate([(0.2, 0.9), (0.22, 0.91), (0.5, 0.6), (0.8, 0.5), (0.1, 0.2)], start=1):
        t = _keep(act, gid, int(CASHIER_STAY_SEC) + 1, t + 200, pos=pos)
        assert act.is_cashier(gid)
    spots = act._cashier_spots["CAM 05"]
    assert len(spots) == SPOTS_MAX
    assert (spots[0].x, spots[0].y, spots[0].visits) == (0.2, 0.9, 2)  # the cashier's: kept
    # A customer standing where a one-off was found no longer counts as the cashier.
    _keep(act, 9, int(SPOT_AFTER_SEC) + 5, t + 200, pos=(0.5, 0.6))
    assert not act.is_cashier(9)


def test_a_confirmed_cashier_spot_is_a_real_cashier_after_a_restart(monkeypatch) -> None:
    """The spot where the cashier worked for hours, over several sittings, is
    as sure as a drawn zone: «Кассир» with alerts, and it survives a restart
    (CAM 11, 2026-12-25: «Посетитель» with a phone, 3 min after a deploy)."""
    act = StoreActivity(StaffGallery())
    t = 1_000_000.0
    t = _keep(act, 1, int(CASHIER_STAY_SEC) + 1, t, pos=(0.3, 0.8))
    assert act.is_cashier(1) and act.is_guessed_cashier(1)  # a guess: no alerts yet
    t = _keep(act, 1, int(SPOT_CONFIRM_SEC - CASHIER_STAY_SEC) - 60, t + 1, pos=(0.3, 0.8))
    assert act.is_guessed_cashier(1)  # a minute short of confirmed
    t = _keep(act, 1, 61, t + 1, pos=(0.3, 0.8))
    assert act.is_cashier(1) and not act.is_guessed_cashier(1)
    t = _keep(act, 2, 40, t + 300, pos=(0.31, 0.8))  # after a break, back at the spot
    assert act.is_cashier(2) and not act.is_guessed_cashier(2)

    saved = json.loads(json.dumps(act.export_learned()))  # what StoreContext writes
    fresh = StoreActivity(StaffGallery())  # the service restarted
    fresh.import_learned(saved, t + 600)
    t2 = _keep(fresh, 7, int(SPOT_AFTER_SEC) + 2, t + 600, pos=(0.3, 0.81))
    assert fresh.is_cashier(7) and not fresh.is_guessed_cashier(7)
    # A spot unused for two weeks is forgotten.
    old = StoreActivity(StaffGallery())
    old.import_learned(saved, t2 + 15 * 86400)
    assert old._cashier_spots == {}


def test_learned_looks_survive_a_restart_until_they_expire() -> None:
    act = StoreActivity(StaffGallery())
    look = _unit(21)
    act.gallery.learn("e1", "Эзерханова А.", look, 1_000_000.0)
    saved = json.loads(json.dumps(act.export_learned()))
    fresh = StoreActivity(StaffGallery())
    fresh.import_learned(saved, 1_000_000.0 + 3600)
    assert fresh.gallery.match(look, 1_000_000.0 + 3600)[:2] == ("e1", "Эзерханова А.")
    stale = StoreActivity(StaffGallery())
    stale.import_learned(saved, 1_000_000.0 + LEARNED_TTL_SEC + 1)
    assert stale.gallery.match(look, 1_000_000.0 + LEARNED_TTL_SEC + 1) is None


class _RegisterScored(_Register):
    """A detector that gives phone scores: one pass serves phones and faces."""

    def detect_phones_scored(self, frame, conf):
        rows = [(15.0, 30.0, 20.0, 35.0, 0.9), (65.0, 30.0, 70.0, 35.0, 0.9)] if self.phones else []
        return [r for r in rows if r[4] >= conf]


def test_phones_with_scores_still_alert_and_feed_the_face_check(monkeypatch) -> None:
    q: queue.Queue = queue.Queue()
    s, _ = _session(monkeypatch, phones=True, q=q)
    monkeypatch.setattr(pipeline, "PersonTracker", _RegisterScored)
    s.start()
    ev = q.get(timeout=5)[0]
    seen = [b for _, boxes in s._phones_seen for b in boxes]
    s.stop()
    assert ev.kind == "on_phone" and ev.track_id == 1
    assert (15.0, 30.0, 20.0, 35.0) in seen  # faces on it are a video


def test_a_phone_like_thing_on_the_counter_raises_no_alert(monkeypatch) -> None:
    """The card terminal under the cashier's arm (CAM 11): learned, ignored."""
    q: queue.Queue = queue.Queue()
    s, _ = _session(monkeypatch, phones=True, q=q)
    monkeypatch.setattr(pipeline, "PersonTracker", _RegisterScored)
    monkeypatch.setattr(pipeline.PhoneFixtures, "fixed", lambda self, b: True)
    s.start()
    with pytest.raises(queue.Empty):
        q.get(timeout=1.0)
    s.stop()



def test_customers_at_a_spot_a_customer_taught_never_confirm_it() -> None:
    """A customer who waited 10 minutes taught the front of the counter as a
    cashier spot. A hundred customers standing there a minute each must not
    make it «Кассир» with alerts."""
    act = StoreActivity(StaffGallery())
    t = _keep(act, 1, int(CASHIER_STAY_SEC) + 1, 1_000_000.0, pos=(0.6, 0.4))
    t = _keep(act, 1, 3, t + 1, pos=(0.6, 0.1))  # ...and walked off
    for gid in range(2, 102):  # one after another, each a minute, then off
        t = _keep(act, gid, 60, t + 2, pos=(0.6, 0.4))
        t = _keep(act, gid, 3, t + 1, pos=(0.6, 0.1))
    [spot] = act._cashier_spots["CAM 05"]
    assert spot.visits == 1 and not spot.confirmed
    assert act.is_guessed_cashier(101)  # still only a guess: no alerts



def _sit(act: StoreActivity, gid: int, seconds: int, t0: float, pos=(0.53, 0.99)) -> float:
    """``_keep`` with a look of their own: from above, unlike the last id."""
    feat = _unit(100 + gid)
    for i in range(seconds + 1):
        act.observe([Observation(gid=gid, pos=pos, feature=feat, auto_cashier=True, camera="CAM 05")], t0 + i)
    return t0 + seconds


def test_a_new_id_where_she_sat_carries_on_her_time(monkeypatch) -> None:
    """CAM 05, 2026-12-25: the tracker renumbered the cashier every minute or
    two (#1 -> #11 -> #24 -> #26) and her time at the register started over
    each time: never found, «Посетитель» with a phone in her hand."""
    monkeypatch.setattr(staff, "HANDOVER_MIN_SIM", -1.0)  # random test looks: not alike at all
    act = StoreActivity(StaffGallery())
    half = int(CASHIER_STAY_SEC / 2)
    t = _sit(act, 1, half, 1_000_000.0)
    t = _sit(act, 11, half - 5, t + 40, pos=(0.52, 0.99))  # 40 s unseen: too long to join
    assert not act.is_cashier(11)
    t = _sit(act, 11, 10, t + 1, pos=(0.52, 0.99))
    assert act.is_cashier(11)


def test_someone_who_walked_away_hands_nothing_over(monkeypatch) -> None:
    monkeypatch.setattr(staff, "HANDOVER_MIN_SIM", -1.0)
    act = StoreActivity(StaffGallery())
    half = int(CASHIER_STAY_SEC / 2)
    t = _sit(act, 1, half, 1_000_000.0, pos=(0.6, 0.4))
    t = _sit(act, 1, 5, t + 1, pos=(0.6, 0.1))  # walked off, then lost
    t = _sit(act, 2, half + 10, t + 5, pos=(0.6, 0.4))
    assert not act.is_cashier(2)


def test_renumbered_every_90_s_her_spot_still_gets_confirmed(monkeypatch) -> None:
    """Each id sat less than SITTING_SEC: without the handover none of her
    time counted and the alerts never came on."""
    monkeypatch.setattr(staff, "HANDOVER_MIN_SIM", -1.0)
    act = StoreActivity(StaffGallery())
    t0 = 1_000_000.0
    t = _sit(act, 1, int(CASHIER_STAY_SEC) + 1, t0)
    assert act.is_guessed_cashier(1)
    gid = 2
    while t - t0 < SPOT_CONFIRM_SEC + 900:
        t = _sit(act, gid, 90, t + 40)  # a new id every 90 s, 40 s unseen in between
        assert act.is_cashier(gid)  # the same person: no 30 s wait
        gid += 1
    assert not act.is_guessed_cashier(gid - 1)  # confirmed: «Кассир», alerts on


def test_someone_else_at_her_spot_does_not_inherit_it() -> None:
    """A new id that looks clearly unlike the one who vanished there is a
    different person (a customer reaching over): no handover."""
    act = StoreActivity(StaffGallery())
    half = int(CASHIER_STAY_SEC / 2)
    t = _sit(act, 1, half, 1_000_000.0)
    other = -_unit(101)  # the opposite of her look
    for i in range(half + 10):
        act.observe([Observation(gid=2, pos=(0.53, 0.99), feature=other, auto_cashier=True,
                                 camera="CAM 05")], t + 5 + i)
    assert not act.is_cashier(2)



def test_a_spot_found_by_itself_alerts_the_phone_but_not_sitting_still(monkeypatch) -> None:
    """A learned spot may be a desk in the back room (CAM 04), where sitting
    still is the work: no idle alert there; in a drawn zone there is one."""
    q: queue.Queue = queue.Queue()
    s, ctx = _session(monkeypatch, phones=False, q=q)
    ctx.apply_config({"rules": {"phone_min": 100, "idle_min": 0.0005}})
    s._zones = []
    ctx.cashier_zone_cameras.clear()
    monkeypatch.setattr(staff, "CASHIER_AFTER_SEC", 1e9)
    monkeypatch.setattr(staff, "CASHIER_STAY_SEC", 0.01)
    monkeypatch.setattr(staff, "SITTING_SEC", 0.01)
    monkeypatch.setattr(staff, "SPOT_CONFIRM_SEC", 0.1)
    s.start()
    with pytest.raises(queue.Empty):
        q.get(timeout=1.5)
    s.stop()
    assert any(p["label"].startswith("Кассир") for p in s.peek_meta(0)[1]["people"])

    q2: queue.Queue = queue.Queue()
    s2, ctx2 = _session(monkeypatch, phones=False, q=q2)  # the zone is drawn
    ctx2.apply_config({"rules": {"phone_min": 100, "idle_min": 0.0005}})
    s2.start()
    ev = q2.get(timeout=5)[0]
    s2.stop()
    assert ev.kind == "idle" and ev.extra["role"] == "cashier"


def test_someone_who_stays_long_is_shown_as_staff(monkeypatch) -> None:
    """CAM 01 / CAM 02 / CAM 04, 2026-12-25: employees nobody named showed
    as «Посетитель» all day. Staying long makes them «Сотрудник?»."""
    s, ctx = _session(monkeypatch, phones=False)
    monkeypatch.setattr(staff, "LONG_STAY_SEC", 0.01)
    s.start()
    deadline, other = time.time() + 3, None
    while time.time() < deadline and other is None:
        time.sleep(0.05)
        got = s.peek_meta(0)
        other = next((p for p in (got[1] if got else {}).get("people", []) if p["id"] == 2
                      and p["label"] == "Сотрудник?"), None)
    s.stop()
    assert other is not None and other["kind"] == "staff"
    assert not s._stats.error


class _RegisterStill(_Register):
    """A detector that learned a still object, and records what it was given."""

    calls: list = []

    def import_static(self, boxes, w, h):
        self.calls.append(("import", boxes, w, h))

    def update(self, frame):
        self.calls.append(("update",))
        return super().update(frame)

    def export_static(self, w, h):
        return [[0.5, 0.6, 0.55, 0.9]]


def test_the_camera_gets_its_still_objects_back_before_its_first_frame(monkeypatch) -> None:
    s, ctx = _session(monkeypatch, phones=False)
    monkeypatch.setattr(pipeline, "PersonTracker", _RegisterStill)
    monkeypatch.setattr(_RegisterStill, "calls", [])
    ctx.remember_static("Касса 2 верх", [[0.1, 0.2, 0.3, 0.4]])  # learned before the restart
    s.start()
    time.sleep(0.5)
    s.stop()
    calls = _RegisterStill.calls
    assert calls[0][0] == "import" and calls[0][1] == [[0.1, 0.2, 0.3, 0.4]]
    assert ("update",) in calls[1:]
    # ...and what it knows now is kept for the next restart.
    assert ctx.static_for("Касса 2 верх") == [[0.5, 0.6, 0.55, 0.9]]
