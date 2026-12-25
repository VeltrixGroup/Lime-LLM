"""Tests for the idle and on-phone scenarios (Slice 3).

Both are deterministic: idle is pure geometry, and the phone scenario takes an
injected detector, so neither test needs a real YOLO model.
"""

from __future__ import annotations

import numpy as np

from storeguard.scenarios.idle import IdleScenario
from storeguard.scenarios.phone import FIXED_STILL_SEC, PhoneFixtures, PhoneScenario
from storeguard.types import Track

_FRAME = np.zeros((100, 100, 3), dtype=np.uint8)  # move_thresh ≈ 5.66 px
_PERSON = Track(track_id=1, box=(10.0, 10.0, 20.0, 40.0), conf=0.9)  # center (15, 25)


# ---------- idle ----------


def test_idle_fires_once_after_threshold() -> None:
    sc = IdleScenario("cam", idle_sec=2.0)
    assert sc.update(_FRAME, [_PERSON], 0.0) == []  # first sighting
    assert sc.update(_FRAME, [_PERSON], 1.0) == []  # still, 1s < 2s
    evs = sc.update(_FRAME, [_PERSON], 2.5)  # 2.5s >= 2s
    assert len(evs) == 1
    assert evs[0].kind == "idle" and evs[0].track_id == 1
    assert sc.update(_FRAME, [_PERSON], 3.0) == []  # already alerted — no repeat


def test_idle_resets_on_movement() -> None:
    sc = IdleScenario("cam", idle_sec=2.0)
    sc.update(_FRAME, [_PERSON], 0.0)
    sc.update(_FRAME, [_PERSON], 1.9)  # still, not yet
    moved = Track(track_id=1, box=(60.0, 60.0, 70.0, 90.0), conf=0.9)  # far away
    assert sc.update(_FRAME, [moved], 2.0) == []  # movement resets the timer
    assert sc.update(_FRAME, [moved], 3.9) == []  # 1.9s at the new spot
    assert len(sc.update(_FRAME, [moved], 4.1)) == 1  # 2.1s still → fires


# ---------- on phone ----------


def _detector_returning(boxes):
    return lambda _frame: list(boxes)


def test_phone_fires_once_after_threshold() -> None:
    # phone center (14, 15) sits inside the person box
    sc = PhoneScenario("cam", _detector_returning([(12.0, 12.0, 16.0, 18.0)]), phone_sec=2.0)
    assert sc.update(_FRAME, [_PERSON], 0.0) == []
    assert sc.update(_FRAME, [_PERSON], 1.0) == []
    evs = sc.update(_FRAME, [_PERSON], 2.0)
    assert len(evs) == 1 and evs[0].kind == "on_phone"
    assert sc.update(_FRAME, [_PERSON], 3.0) == []  # already alerted


def test_phone_resets_when_phone_disappears() -> None:
    state = {"on": True}
    sc = PhoneScenario(
        "cam",
        lambda _f: [(12.0, 12.0, 16.0, 18.0)] if state["on"] else [],
        phone_sec=2.0,
    )
    sc.update(_FRAME, [_PERSON], 0.0)
    state["on"] = False
    # Phone gone for longer than the grace period -> the timer resets.
    assert sc.update(_FRAME, [_PERSON], 1.0) == []
    assert sc.update(_FRAME, [_PERSON], 5.5) == []
    state["on"] = True
    sc.update(_FRAME, [_PERSON], 6.0)  # timer restarts at 6.0
    assert sc.update(_FRAME, [_PERSON], 7.9) == []
    assert len(sc.update(_FRAME, [_PERSON], 8.0)) == 1


def test_phone_survives_a_missed_detection() -> None:
    """One frame without a phone box (hand turned) must not restart the timer."""
    state = {"on": True}
    sc = PhoneScenario(
        "cam",
        lambda _f: [(12.0, 12.0, 16.0, 18.0)] if state["on"] else [],
        phone_sec=2.0,
    )
    sc.update(_FRAME, [_PERSON], 0.0)
    state["on"] = False
    assert sc.update(_FRAME, [_PERSON], 1.0) == []  # missed for 1 s (< grace)
    state["on"] = True
    assert len(sc.update(_FRAME, [_PERSON], 2.0)) == 1  # still counted from 0.0


def test_phone_streak_survives_the_person_dropping_out_of_detection() -> None:
    """Seen from above, the cashier is detected in a fraction of frames: gaps
    where nobody is found must not restart a 5-minute timer."""
    sc = PhoneScenario("cam", _detector_returning([(12.0, 12.0, 16.0, 18.0)]), phone_sec=60.0)
    assert sc.update(_FRAME, [_PERSON], 0.0) == []
    for t in (12.0, 25.0, 40.0, 52.0):  # 10-15 s gaps without a detection
        assert sc.update(_FRAME, [], t - 6.0) == []
        assert sc.update(_FRAME, [_PERSON], t) == []
        assert sc.holding_for(1, t) == t
    assert len(sc.update(_FRAME, [_PERSON], 61.0)) == 1


def test_phone_streak_ends_after_a_long_absence() -> None:
    sc = PhoneScenario("cam", _detector_returning([(12.0, 12.0, 16.0, 18.0)]), phone_sec=30.0)
    sc.update(_FRAME, [_PERSON], 0.0)
    assert sc.holding_for(1, 25.0) is None  # gone 25 s: nothing to show
    sc.update(_FRAME, [_PERSON], 25.0)  # back with a phone: a new streak from 25 s
    assert sc.update(_FRAME, [_PERSON], 40.0) == []
    assert sc.update(_FRAME, [_PERSON], 54.0) == []  # 29 s
    assert len(sc.update(_FRAME, [_PERSON], 55.0)) == 1  # 30 s


def test_phone_ignored_when_not_held() -> None:
    # phone center (85, 85) is outside the person box → never associated
    sc = PhoneScenario("cam", _detector_returning([(80.0, 80.0, 90.0, 90.0)]), phone_sec=1.0)
    sc.update(_FRAME, [_PERSON], 0.0)
    assert sc.update(_FRAME, [_PERSON], 5.0) == []


# ---------- things on the counter that look like a phone ----------

# CAM 11 (2026-12-25), 960 px: the card terminal on the counter, found as a
# "cell phone" in every frame (0.23-0.44); the cashier sitting next to it.
TERMINAL = (460.0, 180.0, 566.0, 220.0)
CASHIER = (140.0, 226.0, 426.0, 486.0)
REACHING = (140.0, 170.0, 600.0, 486.0)  # an arm over the counter


def test_the_card_terminal_is_learned_and_is_no_phone_in_a_hand() -> None:
    fx = PhoneFixtures()
    t = 0.0
    while t < FIXED_STILL_SEC + 5:
        jitter = (t % 3) - 1  # a box a pixel or two off each time
        fx.update([(TERMINAL[0] + jitter, TERMINAL[1], TERMINAL[2] + jitter, TERMINAL[3])], [CASHIER], t)
        t += 1
    # The cashier reaches over it: in his box, but it is the terminal.
    fx.update([TERMINAL], [REACHING], t)
    assert fx.fixed(TERMINAL)
    # A phone elsewhere (in his hands) still counts.
    assert not fx.fixed((250.0, 230.0, 280.0, 290.0))


def test_a_phone_held_still_for_minutes_stays_a_phone() -> None:
    """Held steady over the counter, watching a video: the same place every
    frame, but always in its holder's box (a 5-minute alert must come)."""
    fx = PhoneFixtures()
    phone = (250.0, 230.0, 280.0, 290.0)
    for t in range(0, 300):
        fx.update([phone], [CASHIER], float(t))
    assert not fx.fixed(phone)


def test_seen_far_from_everybody_for_a_minute_is_a_thing_on_the_counter() -> None:
    fx = PhoneFixtures()
    far = (800.0, 60.0, 840.0, 100.0)
    for t in range(0, 20, 3):  # 7 times within 20 s: a holder missed for a moment
        fx.update([far], [CASHIER], float(t))
    assert not fx.fixed(far)
    for t in range(20, 90, 10):
        fx.update([far], [CASHIER], float(t))
    assert fx.fixed(far)
