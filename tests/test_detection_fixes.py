"""Regression tests for the detection bugs found in the review."""

from __future__ import annotations

import time

import numpy as np

import storeguard.dashboard.pipeline as pipeline
import storeguard.stream as stream
from storeguard.config import DetectorCfg
from storeguard.dashboard.payment import PaymentStatusTracker
from storeguard.dashboard.pipeline import DetectionSession
from storeguard.geometry import Zone
from storeguard.reid import IdentityRegistry
from storeguard.scenarios.exit_no_pay import ExitNoPayScenario
from storeguard.types import Event, Track

_FRAME = np.zeros((400, 600, 3), dtype=np.uint8)
_SHELF = Zone("shelf-1", [(0.0, 0.0), (0.3, 0.0), (0.3, 0.3), (0.0, 0.3)])
_CHECKOUT = Zone("checkout Касса 1", [(0.4, 0.4), (0.7, 0.4), (0.7, 0.7), (0.4, 0.7)])
_EXIT = Zone("exit", [(0.8, 0.8), (1.0, 0.8), (1.0, 1.0), (0.8, 1.0)])
SHELF, CHECKOUT, EXIT, NOWHERE = (90.0, 60.0), (330.0, 220.0), (540.0, 360.0), (300.0, 350.0)


def _track(tid: int, foot) -> Track:
    x, y = foot
    return Track(track_id=tid, box=(x - 15.0, y - 40.0, x + 15.0, y), conf=0.9)


# ---- time out of view doesn't count as dwell ---------------------------------


def test_time_out_of_view_does_not_make_someone_paid() -> None:
    """2 s at the shelf, 30 s hidden, one frame at the checkout, then the exit."""
    sc = ExitNoPayScenario("cam", [_SHELF, _CHECKOUT, _EXIT], shelf_dwell_sec=1.5)
    pay = PaymentStatusTracker([_SHELF, _CHECKOUT, _EXIT])
    events = []
    for i in range(5):  # 2 s at the shelf
        ts = i * 0.5
        sc.update(_FRAME, [_track(1, SHELF)], ts)
        pay.update(_FRAME, [_track(1, SHELF)], ts)
    status = pay.update(_FRAME, [_track(1, CHECKOUT)], 32.0)  # reappears 30 s later
    events += sc.update(_FRAME, [_track(1, CHECKOUT)], 32.0)
    assert status[1] == "not paid"
    events += sc.update(_FRAME, [_track(1, EXIT)], 32.5)
    assert [e.kind for e in events] == ["exit_no_pay"]


def test_zone_names_in_any_case() -> None:
    upper = Zone("Checkout 2", _CHECKOUT.points_norm if hasattr(_CHECKOUT, "points_norm") else
                 [(0.4, 0.4), (0.7, 0.4), (0.7, 0.7), (0.4, 0.7)])
    pay = PaymentStatusTracker([upper], checkout_dwell_sec=1.0)
    for i in range(6):
        status = pay.update(_FRAME, [_track(1, CHECKOUT)], i * 0.5)
    assert status[1] == "paid"


# ---- shelves on one camera, exit on another ----------------------------------


def test_exit_camera_knows_about_shelf_time_on_another_camera() -> None:
    reg = IdentityRegistry()
    reg.observe(7, None, 0.0)
    shelf_cam = ExitNoPayScenario("A", [_SHELF], add_shelf_dwell=reg.add_shelf_dwell,
                                  is_paid=reg.is_paid)
    door_cam = ExitNoPayScenario("B", [_EXIT], add_shelf_dwell=reg.add_shelf_dwell,
                                 is_paid=reg.is_paid)
    for i in range(6):  # 2.5 s at the shelves, seen only by camera A
        shelf_cam.update(_FRAME, [_track(7, SHELF)], i * 0.5)
    events = door_cam.update(_FRAME, [_track(7, NOWHERE)], 10.0)
    events += door_cam.update(_FRAME, [_track(7, EXIT)], 10.5)
    assert [e.kind for e in events] == ["exit_no_pay"]
    assert events[0].extra["shelf_dwell_sec"] >= 2.4


def test_checkout_is_claimed_once_per_person() -> None:
    reg = IdentityRegistry()
    reg.observe(3, None, 0.0)
    assert reg.claim_checkout(3) is True
    assert reg.claim_checkout(3) is False
    assert reg.claim_checkout(99) is False  # unknown person: nothing to report


# ---- the camera loop ----------------------------------------------------------


class _Stream:
    def __init__(self, source, *a, **k) -> None:
        pass

    is_file = property(lambda self: False)
    fps = property(lambda self: 25.0)
    problem = ""

    def read(self):
        time.sleep(0.01)
        return _FRAME.copy()

    def release(self) -> None:
        pass


class _Tracker:
    def __init__(self, cfg) -> None:
        pass

    def reset(self) -> None:
        pass

    def update(self, frame):
        return [_track(1, SHELF)]


class _FlakyPhone:
    """The phone pass fails a few times (a GPU hiccup), then works again."""

    calls = 0

    def __init__(self, camera, detect) -> None:
        pass

    def update(self, frame, tracks, ts):
        _FlakyPhone.calls += 1
        if _FlakyPhone.calls <= 3:
            raise RuntimeError("CUDA out of memory")
        return []

    def holding_for(self, gid, ts):
        return None


def test_an_error_after_detection_does_not_stop_the_camera(monkeypatch) -> None:
    monkeypatch.setattr(pipeline, "VideoStream", _Stream)
    monkeypatch.setattr(pipeline, "PersonTracker", _Tracker)
    monkeypatch.setattr(pipeline, "PhoneScenario", _FlakyPhone)
    _FlakyPhone.calls = 0
    session = DetectionSession("cam1", "rtsp://cam.local/1", "Aisle", DetectorCfg(), loop=False)
    session._tracker = None
    # the tracker double has no detect_phones: give the session one
    monkeypatch.setattr(_Tracker, "detect_phones", lambda self, frame: [], raising=False)
    monkeypatch.setattr(session.context.activity, "is_staff", lambda gid: True)
    monkeypatch.setattr(session.context.activity, "label", lambda gid: ("emp-1", "Анна"))
    monkeypatch.setattr(pipeline, "_TRANSIENT_ERRORS", pipeline._TRANSIENT_ERRORS)
    monkeypatch.setattr(DetectionSession, "_check_offline", lambda *a: None)
    monkeypatch.setattr(DetectionSession, "_dispatch_events", lambda *a: None)
    errors = []
    session.start()
    try:
        for _ in range(100):
            errors.append(session.stats.error)
            if _FlakyPhone.calls > 10:
                break
            time.sleep(0.05)
        assert session.is_alive(), "one bad frame must not end the camera"
        assert _FlakyPhone.calls > 10
        assert any(e and "CUDA out of memory" in e for e in errors)
        assert session.stats.error is None  # cleared once frames work again
    finally:
        session.stop()


def test_employees_skip_the_exit_rule_but_hiding_goods_is_checked_for_everyone() -> None:
    # Restocking and walking out of the door is an employee's job; hiding
    # goods in a pocket is theft whoever does it.
    session = DetectionSession("cam1", "rtsp://cam.local/1", "Aisle", DetectorCfg(),
                               loop=False, zones=[_SHELF, _EXIT])

    class _Ids:
        def update(self, frame, tracks, ts):
            return tracks

    seen: dict[str, list[int]] = {}

    class _Recorder:
        def __init__(self, kind):
            self.kind = kind

        def update(self, frame, tracks, ts):
            seen[self.kind] = [t.track_id for t in tracks]
            return []

    session._identities = _Ids()
    session._exit_scenario = _Recorder("exit_no_pay")
    session._action_scenarios = [_Recorder("pocket"), _Recorder("take_cash")]
    session._analyse = lambda *a: []
    session.context.activity.is_staff = lambda gid: gid == 1  # person 1 works here
    session._analyse_frame(_FRAME, [_track(1, SHELF), _track(2, SHELF)], 1.0)
    assert seen == {"exit_no_pay": [2], "pocket": [1, 2], "take_cash": [1, 2]}


def test_an_employee_hiding_goods_is_its_own_incident_with_their_name() -> None:
    session = DetectionSession("cam1", "rtsp://cam.local/1", "Aisle", DetectorCfg(),
                               loop=False, zones=[_SHELF, _EXIT])

    class _Ids:
        def update(self, frame, tracks, ts):
            return tracks

    class _Pocket:
        kind = "pocket"

        def update(self, frame, tracks, ts):
            return [Event("pocket", "Aisle", "", ts, track_id=t.track_id) for t in tracks]

    class _NoExit:
        def update(self, frame, tracks, ts):
            return []

    session._identities = _Ids()
    session._exit_scenario = _NoExit()
    session._action_scenarios = [_Pocket()]
    session._analyse = lambda *a: []
    activity = session.context.activity
    activity.set_staff(1, "emp-1", "Анвар", 0.0)  # person 1 is Анвар
    _, _, events, _ = session._analyse_frame(_FRAME, [_track(1, SHELF), _track(2, SHELF)], 1.0)
    assert {ev.track_id: ev.kind for ev in events} == {1: "staff_conceal", 2: "pocket"}

    session._add_person(events[0])
    assert events[0].extra["employee_id"] == "emp-1"


# ---- the frame reader survives a decoder error --------------------------------


def test_a_decoder_error_reconnects_instead_of_killing_the_reader(monkeypatch) -> None:
    class _Cap:
        released = 0

        def isOpened(self):  # noqa: N802
            return True

        def read(self):
            raise RuntimeError("cv2.error: hardware frame transfer failed")

        def set(self, *a):
            return True

        def get(self, *a):
            return 25.0

        def release(self):
            _Cap.released += 1

    monkeypatch.setattr(stream, "_open_ffmpeg", lambda source, hw=True: _Cap())
    vs = stream.VideoStream("rtsp://cam.local/1", latest_only=True, reconnect_sec=0.05)
    try:
        time.sleep(0.4)
        assert vs._grabber.is_alive()
        assert _Cap.released >= 2  # dropped and reopened, again and again
        assert vs.problem == "stream_lost"
        assert vs.read(timeout=0.05) is None
    finally:
        vs.release()
