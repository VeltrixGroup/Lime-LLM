"""Staff recognition, visitor funnel / employee time, and staff-only phone & idle."""

from __future__ import annotations

import json
import queue
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

import storeguard.dashboard.pipeline as pipeline
from storeguard.cloud.app import create_cloud_app
from storeguard.cloud.direct import DirectCloud
from storeguard.config import DetectorCfg
from storeguard.dashboard.context import StoreContext
from storeguard.dashboard.pipeline import DetectionSession
from storeguard.geometry import Zone
from storeguard.reid import IdentityRegistry
from storeguard.staff import (
    CANDIDATE_AFTER_SEC,
    CASHIER_STAY_SEC,
    LEARNED_TTL_SEC,
    LEFT_AFTER_SEC,
    LONG_STAY_SEC,
    Observation,
    StaffGallery,
    StoreActivity,
    zone_kind,
)
from storeguard.types import Track


def _unit(seed: int, d: int = 16) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=d).astype(np.float32)
    return v / np.linalg.norm(v)


def test_zone_kinds() -> None:
    assert zone_kind("Склад") == "staff" and zone_kind("staff-back") == "staff"
    assert zone_kind("checkout-1") == "checkout" and zone_kind("Касса 2") == "checkout"
    assert zone_kind("shelf A") == "shelf" and zone_kind("exit") is None


def test_gallery_matches_only_close_appearance() -> None:
    g = StaffGallery()
    amina = _unit(1)
    g.load([{"id": "e1", "name": "Амина К.", "embeddings": [amina.tolist()]}])
    assert g.match(amina)[:2] == ("e1", "Амина К.")
    assert g.match(_unit(2)) is None
    assert g.match(None) is None
    assert g.match(_unit(1, d=8)) is None  # other feature type -> no match


def test_visitor_funnel_and_dwell_deltas() -> None:
    act = StoreActivity(StaffGallery())
    t0 = time.time()
    for i, zones in enumerate([[], [], [], [], ["shelf-1"], ["checkout-1"]]):
        act.observe([Observation(gid=5, zones=zones, paid=(i == 5))], t0 + i)
    act.observe([], t0 + 5 + LEFT_AFTER_SEC + 1)  # visit closes
    out = act.flush()
    totals: dict[str, float] = {}
    for row in out["visitors"]:
        for k, v in row.items():
            if k != "hour":
                totals[k] = totals.get(k, 0) + v
    assert totals == {"entered": 1, "shelves": 1, "checkout": 1, "paid": 1, "dwell_sum": 5.0, "dwell_count": 1}
    assert act.flush() == {"visitors": [], "employees": []}  # deltas are reset
    assert [f["kind"] for f in act.take_feed()] == ["enter", "leave"]


def _entered(act: StoreActivity) -> float:
    return sum(row.get("entered", 0) for row in act.flush()["visitors"])


def _seen(act, gid, t0, secs, pos, feat, cam="cam1", others=()):
    for i in range(secs):
        act.observe([Observation(gid=gid, camera=cam, pos=pos, feature=feat), *others], t0 + i)


def test_lost_track_with_new_id_continues_the_visit() -> None:
    act = StoreActivity(StaffGallery())
    t0 = time.time()
    look = _unit(7)
    _seen(act, 1, t0, 6, (0.40, 0.70), look)            # person 1 enters
    _seen(act, 2, t0 + 8, 6, (0.45, 0.72), look)        # lost 2 s, back as id 2
    act.observe([], t0 + 14 + LEFT_AFTER_SEC + 1)       # everyone leaves
    kinds = [f["kind"] for f in act.take_feed()]
    assert kinds == ["enter", "leave"]                  # one visit, not two
    assert act.label(1) == (None, "")  # old id merged away


def test_two_people_are_not_merged() -> None:
    t0 = time.time()
    # Visible at the same time -> two people, even if they look alike.
    act = StoreActivity(StaffGallery())
    look = _unit(7)
    for i in range(6):
        act.observe([
            Observation(gid=1, camera="cam1", pos=(0.4, 0.7), feature=look),
            Observation(gid=2, camera="cam1", pos=(0.45, 0.7), feature=look),
        ], t0 + i)
    assert _entered(act) == 2
    # Far from where the lost one was -> a different person.
    act = StoreActivity(StaffGallery())
    _seen(act, 1, t0, 6, (0.1, 0.7), look)
    _seen(act, 2, t0 + 8, 6, (0.9, 0.7), look)
    assert _entered(act) == 2
    # Same spot but clearly different look -> a different person.
    act = StoreActivity(StaffGallery())
    _seen(act, 1, t0, 6, (0.4, 0.7), _unit(7))
    _seen(act, 2, t0 + 8, 6, (0.4, 0.7), _unit(8))
    assert _entered(act) == 2
    # Too long gone -> a new visit.
    act = StoreActivity(StaffGallery())
    _seen(act, 1, t0, 6, (0.4, 0.7), look)
    _seen(act, 2, t0 + 60, 6, (0.4, 0.7), look)
    assert _entered(act) == 2


def test_staff_are_not_visitors_and_get_time_split() -> None:
    g = StaffGallery()
    feat = _unit(3)
    g.load([{"id": "e7", "name": "Руслан М.", "embeddings": [feat.tolist()]}])
    act = StoreActivity(g)
    t0 = time.time()
    for i in range(20):  # named at 10 s, when the second look agrees
        act.observe([Observation(gid=1, feature=feat, phone=14 <= i < 18)], t0 + i)
        assert (act.label(1)[0] == "e7") == (i >= 10)
    assert act.label(1) == ("e7", "Руслан М.")
    out = act.flush()
    assert sum(r.get("entered", 0) for r in out["visitors"]) == 0
    (emp,) = out["employees"]
    assert emp["employee_id"] == "e7" and emp["on_shift_s"] == 10.0 and emp["phone_s"] == 4.0
    assert emp["status"] == "В зале"


def test_unknown_person_in_staff_zone_becomes_candidate() -> None:
    act = StoreActivity(StaffGallery())
    feat = _unit(4)
    t0 = time.time()
    steps = int(CANDIDATE_AFTER_SEC) + 2
    for i in range(steps):
        act.observe([Observation(gid=9, zones=["Склад"], feature=feat,
                                 crop_jpeg=b"jpg" if i == 0 else None, area=100)], t0 + i)
    (cand,) = act.take_candidates()
    # tagged with this run, so a restart's new person "9" is never the old one
    assert cand["person_id"] == f"{act.run_id}-9" and cand["zone"] == "Склад" and cand["crop"] == b"jpg"
    assert act.take_candidates() == []  # once per visit


def test_recognised_by_face_stays_recognised_when_the_id_comes_back() -> None:
    """Out of sight past LEFT_AFTER_SEC closes the visit; the same person id
    coming back is still the employee (the face is not matched again)."""
    act = StoreActivity(StaffGallery())
    t0 = 1_000_000.0
    act.observe([Observation(gid=5)], t0)
    act.set_staff(5, "e1", "Эзерханова А.", t0)
    act.observe([Observation(gid=5)], t0 + 1)
    act.observe([Observation(gid=6)], t0 + LEFT_AFTER_SEC + 10)  # someone else; 5's visit closes
    assert act.label(5) == (None, "")
    for i in range(5):
        act.observe([Observation(gid=5)], t0 + LEFT_AFTER_SEC + 20 + i)
    assert act.label(5) == ("e1", "Эзерханова А.")
    days = {e["employee_id"]: e for e in act.flush()["employees"]}
    assert days["e1"]["on_shift_s"] > 0


def test_a_face_match_teaches_the_gallery_her_clothes_for_the_day() -> None:
    """Overhead cameras rarely see a face: once one matched, the same look on
    another person id (new camera, after a break) is recognised as her."""
    act = StoreActivity(StaffGallery())
    look = _unit(11)
    t0 = 1_000_000.0
    act.observe([Observation(gid=1, feature=look)], t0)
    act.set_staff(1, "e1", "Эзерханова А.", t0)
    act.observe([Observation(gid=1, feature=look)], t0 + 1)
    assert len(act.gallery) == 1
    for i in range(12):  # another camera, another id, same clothes
        act.observe([Observation(gid=2, feature=look, camera="CAM 08")], t0 + 100 + i)
    assert act.label(2) == ("e1", "Эзерханова А.")
    for i in range(12):  # somebody else
        act.observe([Observation(gid=3, feature=_unit(12))], t0 + 100 + i)
    assert act.label(3) == (None, "")
    # Tomorrow she wears something else: yesterday's look no longer counts.
    for i in range(12):
        act.observe([Observation(gid=4, feature=look)], t0 + LEARNED_TTL_SEC + 100 + i)
    assert act.label(4) == (None, "")


def test_the_cashier_found_without_a_zone_is_offered_as_a_new_face() -> None:
    act = StoreActivity(StaffGallery())
    feat = _unit(13)
    t0 = 1_000_000.0
    for i in range(int(CASHIER_STAY_SEC + CANDIDATE_AFTER_SEC) + 3):
        act.observe([Observation(gid=7, pos=(0.5, 0.95), auto_cashier=True, feature=feat,
                                 crop_jpeg=b"jpg" if i == 0 else None, area=100)], t0 + i)
    assert act.is_cashier(7)
    (cand,) = act.take_candidates()
    assert cand["zone"].startswith("Место кассира") and cand["crop"] == b"jpg"


# ---------- pipeline: phone / idle only for recognised staff ----------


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


class _StillTracker:
    """Two people standing still; both "hold a phone"."""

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
        return [(15.0, 30.0, 20.0, 35.0), (65.0, 30.0, 70.0, 35.0)]


def test_session_raises_phone_event_for_staff_only(monkeypatch) -> None:
    monkeypatch.setattr(pipeline, "VideoStream", _Stream)
    monkeypatch.setattr(pipeline, "PersonTracker", _StillTracker)
    ctx = StoreContext(IdentityRegistry())
    ctx.apply_config({"rules": {"phone_min": 0.0005, "idle_min": 100}})  # ~0.03 s phone limit
    # Person 1 is the employee. Blank frames give everyone the same
    # appearance, so pin the staff label to global id 1 directly.
    monkeypatch.setattr(ctx.activity, "label", lambda gid: ("e1", "Амина К.") if gid == 1 else (None, ""))
    monkeypatch.setattr(ctx.activity, "is_staff", lambda gid: gid == 1)

    q: queue.Queue = queue.Queue()
    s = DetectionSession("cam1", "rtsp://x/1", "Касса 1", DetectorCfg(), loop=False,
                         alert_queue=q, camera_id="cam-1", context=ctx)
    s.meta_viewers = 1
    s.start()
    ev, frames, fps, cam_id, port, _on_sent = q.get(timeout=5)
    s.stop()
    assert ev.kind == "on_phone" and ev.extra["employee_id"] == "e1"
    assert ev.message.startswith("В телефоне") and cam_id == "cam-1"
    raw, meta, _ = s.peek_meta(0)
    assert raw and meta["counts"] == {"all": 2, "staff": 1, "visitors": 1}
    labels = sorted(p["label"] for p in meta["people"])
    assert labels[0].startswith("Амина К. · телефон") and labels[1].startswith("Посетитель #")
    assert any(f["title"] == "Амина К. взял телефон" for f in ctx.feed_since(0))


# ---------- DirectCloud: one-port mode writes straight to the DB ----------


@pytest.fixture()
def cloud(tmp_path):
    app = create_cloud_app(
        database_url=f"sqlite:///{tmp_path / 'c.db'}", secret_key="k", create_tables=True,
        events_dir=str(tmp_path / "ev"),
    )
    c = TestClient(app)
    tenant = c.post("/api/auth/signup", json={"email": "o@a.com", "password": "ownerpass1", "org_name": "S"}).json()["tenant"]["id"]
    return app, c, tenant


def test_direct_port_events_stats_candidates(cloud, tmp_path) -> None:
    app, owner, tenant = cloud
    cam = owner.post("/api/cameras", json={"name": "Вход", "source": "rtsp://a/1",
                                           "zones": [{"name": "Склад", "points": [[0, 0], [1, 0], [1, 1]]}]}).json()["id"]
    port = app.state.direct_port(tenant)
    cfg = port.get_config()
    assert cfg["cameras"][0]["zones"][0]["name"] == "Склад" and cfg["rules"]["phone_min"] == 5.0
    created = port.send_event("exit_no_pay", message="Попытка выноса товара", camera_id=cam,
                              person_id="3", ts="2026-11-10T10:00:00+00:00")
    clip = tmp_path / "c.mp4"
    clip.write_bytes(b"x")
    port.upload_clip(created["id"], clip)
    port.push_stats({"visitors": [{"hour": "2026-11-10T10:00:00+00:00", "entered": 3}],
                     "cameras": [{"camera_id": cam, "online": True}]})
    port.push_candidate({"person_id": "9", "zone": "Склад", "embedding": [0.25] * 16, "crop_jpeg_b64": None})
    assert owner.get("/api/employees/candidates").json()["items"][0]["zone"] == "Склад"
    inc = owner.get("/api/incidents?range=custom&date_from=2026-11-01&date_to=2026-11-30").json()["items"][0]
    assert inc["camera_name"] == "Вход" and inc["has_clip"]


def test_embedded_dashboard_uses_logged_in_store(cloud, tmp_path, monkeypatch) -> None:
    """Cameras started from the cabinet run for that store, no agent key."""
    from storeguard.dashboard.app import create_app as create_dashboard

    app, owner, tenant = cloud
    started = {}

    class _FakeSession:
        def __init__(self, **kw):
            self.id, self.context, self.camera_id, self.filename = kw["session_id"], kw["context"], kw["camera_id"], kw["filename"]
            started.setdefault("sessions", []).append(self)

        def start(self): pass
        def signal_stop(self): pass
        def stop(self): pass

    monkeypatch.setattr("storeguard.dashboard.app.DetectionSession", _FakeSession)
    live = create_dashboard(upload_dir=tmp_path / "u", data_dir=tmp_path / "d",
                            port_factory=lambda tid: DirectCloud(app.state.session_factory, tid, "http://x"))
    combined = create_cloud_app(database_url=str(app.state.engine.url), secret_key="k", live_app=live)
    c = TestClient(combined)
    assert c.post("/api/auth/login", json={"email": "o@a.com", "password": "ownerpass1"}).status_code == 200
    c.post("/api/cameras", json={"name": "Касса", "source": "rtsp://a/2"})
    res = c.post("/live/api/session/cloud", json={})
    assert res.status_code == 200, res.text
    (s,) = started["sessions"]
    assert s.filename == "Касса" and s.context.tenant_id == tenant
    s.context.stop()


def test_the_store_remembers_what_it_learned_across_a_restart(tmp_path, monkeypatch) -> None:
    """A deploy or a crash restarts the service: the cashier spot and the
    looks learned today are saved per store and read back."""
    monkeypatch.setenv("STOREGUARD_LEARNED_DIR", str(tmp_path))
    ctx = StoreContext(IdentityRegistry(), tenant_id="store-1")
    t = time.time()
    with ctx.activity._lock:
        spot = ctx.activity._learn_spot("192.168.1.2", (0.3, 0.8), t)
        spot.used_s, spot.visits = 4000.0, 3
    ctx.gallery.learn("e1", "Эзерханова А.", _unit(31), t)
    ctx.save_learned()
    assert (tmp_path / "store-1.json").is_file()

    again = StoreContext(IdentityRegistry(), tenant_id="store-1")
    [kept] = again.activity._cashier_spots["192.168.1.2"]
    assert kept.confirmed and (kept.x, kept.y) == (0.3, 0.8)
    assert again.gallery.match(_unit(31), t + 60)[0] == "e1"
    # Another store, or a context without one, starts empty.
    assert StoreContext(IdentityRegistry(), tenant_id="store-2").activity._cashier_spots == {}
    assert StoreContext(IdentityRegistry()).activity._cashier_spots == {}


def test_someone_in_the_store_for_long_is_offered_as_a_new_face() -> None:
    """An employee sweeping outside: no zone, no face on that camera. Twenty
    minutes in the store: offered in «Новые лица»; still not labelled staff."""
    act = StoreActivity(StaffGallery())
    t0 = 1_000_000.0
    feat = _unit(41)
    for i in range(0, int(LONG_STAY_SEC) - 200, 5):
        act.observe([Observation(gid=3, feature=feat)], t0 + i)
    assert not act.wants_crop(3) and act.take_candidates() == []
    for i in range(int(LONG_STAY_SEC) - 200, int(LONG_STAY_SEC) + 60, 5):
        act.observe([Observation(gid=3, feature=feat, area=100,
                                 crop_jpeg=b"jpg" if act.wants_crop(3) else None)], t0 + i)
    (cand,) = act.take_candidates()
    assert cand["zone"].startswith("Долго в магазине") and cand["crop"] == b"jpg"
    assert act.label(3) == (None, "")
    # Her id changes later in the day: she is not offered again.
    for i in range(0, int(LONG_STAY_SEC) + 60, 5):
        act.observe([Observation(gid=13, feature=feat, area=100, crop_jpeg=b"jpg")], t0 + 5000 + i)
    assert act.take_candidates() == []
    # A customer in and out in 10 minutes: nothing.
    for i in range(0, 600, 5):
        act.observe([Observation(gid=4, feature=_unit(42))], t0 + i)
    assert act.take_candidates() == []



def test_staying_long_makes_staff_and_the_look_is_known_again(tmp_path, monkeypatch) -> None:
    """Twenty minutes in the store: «Сотрудник?», taken out of the visitors.
    The same clothes later (a new id, or after a restart) at once."""
    act = StoreActivity(StaffGallery())
    t0 = 1_000_000.0
    look = _unit(61)
    for i in range(0, int(LONG_STAY_SEC) - 30, 5):
        act.observe([Observation(gid=4, feature=look)], t0 + i)
    assert not act.is_likely_staff(4)
    assert act.flush()["visitors"]  # counted as a visitor so far
    for i in range(int(LONG_STAY_SEC) - 30, int(LONG_STAY_SEC) + 30, 5):
        act.observe([Observation(gid=4, feature=look)], t0 + i)
    assert act.is_likely_staff(4) and act.label(4) == (None, "")
    entered = sum(r.get("entered", 0) for r in act.flush()["visitors"])
    assert entered == -1  # the visitor counted before is taken back
    # Later, a new id in the same clothes: «Сотрудник?» after two looks.
    act.observe([Observation(gid=80, feature=look)], t0 + 3000)
    act.observe([Observation(gid=80, feature=look)], t0 + 3010)
    assert act.is_likely_staff(80)
    # After a restart too.
    fresh = StoreActivity(StaffGallery())
    fresh.import_learned(json.loads(json.dumps(act.export_learned())), t0 + 4000)
    fresh.observe([Observation(gid=1, feature=look)], t0 + 4000)
    fresh.observe([Observation(gid=1, feature=look)], t0 + 4010)
    assert fresh.is_likely_staff(1)
    # Somebody else, ten minutes: a customer.
    for i in range(0, 600, 5):
        act.observe([Observation(gid=5, feature=-look)], t0 + 5000 + i)
    assert not act.is_likely_staff(5)


def test_still_objects_the_detector_learned_survive_a_restart(tmp_path, monkeypatch) -> None:
    """A sock stand looks like legs to the pose model; the detector learns it
    in 20 s, but it was a «Посетитель» again for those 20 s after every restart."""
    from storeguard.detector import PersonTracker

    monkeypatch.setenv("STOREGUARD_LEARNED_DIR", str(tmp_path))
    tracker = PersonTracker.__new__(PersonTracker)
    tracker._static_boxes = [(12.0, (1240.0, 980.0, 1370.0, 1340.0))]
    ctx = StoreContext(IdentityRegistry(), tenant_id="store-1")
    ctx.remember_static("CAM 03", tracker.export_static(2688, 1520))
    ctx.save_learned()

    again = StoreContext(IdentityRegistry(), tenant_id="store-1")
    fresh = PersonTracker.__new__(PersonTracker)
    fresh._static_boxes = []
    fresh.import_static(again.static_for("CAM 03"), 1344, 760)  # the sub stream this time
    [(_, box)] = fresh._static_boxes
    assert box == pytest.approx((620.0, 490.0, 685.0, 670.0), abs=0.5)
    assert again.static_for("CAM 04") == []


def _alike(base: np.ndarray, sim: float, seed: int) -> np.ndarray:
    """A look exactly ``sim`` like ``base``."""
    other = _unit(seed)
    other = other - float(other @ base) * base
    other /= np.linalg.norm(other)
    return (sim * base + np.sqrt(1 - sim * sim) * other).astype(np.float32)


def test_one_picture_never_shows_one_employee_twice() -> None:
    """CAM 02, 2026-12-25 15:43: three people in dark clothes were all
    «Джаватханова Х.». Only the one whose face matched is."""
    act = StoreActivity(StaffGallery())
    dark = _unit(71)
    people = [Observation(gid=g, feature=_alike(dark, 0.97, 80 + g), camera="CAM 02") for g in (1, 2, 3)]
    t0 = 1_000_000.0
    act.observe(people, t0)
    act.set_staff(2, "e1", "Джаватханова Х.", t0)
    for i in range(1, 120):
        act.observe(people, t0 + i)
        assert [act.label(g)[0] for g in (1, 2, 3)].count("e1") == 1
    assert act.label(2) == ("e1", "Джаватханова Х.")
    assert act.label(1) == act.label(3) == (None, "")


def test_the_latest_face_wins_a_name_two_people_hold() -> None:
    """A face taken for hers put her name on a customer; then her own face
    matches next to them: the name moves, and the customer is a visitor."""
    unnamed = []
    act = StoreActivity(StaffGallery())
    act.on_unnamed = unnamed.append
    both = [Observation(gid=1, feature=_unit(72)), Observation(gid=2, feature=_unit(73))]
    t0 = 1_000_000.0
    act.observe(both, t0)
    act.set_staff(1, "e1", "Джаватханова Х.", t0)
    for i in range(1, 30):
        act.observe(both, t0 + i)
    act.set_staff(2, "e1", "Джаватханова Х.", t0 + 30)
    for i in range(30, 40):
        act.observe(both, t0 + i)
    assert act.label(1) == (None, "") and act.label(2) == ("e1", "Джаватханова Х.")
    assert unnamed == [1]  # FaceWatch looks at them again (the stop-list too)
    assert sum(r.get("entered", 0) for r in act.flush()["visitors"]) == 1  # the customer counts again


def test_an_employee_on_two_cameras_works_one_minute_a_minute() -> None:
    """2026-12-25: 327 minutes on shift in 222."""
    act = StoreActivity(StaffGallery())
    t0 = 1_000_000.0
    for g, cam in ((1, "CAM 02"), (2, "CAM 05")):
        act.observe([Observation(gid=g, camera=cam)], t0)
        act.set_staff(g, "e1", "Джаватханова Х.", t0)
    for i in range(1, 61):
        act.observe([Observation(gid=1, camera="CAM 02")], t0 + i)
        act.observe([Observation(gid=2, camera="CAM 05")], t0 + i + 0.4)
    [day] = act.flush()["employees"]
    assert 59 <= day["on_shift_s"] <= 61


def test_a_customer_in_similar_clothes_is_never_the_employee() -> None:
    """Measured on the store's cameras: strangers in one picture are up to
    ~0.8 alike. A 15-minute visit, checked every 10 s, never names them."""
    act = StoreActivity(StaffGallery())
    hers, t0 = _unit(74), 1_000_000.0
    act.observe([Observation(gid=1, feature=hers)], t0)
    act.set_staff(1, "e1", "Джаватханова Х.", t0)
    act.observe([Observation(gid=1, feature=hers)], t0 + 1)
    for i in range(0, 900, 5):
        act.observe([Observation(gid=2, feature=_alike(hers, 0.76, 75), camera="CAM 05")], t0 + 100 + i)
        assert act.label(2) == (None, "")
    # One lookalike moment (half hidden, turned away) is not enough either.
    act.observe([Observation(gid=3, feature=_alike(hers, 0.9, 76), camera="CAM 05")], t0 + 2000)
    for i in range(1, 60):
        act.observe([Observation(gid=3, feature=_alike(hers, 0.5, 83), camera="CAM 05")], t0 + 2000 + i)
        assert act.label(3) == (None, "")


def test_her_clothes_are_learned_only_right_after_her_face() -> None:
    """Her id went to somebody else 5 minutes later: their clothes are not hers."""
    act = StoreActivity(StaffGallery())
    hers, other, t0 = _unit(77), _unit(78), 1_000_000.0
    act.observe([Observation(gid=1, feature=hers)], t0)
    act.set_staff(1, "e1", "Джаватханова Х.", t0)
    for i in range(1, 60):
        act.observe([Observation(gid=1, feature=hers)], t0 + i)
    for i in range(300, 600):
        act.observe([Observation(gid=1, feature=other)], t0 + i)
    assert act.gallery.match(hers, t0 + 600)[0] == "e1"
    assert act.gallery.match(other, t0 + 600) is None


def test_a_customer_where_the_employee_just_was_does_not_take_her_name() -> None:
    act = StoreActivity(StaffGallery())
    hers, t0 = _unit(79), 1_000_000.0
    for i in range(5):
        act.observe([Observation(gid=1, feature=hers, camera="CAM 02", pos=(0.5, 0.5))], t0 + i)
    act.set_staff(1, "e1", "Джаватханова Х.", t0 + 4)
    act.observe([Observation(gid=1, feature=hers, camera="CAM 02", pos=(0.5, 0.5))], t0 + 5)
    customer, again = _alike(hers, 0.55, 80), _alike(hers, 0.7, 81)
    for i in range(8, 14):
        act.observe([Observation(gid=2, feature=customer, camera="CAM 02", pos=(0.5, 0.5))], t0 + i)
    assert act.label(2) == (None, "")
    # She herself, her track lost for a moment, keeps it.
    for i in range(14, 20):
        act.observe([Observation(gid=3, feature=again, camera="CAM 02", pos=(0.52, 0.5))], t0 + i)
    assert act.label(3) == ("e1", "Джаватханова Х.")


def test_clothes_saved_by_the_old_rule_are_not_read() -> None:
    """The store's file has other people's clothes under her name: a deploy
    must not need anyone to delete it."""
    look, now = _unit(82), 1_000_000.0
    old = {"looks": {"e1": {"name": "Джаватханова Х.", "looks": [[now, look.tolist()]]}},
           "staff_looks": [[now, look.tolist()]],
           "spots": {"CAM 11": [{"x": 0.3, "y": 0.8, "used_s": 4000, "visits": 3, "last": now}]}}
    act = StoreActivity(StaffGallery())
    act.import_learned(old, now + 60)
    for i in range(0, 60, 5):
        act.observe([Observation(gid=1, feature=look)], now + 60 + i)
    assert act.label(1) == (None, "") and not act.is_likely_staff(1)
    assert act._cashier_spots["CAM 11"][0].confirmed  # the cashier's place stays known
