"""Faces: best shot per person, staff by face, the stop-list, incident faces.

The face models are replaced by fakes (no 261 MB download in tests); the
real YuNet + AuraFace were checked on the store's own clips by hand.
"""

from __future__ import annotations

import base64
import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from storeguard import faces as F
from storeguard.cloud import services
from storeguard.cloud import telegram as telegram_mod
from storeguard.cloud.app import create_cloud_app
from storeguard.dashboard.alerting import DashboardAlertSink
from storeguard.dashboard.context import StoreContext
from storeguard.reid import IdentityRegistry
from storeguard.types import Event


def _unit(seed: int) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=512).astype(np.float32)
    return v / np.linalg.norm(v)


ANVAR, THIEF, STRANGER = _unit(1), _unit(2), _unit(3)


def _face(width: float = 60.0, yaw: float = 0.0, score: float = 0.95) -> F.Face:
    """A face box at (20, 20) of ``width`` px; ``yaw`` moves the nose sideways."""
    x = y = 20.0
    w = width
    eye_l, eye_r = (x + 0.3 * w, y + 0.4 * w), (x + 0.7 * w, y + 0.4 * w)
    nose = (x + (0.5 + yaw) * w, y + 0.62 * w)
    lm = np.array([eye_l, eye_r, nose, (x + 0.35 * w, y + 0.8 * w), (x + 0.65 * w, y + 0.8 * w)], np.float32)
    return F.Face(box=(x, y, w, w), landmarks=lm, score=score)


class _Detector:
    def __init__(self) -> None:
        self.next: list[F.Face] = []

    def detect(self, image):
        return list(self.next)


class _Embedder:
    def __init__(self) -> None:
        self.vec = STRANGER

    def embed(self, aligned):
        assert aligned.shape == (112, 112, 3)
        return self.vec


class _Models:
    def __init__(self) -> None:
        self.detector = _Detector()
        self.embedder = _Embedder()


def _textured(h: int = 400, w: int = 300) -> np.ndarray:
    return np.random.default_rng(0).integers(0, 255, size=(h, w, 3), dtype=np.uint8)


FRAME = _textured()
BOX = (50.0, 20.0, 250.0, 390.0)  # a person, head at the top


def _watch(**kw):
    models = _Models()
    return F.FaceWatch(models, sync=True, **kw), models


# ---------------------------------------------------------------- quality


def test_a_frontal_big_face_scores_higher_than_a_turned_or_tiny_one() -> None:
    img = _textured(200, 200)
    frontal = F.face_quality(img, _face(80))
    turned = F.face_quality(img, _face(80, yaw=0.18))
    tiny = F.face_quality(img, _face(24))
    assert frontal > turned and frontal > tiny
    assert 0 <= tiny < frontal <= 1


def test_align_gives_the_112px_face_the_embedder_expects() -> None:
    assert F.align(_textured(200, 200), _face(80).landmarks).shape == (112, 112, 3)


# ---------------------------------------------------------------- per-store watch


def test_keeps_the_best_shot_and_ignores_worse_ones() -> None:
    watch, models = _watch()
    models.detector.next = [_face(40, yaw=0.15)]
    watch.offer("Касса", 7, FRAME, BOX, ts=1.0)
    first = watch.best(7)
    assert first is not None and first.camera == "Касса"
    models.detector.next = [_face(70)]
    watch.offer("Вход", 7, FRAME, BOX, ts=2.0)
    better = watch.best(7)
    assert better.quality > first.quality and better.camera == "Вход"
    models.detector.next = [_face(30, yaw=0.2)]
    watch.offer("Касса", 7, FRAME, BOX, ts=3.0)
    assert watch.best(7) is better
    assert better.jpeg.startswith(b"\xff\xd8") and better.embedding is not None


def test_offers_are_throttled_per_person() -> None:
    watch, models = _watch()
    calls = []
    models.detector.detect = lambda img: calls.append(1) or [_face(60)]
    watch.offer("Вход", 1, FRAME, BOX, ts=1.0)
    watch.offer("Вход", 1, FRAME, BOX, ts=1.2)  # too soon
    watch.offer("Вход", 2, FRAME, BOX, ts=1.2)  # someone else: fine
    assert len(calls) == 2


def test_tiny_faces_are_kept_as_a_photo_but_not_recognised() -> None:
    watch, models = _watch()
    models.detector.next = [_face(18 * 200 / 380)]  # under MIN_FACE_PX after the upscale: ignored
    watch.offer("Зал", 3, FRAME, BOX, ts=1.0)
    assert watch.best(3) is None


def test_an_employees_face_marks_them_staff() -> None:
    hits = []
    watch, models = _watch(on_staff=lambda gid, eid, name, ts: hits.append((gid, eid, name)))
    watch.load({"employees": [{"id": "emp-1", "name": "Анвар", "embeddings": [ANVAR.tolist()]}]})
    models.detector.next = [_face(60)]
    models.embedder.vec = ANVAR
    watch.offer("Касса", 5, FRAME, BOX, ts=1.0)
    assert hits == [(5, "emp-1", "Анвар")]


def test_a_stop_list_face_raises_one_hit_on_the_camera_that_saw_it() -> None:
    watch, models = _watch()
    watch.load({"stoplist": [{"id": "s1", "note": "кофе 12.12", "embedding": THIEF.tolist()}]})
    models.detector.next = [_face(60)]
    models.embedder.vec = THIEF
    watch.offer("Вход", 9, FRAME, BOX, ts=1.0)
    assert watch.take_hits("Касса") == []
    [hit] = watch.take_hits("Вход")
    assert (hit.gid, hit.entry_id, hit.note) == (9, "s1", "кофе 12.12") and hit.similarity > 0.99
    assert watch.take_hits("Вход") == []
    # A better shot of the same person later: no second alert within the hour.
    models.detector.next = [_face(90)]
    watch.offer("Вход", 9, FRAME, BOX, ts=10.0)
    assert watch.take_hits("Вход") == []


def test_a_stranger_or_an_employee_is_not_a_stop_list_hit() -> None:
    watch, models = _watch()
    watch.load({
        "stoplist": [{"id": "s1", "note": "", "embedding": THIEF.tolist()}],
        "employees": [{"id": "e", "name": "Анвар", "embeddings": [THIEF.tolist()]}],
    })
    models.detector.next = [_face(60)]
    models.embedder.vec = STRANGER
    watch.offer("Вход", 1, FRAME, BOX, ts=1.0)
    models.embedder.vec = THIEF  # matches both: an employee is never "a thief came in"
    watch.offer("Вход", 2, FRAME, BOX, ts=1.0)
    assert watch.take_hits("Вход") == []


def test_a_blurry_or_turned_face_is_never_taken_for_an_employee() -> None:
    # A stranger taken for staff would skip the exit check, and their theft
    # would be reported under the employee's name.
    hits = []
    watch, models = _watch(on_staff=lambda *a: hits.append(a))
    watch.load({"employees": [{"id": "emp-1", "name": "Анвар", "embeddings": [ANVAR.tolist()]}]})
    models.embedder.vec = ANVAR
    models.detector.next = [_face(30, yaw=0.22, score=0.7)]
    watch.offer("Касса", 5, FRAME, BOX, ts=1.0)
    assert watch.best(5).quality < F.MATCH_MIN_QUALITY and hits == []
    models.detector.next = [_face(70)]
    watch.offer("Касса", 5, FRAME, BOX, ts=2.0)
    assert [h[1] for h in hits] == ["emp-1"]


def test_an_incident_gets_a_better_face_found_after_it() -> None:
    watch, models = _watch()
    models.detector.next = [_face(30, yaw=0.2)]
    watch.offer("Зал", 4, FRAME, BOX, ts=1.0)
    got = []
    watch.watch(4, until_ts=60.0, callback=got.append)
    models.detector.next = [_face(80)]
    watch.offer("Вход", 4, FRAME, BOX, ts=20.0)
    assert len(got) == 1 and got[0].camera == "Вход"
    models.detector.next = [_face(95)]
    watch.offer("Вход", 4, FRAME, BOX, ts=90.0)  # too late
    assert len(got) == 1


def test_a_face_matched_to_an_employee_sticks_over_appearance() -> None:
    ctx = StoreContext(IdentityRegistry())
    ctx.activity.set_staff(3, "emp-1", "Анвар", 1.0)
    assert ctx.activity.label(3) == ("emp-1", "Анвар")


# ---------------------------------------------------------------- delivery


class _Port:
    def __init__(self) -> None:
        self.sent: list[tuple[str, dict]] = []

    def send_event(self, kind, **kw):
        self.sent.append((kind, kw))
        return {"id": "ev-1"}

    def upload_clip(self, *a):
        return {}


def test_the_alert_sink_sends_the_face_and_keeps_bytes_out_of_the_log(tmp_path) -> None:
    sink = DashboardAlertSink(tmp_path / "clips")
    port = _Port()
    ev = Event("pocket", "Зал", "Товар спрятан", 100.0, track_id=4, extra={
        "person_id": "4", "employee_id": "emp-1",
        "face_jpeg": b"\xff\xd8face", "face_embedding": ANVAR,
    })
    sent_ids = []
    sink.handle(ev, [], fps=10, camera_id="c1", port=port, on_sent=sent_ids.append)
    kind, kw = port.sent[0]
    assert kind == "pocket" and kw["employee_id"] == "emp-1"
    assert base64.b64decode(kw["face_jpeg_b64"]) == b"\xff\xd8face"
    assert len(kw["face_embedding"]) == 512
    assert sent_ids == ["ev-1"]
    record = json.loads((tmp_path / "events.jsonl").read_text(encoding="utf-8"))
    assert record["has_face"] is True and "face_jpeg" not in record["extra"]


# ---------------------------------------------------------------- cloud


@pytest.fixture(autouse=True)
def _telegram(monkeypatch):
    sent = {"detail": [], "photos": []}
    monkeypatch.setattr(
        telegram_mod, "send_detail",
        lambda *a, **k: sent["detail"].append((a, k)) or telegram_mod.SendResult(True, "video"),
    )
    monkeypatch.setattr(
        telegram_mod, "send_photo", lambda token, chat, jpeg, caption="", **k: sent["photos"].append((jpeg, caption)) or True
    )
    return sent


@pytest.fixture()
def app(tmp_path):
    services._edge_status.clear()
    return create_cloud_app(
        database_url=f"sqlite:///{tmp_path / 'cloud.db'}",
        secret_key="test-secret-key",
        create_tables=True,
        events_dir=str(tmp_path / "events"),
    )


@pytest.fixture()
def owner(app) -> TestClient:
    c = TestClient(app)
    res = c.post("/api/auth/signup", json={
        "email": "o@a.com", "password": "ownerpass1", "org_name": "Store A",
        "full_name": "Ильяс Ф.", "phone": "+7 900 000-00-01", "address": "Махачкала",
    })
    assert res.status_code == 201, res.text
    return c


def _agent(owner: TestClient, app) -> TestClient:
    token = owner.post("/api/agent-keys", json={"name": "pc"}).json()["token"]
    ag = TestClient(app)
    ag.headers.update({"Authorization": f"Bearer {token}"})
    return ag


def _jpeg(color: int = 128) -> bytes:
    ok, buf = cv2.imencode(".jpg", np.full((64, 64, 3), color, np.uint8))
    return buf.tobytes()


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def test_an_incident_with_a_face_goes_on_the_stop_list_and_to_the_cameras(app, owner) -> None:
    ag = _agent(owner, app)
    face = _jpeg()
    ev = ag.post("/api/agent/events", json={
        "kind": "pocket", "message": "Товар спрятан", "person_id": "4",
        "face_jpeg_b64": _b64(face), "face_embedding": THIEF.tolist(),
    }).json()
    inc = owner.get(f"/api/incidents/{ev['id']}").json()
    assert inc["has_face"] and inc["face_recognisable"]
    assert owner.get(f"/api/incidents/{ev['id']}/face.jpg").content == face

    res = owner.post("/api/stoplist", json={"event_id": ev["id"], "note": "кофе"})
    assert res.status_code == 201, res.text
    entry = res.json()
    assert entry["note"] == "кофе" and entry["source_num"] == inc["num"]
    assert owner.post("/api/stoplist", json={"event_id": ev["id"]}).status_code == 409
    assert owner.get(f"/api/stoplist/{entry['id']}/photo.jpg").content == face

    cfg = ag.get("/api/agent/config").json()["faces"]
    assert cfg["stoplist"][0]["id"] == entry["id"]
    assert np.allclose(cfg["stoplist"][0]["embedding"], THIEF, atol=1e-5)

    # Seen again: the sighting counts on the stop-list page.
    ag.post("/api/agent/events", json={
        "kind": "stoplist", "message": "Человек из стоп-листа: кофе", "stoplist_id": entry["id"],
        "face_jpeg_b64": _b64(_jpeg(90)),
    })
    [row] = owner.get("/api/stoplist").json()["items"]
    assert row["seen_count"] == 1 and row["last_seen"]

    assert owner.delete(f"/api/stoplist/{entry['id']}").json() == {"removed": True}
    assert ag.get("/api/agent/config").json()["faces"]["stoplist"] == []


def test_no_stop_list_without_a_recognisable_face(app, owner) -> None:
    ag = _agent(owner, app)
    plain = ag.post("/api/agent/events", json={"kind": "pocket"}).json()
    assert owner.post("/api/stoplist", json={"event_id": plain["id"]}).status_code == 400
    small = ag.post("/api/agent/events", json={"kind": "pocket", "face_jpeg_b64": _b64(_jpeg())}).json()
    res = owner.post("/api/stoplist", json={"event_id": small["id"]})
    assert res.status_code == 400 and "мелкое" in res.json()["detail"]


def test_a_better_face_later_replaces_the_incidents_face(app, owner) -> None:
    ag = _agent(owner, app)
    ev = ag.post("/api/agent/events", json={"kind": "pocket", "face_jpeg_b64": _b64(_jpeg(10))}).json()
    better = _jpeg(200)
    res = ag.post(f"/api/agent/events/{ev['id']}/face", json={
        "face_jpeg_b64": _b64(better), "face_embedding": THIEF.tolist()})
    assert res.status_code == 200
    assert owner.get(f"/api/incidents/{ev['id']}/face.jpg").content == better
    assert ag.post(f"/api/agent/events/{ev['id']}/face", json={"face_jpeg_b64": _b64(b"not a jpeg")}).status_code == 400
    assert ag.post("/api/agent/events/nope/face", json={"face_jpeg_b64": _b64(better)}).status_code == 404


def test_telegram_gets_the_face_after_the_clip(app, owner, _telegram) -> None:
    db_factory = app.state.session_factory
    with db_factory() as db:
        from storeguard.cloud.models import TelegramConfig, Tenant

        tenant = db.query(Tenant).one()
        db.add(TelegramConfig(tenant_id=tenant.id, enabled=True, bot_token="1:x", chat_id="-100", format="text"))
        db.commit()
        ev = services.record_event(db, tenant.id, kind="pocket", message="Товар спрятан",
                                   face_jpeg=_jpeg(), face_embedding=THIEF.tolist())
        ev_id = ev.id
    services.deliver_incident(db_factory, ev_id, "")
    assert len(_telegram["detail"]) == 1
    [(photo, caption)] = _telegram["photos"]
    assert photo.startswith(b"\xff\xd8") and caption.startswith("Лицо")


def test_employee_face_from_a_photo_and_from_an_incident(app, owner, monkeypatch) -> None:
    emp = owner.post("/api/employees", json={"name": "Анвар", "position": "Кассир"}).json()

    class _FakeModels:
        def from_photo(self, data):
            if data == b"blurry":
                return (ANVAR, _jpeg(50), 0.2)
            return (ANVAR, _jpeg(50), 0.8) if data == b"photo-with-face" else None

    monkeypatch.setattr(F, "enabled", lambda: True)
    monkeypatch.setattr(F, "get_models", lambda *a, **k: _FakeModels())
    up = owner.post(f"/api/employees/{emp['id']}/faces", files={"photo": ("a.jpg", b"photo-with-face", "image/jpeg")})
    assert up.status_code == 201, up.text
    bad = owner.post(f"/api/employees/{emp['id']}/faces", files={"photo": ("b.jpg", b"no face", "image/jpeg")})
    assert bad.status_code == 400 and "лицо" in bad.json()["detail"]
    blurry = owner.post(f"/api/employees/{emp['id']}/faces", files={"photo": ("c.jpg", b"blurry", "image/jpeg")})
    assert blurry.status_code == 400 and "нечёткое" in blurry.json()["detail"]

    ag = _agent(owner, app)
    ev = ag.post("/api/agent/events", json={
        "kind": "pocket", "face_jpeg_b64": _b64(_jpeg()), "face_embedding": STRANGER.tolist()}).json()
    res = owner.post(f"/api/employees/{emp['id']}/faces/from-incident", json={"event_id": ev["id"]})
    assert res.status_code == 201

    faces = owner.get(f"/api/employees/{emp['id']}/faces").json()["items"]
    assert len(faces) == 2
    assert owner.get("/api/employees").json()["items"][0]["faces"] == 2
    cfg = ag.get("/api/agent/config").json()["faces"]["employees"]
    assert cfg[0]["id"] == emp["id"] and len(cfg[0]["embeddings"]) == 2
    assert owner.delete(f"/api/employees/{emp['id']}/faces/{faces[0]['id']}").json() == {"removed": True}
    assert len(owner.get(f"/api/employees/{emp['id']}/faces").json()["items"]) == 1


def test_uploading_a_face_without_the_models_says_so(app, owner, monkeypatch) -> None:
    emp = owner.post("/api/employees", json={"name": "Анвар"}).json()
    monkeypatch.setattr(F, "enabled", lambda: True)
    monkeypatch.setattr(F, "get_models", lambda *a, **k: None)
    monkeypatch.setattr(F, "models_state", lambda: "loading")
    res = owner.post(f"/api/employees/{emp['id']}/faces", files={"photo": ("a.jpg", b"x", "image/jpeg")})
    assert res.status_code == 503 and "загружаются" in res.json()["detail"]


def test_the_incident_says_whether_its_person_is_on_the_stop_list(app, owner) -> None:
    ag = _agent(owner, app)
    ev = ag.post("/api/agent/events", json={
        "kind": "pocket", "face_jpeg_b64": _b64(_jpeg()), "face_embedding": THIEF.tolist()}).json()
    assert owner.get(f"/api/incidents/{ev['id']}").json()["added_to_stoplist"] is None
    entry = owner.post("/api/stoplist", json={"event_id": ev["id"], "note": "кофе"}).json()
    assert owner.get(f"/api/incidents/{ev['id']}").json()["added_to_stoplist"] == entry["id"]
    seen = ag.post("/api/agent/events", json={"kind": "stoplist", "stoplist_id": entry["id"]}).json()
    inc = owner.get(f"/api/incidents/{seen['id']}").json()
    assert inc["stoplist_note"] == "кофе" and inc["category"] == "theft"


def test_only_a_clear_face_is_sent_as_recognisable() -> None:
    from storeguard.config import DetectorCfg
    from storeguard.dashboard.pipeline import DetectionSession

    session = DetectionSession("cam1", "rtsp://cam.local/1", "Зал", DetectorCfg(), loop=False)

    class _Faces:
        shot = None

        def best(self, gid):
            return self.shot

        def watch(self, *a):
            pass

    session.context.faces = _Faces()
    for quality, recognisable in ((0.2, False), (0.6, True)):
        _Faces.shot = F.FaceShot(jpeg=b"\xff\xd8x", quality=quality, width=40.0, camera="Зал", ts=1.0, embedding=THIEF)
        ev = Event("pocket", "Зал", "", 1.0, track_id=3)
        session._add_person(ev)
        assert ev.extra["face_jpeg"] == b"\xff\xd8x"
        assert ("face_embedding" in ev.extra) is recognisable


def test_the_employee_avatar_is_their_face_photo(app, owner, monkeypatch) -> None:
    emp = owner.post("/api/employees", json={"name": "Анвар"}).json()
    assert owner.get("/api/employees").json()["items"][0]["has_photo"] is False
    assert owner.get(f"/api/employees/{emp['id']}/photo.jpg").status_code == 404

    face = _jpeg(77)

    class _FakeModels:
        def from_photo(self, data):
            return ANVAR, face, 0.8

    monkeypatch.setattr(F, "enabled", lambda: True)
    monkeypatch.setattr(F, "get_models", lambda *a, **k: _FakeModels())
    owner.post(f"/api/employees/{emp['id']}/faces", files={"photo": ("a.jpg", b"x", "image/jpeg")})
    assert owner.get("/api/employees").json()["items"][0]["has_photo"] is True
    assert owner.get(f"/api/employees/{emp['id']}/photo.jpg").content == face


def test_faces_from_theft_incidents_show_up_by_themselves_one_card_per_person(app, owner, monkeypatch) -> None:
    ag = _agent(owner, app)
    emp = owner.post("/api/employees", json={"name": "Анвар"}).json()

    class _FakeModels:
        def from_photo(self, data):
            return ANVAR, _jpeg(50), 0.8

    monkeypatch.setattr(F, "enabled", lambda: True)
    monkeypatch.setattr(F, "get_models", lambda *a, **k: _FakeModels())
    owner.post(f"/api/employees/{emp['id']}/faces", files={"photo": ("a.jpg", b"x", "image/jpeg")})

    def incident(kind, vec=None, **kw):
        body = {"kind": kind, "face_jpeg_b64": _b64(_jpeg()), **kw}
        if vec is not None:
            body["face_embedding"] = vec.tolist()
        return ag.post("/api/agent/events", json=body).json()["id"]

    thief_1 = incident("pocket", THIEF)
    stranger = incident("exit_no_pay", STRANGER)
    blurry = incident("exit_no_pay")  # a photo, too unclear to know the person again
    thief_2 = incident("exit_no_pay", THIEF)  # the same person again
    incident("on_phone", STRANGER)  # about staff, not theft
    incident("staff_conceal", STRANGER, employee_id=emp["id"])  # a known employee
    incident("pocket", ANVAR)  # an employee's face, not recognised at the time
    false_alarm = incident("pocket", _unit(9))
    owner.patch(f"/api/incidents/{false_alarm}", json={"status": "false"})
    ag.post("/api/agent/events", json={"kind": "pocket"})  # no face at all

    seen = owner.get("/api/faces/seen").json()
    assert seen["total"] == 3
    thief, blur, other = seen["items"]  # newest first
    assert thief["count"] == 2 and thief["photo_event_id"] == thief_2 and thief["event_id"] == thief_2
    assert [i["id"] for i in thief["incidents"]] == [thief_2, thief_1]
    assert blur["count"] == 1 and blur["photo_event_id"] == blurry and blur["event_id"] is None
    assert other["count"] == 1 and other["event_id"] == stranger

    # On the stop-list now: the card leaves «Замеченные лица».
    assert owner.post("/api/stoplist", json={"event_id": thief["event_id"]}).status_code == 201
    assert [p["photo_event_id"] for p in owner.get("/api/faces/seen").json()["items"]] == [blurry, stranger]


# ---------------------------------------------------------------- real faces only


def _pose(nose: tuple[float, float], score: float = 0.9) -> np.ndarray:
    """17 COCO keypoints: head points around ``nose`` (frame pixels), rest unsure."""
    kp = np.zeros((17, 3), np.float32)
    x, y = nose
    kp[:5] = [(x, y, score), (x - 6, y - 6, score), (x + 6, y - 6, score),
              (x - 12, y - 3, score), (x + 12, y - 3, score)]
    return kp


# The fake face sits at (20, 20)+60 px of the head crop, which starts at
# (30, 1) of FRAME for BOX: its centre is about (80, 51) of the frame.
FACE_CENTRE = (80.0, 51.0)


def test_a_face_on_the_persons_head_counts() -> None:
    watch, models = _watch()
    models.detector.next = [_face(60)]
    watch.offer("Вход", 1, FRAME, BOX, ts=1.0, keypoints=_pose(FACE_CENTRE))
    assert watch.best(1) is not None


def test_a_face_away_from_the_head_is_not_theirs() -> None:
    """A video on a phone in their hands, or a fist: the face detector is as
    sure of those as of a real face (overhead register cameras, 2026-12-25)."""
    watch, models = _watch()
    models.detector.next = [_face(60)]
    watch.offer("Касса", 2, FRAME, BOX, ts=1.0, keypoints=_pose((200.0, 300.0)))
    assert watch.best(2) is None
    # The pose model saw no head at all: no face either.
    watch.offer("Касса", 3, FRAME, BOX, ts=1.0, keypoints=_pose(FACE_CENTRE, score=0.1))
    assert watch.best(3) is None


def test_a_face_on_a_phone_is_a_video() -> None:
    watch, models = _watch()
    models.detector.next = [_face(60)]
    phone = (60.0, 30.0, 100.0, 75.0)  # around the face
    # Even when the pose model puts the head there (the person in the video).
    watch.offer("Касса", 4, FRAME, BOX, ts=1.0, keypoints=_pose(FACE_CENTRE), phones=[phone])
    assert watch.best(4) is None
    watch.offer("Касса", 5, FRAME, BOX, ts=1.0, phones=[(200.0, 200.0, 240.0, 260.0)])  # elsewhere
    assert watch.best(5) is not None


# ---------------------------------------------------------------- faces learned from the cameras


def _near(base: np.ndarray, seed: int, amount: float) -> np.ndarray:
    v = base + amount * _unit(seed)
    return (v / np.linalg.norm(v)).astype(np.float32)


def test_a_sure_clear_face_of_an_employee_becomes_one_more_reference() -> None:
    """One photo from the owner; the cameras add their angles. A face from
    another angle, unlike the photo but still surely theirs, is kept."""
    watch, models = _watch()
    watch.load({"employees": [{"id": "emp-1", "name": "Анвар", "embeddings": [ANVAR.tolist()]}]})
    angle = _near(ANVAR, 50, 0.9)  # ~0.74 like the photo: theirs, a new angle
    assert F.LEARN_FACE_SIM <= float(angle @ ANVAR) < F.LEARN_FACE_DISTINCT
    models.detector.next = [_face(90)]
    models.embedder.vec = angle
    watch.offer("Касса", 5, FRAME, BOX, ts=1.0)
    assert len(watch.export_learned()["emp-1"]) == 1
    # Next time that angle comes, it matches the learned face, not only the photo.
    hard = _near(angle, 51, 0.35)
    assert watch._staff.match(hard)[2] > float(hard @ ANVAR)
    # A config refresh (every minute) keeps what was learned.
    watch.load({"employees": [{"id": "emp-1", "name": "Анвар", "embeddings": [ANVAR.tolist()]}]})
    assert len(watch._staff.bank) == 2


def test_a_doubtful_or_blurry_match_is_not_learned() -> None:
    watch, models = _watch()
    watch.load({"employees": [{"id": "emp-1", "name": "Анвар", "embeddings": [ANVAR.tolist()]}]})
    models.embedder.vec = _near(ANVAR, 52, 1.7)  # matches (>=0.42) but not surely
    assert F.STAFF_FACE_THRESHOLD <= float(models.embedder.vec @ ANVAR) < F.LEARN_FACE_SIM
    models.detector.next = [_face(90)]
    watch.offer("Касса", 6, FRAME, BOX, ts=1.0)
    models.embedder.vec = _near(ANVAR, 50, 0.9)
    models.detector.next = [_face(30, yaw=0.2)]  # small and turned: poor quality
    watch.offer("Касса", 7, FRAME, BOX, ts=1.0)
    assert watch.export_learned() == {}


def test_learned_faces_survive_a_restart() -> None:
    watch, models = _watch()
    cfg = {"employees": [{"id": "emp-1", "name": "Анвар", "embeddings": [ANVAR.tolist()]}]}
    watch.load(cfg)
    models.detector.next = [_face(90)]
    models.embedder.vec = _near(ANVAR, 50, 0.9)
    watch.offer("Касса", 5, FRAME, BOX, ts=1.0)
    saved = watch.export_learned()
    again, _ = _watch()
    again.import_learned(saved)
    again.load(cfg)
    assert len(again._staff.bank) == 2


# ------------------------------------------- every clear shot, camera faces

def _staff_watch(**kw):
    watch, models = _watch(**kw)
    watch.load({"employees": [{"id": "emp-1", "name": "Анвар", "embeddings": [ANVAR.tolist()]}]})
    return watch, models


def _not_their_best(watch, models, gid: int, vecs, t0: float = 10.0) -> float:
    """A good first shot (a stranger's vector), then clear but worse shots
    with ``vecs``, 2 s apart. Returns the last ts."""
    models.detector.next = [_face(60, yaw=0.05)]  # 0.72: below GOOD_ENOUGH, offers every 0.5 s
    models.embedder.vec = STRANGER
    watch.offer("Зал", gid, FRAME, BOX, ts=t0)
    models.detector.next = [_face(40, yaw=0.15)]  # 0.38: clear, not a new best
    ts = t0
    for v in vecs:
        ts += F.EXTRA_CHECK_EVERY_SEC
        models.embedder.vec = v
        watch.offer("Зал", gid, FRAME, BOX, ts=ts)
    return ts


def test_an_employee_is_named_by_clear_shots_that_are_not_their_best() -> None:
    """2026-12-25: only each person's best-looking shot was compared, and from
    a ceiling camera that is often not the one that shows who it is: 2 of 11
    employees were ever named. Other clear shots count, four agreeing."""
    hits = []
    watch, models = _staff_watch(on_staff=lambda gid, eid, name, ts: hits.append((gid, eid)))
    ts = _not_their_best(watch, models, 5, [ANVAR, STRANGER, ANVAR, ANVAR])
    assert hits == []  # three of theirs: not yet
    models.embedder.vec = ANVAR
    watch.offer("Зал", 5, FRAME, BOX, ts=ts + F.EXTRA_CHECK_EVERY_SEC)
    assert hits == [(5, "emp-1")]


def test_a_customers_occasional_lookalike_shot_never_names_them() -> None:
    hits = []
    watch, models = _staff_watch(on_staff=lambda gid, eid, name, ts: hits.append((gid, eid)))
    # Three lookalike shots in every twenty, for a long visit.
    vecs = [ANVAR if i % 7 == 0 else STRANGER for i in range(140)]
    _not_their_best(watch, models, 9, vecs)
    assert hits == []
    assert max(sum(v is ANVAR for v in vecs[i:i + 20]) for i in range(len(vecs) - 19)) == 3


def test_extra_shots_are_checked_at_most_every_two_seconds_and_only_with_employees() -> None:
    watch, models = _watch()  # nobody to compare with
    calls = []
    embed = models.embedder.embed
    models.embedder.embed = lambda img: calls.append(1) or embed(img)
    _not_their_best(watch, models, 3, [ANVAR] * 5)
    assert len(calls) == 1  # the best shot only
    watch.load({"employees": [{"id": "emp-1", "name": "Анвар", "embeddings": [ANVAR.tolist()]}]})
    calls.clear()
    models.detector.next = [_face(45, yaw=0.1)]
    for i in range(10):  # every 0.5 s for 5 s
        watch.offer("Зал", 3, FRAME, BOX, ts=100.0 + 0.5 * i)
    assert len(calls) == 3  # at 100, 102, 104


def test_a_new_face_card_carries_their_camera_face_and_accepting_it_teaches_the_cameras(app, owner) -> None:
    """The owner's photo vs the ceiling cameras: 0.14 alike (2026-12-25). Their
    face as the cameras see it, from the «Новые лица» card, matches far better."""
    ctx = StoreContext(IdentityRegistry())
    ctx.faces = F.FaceWatch(_Models(), sync=True)
    ctx.faces.models.detector.next = [_face(80)]
    ctx.faces.models.embedder.vec = ANVAR
    ctx.faces.offer("Касса", 7, FRAME, BOX, ts=1.0)
    face = ctx._candidate_face(7)
    assert face["face_embedding"] == pytest.approx(ANVAR.tolist(), abs=1e-5)
    assert ctx._candidate_face(8) == {}  # no face seen: the card goes without
    ctx.faces.models.detector.next = [_face(25, yaw=0.3)]  # small and turned
    ctx.faces.offer("Касса", 9, FRAME, BOX, ts=1.0)
    assert ctx.faces.best(9) is not None and ctx._candidate_face(9) == {}

    ag = _agent(owner, app)
    res = ag.post("/api/agent/candidates", json={
        "person_id": "run-7", "zone": "Долго в магазине (20+ мин)", "embedding": STRANGER.tolist(),
        "crop_jpeg_b64": _b64(_jpeg()), **face})
    assert res.status_code in (200, 201), res.text
    emp = owner.post("/api/employees", json={"name": "Анвар", "position": "Кассир"}).json()
    [card] = owner.get("/api/employees/candidates").json()["items"]
    owner.post(f"/api/employees/candidates/{card['id']}/accept", json={"employee_id": emp["id"]})
    assert len(owner.get(f"/api/employees/{emp['id']}/faces").json()["items"]) == 1
    [cfg] = ag.get("/api/agent/config").json()["faces"]["employees"]
    assert cfg["id"] == emp["id"] and cfg["embeddings"][0] == pytest.approx(ANVAR.tolist(), abs=1e-5)
    # A card without a face is accepted as before (the look only).
    ag.post("/api/agent/candidates", json={"person_id": "run-8", "zone": "Склад", "embedding": STRANGER.tolist()})
    [card] = owner.get("/api/employees/candidates").json()["items"]
    assert owner.post(f"/api/employees/candidates/{card['id']}/accept",
                      json={"employee_id": emp["id"]}).status_code == 200
    assert len(owner.get(f"/api/employees/{emp['id']}/faces").json()["items"]) == 1


def test_extra_shots_wait_while_the_face_worker_is_behind() -> None:
    watch, models = _staff_watch()
    calls = []
    embed = models.embedder.embed
    models.embedder.embed = lambda img: calls.append(1) or embed(img)
    for _ in range(F.EXTRA_MAX_BACKLOG):
        watch._queue.put_nowait(None)  # offers waiting
    _not_their_best(watch, models, 4, [ANVAR] * 3)
    assert len(calls) == 1  # the best shot only


def test_a_learned_face_does_not_teach_the_next_one() -> None:
    """Each face like the one learned before it, the last no longer like the
    owner's photo: 2026-12-25, four of one employee's five were 0.34-0.44."""
    watch, models = _staff_watch()
    first = _near(ANVAR, 50, 0.9)
    second = _near(first, 53, 1.1)  # like the first, not enough like the photo
    assert float(second @ first) >= F.LEARN_FACE_SIM > float(second @ ANVAR)
    models.detector.next = [_face(90)]
    for gid, v in ((5, first), (6, second)):
        models.embedder.vec = v
        watch.offer("Касса", gid, FRAME, BOX, ts=1.0)
    assert len(watch.export_learned()["emp-1"]) == 1
    # Chains saved by an older version go away as soon as the photos load.
    again, _ = _watch()
    again.import_learned({"emp-1": [first.tolist(), second.tolist()]})
    again.load({"employees": [{"id": "emp-1", "name": "Анвар", "embeddings": [ANVAR.tolist()]}]})
    assert len(again.export_learned()["emp-1"]) == 1
