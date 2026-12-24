"""Pose keypoints → shelf behaviour windows → LSTM / XGBoost, and the pose fine-tune.

Keypoints are synthetic (a stick figure whose wrist follows a script), so the
features, the rule, the scenario, training and switching run for real
without a camera or a pose model.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

import storeguard.behavior as bh
import storeguard.behavior_data as bd
import storeguard.detector as detector
from storeguard.config import ActionCfg, DetectorCfg
from storeguard.geometry import Zone
from storeguard.types import Track

W, H = 640, 480
FRAME = np.zeros((H, W, 3), np.uint8)
# A shelf on the left third of the picture.
SHELF = [Zone("shelf-1", [(0.0, 0.0), (0.33, 0.0), (0.33, 1.0), (0.0, 1.0)])]
BOX = (250.0, 100.0, 350.0, 400.0)  # a person standing just right of the shelf


def person(wrist: tuple[float, float], box=BOX, scale: float = 1.0) -> np.ndarray:
    """17 keypoints of a standing person; the right wrist at ``wrist``."""
    x1, y1, x2, y2 = box
    cx, h = (x1 + x2) / 2, y2 - y1
    pts = np.zeros((17, 3), np.float32)
    pts[:, 2] = 0.9
    pts[:, 0], pts[:, 1] = cx, y1 + 0.1 * h  # head points
    pts[bh.L_SH] = (cx + 0.15 * h, y1 + 0.22 * h, 0.9)
    pts[bh.R_SH] = (cx - 0.15 * h, y1 + 0.22 * h, 0.9)
    pts[bh.L_HIP] = (cx + 0.1 * h, y1 + 0.55 * h, 0.9)
    pts[bh.R_HIP] = (cx - 0.1 * h, y1 + 0.55 * h, 0.9)
    pts[7] = (cx + 0.2 * h, y1 + 0.4 * h, 0.9)
    pts[8] = (cx - 0.2 * h, y1 + 0.4 * h, 0.9)
    pts[bh.L_WR] = (cx + 0.2 * h, y1 + 0.75 * h, 0.9)  # left hand hangs at the side
    pts[bh.R_WR] = (*wrist, 0.9)
    pts[13:, 0], pts[13:, 1] = cx, y1 + 0.8 * h
    return pts


SIDE = (BOX[0] - 25, 330.0)  # right hand hanging outside the body, below the hips
SHELF_HAND = (90.0, 200.0)  # reaching into the shelf
POCKET = (290.0, 270.0)  # at the waist, inside the body's outline


def script(*steps: tuple[tuple[float, float], float], fps: float = 10.0):
    """``(wrist, seconds)`` steps → per-frame wrist positions."""
    out = []
    for wrist, sec in steps:
        out += [wrist] * round(sec * fps)
    return out


def windows_of(wrists, fps: float = 10.0) -> np.ndarray:
    feats = np.stack([bh.frame_features(person(w), BOX, SHELF, (W, H)) for w in wrists])
    ts = np.arange(len(wrists)) / fps
    win, _ = bh.resample(ts, feats, ts[-1])
    return win[None]


# ---------------------------------------------------------------- features


def test_features_mark_the_wrist_in_the_shelf_on_the_body_and_at_the_pockets() -> None:
    at_shelf = bh.frame_features(person(SHELF_HAND), BOX, SHELF, (W, H))
    assert at_shelf[bh._SHELF + 1] == 1 and at_shelf[bh._POCKET + 1] == 0
    at_pocket = bh.frame_features(person(POCKET), BOX, SHELF, (W, H))
    assert at_pocket[bh._SHELF + 1] == 0 and at_pocket[bh._POCKET + 1] == 1
    phone = bh.frame_features(person((300.0, 190.0)), BOX, SHELF, (W, H))  # at the chest
    assert phone[bh._TORSO + 1] == 1 and phone[bh._POCKET + 1] == 0
    hanging = bh.frame_features(person(SIDE), BOX, SHELF, (W, H))
    assert hanging[bh._POCKET + 1] == 0 and hanging[bh._TORSO + 1] == 0


def test_features_are_the_same_near_and_far_from_the_camera() -> None:
    far = bh.frame_features(person(POCKET), BOX, [], (W, H))
    big = tuple(v * 2 for v in BOX)
    near = bh.frame_features(person((POCKET[0] * 2, POCKET[1] * 2), box=big), big, [], (W * 2, H * 2))
    assert np.allclose(far, near, atol=1e-5)


def test_unseen_keypoints_count_as_not_there() -> None:
    pts = person(SHELF_HAND)
    pts[bh.R_WR, 2] = 0.05
    f = bh.frame_features(pts, BOX, SHELF, (W, H))
    assert f[bh._SHELF + 1] == 0 and f[bh._DIST + 1] == 1.0 and f[bh.R_WR * 2] == 0


def test_a_window_is_always_45_steps_over_4_5_seconds_whatever_the_frame_rate() -> None:
    for fps in (5.0, 12.0, 25.0):
        ts = np.arange(0, 10, 1 / fps)
        feats = np.arange(len(ts), dtype=np.float32)[:, None].repeat(bh.N_FEATURES, 1)
        win, real = bh.resample(ts, feats, ts[-1])
        assert win.shape == (bh.WINDOW, bh.N_FEATURES)
        assert abs(real - fps * bh.WINDOW_SEC) <= 1
        assert win[-1, 0] == len(ts) - 1  # ends at the newest frame


# ---------------------------------------------------------------- the rule


def test_rule_scores_a_hand_from_the_shelf_dipping_into_the_pocket() -> None:
    w = windows_of(script((SIDE, 1.0), (SHELF_HAND, 1.0), (POCKET, 1.0), (SIDE, 1.5)))
    assert bh.RuleScorer().predict(w)[0] >= bh.RuleScorer.exam_threshold


def test_rule_ignores_goods_carried_at_the_waist_and_hands_that_never_touched_a_shelf() -> None:
    rule = bh.RuleScorer()
    carrying = windows_of(script((SIDE, 0.5), (SHELF_HAND, 1.0), (POCKET, 3.0)))  # still there at the end
    never_shelf = windows_of(script((SIDE, 1.5), (POCKET, 1.0), (SIDE, 2.0)))
    too_long = windows_of(script((SHELF_HAND, 0.4), (POCKET, 3.6), (SIDE, 0.5)))
    assert rule.predict(carrying)[0] == 0
    assert rule.predict(never_shelf)[0] == 0
    assert rule.predict(too_long)[0] == 0


# ---------------------------------------------------------------- the live scenario


class _Sink:
    def __init__(self) -> None:
        self.items: list[tuple[np.ndarray, dict]] = []

    def add(self, window, meta) -> None:
        self.items.append((window, meta))


class _Model:
    kind, threshold = "lstm", 0.5

    def __init__(self, score: float) -> None:
        self.score, self.calls = score, 0

    def predict(self, windows):
        self.calls += 1
        return np.full(len(windows), self.score, np.float32)


def _run(scenario, wrists, fps=10.0, track_id=7, keypoints=True):
    events = []
    for i, w in enumerate(wrists):
        t = Track(track_id, BOX, 0.9, keypoints=person(w) if keypoints else None)
        events += scenario.update(FRAME, [t], 1000.0 + i / fps)
    return events


def test_the_rule_raises_no_alarm_but_the_windows_are_kept_for_training() -> None:
    sink = _Sink()
    sc = bh.ShelfBehaviorScenario("Cam", SHELF, camera_id="cam-1", model=bh.RuleScorer(), log=sink)
    events = _run(sc, script((SIDE, 1.0), (SHELF_HAND, 1.0), (POCKET, 1.0), (SIDE, 2.0)))
    assert events == []
    assert sink.items, "windows of a person at the shelf are logged"
    window, meta = sink.items[-1]
    assert window.shape == (bh.WINDOW, bh.N_FEATURES)
    assert meta["camera_id"] == "cam-1" and meta["gid"] == 7 and meta["model"] == "rule"
    assert max(m["score"] for _, m in sink.items) >= bh.RuleScorer.exam_threshold


def test_a_trained_model_alarms_once_per_person_and_cooldown() -> None:
    sink = _Sink()
    sc = bh.ShelfBehaviorScenario("Cam", SHELF, model=_Model(0.9), log=sink)
    events = _run(sc, script((SHELF_HAND, 1.0), (POCKET, 4.0)))
    assert len(events) == 1
    ev = events[0]
    assert ev.kind == "pocket" and ev.track_id == 7 and ev.score == pytest.approx(0.9)
    assert ev.extra["behavior_model"] == "lstm"
    assert any(m["ts"] == ev.ts for _, m in sink.items), "the alarm's own window is logged"


def test_only_people_who_reached_into_a_shelf_are_scored() -> None:
    model = _Model(0.9)
    sc = bh.ShelfBehaviorScenario("Cam", SHELF, model=model)
    assert _run(sc, script((SIDE, 3.0), (POCKET, 3.0))) == []
    assert model.calls == 0
    assert _run(bh.ShelfBehaviorScenario("Cam", [], model=model), script((SHELF_HAND, 5.0))) == []
    assert _run(bh.ShelfBehaviorScenario("Cam", SHELF, model=model), script((SHELF_HAND, 5.0)),
                keypoints=False) == []
    assert model.calls == 0


def test_window_log_writes_chunks_and_reads_them_back(tmp_path: Path) -> None:
    log = bh.WindowLog(tmp_path, chunk=3)
    for i in range(7):
        log.add(np.full((bh.WINDOW, bh.N_FEATURES), i, np.float32), {"gid": i, "ts": float(i), "score": 0.1})
    log.flush()
    x, meta = bh.read_live(tmp_path)
    assert x.shape == (7, bh.WINDOW, bh.N_FEATURES)
    assert sorted(m["gid"] for m in meta) == list(range(7))


# ---------------------------------------------------------------- the detector carries keypoints


class _PoseEngine:
    """Detections ``[x1, y1, x2, y2, score, cls]`` + 51 keypoint columns."""

    def __init__(self) -> None:
        self.rows: np.ndarray = np.zeros((0, 57), np.float32)

    def detect(self, frame, classes, conf):
        return self.rows


def test_each_track_gets_the_keypoints_of_its_own_detection(monkeypatch) -> None:
    fake = _PoseEngine()
    monkeypatch.setattr(detector, "_get_engine", lambda *a, **k: fake)
    monkeypatch.setattr(detector, "pick_device", lambda pref: "cpu")
    monkeypatch.setattr(detector, "_log_device_once", lambda *a: None)
    tr = detector.PersonTracker(DetectorCfg(min_hits=1, new_track_conf=0.5))
    assert tr.has_pose
    a_box, b_box = (40.0, 60.0, 140.0, 360.0), (400.0, 80.0, 500.0, 380.0)
    a_kp, b_kp = person((60, 200), box=a_box), person((480, 250), box=b_box)
    tracks = []
    for i in range(4):
        shift = 3.0 * i
        rows = [[*(v + shift for v in b_box), 0.9, 0, *(b_kp + [shift, shift, 0]).ravel()],
                [*(v + shift for v in a_box), 0.8, 0, *(a_kp + [shift, shift, 0]).ravel()]]
        fake.rows = np.asarray(rows, np.float32)
        tracks = tr.update(FRAME, i / 10)
    assert len(tracks) == 2
    for t in tracks:
        expected = b_kp if t.box[0] > 300 else a_kp
        assert t.keypoints is not None and t.keypoints.shape == (17, 3)
        assert np.allclose(t.keypoints[:, :2], expected[:, :2] + 9.0, atol=1e-3)


def test_people_model_choice(monkeypatch) -> None:
    monkeypatch.setattr(detector, "_console", type("C", (), {"print": staticmethod(lambda *a, **k: None)}))
    assert detector._people_weights(None, "yolo26s-pose.pt", "yolo26m.pt") == "yolo26s-pose.pt"
    assert detector._people_weights("models/candidates/pose-1.pt", "yolo26s-pose.pt", "yolo26m.pt") == \
        "models/candidates/pose-1.pt"
    # A trained box-only model gives no keypoints: the pose model wins while it is set.
    assert detector._people_weights("models/candidates/person-1.pt", "yolo26s-pose.pt", "m.pt") == "yolo26s-pose.pt"
    assert detector._people_weights("models/candidates/person-1.pt", "", "m.pt") == "models/candidates/person-1.pt"
    assert detector._people_weights(None, "", "yolo26m.pt") == "yolo26m.pt"


def test_tensorrt_engines_of_pose_models_load_as_pose() -> None:
    from storeguard.optimize import task_of

    assert task_of("yolo26s-pose.pt") == "pose"
    assert task_of("models/optimized/yolo26s-pose-640-rtx5070ti.engine") == "pose"
    assert task_of("models/candidates/pose-20261224-1010.pt") == "pose"
    assert task_of("yolo26m.pt") == "detect"


def test_cameras_with_a_shelf_zone_use_the_shelf_check_without_the_action_model(monkeypatch) -> None:
    from storeguard.dashboard import pipeline

    monkeypatch.setattr(pipeline, "get_action_model", lambda weights: None)
    monkeypatch.setattr(bh, "shared_log", lambda: _Sink())
    monkeypatch.setattr(bh, "get_model", lambda: bh.RuleScorer())
    got = pipeline.build_action_scenarios("Cam", SHELF, ActionCfg(), pose=True, camera_id="c1")
    assert [type(s).__name__ for s in got] == ["ShelfBehaviorScenario"]
    assert got[0].camera_id == "c1"
    # No shelf zone: the keypoint check has nothing to watch.
    assert pipeline.build_action_scenarios("Cam", [], ActionCfg(), pose=True) == []
    # Without pose, nothing changes.
    assert pipeline.build_action_scenarios("Cam", SHELF, ActionCfg(), pose=False) == []


# ---------------------------------------------------------------- training and switching


def _synthetic(n: int, seed: int) -> list[bh.Example]:
    """Thefts: shelf → pocket dip → out, at random moments. Normal: shelf and carrying / side."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        a = rng.uniform(0.3, 1.2)
        if i % 3 == 0:
            wr = script((SIDE, a), (SHELF_HAND, rng.uniform(0.5, 1.2)), (POCKET, rng.uniform(0.6, 1.5)), (SIDE, 2.5))
            label = 1
        elif i % 3 == 1:
            wr = script((SIDE, a), (SHELF_HAND, rng.uniform(0.5, 1.2)), (POCKET, 4.0))
            label = 0
        else:
            wr = script((SHELF_HAND, a), (SIDE, 4.0))
            label = 0
        win = windows_of(wr)[0] + rng.normal(0, 0.01, (bh.WINDOW, bh.N_FEATURES)).astype(np.float32)
        out.append(bh.Example(win, label, f"g{i}", "synthetic"))
    return out


def test_train_both_models_compare_with_the_rule_and_switch(tmp_path: Path) -> None:
    exs = _synthetic(150, 0)
    rep = bh.train(exs, epochs=15, min_positives=10, candidates_dir=tmp_path, log=lambda m: None)
    assert set(rep.models) == {"lstm", "xgb"}
    assert rep.kind in rep.models and Path(rep.candidate).is_file()
    assert rep.models[rep.kind]["f1"] >= 0.8
    # The saved model loads and scores like the trained one.
    model = bh.load_model(rep.candidate)
    win = np.stack([e.window for e in exs[:6]])
    assert model.predict(win).shape == (6,)
    ptr = tmp_path / "ptr.json"
    if rep.better:
        bh.use(rep.candidate, pointer=ptr)
    else:
        with pytest.raises(bh.SwitchError):
            bh.use(rep.candidate, pointer=ptr)
        bh.use(rep.candidate, force=True, pointer=ptr)
    assert bh.active(ptr)["weights"] == rep.candidate
    assert bh.candidates(tmp_path)[0]["candidate"] == rep.candidate
    assert bh.rollback(ptr) is None and bh.active(ptr) is None


@pytest.mark.parametrize("kind", ["lstm", "xgb"])
def test_each_model_saves_and_loads(tmp_path: Path, kind: str) -> None:
    exs = _synthetic(60, 1)
    x, y = np.stack([e.window for e in exs]), np.array([e.label for e in exs])
    m = bh.train_lstm(x, y, epochs=3) if kind == "lstm" else bh.train_xgb(x, y)
    path = tmp_path / ("m.pt" if kind == "lstm" else "m.json")
    m.threshold = 0.6
    m.save(path)
    back = bh.load_model(path)
    assert back.threshold == 0.6
    assert np.allclose(back.predict(x[:5]), m.predict(x[:5]), atol=1e-5)


def test_training_refuses_too_few_thefts(tmp_path: Path) -> None:
    exs = [e for e in _synthetic(60, 2) if e.label == 0] + _synthetic(6, 3)[:3]
    with pytest.raises(bh.NotEnoughExamples):
        bh.train(exs, min_positives=20, candidates_dir=tmp_path, log=lambda m: None)


def test_a_broken_switched_model_falls_back_to_the_rule(tmp_path: Path, monkeypatch) -> None:
    ptr = tmp_path / "ptr.json"
    ptr.write_text(json.dumps({"weights": str(tmp_path / "missing.pt")}))
    monkeypatch.setattr(bh, "_shared", {})
    assert bh.get_model(ptr).kind == "rule"


# ---------------------------------------------------------------- labels from the store's data


def _win(v: float = 0.0) -> np.ndarray:
    return np.full((bh.WINDOW, bh.N_FEATURES), v, np.float32)


def test_confirmed_concealment_clip_labels_the_top_person_at_the_alert() -> None:
    meta = [{"gid": 1, "ts": 2.0, "score": 0.9},   # early: not the alert moment
            {"gid": 1, "ts": 12.0, "score": 0.2},
            {"gid": 2, "ts": 12.5, "score": 0.8},  # top scorer in the last seconds
            {"gid": 2, "ts": 13.0, "score": 0.7}]
    x = np.stack([_win(i) for i in range(4)])
    row = {"id": "e1", "kind": "pocket", "status": "confirmed"}
    lab, pool = bd.label_clip(x, meta, {"duration": 15.0, "event_id": "e1"}, row)
    assert [(e.label, float(e.window[0, 0])) for e in lab] == [(1, 2.0), (1, 3.0)]
    assert pool == [] and {e.group for e in lab} == {"clip:e1"}


def test_false_alarm_clips_are_hard_normals_and_other_clips_are_the_pool() -> None:
    meta = [{"gid": 1, "ts": 3.0, "score": 0.9}, {"gid": 1, "ts": 13.0, "score": 0.9}]
    x = np.stack([_win(0), _win(1)])
    lab, pool = bd.label_clip(x, meta, {"duration": 15.0}, {"id": "e", "kind": "pocket", "status": "false"})
    assert [e.source for e in lab] == ["false-alarm"] and [e.source for e in pool] == ["pool"]
    lab, pool = bd.label_clip(x, meta, {"duration": 15.0}, {"id": "e", "kind": "exit_no_pay", "status": "new"})
    assert lab == [] and len(pool) == 2, "rule-suspect windows stay in: they teach what is normal"
    # A confirmed incident of another kind: its shelf visits may hide a theft.
    assert bd.label_clip(x, meta, {"duration": 15.0}, {"id": "e", "kind": "exit_no_pay", "status": "confirmed"}) == ([], [])


def test_staged_clips_label_every_window() -> None:
    x = np.stack([_win(), _win()])
    meta = [{"gid": 1, "ts": 1.0, "score": 0}, {"gid": 1, "ts": 1.5, "score": 0}]
    lab, _ = bd.label_clip(x, meta, {"staged": "theft", "file": "t1.mp4", "duration": 5}, None)
    assert [e.label for e in lab] == [1, 1] and lab[0].group == "staged:t1.mp4"


def test_live_windows_take_labels_from_reviewed_incidents_and_staged_ranges() -> None:
    t0 = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc).timestamp()
    meta = [
        {"camera": "Зал", "camera_id": "c1", "gid": 5, "ts": t0 - 1, "score": 0.9, "model": "lstm"},
        {"camera": "Зал", "camera_id": "c1", "gid": 6, "ts": t0 - 1, "score": 0.1, "model": "lstm"},
        {"camera": "Зал", "camera_id": "c1", "gid": 7, "ts": t0 + 500, "score": 0.1, "model": "rule"},
        {"camera": "Касса", "camera_id": "c2", "gid": 8, "ts": t0 + 900, "score": 0.9, "model": "lstm"},
    ]
    incidents = [{"id": "i1", "camera_id": "c1", "camera": "Зал", "person_id": "5", "kind": "pocket",
                  "status": "confirmed", "ts": datetime.fromtimestamp(t0, timezone.utc)}]
    staged = [{"camera": "Зал", "from": t0 + 400, "to": t0 + 600, "label": 1}]
    lab, pool = bd.label_live(np.stack([_win()] * 4), meta, incidents, staged)
    assert [(e.source, e.label) for e in lab] == [("incident", 1), ("staged-live", 1)]
    # gid 6 is ordinary; gid 8 raised an alarm nobody reviewed — left out.
    assert [e.group.split(":")[2] for e in pool] == ["6"]


def test_staged_folder_names_find_their_camera() -> None:
    cams = [("c1", "Зал 1", "rtsp://admin:x@192.168.1.145:554/ch1"), ("c2", "Касса", "rtsp://192.168.1.79/ch1")]
    assert bd.camera_for("зал 1", cams) == "c1"
    assert bd.camera_for("192.168.1.79", cams) == "c2"
    assert bd.camera_for("192.168.1.14", cams) is None


def test_label_ranges_are_saved(tmp_path: Path) -> None:
    f = tmp_path / "labels.json"
    bd.add_staged("Зал", datetime(2026, 12, 24, 14, 5), datetime(2026, 12, 24, 14, 7), 1, path=f)
    (entry,) = bd.read_staged(f)
    assert entry["label"] == 1 and entry["to"] - entry["from"] == 120


def test_extract_and_examples_from_the_panel_database(tmp_path: Path, monkeypatch) -> None:
    """Incident clips → cached windows (with the camera's shelf zones) → labels from the review."""
    import cv2
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session

    from storeguard.cloud.models import Base, Camera, CameraZone, Event, Tenant

    url = f"sqlite:///{tmp_path / 'db.sqlite'}"
    Base.metadata.create_all(create_engine(url))
    clip = tmp_path / "clip.mp4"
    vw = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
    for _ in range(60):
        vw.write(FRAME)
    vw.release()
    with Session(create_engine(url)) as db:
        t = Tenant(name="t", slug="t")
        db.add(t)
        db.flush()
        cam = Camera(tenant_id=t.id, name="Зал", source="rtsp://192.168.1.145/ch1")
        bare = Camera(tenant_id=t.id, name="Склад", source="rtsp://192.168.1.50/ch1")
        db.add_all([cam, bare])
        db.flush()
        db.add(CameraZone(camera_id=cam.id, name="shelf-1", points=[[0, 0], [0.33, 0], [0.33, 1], [0, 1]]))
        now = datetime.now(timezone.utc)
        db.add_all([
            Event(tenant_id=t.id, camera_id=cam.id, camera_name="Зал", kind="pocket", status="confirmed",
                  ts=now, clip_path=str(clip)),
            Event(tenant_id=t.id, camera_id=bare.id, camera_name="Склад", kind="exit_no_pay",
                  status="new", ts=now, clip_path=str(clip)),
        ])
        db.commit()

    wrists = script((SIDE, 1.0), (SHELF_HAND, 1.0), (POCKET, 1.0), (SIDE, 3.0))

    class FakeTracker:
        person_weights = "pose.pt"

        def reset(self):
            self.i = 0

        def update(self, frame, ts):
            self.i += 1
            return [Track(3, BOX, 0.9, keypoints=person(wrists[min(self.i - 1, len(wrists) - 1)]))]

    clips = tmp_path / "clips"
    stats = bd.extract(FakeTracker(), database_url=url, clips_dir=clips, staged_dir=tmp_path / "staged",
                       log=lambda m: None)
    assert stats["done"] == 1 and stats["no_shelf_zone"] == 1 and stats["windows"] > 0
    again = bd.extract(FakeTracker(), database_url=url, clips_dir=clips, staged_dir=tmp_path / "staged",
                       log=lambda m: None)
    assert again["done"] == 0 and again["cached"] == 1
    exs = bd.examples(database_url=url, clips_dir=clips, live_dir=tmp_path / "live",
                      labels_file=tmp_path / "labels.json", log=lambda m: None)
    assert exs and all(e.label == 1 and e.source == "incident" for e in exs)


# ---------------------------------------------------------------- pose fine-tune


def test_pose_label_line_is_yolo_pose_format() -> None:
    kp = np.zeros((17, 3), np.float32)
    kp[0] = (320, 240, 0.9)
    kp[1] = (100, 100, 0.2)  # unsure → not visible
    line = __import__("storeguard.pose_finetune", fromlist=["x"]).label_line(
        np.array([270, 140, 370, 340, 0.9]), kp, 640, 480).split()
    assert len(line) == 5 + 17 * 3 and line[0] == "0"
    assert [float(v) for v in line[1:5]] == pytest.approx([0.5, 0.5, 100 / 640, 200 / 480])
    assert [float(v) for v in line[5:8]] == pytest.approx([0.5, 0.5, 2])
    assert [float(v) for v in line[8:11]] == [0, 0, 0]


def test_pose_finetune_labels_with_the_teacher_trains_and_reports(tmp_path: Path, monkeypatch) -> None:
    import cv2

    import storeguard.pose_finetune as pf

    hard = tmp_path / "hard" / "cam"
    hard.mkdir(parents=True)
    for i in range(30):
        cv2.imwrite(str(hard / f"f{i:03d}.jpg"), FRAME)

    def teacher(paths):
        out = []
        for p in paths:
            n = int(p.stem[1:])
            if n % 10 == 0:  # an unsure person: frame left out
                boxes = np.array([[10, 10, 50, 90, 0.35]])
            elif n % 10 == 1:  # nobody: background
                boxes = np.zeros((0, 5))
            else:
                boxes = np.array([[270, 140, 370, 340, 0.9]])
            out.append((boxes, np.tile(person(POCKET)[None], (len(boxes), 1, 1)), (W, H)))
        return out

    seen = {}

    def train_fn(base, data_yaml, **kw):
        seen["yaml"] = Path(data_yaml).read_text()
        best = tmp_path / "best.pt"
        best.write_bytes(b"w")
        return best

    def exam_fn(weights, data_yaml, **kw):
        return {"pose_map": 0.7 if "pose-" in weights else 0.6, "pose_map50": 0.9, "box_map50": 0.9}

    r = pf.finetune_pose(hard_root=tmp_path / "hard", clips_dir=None, base="yolo26s-pose.pt",
                         teacher_fn=teacher, train_fn=train_fn, exam_fn=exam_fn, min_train=5, min_val=1,
                         datasets_dir=tmp_path / "ds", candidates_dir=tmp_path / "cands", log=lambda m: None)
    assert "kpt_shape: [17, 3]" in seen["yaml"] and "flip_idx" in seen["yaml"]
    assert r.train_frames + r.val_frames == 24 + 2  # 3 unsure left out, 3 empty → 2 kept as background
    assert r.better and Path(r.candidate).name.startswith("pose-")
    from storeguard import person_model

    (c,) = person_model.candidates(tmp_path / "cands")
    assert c["kind"] == "pose" and c["better"] and c["new"]["pose_map"] == 0.7
