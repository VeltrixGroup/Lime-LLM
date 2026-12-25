"""Who is staff, what visitors do, and how employees spend their shift.

Pure numpy (testable without cameras or models). Fed once per processed frame
by every camera session of one store (:class:`storeguard.dashboard.cloudport.
StoreContext`), keyed by the cross-camera global person id from
:mod:`storeguard.reid`:

* :class:`StaffGallery` — recognises employees by appearance: an identity's
  averaged ReID feature is compared with the samples the owner confirmed on
  the "Сотрудники" page. Appearance, not faces: reliable for staff vs
  visitor (uniforms help), weaker at telling two same-uniform employees apart.
* :class:`StoreActivity` — per identity: entered / reached shelves / reached
  checkout / paid / visit length (the visitor funnel, bucketed per hour), per
  employee: on-shift / phone / idle seconds per day, and "new faces" — unknown
  people who keep showing up in staff zones (candidates to tag as staff).

Everything is reported as *deltas* by :meth:`StoreActivity.flush`, which the
store context pushes to the cloud every ~30 s.
"""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

#: Appearance (clothes) similarity at which an identity is recognised as an
#: employee, LOOK_CHECKS checks in a row. Measured on the store's cameras,
#: 2026-12-25: 99 people, 166 comparisons of two people seen in one picture
#: (so surely different). At 0.62, one check, 6.6 % of them passed for each
#: other over a visit, and customers in dark clothes became one employee
#: (staff skip the exit check). At 0.8 twice running: none.
STAFF_THRESHOLD = 0.8
LOOK_CHECKS = 2
#: Re-check an identity against the gallery this often (seconds).
RECHECK_SEC = 10.0
#: A person recognised by face lends their look (ReID appearance) to the
#: gallery for the rest of the day: overhead cameras rarely see a face, but
#: always see the clothes. Clothes change by tomorrow, so it expires.
LEARNED_TTL_SEC = 12 * 3600.0
#: Up to this many looks per employee, each this different from the others.
LEARNED_MAX = 20
LEARNED_DISTINCT = 0.9
#: Only the clothes worn this soon after their face matched are learned: later
#: the id may be somebody else's.
FACE_FRESH_SEC = 60.0
#: A visitor counts as "entered" after being seen this long (filters flicker).
ENTER_AFTER_SEC = 3.0
#: An identity unseen this long has left the store; its visit is closed.
LEFT_AFTER_SEC = 120.0
#: A new id that shows up within this many seconds of an unseen visitor, close
#: to where that visitor was last seen and looking alike, is the same person
#: whose track was lost (crowd, occlusion, night noise) — the visit continues
#: instead of a new "вошёл" now and a stray "вышел" for the old id later.
REJOIN_SEC = 20.0
#: How far (fraction of the frame) the person may have moved during the gap.
REJOIN_DIST = 0.25
#: Appearance similarity needed for that (looser than re-id: the place and
#: time already narrow it down to one or two candidates).
REJOIN_SIM = 0.45
#: ...and to carry on an employee's name (or «Сотрудник?»): 2 s after a break
#: 91 % of people are this alike to themselves, 5 % of strangers.
REJOIN_STAFF_SIM = 0.62

#: Unknown person this long (cumulative) in staff zones -> staff candidate.
CANDIDATE_AFTER_SEC = 30.0
#: ...or this long in the store at all, anywhere: customers come and go, an
#: employee sweeping outside or stocking shelves stays (no zone, no face on
#: that camera). Only offered in «Новые лица»; nobody is labelled by it.
LONG_STAY_SEC = 1200.0
#: ...once per look: their id changes now and then during the day, and
#: someone looking this alike was already offered in the last 12 h.
LONG_STAY_SAME = 0.8
#: Someone in the store LONG_STAY_SEC is shown «Сотрудник?» (customers come
#: and go; an employee nobody named yet stays: CAM 01 sweeping outside, CAM 04
#: in the back room, 2026-12-25) and their look is kept for the day, so the
#: same clothes are «Сотрудник?» again after a new id or a restart (the rule
#: of STAFF_THRESHOLD). Only a label: no alerts, not in employee time.
#: This long (cumulative) at the cashier's spot behind the register -> the
#: person is the cashier for the rest of their visit (a customer leaning over
#: the counter for a moment is not).
CASHIER_AFTER_SEC = 10.0
#: While no camera of the store has a «Место кассира» zone: this long
#: (cumulative) at one spot -> the cashier. Customers served at CAM 05 stood
#: 55 s at most, but on the shop floor a customer waiting by a display stood
#: past 2 min and was called «Кассир» (2026-12-24); nobody shops at one spot
#: for 10, the cashier stands there for hours. Drawing the zone is exact.
CASHIER_STAY_SEC = 600.0
#: "One spot": feet within this distance (fraction of the frame) of it.
STAY_RADIUS = 0.12
#: Away from the spot longer than this starts the count over somewhere else
#: (a moment out of it — bending down, a jumpy box — does not).
STAY_BREAK_SEC = 20.0
#: Once found that way, the cashier's spot works like a drawn zone for the
#: rest of the run (CASHIER_AFTER_SEC there): the tracker now and then gives
#: the cashier a new id, which would otherwise wait the whole STAY time again.
SPOT_RADIUS = 0.10
#: A new id at that spot is the cashier after this long there (customers
#: across the counter pass by it; the cashier stays).
SPOT_AFTER_SEC = 30.0
#: Spots kept per camera (the least used goes first). Every guess used to
#: add one, so a customer who waited long at the counter made its front
#: "the cashier's spot" and every customer after them «Кассир» (CAM 02,
#: 2026-12-25).
SPOTS_MAX = 3
#: A spot the cashier used this long in all is as sure as a drawn «Место
#: кассира»: whoever works there is «Кассир», with phone / idle alerts.
#: Spots are kept across restarts (StoreContext saves them), so after a
#: restart the cashier is known in SPOT_AFTER_SEC, not CASHIER_STAY_SEC.
SPOT_CONFIRM_SEC = 1200.0
#: Only sittings this long count towards that: customers waiting at the
#: counter (55 s at most at CAM 05) add nothing, however many of them stand
#: at a spot a customer once taught.
SITTING_SEC = 300.0
#: A spot nobody worked at for this long is forgotten (the register moved).
SPOT_FORGET_SEC = 14 * 86400.0
#: On an overhead camera the tracker gives the cashier a new id every minute
#: or two (CAM 05: #1 -> #11 -> #24 -> #26 in 5 min) and from above her looks
#: are often not alike enough to join them: each new id started her time at
#: the register from zero, so she was never found. A new id appearing within
#: this long where someone vanished at their spot (they did not walk away)
#: carries on their time there, and their sitting.
HANDOVER_SEC = 60.0
#: ...if they had kept to that spot at least this long (customers at the
#: counter stand about a minute, and walk away).
HANDOVER_MIN_STAY = 90.0
#: ...and, when both have a look, not clearly someone else (same person
#: across ids on CAM 05: 0.54-0.74; others mostly 0.1-0.4).
HANDOVER_MIN_SIM = 0.3
#: Zone-name prefixes that mark staff-only areas ("служебные зоны").
STAFF_ZONE_PREFIXES = ("staff", "служ", "склад", "storage", "back", "персонал")
SHELF_PREFIXES = ("shelf", "полк", "стеллаж")
#: The spot behind the register where the cashier stands ("Место кассира").
#: Checked before the checkout prefixes: "cashier" starts with "cash" and
#: "кассир" with "касс".
CASHIER_PREFIXES = ("cashier", "кассир", "место кассира")
CHECKOUT_PREFIXES = ("checkout", "касс", "cash")


def zone_kind(name: str) -> str | None:
    n = name.strip().lower()
    if n.startswith(CASHIER_PREFIXES):
        return "cashier"
    if n.startswith(STAFF_ZONE_PREFIXES):
        return "staff"
    if n.startswith(SHELF_PREFIXES):
        return "shelf"
    if n.startswith(CHECKOUT_PREFIXES):
        return "checkout"
    return None


@dataclass
class Employee:
    id: str
    name: str
    bank: np.ndarray  # (n, d), rows L2-normalised


@dataclass
class _Spot:
    """Where one camera's cashier works (frame fractions), and how much."""

    x: float
    y: float
    used_s: float = 0.0
    visits: int = 0
    last: float = 0.0

    @property
    def confirmed(self) -> bool:
        return self.used_s >= SPOT_CONFIRM_SEC


class StaffGallery:
    """Employee appearance samples (thread-safe, replaced wholesale on refresh)."""

    def __init__(self, threshold: float = STAFF_THRESHOLD) -> None:
        self.threshold = threshold
        self._lock = threading.Lock()
        self._emps: list[Employee] = []
        #: employee id -> (name, [(when, feature)]): looks learned from face matches.
        self._learned: dict[str, tuple[str, list[tuple[float, np.ndarray]]]] = {}

    def load(self, employees: list[dict]) -> None:
        """``[{"id", "name", "embeddings": [[...], ...]}]`` from the cloud config."""
        emps = []
        for e in employees or []:
            vecs = [np.asarray(v, dtype=np.float32) for v in e.get("embeddings") or [] if v]
            if not vecs:
                continue
            bank = np.stack(vecs)
            bank /= np.maximum(np.linalg.norm(bank, axis=1, keepdims=True), 1e-12)
            emps.append(Employee(id=e["id"], name=e.get("name", ""), bank=bank))
        with self._lock:
            self._emps = emps

    def __len__(self) -> int:
        with self._lock:
            return len({e.id for e in self._emps} | set(self._learned))

    def learn(self, employee_id: str, name: str, feature: np.ndarray, ts: float) -> None:
        """Remember how this employee looks today (their face just matched)."""
        f = feature / max(float(np.linalg.norm(feature)), 1e-12)
        with self._lock:
            _, looks = self._learned.get(employee_id, (name, []))
            looks = [(t, v) for t, v in looks if ts - t < LEARNED_TTL_SEC and v.shape == f.shape]
            if all(float(v @ f) < LEARNED_DISTINCT for _, v in looks):
                looks = (looks + [(ts, f)])[-LEARNED_MAX:]
            self._learned[employee_id] = (name, looks)

    def unlearn(self, employee_id: str, feature: np.ndarray) -> None:
        """``feature`` is somebody else for sure: drop the learned looks that
        took them for this employee."""
        f = feature / max(float(np.linalg.norm(feature)), 1e-12)
        with self._lock:
            name, looks = self._learned.get(employee_id, ("", []))
            kept = [(t, v) for t, v in looks if v.shape != f.shape or float(v @ f) < self.threshold]
            if kept:
                self._learned[employee_id] = (name, kept)
            else:
                self._learned.pop(employee_id, None)

    def match(
        self, feature: np.ndarray | None, ts: float | None = None, exclude: set | frozenset = frozenset(),
    ) -> tuple[str, str, float] | None:
        """Best employee ``(id, name, similarity)`` above the threshold, else ``None``.

        Compares with the samples the owner confirmed and, until they expire
        (needs ``ts``), the looks learned from face matches today.
        """
        if feature is None:
            return None
        with self._lock:
            banks = [(e.id, e.name, e.bank) for e in self._emps]
            if ts is not None:
                for emp_id, (name, looks) in self._learned.items():
                    fresh = [v for t, v in looks if ts - t < LEARNED_TTL_SEC]
                    if fresh:
                        banks.append((emp_id, name, np.stack(fresh)))
            best = None
            for emp_id, name, bank in banks:
                if emp_id in exclude or bank.shape[1] != feature.shape[0]:
                    continue
                sims = bank @ feature
                k = min(3, len(sims))
                sim = float(np.sort(sims)[-k:].mean())
                if sim >= self.threshold and (best is None or sim > best[2]):
                    best = (emp_id, name, sim)
            return best

    def export_learned(self) -> dict:
        """Today's learned looks, to keep across a restart (JSON-able)."""
        with self._lock:
            return {
                emp_id: {"name": name, "looks": [[round(t, 1), [round(float(x), 5) for x in v]] for t, v in looks]}
                for emp_id, (name, looks) in self._learned.items() if looks
            }

    def import_learned(self, data: dict, now: float) -> None:
        """Looks saved by :meth:`export_learned`; expired ones are dropped."""
        learned = {}
        for emp_id, item in (data or {}).items():
            looks = [(float(t), np.asarray(v, dtype=np.float32)) for t, v in item.get("looks") or []
                     if now - float(t) < LEARNED_TTL_SEC]  # times are rounded: may be a hair ahead
            if looks:
                learned[emp_id] = (item.get("name", ""), looks[-LEARNED_MAX:])
        with self._lock:
            self._learned = learned


@dataclass
class Visit:
    gid: int
    first: float
    last: float
    staff_id: str | None = None
    staff_name: str = ""
    #: Recognised by face: appearance re-checks don't change it any more.
    by_face: bool = False
    #: When their face last matched, and how sure their clothes were (0..1).
    face_at: float = -1e9
    look_sim: float = 0.0
    #: Whose clothes the last checks agreed on, and how many in a row.
    look_of: str | None = None
    look_hits: int = 0
    #: Employees this person is proven not to be (both were in one picture).
    not_them: set = field(default_factory=set)
    checked_at: float = -1e9
    learned_at: float = -1e9
    entered: bool = False
    shelves: bool = False
    checkout: bool = False
    paid: bool = False
    staff_zone_sec: float = 0.0
    staff_zone: str = ""
    candidate_sent: bool = False
    #: Seconds at the cashier's spot; past CASHIER_AFTER_SEC this is the cashier.
    cashier_sec: float = 0.0
    cashier: bool = False
    #: Found by the zone-less guess (stayed put), not in a drawn zone: shown,
    #: never alerted on — the guess picks whoever stands still, which is just
    #: what the idle alert fires for (people waiting outside, by a display).
    cashier_guessed: bool = False
    #: Zone-less cashier: the spot the person keeps to, and for how long.
    stay_anchor: tuple[float, float] | None = None
    #: Found without a drawn zone (the guess or a learned spot).
    cashier_auto: bool = False
    #: Unnamed, but stayed like staff (LONG_STAY_SEC) or looks like one who did.
    likely_staff: bool = False
    #: Seconds this visit worked at its cashier spot; past SITTING_SEC it is
    #: counted once as a sitting there.
    spot_sec: float = 0.0
    spot_counted: bool = False
    stay_sec: float = 0.0
    away_sec: float = 0.0
    best_crop: bytes | None = None
    best_area: float = 0.0
    feature: np.ndarray | None = None
    status: str = ""
    camera: str = ""
    #: When each funnel flag was counted (to retract it in the same hour).
    flag_ts: dict = field(default_factory=dict)
    #: Where (normalised feet point) the person was first / last seen.
    first_pos: tuple[float, float] | None = None
    last_pos: tuple[float, float] | None = None


@dataclass
class _EmpDay:
    on_shift_s: float = 0.0
    phone_s: float = 0.0
    idle_s: float = 0.0
    status: str = ""


@dataclass
class Observation:
    """One person in one processed frame, as reported by a camera session."""

    gid: int
    zones: list[str] = field(default_factory=list)  # zone names the feet are in
    paid: bool = False
    phone: bool = False  # holding a phone right now
    idle: bool = False  # standing still past the idle warm-up
    feature: np.ndarray | None = None
    crop_jpeg: bytes | None = None  # only offered occasionally (expensive)
    area: float = 0.0  # box area, to keep the best crop
    camera: str = ""  # who saw it (for the live feed)
    pos: tuple[float, float] | None = None  # feet point, 0..1 of the frame
    #: The camera has no «Место кассира» zone: the cashier is whoever stays
    #: at one spot for CASHIER_STAY_SEC.
    auto_cashier: bool = False


def _hour_key(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).replace(
        minute=0, second=0, microsecond=0
    ).isoformat()


def _day_key(ts: float) -> str:
    return datetime.fromtimestamp(ts).astimezone().date().isoformat()


def _in_hours(ts: float, open_time: str, close_time: str) -> bool:
    now = datetime.fromtimestamp(ts).astimezone().strftime("%H:%M")
    if open_time <= close_time:
        return open_time <= now < close_time
    return now >= open_time or now < close_time


class StoreActivity:
    """Per-store visitor funnel, employee time and staff-candidate detection."""

    def __init__(self, gallery: StaffGallery) -> None:
        self.gallery = gallery
        #: Tags this run's person ids for the cloud (see the candidates below).
        self.run_id = uuid.uuid4().hex[:8]
        self.open_time = "00:00"
        self.close_time = "23:59"
        self._lock = threading.Lock()
        self._visits: dict[int, Visit] = {}
        self._visitor_deltas: dict[str, dict[str, float]] = {}
        self._emp_deltas: dict[tuple[str, str], _EmpDay] = {}
        self._candidates: list[dict] = []
        self._last_tick: dict[int, float] = {}
        #: Who each recognised person id is, kept after their visit closes: the
        #: id comes back (out of sight for a while, another camera), the face
        #: that recognised them is not looked at again.
        self._known: dict[int, tuple[str, str, bool]] = {}
        #: Until when each employee's time is counted: they may be on two
        #: cameras at once, their minute is still one minute.
        self._emp_until: dict[str, float] = {}
        #: Told when a person loses an employee's name (FaceWatch forgets it too).
        self.on_unnamed: Callable[[int], None] | None = None
        #: Cashier spots found on cameras without a «Место кассира» zone.
        self._cashier_spots: dict[str, list[_Spot]] = {}
        #: (when, look) of people already offered for staying long.
        self._long_offered: list[tuple[float, np.ndarray]] = []
        #: Clothes of people nobody named who stay like staff (12 h).
        self._unnamed = StaffGallery()
        #: When the cashier was last seen at one of them, per camera.
        self._spot_seen: dict[str, float] = {}
        self.feed: list[dict] = []  # live events for the UI ("Посетитель вошёл", ...)

    # -- queries used by the sessions --

    def label(self, gid: int) -> tuple[str | None, str]:
        """``(employee_id or None, name)`` for a global id."""
        with self._lock:
            v = self._visits.get(gid)
            return (v.staff_id, v.staff_name) if v else (None, "")

    def is_staff(self, gid: int) -> bool:
        return self.label(gid)[0] is not None

    def is_cashier(self, gid: int) -> bool:
        """Stood at the cashier's spot long enough (employee or not yet known)."""
        with self._lock:
            v = self._visits.get(gid)
            return bool(v and v.cashier)

    def wants_crop(self, gid: int) -> bool:
        """A photo is needed for «Новые лица»: the cashier nobody named yet,
        or someone in the store for nearly LONG_STAY_SEC."""
        with self._lock:
            v = self._visits.get(gid)
            return bool(v and v.staff_id is None and not v.candidate_sent
                        and (v.cashier or v.last - v.first >= LONG_STAY_SEC - 120))

    def is_likely_staff(self, gid: int) -> bool:
        """Nobody named them, but they stay like staff do: «Сотрудник?»."""
        with self._lock:
            v = self._visits.get(gid)
            return bool(v and v.likely_staff and v.staff_id is None and not v.cashier)

    def is_auto_cashier(self, gid: int) -> bool:
        """The cashier found without a drawn zone (idle is not watched)."""
        with self._lock:
            v = self._visits.get(gid)
            return bool(v and v.cashier and v.cashier_auto)

    def _make_likely_staff(self, v: Visit, ts: float) -> None:
        """Lock held."""
        v.likely_staff = True
        self._undo_visitor(v, ts)

    def _check_look(self, v: Visit, ts: float) -> None:
        """Whose clothes are these? Named when LOOK_CHECKS checks agree (lock held)."""
        hit = self.gallery.match(v.feature, ts, exclude=v.not_them)
        who = hit or (None if v.likely_staff else self._unnamed.match(v.feature, ts))
        of = who[0] if who is not None else None
        v.look_hits = 0 if of is None else v.look_hits + 1 if of == v.look_of else 1
        v.look_of = of
        if v.look_hits < LOOK_CHECKS:
            return
        if hit is None:
            self._make_likely_staff(v, ts)
            return
        v.look_sim = hit[2]
        if v.staff_id != hit[0]:
            self._make_staff(v, hit[0], hit[1], ts)

    def is_guessed_cashier(self, gid: int) -> bool:
        """The cashier only by the zone-less guess: labelled, but no alerts."""
        with self._lock:
            v = self._visits.get(gid)
            return bool(v and v.cashier and v.cashier_guessed)

    def set_staff(self, gid: int, employee_id: str, name: str, ts: float) -> None:
        """Person ``gid`` is this employee (their face matched): sure, so it sticks."""
        with self._lock:
            v = self._visits.get(gid)
            if v is None:
                v = self._visits[gid] = Visit(gid=gid, first=ts, last=ts)
            v.by_face = True
            v.face_at = max(v.face_at, ts)
            v.not_them.discard(employee_id)
            if v.staff_id != employee_id:
                self._make_staff(v, employee_id, name, ts)
            self._known[gid] = (employee_id, name, True)

    def _make_staff(self, v: Visit, employee_id: str, name: str, ts: float) -> None:
        """Turn a "visitor" into an employee and undo their visitor counts (lock held)."""
        v.staff_id, v.staff_name = employee_id, name
        self._known[v.gid] = (employee_id, name, v.by_face)
        self._undo_visitor(v, ts)

    def _unname(self, v: Visit) -> None:
        """Not this employee after all: an unknown person again (lock held)."""
        if v.feature is not None:
            self.gallery.unlearn(v.staff_id, v.feature)
        v.not_them.add(v.staff_id)
        v.staff_id, v.staff_name, v.by_face, v.look_sim = None, "", False, 0.0
        self._known.pop(v.gid, None)
        if self.on_unnamed is not None:
            self.on_unnamed(v.gid)

    def _one_place_each(self, obs: list[Observation]) -> None:
        """Nobody is in one picture twice: of two people with one employee's
        name, the better proven keeps it (lock held). CAM 02, 2026-12-25:
        three people in dark clothes were all the same employee."""
        holder: dict[str, Visit] = {}
        for gid in dict.fromkeys(o.gid for o in obs):
            v = self._visits.get(gid)
            if v is None or v.staff_id is None:
                continue
            other = holder.get(v.staff_id)
            if other is None:
                holder[v.staff_id] = v
                continue
            keep, drop = sorted((v, other), key=lambda x: (x.by_face, x.face_at, x.look_sim), reverse=True)
            holder[v.staff_id] = keep
            self._unname(drop)

    def _undo_visitor(self, v: Visit, ts: float) -> None:
        """Take back what a "visitor" was counted for: they work here (lock held)."""
        if v.entered:  # was counted as a visitor before we knew
            self._bump(v.first, "entered", -1)
            v.entered = False
        # Undo every funnel step this "visitor" was counted for.
        for flag in ("shelves", "checkout", "paid"):
            if getattr(v, flag):
                self._bump(v.flag_ts.get(flag, ts), flag, -1)
                setattr(v, flag, False)

    # -- updates --

    def _bump(self, ts: float, field_: str, by: float = 1) -> None:
        row = self._visitor_deltas.setdefault(_hour_key(ts), {})
        row[field_] = row.get(field_, 0) + by

    def _emp(self, emp_id: str, ts: float) -> _EmpDay:
        return self._emp_deltas.setdefault((emp_id, _day_key(ts)), _EmpDay())

    def observe(self, obs: list[Observation], ts: float) -> None:
        """Feed the people one camera sees in one processed frame."""
        with self._lock:
            visible = {x.gid for x in obs}
            for o in obs:
                v = self._visits.get(o.gid)
                if v is None:
                    v = self._visits[o.gid] = Visit(
                        gid=o.gid, first=ts, last=ts, camera=o.camera, first_pos=o.pos
                    )
                    if o.auto_cashier and o.pos is not None:
                        self._take_over(v, o.pos, ts, visible, o.feature)
                    known = self._known.get(o.gid)
                    if known is not None:  # recognised earlier today: still them
                        v.staff_id, v.staff_name, v.by_face = known
                dt = max(0.0, min(ts - self._last_tick.get(o.gid, ts), 5.0))
                self._last_tick[o.gid] = ts
                v.last = max(v.last, ts)
                if o.camera:
                    v.camera = o.camera
                if o.pos is not None:
                    v.last_pos = o.pos
                if o.feature is not None:
                    v.feature = o.feature if v.feature is None else _blend(v.feature, o.feature)
                if ts - v.checked_at >= RECHECK_SEC and v.feature is not None and not v.by_face:
                    v.checked_at = ts
                    self._check_look(v, ts)
                if v.staff_id is None and not v.cashier and v.last - v.first >= LONG_STAY_SEC:
                    if not v.likely_staff:
                        self._make_likely_staff(v, ts)
                    # Only those who stayed teach, not those who look like them.
                    if v.feature is not None and ts - v.learned_at >= RECHECK_SEC:
                        v.learned_at = ts
                        self._unnamed.learn(f"{self.run_id}-{v.gid}", "", v.feature, ts)
                if (v.by_face and v.staff_id is not None and v.feature is not None
                        and ts - v.face_at <= FACE_FRESH_SEC and ts - v.learned_at >= RECHECK_SEC):
                    v.learned_at = ts
                    self.gallery.learn(v.staff_id, v.staff_name, v.feature, ts)
                if o.crop_jpeg is not None and o.area >= v.best_area:
                    v.best_crop, v.best_area = o.crop_jpeg, o.area
                kinds = {zone_kind(z): z for z in o.zones}
                # The cashier's spot: whoever stands there long enough is the
                # cashier — an employee, or someone nobody tagged yet (then
                # not a visitor either).
                if "cashier" in kinds:
                    v.cashier_sec += dt
                    if v.cashier_sec >= CASHIER_AFTER_SEC:
                        if not v.cashier:
                            self._undo_visitor(v, ts)
                        v.cashier, v.cashier_guessed, v.cashier_auto = True, False, False
                elif o.auto_cashier and o.pos is not None and v.cashier:
                    spot = self._spot_at(o.camera, o.pos)
                    if spot is not None:
                        self._spot_seen[o.camera] = ts
                        self._use_spot(spot, v, dt, ts)
                elif o.auto_cashier and o.pos is not None:
                    spot = self._spot_at(o.camera, o.pos)
                    if spot is not None:
                        v.cashier_sec += dt
                        # The cashier was just here: the same person under a
                        # new id (customers stand across the counter) — no wait.
                        found = (v.cashier_sec >= SPOT_AFTER_SEC or v.spot_counted
                                 or ts - self._spot_seen.get(o.camera, -1e9) <= REJOIN_SEC)
                    else:
                        found = _stay(v, o.pos, dt) >= CASHIER_STAY_SEC
                        if found and v.stay_anchor is not None:
                            spot = self._learn_spot(o.camera, v.stay_anchor, ts)
                            v.cashier_sec = v.stay_sec  # the time they already worked there
                    if found:
                        v.cashier, v.cashier_guessed, v.cashier_auto = True, True, True
                        self._undo_visitor(v, ts)
                        if spot is not None:
                            self._use_spot(spot, v, v.cashier_sec, ts)

                if v.staff_id is not None:
                    # Only time not counted yet (from another camera).
                    dt = min(dt, max(0.0, ts - self._emp_until.get(v.staff_id, -1e18)))
                    self._emp_until[v.staff_id] = max(ts, self._emp_until.get(v.staff_id, ts))
                    if _in_hours(ts, self.open_time, self.close_time):
                        day = self._emp(v.staff_id, ts)
                        day.on_shift_s += dt
                        if o.phone:
                            day.phone_s += dt
                        elif o.idle:
                            day.idle_s += dt
                        day.status = (
                            "В телефоне" if o.phone else
                            "Бездействие" if o.idle else
                            "На кассе" if "checkout" in kinds or "cashier" in kinds else
                            "На складе" if "staff" in kinds else
                            "В зале"
                        )
                    continue

                if v.cashier or v.likely_staff:
                    self._staff_candidate(v, kinds, dt)
                    continue

                # visitor (or not yet recognised)
                # Count only after the staff check had a chance to run.
                checked = v.checked_at > -1e9 or len(self.gallery) == 0
                if not v.entered and checked and ts - v.first >= ENTER_AFTER_SEC:
                    old = self._rejoin_candidate(v, {x.gid for x in obs})
                    if old is not None:
                        # Same person: already counted (no new "вошёл"), or an
                        # employee / the cashier whose time goes on next frame.
                        v = self._merge_into(old, v)
                        if v.staff_id is not None or v.cashier or v.likely_staff:
                            continue
                if not v.entered and checked and ts - v.first >= ENTER_AFTER_SEC:
                    v.entered = True
                    self._bump(v.first, "entered")
                    self.feed.append({"kind": "enter", "gid": o.gid, "ts": ts, "camera": o.camera})
                if v.entered:
                    if "shelf" in kinds and not v.shelves:
                        v.shelves = True
                        v.flag_ts["shelves"] = ts
                        self._bump(ts, "shelves")
                    if "checkout" in kinds and not v.checkout:
                        v.checkout = True
                        v.flag_ts["checkout"] = ts
                        self._bump(ts, "checkout")
                    if o.paid and not v.paid:
                        v.paid = True
                        v.flag_ts["paid"] = ts
                        self._bump(ts, "paid")
                self._staff_candidate(v, kinds, dt)
            self._one_place_each(obs)
            self._close_visits(ts)

    def _learn_spot(self, camera: str, at: tuple[float, float], ts: float) -> _Spot:
        """Remember where this camera's cashier works: a place near a known
        one is that one; past SPOTS_MAX the least used goes (lock held)."""
        known = self._spot_at(camera, at)
        if known is not None:
            return known
        spots = [p for p in self._cashier_spots.get(camera, []) if ts - p.last <= SPOT_FORGET_SEC]
        new = _Spot(x=float(at[0]), y=float(at[1]), last=ts)
        while len(spots) >= SPOTS_MAX:
            spots.remove(min(spots, key=lambda p: p.used_s))
        self._cashier_spots[camera] = spots + [new]
        return new

    def _spot_at(self, camera: str, pos: tuple[float, float]) -> _Spot | None:
        """The cashier spot ``pos`` is at, on this camera (lock held)."""
        near = [(float(np.hypot(pos[0] - p.x, pos[1] - p.y)), i, p)
                for i, p in enumerate(self._cashier_spots.get(camera, ()))]
        near = [n for n in near if n[0] <= SPOT_RADIUS]
        return min(near)[2] if near else None

    def _at_cashier_spot(self, camera: str, pos: tuple[float, float]) -> bool:
        return self._spot_at(camera, pos) is not None

    def _take_over(self, new: Visit, pos: tuple[float, float], ts: float, visible: set[int],
                   feature: np.ndarray | None = None) -> None:
        """``new`` appeared where someone vanished at their spot a moment ago:
        the same person under a new id, so their time there goes on (lock held)."""
        here = self._spot_at(new.camera, pos)
        best, best_sec = None, 0.0
        for old in self._visits.values():
            if old is new or old.gid in visible or old.camera != new.camera or old.last_pos is None:
                continue
            if not 0.0 <= ts - old.last <= HANDOVER_SEC:
                continue
            if (feature is not None and old.feature is not None and old.feature.shape == feature.shape
                    and float(old.feature @ feature) < HANDOVER_MIN_SIM):
                continue
            if old.cashier:  # the cashier, mid-sitting at her spot
                if not old.spot_counted or here is None or self._spot_at(old.camera, old.last_pos) is not here:
                    continue
                sec = old.spot_sec
            else:  # someone keeping to one spot, not found yet
                a = old.stay_anchor
                if a is None or old.stay_sec < HANDOVER_MIN_STAY:
                    continue
                if (float(np.hypot(old.last_pos[0] - a[0], old.last_pos[1] - a[1])) > STAY_RADIUS
                        or float(np.hypot(pos[0] - a[0], pos[1] - a[1])) > STAY_RADIUS):
                    continue  # walked away, or appeared elsewhere
                sec = old.stay_sec
            if sec > best_sec:
                best, best_sec = old, sec
        if best is None:
            return
        if best.cashier:
            new.spot_counted, new.spot_sec = True, best.spot_sec
        else:
            new.stay_anchor, new.stay_sec = best.stay_anchor, best.stay_sec

    def _use_spot(self, spot: _Spot, v: Visit, dt: float, ts: float) -> None:
        """The cashier works at ``spot``: count it; once the spot is confirmed
        this is the cashier for sure (alerts on), not a guess (lock held)."""
        v.spot_sec += dt
        spot.last = ts
        if v.spot_sec >= SITTING_SEC:
            if not v.spot_counted:  # a sitting: its whole time counts
                v.spot_counted = True
                spot.visits += 1
                spot.used_s += v.spot_sec
            else:
                spot.used_s += dt
        if spot.confirmed:
            v.cashier_guessed = False

    def export_learned(self) -> dict:
        """What this store learned by itself, to keep across a restart."""
        with self._lock:
            spots = {cam: [{"x": round(p.x, 4), "y": round(p.y, 4), "used_s": round(p.used_s, 1),
                            "visits": p.visits, "last": round(p.last, 1)} for p in ss]
                     for cam, ss in self._cashier_spots.items() if ss}
        return {"spots": spots, "face_looks": self.gallery.export_learned(),
                "unnamed_looks": self._unnamed.export_learned()}

    def import_learned(self, data: dict, now: float) -> None:
        """State saved by :meth:`export_learned` (an older run of this store).

        Files up to 2026-12-25 kept clothes under ``looks`` / ``staff_looks``;
        those are other people's too (one employee's 20 were 0.17-0.48 alike)
        and are not read.
        """
        spots: dict[str, list[_Spot]] = {}
        for cam, items in ((data or {}).get("spots") or {}).items():
            ss = [_Spot(x=float(i["x"]), y=float(i["y"]), used_s=float(i.get("used_s", 0)),
                        visits=int(i.get("visits", 0)), last=float(i.get("last", 0)))
                  for i in items if now - float(i.get("last", 0)) <= SPOT_FORGET_SEC]
            if ss:
                spots[cam] = ss[-SPOTS_MAX:]
        with self._lock:
            self._cashier_spots = spots
        self.gallery.import_learned((data or {}).get("face_looks") or {}, now)
        self._unnamed.import_learned((data or {}).get("unnamed_looks") or {}, now)

    def _staff_candidate(self, v: Visit, kinds: dict, dt: float) -> None:
        """Unknown person working in a staff zone or at the cashier's spot: a
        "new face" for the owner to tag as an employee (lock held)."""
        zone = kinds.get("staff") or kinds.get("cashier")
        if zone is None and v.cashier:  # found without a zone: still ask who it is
            zone = "Место кассира (найдено само)"
        if zone is None and v.last - v.first >= LONG_STAY_SEC and not v.candidate_sent:
            if v.feature is None or self._offered_alike(v.feature, v.last):
                return
            zone = "Долго в магазине (20+ мин)"
        if zone is None:
            return
        v.staff_zone_sec += dt
        v.staff_zone = zone
        if (
            not v.candidate_sent
            and v.staff_zone_sec >= CANDIDATE_AFTER_SEC
            and v.feature is not None
            and len(self.gallery) < 500
        ):
            v.candidate_sent = True
            if zone.startswith("Долго в магазине"):
                f = v.feature / max(float(np.linalg.norm(v.feature)), 1e-12)
                self._long_offered.append((v.last, f))
            self._candidates.append({
                # Ids restart at 1 whenever the cameras restart;
                # the cloud keys candidates by this, and treated a
                # new person "3" as the old, already decided "3".
                "person_id": f"{self.run_id}-{v.gid}",
                "gid": v.gid,  # for their face (StoreContext adds it)
                "zone": v.staff_zone,
                "embedding": [float(x) for x in v.feature],
                "crop": v.best_crop,
            })

    def _offered_alike(self, feature: np.ndarray, ts: float) -> bool:
        """Someone looking like this was offered for staying long (lock held)."""
        self._long_offered = [(t, f) for t, f in self._long_offered if ts - t < LEARNED_TTL_SEC]
        f = feature / max(float(np.linalg.norm(feature)), 1e-12)
        return any(o.shape == f.shape and float(o @ f) >= LONG_STAY_SAME for _, o in self._long_offered)

    def _rejoin_candidate(self, new: Visit, visible: set[int]) -> Visit | None:
        """An open visit the camera lost just before ``new`` appeared nearby.

        Only people not visible right now qualify (two people in one frame are
        two people), on the same camera, gone at most :data:`REJOIN_SEC`
        before ``new`` showed up, last seen within :data:`REJOIN_DIST` of
        where ``new`` appeared, and — when both have an appearance feature —
        alike enough. The closest look-alike wins.
        """
        best, best_key = None, None
        for v in self._visits.values():
            if v.gid == new.gid or v.gid in visible or v.camera != new.camera:
                continue
            gap = new.first - v.last
            if gap < -0.5 or gap > REJOIN_SEC:  # overlapped in time, or too long ago
                continue
            if v.last_pos is None or new.first_pos is None:
                continue
            dist = float(np.hypot(v.last_pos[0] - new.first_pos[0], v.last_pos[1] - new.first_pos[1]))
            if dist > REJOIN_DIST:
                continue
            sim = None
            if v.feature is not None and new.feature is not None and v.feature.shape == new.feature.shape:
                sim = float(v.feature @ new.feature)
                if sim < REJOIN_SIM:
                    continue
            if (v.staff_id is not None or v.likely_staff) and (sim is None or sim < REJOIN_STAFF_SIM):
                continue  # a customer who came to where the employee was
            key = (sim if sim is not None else 0.0, -dist)
            if best_key is None or key > best_key:
                best, best_key = v, key
        return best

    def _merge_into(self, old: Visit, new: Visit) -> Visit:
        """Continue ``old``'s visit under ``new``'s id; ``old``'s id is dropped silently."""
        self._visits.pop(old.gid, None)
        self._last_tick.pop(old.gid, None)
        old.gid = new.gid
        old.last = max(old.last, new.last)
        old.last_pos = new.last_pos or old.last_pos
        if new.feature is not None:
            old.feature = new.feature if old.feature is None else _blend(old.feature, new.feature)
        if new.best_area > old.best_area:
            old.best_crop, old.best_area = new.best_crop, new.best_area
        self._visits[new.gid] = old
        if old.staff_id is not None:
            self._known[new.gid] = (old.staff_id, old.staff_name, old.by_face)
        return old

    def _close_visits(self, ts: float) -> None:
        gone = [g for g, v in self._visits.items() if ts - v.last > LEFT_AFTER_SEC]
        for g in gone:
            v = self._visits.pop(g)
            self._last_tick.pop(g, None)
            if v.staff_id is None and v.entered:
                self._bump(v.last, "dwell_sum", v.last - v.first)
                self._bump(v.last, "dwell_count")
                self.feed.append({"kind": "leave", "gid": g, "ts": ts, "camera": v.camera})

    # -- output --

    def flush(self) -> dict:
        """Deltas since the last flush, in the ``/api/agent/stats`` format."""
        with self._lock:
            visitors = [
                {"hour": h, **{k: (round(v, 1) if k == "dwell_sum" else int(v)) for k, v in row.items()}}
                for h, row in self._visitor_deltas.items()
            ]
            employees = [
                {
                    "employee_id": emp, "day": day,
                    "on_shift_s": round(d.on_shift_s, 1), "phone_s": round(d.phone_s, 1),
                    "idle_s": round(d.idle_s, 1), "status": d.status,
                }
                for (emp, day), d in self._emp_deltas.items()
            ]
            self._visitor_deltas.clear()
            self._emp_deltas.clear()
            return {"visitors": visitors, "employees": employees}

    def requeue(self, payload: dict) -> None:
        """Put back stat deltas whose push failed (merged into the next flush)."""
        with self._lock:
            for row in payload.get("visitors", []):
                cur = self._visitor_deltas.setdefault(row["hour"], {})
                for k, val in row.items():
                    if k != "hour":
                        cur[k] = cur.get(k, 0) + val
            for row in payload.get("employees", []):
                d = self._emp_deltas.setdefault((row["employee_id"], row["day"]), _EmpDay())
                d.on_shift_s += row["on_shift_s"]
                d.phone_s += row["phone_s"]
                d.idle_s += row["idle_s"]
                d.status = d.status or row.get("status", "")

    def requeue_candidate(self, cand: dict) -> None:
        with self._lock:
            self._candidates.append(cand)

    def reset(self) -> None:
        """Forget every visit (a looped video file starts over)."""
        with self._lock:
            self._visits.clear()
            self._last_tick.clear()
            self._cashier_spots.clear()
            self._spot_seen.clear()
            self._unnamed = StaffGallery()
            self._emp_until.clear()
            self._known.clear()
            self.feed = []

    def take_candidates(self) -> list[dict]:
        with self._lock:
            out, self._candidates = self._candidates, []
            return out

    def take_feed(self) -> list[dict]:
        with self._lock:
            out, self.feed = self.feed, []
            return out


def _stay(v: Visit, pos: tuple[float, float], dt: float) -> float:
    """Seconds ``v`` has kept to one spot, counting this frame (``pos``, ``dt``)."""
    if v.stay_anchor is None:
        v.stay_anchor = pos
    ax, ay = v.stay_anchor
    if float(np.hypot(pos[0] - ax, pos[1] - ay)) <= STAY_RADIUS:
        v.stay_sec += dt
        v.away_sec = 0.0
        # follow slow shifts of weight, not a walk away
        v.stay_anchor = (0.95 * ax + 0.05 * pos[0], 0.95 * ay + 0.05 * pos[1])
    else:
        v.away_sec += dt
        if v.away_sec > STAY_BREAK_SEC:
            v.stay_anchor, v.stay_sec, v.away_sec = pos, 0.0, 0.0
    return v.stay_sec


def _blend(a: np.ndarray, b: np.ndarray, w: float = 0.2) -> np.ndarray:
    if a.shape != b.shape:
        return b
    m = (1 - w) * a + w * b
    n = float(np.linalg.norm(m))
    return m / n if n > 1e-12 else m
