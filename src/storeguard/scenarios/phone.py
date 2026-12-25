"""On-phone scenario: flag a person holding a phone too long.

Uses the base YOLO model's "cell phone" class via a supplied ``phone_detector``
callable (``PersonTracker.detect_phones`` in production, a fake in tests) — no
training data. A phone whose center falls inside a person's box associates the
phone to that person; if the association persists for ``phone_sec`` seconds one
``on_phone`` event fires, re-arming when the phone goes away.

Best-effort: a generic phone detector at store distances is noisy, so this
favours precision (sustained association) over recall; a dedicated model would
improve it later.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

from storeguard.types import Event

if TYPE_CHECKING:
    import numpy as np

    from storeguard.types import Track

_Box = tuple[float, float, float, float]


#: Seen *without* a phone for less than this (missed detection, hand turned)
#: doesn't end the "on the phone" streak; longer, and the timer starts over.
PHONE_GRACE_SEC = 4.0
#: The person not detected at all for less than this keeps their streak. A
#: cashier seen from above, half out of the picture, is found in well under
#: half the frames — a 4 s gap rule restarted their timer again and again and
#: a 5-minute alert never came.
PHONE_ABSENT_GRACE_SEC = 20.0


#: Phone-like things that stay put (the card terminal on the counter: found
#: as a "cell phone" in every frame of CAM 11, 2026-12-24, up to 0.28 sure)
#: are not a phone in anyone's hand. A place counts as such a thing once a
#: "phone" there was seen this many times far from everybody (outside each
#: person's box grown by FIXED_NEAR of its size: from above, a phone held up
#: is often just outside its holder's box)...
FIXED_ALONE_HITS = 5
FIXED_NEAR = 0.5
#: ...spread over at least this long (its holder missed by the detector for
#: a moment, a phone in a hand looks "far from everybody" too).
FIXED_ALONE_SPAN = 60.0
#: ...or stayed this long without moving (seen at least FIXED_STILL_HITS
#: times, no more than FIXED_JUMPS of them elsewhere: a jumpy box), and
#: mostly outside everybody's box (FIXED_HELD at most). A phone held still
#: for minutes is in its holder's box each time; the terminal only while
#: an arm reaches over it.
FIXED_STILL_SEC = 120.0
FIXED_STILL_HITS = 20
FIXED_JUMPS = 0.2
FIXED_HELD = 0.5
#: "Without moving": its centre within this share of its size of where it
#: was first seen. A phone held and used jitters more than that.
FIXED_MOVE = 0.15
#: A place not seen for this long is forgotten (the terminal moved).
FIXED_FORGET_SEC = 1800.0


def _centre(b: _Box) -> tuple[float, float]:
    return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0


def _inside(b: _Box, person: _Box, grow: float = 0.0) -> bool:
    cx, cy = _centre(b)
    gx, gy = grow * (person[2] - person[0]), grow * (person[3] - person[1])
    return person[0] - gx <= cx <= person[2] + gx and person[1] - gy <= cy <= person[3] + gy


@dataclass
class _Fixture:
    box: _Box  # where it was first seen
    first: float
    last: float
    hits: int = 1
    alone: int = 0
    alone_first: float | None = None
    alone_last: float = 0.0
    jumps: int = 0
    held: int = 0  # sightings inside somebody's box


class PhoneFixtures:
    """Places on one camera where a "phone" stays put: a card terminal, a
    scanner, a phone lying on the counter. A phone over one of them is not
    held, whoever's box it falls in (an arm reaching over the counter)."""

    def __init__(self) -> None:
        self._items: list[_Fixture] = []

    def _match(self, b: _Box) -> _Fixture | None:
        cx, cy = _centre(b)
        w, h = b[2] - b[0], b[3] - b[1]
        for f in self._items:
            fw, fh = f.box[2] - f.box[0], f.box[3] - f.box[1]
            fx, fy = _centre(f.box)
            if (abs(cx - fx) <= 0.5 * max(fw, fh) and abs(cy - fy) <= 0.5 * max(fw, fh)
                    and 0.5 <= (w * h) / max(fw * fh, 1e-6) <= 2.0):
                return f
        return None

    def update(self, phones: list[_Box], people: list[_Box], ts: float) -> None:
        """This frame's phones (any confidence the detector gave) and person boxes."""
        for b in phones:
            alone = not any(_inside(b, p, FIXED_NEAR) for p in people)
            held = any(_inside(b, p) for p in people)
            f = self._match(b)
            if f is None:
                f = _Fixture(box=tuple(b), first=ts, last=ts, hits=0)
                self._items.append(f)
            f.last, f.hits, f.held = ts, f.hits + 1, f.held + int(held)
            if alone:
                f.alone += 1
                f.alone_last = ts
                if f.alone_first is None:
                    f.alone_first = ts
            fx, fy = _centre(f.box)
            cx, cy = _centre(b)
            size = max(f.box[2] - f.box[0], f.box[3] - f.box[1], 1.0)
            if max(abs(cx - fx), abs(cy - fy)) > FIXED_MOVE * size:
                f.jumps += 1
        self._items = [f for f in self._items if ts - f.last <= FIXED_FORGET_SEC][-64:]

    def fixed(self, b: _Box) -> bool:
        """``b`` is over something that stays put, not a phone in a hand."""
        f = self._match(b)
        return f is not None and (
            (f.alone >= FIXED_ALONE_HITS and f.alone_first is not None
             and f.alone_last - f.alone_first >= FIXED_ALONE_SPAN)
            or (f.hits >= FIXED_STILL_HITS and f.jumps <= FIXED_JUMPS * f.hits
                and f.held <= FIXED_HELD * f.hits and f.last - f.first >= FIXED_STILL_SEC)
        )


@dataclass
class _PhoneState:
    since: float | None = None
    last_holding: float = 0.0
    last_seen: float = 0.0
    #: First sighting without a phone since they last held one (None: holding).
    empty_since: float | None = None
    alerted: bool = False

    def reset(self) -> None:
        self.since, self.empty_since, self.alerted = None, None, False


class PhoneScenario:
    """Emit an ``on_phone`` event when a track holds a phone for ``phone_sec``."""

    kind: ClassVar[str] = "on_phone"
    forget_after_sec: ClassVar[float] = 60.0

    def __init__(
        self,
        camera: str,
        phone_detector: Callable[["np.ndarray"], list[_Box]],
        phone_sec: float = 300.0,
    ) -> None:
        self.camera = camera
        self._detect = phone_detector
        self.phone_sec = phone_sec
        self._state: dict[int, _PhoneState] = {}

    def holding_for(self, track_id: int, ts: float) -> float | None:
        """Seconds this track has been holding a phone, or ``None``."""
        st = self._state.get(track_id)
        if st is None or st.since is None or self._broken(st, ts):
            return None
        return ts - st.since

    def rearm(self, track_id: int) -> None:
        """This track's alert is still to come (it was not to be sent yet)."""
        st = self._state.get(track_id)
        if st is not None:
            st.alerted = False

    @staticmethod
    def _broken(st: _PhoneState, ts: float) -> bool:
        """The streak is over: seen without a phone, or gone, for too long."""
        if st.empty_since is not None and ts - st.empty_since > PHONE_GRACE_SEC:
            return True
        return ts - st.last_seen > PHONE_ABSENT_GRACE_SEC

    @staticmethod
    def _holds(person_box: _Box, phone_box: _Box) -> bool:
        pcx = (phone_box[0] + phone_box[2]) / 2.0
        pcy = (phone_box[1] + phone_box[3]) / 2.0
        x1, y1, x2, y2 = person_box
        return x1 <= pcx <= x2 and y1 <= pcy <= y2

    def update(
        self, frame: "np.ndarray", tracks: list["Track"], ts: float
    ) -> list[Event]:
        phones = self._detect(frame)
        events: list[Event] = []
        for tr in tracks:
            st = self._state.setdefault(tr.track_id, _PhoneState())
            if st.since is not None and ts - st.last_seen > PHONE_ABSENT_GRACE_SEC:
                st.reset()  # gone too long: a new streak if any
            st.last_seen = ts
            if phones and any(self._holds(tr.box, pb) for pb in phones):
                if st.since is None or self._broken(st, ts):
                    st.since = ts
                    st.alerted = False
                st.empty_since = None
                st.last_holding = ts
                if ts - st.since >= self.phone_sec and not st.alerted:
                    st.alerted = True
                    events.append(
                        Event(
                            kind=self.kind,
                            camera=self.camera,
                            message=(
                                f"Person {tr.track_id} on phone for "
                                f"{int(ts - st.since)}s"
                            ),
                            ts=ts,
                            track_id=tr.track_id,
                            score=1.0,
                            extra={"phone_sec": round(ts - st.since, 1)},
                        )
                    )
            elif st.since is not None:
                if st.empty_since is None:
                    st.empty_since = ts
                if ts - st.empty_since > PHONE_GRACE_SEC:
                    st.reset()
        self._forget(ts)
        return events

    def _forget(self, ts: float) -> None:
        stale = [
            tid
            for tid, st in self._state.items()
            if ts - st.last_seen > self.forget_after_sec
        ]
        for tid in stale:
            del self._state[tid]
