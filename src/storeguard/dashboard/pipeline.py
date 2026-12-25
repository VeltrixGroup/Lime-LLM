"""Dashboard session: decode a video, run PersonTracker, expose MJPEG frames."""

from __future__ import annotations

import base64
import queue
import threading
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np
from rich.console import Console

from storeguard.actions.shared import get_action_model
from storeguard.config import ActionCfg, DetectorCfg
from storeguard.dashboard.context import (
    COLOR_ALERT,
    COLOR_CASHIER,
    COLOR_STAFF,
    COLOR_VISITOR,
    COLOR_WARN,
    KIND_TITLES,
    StoreContext,
    fmt_duration,
    mmss,
)
from storeguard.dashboard.payment import PaymentStatusTracker
from storeguard.detector import PersonTracker
from storeguard.faces import MATCH_MIN_QUALITY, PHONE_CONF, PHONE_MEMORY_SEC
from storeguard.geometry import Zone
from storeguard.hard_frames import HardFrameCollector
from storeguard.reid import CameraIdentities, IdentityRegistry
from storeguard.scenarios.exit_no_pay import ExitNoPayScenario
from storeguard.scenarios.idle import IdleScenario
from storeguard.scenarios.phone import PhoneFixtures, PhoneScenario
from storeguard.staff import Observation, zone_kind
from storeguard.stream import VideoStream, min_frame_gap
from storeguard.types import Event, Track

# BGR colors
_COLOR_BOX = (80, 220, 60)
_COLOR_PAID = (80, 220, 60)  # green
_COLOR_NOT_PAID = (60, 60, 255)  # red
_COLOR_ZONE = (0, 200, 255)

#: Cameras commonly stream well above what a grid tile (or even an expanded
#: single view) needs on screen. JPEG-encoding the full source resolution for
#: every processed frame, on every camera thread, is real CPU cost that adds
#: up fast with several cameras running at once — downscale before encoding.
_PREVIEW_MAX_WIDTH = 960

#: Live cameras are shown at most this many frames per second. A 25 fps camera
#: would otherwise be resized, drawn and JPEG-encoded 25 times a second per
#: camera, though nobody sees the difference past ~12 fps in a browser tile.
_PREVIEW_MAX_FPS = 12
_PREVIEW_MIN_GAP = min_frame_gap(_PREVIEW_MAX_FPS)

#: JPEG quality of the preview-size frames kept for evidence clips (and sent,
#: as they are, to the cabinet's live view).
_FRAME_JPEG_QUALITY = 85

#: Widest picture sent for the camera someone is zooming into in the cabinet
#: (the normal live picture is :data:`_PREVIEW_MAX_WIDTH` wide). 4 MP cameras
#: (2560 px) go out at their own resolution; bigger ones are scaled to this.
_ZOOM_MAX_WIDTH = 2560

#: A camera shown as a small tile in the cabinet gets a thumbnail this wide,
#: a couple of times a second, instead of the full preview picture: a tenth
#: of the bytes, and the browser has far less to decode.
_THUMB_WIDTH = 320
_THUMB_JPEG_QUALITY = 70
_THUMB_MIN_GAP = 0.4

#: Frame rate the frame-counted settings were tuned at (track_buffer, the
#: action model's clip stride). With ``DetectorCfg.max_fps`` a live camera
#: is analysed less often, so those counts are scaled to mean the same time.
_NOMINAL_CAMERA_FPS = 25.0


#: Idle cameras (``DetectorCfg.skip_idle``). A camera with nobody in view and
#: nothing moving for this long stops going through the detector on every
#: frame...
_IDLE_AFTER_SEC = 3.0
#: ...and is looked at once in this long instead, in case the motion check
#: missed someone (far away, low contrast).
_IDLE_CHECK_SEC = 1.0


class MotionGate:
    """Did anything change in the picture? A cheap check on a tiny grey copy.

    Each frame is compared with a slowly updated average of the recent ones,
    so sensor noise and compression flicker (averaged away, and well under
    :attr:`threshold`) don't count, while a person walking in changes far
    more than :attr:`min_pixels`. It errs towards "moved": a missed person
    costs an alert, a false "moved" only a detector pass.
    """

    #: Size of the grey copy the comparison runs on.
    size: tuple[int, int] = (320, 180)
    #: Grey levels a pixel must differ by to count as changed.
    threshold: int = 15
    #: Changed pixels (of 57 600) that count as movement.
    min_pixels: int = 20
    #: Share of each new frame blended into the average. At 0.1 the place
    #: where somebody just stood stops counting as "changed" after ~2 s.
    blend: float = 0.1

    def __init__(self) -> None:
        self._average: np.ndarray | None = None

    def moved(self, image: np.ndarray) -> bool:
        """True if ``image`` (BGR) differs from the recent average; updates it."""
        grey = cv2.cvtColor(
            cv2.resize(image, self.size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
        )
        grey = cv2.blur(grey, (3, 3))
        if self._average is None:
            self._average = grey.astype(np.float32)
            return True
        diff = cv2.absdiff(grey, cv2.convertScaleAbs(self._average))
        changed = cv2.countNonZero(cv2.threshold(diff, self.threshold, 255, cv2.THRESH_BINARY)[1])
        cv2.accumulateWeighted(grey, self._average, self.blend)
        return changed >= self.min_pixels


def _thumbnail(image: np.ndarray) -> np.ndarray:
    """``image`` scaled down to :data:`_THUMB_WIDTH` (unchanged if already small)."""
    h, w = image.shape[:2]
    if w <= _THUMB_WIDTH:
        return image
    return cv2.resize(
        image, (_THUMB_WIDTH, max(1, round(h * _THUMB_WIDTH / w))), interpolation=cv2.INTER_AREA
    )


#: Errors of one frame that the next good frame clears.
_TRANSIENT_ERRORS = ("detection error", "processing error", "pocket detection failed",
                     "take_cash detection failed")


def _encode_jpeg(image: np.ndarray, quality: int = _FRAME_JPEG_QUALITY) -> bytes | None:
    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return buf.tobytes() if ok else None


class JpegFrames(Sequence):
    """Frames kept as JPEG bytes; each one is decoded only when it is read.

    The evidence ring holds the last ~15 s of every camera. As raw images
    that was ~600 MB of RAM per camera, all the time, for clips that are
    written a few times a day; as JPEG it is ~20 MB. Reads like a list of BGR
    frames, so the clip writer needs no changes.
    """

    def __init__(self, jpegs: list[bytes]) -> None:
        self._jpegs = jpegs

    def __len__(self) -> int:
        return len(self._jpegs)

    def __getitem__(self, index):  # noqa: ANN001, ANN204 — int or slice, like a list
        if isinstance(index, slice):
            return JpegFrames(self._jpegs[index])
        return cv2.imdecode(np.frombuffer(self._jpegs[index], dtype=np.uint8), cv2.IMREAD_COLOR)


def _resize_for_preview(frame: np.ndarray) -> np.ndarray:
    """Downscale ``frame`` for the live preview stream if it's wider than needed.

    Runs after detection, on the frame about to be annotated for display —
    never on what the tracker sees.
    """
    h, w = frame.shape[:2]
    if w <= _PREVIEW_MAX_WIDTH:
        return frame
    scale = _PREVIEW_MAX_WIDTH / w
    return cv2.resize(
        frame, (_PREVIEW_MAX_WIDTH, round(h * scale)), interpolation=cv2.INTER_AREA
    )

def _scale_tracks(tracks: list[Track], scale: float) -> list[Track]:
    """Tracks with boxes scaled by ``scale`` (for drawing on the preview)."""
    if scale == 1.0:
        return tracks
    return [
        Track(track_id=t.track_id, box=tuple(v * scale for v in t.box), conf=t.conf)  # type: ignore[arg-type]
        for t in tracks
    ]


#: Ready tracks are re-classified on every Nth processed frame only (their
#: 16-frame clips barely change between neighbouring frames).
_ACTION_CLASSIFY_EVERY = 4


def _scaled(count: int, rate: float) -> int:
    """A frame count tuned for every frame, for a camera analysed at ``rate``."""
    return max(1, round(count * rate))


def build_action_scenarios(
    camera: str, zones: list[Zone], action: ActionCfg | None, rate: float = 1.0,
    *, pose: bool = False, camera_id: str | None = None,
) -> list:
    """``pocket`` / ``take_cash`` scenarios for one live camera, if a model exists.

    Live-view cameras come from the cabinet with zones but no scenario list,
    so which detections apply is decided from the zones:

    * ``pocket`` (hide an item in a pocket / bag) — on cameras with a
      ``shelf*`` zone (only people there are checked), or with no zones at all
      (everyone is checked);
    * ``take_cash`` (cash out of the register) — only on cameras with a
      ``register*`` zone, so ordinary shoppers are never classified as that.

    ``rate`` is how often this camera is analysed compared to every frame
    (0.5 = every second frame): the clip stride and the classify interval are
    counted in analysed frames, so they shrink with it and a clip still covers
    the same stretch of time the model was trained on.

    With ``pose`` (the detector gives body keypoints) ``pocket`` comes from
    the shelf behaviour check instead (:mod:`storeguard.behavior`): hands at
    the ``shelf*`` zones, no ``models/action.pt`` needed — but only on cameras
    with a shelf zone.

    Otherwise returns ``[]`` when ``models/action.pt`` (``action.weights``) is
    missing; the model is loaded once per process and shared by all cameras.
    """
    has_shelf = any(z.name.lower().startswith("shelf") for z in zones)
    has_register = any(z.name.lower().startswith("register") for z in zones)
    want_pocket = has_shelf or not zones
    scenarios: list = []
    if pose and has_shelf:
        from storeguard.behavior import ShelfBehaviorScenario, shared_log

        scenarios.append(ShelfBehaviorScenario(
            camera, zones, camera_id=camera_id, log=shared_log(),
            score_every=_scaled(ShelfBehaviorScenario.score_every, rate),
        ))
        want_pocket = False
    if action is None or not (want_pocket or has_register):
        return scenarios
    model = get_action_model(action.weights)
    if model is None:
        return scenarios

    from storeguard.actions.clipbuffer import ClipBuffer
    from storeguard.scenarios.cashier import CashierScenario
    from storeguard.scenarios.pocket import PocketScenario

    def buf() -> ClipBuffer:
        # One buffer per scenario: a shared one would be fed twice per frame
        # and its stride would silently halve.
        return ClipBuffer(
            clip_len=action.clip_len, stride=_scaled(action.stride, rate), size=action.size
        )

    classify_every = _scaled(_ACTION_CLASSIFY_EVERY, rate)
    if want_pocket:
        scenarios.append(
            PocketScenario(
                camera, model, buf(),
                threshold=action.thresholds.get("pocket", 0.75),
                zones=zones or None,
                classify_every=classify_every,
            )
        )
    if has_register:
        scenarios.append(
            CashierScenario(
                camera, model, buf(),
                threshold=action.thresholds.get("take_cash", 0.80),
                zones=zones,
                classify_every=classify_every,
            )
        )
    return scenarios


#: Serializes YOLO model construction the *first* time a given weights path
#: is loaded in this process, so concurrent sessions can't race to download
#: the same file. Once a path has loaded successfully once, it's known to
#: already be on local disk, so later sessions build their own PersonTracker
#: for it in parallel instead of queueing behind every other camera —
#: connecting N cameras at once used to take roughly N x one model load
#: before the last camera's stream even opened.
_MODEL_INIT_LOCK = threading.Lock()
_weights_loaded: set[str] = set()


def _build_tracker(cfg: DetectorCfg) -> PersonTracker:
    if cfg.model in _weights_loaded:
        return PersonTracker(cfg)
    with _MODEL_INIT_LOCK:
        first_load = cfg.model not in _weights_loaded
        if first_load:
            tracker = PersonTracker(cfg)
            _weights_loaded.add(cfg.model)
            return tracker
    # Another thread finished loading this path while we waited for the
    # lock — it's on disk now, so build our own instance outside the lock
    # rather than holding it for a load that no longer needs protecting.
    return PersonTracker(cfg)


#: Seconds to wait for the first frame of a live source before surfacing a
#: "no video" error to the UI (the worker keeps retrying in the background).
_CONNECT_TIMEOUT_SEC = 10.0

_console = Console(stderr=True)

#: Evidence clips hold this many seconds of buffered frames leading up to a
#: scenario event (e.g. exit_no_pay). Trimmed by timestamp, not frame count,
#: so it holds ~15s of real time regardless of camera fps or the "process
#: every Nth frame" setting.
_CLIP_SECONDS = 15.0
#: Hard cap on buffered frames — a safety valve against unbounded memory if
#: something makes timestamps misbehave (e.g. a stalled/looping source).
_RING_MAX_FRAMES = 450
#: A live camera with no frames for this long raises one "camera_offline".
_OFFLINE_AFTER_SEC = 60.0
#: Show the idle timer on an employee's box after this much stillness.
_IDLE_SHOW_AFTER_SEC = 60.0
#: How often a camera hands the still objects its detector learned to the
#: store's saved state (StoreContext.save_learned writes them).
_STATIC_SAVE_SEC = 60.0
#: After an incident, a better face of the person is still sent this long.
_FACE_LATER_SEC = 120.0
#: Grab a crop of a possible new employee at most this often (seconds).
_CROP_EVERY_SEC = 5.0


def draw_person_overlays(
    frame: np.ndarray,
    tracks: list[Track],
    statuses: dict[int, str] | None = None,
    zones: list[Zone] | None = None,
) -> np.ndarray:
    """Draw boxes, track ids and paid / not-paid labels (and optional zones)."""
    out = frame.copy()
    h, w = out.shape[:2]
    statuses = statuses or {}

    if zones:
        for zone in zones:
            pts = np.array(zone.pixel_points(w, h), dtype=np.int32)
            cv2.polylines(out, [pts], isClosed=True, color=_COLOR_ZONE, thickness=1)
            lx, ly = pts[0]
            cv2.putText(
                out,
                zone.name,
                (int(lx) + 4, max(14, int(ly) - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                _COLOR_ZONE,
                1,
            )

    for tr in tracks:
        x1, y1, x2, y2 = (int(round(v)) for v in tr.box)
        status = statuses.get(tr.track_id, "not paid")
        color = _COLOR_PAID if status == "paid" else _COLOR_NOT_PAID
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"id {tr.track_id}  {status}"
        text_y = max(18, y1 - 8)
        # Dark bar behind text for readability
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(
            out,
            (x1, text_y - th - 4),
            (x1 + tw + 6, text_y + 4),
            (0, 0, 0),
            -1,
        )
        cv2.putText(
            out,
            label,
            (x1 + 3, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )

    n = len(tracks)
    n_paid = sum(1 for t in tracks if statuses.get(t.track_id) == "paid")
    summary = f"{n} people  |  {n_paid} paid  |  {n - n_paid} not paid"
    cv2.putText(
        out,
        summary,
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (180, 255, 120),
        2,
    )
    return out


@dataclass
class PersonStatus:
    """One visible person for the dashboard HUD."""

    track_id: int
    status: str  # "paid" | "not paid"


@dataclass
class SessionStats:
    """Live counters exposed to the dashboard UI."""

    people: int = 0
    fps: float = 0.0
    #: Frames a second the camera itself sends (0 until known).
    camera_fps: float = 0.0
    #: Frames a second that really went through the detector.
    detect_fps: float = 0.0
    #: Frames that went through the detector since this stream was opened
    #: (``frame`` counts all frames handled).
    detected: int = 0
    frame: int = 0
    total_frames: int = 0
    tracks: list[int] = field(default_factory=list)
    people_status: list[PersonStatus] = field(default_factory=list)
    paid: int = 0
    not_paid: int = 0
    running: bool = False
    filename: str = ""
    error: str | None = None


class DetectionSession:
    """One video file or camera URL + its detection worker.

    The worker thread reads frames (file or RTSP), runs :class:`PersonTracker`,
    updates paid / not-paid status from checkout zones, draws overlays and
    stores the latest JPEG for the MJPEG stream endpoint.
    """

    def __init__(
        self,
        session_id: str,
        source: str,
        filename: str,
        detector: DetectorCfg,
        process_every: int = 1,
        loop: bool = True,
        zones: list[Zone] | None = None,
        checkout_dwell_sec: float = 2.0,
        kind: str = "",
        alert_queue: "queue.Queue | None" = None,
        camera_id: str | None = None,
        identities: IdentityRegistry | None = None,
        context: StoreContext | None = None,
        action: ActionCfg | None = None,
        max_fps: float | None = None,
    ) -> None:
        """``max_fps``: this camera's own analysis rate (``None``: ``detector.max_fps``)."""
        self.id = session_id
        self.source = source
        self.filename = filename
        self.kind = kind
        self.detector_cfg = detector
        self.process_every = max(1, int(process_every))
        self._is_url = source.lower().startswith(("rtsp://", "http://", "https://"))
        #: Live cameras are analysed at most ``max_fps`` (else
        #: ``detector.max_fps``) times a second (files: every frame). ``_rate``
        #: is that as a share of a usual 25 fps camera, for settings counted in frames.
        fps = detector.max_fps if max_fps is None else max_fps
        self._max_fps = float(fps) if self._is_url else 0.0
        self._rate = min(1.0, self._max_fps / _NOMINAL_CAMERA_FPS) if self._max_fps > 0 else 1.0
        #: Hard frames for re-training — live cameras only (a looping test
        #: video would just save the same frames again and again).
        self._hard = (
            HardFrameCollector(detector.hard_frames_dir, filename)
            if detector.hard_frames_dir and self._is_url
            else None
        )
        # Live cameras never loop; files may.
        self.loop = False if self._is_url else loop
        self._zones = list(zones or [])
        if context is not None and any(zone_kind(z.name) == "cashier" for z in self._zones):
            context.cashier_zone_cameras.add(filename)
        self._checkout_dwell_sec = checkout_dwell_sec
        #: Cloud camera id (if this session was started from the cabinet), so
        #: a raised event can be attributed to the right camera in the cloud.
        self.camera_id = camera_id

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._jpeg: bytes | None = None
        self._jpeg_seq = 0
        self._frame_ready = threading.Condition(self._lock)
        self._stats = SessionStats(filename=filename)
        self._tracker: PersonTracker | None = None
        #: Global person ids. Shared by every camera connected together, so
        #: one person keeps one id (and one paid status) on all of them; a
        #: standalone session gets a private registry, which still re-joins
        #: a person's id after an occlusion split their track.
        self._own_registry = identities is None and context is None
        if context is None:
            context = StoreContext(
                identities
                or IdentityRegistry(detector.reid_threshold, detector.reid_forget_sec)
            )
        #: Store-wide shared state (ids, staff gallery, rules, stats, live feed).
        self.context = context
        self._registry = context.registry
        self._phone: PhoneScenario | None = None
        #: Phones seen lately (any person's, PHONE_CONF and up): a face on
        #: one is a video, not the person (faces.on_head).
        self._phones_seen: deque[tuple[float, list]] = deque()
        self._phone_ts = 0.0
        #: Card terminal & co. on this camera: phone-like, never in a hand.
        self._fixtures = PhoneFixtures()
        self._people_now: list = []
        self._idle = IdleScenario(filename)
        #: Per-frame overlay data for the cabinet's live view (drawn client-side).
        self._meta: dict = {"people": [], "counts": {"all": 0, "staff": 0, "visitors": 0}}
        self._raw_jpeg: bytes | None = None
        #: Small picture (+ the overlay data of that same frame) for tiles.
        self._thumb_jpeg: bytes | None = None
        self._thumb_meta: dict = self._meta
        self._thumb_seq = 0
        self._last_thumb = 0.0
        #: Viewers that want raw frames + metadata (the cabinet "Камеры онлайн").
        self.meta_viewers = 0
        #: Viewers of the annotated MJPEG / plain WebSocket stream. With none,
        #: the boxes are not drawn and that JPEG is not encoded at all.
        self.jpeg_viewers = 0
        self._last_preview = 0.0
        #: Motion check of an idle-skipping live camera (None: every frame is detected).
        self._gate: MotionGate | None = None
        self._paid_seen: set[int] = set()
        self._announced: set[tuple[str, int]] = set()
        self._crop_at: dict[int, float] = {}
        self._static_saved_at = -1e9
        self._static_loaded = False
        self._offline_reported = False
        self._action_cfg = action
        self._action_scenarios: list = []
        self._last_raw: np.ndarray | None = None
        #: The open stream (live cameras: its newest frame serves snapshots).
        self._stream = None
        self._seen_at: dict[int, float] = {}
        self._identities: CameraIdentities | None = None
        self._payment = PaymentStatusTracker(self._zones, checkout_dwell_sec)
        # Fires once per track on a confirmed shelf-dwell-then-exit-without-
        # paying — a no-op if this camera has no shelf*/exit* zones. Shares
        # checkout_dwell_sec with PaymentStatusTracker above so "paid" means
        # the same thing for the HUD label and for whether an alert fires.
        self._exit_scenario = ExitNoPayScenario(
            filename,
            self._zones,
            checkout_dwell_sec=checkout_dwell_sec,
            is_paid=self._registry.is_paid,
            add_shelf_dwell=self._registry.add_shelf_dwell,
        )
        self._alert_queue = alert_queue
        # (ts, preview-size JPEG) pairs from the last ~_CLIP_SECONDS, for evidence clips.
        self._ring: deque[tuple[float, bytes]] = deque()

    @property
    def stats(self) -> SessionStats:
        with self._lock:
            return SessionStats(
                people=self._stats.people,
                fps=self._stats.fps,
                camera_fps=self._stats.camera_fps,
                detect_fps=self._stats.detect_fps,
                detected=self._stats.detected,
                frame=self._stats.frame,
                total_frames=self._stats.total_frames,
                tracks=list(self._stats.tracks),
                people_status=list(self._stats.people_status),
                paid=self._stats.paid,
                not_paid=self._stats.not_paid,
                running=self._stats.running,
                filename=self._stats.filename,
                error=self._stats.error,
            )

    def set_process_every(self, every: int) -> None:
        self.process_every = max(1, int(every))

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run,
            name=f"dashboard-{self.id}",
            daemon=True,
        )
        self._thread.start()

    def signal_stop(self) -> None:
        """Ask the worker to stop without waiting for it.

        Used to wind down many sessions in parallel: signal them all first,
        then :meth:`stop` each one — total wait is the slowest session, not
        the sum.
        """
        self._stop.set()
        with self._frame_ready:
            self._frame_ready.notify_all()

    def stop(self) -> None:
        self.signal_stop()
        # Copy to a local: two threads may call stop() concurrently (DELETE
        # racing stop-all), and re-reading self._thread across the check and
        # the join would risk a None dereference.
        thread = self._thread
        if thread is not None:
            thread.join(timeout=5.0)
            self._thread = None
        with self._lock:
            self._stats.running = False

    def wait_next_jpeg(self, after_seq: int, timeout: float = 2.0) -> tuple[bytes, int] | None:
        """Wait for a JPEG newer than ``after_seq``. Returns ``(jpeg, seq)`` or None."""
        with self._frame_ready:
            if self._jpeg is not None and self._jpeg_seq > after_seq:
                return self._jpeg, self._jpeg_seq
            self._frame_ready.wait(timeout=timeout)
            if self._jpeg is not None and self._jpeg_seq > after_seq:
                return self._jpeg, self._jpeg_seq
            return None

    def peek_jpeg(self, after_seq: int) -> tuple[bytes, int] | None:
        """Return the latest JPEG if newer than ``after_seq``, without blocking.

        Safe to call from the asyncio event loop (the lock is only held for a
        reference swap): the multi-camera WebSocket endpoint polls this for
        every active session.
        """
        with self._lock:
            if self._jpeg is not None and self._jpeg_seq > after_seq:
                return self._jpeg, self._jpeg_seq
            return None

    def peek_meta(self, after_seq: int) -> tuple[bytes, dict, int] | None:
        """Latest raw JPEG + overlay metadata if newer than ``after_seq``."""
        with self._lock:
            if self._raw_jpeg is not None and self._jpeg_seq > after_seq:
                return self._raw_jpeg, self._meta, self._jpeg_seq
            return None

    def peek_thumb(self, after_seq: int) -> tuple[bytes, dict, int] | None:
        """Latest thumbnail + its overlay metadata if newer than ``after_seq``.

        Thumbnails have their own sequence numbers (they are made a couple of
        times a second, not on every frame).
        """
        with self._lock:
            if self._thumb_jpeg is not None and self._thumb_seq > after_seq:
                return self._thumb_jpeg, self._thumb_meta, self._thumb_seq
            return None

    def _newest_raw(self) -> np.ndarray | None:
        """The newest full-size camera frame, without keeping a copy of our own."""
        raw = self._last_raw
        if raw is None and self._stream is not None:
            # Live camera: the reader thread holds the newest frame anyway.
            raw = getattr(self._stream, "latest_frame", None)
        return raw

    def snapshot(self) -> bytes | None:
        """The newest raw frame as JPEG (the "Снимок" button)."""
        raw = self._newest_raw()
        if raw is not None:
            return _encode_jpeg(raw, 92)
        ring = list(self._ring)
        return ring[-1][1] if ring else None

    def full_jpeg(self) -> bytes | None:
        """The newest frame at up to :data:`_ZOOM_MAX_WIDTH`, for zooming in the cabinet.

        The live picture is only :data:`_PREVIEW_MAX_WIDTH` wide: zoomed in, it
        would be a blur of big pixels. Encoded only while someone zooms into
        this camera (one camera at a time), so the cost stays small.
        """
        raw = self._newest_raw()
        if raw is None:
            return None
        h, w = raw.shape[:2]
        if w > _ZOOM_MAX_WIDTH:
            raw = cv2.resize(
                raw, (_ZOOM_MAX_WIDTH, max(1, round(h * _ZOOM_MAX_WIDTH / w))),
                interpolation=cv2.INTER_AREA,
            )
        return _encode_jpeg(raw, _FRAME_JPEG_QUALITY)

    def recent_frames(self) -> tuple[Sequence[np.ndarray], float | None]:
        """The buffered last ~15 s of frames and their real fps."""
        snapshot = list(self._ring)
        frames = JpegFrames([j for _, j in snapshot])
        fps = None
        if len(snapshot) >= 2 and snapshot[-1][0] > snapshot[0][0]:
            fps = (len(snapshot) - 1) / (snapshot[-1][0] - snapshot[0][0])
        return frames, fps

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _sanitize(self, text: str) -> str:
        """Strip the raw source (which may embed credentials) from a message."""
        if self.source and self.source != self.filename:
            return text.replace(self.source, self.filename)
        return text

    def _append_ring(self, ts: float, jpeg: bytes) -> None:
        """Buffer one processed frame (as JPEG), trimmed to the last ``_CLIP_SECONDS``."""
        self._ring.append((ts, jpeg))
        while len(self._ring) > 1 and (
            ts - self._ring[0][0] > _CLIP_SECONDS or len(self._ring) > _RING_MAX_FRAMES
        ):
            self._ring.popleft()

    def _dispatch_events(self, events: list[Event]) -> None:
        """Hand newly-raised events off to the shared alert delivery queue.

        Snapshots the ring buffer once per call (not per event) and estimates
        the clip's real playback fps from the buffered frames' own
        timestamps, so it plays back at the true speed of the recorded
        moment regardless of camera fps or the "process every Nth frame"
        setting. A full queue drops the oldest pending delivery rather than
        blocking this camera's frame loop.
        """
        if self._alert_queue is None:
            return
        snapshot = list(self._ring)
        # Decoded by the delivery thread while it writes the clip, not here.
        frames = JpegFrames([j for _, j in snapshot])
        fps = None
        if len(snapshot) >= 2:
            duration = snapshot[-1][0] - snapshot[0][0]
            if duration > 0:
                fps = (len(snapshot) - 1) / duration
        for ev in events:
            on_sent = self._add_person(ev)
            item = (ev, frames, fps, self.camera_id, self.context.port, on_sent)
            try:
                self._alert_queue.put_nowait(item)
            except queue.Full:
                try:
                    self._alert_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._alert_queue.put_nowait(item)
                except queue.Full:
                    pass

    def _add_person(self, ev: Event):
        """Who the incident is about: the employee if recognised, and their face.

        Returns what to do once the cloud has the incident: keep sending it a
        better face of the person for :data:`_FACE_LATER_SEC` — the best
        shot often comes after the incident (walking out past the door).
        """
        if ev.track_id is None or ev.track_id < 0:
            return None
        ctx = self.context
        emp_id, _ = ctx.activity.label(ev.track_id)
        if emp_id and not ev.extra.get("employee_id"):
            ev.extra["employee_id"] = emp_id
        if ctx.faces is None:
            return None
        shot = ctx.faces.best(ev.track_id)
        if shot is not None:
            ev.extra["face_jpeg"] = shot.jpeg
            if _recognisable(shot):
                ev.extra["face_embedding"] = shot.embedding
        port, faces, gid, until = ctx.port, ctx.faces, ev.track_id, ev.ts + _FACE_LATER_SEC
        if port is None or not hasattr(port, "set_event_face"):
            return None

        def on_sent(event_id: str) -> None:
            def push(better) -> None:
                vec = better.embedding.tolist() if _recognisable(better) else None
                b64 = base64.b64encode(better.jpeg).decode("ascii")
                threading.Thread(
                    target=_quiet, args=(port.set_event_face, event_id, b64, vec), daemon=True
                ).start()

            faces.watch(gid, until, push)

        return on_sent

    def _analyse_frame(
        self, frame: np.ndarray, tracks: list[Track], ts: float
    ) -> tuple[list[Track], dict[int, str], list[Event], bool]:
        """Everything after detection for one frame: ids, payment, scenarios, overlay.

        Returns the tracks with global ids, paid statuses, new events and
        whether an action scenario failed on this frame (its error stays up).
        """
        assert self._identities is not None
        if self._hard is not None:
            try:  # local tracker ids: a lost-and-found person shows as a switch
                self._hard.consider(frame, tracks, ts)
            except Exception:  # noqa: BLE001 — never stop the camera for this
                pass
        tracks = self._identities.update(frame, tracks, ts)
        statuses = self._payment.update(frame, tracks, ts)
        # Paid anywhere (e.g. at the cashier camera) is paid everywhere.
        for gid, status in statuses.items():
            if status == "paid":
                self._registry.mark_paid(gid)
            elif self._registry.is_paid(gid):
                statuses[gid] = "paid"
        # "Left without paying" is for shoppers: employees restocking shelves
        # and walking out of the door used to raise "Попытка выноса товара".
        # Hiding goods and taking cash are checked for everyone — employees
        # steal too; an employee hiding goods is its own incident type.
        staff = {t.track_id for t in tracks if self.context.activity.is_staff(t.track_id)}
        visitors = [t for t in tracks if t.track_id not in staff]
        new_events = self._exit_scenario.update(frame, visitors, ts)
        failed = False
        for sc in self._action_scenarios:
            try:
                new_events.extend(sc.update(frame, tracks, ts))
            except Exception as exc:  # noqa: BLE001 — never kill the camera
                failed = True
                with self._lock:
                    self._stats.error = f"{sc.kind} detection failed: {exc}"
        for ev in new_events:
            if ev.kind == "pocket" and ev.track_id in staff:
                ev.kind = "staff_conceal"
        new_events += self._analyse(frame, tracks, statuses, ts)
        return tracks, statuses, new_events, failed

    def _diagnose(self, problem: str, placeholder: str) -> None:
        """Replace the generic "no video" error with the reason (in the background).

        Asks the camera directly (see :mod:`storeguard.rtsp_probe`): no
        answer, closed port, wrong login, unknown path, or a codec that can't
        be decoded. Runs off the camera thread — it can take a few seconds —
        and only replaces the error if the camera is still down by then.
        """
        if not self._is_url:
            return

        def run() -> None:
            try:
                from storeguard.rtsp_probe import explain

                reason = self._sanitize(explain(problem, self.source))
            except Exception:  # noqa: BLE001 — a diagnosis must never hurt the camera
                return
            with self._lock:
                if self._stats.error == placeholder:
                    self._stats.error = reason

        threading.Thread(target=run, name=f"diagnose-{self.id}", daemon=True).start()

    def _check_offline(self, now: float, last_frame_wall: float) -> None:
        """One ``camera_offline`` incident after a minute without frames."""
        if self._offline_reported or now - last_frame_wall < _OFFLINE_AFTER_SEC:
            return
        self._offline_reported = True
        self.context.set_camera_online(self.camera_id or self.id, False)
        since = time.strftime("%H:%M", time.localtime(last_frame_wall))
        ev = Event(
            kind="camera_offline",
            camera=self.filename,
            message=f"{self.filename}: нет сигнала с {since}",
            ts=now,
        )
        self.context.add_feed(f"{self.filename} потеряла сигнал", self.filename, COLOR_ALERT, now)
        self._dispatch_events([ev])

    def _phones_also_for_faces(self, scored):
        """The "on the phone" detector, run once at the lower PHONE_CONF: its
        sure phones go to the phone check, all of them to the face check and
        to learning what stays put on the counter (PhoneFixtures)."""
        cfg = getattr(self._tracker, "cfg", None) or self.detector_cfg

        def detect(frame: np.ndarray) -> list[tuple[float, float, float, float]]:
            held = float(cfg.phone_conf)
            rows = scored(frame, min(PHONE_CONF, held))
            boxes = [r[:4] for r in rows]
            self._phones_seen.append((self._phone_ts, boxes))
            self._fixtures.update(boxes, self._people_now, self._phone_ts)
            return [r[:4] for r in rows if r[4] >= held and not self._fixtures.fixed(r[:4])]

        return detect

    def _load_static(self, frame: np.ndarray) -> None:
        """The still objects this camera's detector learned before a restart."""
        load = getattr(self._tracker, "import_static", None)
        boxes = self.context.static_for(self.filename)
        if load is not None and boxes:
            h, w = frame.shape[:2]
            load(boxes, w, h)

    def _analyse(
        self,
        frame: np.ndarray,
        tracks: list[Track],
        statuses: dict[int, str],
        ts: float,
    ) -> list[Event]:
        """Staff recognition, phone/idle, visitor funnel, live feed, overlay data."""
        ctx = self.context
        h, w = frame.shape[:2]
        cam = self.filename
        # Employees and the cashier (whoever works the register, tagged or
        # not) are watched for phone / idle; visitors never are. A cashier
        # only guessed (no zone drawn; stayed put; spot not confirmed yet) is
        # labelled «Кассир?»: her phone is shown on the video, but nothing is
        # alerted until the spot is confirmed, and idle is not watched — the
        # guess picks people who stand still, people outside, by a display.
        watched = {t.track_id for t in tracks
                   if ctx.activity.is_staff(t.track_id)
                   or (ctx.activity.is_cashier(t.track_id) and not ctx.activity.is_guessed_cashier(t.track_id))}
        guessed = {t.track_id for t in tracks
                   if t.track_id not in watched and ctx.activity.is_guessed_cashier(t.track_id)}
        staff_tracks = [t for t in tracks if t.track_id in watched]
        guessed_tracks = [t for t in tracks if t.track_id in guessed]
        # Nobody named them, but they stay like staff: «Сотрудник?», a label only.
        likely = {t.track_id for t in tracks if t.track_id not in watched and t.track_id not in guessed
                  and ctx.activity.is_likely_staff(t.track_id)}
        # Idle is watched for employees and a cashier in a drawn zone; a spot
        # found by itself may be a desk in the back room, where sitting still
        # is the work.
        idle_ids = {t.track_id for t in staff_tracks if not ctx.activity.is_auto_cashier(t.track_id)}
        events: list[Event] = []
        if ts - self._static_saved_at >= _STATIC_SAVE_SEC:
            self._static_saved_at = ts
            export = getattr(self._tracker, "export_static", None)
            if export is not None and w and h:
                ctx.remember_static(cam, export(w, h))

        # Phone / idle thresholds come from the rules.
        self._idle.idle_sec = ctx.idle_sec
        idle_events = self._idle.update(frame, [t for t in staff_tracks if t.track_id in idle_ids], ts)
        phone_events: list[Event] = []
        if self._phone is not None and (staff_tracks or guessed_tracks):
            self._phone.phone_sec = ctx.phone_sec
            self._phone_ts = ts
            self._people_now = [t.box for t in tracks]
            phone_events = [e for e in self._phone.update(frame, staff_tracks + guessed_tracks, ts)
                            if e.track_id not in guessed]
            for t in guessed_tracks:  # alert once she is the cashier for sure
                self._phone.rearm(t.track_id)
        while self._phones_seen and ts - self._phones_seen[0][0] > PHONE_MEMORY_SEC:
            self._phones_seen.popleft()
        phones_seen = [b for _, boxes in self._phones_seen for b in boxes]

        obs: list[Observation] = []
        people: list[dict] = []
        n_staff = 0
        # No «Место кассира» drawn anywhere in the store: the cashier is
        # guessed by staying put (a fallback; a drawn zone is exact).
        auto_cashier = not ctx.cashier_zone_cameras and not any(
            zone_kind(z.name) == "cashier" for z in self._zones)
        for t in tracks:
            gid = t.track_id
            if ctx.faces is not None:
                ctx.faces.offer(cam, gid, frame, t.box, ts, keypoints=t.keypoints, phones=phones_seen)
            emp_id, name = ctx.activity.label(gid)
            self._registry.mark_staff(gid, emp_id is not None or gid in likely)
            cashier = gid in watched and ctx.activity.is_cashier(gid)
            zones = [z.name for z in self._zones if z.contains(t.foot, w, h)]
            phone_for = (self._phone.holding_for(gid, ts)
                         if (self._phone and (gid in watched or gid in guessed)) else None)
            still_for = self._idle.still_for(gid, ts) if gid in idle_ids else None
            idle = still_for is not None and still_for >= _IDLE_SHOW_AFTER_SEC
            crop = None
            area = (t.box[2] - t.box[0]) * (t.box[3] - t.box[1])
            # A crop for «Новые лица»: an unknown person in a staff zone, the
            # cashier found without a zone (guessed ones too), or someone in
            # the store for long (the owner tags who it is).
            if emp_id is None and (any(zone_kind(z) in ("staff", "cashier") for z in zones)
                                   or ctx.activity.wants_crop(gid)):
                if ts - self._crop_at.get(gid, -1e9) >= _CROP_EVERY_SEC:
                    self._crop_at[gid] = ts
                    crop = _crop_jpeg(frame, t.box)
            obs.append(Observation(
                camera=cam,
                gid=gid, zones=zones, paid=statuses.get(gid) == "paid",
                phone=phone_for is not None, idle=idle,
                feature=self._registry.feature(gid), crop_jpeg=crop, area=area,
                pos=(t.foot[0] / w, t.foot[1] / h) if w and h else None,
                auto_cashier=auto_cashier,
            ))
            # overlay label / colour as in the design
            if gid in watched:
                n_staff += 1
                who = _staff_title(name, cashier)
                label, color, rec = who, COLOR_CASHIER if cashier else COLOR_STAFF, False
                name = who
                if phone_for is not None:
                    rec = phone_for >= ctx.phone_sec
                    color = COLOR_ALERT if rec else COLOR_WARN
                    label = f"{label} · телефон {mmss(phone_for)}" + (" · REC" if rec else "")
                    if ("phone", gid) not in self._announced:
                        self._announced.add(("phone", gid))
                        ctx.add_feed(f"{name} взял телефон", cam, COLOR_WARN, ts)
                elif idle:
                    rec = still_for >= ctx.idle_sec
                    color = COLOR_ALERT if rec else COLOR_WARN
                    label = f"{label} · бездействие {mmss(still_for)}" + (" · REC" if rec else "")
                    if ("idle", gid) not in self._announced:
                        self._announced.add(("idle", gid))
                        ctx.add_feed(f"{name} без движения", cam, COLOR_WARN, ts)
                else:
                    self._announced.discard(("phone", gid))
                    self._announced.discard(("idle", gid))
            elif gid in likely:
                n_staff += 1
                label, color, rec = "Сотрудник?", COLOR_STAFF, False
            elif gid in guessed:
                n_staff += 1
                label, color, rec = "Кассир?", COLOR_CASHIER, False
                if phone_for is not None:
                    color = COLOR_WARN
                    label = f"Кассир? · телефон {mmss(phone_for)}"
            else:
                paid = statuses.get(gid) == "paid"
                label = f"Посетитель #{gid} · {round(t.conf * 100)}%" + (" · оплатил" if paid else "")
                color, rec = COLOR_VISITOR, False
            people.append({
                "id": gid,
                "box": [round(t.box[0] / w, 4), round(t.box[1] / h, 4),
                        round((t.box[2] - t.box[0]) / w, 4), round((t.box[3] - t.box[1]) / h, 4)],
                "label": label, "color": color, "rec": rec,
                "kind": ("cashier" if cashier or gid in guessed
                         else "staff" if gid in watched or gid in likely else "visitor"),
            })
            # Served at a register -> POS receipt cross-check: once per person
            # for the whole store, from the camera that sees them at the
            # checkout. A person marked paid elsewhere used to be reported
            # again by every other camera, later and with no register — the
            # receipt check then found nothing and raised a false
            # "товар передан без пробития чека".
            if statuses.get(gid) == "paid" and gid not in self._paid_seen:
                zone = next((z for z in zones if zone_kind(z) == "checkout"), "")
                if zone:
                    self._paid_seen.add(gid)
                    if self._registry.claim_checkout(gid):
                        # "checkout Касса 2" -> "Касса 2" (what the POS calls the register)
                        register = zone.split(" ", 1)[1].strip() if " " in zone else zone
                        ctx.report_checkout(ts, self.camera_id, gid, register)
        ctx.activity.observe(obs, ts)
        for item in ctx.activity.take_feed():
            title = "Посетитель вошёл" if item["kind"] == "enter" else "Посетитель вышел"
            ctx.add_feed(title, item.get("camera") or cam, COLOR_VISITOR, item["ts"])
        # Per-person bookkeeping must not grow forever on a 24/7 camera.
        for t in tracks:
            self._seen_at[t.track_id] = ts
        if len(self._seen_at) > 500:
            old = {g for g, s in self._seen_at.items() if ts - s > 900}
            for g in old:
                self._seen_at.pop(g, None)
                self._paid_seen.discard(g)
                self._crop_at.pop(g, None)
                self._announced.discard(("phone", g))
                self._announced.discard(("idle", g))

        # Someone on the stop-list came in (their face matched).
        if ctx.faces is not None:
            for hit in ctx.faces.take_hits(cam):
                note = f": {hit.note}" if hit.note else ""
                ctx.add_feed(f"Человек из стоп-листа{note}", cam, COLOR_ALERT, ts)
                events.append(Event(
                    kind="stoplist", camera=cam, message=f"Человек из стоп-листа{note}"[:500],
                    ts=hit.ts, track_id=hit.gid, score=hit.similarity,
                    extra={"person_id": str(hit.gid), "stoplist_id": hit.entry_id},
                ))

        # Enrich incidents: Russian text, who, how long.
        for ev in [*phone_events, *idle_events]:
            emp_id, emp_name = ctx.activity.label(ev.track_id)
            cashier = ctx.activity.is_cashier(ev.track_id)
            name = _staff_title(emp_name, cashier)
            dur = ev.extra.get("phone_sec") or ev.extra.get("idle_sec") or 0
            base = "В телефоне" if ev.kind == "on_phone" else "Бездействие"
            # "Кассир в телефоне 5 мин": an untagged cashier has no name to show.
            ev.message = f"{base} {fmt_duration(dur)}" if emp_id else f"{name} {base.lower()} {fmt_duration(dur)}"
            ev.extra.update({"employee_id": emp_id, "duration_sec": dur, "person_id": str(ev.track_id)})
            if cashier:
                ev.extra["role"] = "cashier"
            ctx.add_feed(f"{name} {base.lower()} > {int(dur // 60)} мин — клип отправлен", cam, COLOR_ALERT, ts)
            events.append(ev)
        with self._lock:
            self._meta = {
                "people": people,
                "counts": {"all": len(tracks), "staff": n_staff, "visitors": len(tracks) - n_staff},
                "rec": any(p["rec"] for p in people),
                # Frame width / height: the cabinet sizes its overlay to the
                # picture itself, not to the letterboxed tile around it.
                "ar": round(w / h, 4) if h else 16 / 9,
            }
        return events

    def _run(self) -> None:
        try:
            # track_buffer counts analysed frames: keep it the same in seconds.
            tracker_cfg = self.detector_cfg
            if self._rate < 1.0:
                tracker_cfg = tracker_cfg.model_copy(
                    update={"track_buffer": _scaled(tracker_cfg.track_buffer, self._rate)}
                )
            self._tracker = _build_tracker(tracker_cfg)
            self._tracker.reset()
            self._static_loaded = False
            # Test doubles and older trackers have no ReID model: fall back
            # to colour histograms inside CameraIdentities.
            get_encoder = getattr(self._tracker, "appearance_encoder", None)
            encoder = get_encoder() if get_encoder is not None else None
            self._identities = CameraIdentities(
                self._registry, encoder.encode if encoder is not None else None
            )
            self._action_scenarios = build_action_scenarios(
                self.filename, self._zones, self._action_cfg, self._rate,
                pose=bool(getattr(self._tracker, "has_pose", False)), camera_id=self.camera_id,
            )
            # Idle skipping needs a tracker that can account for skipped
            # frames; files are always analysed frame by frame.
            self._gate = (
                MotionGate()
                if self._is_url and self.detector_cfg.skip_idle and hasattr(self._tracker, "skip")
                else None
            )
            detect_phones = getattr(self._tracker, "detect_phones", None)
            scored = getattr(self._tracker, "detect_phones_scored", None)
            if scored is not None:
                self._phone = PhoneScenario(self.filename, self._phones_also_for_faces(scored))
            elif detect_phones is not None:
                self._phone = PhoneScenario(self.filename, detect_phones)
            self._phones_seen.clear()
            self._fixtures = PhoneFixtures()
            self._payment.reset()
            self._exit_scenario.reset()
            with self._lock:
                self._stats.running = True
                self._stats.error = None

            while not self._stop.is_set():
                if not self._play_once():
                    break
                if not self.loop:
                    break
                self._tracker.reset()
                self._identities.reset()
                if self._own_registry:
                    self._registry.reset()
                    self.context.activity.reset()
                self._payment.reset()
                self._exit_scenario.reset()
                # Ids restart at 1 on the next pass: drop everything keyed by them.
                self._idle = IdleScenario(self.filename)
                if self._phone is not None:
                    self._phone = PhoneScenario(self.filename, self._phone._detect)
                self._paid_seen.clear()
                self._announced.clear()
                self._crop_at.clear()
                self._seen_at.clear()

        except Exception as exc:  # noqa: BLE001 — surface to UI, keep server up
            with self._lock:
                self._stats.error = self._sanitize(str(exc))
                self._stats.running = False
        finally:
            with self._lock:
                self._stats.running = False

    def _play_once(self) -> bool:
        """Decode the source once (or until stop for live URLs)."""
        # Live cameras: always detect on the newest frame instead of working
        # through a backlog that grows whenever detection is slower than the
        # camera (which made the view lag further and further behind).
        # ...and at most max_fps of them a second: analysing every frame of a
        # 25 fps camera doubled the CPU and GPU load for no better tracking.
        stream = VideoStream(self.source, latest_only=self._is_url, max_fps=self._max_fps)
        self._stream = stream
        is_file = stream.is_file and not self._is_url
        src_fps = stream.fps
        frame_delay = 1.0 / src_fps if is_file else 0.0

        # Probe openness: try one read for live; for files VideoStream opens immediately.
        # If the path is bad, first reads return None forever for files.
        with self._lock:
            self._stats.total_frames = 0
            self._stats.frame = 0

        tracks: list[Track] = []
        statuses: dict[int, str] = {}
        self._ring.clear()
        frame_idx = 0
        t_fps = time.monotonic()
        last_active = last_look = t_fps  # idle skipping: a new stream starts awake
        received_at_fps = 0
        detected = detected_total = 0
        t0_wall = time.time()
        play_start = time.monotonic()
        processed = 0
        got_any = False
        connect_error_set = False
        last_frame_wall = time.time()
        last_frame_mono = play_start

        try:
            while not self._stop.is_set():
                t0 = time.monotonic()
                frame = stream.read()
                if frame is None:
                    if is_file:
                        # EOF
                        break
                    self._check_offline(time.time(), last_frame_wall)
                    # Live stream down — wait for reconnect without ending the
                    # session. Never connected, or no picture for a while:
                    # surface an error so a dead camera doesn't look like a
                    # healthy one watching an empty aisle — and find out why.
                    if (
                        not connect_error_set
                        and time.monotonic() - last_frame_mono > _CONNECT_TIMEOUT_SEC
                    ):
                        no_video = f"no video from {self.filename}"
                        with self._lock:
                            self._stats.error = no_video
                        connect_error_set = True
                        self._diagnose(getattr(stream, "problem", ""), no_video)
                    if self._stop.wait(timeout=0.1):
                        break
                    continue

                if connect_error_set:
                    # Recovered — clear the "no video" error (or its diagnosis).
                    with self._lock:
                        self._stats.error = None
                    connect_error_set = False
                got_any = True
                last_frame_wall = time.time()
                last_frame_mono = time.monotonic()
                if self._offline_reported:
                    self._offline_reported = False
                    self.context.add_feed(f"{self.filename}: сигнал восстановлен", self.filename, COLOR_STAFF)
                self.context.set_camera_online(self.camera_id or self.id, True)
                frame_idx += 1
                if is_file:
                    ts = t0_wall + (frame_idx - 1) / src_fps
                else:
                    ts = time.time()

                # This frame at preview size, raw and as JPEG — made once, used
                # by the evidence ring and by the live view.
                small: np.ndarray | None = None
                small_jpeg: bytes | None = None
                every = self.process_every
                if (frame_idx - 1) % every == 0:
                    assert self._tracker is not None and self._identities is not None
                    small = _resize_for_preview(frame)
                    # Nobody in view and nothing moving: the detector looks
                    # only now and then; the frame still counts for tracking,
                    # the evidence ring and the live view as "nobody there".
                    look = True
                    if self._gate is not None:
                        mono = time.monotonic()
                        if self._gate.moved(small):
                            last_active = mono
                        look = (
                            mono - last_active < _IDLE_AFTER_SEC
                            or mono - last_look >= _IDLE_CHECK_SEC
                        )
                    if not self._static_loaded:  # before the first frame makes any track
                        self._static_loaded = True
                        self._load_static(frame)
                    try:
                        if look:
                            tracks = self._tracker.update(frame)
                            if self._gate is not None:
                                last_look = time.monotonic()
                                if getattr(self._tracker, "saw_someone", True):
                                    last_active = last_look
                            detected += 1
                            detected_total += 1
                        else:
                            tracks = self._tracker.skip(frame)
                    except Exception as exc:  # noqa: BLE001
                        if is_file:
                            raise
                        # One bad frame / transient GPU error mustn't end a live camera.
                        with self._lock:
                            self._stats.error = self._sanitize(f"detection error: {exc}")
                        if self._stop.wait(timeout=1.0):
                            break
                        continue
                    try:
                        tracks, statuses, new_events, failed = self._analyse_frame(frame, tracks, ts)
                    except Exception as exc:  # noqa: BLE001
                        if is_file:
                            raise
                        # Same rule as for the detector above: a failure in the
                        # phone pass, ReID, zones or the overlay used to end
                        # this camera's thread for good ("no signal" until a
                        # restart). Skip the frame and carry on.
                        with self._lock:
                            self._stats.error = self._sanitize(f"processing error: {exc}")
                        if self._stop.wait(timeout=1.0):
                            break
                        continue
                    with self._lock:
                        if not failed and self._stats.error and self._stats.error.startswith(
                            _TRANSIENT_ERRORS
                        ):
                            self._stats.error = None
                    # Evidence ring: preview-size JPEGs (see JpegFrames). A
                    # file keeps its newest raw frame for full-quality
                    # snapshots; a live camera's reader already holds it, and
                    # a second 4 MP copy per camera (~11 MB) isn't needed.
                    self._last_raw = frame if is_file else None
                    small_jpeg = _encode_jpeg(small)
                    if small_jpeg is not None:
                        self._append_ring(ts, small_jpeg)
                    if new_events:
                        for ev in new_events:
                            if ev.kind in ("exit_no_pay", "pocket", "take_cash", "staff_conceal"):
                                ev.message = KIND_TITLES[ev.kind]
                                ev.extra.setdefault("person_id", str(ev.track_id))
                                self.context.add_feed(
                                    f"{ev.message} — клип отправлен", self.filename, COLOR_ALERT, ts
                                )
                        self._dispatch_events(new_events)
                    processed += 1
                    now = time.monotonic()
                    dt = now - t_fps
                    if dt >= 0.5:
                        inst_fps = processed / dt
                        detect_fps = detected / dt
                        received = getattr(stream, "received", None)
                        camera_fps = None
                        if received is not None:
                            camera_fps = (received - received_at_fps) / dt
                            received_at_fps = received
                        t_fps = now
                        processed = detected = 0
                        with self._lock:
                            self._stats.fps = round(inst_fps, 1)
                            self._stats.detect_fps = round(detect_fps, 1)
                            if camera_fps is not None:
                                self._stats.camera_fps = round(camera_fps, 1)

                # Preview frames: only what someone is watching, and for live
                # cameras at most _PREVIEW_MAX_FPS. Downscale first, then draw:
                # cheaper than drawing on a multi-megapixel frame, and labels
                # stay readable instead of shrinking along with the picture.
                want_annotated = self.jpeg_viewers > 0
                want_raw = self.meta_viewers > 0
                now_p = time.monotonic()
                encode = (want_annotated or want_raw) and (
                    is_file or now_p - self._last_preview >= _PREVIEW_MIN_GAP
                )
                jpeg = raw_jpeg = thumb_jpeg = None
                if encode:
                    self._last_preview = now_p
                    if small is None:
                        small = _resize_for_preview(frame)
                    if want_annotated:
                        scale = small.shape[1] / frame.shape[1]
                        preview = draw_person_overlays(
                            small,
                            _scale_tracks(tracks, scale),
                            statuses=statuses,
                            zones=self._zones or None,
                        )
                        ok_enc, buf = cv2.imencode(
                            ".jpg", preview, [int(cv2.IMWRITE_JPEG_QUALITY), 80]
                        )
                        jpeg = buf.tobytes() if ok_enc else None
                    if want_raw:
                        raw_jpeg = small_jpeg if small_jpeg is not None else _encode_jpeg(small)
                        if now_p - self._last_thumb >= _THUMB_MIN_GAP:
                            self._last_thumb = now_p
                            thumb_jpeg = _encode_jpeg(_thumbnail(small), _THUMB_JPEG_QUALITY)
                people_status = [
                    PersonStatus(
                        track_id=t.track_id,
                        status=statuses.get(t.track_id, "not paid"),
                    )
                    for t in tracks
                ]
                n_paid = sum(1 for p in people_status if p.status == "paid")
                with self._frame_ready:
                    if jpeg is not None or raw_jpeg is not None:
                        if jpeg is not None:
                            self._jpeg = jpeg
                        if raw_jpeg is not None:
                            self._raw_jpeg = raw_jpeg
                        self._jpeg_seq += 1
                    if thumb_jpeg is not None:
                        self._thumb_jpeg = thumb_jpeg
                        self._thumb_meta = self._meta
                        self._thumb_seq += 1
                    self._stats.people = len(tracks)
                    self._stats.frame = frame_idx
                    self._stats.detected = detected_total
                    self._stats.tracks = [t.track_id for t in tracks]
                    self._stats.people_status = people_status
                    self._stats.paid = n_paid
                    self._stats.not_paid = len(tracks) - n_paid
                    self._frame_ready.notify_all()

                # Let go of this frame before waiting for the next one: the
                # reader thread is already decoding the next 4 MP picture, and
                # holding both kept an extra ~11 MB per camera alive.
                frame = small = None

                if is_file and frame_delay > 0:
                    elapsed = time.monotonic() - t0
                    sleep_for = frame_delay - elapsed
                    if sleep_for > 0 and self._stop.wait(timeout=sleep_for):
                        break
        finally:
            self._stream = None
            stream.release()

        if not got_any:
            with self._lock:
                self._stats.error = f"could not open source: {self.filename}"
            return False
        return True


def _recognisable(shot) -> bool:
    """Good enough to know the person again (a stop-list entry, an employee's face).

    A blurry or turned face still gets a vector, but it matches strangers too
    easily: such an incident keeps the photo only.
    """
    return shot.embedding is not None and shot.quality >= MATCH_MIN_QUALITY


def _quiet(fn, *args) -> None:
    """Call ``fn``; a failure is only logged (it runs off the camera thread)."""
    try:
        fn(*args)
    except Exception as exc:  # noqa: BLE001
        _console.log(f"[yellow]{getattr(fn, '__name__', 'call')} failed: {exc}[/yellow]")


def _staff_title(name: str, cashier: bool) -> str:
    """What the overlay, the live feed and incidents call a watched person."""
    if cashier:
        return f"Кассир · {name}" if name else "Кассир"
    return name or "Сотрудник"


def _crop_jpeg(frame: np.ndarray, box: tuple[float, float, float, float]) -> bytes | None:
    """A small JPEG of one person (for the "Новые лица" cards)."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in box)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 - x1 < 8 or y2 - y1 < 16:
        return None
    crop = frame[y1:y2, x1:x2]
    if crop.shape[0] > 256:
        scale = 256 / crop.shape[0]
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)), 256), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return buf.tobytes() if ok else None
