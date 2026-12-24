"""Pace one live viewer's frames to what their network carries.

A viewer far from the store (Tailscale relayed abroad: ~1 Mbit/s) cannot take
the 12 fps, 960 px picture plus the tiles (~15 Mbit/s). Sent anyway, the frames
pile up in socket buffers and the picture runs seconds, then minutes, behind.

A page that asks for it (``?flow=1``) acknowledges every binary message with
``{"ack": <messages received>}``. The server then keeps at most
:data:`BIG_IN_FLIGHT` big-picture frames unacknowledged and fits tiles into
what is left, so the picture stays about one round trip behind live and the
frame rate drops to what the link carries instead.

When most big-picture frames are skipped anyway, that viewer gets a lighter
picture (:data:`LIGHT_WIDTH` px, quality :data:`LIGHT_QUALITY`) and tiles less
often, until a later probe shows the full picture fits again.
"""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np

#: Big-picture frames sent but not yet acknowledged. Two keep a link with a
#: long round trip busy; the picture is then at most two frames behind.
BIG_IN_FLIGHT = 2
#: Tiles go out only while less than this (or one big frame, if larger) is in
#: flight: the big picture always finds the link free.
TILE_ROOM_MIN = 48 * 1024

#: How often the share of skipped big-picture frames is judged.
EVAL_SEC = 3.0
#: Fewer frames than this in a period say nothing (camera slow or paused).
MIN_FRAMES = 4
#: Delivered under this share of the camera's frames: the link is too slow.
SLOW_RATIO = 0.6
#: Delivered at least this share on the light picture: try the full one again.
CLEAR_RATIO = 0.95
#: First wait before trying the full picture again; doubled after each probe
#: that fails, up to the maximum, and reset once the full picture holds.
PROBE_MIN_SEC = 20.0
PROBE_MAX_SEC = 300.0
PROBE_HOLD_SEC = 30.0

#: The light picture: ~40 KB instead of ~120-160 KB per frame on store cameras.
LIGHT_WIDTH = 640
LIGHT_QUALITY = 70
#: Zoomed in on a slow link: sharp enough to zoom, a third of the bytes.
LIGHT_ZOOM_WIDTH = 1600
#: Seconds between tile thumbnails on the light picture (instead of 2 a second).
LIGHT_TILE_GAP = 5.0


class LinkPacer:
    """Flow control and picture size for one viewer's socket.

    Used from a single asyncio task pair (sender and receiver of the same
    socket), so it needs no lock.
    """

    def __init__(self) -> None:
        #: Send the light picture (the link can't carry the full one).
        self.light = False
        self.inflight_bytes = 0
        self._sent = 0  # binary messages sent so far
        self._inflight: deque[tuple[int, int, bool]] = deque()  # (number, bytes, big)
        self._big_inflight = 0
        self._last_big = 0
        self._focus: str | None = None
        self._seen = 0
        self._produced = 0  # big-picture frames the camera made this period
        self._delivered = 0  # ...and how many of them went out
        self._eval_at: float | None = None
        self._switched_at = -1e9
        self._probed_at = -1e9
        self._probe_wait = PROBE_MIN_SEC

    # ---- flow control ----

    def on_ack(self, received: int) -> None:
        """The page has received ``received`` binary messages so far."""
        while self._inflight and self._inflight[0][0] <= received:
            _, size, big = self._inflight.popleft()
            self.inflight_bytes -= size
            if big:
                self._big_inflight -= 1

    def big_room(self) -> bool:
        return self._big_inflight < BIG_IN_FLIGHT

    def tile_room(self, size: int) -> bool:
        if not self._inflight:
            return True
        return self.inflight_bytes + size <= max(self._last_big, TILE_ROOM_MIN)

    def on_send(self, size: int, big: bool) -> None:
        self._sent += 1
        self._inflight.append((self._sent, size, big))
        self.inflight_bytes += size
        if big:
            self._big_inflight += 1
            self._last_big = size

    # ---- picture size ----

    def frame_ready(self, session_id: str, seq: int) -> None:
        """The big-picture camera has frames up to ``seq`` (sequence numbers
        count every frame it made, so the gaps are the skipped ones)."""
        if session_id != self._focus:
            self._focus, self._seen = session_id, seq - 1
        if seq > self._seen:
            self._produced += seq - self._seen
            self._seen = seq

    def delivered(self) -> None:
        """A big-picture frame went out."""
        self._delivered += 1

    def tick(self, now: float) -> None:
        """Every :data:`EVAL_SEC`: switch to the light picture or try the full one."""
        if self._eval_at is None:
            self._eval_at = now
            return
        if now - self._eval_at < EVAL_SEC:
            return
        produced, delivered = self._produced, self._delivered
        self._produced = self._delivered = 0
        self._eval_at = now
        if produced < MIN_FRAMES:
            return
        ratio = delivered / produced
        if not self.light:
            if ratio < SLOW_RATIO:
                if now - self._probed_at < PROBE_HOLD_SEC:
                    # Just tried the full picture and it didn't fit: wait longer.
                    self._probe_wait = min(self._probe_wait * 2, PROBE_MAX_SEC)
                self.light, self._switched_at = True, now
            elif now - self._probed_at >= PROBE_HOLD_SEC:
                self._probe_wait = PROBE_MIN_SEC
        elif ratio >= CLEAR_RATIO and now - self._switched_at >= self._probe_wait:
            self.light, self._probed_at = False, now


def lighter_jpeg(jpeg: bytes, width: int, quality: int = LIGHT_QUALITY) -> bytes:
    """``jpeg`` at most ``width`` px wide and at ``quality``; as it is if that
    wouldn't make it smaller (or it doesn't decode)."""
    image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return jpeg
    h, w = image.shape[:2]
    if w > width:
        image = cv2.resize(
            image, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA
        )
    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return buf.tobytes() if ok and len(buf) < len(jpeg) else jpeg
