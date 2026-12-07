"""Edge agent: pull camera config from the cloud, run detection, push events.

Bridges the local detection pipeline (:mod:`storeguard.runner`) to the cloud
control plane (:mod:`storeguard.cloud`): it enrolls with an agent token, pulls
this tenant's cameras + zones, runs the per-camera pipeline, and pushes each
scenario event (plus a short evidence clip) up via the agent API. Only events
and short clips ever leave the store — never the raw video stream — matching
the contract's hybrid Cloud+Edge model.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from rich.console import Console

from storeguard.alerts import dedup_key, write_mp4_clip
from storeguard.cloud.agent_client import CloudClient
from storeguard.config import AppCfg, CameraCfg, DetectorCfg, ZoneCfg
from storeguard.runner import run

if TYPE_CHECKING:
    import numpy as np

    from storeguard.types import Event

_console = Console()


class CloudAlertSink:
    """An ``AlertSink``-compatible sink that pushes events + clips to the cloud.

    Duck-typed to :class:`storeguard.alerts.AlertSink`: the runner's delivery
    thread calls ``handle(event, frames, fps)``. Applies the same per-
    ``(camera, kind, person)`` min-gap as the local sink so a burst can't spam the
    cloud, then sends the event metadata and uploads a short clip.

    Nothing is lost while the cloud can't be reached: an event (and its clip)
    that fails to go out is parked in ``outbox_dir`` and re-sent every
    :attr:`retry_every_sec`, oldest first. Before, an internet outage at the
    store lost every incident for good, and a failed clip upload deleted the
    only copy of the clip.
    """

    min_gap_sec = 10.0
    clip_fps = 10.0
    retry_every_sec = 30.0

    def __init__(
        self,
        client: CloudClient,
        camera_ids: dict[str, str],
        clip_dir: str | None = None,
        outbox_dir: str | Path | None = None,
        start_retry: bool = True,
    ) -> None:
        self._client = client
        self._camera_ids = camera_ids  # camera name -> cloud camera id
        self._last_sent: dict[tuple, float] = {}
        self._lock = threading.Lock()
        self._clip_dir = Path(clip_dir or tempfile.mkdtemp(prefix="storeguard-agent-"))
        self._outbox = Path(outbox_dir) if outbox_dir is not None else Path("data") / "agent_outbox"
        self._outbox_lock = threading.Lock()
        self._stop = threading.Event()
        if start_retry:
            threading.Thread(target=self._retry_loop, name="agent-outbox", daemon=True).start()

    def handle(
        self, event: "Event", frames: list["np.ndarray"], fps: float | None = None
    ) -> None:
        with self._lock:
            key = dedup_key(event)
            last = self._last_sent.get(key)
            if last is not None and event.ts - last < self.min_gap_sec:
                return
            self._last_sent[key] = event.ts

        payload = {
            "kind": event.kind,
            "message": event.message,
            "camera_id": self._camera_ids.get(event.camera),
            "person_id": (event.extra or {}).get("person_id"),
            "track_id": event.track_id,
            "score": event.score,
            "ts": datetime.fromtimestamp(event.ts).astimezone().isoformat(),
        }
        clip_path: Path | None = None
        if frames:
            self._clip_dir.mkdir(parents=True, exist_ok=True)
            clip_path = self._clip_dir / f"{event.kind}_{int(event.ts)}_{uuid.uuid4().hex[:6]}.mp4"
            if not write_mp4_clip(clip_path, frames, fps, fallback_fps=self.clip_fps):
                clip_path = None
        ok, event_id = self._send(payload, clip_path, None)
        if ok:
            if clip_path is not None:
                clip_path.unlink(missing_ok=True)
        else:
            self._park(payload, clip_path, event_id)

    # -- delivery ---------------------------------------------------------

    def _send(
        self, payload: dict, clip_path: Path | None, event_id: str | None
    ) -> tuple[bool, str | None]:
        """Send the event (unless already sent: ``event_id``), then its clip."""
        try:
            if event_id is None:
                created = self._client.send_event(payload["kind"], **{
                    k: v for k, v in payload.items() if k != "kind"
                })
                if not created:
                    return True, None  # the store turned this incident type off
                event_id = created["id"]
            if clip_path is not None and clip_path.is_file():
                self._client.upload_clip(event_id, clip_path)
        except Exception as exc:  # noqa: BLE001 - delivery must never crash the pipeline
            _console.log(
                f"[yellow]CloudAlertSink: {payload['kind']} not delivered yet ({exc}); "
                "kept to send again.[/yellow]"
            )
            return False, event_id
        return True, event_id

    def _park(self, payload: dict, clip_path: Path | None, event_id: str | None) -> None:
        """Keep an undelivered event (and its clip) on disk for :meth:`retry_pending`."""
        with self._outbox_lock:
            item = self._outbox / f"{int(time.time() * 1000):015d}-{uuid.uuid4().hex[:6]}"
            item.mkdir(parents=True, exist_ok=True)
            if clip_path is not None and clip_path.is_file():
                shutil.move(str(clip_path), item / "clip.mp4")
            (item / "event.json").write_text(
                json.dumps({"payload": payload, "event_id": event_id}, ensure_ascii=False),
                encoding="utf-8",
            )

    def pending(self) -> int:
        """Events waiting in the outbox."""
        return len(list(self._outbox.glob("*/event.json"))) if self._outbox.is_dir() else 0

    def retry_pending(self) -> int:
        """Re-send parked events, oldest first; stop at the first failure. Returns sent."""
        sent = 0
        with self._outbox_lock:
            items = sorted(p.parent for p in self._outbox.glob("*/event.json")) if self._outbox.is_dir() else []
        for item in items:
            try:
                data = json.loads((item / "event.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                shutil.rmtree(item, ignore_errors=True)
                continue
            clip = item / "clip.mp4"
            ok, event_id = self._send(data["payload"], clip if clip.is_file() else None, data.get("event_id"))
            if not ok:
                if event_id and event_id != data.get("event_id"):
                    data["event_id"] = event_id  # the event got through; only the clip is left
                    (item / "event.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
                break  # the cloud is still unreachable: try again later
            shutil.rmtree(item, ignore_errors=True)
            sent += 1
        return sent

    def _retry_loop(self) -> None:
        while not self._stop.wait(self.retry_every_sec):
            try:
                sent = self.retry_pending()
                if sent:
                    _console.log(f"[green]CloudAlertSink: delivered {sent} queued event(s).[/green]")
            except Exception as exc:  # noqa: BLE001
                _console.log(f"[yellow]CloudAlertSink: outbox retry failed: {exc}[/yellow]")

    def close(self) -> None:
        self._stop.set()


def build_appcfg(
    cloud_cameras: list[dict],
    device: str = "auto",
    process_every: int | None = None,
) -> AppCfg:
    """Turn the cloud's camera list into an :class:`AppCfg` for the runner.

    Each camera runs ``idle`` and ``on_phone`` (employee monitoring), plus
    ``exit_no_pay`` when it has zones, plus ``pocket`` and ``cashier`` (the
    runner skips those if the action model isn't present). ``on_phone`` adds a
    second forward pass per frame; per-camera scenario selection is a future
    refinement once cameras carry roles.
    """
    cam_cfgs: list[CameraCfg] = []
    for c in cloud_cameras:
        zones = [
            ZoneCfg(name=z["name"], points=[tuple(p) for p in z["points"]])
            for z in c.get("zones", [])
        ]
        scenarios = (
            (["exit_no_pay"] if zones else [])
            + ["pocket", "cashier"]
            + ["idle", "on_phone"]
        )
        cam_cfgs.append(
            CameraCfg(
                name=c["name"], source=c["source"], scenarios=scenarios, zones=zones
            )
        )
    pe = process_every or (cloud_cameras[0].get("process_every", 1) if cloud_cameras else 1)
    return AppCfg(
        cameras=cam_cfgs,
        detector=DetectorCfg(device=device),
        process_every=max(1, int(pe)),
    )


def run_edge_agent(
    server: str,
    token: str,
    device: str = "auto",
    process_every: int | None = None,
) -> None:
    """Enroll, pull config, and run detection — pushing events to the cloud.

    Blocks (one worker thread per camera) until Ctrl+C. Live cameras run
    forever; the runner reconnects dropped streams on its own.
    """
    client = CloudClient(server, token)
    # The cloud may be unreachable when the store PC boots (internet still
    # down): keep trying instead of exiting with nobody to restart us.
    delay = 10.0
    while True:
        try:
            hb = client.heartbeat()
            cfg_data = client.get_config()
            break
        except Exception as exc:  # noqa: BLE001
            _console.print(
                f"[yellow]Cloud not reachable ({exc}); trying again in {delay:.0f} s "
                "(Ctrl+C to stop).[/yellow]"
            )
            time.sleep(delay)
            delay = min(300.0, delay * 2)
    _console.print(f"[green]Enrolled[/green] — tenant {hb.get('tenant_id')}")

    all_cams = cfg_data.get("cameras", [])
    id_by_name = {c["name"]: c["id"] for c in all_cams}
    enabled = [c for c in all_cams if c.get("enabled", True)]
    if not enabled:
        _console.print(
            "[yellow]No enabled cameras in the cloud config — nothing to run. "
            "Add cameras in the cabinet, then restart the agent.[/yellow]"
        )
        return
    _console.print(
        f"[bold]{cfg_data.get('tenant_name')}[/bold] — running "
        f"{len(enabled)} camera(s); events → cloud"
    )

    app = build_appcfg(enabled, device=device, process_every=process_every)
    sink = CloudAlertSink(client, id_by_name)
    run(app, sink=sink)
