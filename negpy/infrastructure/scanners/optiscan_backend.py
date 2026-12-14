# SPDX-License-Identifier: GPL-3.0-or-later
"""NegPy ``ScannerBackend`` adapter for NordicLab OptiScan 135 (Plustek OpticFilm 135, ``07b3:1422``).

This backend never touches USB. It drives OptiScan's own local HTTP service (the OptiScan 135 app, or
``app/server.py`` from https://github.com/sasha-nordiclab/optiscan135, default http://127.0.0.1:8135), the
same way plusteck_backend.py drives plusteck for the 135i. OptiScan owns the hardware: cold start, holder load,
calibration, the 300 dpi preview that finds the six frames and meters each one, frame-by-frame passes that run
from wherever the holder stands (back and forth, no idle moves), both sensor rows, and eject. This adapter only
translates the ScannerBackend, ScannerSession and RollSession protocols into calls against it.

What comes back is the scanner's linear 16-bit samples of the frame (OptiScan's ``GET /api/scanner/negative``):
the colour rows aligned, the sensor's streaks and bad columns taken out, nothing developed. NegPy does the rest.

Mapping:

- ``dpi`` 3600: both sensor rows averaged into 5184 px (OptiScan's normal scan); 7200: OptiScan's Ultra
  (10368 px across, 7200 along); 1800: the 3600 scan with pairs of lines averaged.
- Each frame is scanned at the exposure the preview advised for it (the longest its film takes in all three
  colours without clipping).
- ``MultiExposureMode.ADAPTIVE``: OptiScan's per-colour passes, more passes at longer exposures for green and
  blue, joined into one. Not at 7200.
- The film side comes from the OptiScan editor (the side of its newest scan).
"""

from __future__ import annotations

import io
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import numpy as np
import tifffile

from negpy.infrastructure.scanners.base import (
    ScannerCapabilities,
    ScannerDevice,
    ScannerSession,
    ScannerUnavailable,
    TransientScanError,
)
from negpy.infrastructure.scanners.params import MultiExposureMode, ScanMode, ScanParams
from negpy.infrastructure.scanners.result import ScanResult
from negpy.infrastructure.scanners.roll import RollPreview
from negpy.kernel.system.i18n import tr
from negpy.kernel.system.logging import get_logger

logger = get_logger(__name__)

ProgressCb = Callable[[float, str], None]

#: OptiScan's own port for the editor with a scanner; NEGPY_OPTISCAN_URL points elsewhere.
DEFAULT_BASE_URL = os.environ.get("NEGPY_OPTISCAN_URL", "http://127.0.0.1:8135")
DEVICE_ID = "optiscan:opticfilm135:local"
MODEL = "OpticFilm 135"

_HTTP_TIMEOUT_S = 30.0
_POLL_INTERVAL_S = 0.5
#: A ceiling, not a bound: a frame at Ultra with OptiScan passes takes minutes, a load waits for the holder.
_JOB_MAX_WAIT_S = 3600.0
#: The holder has six windows.
SLOTS = 6
#: Frame pitch along the holder: 5364 lines of 3600 dpi between frame starts on the preview (OptiScan plan).
FRAME_PITCH_MM = 37.85
PREVIEW_DPI = 300
_DPIS = (1800, 3600, 7200)

_TRANSIENT_HINTS = ("busy", "no data after")


def _caps() -> ScannerCapabilities:
    return ScannerCapabilities(
        ir_channel=False,  # the OpticFilm 135 has no infrared channel
        supported_dpi=_DPIS,
        supported_depths=(16,),
        sources=(ScanMode.TRANSPARENCY,),
        max_area_mm=(36.0, 24.6),  # one window of the holder
        dpi_fixed=True,
        multi_exposure=True,
        multi_exposure_dpi=(1800, 3600),
        adapter_frame_capacity=SLOTS,
        adapter_frame_control=True,
        can_eject=True,
        frame_pitch_mm=FRAME_PITCH_MM,
        strip_pass=True,
    )


def _device() -> ScannerDevice:
    return ScannerDevice(id=DEVICE_ID, vendor="Plustek", model=f"{MODEL} (OptiScan)", capabilities=_caps())


def _safe_progress(progress: ProgressCb | None, value: float, phase: str) -> None:
    if progress is None:
        return
    try:
        progress(max(0.0, min(1.0, float(value))), phase)
    except Exception:
        logger.debug("progress callback raised", exc_info=True)


class OptiscanClient:
    """OptiScan's HTTP API, as this adapter uses it. One instance per backend."""

    def __init__(self, base_url: str = DEFAULT_BASE_URL) -> None:
        self.base_url = base_url.rstrip("/")

    def _open(self, method: str, path: str, body: dict[str, Any] | None = None) -> tuple[int, bytes, Any]:
        data = json.dumps(body).encode() if body is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        request = urllib.request.Request(f"{self.base_url}{path}", data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=_HTTP_TIMEOUT_S) as response:
                return response.status, response.read(), response.headers
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read(), exc.headers
        except urllib.error.URLError as exc:
            raise ScannerUnavailable(
                tr(
                    "OptiScan is not reachable at {value} ({value1}). Start the OptiScan 135 app (or its app/server.py), then retry.",
                    value=self.base_url,
                    value1=exc.reason,
                )
            ) from exc
        except TimeoutError as exc:
            raise TransientScanError(tr("OptiScan did not answer {value} {value1} in time", value=method, value1=path)) from exc

    def json(self, method: str, path: str, body: dict[str, Any] | None = None) -> tuple[int, Any]:
        status, raw, _headers = self._open(method, path, body)
        try:
            return status, json.loads(raw.decode() or "null")
        except ValueError as exc:
            raise RuntimeError(tr("OptiScan answered {value} with no JSON", value=path)) from exc

    def snapshot(self) -> dict[str, Any]:
        status, snap = self.json("GET", "/api/scanner")
        if status != 200 or not isinstance(snap, dict):
            raise RuntimeError(tr("OptiScan's scanner page answered HTTP {value}", value=status))
        return snap

    def job(self, name: str, body: dict[str, Any] | None, progress: ProgressCb | None, cancel: threading.Event) -> dict[str, Any]:
        """Start OptiScan's job `name` and wait until it is done. Returns the last snapshot.

        202: the job was taken. 409: another job runs (worth a retry). The job's own failure comes back in the
        snapshot's "error" once it is idle again."""
        status, snap = self.json("POST", f"/api/scanner/{name}", body if body is not None else {})
        if status == 409:
            raise TransientScanError(tr("OptiScan is busy with another job"))
        if status != 202:
            message = (snap or {}).get("error") if isinstance(snap, dict) else None
            raise RuntimeError(message or tr("OptiScan refused {value} (HTTP {value1})", value=name, value1=status))
        if isinstance(snap, dict) and snap.get("error") and not snap.get("busy"):
            raise RuntimeError(snap["error"].get("text") or str(snap["error"]))  # refused before it started
        return self.wait(progress, cancel)

    def wait(self, progress: ProgressCb | None, cancel: threading.Event) -> dict[str, Any]:
        start = time.monotonic()
        cancelled = False
        while True:
            snap = self.snapshot()
            if not snap.get("busy"):
                break
            if cancel.is_set() and not cancelled:
                self.json("POST", "/api/scanner/cancel", {})  # OptiScan stops the pass and brings the holder home
                cancelled = True
            if time.monotonic() - start > _JOB_MAX_WAIT_S:
                raise RuntimeError(tr("OptiScan's job did not finish within {value:.0f}s", value=_JOB_MAX_WAIT_S))
            _safe_progress(progress, *_fraction(snap))
            time.sleep(_POLL_INTERVAL_S)
        if cancelled or cancel.is_set():
            raise RuntimeError(tr("Scan cancelled"))
        error = snap.get("error")
        if error:
            text = error.get("text") if isinstance(error, dict) else str(error)
            if any(hint in (text or "").lower() for hint in _TRANSIENT_HINTS):
                raise TransientScanError(text)
            raise RuntimeError(text or tr("OptiScan's job failed"))
        return snap

    def plan(self, name: str) -> dict[str, Any]:
        status, plan = self.json("GET", "/api/scanner/plan?" + urllib.parse.urlencode({"scan": name}))
        if status != 200 or not isinstance(plan, dict):
            raise RuntimeError(tr("OptiScan has no plan of the preview {value}", value=name))
        if plan.get("error"):
            raise RuntimeError(plan["error"])
        return plan

    def negative(self, name: str, frame: int) -> np.ndarray:
        query = urllib.parse.urlencode({"scan": name, "frame": frame})
        status, raw, _headers = self._open("GET", f"/api/scanner/negative?{query}")
        if status != 200:
            try:
                message = json.loads(raw.decode()).get("error")
            except (ValueError, AttributeError):
                message = None
            if status == 409:
                raise TransientScanError(message or tr("OptiScan is still writing that scan"))
            raise RuntimeError(
                message or tr("OptiScan has no frame {value} in {value1} (HTTP {value2})", value=frame, value1=name, value2=status)
            )
        return tifffile.imread(io.BytesIO(raw))


def _fraction(snap: dict[str, Any]) -> tuple[float, str]:
    """(fraction, phase) of OptiScan's job under way, from its snapshot."""
    activity = snap.get("activity") or {}
    phase = activity.get("text") or tr("Scanning")
    p = snap.get("pass") or {}
    got, total = p.get("got"), p.get("total")
    if isinstance(got, list):
        got = sum(g for g in got if isinstance(g, (int, float)))
    if isinstance(got, (int, float)) and isinstance(total, (int, float)) and total > 0:
        return float(got) / float(total), phase
    return 0.0, phase


class OptiscanBackend:
    """ScannerBackend for the Plustek OpticFilm 135 through OptiScan's local service.

    Holds the preview the frames are scanned from: its name in OptiScan's scans folder and its plan (where each
    frame lies, the exposure advised for it). A scan with no preview yet makes one first.
    """

    def __init__(self, *, base_url: str = DEFAULT_BASE_URL) -> None:
        self.client = OptiscanClient(base_url)
        self.client.snapshot()  # fail fast with the start hint
        self._lock = threading.Lock()
        self._preview: tuple[str, dict[str, Any]] | None = None

    # ---- devices ----

    def list_devices(self) -> list[ScannerDevice]:
        snap = self.client.snapshot()
        if snap.get("connected") or snap.get("busy"):
            return [_device()]
        # Not connected yet: Connect in OptiScan is cheap (it reads the scanner's state, moves nothing).
        try:
            snap = self.client.job("connect", {}, None, threading.Event())
        except Exception as exc:
            logger.info("OptiScan could not connect to the scanner: %s", exc)
            return []
        return [_device()] if snap.get("connected") else []

    def refresh_devices(self) -> list[ScannerDevice]:
        return self.list_devices()

    def open_session(self, device_id: str) -> ScannerSession:
        self._known(device_id)
        return OptiscanSession(self)

    # ---- the strip ----

    def open_roll(self, device: ScannerDevice, *, dpi: int, film_format: str | None = None, film_type: str = "negative") -> "OptiscanRoll":
        del dpi, film_format, film_type  # the preview is OptiScan's own 300 dpi pass; the holder fixes the format
        self._known(device.id)
        return OptiscanRoll(self)

    def detect_frames(self, device_id: str, *, film_format: str | None = None, film_type: str = "negative") -> int:
        del film_format, film_type
        self._known(device_id)
        _name, plan = self.preview(None, threading.Event(), reuse=True)
        return max((f["number"] for f in plan.get("frames", [])), default=0)

    def preview(self, progress: ProgressCb | None, cancel: threading.Event, *, reuse: bool = False) -> tuple[str, dict[str, Any]]:
        """A 300 dpi pass over the whole holder and its plan; with `reuse` the last one while the holder stays loaded."""
        with self._lock:
            if reuse and self._preview is not None:
                return self._preview
        self._ensure_loaded(progress, cancel)
        # A new strip in OptiScan: the frames scanned next do not add to the scan of the film before.
        status, _snap = self.client.json("POST", "/api/scanner/new-strip", {})
        if status == 409:
            raise TransientScanError(tr("OptiScan is busy with another job"))
        snap = self.client.job("scan", {"dpi": PREVIEW_DPI, "exposure": 1}, progress, cancel)
        folder = snap.get("folder")
        if not folder:
            raise RuntimeError(tr("OptiScan made the preview but did not say where"))
        name = folder.replace("\\", "/").rstrip("/").split("/")[-1]
        plan = self.client.plan(name)
        if not plan.get("frames"):
            raise RuntimeError(tr("No frames were found on the preview: is there film in the holder?"))
        with self._lock:
            self._preview = (name, plan)
        return name, plan

    def _ensure_loaded(self, progress: ProgressCb | None, cancel: threading.Event) -> None:
        snap = self.client.snapshot()
        if snap.get("holder") is True and snap.get("connected"):
            return
        # Prepare: connect, the cold start, then OptiScan waits for the holder to be pushed into the slot.
        _safe_progress(progress, 0.0, tr("Push the film holder into the scanner"))
        snap = self.client.job("prepare", {}, progress, cancel)
        if snap.get("holder") is not True:
            raise RuntimeError(snap.get("message") or tr("The holder is not loaded: push it into the scanner, then preview again."))

    # ---- scanning ----

    def scan(self, device_id: str, params: ScanParams, progress: ProgressCb | None, cancel: threading.Event) -> ScanResult:
        self._known(device_id)
        if params.frame is None:
            raise RuntimeError(tr("The OpticFilm 135 scans the frames of its holder: choose a frame (1 to 6)."))
        dpi = int(params.dpi)
        if dpi not in _DPIS:
            raise RuntimeError(tr("The OpticFilm 135 scans at {value} dpi", value=", ".join(map(str, _DPIS))))
        name, plan = self.preview(progress, cancel, reuse=True)
        numbers = [f["number"] for f in plan["frames"]]
        if params.frame not in numbers:
            raise RuntimeError(tr("The preview found no frame in window {value} of the holder", value=params.frame))
        colours = params.multi_exposure_mode != MultiExposureMode.OFF and dpi != 7200
        picks = [{"exposure": f["advised"] if f["number"] == params.frame else 0, "colours": colours} for f in plan["frames"]]
        body = {"name": name, "frames": picks, "ultra": dpi == 7200, "half": dpi == 1800}
        snap = self.client.job("frames", body, progress, cancel)
        folder = snap.get("folder")
        if not folder:
            raise RuntimeError(tr("OptiScan scanned the frame but did not say where"))
        scanned = folder.replace("\\", "/").rstrip("/").split("/")[-1]
        rgb = self.client.negative(scanned, params.frame)
        _safe_progress(progress, 1.0, tr("Scanning"))
        return ScanResult(rgb=rgb, ir=None, dpi=dpi, device_model=f"Plustek {MODEL} (OptiScan)")

    def eject(self, device_id: str) -> bool:
        self._known(device_id)
        self.client.job("eject", {}, None, threading.Event())
        with self._lock:
            self._preview = None  # another strip may come in
        return True

    def _known(self, device_id: str) -> None:
        if device_id != DEVICE_ID:
            raise RuntimeError(tr("Unknown or disconnected device: {value}", value=device_id))


class OptiscanSession:
    device_id = DEVICE_ID

    def __init__(self, backend: OptiscanBackend) -> None:
        self._backend = backend
        self._closed = False

    def scan(self, params: ScanParams, progress: ProgressCb | None, cancel: threading.Event) -> ScanResult:
        if self._closed:
            raise RuntimeError(tr("Scanner session for {value} is closed", value=self.device_id))
        return self._backend.scan(DEVICE_ID, params, progress, cancel)

    def eject(self) -> bool:
        if self._closed:
            raise RuntimeError(tr("Scanner session for {value} is closed", value=self.device_id))
        self._closed = True
        return self._backend.eject(DEVICE_ID)

    def close(self) -> None:
        self._closed = True

    def __enter__(self) -> "OptiscanSession":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class OptiscanRoll:
    """The holder's six windows, previewed by one 300 dpi pass of OptiScan and cut from it.

    OptiScan finds the frames' edges itself, so boundaries are not nudged here (offset range 0)."""

    slot_count = SLOTS
    offset_range = (0.0, 0.0)
    supports_single_slot_preview = False

    def __init__(self, backend: OptiscanBackend) -> None:
        self._backend = backend

    def preview(
        self, slots: Iterable[int], *, cancel: threading.Event, progress: Callable[..., None] | None = None
    ) -> Iterator[RollPreview]:
        wanted = list(slots)
        name, plan = self._backend.preview(progress, cancel)
        found = {f["number"] for f in plan.get("frames", [])}
        for slot in wanted:
            if cancel.is_set():
                return
            if slot not in found:
                yield RollPreview(slot=slot, error=tr("No frame found in window {value} of the holder", value=slot))
                continue
            try:
                yield RollPreview(slot=slot, rgb=self._backend.client.negative(name, slot))
            except Exception as exc:  # one bad slot must not cost the rest
                yield RollPreview(slot=slot, error=str(exc))

    def set_offset(self, slot: int, offset: float) -> None:
        del slot, offset

    def approve(self, slot: int) -> None:
        del slot

    def close(self) -> None:
        pass
