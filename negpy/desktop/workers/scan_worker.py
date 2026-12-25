from negpy.kernel.system.i18n import tr
import dataclasses
import threading
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot

from negpy.desktop.power_assertion import acquire_unattended_power_assertion
from negpy.infrastructure.scanners.base import ScannerDevice, ScannerUnavailable, StripReturned
from negpy.infrastructure.scanners.params import ScanParams
from negpy.services.scanning.service import ScannerService
from negpy.kernel.system.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class ScanRequest:
    device_id: str
    params: ScanParams
    output_folder: str
    filename_pattern: str
    output_format: str  # one of settings.OUTPUT_FORMATS
    as_roll: bool = False
    roll_name: str = ""  # the frame's capture roll, for {{ roll }} in export file names
    # The film type the user picked, for the frames this scan writes; "" where the device takes none.
    film_type: str = ""


@dataclass(frozen=True)
class RollPreviewRequest:
    """Preview a set of strip slots. Offsets are fractions of one frame pitch, raw —
    the session clamps them and reports back what it reached."""

    device: ScannerDevice
    slots: tuple[int, ...]
    dpi: int
    offsets: dict[int, float] = field(default_factory=dict)
    # Frame length for a transport that measures the strip and cannot infer the format, and
    # what is on the film, which decides which way its frame boundaries read.
    film_format: str | None = None
    film_type: str = "negative"


@dataclass(frozen=True)
class PrescanRequest:
    """One low-DPI full-window color preview for crop setup (no file write)."""

    device_id: str
    prescan_dpi: int


@dataclass(frozen=True)
class BatchRequest:
    """Scan an explicit set of frames, one SANE session each, frame-numbered output."""

    device_id: str
    params: ScanParams  # base; frame + window + offset overridden per iteration
    output_folder: str
    filename_pattern: str
    output_format: str
    # Empty means every frame the transport finds on the loaded film, for one that measures it
    # rather than counting slots.
    frames: tuple[int, ...]
    frame_windows: dict[int, tuple[float, float, float, float]] = field(default_factory=dict)
    # Feed-axis drift (mm/frame): frame N scans at frame_offset_mm + (N-1) * modifier,
    # floored at 0.
    frame_offset_modifier_mm: float = 0.0
    # Per-frame correction (mm) on top of that ramp; an absent key means none.
    frame_offsets: dict[int, float] = field(default_factory=dict)
    eject_when_done: bool = True
    as_roll: bool = False
    roll_name: str = ""
    film_type: str = ""  # as ScanRequest.film_type


@dataclass(frozen=True)
class MeterRequest:
    """Meter one frame for the exposure lock. `params.frame` is the frame; nothing is written."""

    device_id: str
    params: ScanParams
    # The batch's drift and per-frame corrections, so the metered film is the film it scans.
    frame_offset_modifier_mm: float = 0.0
    frame_offsets: dict[int, float] = field(default_factory=dict)


def frame_offset_mm(base_mm: float, modifier_mm: float, corrections: dict[int, float], frame: int) -> float:
    """Feed-axis offset of `frame`: the base, the drift ramp, then its own correction."""
    return base_mm + (frame - 1) * modifier_mm + corrections.get(frame, 0.0)


class ScanWorker(QObject):
    """Background worker for scanner operations. Mirrors RenderWorker pattern."""

    devices_ready = pyqtSignal(list)  # list[ScannerDevice]
    progress = pyqtSignal(float, str)  # 0.0..1.0, phase name
    finished = pyqtSignal(str)  # output rgb file path
    frame_done = pyqtSignal(int, str)  # batch: frame number, rgb file path
    batch_finished = pyqtSignal(list)  # batch: all written rgb paths (also on stop/error)
    cancelled = pyqtSignal()
    error = pyqtSignal(str)
    ejected = pyqtSignal(bool)
    eject_error = pyqtSignal(str)
    calibrated = pyqtSignal()
    calibrate_error = pyqtSignal(str)
    media_polled = pyqtSignal(str, object)  # device id; True, False, or None where the backend cannot tell
    button_polled = pyqtSignal(str, bool)  # device id; whether a scanner button is held
    # Emitted after the operation's own error, so a listener that clears the frame state has the last word.
    strip_returned = pyqtSignal(bool)  # the strip is back in the holder
    roll_preview_ready = pyqtSignal(object)  # roll preview: one RollPreview per slot
    roll_preview_finished = pyqtSignal()  # the whole strip is done (also after a failed slot)
    prescan_ready = pyqtSignal(object)  # ScanResult RGB preview (no file written)
    prescan_error = pyqtSignal(str)
    exposure_metered = pyqtSignal(object, int)  # per-channel exposures, the frame metered
    meter_error = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        self._service: ScannerService | None = None
        self._backend_id: str | None = None  # None → ScannerService uses the registry default
        self._cancel_event = threading.Event()
        self._state_lock = threading.Lock()
        self._request_prepared = False
        self._scanning = False

    def _ensure_service(self) -> ScannerService:
        if self._service is None:
            self._service = ScannerService(backend_id=self._backend_id)
        return self._service

    @pyqtSlot(str)
    def set_backend(self, backend_id: str) -> None:
        """Select the scanner transport. Rebuilds the service lazily on next use.

        Queued onto the worker thread, so it serializes with list_devices/run_scan
        and can never swap the backend out from under an in-flight scan."""
        if backend_id == self._backend_id:
            return
        self._backend_id = backend_id
        self._service = None

    @pyqtSlot()
    def list_devices(self) -> None:
        """Fetch devices on a background thread. Emit devices_ready on finish."""
        try:
            service = self._ensure_service()
            devices = service.refresh_devices()
            self.devices_ready.emit(devices)
        except ScannerUnavailable as e:
            logger.warning("Device listing unavailable: %s", e)
            self.devices_ready.emit([])
            self.error.emit(str(e))
        except Exception as e:
            logger.exception("Device listing failed")
            # Empty list first: the sidebar's devices_ready handler overwrites the status label, so
            # emitting it last would clobber the failure message, which carries the backend's
            # install hint.
            self.devices_ready.emit([])
            self.error.emit(str(e))

    @pyqtSlot(ScanRequest)
    def run_scan(self, req: ScanRequest) -> None:
        """Execute a scan and emit exactly one terminal outcome."""

        # AppController prepares a queued request synchronously on the GUI thread. Do not clear
        # its Event here: Stop may have arrived after the request was queued but before this slot
        # began running. Direct legacy callers that skip prepare_scan() still receive a fresh
        # Event.
        with self._state_lock:
            if not self._request_prepared:
                self._cancel_event.clear()
            self._request_prepared = False
            self._scanning = True

        assertion = acquire_unattended_power_assertion("NegPy film scan")
        outcome: tuple[str, str | None] | None = None
        returned: StripReturned | None = None
        try:
            if self._cancel_event.is_set():
                outcome = ("cancelled", None)
            else:
                service = self._ensure_service()
                try:
                    result = service.run_scan(
                        device_id=req.device_id,
                        params=req.params,
                        # A one-phase backend calls progress(fraction), which a two-argument signal's emit
                        # rejects on its own.
                        progress=lambda fraction, phase=tr("Scanning"): self.progress.emit(fraction, phase),
                        cancel=self._cancel_event,
                    )
                except Exception as error:
                    returned = error if isinstance(error, StripReturned) else None
                    if self._cancel_event.is_set():
                        outcome = ("cancelled", None)
                    else:
                        logger.exception("Scan Failed")
                        outcome = ("error", str(error))
                else:
                    if self._cancel_event.is_set():
                        outcome = ("cancelled", None)
                    else:
                        # Acquisition is complete now. Cancellation cannot abort an in-progress file write, and
                        # it must never disguise a disk or encoder failure as a cleanly stopped scan.
                        try:
                            path = service.write_result(
                                result=result,
                                output_folder=req.output_folder,
                                filename_pattern=req.filename_pattern,
                                output_format=req.output_format,
                            )
                        except Exception as error:
                            logger.exception("Could not write scan result")
                            outcome = ("error", str(error))
                        else:
                            outcome = ("finished", path)
        except Exception as error:
            logger.exception("Could not initialize scanner service")
            outcome = ("error", str(error))
        finally:
            assertion.release()
            with self._state_lock:
                self._scanning = False

        if outcome is None:
            return
        kind, payload = outcome
        if kind == "finished":
            self.finished.emit(payload or "")
        elif kind == "cancelled":
            self.cancelled.emit()
        else:
            self.error.emit(payload or tr("Unknown scan error"))
        if returned is not None:
            self.strip_returned.emit(returned.loaded)

    @pyqtSlot(BatchRequest)
    def run_batch(self, req: BatchRequest) -> None:
        """Scan a frame range, one SANE session per frame, frame-numbered output.

        Each frame's file writes while the next frame scans, and the frame reports when its
        file is on disk. The computer stays awake for the whole run. `batch_finished` always
        fires with the frames that completed, so a stop or error still imports them.
        """

        with self._state_lock:
            if not self._request_prepared:
                self._cancel_event.clear()
            self._request_prepared = False
            self._scanning = True

        assertion = acquire_unattended_power_assertion("NegPy film scan batch")
        paths: list[str] = []
        outcome: tuple[str, str | None] = ("finished", None)
        returned: StripReturned | None = None
        writer = ThreadPoolExecutor(max_workers=1)
        pending: deque[Future] = deque()
        pending_frames: deque[int] = deque()

        def _collect() -> bool:
            """Report the oldest written frame. False when its write failed."""
            nonlocal outcome
            future = pending.popleft()
            frame_no = pending_frames.popleft()
            try:
                path = future.result()
            except Exception as error:
                logger.exception("Could not write batch frame %s", frame_no)
                # A stop does not hide it, as in run_scan: that frame was scanned and is not on disk.
                if outcome[0] != "error":
                    outcome = ("error", str(error))
                return False
            paths.append(path)
            self.frame_done.emit(frame_no, path)
            return True

        try:
            service = self._ensure_service()
            frames = list(req.frames) or self._whole_strip(service, req)
            total = max(1, len(frames))
            for index, frame in enumerate(frames):
                if self._cancel_event.is_set():
                    outcome = ("cancelled", None)
                    break
                # A write that already failed stops the batch before the next scan starts.
                if pending and pending[0].done() and not _collect():
                    break
                window = req.frame_windows.get(frame, req.params.window)
                # No floor here: a transport that cannot back up clamps in its own backend, and
                # one that re-addresses an absolute frame may legitimately go negative.
                offset = frame_offset_mm(req.params.frame_offset_mm, req.frame_offset_modifier_mm, req.frame_offsets, frame)
                frame_params = dataclasses.replace(req.params, frame=frame, window=window, frame_offset_mm=offset)
                logger.info("Batch frame %d at %+.2f mm on the feed axis", frame, offset)
                base = index / total

                # The frame's position in the run rides on the phase string: a batch's global
                # percentage alone says nothing about how much film is left.
                position = f"Frame {index + 1} of {total}"

                def _progress(fraction: float, phase: str = "Scanning", _base: float = base, _at: str = position) -> None:
                    # Join only a write that is already done: a block here stalls the device's read loop.
                    if pending and pending[0].done() and pending[0].exception() is None:
                        _collect()
                    self.progress.emit(_base + min(1.0, max(0.0, fraction)) / total, f"{_at} — {phase}")

                try:
                    result = service.run_scan(req.device_id, frame_params, _progress, self._cancel_event)
                except Exception as error:
                    returned = error if isinstance(error, StripReturned) else None
                    if self._cancel_event.is_set():
                        outcome = ("cancelled", None)
                    else:
                        logger.exception("Batch frame %s scan failed", frame)
                        outcome = ("error", str(error))
                    break
                if self._cancel_event.is_set():
                    outcome = ("cancelled", None)
                    break
                # Join the frame before this one: its write ran during this scan. A failed
                # write stops the batch, but the frame just scanned is written first.
                failed = bool(pending) and not _collect()
                pending.append(
                    writer.submit(
                        service.write_result,
                        result=result,
                        output_folder=req.output_folder,
                        filename_pattern=req.filename_pattern,
                        output_format=req.output_format,
                        seq=frame,
                    )
                )
                pending_frames.append(frame)
                if failed:
                    break
        except Exception as error:
            logger.exception("Could not run scan batch")
            returned = error if isinstance(error, StripReturned) else None
            outcome = ("error", str(error))
        finally:
            # The last write lands even on a stop: its frame is scanned and complete.
            while pending:
                _collect()
            writer.shutdown(wait=True)
            assertion.release()
            with self._state_lock:
                self._scanning = False

        self.batch_finished.emit(paths)
        kind, payload = outcome
        if kind == "cancelled":
            self.cancelled.emit()
        elif kind == "error":
            self.error.emit(payload or tr("Unknown scan error"))
            if returned is not None:
                self.strip_returned.emit(returned.loaded)
        elif kind == "finished" and req.eject_when_done:
            # Return the strip, so it need not wait for the feeder's auto-park. A capability-gated
            # no-op on devices without an eject option.
            self.eject(req.device_id)

    def _whole_strip(self, service: ScannerService, req: BatchRequest) -> list[int]:
        """Every frame on the loaded film, for a request that named none."""
        count = service.detect_frames(req.device_id, film_format=req.params.film_format, film_type=req.params.film_type)
        if count <= 0:
            raise RuntimeError(tr("No frames were detected on the loaded film"))
        return list(range(1, count + 1))

    @pyqtSlot(RollPreviewRequest)
    def run_roll_preview(self, req: RollPreviewRequest) -> None:
        """Preview strip slots, emitting one RollPreview per slot as it lands.

        A slot that fails arrives as a RollPreview carrying `error` and the strip
        continues; only a failure to open the strip at all is a terminal `error`.
        """

        with self._state_lock:
            if not self._request_prepared:
                self._cancel_event.clear()
            self._request_prepared = False
            self._scanning = True

        outcome: tuple[str, str | None] = ("finished", None)
        returned: StripReturned | None = None
        try:
            if self._cancel_event.is_set():
                outcome = ("cancelled", None)
            else:
                service = self._ensure_service()
                session = service.open_roll(req.device, dpi=req.dpi, film_format=req.film_format, film_type=req.film_type)
                try:
                    for slot, offset in req.offsets.items():
                        session.set_offset(slot, offset)
                    for preview in session.preview(req.slots, cancel=self._cancel_event, progress=self.progress.emit):
                        self.roll_preview_ready.emit(preview)
                finally:
                    session.close()
                if self._cancel_event.is_set():
                    outcome = ("cancelled", None)
        except Exception as error:
            logger.exception("Could not preview the strip")
            returned = error if isinstance(error, StripReturned) else None
            outcome = ("cancelled", None) if self._cancel_event.is_set() else ("error", str(error))
        finally:
            with self._state_lock:
                self._scanning = False

        kind, payload = outcome
        if kind == "cancelled":
            self.cancelled.emit()
        elif kind == "error":
            self.error.emit(payload or tr("Unknown scan error"))
        else:
            self.roll_preview_finished.emit()
        if returned is not None:
            self.strip_returned.emit(returned.loaded)

    @pyqtSlot(PrescanRequest)
    def run_prescan(self, req: PrescanRequest) -> None:
        """Full-window color preview at prescan_dpi; emit RGB without writing a file."""
        if req.prescan_dpi <= 0:
            with self._state_lock:
                self._request_prepared = False
            self.prescan_error.emit(tr("Device does not support Prescan"))
            return

        with self._state_lock:
            if not self._request_prepared:
                self._cancel_event.clear()
            self._request_prepared = False
            self._scanning = True

        outcome: tuple[str, object | None] = ("finished", None)
        returned: StripReturned | None = None
        try:
            if self._cancel_event.is_set():
                outcome = ("cancelled", None)
            else:
                service = self._ensure_service()
                params = ScanParams(
                    dpi=req.prescan_dpi,
                    depth=16,
                    capture_ir=False,
                    autofocus=False,
                    auto_exposure=False,
                    window=None,
                    prescan=True,
                )
                result = service.run_scan(
                    req.device_id,
                    params,
                    self.progress.emit,
                    self._cancel_event,
                )
                if self._cancel_event.is_set():
                    outcome = ("cancelled", None)
                else:
                    outcome = ("finished", result)
        except Exception as error:
            logger.exception("Prescan failed")
            returned = error if isinstance(error, StripReturned) else None
            outcome = ("cancelled", None) if self._cancel_event.is_set() else ("error", str(error))
        finally:
            with self._state_lock:
                self._scanning = False

        kind, payload = outcome
        if kind == "cancelled":
            self.cancelled.emit()
        elif kind == "error":
            self.prescan_error.emit(str(payload or tr("Unknown prescan error")))
        else:
            self.prescan_ready.emit(payload)
        if returned is not None:
            self.strip_returned.emit(returned.loaded)

    @pyqtSlot(MeterRequest)
    def run_meter(self, req: MeterRequest) -> None:
        """Meter one frame and emit its exposures; writes no file."""
        with self._state_lock:
            if not self._request_prepared:
                self._cancel_event.clear()
            self._request_prepared = False
            self._scanning = True

        frame = int(req.params.frame or 1)
        params = dataclasses.replace(
            req.params,
            frame=frame,
            frame_offset_mm=frame_offset_mm(req.params.frame_offset_mm, req.frame_offset_modifier_mm, req.frame_offsets, frame),
        )
        outcome: tuple[str, object | None] = ("finished", None)
        returned: StripReturned | None = None
        try:
            if self._cancel_event.is_set():
                outcome = ("cancelled", None)
            else:
                exposures = self._ensure_service().meter(
                    req.device_id,
                    params,
                    lambda fraction, phase=tr("Metering"): self.progress.emit(fraction, phase),
                    self._cancel_event,
                )
                outcome = ("cancelled", None) if self._cancel_event.is_set() else ("finished", exposures)
        except Exception as error:
            logger.exception("Metering failed")
            returned = error if isinstance(error, StripReturned) else None
            outcome = ("cancelled", None) if self._cancel_event.is_set() else ("error", str(error))
        finally:
            with self._state_lock:
                self._scanning = False

        kind, payload = outcome
        if kind == "cancelled":
            self.cancelled.emit()
        elif kind == "error":
            self.meter_error.emit(str(payload or tr("Unknown metering error")))
        else:
            self.exposure_metered.emit(payload, frame)
        if returned is not None:
            self.strip_returned.emit(returned.loaded)

    def prepare_scan(self) -> None:
        """Arm one queued scan without losing a Stop pressed before it starts."""

        with self._state_lock:
            if self._scanning or self._request_prepared:
                raise RuntimeError(tr("A scanner request is already active"))
            self._cancel_event.clear()
            self._request_prepared = True

    def cancel(self) -> None:
        """Signal the scan to stop."""
        self._cancel_event.set()

    @pyqtSlot(str)
    def poll_media(self, device_id: str) -> None:
        """Whether film is loaded. Always emits media_polled, None if the poll failed."""
        try:
            loaded = self._ensure_service().media_loaded(device_id)
        except Exception as error:
            logger.debug("Film poll of %s failed: %s", device_id, error)
            loaded = None
        self.media_polled.emit(device_id, loaded)

    @pyqtSlot(str)
    def poll_button(self, device_id: str) -> None:
        """Whether a scanner button is held. Always emits button_polled, False if the poll failed."""
        try:
            pressed = bool(self._ensure_service().button_pressed(device_id))
        except Exception as error:
            logger.debug("Button poll of %s failed: %s", device_id, error)
            pressed = False
        self.button_polled.emit(device_id, pressed)

    @pyqtSlot(str)
    def calibrate(self, device_id: str) -> None:
        """Measure the scanner's shading correction again without blocking the UI thread."""
        if self._scanning:
            self.calibrate_error.emit(tr("Cannot calibrate while a scan is active"))
            return
        try:
            self._ensure_service().calibrate(device_id)
        except Exception as error:
            logger.exception("Calibration failed")
            self.calibrate_error.emit(str(error))
            return
        self.calibrated.emit()

    @pyqtSlot(str)
    def eject(self, device_id: str) -> None:
        """Eject the loaded medium without blocking the UI thread."""

        if self._scanning:
            self.eject_error.emit(tr("Cannot eject while a scan is active"))
            return
        try:
            self.ejected.emit(self._ensure_service().eject(device_id))
        except Exception as error:
            logger.exception("Film eject failed")
            self.eject_error.emit(str(error))
