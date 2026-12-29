# SPDX-License-Identifier: GPL-3.0-or-later
"""NegPy ``ScannerBackend`` adapter for the pyopticfilm Plustek USB driver."""

from __future__ import annotations

from negpy.kernel.system.i18n import tr
import sys
import threading
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

import numpy as np

from negpy.infrastructure.scanners.base import (
    ScannerCapabilities,
    ScannerDevice,
    ScannerSession,
    ScannerUnavailable,
    TransientScanError,
)
from negpy.infrastructure.scanners.params import (
    MAX_N_PASSES,
    MIN_N_PASSES,
    MultiExposureMode,
    ScanMode,
    ScanParams,
    cap_window_extent,
    clamp_frame_offset_mm,
)
from pyopticfilm.device.select import MODEL_7600I_V2, model_for_device, model_is_scan_ready
from pyopticfilm.exceptions import (
    DeviceNotFoundError,
    DriverBindingError,
    PlustekError,
    ScanCancelled,
    UsbError,
)
from pyopticfilm.logging import get_logger
from pyopticfilm.scanner import Scanner
from pyopticfilm.usb.device import UsbDeviceInfo, find_devices, list_devices
from negpy.infrastructure.scanners.result import ScanResult

logger = get_logger(__name__)


#: Auto-exposure meters each frame with a quick scan at this dpi before the real one.
_METER_DPI = 600

#: Samples = 2 scans at twice the dpi and averages each 2x2 block back down. The optics resolve no
#: more at the higher dpi, so the average keeps the detail and collects four sensor reads per pixel.
_SAMPLE_BIN = 2


# Register 0x31 reads 0xFE at rest; pressing either of the two buttons pulls bit 3 or bit 6 low.
_BUTTON_REGISTER = 0x31
_BUTTON_MASK = 0x48


def _bin_samples(arr: np.ndarray) -> np.ndarray:
    """Average each 2x2 block of an HxW or HxWxC uint16 image (odd edge row/column dropped)."""
    a = np.asarray(arr)
    h, w = a.shape[0] // _SAMPLE_BIN * _SAMPLE_BIN, a.shape[1] // _SAMPLE_BIN * _SAMPLE_BIN
    out = np.zeros((h // _SAMPLE_BIN, w // _SAMPLE_BIN, *a.shape[2:]), dtype=np.uint32)
    for dy in range(_SAMPLE_BIN):
        for dx in range(_SAMPLE_BIN):
            out += a[dy:h:_SAMPLE_BIN, dx:w:_SAMPLE_BIN]
    n = _SAMPLE_BIN * _SAMPLE_BIN
    return ((out + n // 2) // n).astype(a.dtype)


def _meters_film(model: Any) -> bool:
    """Auto-exposure needs a pyopticfilm that meters the film; without the call its GL128 session
    scans at the model's fixed exposure. A film loader is not metered: the call names no holder frame."""
    from pyopticfilm.scan.bringup import is_gl128_opticfilm

    flatbed_gl128 = is_gl128_opticfilm(model) and model_is_scan_ready(model) and not _is_loader(model)
    return flatbed_gl128 and hasattr(Scanner, "meter_film_exposure")


def _caps_for(model: Any) -> ScannerCapabilities:
    from pyopticfilm.scan.bringup import default_frame_crop_norm, is_gl128_opticfilm

    # Multi-Pass and fixed ME are GL128 session features. Other scan-ready leaves
    # (7600i v1, 7600i v2, 8200i) report scan_ready but raise on, or ignore, those paths. A locked
    # GL128 leaf offers none of them.
    gl128 = is_gl128_opticfilm(model) and model_is_scan_ready(model)
    loader = _is_loader(model)
    # A loader has no Prescan, and its Samples and scan button have not run on hardware.
    flatbed_gl128 = gl128 and not loader
    prescan_dpi = _prescan_dpi(model)
    multi_exposure = bool(model_is_scan_ready(model) and getattr(model, "exposure_long", None))
    return ScannerCapabilities(
        ir_channel=model.supports_infrared,
        supported_dpi=tuple(sorted(model.resolutions_dpi)),
        dpi_fixed=True,
        supported_depths=model.bpp_color,
        sources=(ScanMode.TRANSPARENCY,),
        max_area_mm=model.frame_slot_mm() if loader else model.max_area_mm,
        auto_exposure=_meters_film(model),
        autofocus=False,
        prescan=prescan_dpi > 0,
        prescan_dpi=prescan_dpi,
        prescan_mirror_x=(_prescan_mirror_x(model) != _prescan_flips(model)) if prescan_dpi else False,
        prescan_default_crop=default_frame_crop_norm(model) if flatbed_gl128 else None,
        multi_exposure=multi_exposure,
        multi_exposure_fixed=_supports_fixed_me(model) if multi_exposure else False,
        # Multi-Pass needs no long-exposure register; it is GL128-only in pyopticfilm.
        max_n_passes=MAX_N_PASSES if gl128 else MIN_N_PASSES,
        max_samples=_SAMPLE_BIN if flatbed_gl128 else 1,
        button_scan=flatbed_gl128,
        multi_exposure_dpi=tuple(getattr(model, "multi_exposure_resolutions_dpi", ())) if multi_exposure else (),
        multi_pass_dpi=tuple(getattr(model, "multi_pass_resolutions_dpi", ())) if gl128 else (),
        adapter_frame_capacity=_loader_frame_capacity(model) if loader else None,
        adapter_frame_control=loader,
        can_eject=loader,
        frame_pitch_mm=model.frame_slot_mm()[1] if loader else 0.0,
        exposure_time_us=None,
    )


def _is_loader(model: Any) -> bool:
    """A film-loader model (135i) is a feeder only once the driver marks it scan-ready."""
    return bool(getattr(model, "film_loader", False)) and model_is_scan_ready(model)


def _loader_frame_capacity(model: Any) -> int:
    return (model.loader_travel_steps() - model.frame_feed_steps(0)) // model.frame_slot_steps()


def _loader_area(
    window: tuple[float, float, float, float] | None, offset_mm: float, pitch_mm: float
) -> tuple[float, float, float, float] | None:
    """Slot-normalized scan area: the window moved down by the feed offset and held inside the slot."""
    offset = clamp_frame_offset_mm(offset_mm, pitch_mm) / pitch_mm
    if window is None and offset == 0.0:
        return None
    x1, y1, x2, y2 = cap_window_extent(window, 1.0 - offset)
    return (x1, offset + y1, x2, offset + y2)


def _prescan_dpi(model: Any) -> int:
    """Prescan resolution, or 0 without a Prescan. The 7600i v2 previews at its lowest dpi; its
    GL845 session programs the sensor window from ``area``, so a crop on the preview is the scanned area."""
    from pyopticfilm.scan.bringup import PRESCAN_DPI, is_gl128_opticfilm

    if not model_is_scan_ready(model) or _is_loader(model):
        return 0
    if is_gl128_opticfilm(model):
        return PRESCAN_DPI
    if getattr(model, "name", None) == MODEL_7600I_V2.name:
        return min(model.resolutions_dpi)
    return 0


def _prescan_skips_calibration(model: Any) -> bool:
    """A GL845 Prescan measures no calibration: GL845 calibration holds for one connection only, and
    the final scan opens its own. GL128 ASIC shading is cached."""
    from pyopticfilm.scan.bringup import is_gl128_opticfilm

    return not is_gl128_opticfilm(model)


def _prescan_reuses_saved_calibration(scanner: Scanner, dpi: int, window: tuple[float, float, float, float] | None) -> bool:
    """GL845 Prescan: flat-field with the calibration an earlier session saved for this window. Without
    one the preview shows the sensor's column stripes. False when none is saved, and it scans uncalibrated."""
    from pyopticfilm.scan.geometry import compute_geometry

    calibrator = scanner.calibrator
    calibrator.cache.reuse_saved = True
    geometry = compute_geometry(dpi, model=scanner.model, area=window)
    return calibrator.find_for_scan(method="transparency", geometry=geometry) is not None


def _prescan_mirror_x(model: Any) -> bool:
    """True when pyopticfilm's own Prescan-to-``area`` map flips X: a mirrored sensor whose ``area``
    is in sensor space (GL128). A model that takes ``area`` in image space, or has no mirror, keeps X."""
    from pyopticfilm.scan.bringup import image_crop_to_scan_area

    left_half = (0.0, 0.0, 0.5, 1.0)
    return image_crop_to_scan_area(model, left_half)[0] > 0.0


def _prescan_flips(model: Any) -> bool:
    """The 7600i v2 Prescan is shown mirrored left to right, the way its scans read in the editor.
    ``prescan_mirror_x`` includes this flip, so a crop drawn on the mirrored preview maps to the film."""
    return getattr(model, "name", None) == MODEL_7600I_V2.name


def _supports_fixed_me(model: Any) -> bool:
    """Fixed-long multi-exposure (``me_long_mode="fixed"``): GL128 models that carry a
    ``me_fixed_long_exposure``. GL845 sessions accept the argument but always meter."""
    from pyopticfilm.scan.bringup import is_gl128_opticfilm

    return bool(is_gl128_opticfilm(model) and getattr(model, "me_fixed_long_exposure", None))


def _bring_up(scanner: Scanner) -> None:
    """Initialize the ASIC, then home the carriage or load the holder. A locked model raises before
    any USB write. A film loader (135i) is never homed by the host: it loads the inserted holder."""
    if not model_is_scan_ready(scanner.model):
        msg = tr(
            "{model} ({asic}) cannot scan with pyOpticfilm in this release: only scan-ready pyopticfilm models are "
            "supported. See the pyopticfilm release notes for the current list.",
            model=scanner.model.model,
            asic=scanner.model.asic,
        )
        if sys.platform != "win32":
            msg += " " + tr("Try Backend → SANE if that backend lists this scanner.")
        raise RuntimeError(msg)
    if not scanner.asic._initialized:
        scanner.asic.init()
    if getattr(scanner.model, "film_loader", False):
        _load_holder(scanner)
    elif not scanner.asic.is_at_home():
        scanner.home()


def _load_holder(scanner: Scanner) -> None:
    """Pull an inserted holder in; every open loads, since the driver forgets a load at init.

    A holder not at the start position needs an eject first.
    """
    if not scanner.holder_present():
        raise RuntimeError(tr("No film holder is in the loader. Insert a holder, then scan again."))
    if not scanner.asic.is_at_home():
        raise RuntimeError(tr("The film holder is not at the start position. Click Eject Now, insert the holder again, then scan."))
    try:
        scanner.load_holder()
    except UsbError:
        raise
    except PlustekError as exc:
        raise RuntimeError(str(exc)) from exc


def _eject_holder(scanner: Scanner) -> None:
    try:
        scanner.eject_holder()
    except PlustekError as exc:
        raise RuntimeError(str(exc)) from exc


def _to_scanner_device(info: UsbDeviceInfo) -> ScannerDevice:
    model = model_for_device(info.product_id, getattr(info, "bcd_device", 0))
    return ScannerDevice(
        id=info.device_id,
        vendor=model.vendor,
        model=model.model,
        capabilities=_caps_for(model),
    )


def _safe_progress(
    progress: Callable[[float, str], None] | None,
    value: float,
    phase: str = "Scanning",
) -> None:
    if progress is None:
        return
    with suppress(Exception):
        progress(max(0.0, min(1.0, float(value))), phase)


def _gl128_me_pass_layout(*, capture_ir: bool, multi_exposure: bool, n_passes: int = 1) -> tuple[int, int] | None:
    """(n_early, n_pass): physical passes before, and total physical passes across, the single
    short→long exposure-change boundary. Every repeat within a slot shares one exposure — no
    pyopticfilm-side "preparing" moment between repeats — so there is exactly one boundary
    regardless of ``n_passes``: all short-slot repeats (+ the optional IR pass) happen first,
    then all long-slot repeats. Collapses to the pre-Multi-Pass ``(2,3)``/``(1,2)`` layout at
    ``n_passes=1``."""
    if not multi_exposure:
        return None
    ir_extra = 1 if capture_ir else 0
    n_early = ir_extra + n_passes
    return n_early, n_early + n_passes


def _make_scan_progress(
    progress: Callable[[float, str], None] | None,
    *,
    multi_exposure: bool,
    capture_ir: bool,
    n_passes: int = 1,
) -> Callable[[float], None]:
    layout = _gl128_me_pass_layout(capture_ir=capture_ir, multi_exposure=multi_exposure, n_passes=n_passes)
    if layout is None:

        def scan_progress(p: float) -> None:
            _safe_progress(progress, 0.1 + 0.9 * p)

        return scan_progress

    n_early, n_pass = layout
    plateau = n_early / n_pass
    state = {"long_started": False}

    def scan_progress(p: float) -> None:
        frac = min(1.0, max(0.0, float(p)))
        if frac >= 1.0 - 1e-9:
            _safe_progress(progress, 0.85, tr("Merging exposures"))
            return
        if frac > plateau + 1e-6:
            state["long_started"] = True
            _safe_progress(progress, 0.10 + 0.72 * frac, tr("Scanning"))
        elif abs(frac - plateau) < 1e-6 and not state["long_started"]:
            _safe_progress(progress, 0.83, tr("Preparing long exposure"))
        else:
            _safe_progress(progress, 0.10 + 0.72 * frac, tr("Scanning"))

    return scan_progress


def _capture_info(params: ScanParams, *, dpi: int, film_exposure: int | None) -> str:
    """One line saying how a scan was captured, for the file's ImageDescription."""
    parts = [f"{dpi} dpi", f"{params.depth}-bit"]
    if params.multi_exposure_mode != MultiExposureMode.OFF:
        parts.append("adaptive multi-exposure")
    if params.n_passes > 1:
        parts.append(f"multi-pass x{params.n_passes}")
    if params.samples > 1:
        parts.append(f"multi-sampling x{params.samples}")
    if film_exposure is not None:
        parts.append(f"auto-exposure {film_exposure}")
    parts.append("linear film-negative data")
    return "NegPy Plustek scan: " + ", ".join(parts)


def _validate_params(params: ScanParams, *, model: Any | None = None) -> None:
    from pyopticfilm.device.model_8200i import MODEL_8200I

    dpi = int(params.dpi)
    depth = int(params.depth)
    resolutions = getattr(model, "resolutions_dpi", None) if model is not None else None
    bpp = getattr(model, "bpp_color", None) if model is not None else None
    if not isinstance(resolutions, (tuple, list)) or not resolutions:
        resolutions = MODEL_8200I.resolutions_dpi
    if not isinstance(bpp, (tuple, list)) or not bpp:
        bpp = MODEL_8200I.bpp_color
    if dpi not in resolutions:
        raise RuntimeError(tr("Unsupported dpi={value}; supported={value1}", value=dpi, value1=sorted(resolutions)))
    if depth not in bpp:
        raise RuntimeError(tr("Unsupported depth={value}; supported={value1}", value=depth, value1=sorted(bpp)))

    if model is not None and _is_loader(model):
        capacity = _loader_frame_capacity(model)
        if params.frame is not None and not 1 <= params.frame <= capacity:
            raise RuntimeError(
                tr("Frame {value} is not on the holder. The holder has {value1} frames.", value=params.frame, value1=capacity)
            )
    elif params.frame is not None:
        raise RuntimeError(tr("Frame {value} requested but the device has no frame-selection option", value=params.frame))
    if params.auto_exposure and (model is None or not _meters_film(model)):
        raise RuntimeError(tr("Auto-exposure requested but the device has no 'ae' option"))
    if params.autofocus:
        raise RuntimeError(tr("Autofocus requested but the device has no autofocus option"))
    if params.capture_ir and model is not None and getattr(model, "supports_infrared", None) is False:
        raise RuntimeError(tr("{value} does not support infrared", value=getattr(model, "model", "device")))
    if params.capture_ir and model is not None:
        ir_resolutions = getattr(model, "infrared_resolutions_dpi", None)
        if isinstance(ir_resolutions, (tuple, list)) and ir_resolutions and dpi not in ir_resolutions:
            raise RuntimeError(
                tr(
                    "{value} scans infrared at {value1} dpi",
                    value=getattr(model, "model", "device"),
                    value1=", ".join(str(d) for d in sorted(ir_resolutions)),
                )
            )
    mode = params.multi_exposure_mode
    if mode != MultiExposureMode.OFF and model is not None and not getattr(model, "exposure_long", None):
        raise RuntimeError(tr("{value} does not support multi-exposure", value=getattr(model, "model", "device")))
    if mode == MultiExposureMode.FIXED and model is not None and not _supports_fixed_me(model):
        raise RuntimeError(tr("{value} does not support Fixed Multi-Exposure", value=getattr(model, "model", "device")))
    if not (MIN_N_PASSES <= params.n_passes <= MAX_N_PASSES):
        raise RuntimeError(
            tr("n_passes={value} out of range ({value1}-{value2})", value=params.n_passes, value1=MIN_N_PASSES, value2=MAX_N_PASSES)
        )
    if params.n_passes > 1:
        from pyopticfilm.scan.bringup import is_gl128_opticfilm

        if model is not None and not is_gl128_opticfilm(model):
            raise RuntimeError(tr("{value} does not support Multi-Pass", value=getattr(model, "model", "device")))
        if params.capture_ir:
            raise RuntimeError(tr("IR and Multi-Pass cannot be combined yet: scan IR separately, or set Passes to 1."))
    if (mode != MultiExposureMode.OFF or params.n_passes > 1) and model is not None:
        from pyopticfilm.scan.session_gl128 import gl128_multi_pass_allowed

        if not gl128_multi_pass_allowed(model, dpi):
            raise RuntimeError(
                tr(
                    "Multi-Exposure and Multi-Pass are not available at {value} dpi on {value1}. Choose a lower resolution.",
                    value=dpi,
                    value1=getattr(model, "model", "this device"),
                )
            )
    if params.samples > 1:
        from pyopticfilm.scan.bringup import is_gl128_opticfilm

        name = getattr(model, "model", "device")
        if params.samples != _SAMPLE_BIN or (model is not None and (_is_loader(model) or not is_gl128_opticfilm(model))):
            raise RuntimeError(tr("{value} supports Samples 1 or {value1}", value=name, value1=_SAMPLE_BIN))
        resolutions = tuple(getattr(model, "resolutions_dpi", ()) or ())
        if resolutions and dpi * _SAMPLE_BIN not in resolutions:
            usable = ", ".join(str(d) for d in sorted(resolutions) if d * _SAMPLE_BIN in resolutions)
            raise RuntimeError(tr("Samples {value} scans at twice the dpi; use one of {value1} dpi", value=_SAMPLE_BIN, value1=usable))


class PlustekSession:
    """Exclusive device hold for batch workflows."""

    def __init__(
        self,
        backend: PlustekBackend,
        device_id: str,
        scanner: Scanner,
    ) -> None:
        self.device_id = device_id
        self._backend = backend
        self._scanner = scanner
        self._closed = False

    def scan(
        self,
        params: ScanParams,
        progress: Callable[[float, str], None],
        cancel: threading.Event,
    ) -> ScanResult:
        if self._closed:
            raise RuntimeError(tr("Scanner session for {value} is closed", value=self.device_id))
        return self._backend._scan_on_scanner(self._scanner, params, progress, cancel)

    def eject(self) -> bool:
        if self._closed:
            return False
        try:
            if _is_loader(self._scanner.model):
                _eject_holder(self._scanner)
                return True
            return False
        finally:
            self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._scanner.close()
        finally:
            self._backend._release_session(self)

    def __enter__(self) -> PlustekSession:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class PlustekBackend:
    """ScannerBackend for Plustek OpticFilm scanners (pyopticfilm)."""

    def __init__(self, *, calib_cache: Path | None = None) -> None:
        try:
            import usb.core  # noqa: F401
        except ImportError as exc:
            raise ScannerUnavailable(
                tr(
                    "Plustek USB needs pyopticfilm (uv sync --group plustek). On Windows, bind the scanner's USB id to WinUSB with Zadig (see docs/PLUSTEK_WINDOWS.md), for example 07b3:1825 (8200i SE), 07b3:1824 (8100 V2), 07b3:181f (8300i SE), or 07b3:0c3b (7600i v1 and v2)."
                )
            ) from exc
        self._calib_cache = calib_cache
        self._sessions: dict[str, PlustekSession] = {}
        # One open of the USB device at a time: a scan holds it, a button poll only borrows it between scans.
        self._usb_lock = threading.Lock()

    def list_devices(self) -> list[ScannerDevice]:
        try:
            devices = [_to_scanner_device(d) for d in find_devices(supported_only=True)]
        except DeviceNotFoundError:
            return []
        except DriverBindingError as exc:
            raise ScannerUnavailable(str(exc)) from exc
        return [d for d in devices if d.capabilities.sources]

    def refresh_devices(self) -> list[ScannerDevice]:
        return self.list_devices()

    def open_session(self, device_id: str) -> ScannerSession:
        if device_id in self._sessions:
            raise RuntimeError(tr("Device already held in a session: {value}", value=device_id))
        self._ensure_known_device(device_id)
        try:
            with self._usb_lock:
                scanner = Scanner.open(device_id, calib_cache=self._calib_cache)
                try:
                    _bring_up(scanner)
                except BaseException:
                    scanner.close()
                    raise
        except DriverBindingError as exc:
            raise ScannerUnavailable(str(exc)) from exc
        except UsbError as exc:
            raise TransientScanError(str(exc)) from exc
        except DeviceNotFoundError as exc:
            raise RuntimeError(tr("Unknown or disconnected device: {value}", value=device_id)) from exc

        session = PlustekSession(self, device_id, scanner)
        self._sessions[device_id] = session
        return session

    def _release_session(self, session: PlustekSession) -> None:
        self._sessions.pop(session.device_id, None)

    def scan(
        self,
        device_id: str,
        params: ScanParams,
        progress: Callable[[float, str], None],
        cancel: threading.Event,
    ) -> ScanResult:
        if device_id in self._sessions:
            raise RuntimeError(tr("Device {value} is held by an open session; use session.scan()", value=device_id))
        self._ensure_known_device(device_id)
        try:
            with self._usb_lock, Scanner.open(device_id, calib_cache=self._calib_cache) as scanner:
                _bring_up(scanner)
                return self._scan_on_scanner(scanner, params, progress, cancel)
        except TransientScanError:
            raise
        except ScannerUnavailable:
            raise
        except DriverBindingError as exc:
            raise TransientScanError(str(exc)) from exc
        except UsbError as exc:
            raise TransientScanError(str(exc)) from exc
        except DeviceNotFoundError as exc:
            raise RuntimeError(tr("Unknown or disconnected device: {value}", value=device_id)) from exc

    def eject(self, device_id: str) -> bool:
        if not self._is_loader_device(device_id):
            return False
        session = self._sessions.get(device_id)
        if session is not None:
            return session.eject()
        try:
            with self._usb_lock, Scanner.open(device_id, calib_cache=self._calib_cache) as scanner:
                if not scanner.asic._initialized:
                    scanner.asic.init()
                _eject_holder(scanner)
        except DriverBindingError as exc:
            raise ScannerUnavailable(str(exc)) from exc
        return True

    @staticmethod
    def _is_loader_device(device_id: str) -> bool:
        try:
            infos = find_devices(supported_only=True)
        except DeviceNotFoundError:
            return False
        for info in infos:
            if info.device_id == device_id:
                return _is_loader(model_for_device(info.product_id, getattr(info, "bcd_device", 0)))
        return False

    def poll_button(self, device_id: str) -> bool:
        """True while a front-panel button is held. Opens the device for one register read; False when a
        scan or session has it, or the read fails."""
        if device_id in self._sessions or not self._usb_lock.acquire(blocking=False):
            return False
        try:
            with Scanner.open(device_id, calib_cache=self._calib_cache) as scanner:
                raw = scanner.asic.protocol.read_register(_BUTTON_REGISTER)
            return bool(~raw & _BUTTON_MASK)
        except Exception:  # noqa: BLE001 - a failed poll only means "not pressed"
            return False
        finally:
            self._usb_lock.release()

    def _ensure_known_device(self, device_id: str) -> None:
        ids = {d.device_id for d in find_devices(supported_only=True)}
        if device_id in ids:
            return
        known = {d.device_id: d for d in list_devices()}
        if device_id in known:
            raise RuntimeError(
                tr(
                    "{value} is not a supported Plustek film scanner (e.g. 07b3:1825 8200i SE, 07b3:1824 8100 V2, 07b3:181f 8300i SE, 07b3:0c3b 7600i v1 and v2).",
                    value=device_id,
                )
            )
        raise RuntimeError(tr("Unknown or disconnected device: {value}", value=device_id))

    def _scan_on_scanner(
        self,
        scanner: Scanner,
        params: ScanParams,
        progress: Callable[[float, str], None],
        cancel: threading.Event,
    ) -> ScanResult:
        _validate_params(params, model=scanner.model)
        dpi = int(params.dpi)
        capture_ir = bool(params.capture_ir)
        me_mode = params.multi_exposure_mode
        multi_exposure = me_mode != MultiExposureMode.OFF
        n_passes = int(params.n_passes)
        window = params.window
        sampled = int(params.samples) > 1
        scan_dpi = dpi * _SAMPLE_BIN if sampled else dpi
        geometry = self._default_scan_geometry(scanner, dpi=scan_dpi, window=window)

        _safe_progress(progress, 0.0)
        if cancel.is_set():
            raise RuntimeError(tr("Scan cancelled before start"))

        quick_prescan = params.prescan and _prescan_skips_calibration(scanner.model)
        calibrate = not quick_prescan or _prescan_reuses_saved_calibration(scanner, dpi, window)
        prescan_exposure = None
        if quick_prescan:
            from pyopticfilm.device.sensor_lookup import exposure_lperiod_for

            # The base exposure: an auto-exposure pass would double the Prescan time.
            prescan_exposure = exposure_lperiod_for(scanner.model, dpi, method="transparency")
        try:
            if calibrate:
                self._ensure_colour_calib(
                    scanner,
                    dpi=scan_dpi,
                    window=window,
                    geometry=geometry,
                    progress=progress,
                    cancel=cancel,
                )

            film_exposure = None
            if params.auto_exposure and not multi_exposure:
                # Multi-Exposure meters each frame itself, so Auto-exposure only drives single exposures.
                meter_geometry = self._default_scan_geometry(scanner, dpi=_METER_DPI, window=window)
                self._ensure_colour_calib(
                    scanner,
                    dpi=_METER_DPI,
                    window=window,
                    geometry=meter_geometry,
                    progress=progress,
                    cancel=cancel,
                )
                _safe_progress(progress, 0.05, tr("Metering"))
                film_exposure = scanner.meter_film_exposure(
                    resolution=_METER_DPI,
                    area=None if meter_geometry is not None else window,
                    geometry=meter_geometry,
                    cancel=cancel,
                )
                self._ensure_colour_calib(
                    scanner,
                    dpi=scan_dpi,
                    window=window,
                    geometry=geometry,
                    progress=progress,
                    cancel=cancel,
                )

            scan_progress = _make_scan_progress(
                progress,
                multi_exposure=multi_exposure,
                capture_ir=capture_ir,
                n_passes=n_passes,
            )

            def on_status(status: str) -> None:
                if status == "priming":
                    _safe_progress(progress, 0.05, tr("Priming"))
                elif status == "scanning":
                    _safe_progress(progress, 0.1, tr("Scanning"))
                # "prime_skipped" when gl128_prime is off (default on both GL128 models).

            loader = _is_loader(scanner.model)
            if loader:
                scan_area = _loader_area(window, params.frame_offset_mm, scanner.model.frame_slot_mm()[1])
                loader_kwargs: dict[str, Any] = {"frame": (params.frame or 1) - 1}
            else:
                scan_area = None if geometry is not None else window
                loader_kwargs = {}
            rgb_image = scanner.scan(
                resolution=scan_dpi,
                mode="color",
                area=scan_area,
                geometry=geometry,
                progress=scan_progress,
                cancel=cancel,
                on_status=on_status,
                multi_exposure=multi_exposure,
                me_long_mode="fixed" if me_mode == MultiExposureMode.FIXED else "adaptive",
                infrared=capture_ir,
                align_passes=True,
                n_passes=n_passes,
                apply_calib=calibrate,
                single_pass_exposure=prescan_exposure if quick_prescan else film_exposure,
                **loader_kwargs,
            )
            ir_plane = np.asarray(rgb_image.ir) if capture_ir and rgb_image.ir is not None else None
        except ScanCancelled as exc:
            raise RuntimeError(tr("Scan cancelled")) from exc
        except UsbError as exc:
            raise TransientScanError(str(exc)) from exc
        except PlustekError as exc:
            raise RuntimeError(str(exc)) from exc

        rgb = np.asarray(rgb_image.rgb)
        if sampled:
            rgb = _bin_samples(rgb)
            ir_plane = _bin_samples(ir_plane) if ir_plane is not None else None
        if not multi_exposure:
            _safe_progress(progress, 1.0)
        if params.prescan and _prescan_flips(scanner.model):
            rgb = np.ascontiguousarray(rgb[:, ::-1])
        return ScanResult(
            rgb=rgb,
            ir=ir_plane,
            dpi=dpi,
            device_model=rgb_image.device_model or f"{scanner.model.vendor} {scanner.model.model}",
            ir_valid_mask=None,
            capture_info=_capture_info(params, dpi=dpi, film_exposure=film_exposure),
        )

    @staticmethod
    def _ensure_colour_calib(
        scanner: Scanner,
        *,
        dpi: int,
        window: tuple[float, float, float, float] | None,
        geometry: object | None,
        progress: Callable[[float, str], None],
        cancel: threading.Event,
    ) -> None:
        """Home ASIC shading before the colour feed (apply cache or measure).

        Progress uses 0–0.1 so a cold measure does not look hung. Film may stay
        loaded — shading runs at home before position feeds, like SilverFast.
        Flatbed GL128 only: other scan-ready leaves (7600i v1, 7600i v2, 8200i) calibrate live in-scan,
        and a film loader calibrates inside its own scan session.
        """
        if cancel.is_set():
            raise RuntimeError(tr("Scan cancelled before start"))
        _safe_progress(progress, 0.02, tr("Calibrating"))
        from pyopticfilm.exceptions import CalibrationError
        from pyopticfilm.scan.bringup import bringup_scan_geometry, is_gl128_opticfilm
        from pyopticfilm.scan.geometry import ScanGeometry

        if getattr(scanner.model, "film_loader", False) or not is_gl128_opticfilm(scanner.model):
            _safe_progress(progress, 0.1, tr("Calibrating"))
            return

        geo = geometry if isinstance(geometry, ScanGeometry) else None
        if geo is None and window is not None:
            from pyopticfilm.scan.geometry import compute_geometry

            geo = compute_geometry(dpi, model=scanner.model, area=window)
        if geo is None:
            geo, _ = bringup_scan_geometry(scanner.model, dpi, profile="preview_safe")
        if geo is None:
            _safe_progress(progress, 0.1, tr("Calibrating"))
            return

        asic = scanner.asic
        calibrator = scanner.calibrator
        hit = calibrator.find_for_scan(method="transparency", geometry=geo)
        if hit is not None and hit.has_asic_blob and getattr(asic, "asic_shading_ready", False):
            _safe_progress(progress, 0.1, tr("Calibrating"))
            return

        logger.info("Ensuring colour ASIC shading for dpi=%d", dpi)
        try:
            # Prefer ensure (apply or measure); Scanner.calibrate also parks motor.
            was_armed = scanner._bringup_motor_armed
            try:
                if getattr(scanner.model, "asic", "") == "GL128":
                    scanner.disarm_bringup_motor()
                    # Calibration measured on the power-up clock clips the white strip.
                    asic.enter_scan_clock()
                calibrator.ensure_colour_asic_shading(geo)
            finally:
                if was_armed:
                    scanner.arm_bringup_motor()
        except CalibrationError as exc:
            raise RuntimeError(str(exc)) from exc
        if cancel.is_set():
            raise RuntimeError(tr("Scan cancelled"))
        _safe_progress(progress, 0.1, tr("Calibrating"))

    @staticmethod
    def _default_scan_geometry(
        scanner: Scanner,
        *,
        dpi: int,
        window: tuple[float, float, float, float] | None,
    ) -> object | None:
        """Lab Full-window or crop geometry for flatbed GL128 scan-ready models (forced into scan)."""
        from pyopticfilm.scan.bringup import (
            bringup_scan_geometry,
            crop_scan_geometry,
            is_gl128_opticfilm,
        )

        if getattr(scanner.model, "film_loader", False) or not is_gl128_opticfilm(scanner.model):
            return None
        if window is not None:
            geometry, _meta = crop_scan_geometry(scanner.model, dpi, window)
            return geometry
        geometry, _meta = bringup_scan_geometry(scanner.model, dpi, profile="preview_safe")
        return geometry
