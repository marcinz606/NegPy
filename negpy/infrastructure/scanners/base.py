from negpy.kernel.system.i18n import tr
import threading
from dataclasses import dataclass
from typing import Callable, Protocol

from negpy.infrastructure.scanners.params import ScanMode, ScanParams
from negpy.infrastructure.scanners.result import ScanResult


class ScannerUnavailable(RuntimeError):
    """The backend's driver or library is not installed.

    The message is shown to the user verbatim, so it must carry an install hint.
    """


class TransientScanError(RuntimeError):
    """A transport glitch worth retrying — a USB link hiccup, a busy device.

    ScannerService retries only this type. A real error (bad option, missing frame,
    no film) must be a plain exception so it fails fast.
    """


class StripReturned(RuntimeError):
    """The unit returned a measured strip by itself (an idle timeout); its frame picks no longer line up.

    `loaded` is True where a strip waited in the adapter, or where a long idle may hide one put back in.
    """

    def __init__(self, *, loaded: bool) -> None:
        self.loaded = loaded
        if loaded:
            first, then = tr("The scanner sat idle long enough to return the strip."), tr("Preview the strip again.")
        else:
            first, then = tr("The scanner returned the strip while it sat idle."), tr("Insert it again, then preview it.")
        super().__init__(f"{first} {tr('Its frame selection, crops and per-frame offsets were cleared.')} {then}")


@dataclass(frozen=True)
class ScannerCapabilities:
    ir_channel: bool
    supported_dpi: tuple[int, ...]
    supported_depths: tuple[int, ...]
    sources: tuple[ScanMode, ...]
    max_area_mm: tuple[float, float]  # (width, height)
    #: The device scans only at `supported_dpi`; without it the list is a ladder over a range
    #: and a typed value in between is valid.
    dpi_fixed: bool = False
    auto_exposure: bool = False
    autofocus: bool = False
    #: Low-DPI full-window preview then interactive crop (Plustek).
    prescan: bool = False
    prescan_dpi: int = 0
    #: The Prescan image is the scan `window` mirrored left to right, so the crop flips X
    #: (a mirrored sensor whose `window` is in sensor space).
    prescan_mirror_x: bool = False
    prescan_default_crop: tuple[float, float, float, float] | None = None
    multi_exposure: bool = False
    #: Multi-exposure can also run with a fixed long exposure (MultiExposureMode.FIXED);
    #: only meaningful when `multi_exposure` is set, and limited to `multi_exposure_dpi`.
    multi_exposure_fixed: bool = False
    #: Highest n_passes the device accepts; 1 means Multi-Pass (same-exposure repeat stacking)
    #: is unavailable. Independent of `multi_exposure` — repeating a single exposure needs no
    #: long-exposure capability, so this is not gated on the same condition.
    max_n_passes: int = 1
    #: Resolutions where `multi_exposure` and `max_n_passes` apply; empty means every `supported_dpi`.
    multi_exposure_dpi: tuple[int, ...] = ()
    multi_pass_dpi: tuple[int, ...] = ()
    adapter_frame_capacity: int | None = None  # transport capacity bound, not an exposure count
    adapter_frame_control: bool = False
    can_eject: bool = False
    frame_pitch_mm: float = 0.0  # feed-axis distance between frame positions; 0.0 = unknown
    exposure_time_us: tuple[int, int] | None = None  # (min, max) in microseconds
    #: The transport removes dust itself, baked into what it returns.
    hw_clean: bool = False
    #: Frames are detected per strip, not addressed by index: the count is unknown until a
    #: strip is measured, so the UI must grow its slots from what the preview reports.
    roll_discovery: bool = False
    #: Previews are cut from one pass over the whole strip; previewing one frame again shows the same pixels.
    strip_pass: bool = False
    #: Film is changed by hand and nothing reports it, so frame picks and crops last for one batch.
    manual_holder: bool = False
    #: One frame at a time in a gate that does not move, so there is nothing to frame. With
    #: `can_eject` it is a slide feeder: an eject lets the next scan take in the next slide.
    fixed_gate: bool = False
    #: Film formats the transport must be told, because it cannot measure the frame length
    #: itself. Empty when the holder fixes it.
    film_formats: tuple[str, ...] = ()  # not empty = a scan needs one of these
    #: Film types the transport takes, as `params.FILM_TYPES` keys. Empty when it is told
    #: nothing about the film and reads whatever is loaded.
    film_types: tuple[str, ...] = ()
    max_samples: int = 1  # per-line multi-sample bound; 1 = single read
    superfine: bool = False  # one line per pass, slower, owes the host no registration
    #: The bands that the CCD rows leave in a fast pass can be removed (`ScanParams.deband`).
    deband: bool = False
    #: A diffuser the transport can move into the light path (Minolta's Grain Dissolver).
    grain_dissolver: bool = False
    button_scan: bool = False  # front-panel buttons the backend can poll (`poll_button`)
    #: One metered exposure can be reused for every later scan (`ScanParams.exposures`).
    exposure_lock: bool = False
    #: The metered exposure can be scaled per channel before the pass (`ScanParams.analog_gain_ev`).
    analog_gain: bool = False
    #: Metering can keep the unit's white balance or set each channel apart (`ScanParams.lock_white_balance`).
    white_balance_lock: bool = False
    #: The unit can measure its shading correction again with nothing loaded (`calibrate`).
    calibrate: bool = False

    def multi_exposure_at(self, dpi: int) -> bool:
        return self.multi_exposure and (not self.multi_exposure_dpi or int(dpi) in self.multi_exposure_dpi)

    def fixed_multi_exposure_at(self, dpi: int) -> bool:
        return self.multi_exposure_fixed and self.multi_exposure_at(dpi)

    def multi_pass_at(self, dpi: int) -> bool:
        return self.max_n_passes > 1 and (not self.multi_pass_dpi or int(dpi) in self.multi_pass_dpi)


@dataclass(frozen=True)
class ScannerDevice:
    id: str  # backend-native device address, e.g. "plustek:libusb:001:008"
    vendor: str
    model: str
    capabilities: ScannerCapabilities


class ScannerSession(Protocol):
    """An exclusive hold on one device: opened once, N scans, released once.

    The handover seam for batch/roll workflows that must own the transport for a
    whole strip. Both close() and eject() are terminal and idempotent; eject()
    returns False once the session is closed.
    """

    device_id: str

    def scan(
        self,
        params: ScanParams,
        progress: Callable[[float, str], None],
        cancel: threading.Event,
    ) -> ScanResult: ...
    def eject(self) -> bool:
        """Eject the medium and end the session. False when the device has no eject action
        or the session is closed."""
        ...

    def close(self) -> None: ...
    def __enter__(self) -> "ScannerSession": ...
    def __exit__(self, *exc: object) -> None: ...


class ScannerBackend(Protocol):
    """One scanner transport. Implementations live outside NegPy where the device warrants it.

    Obligations beyond the signatures:

    - `list_devices` drops devices whose `capabilities.sources` is empty; a film
      scanner with no selectable source must still populate it or it never appears.
    - `scan` raises `TransientScanError` for retryable transport failures and a plain
      exception for everything else — that choice is the backend's alone.
    - `scan` reports progress as `progress(fraction)`, or `progress(fraction, phase)`
      when it has more than one phase to distinguish. The fraction is relative to
      the phase, not the scan, so a backend reporting several rewinds to 0.0 at each
      one and the label is what makes that legible. A caller supplying `progress`
      must therefore accept the phase as optional, defaulting it to "Scanning".
    - `eject` returns False for a device with no eject action; it raises only when a
      present eject genuinely fails.
    - The constructor raises `ScannerUnavailable` when the driver is missing, with an
      install hint in the message.
    """

    def list_devices(self) -> list[ScannerDevice]: ...
    def refresh_devices(self) -> list[ScannerDevice]:
        """Re-enumerate, bypassing any cache. `return self.list_devices()` is a valid answer."""
        ...

    def scan(
        self,
        device_id: str,
        params: ScanParams,
        progress: Callable[[float, str], None],
        cancel: threading.Event,
    ) -> ScanResult: ...
    def open_session(self, device_id: str) -> ScannerSession: ...
    def eject(self, device_id: str) -> bool: ...
