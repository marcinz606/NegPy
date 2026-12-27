from negpy.kernel.system.i18n import tr
from collections.abc import Iterable
from dataclasses import dataclass, field, fields

from negpy.infrastructure.scanners.params import MAX_N_PASSES, MIN_N_PASSES, MultiExposureMode
from negpy.infrastructure.scanners.registry import DEFAULT_BACKEND_ID

Rect = tuple[float, float, float, float]

#: One 16-bit grey plane, for film with a single record such as a B&W negative.
MONO_TIFF = "TIFF (mono)"
#: What the Format combo offers, in order.
OUTPUT_FORMATS = ("TIFF", MONO_TIFF)


@dataclass(frozen=True)
class ScannerSettings:
    """Persisted scanner preferences, stored as JSON blob."""

    last_device_id: str = ""
    backend: str = DEFAULT_BACKEND_ID

    dpi: int = 3600
    depth: int = 16
    capture_ir: bool = False
    multi_exposure_mode: str = MultiExposureMode.OFF.value
    # Same-exposure repeats to stack for an SNR gain (1-9); independent of multi_exposure_mode.
    n_passes: int = MIN_N_PASSES
    autofocus: bool = True
    auto_exposure: bool = False
    # Hardware scan exposure time in microseconds (SANE `scan-exposure-time`). None is the
    # scanner default. Only meaningful when the device exposes the option.
    exposure_time_us: int | None = None
    # Let the transport remove dust itself, baked into the file it writes.
    clean: bool = False
    samples: int = 1
    superfine: bool = False
    grain_dissolver: bool = False
    # Start a scan when a button on the scanner is pressed.
    button_scan: bool = True
    # Frame length for a transport that measures the strip; None lets it decide.
    film_format: str | None = None
    film_type: str = "negative"
    output_format: str = "TIFF"
    filename_pattern: str = '{{ date }}_{{ "%03d" % seq }}'
    scan_window: Rect | None = None
    frame_offset_mm: float = 0.0
    # Feed-axis drift (mm/frame): frame N gets frame_offset_mm + (N-1) * modifier, floored at
    # 0. Corrects progressive frame-gap drift along a strip.
    frame_offset_modifier_mm: float = 0.0
    # Per-frame crop windows (an absent key means the full frame) and the strip-dialog frame
    # selection. ponytail: a dict field makes ScannerSettings unhashable. Nothing hashes it;
    # switch to a sorted tuple of pairs if that ever changes.
    frame_windows: dict[int, Rect] = field(default_factory=dict)
    selected_frames: tuple[int, ...] = ()
    # Per-frame feed-axis correction (mm) on top of frame_offset_mm + drift.
    frame_offsets: dict[int, float] = field(default_factory=dict)
    # Off keeps the strip loaded until Eject or the unit's own idle timeout.
    eject_after_batch: bool = True
    # One of nkscan_log.LEVELS.
    nkscan_log_level: str = "off"
    # Strip preview tile height (px); the width follows the device aspect.
    strip_tile_height: int = 140
    # Exposure lock: per-channel exposures metered on one frame, reused by every scan on this
    # device until unlocked, so every strip of a roll is exposed alike.
    exposure_lock: dict[str, int] | None = None
    exposure_lock_device: str = ""
    exposure_lock_frame: int = 0
    exposure_lock_at: str = ""  # ISO time of the metering run
    # Analog Gain in stops: all channels, then red, green and blue on top.
    analog_gain_ev: float = 0.0
    channel_gain_ev: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # White Balance lock per film type, only where it differs from the film's default
    # (params.locks_white_balance).
    white_balance_lock: dict[str, bool] = field(default_factory=dict)
    deband: bool = True

    def __post_init__(self) -> None:
        # JSON round-trips tuples as lists and dict keys as strings; coerce back.
        if isinstance(self.scan_window, list):
            object.__setattr__(self, "scan_window", tuple(self.scan_window))
        if isinstance(self.channel_gain_ev, list):
            object.__setattr__(self, "channel_gain_ev", tuple(float(v) for v in self.channel_gain_ev))
        if isinstance(self.frame_windows, dict):
            object.__setattr__(
                self,
                "frame_windows",
                {int(k): tuple(v) for k, v in self.frame_windows.items()},
            )
        if isinstance(self.selected_frames, list):
            object.__setattr__(self, "selected_frames", tuple(self.selected_frames))
        if isinstance(self.white_balance_lock, dict):
            object.__setattr__(self, "white_balance_lock", {str(k): bool(v) for k, v in self.white_balance_lock.items()})
        if isinstance(self.frame_offsets, dict):
            object.__setattr__(self, "frame_offsets", {int(k): float(v) for k, v in self.frame_offsets.items()})

    @classmethod
    def defaults(cls) -> "ScannerSettings":
        return cls()

    @classmethod
    def from_dict(cls, data: dict) -> "ScannerSettings":
        """Build from a persisted blob, migrating and dropping keys this version dropped.

        An unknown key must not throw: the whole blob would fall back to defaults and take
        every unrelated preference with it.
        """
        data = dict(data)
        # Pre-mode blobs only ever had one multi-exposure behavior (today's "adaptive"): a
        # checked box meant exactly that, unchecked meant none. A device without "fixed" masks it
        # in the Scan panel.
        if "multi_exposure_mode" not in data and "multi_exposure" in data:
            data["multi_exposure_mode"] = MultiExposureMode.ADAPTIVE.value if data.pop("multi_exposure") else MultiExposureMode.OFF.value
        if data.get("multi_exposure_mode") not in set(MultiExposureMode):
            data["multi_exposure_mode"] = MultiExposureMode.OFF.value
        n_passes = data.get("n_passes")
        if isinstance(n_passes, int) and not (MIN_N_PASSES <= n_passes <= MAX_N_PASSES):
            data["n_passes"] = min(max(n_passes, MIN_N_PASSES), MAX_N_PASSES)
        # A saved DNG output format loads as TIFF.
        if str(data.get("output_format", "")).upper() == "DNG":
            data["output_format"] = "TIFF"
        first, last = data.pop("frame_from", None), data.pop("frame_to", None)
        if not data.get("selected_frames") and isinstance(first, int) and isinstance(last, int) and (first, last) != (1, 1):
            data["selected_frames"] = tuple(range(first, last + 1))
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


def resolve_batch_selection(
    settings: ScannerSettings, *, capacity: int | None = None, whole_strip: bool = False
) -> tuple[tuple[int, ...], dict[int, Rect], Rect | None]:
    """(frames, per-frame windows, base window) for a BatchRequest. A named selection wins. Else a transport that measures
    the film gets () for every frame it finds, and a feeder every slot it holds: its frame count reads 0, so () would scan
    nothing. Only a single-frame device reads `scan_window`, and it ignores a selection saved for a strip."""
    if capacity is None and not whole_strip:
        return (), {}, settings.scan_window
    if settings.selected_frames:
        frames = tuple(sorted(settings.selected_frames))
        windows = {f: settings.frame_windows[f] for f in frames if f in settings.frame_windows}
        return frames, windows, None
    if whole_strip:
        return (), {}, None
    return tuple(range(1, capacity + 1)), {}, None


def parse_frame_spec(text: str) -> tuple[int, ...]:
    """Frame numbers from an operator's list: "1-6", "1,2,5", "1-3, 5". Empty means every frame.

    Raises ValueError on anything else, so a typo cannot quietly scan the wrong film.
    """
    frames: set[int] = set()
    for part in text.replace(" ", "").split(","):
        if not part:
            continue
        first, sep, last = part.partition("-")
        try:
            lo = int(first)
            hi = int(last) if sep else lo
        except ValueError:
            raise ValueError(tr("Cannot read {value!r} as a frame number", value=part)) from None
        if lo < 1 or hi < lo:
            raise ValueError(tr("{value!r} is not a frame range", value=part))
        frames.update(range(lo, hi + 1))
    return tuple(sorted(frames))


def format_frame_spec(frames: Iterable[int]) -> str:
    """The compact form of a frame selection, contiguous runs collapsed: (1,2,3,5) → "1-3,5"."""
    ordered = sorted(set(frames))
    if not ordered:
        return ""
    runs: list[list[int]] = [[ordered[0], ordered[0]]]
    for frame in ordered[1:]:
        if frame == runs[-1][1] + 1:
            runs[-1][1] = frame
        else:
            runs.append([frame, frame])
    return ",".join(str(lo) if lo == hi else f"{lo}-{hi}" for lo, hi in runs)
