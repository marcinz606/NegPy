from negpy.kernel.system.i18n import tr
import math
import re
import subprocess
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Callable

import negpy_core
import numpy as np

from negpy.kernel.system.text import count_of
from negpy.infrastructure.scanners.base import (
    ScanMode,
    ScannerCapabilities,
    ScannerDevice,
    ScannerUnavailable,
    TransientScanError,
)
from negpy.infrastructure.scanners.canoscan_9000f import CanoScan9000F, HolderRollSession, film_capabilities, is_canoscan_9000f
from negpy.infrastructure.scanners.params import (
    CANONICAL_DPI_STOPS,
    ScanParams,
    cap_window_extent,
    clamp_frame_offset_mm,
    dpi_stops_in_range,
    film_reads_positive,
)
from negpy.infrastructure.scanners.per_frame_roll import PerFrameRollSession
from negpy.infrastructure.scanners.result import ScanResult
from negpy.infrastructure.scanners.roll import RollSession
from negpy.kernel.system.logging import get_logger

logger = get_logger(__name__)

_SOURCE_MAP: dict[str, ScanMode] = {
    "negative": ScanMode.NEGATIVE,
    "negative film": ScanMode.NEGATIVE,
    "color negative": ScanMode.NEGATIVE,
    "positive": ScanMode.POSITIVE,
    "positive film": ScanMode.POSITIVE,
    "slide": ScanMode.POSITIVE,
    "transparency": ScanMode.TRANSPARENCY,
    "transparency adapter": ScanMode.TRANSPARENCY,
    "transparency unit": ScanMode.TRANSPARENCY,
    "tpu": ScanMode.TRANSPARENCY,
    "film": ScanMode.TRANSPARENCY,
}

# Legacy SANE option py_names that expose a dedicated infrared channel/scan.
# Their presence-only capability behavior predates Coolscan support.
_IR_OPTION_NAMES = ("ir", "preview_ir")

# coolscan3's exact boolean option carries IR inline as a fourth sample while still
# reporting SANE_FRAME_RGB. Other Nikon backends spell it the same way with different
# semantics, so it must stay backend-scoped.
_COOLSCAN3_IR_OPTION_NAME = "infrared"

# Vendor eject/unload action option (SANE_TYPE_BUTTON on the coolscan3 backend).
# Presence-only, like _find_ir_option: a device without it has no eject.
_EJECT_OPTION_NAMES = ("eject",)

# python-sane 2.9.2 cannot activate a SANE_TYPE_BUTTON: every setter raises, verified
# on an LS-50. So eject shells out to `scanimage --eject`, which performs the C-level
# sane_control_option SET_VALUE. scanimage then runs a spurious sane_start that exits
# non-zero with "out of documents". The eject has already fired, so that exit is expected.
_EJECT_TIMEOUT_S = 30.0
_EJECT_BENIGN_STDERR_MARKERS = ("out of documents", "no documents", "no more documents")

# Standard SANE option-unit enum values. Kept local so capability detection
# does not require importing the optional python-sane extension.
_SANE_UNIT_PIXEL = 1
_SANE_UNIT_MM = 3

_PIEUSB_PREFIX = "pieusb:"
_COOLSCAN3_PREFIX = "coolscan3:"

# Stable SANE status strings for transport glitches worth one retry, such as a USB
# hiccup mid-strip. A real error (bad option, missing frame) carries a different
# message and must fail fast.
_TRANSIENT_IO_MARKERS = ("error during device i/o", "device busy")


def _as_scan_error(exc: Exception, message: str) -> Exception:
    """Re-type a SANE failure so the service can retry without reading messages."""
    msg = str(exc).lower()
    cls = TransientScanError if any(marker in msg for marker in _TRANSIENT_IO_MARKERS) else RuntimeError
    return cls(message)


def _strip_net_prefix(device_id: str) -> str:
    """Drop a leading `net:<host>:` so backend-prefix checks work over saned.

    Handles both `net:10.0.0.100:coolscan3:...` and bracketed IPv6 hosts
    (`net:[2001:db8::1]:coolscan3:...`).
    """
    if not device_id.startswith("net:"):
        return device_id
    rest = device_id[len("net:") :]
    if rest.startswith("["):  # bracketed IPv6 host
        close = rest.find("]:")
        return rest[close + 2 :] if close > 0 else device_id
    host, sep, backend_part = rest.partition(":")
    return backend_part if sep and host else device_id


def _mode_has_rgbi(opt) -> bool:
    """True if the device offers an RGBI scan mode (RGB + infrared, e.g. pieusb)."""
    if "mode" not in opt:
        return False
    constraint = opt["mode"].constraint
    if not isinstance(constraint, (list, tuple)):
        return False
    return any(str(v).strip().lower() == "rgbi" for v in constraint)


def _infer_film_scanner(opt, device_id: str, device_type: str = "") -> bool:
    """Heuristically decide a device is a dedicated film scanner lacking a film `source`.

    Signals: the SANE device type "film scanner", an RGBI mode, an `invert` option described
    as negative-film correction, or a known film-scanner backend prefix. Kept narrow to avoid
    matching plain flatbeds.
    """
    if device_type.strip().lower() == "film scanner":
        return True
    if _mode_has_rgbi(opt):
        return True
    invert = opt["invert"] if "invert" in opt else None
    if invert is not None:
        desc = str(getattr(invert, "desc", "") or "").lower()
        if "negative" in desc and "film" in desc:
            return True
    # Preserve pieusb's historical direct-ID inference. Coolscan support is
    # saned-aware because the tested scanner is remote.
    return device_id.startswith(_PIEUSB_PREFIX) or _strip_net_prefix(device_id).startswith(_COOLSCAN3_PREFIX)


def _resolve_install_hint() -> str:
    if sys.platform == "darwin":
        return tr("Install: brew install sane-backends && uv sync --group sane")
    if sys.platform.startswith("linux"):
        return tr("Install: sudo apt install libsane-dev && uv sync --group sane")
    return tr("Scanner support is not available on this platform.")


def _preload_libsane() -> None:
    """Load libsane.so.1 globally before the _sane C extension is dlopened.

    AppImages set LD_LIBRARY_PATH to their own _internal/ dir. Without this,
    the dynamic linker may fail to find the host's libsane.so.1 when resolving
    _sane.so's DT_NEEDED entries, even though ldconfig knows where it is.
    Loading it explicitly with RTLD_GLOBAL puts it in the process symbol table
    first so _sane.so can bind to it correctly.
    """
    import ctypes
    import ctypes.util

    name = ctypes.util.find_library("sane") or "libsane.so.1"
    try:
        ctypes.CDLL(name, mode=ctypes.RTLD_GLOBAL)
        logger.debug(f"preloaded {name}")
    except OSError as e:
        logger.warning(f"could not preload libsane ({name}): {e}")


def _detect_dpi(opt) -> tuple[int, ...]:
    axis = tuple(sorted(_resolve_resampled_resolutions(opt).keys()))
    plain: tuple[int, ...] | None = None
    if "resolution" in opt:
        constraint = opt["resolution"].constraint
        # python-sane: list == enumerated values, tuple == (min, max, step) range.
        if isinstance(constraint, list):
            plain = tuple(sorted(int(c) for c in constraint))
        elif isinstance(constraint, tuple) and len(constraint) >= 2:
            plain = dpi_stops_in_range(constraint[0], constraint[1])
        else:
            plain = CANONICAL_DPI_STOPS
    # Prefer the x/y-derived ladder whenever it reaches higher: some backends (confirmed on
    # this project's reference Epson V500, over epkowa/interpreter) expose `resolution` as an
    # artificially narrow convenience subset of the device's real native resolution — which,
    # since one axis is typically CCD-pitch-limited and the other stepper-motor-step-limited,
    # can only be reached by setting `x_resolution`/`y_resolution` independently. See
    # _resolve_resampled_resolutions: a target whose exact value isn't native on both axes is
    # still reachable by resampling the coarser axis up to match, so `axis` already covers (and
    # supersedes) the plain square-intersection case, at no extra cost when they coincide.
    if axis and (plain is None or max(axis) > max(plain)):
        return axis
    if plain is not None:
        return plain
    return axis  # () when the device has no resolution info of any kind.


def _resolve_square_resolutions(opt) -> tuple[int, ...]:
    """DPI values settable identically on both axes via `x_resolution`/`y_resolution`, with no
    resampling needed. A strict subset of _resolve_resampled_resolutions's keys — kept as its
    own function since "zero resampling" is occasionally the more precise thing to ask for.

    Returns the sorted intersection of both axes' discrete value sets when both are present as
    enumerated lists (not e.g. a plain min/max range). Empty when either option is absent, not
    a discrete list, or the two axes' value sets don't overlap.
    """
    if "x_resolution" not in opt or "y_resolution" not in opt:
        return ()
    x_constraint = opt["x_resolution"].constraint
    y_constraint = opt["y_resolution"].constraint
    if not isinstance(x_constraint, list) or not isinstance(y_constraint, list):
        return ()
    x_values = {int(v) for v in x_constraint}
    y_values = {int(v) for v in y_constraint}
    return tuple(sorted(x_values & y_values))


def _resolve_resampled_resolutions(opt) -> dict[int, int]:
    """Target DPI -> native y_resolution to request, reaching resolutions beyond what either
    axis alone (or their exact intersection) offers by resampling the slower axis up to match.

    `x_resolution` is always requested at the exact target: on the reference device (Epson
    V500, epkowa/interpreter) it is the sensor-pitch axis and has a native step at every target
    worth offering. `y_resolution` — the carriage/stepper axis, whose native ladder can differ
    from x's and even change shape between sources (confirmed: TPU mode drops 3200/6400 from
    this device's y ladder entirely) — is requested at the largest native value not exceeding
    the target, and the gap is resampled up in software afterward.

    Deliberately upsample-only: interpolating in more rows than the stepper actually moved
    is an honest resample of real data, never inventing detail a downsample would have thrown
    away. Empty when either axis option is absent or not a discrete list. A target below the
    y axis's own minimum has no native value to upsample from and is omitted, not clamped.
    """
    if "x_resolution" not in opt or "y_resolution" not in opt:
        return {}
    x_constraint = opt["x_resolution"].constraint
    y_constraint = opt["y_resolution"].constraint
    if not isinstance(x_constraint, list) or not isinstance(y_constraint, list):
        return {}
    y_values = sorted(int(v) for v in y_constraint)
    result: dict[int, int] = {}
    for x in sorted(int(v) for v in x_constraint):
        native_y_candidates = [y for y in y_values if y <= x]
        if native_y_candidates:
            result[x] = max(native_y_candidates)
    return result


def _detect_depths(opt) -> tuple[int, ...]:
    if "depth" not in opt:
        return tuple(sorted(_color_modes_by_depth(opt))) or (8, 16)
    constraint = opt["depth"].constraint
    if not isinstance(constraint, list):
        return (8, 16)
    # Drop lineart (1-bit): useless for film, and it clutters the UI.
    depths = tuple(sorted(int(d) for d in constraint if int(d) >= 8))
    return depths or (8, 16)


def _detect_explicit_sources(opt) -> tuple[ScanMode, ...]:
    if "source" not in opt:
        return ()
    constraint = opt["source"].constraint
    if not isinstance(constraint, list):
        return ()
    modes: set[ScanMode] = set()
    for s in constraint:
        s_stripped = str(s).strip().lower()
        s_base = s_stripped.split("(")[0].strip() if "(" in s_stripped else s_stripped
        mode = _SOURCE_MAP.get(s_base)
        if mode is not None:
            modes.add(mode)
    return tuple(sorted(modes, key=lambda m: list(ScanMode).index(m)))


def _detect_max_area(opt) -> tuple[float, float]:
    # opt keys are py_names (hyphens become underscores). constraint is a (min, max, step)
    # range. Pixel maxima are inclusive coordinates.
    def _upper_and_unit(name: str) -> tuple[float, int | None]:
        if name not in opt:
            return (-1.0, None)
        option = opt[name]
        constraint = option.constraint
        if isinstance(constraint, (list, tuple)) and len(constraint) >= 2:
            return (float(constraint[1]), getattr(option, "unit", None))
        return (-1.0, None)

    (br_x, unit_x), (br_y, unit_y) = _upper_and_unit("br_x"), _upper_and_unit("br_y")
    if br_x <= 0 or br_y <= 0 or unit_x != unit_y:
        return (36.0, 25.0)
    if unit_x == _SANE_UNIT_MM:
        return (br_x, br_y)
    if unit_x == _SANE_UNIT_PIXEL:
        supported_dpi = _detect_dpi(opt)
        if supported_dpi:
            native_dpi = max(supported_dpi)
            return ((br_x + 1.0) * 25.4 / native_dpi, (br_y + 1.0) * 25.4 / native_dpi)
    return (36.0, 25.0)  # default 35mm frame


def _axis_extent(opt, names: tuple[str, ...]) -> tuple[float | None, bool]:
    """Max value and int-ness of the first present option (coolscan3 px vs SANE_FIXED mm)."""
    for name in names:
        if name not in opt:
            continue
        constraint = opt[name].constraint
        hi = None
        if isinstance(constraint, tuple) and len(constraint) >= 2:
            hi = constraint[1]
        elif isinstance(constraint, list) and constraint:
            hi = max(constraint)
        if hi is not None:
            return float(hi), isinstance(hi, int)
    return None, False


def _window_to_option_values(opt, window: tuple[float, float, float, float]) -> dict[str, int | float]:
    """Normalized window (0..1) → geometry option values in each option's native type
    (coolscan3 int px, SANE_FIXED mm). tl emitted before br so a full default narrows, never inverts."""
    x1, y1, x2, y2 = window
    x_hi, x_int = _axis_extent(opt, ("br_x", "tl_x"))
    y_hi, y_int = _axis_extent(opt, ("br_y", "tl_y"))
    values: dict[str, int | float] = {}
    for name, frac, hi, is_int in (
        ("tl_x", x1, x_hi, x_int),
        ("br_x", x2, x_hi, x_int),
        ("tl_y", y1, y_hi, y_int),
        ("br_y", y2, y_hi, y_int),
    ):
        if hi is None or name not in opt:
            continue
        value = frac * hi
        values[name] = int(round(value)) if is_int else float(value)
    return values


def _feed_pitch_mm(opt) -> float:
    """One frame pitch along the feed axis: the `subframe` option's range max.

    coolscan3 positions the scan at frame_pitch x (N-1) + subframe, and caps
    subframe at exactly one pitch (37.83 mm on an LS-50) — past that you would
    simply index the next frame. 0.0 when the device has no usable range.
    """
    if "subframe" not in opt:
        return 0.0
    constraint = opt["subframe"].constraint
    if isinstance(constraint, tuple) and len(constraint) >= 2 and constraint[1]:
        return float(constraint[1])
    return 0.0


def _frame_extent_cap(opt, offset_mm: float) -> float | None:
    """Feed-axis fraction scannable under a positive offset (None = no cap).

    The scanner delivers film only up to one pitch past the frame start — any
    frame, mid-strip included (measured offset + delivered ≈ 38.0 mm on an
    LS-50) — and pads the overrun with black, so the window must shrink by the
    offset. The subframe range max is the pitch, just under the measured limit.
    """
    if offset_mm <= 0:
        return None
    pitch = _feed_pitch_mm(opt)
    if pitch <= 0:
        return None
    return max(0.0, 1.0 - offset_mm / pitch)


def _apply_frame_offset(dev, offset_mm: float) -> None:
    """Set coolscan3 `subframe` (feed-axis offset, mm) if present. Absent → skip; set fails → raise.

    Always written, including 0.0 — options latch on an open handle, so a scan
    on a held session must reset a previous frame's offset, not skip it.
    """
    opt = dev.opt if hasattr(dev, "opt") else {}
    if "subframe" not in opt:
        return
    try:
        dev.subframe = float(offset_mm)
    except Exception as e:
        raise RuntimeError(tr("Could not set frame offset (subframe)={value}: {value1}", value=offset_mm, value1=e)) from e


def _apply_scan_window(dev, option_map, window: tuple[float, float, float, float] | None) -> None:
    """Set tl_x/tl_y/br_x/br_y from a normalized window, if any. No-op on None.

    Must be called before every dev.start() a scan makes, not just the first: a
    device that does a second full pass under a different `source` (the 'source'
    IR strategy) can reset or re-range its geometry options on that switch, and a
    silent per-pass window mismatch there yields two differently-shaped arrays.
    """
    if window is None:
        return
    for name, value in _window_to_option_values(option_map, window).items():
        if hasattr(dev, name):
            setattr(dev, name, value)


def _find_ir_option(opt) -> str | None:
    """Return a legacy dedicated-IR option, preserving presence-only behavior."""
    for key in opt:
        if str(key).lower().replace("-", "_").strip("_") in _IR_OPTION_NAMES:
            return str(key)
    return None


def _find_scan_exposure_time_option(opt) -> str | None:
    """Return the device's `scan-exposure-time` option key, if present."""
    for key in opt:
        if str(key).lower().replace("-", "_") == "scan_exposure_time":
            return str(key)
    return None


def _find_eject_option(opt) -> str | None:
    """Return the device's vendor eject/unload action option, if any."""
    for key in opt:
        if str(key).lower().replace("-", "_").strip("_") in _EJECT_OPTION_NAMES:
            return str(key)
    return None


def _scanimage_eject(device_id: str) -> None:
    """Press the vendor eject button via `scanimage --eject`.

    The only working path: python-sane cannot activate a SANE_TYPE_BUTTON (see
    _EJECT_* notes above). The device must already be closed — SANE allows a
    single open handle and scanimage opens its own. scanimage runs a spurious
    scan after the press and exits non-zero with "out of documents"; the eject
    has fired by then, so that specific failure is treated as success.
    """
    try:
        proc = subprocess.run(
            ["scanimage", "-d", device_id, "--eject"],
            capture_output=True,
            text=True,
            timeout=_EJECT_TIMEOUT_S,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(tr("Cannot eject: `scanimage` (sane-utils) is not installed")) from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(tr("Eject timed out after {value:g}s for {value1!r}", value=_EJECT_TIMEOUT_S, value1=device_id)) from exc

    if proc.returncode == 0:
        return
    stderr = (proc.stderr or "").lower()
    if any(marker in stderr for marker in _EJECT_BENIGN_STDERR_MARKERS):
        return
    detail = (proc.stderr or "").strip() or f"exit code {proc.returncode}"
    raise RuntimeError(tr("scanimage --eject failed for {value!r}: {value1}", value=device_id, value1=detail))


def _sane_container_depth(requested_depth: int) -> int:
    """The container SANE ships `requested_depth` samples in — 8 or 16 bits.

    coolscan3 takes the scanner's native depth on the `depth` option (10, 12 or
    14 on some Coolscans; an LS-50 offers 8 and 14), then reports 16 back from
    get_parameters() and rescales the samples to fill the wider container. So a
    14-bit request yields full-range uint16, and the container — never the
    requested value — decides the dtype.
    """
    return 8 if requested_depth <= 8 else 16


_DEPTH_COLOR_MODE = re.compile(r"(\d+)\s*bit\s+colou?r")


def _color_modes_by_depth(opt) -> dict[int, str]:
    """Color modes keyed by sample container, for a backend that sets depth by mode name.

    avision has no `depth` option: it offers "Color" (8-bit) and "12bit Color" or "16bit Color"
    (both 16-bit containers), and some film models leave out "Color". Empty with a `depth` option.
    """
    if "depth" in opt or "mode" not in opt:
        return {}
    constraint = opt["mode"].constraint
    if not isinstance(constraint, (list, tuple)):
        return {}
    modes: dict[int, tuple[int, str]] = {}
    for value in constraint:
        name = str(value)
        lowered = name.strip().lower()
        match = _DEPTH_COLOR_MODE.fullmatch(lowered)
        bits = 8 if lowered == "color" else int(match.group(1)) if match else 0
        if bits < 8:
            continue
        container = _sane_container_depth(bits)
        if container not in modes or bits > modes[container][0]:
            modes[container] = (bits, name)
    return {container: name for container, (_, name) in modes.items()}


def _resolve_color_mode(opt, depth: int) -> str:
    """The `mode` value for a color scan at `depth`: "Color" unless the depth is in the mode name."""
    return _color_modes_by_depth(opt).get(_sane_container_depth(depth), "Color")


def _option_is_usable(option) -> bool:
    """Fail-closed capability probe: is the option active and settable?"""
    for method_name in ("is_active", "is_settable"):
        method = getattr(option, method_name, None)
        if not callable(method):
            continue
        try:
            if not bool(method()):
                return False
        except Exception:
            return False
    return True


def _find_coolscan3_ir_option(opt, device_id: str) -> str | None:
    """Return coolscan3's exact inline-IR option for direct or saned IDs."""
    if not _strip_net_prefix(device_id).startswith(_COOLSCAN3_PREFIX):
        return None
    for key in opt:
        if str(key).lower().replace("-", "_").strip("_") == _COOLSCAN3_IR_OPTION_NAME:
            return str(key)
    return None


def _find_ir_source(opt) -> str | None:
    """Return an IR-named `source` constraint value, if the device switches to IR
    via source string (e.g. Plustek, or genesys's "Transparency Adapter Infrared")."""
    if "source" not in opt:
        return None
    constraint = opt["source"].constraint
    if not isinstance(constraint, (list, tuple)):
        return None
    for s in constraint:
        s_lower = str(s).strip().lower()
        if "ir" in s_lower or "infrared" in s_lower:
            return str(s)
    return None


def _detect_ir(opt, device_id: str = "") -> bool:
    if _mode_has_rgbi(opt):
        return True
    if _find_ir_option(opt) is not None:
        return True
    coolscan_ir = _find_coolscan3_ir_option(opt, device_id)
    if coolscan_ir is not None and _option_is_usable(opt[coolscan_ir]):
        return True
    return _find_ir_source(opt) is not None


def _has_usable_option(opt, name: str) -> bool:
    """True if `name` is present AND the device will actually accept it.

    Presence alone is not capability: a backend advertises an option it has
    compiled in, then marks it SANE_CAP_INACTIVE for devices that lack the
    feature. coolscan3 does exactly this — an LS-50 carries `ae`/`samples_per_scan`
    but reports them inactive. Gating on presence would offer a control whose
    every non-default value SaneBackend.scan() then refuses.
    """
    return name in opt and _option_is_usable(opt[name])


def _resolve_transparency_source(opt) -> str | None:
    """Return the device's `source` constraint value that maps to ScanMode.TRANSPARENCY.

    Reuses _SOURCE_MAP (already used for capability detection) so the two stay in sync.
    None when the device has no `source` option or no transparency-mapped choice — e.g.
    dedicated film scanners with no flatbed to switch away from.
    """
    if "source" not in opt:
        return None
    constraint = opt["source"].constraint
    if not isinstance(constraint, list):
        return None
    for value in constraint:
        stripped = str(value).strip().lower()
        base = stripped.split("(")[0].strip() if "(" in stripped else stripped
        if _SOURCE_MAP.get(base) == ScanMode.TRANSPARENCY:
            return str(value)
    return None


def _resolve_film_type(opt, film_type: str) -> str | None:
    """Return the device's `film_type` constraint value matching NegPy's negative/positive
    concept, via the same reversal-stock logic used for exposure math (film_reads_positive).
    None when the device has no `film_type` option or no matching choice.
    """
    if "film_type" not in opt:
        return None
    constraint = opt["film_type"].constraint
    if not isinstance(constraint, list):
        return None
    wants_positive = film_reads_positive(film_type)
    keyword = "positive" if wants_positive else "negative"
    for value in constraint:
        if keyword in str(value).strip().lower():
            return str(value)
    return None


def _detect_auto_exposure(opt) -> bool:
    """True if the device exposes usable hardware auto-exposure (SANE `ae`).
    UI-gating only — scan() fails loud on its own if an unavailable option is requested."""
    return _has_usable_option(opt, "ae")


# avision's `multi-sample` is a boolean (two reads per line); coolscan's `samples-per-scan` is a count.
_SAMPLES_OPTION_NAMES = ("multi_sample", "samples_per_scan")


def _find_samples_option(opt) -> str | None:
    """Return the device's per-line multi-sample option key, in either name convention."""
    for key in opt:
        if str(key).lower().replace("-", "_") in _SAMPLES_OPTION_NAMES:
            return str(key)
    return None


def _samples_option_is_count(option) -> bool:
    constraint = getattr(option, "constraint", None)
    return isinstance(constraint, tuple) and len(constraint) >= 2


def _detect_max_samples(opt) -> int:
    """Highest per-line sample count the device accepts; 1 when it has no usable option."""
    name = _find_samples_option(opt)
    if name is None or not _option_is_usable(opt[name]):
        return 1
    option = opt[name]
    if _samples_option_is_count(option):
        return max(1, int(option.constraint[1]))
    return 2


def _detect_scan_exposure_time(opt) -> tuple[int, int] | None:
    """Return (min_us, max_us) when the device has a usable ``scan-exposure-time`` option.

    python-sane may expose it as ``scan_exposure_time`` or ``scan-exposure-time``;
    handles both conventions. Values are in microseconds — genesys reports plain ints,
    other backends that use SANE_FIXED carry the same numeric range when accessed via
    python-sane.
    """
    name: str | None = None
    for key in opt:
        if str(key).lower().replace("-", "_") == "scan_exposure_time":
            name = str(key)
            break
    if not name or name not in opt:
        return None
    option = opt[name]
    if not _option_is_usable(option):
        return None
    constraint = getattr(option, "constraint", None)

    values: list[float | int] | None = None
    if isinstance(constraint, tuple) and len(constraint) >= 2:
        values = [constraint[0], constraint[1]]
    elif isinstance(constraint, list) and len(constraint) == 2:
        values = [constraint[0], constraint[1]]
    if values is not None:
        try:
            lo_ = int(float(values[0]))
            hi_ = int(float(values[1]))
            if 0 < lo_ <= hi_ and hi_ < 1_200_000_000:
                return (lo_, hi_)
        except (ValueError, TypeError, OverflowError):
            return None
    return None


def _detect_eject(opt) -> bool:
    """True when the device exposes a usable eject/unload action."""
    option_name = _find_eject_option(opt)
    return option_name is not None and _option_is_usable(opt[option_name])


def _detect_adapter_frame_capacity(opt) -> int | None:
    """Return the adapter's advertised transport bound, not an exposure count.

    None for one frame: coolscan3 reports 1..1 for a mount adapter, which holds no strip.
    """
    if "frame" not in opt:
        return None
    constraint = opt["frame"].constraint
    if isinstance(constraint, tuple) and len(constraint) >= 2:
        capacity = int(constraint[1])
    elif isinstance(constraint, list) and constraint:
        capacity = max(int(value) for value in constraint)
    else:
        return None
    return capacity if capacity > 1 else None


def _detect_adapter_frame_control(opt) -> bool:
    """True when SANE exposes a frame-position control.

    Presence is intentional: Coolscan marks this option inactive and reports a
    1..0 constraint while a feeder is parked. Capacity detection stays
    conservative, but callers still need to distinguish that state from a device
    with no frame transport control at all.
    """
    return "frame" in opt


def _require_writable_option(opt, option_name: str, absent_message: str) -> None:
    """Fail before scanner mutation when a requested SANE option cannot be written."""
    if option_name not in opt:
        raise RuntimeError(absent_message)
    is_active = getattr(opt[option_name], "is_active", None)
    if callable(is_active):
        try:
            active = bool(is_active())
        except Exception as e:
            raise RuntimeError(
                tr("Could not determine whether requested SANE option {value!r} is active: {value1}", value=option_name, value1=e)
            ) from e
        if not active:
            raise RuntimeError(tr("Requested SANE option {value!r} is inactive", value=option_name))
    is_settable = getattr(opt[option_name], "is_settable", None)
    if callable(is_settable):
        try:
            settable = bool(is_settable())
        except Exception as e:
            raise RuntimeError(
                tr("Could not determine whether requested SANE option {value!r} is settable: {value1}", value=option_name, value1=e)
            ) from e
        if not settable:
            raise RuntimeError(tr("Requested SANE option {value!r} is not settable", value=option_name))


def _caps_from_options(opt, device_id: str = "", device_type: str = "") -> ScannerCapabilities:
    """Build ScannerCapabilities from a SANE option map. Pure — no `sane` import."""
    sources = _detect_explicit_sources(opt)
    if not sources and _infer_film_scanner(opt, device_id, device_type):
        # Dedicated film scanner with no `source` option (pieusb). `sources` is only a detection
        # and UI gate, never applied to the device, so populate it to unblock scanning.
        sources = (ScanMode.NEGATIVE, ScanMode.POSITIVE, ScanMode.TRANSPARENCY)
    return ScannerCapabilities(
        ir_channel=_detect_ir(opt, device_id),
        supported_dpi=_detect_dpi(opt),
        supported_depths=_detect_depths(opt),
        sources=sources,
        max_area_mm=_detect_max_area(opt),
        auto_exposure=_detect_auto_exposure(opt),
        autofocus="autofocus" in opt,
        adapter_frame_capacity=_detect_adapter_frame_capacity(opt),
        adapter_frame_control=_detect_adapter_frame_control(opt),
        can_eject=_detect_eject(opt),
        frame_pitch_mm=_feed_pitch_mm(opt),
        exposure_time_us=_detect_scan_exposure_time(opt),
        max_samples=_detect_max_samples(opt),
    )


def _split_rgbi(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split an RGBI scan `(H, W, 4)` into RGB `(H, W, 3)` and IR `(H, W)`."""
    return arr[:, :, :3], arr[:, :, 3]


# Downsample width for the phase-correlation probe: cheap, and it denoises the FFT peak.
# Mirrors the same tradeoff in negpy.features.rgbscan.logic._EST_WIDTH.
_IR_ALIGN_PROBE_WIDTH = 1024
# Correlation-failure guard: past this the estimate is noise, not a real carriage offset.
_IR_ALIGN_MAX_SHIFT_FRAC = 0.02


def _align_ir_to_rgb(rgb: np.ndarray, ir: np.ndarray) -> np.ndarray:
    """Register a separately scanned IR plane onto the RGB frame by a whole-pixel shift. Only the 'source' IR strategy needs
    it: its second mechanical pass re-homes the carriage, which is not repeatable. Never sub-pixel: resampling softens a dust
    defect's dip in the IR ratio and biases the noise-calibrated stats in ir_ratio_and_gain."""
    if ir.size == 0 or rgb.shape[:2] != ir.shape[:2]:
        return ir
    ref = rgb.astype(np.float32)
    if ref.ndim == 3:
        ref = negpy_core.mean_channels(ref) if ref.shape[2] == 3 else ref.mean(axis=2)
    mov = ir.astype(np.float32)
    if mov.ndim == 3:
        mov = mov[:, :, 0]
    h, w = ref.shape[:2]
    scale = max(1.0, w / _IR_ALIGN_PROBE_WIDTH)
    if scale > 1.0:
        sz = (_IR_ALIGN_PROBE_WIDTH, max(1, round(h / scale)))
        r = negpy_core.resize_area(np.ascontiguousarray(ref), sz)
        m = negpy_core.resize_area(np.ascontiguousarray(mov), sz)
    else:
        r, m = ref, mov
    (dx, dy), _resp = negpy_core.phase_correlate(np.ascontiguousarray(r), np.ascontiguousarray(m))
    dx, dy = dx * scale, dy * scale
    if max(abs(dx), abs(dy)) > max(16.0, _IR_ALIGN_MAX_SHIFT_FRAC * w):
        return ir
    ix, iy = int(round(dx)), int(round(dy))
    if ix == 0 and iy == 0:
        return ir
    # out(x, y) = ir(x + ix, y + iy), edge-replicated. Matches estimate_shift's convention
    # with zero interpolation.
    x_idx = np.clip(np.arange(w) + ix, 0, w - 1)
    y_idx = np.clip(np.arange(h) + iy, 0, h - 1)
    return ir[y_idx][:, x_idx]


def _resample_rows_to_dpi(array: np.ndarray, *, native_dpi: int, target_dpi: int) -> np.ndarray:
    """Upsample only the row (y/carriage) axis so it represents target_dpi, leaving the column
    (x/sensor) axis untouched — see _resolve_resampled_resolutions for why only y ever needs
    this. Always an upsample (target_dpi > native_dpi is a precondition, enforced by the
    caller): interpolating in more rows than the stepper actually moved is an honest resample
    of real data, never inventing detail a downsample would have thrown away.

    Bilinear: plenty for reconciling a mechanically-limited stepper axis
    against a genuinely finer sensor axis. Not used anywhere IR is involved — see the
    capture_ir guard at the call site — since _align_ir_to_rgb documents that even
    interpolating IR data risks softening a thin dust defect's minimum.
    """
    target_rows = max(1, round(array.shape[0] * target_dpi / native_dpi))
    width = array.shape[1]
    if array.dtype == np.float32:
        return negpy_core.resize_linear(np.ascontiguousarray(array), (width, target_rows))
    return negpy_core.resize_rows_linear(np.ascontiguousarray(array), target_rows)


def _validate_inline_rgbi_parameters(
    *,
    frame_format,
    last_frame,
    pixels_per_line: int,
    lines: int,
    returned_depth: int,
    bytes_per_line: int,
    requested_depth: int,
    context: str,
) -> None:
    """Reject SANE metadata that cannot describe an inline RGBI frame."""
    if frame_format != "color":
        raise RuntimeError(tr("{value} reported SANE frame format {value1!r}; expected 'color'", value=context, value1=frame_format))
    if type(last_frame) not in (bool, int) or last_frame != 1:
        raise RuntimeError(
            tr("{value} reported last_frame={value1!r}; expected true for one inline RGBI frame", value=context, value1=last_frame)
        )
    if type(returned_depth) is not int or returned_depth not in (8, 16):
        raise RuntimeError(
            tr("{value} reported unusable sample depth {value1!r}; expected 8 or 16 bits", value=context, value1=returned_depth)
        )
    expected_container = _sane_container_depth(requested_depth)
    if returned_depth != expected_container:
        raise RuntimeError(
            tr(
                "{value} reported sample depth {value1}, but the scan requested {value2} (expected a {value3}-bit container)",
                value=context,
                value1=returned_depth,
                value2=requested_depth,
                value3=expected_container,
            )
        )
    if type(pixels_per_line) is not int or pixels_per_line <= 0 or type(lines) is not int or lines <= 0:
        raise RuntimeError(
            tr("{value} reported invalid frame dimensions {value1!r}x{value2!r}", value=context, value1=pixels_per_line, value2=lines)
        )
    expected_bytes_per_line = pixels_per_line * 4 * math.ceil(returned_depth / 8)
    if type(bytes_per_line) is not int or bytes_per_line != expected_bytes_per_line:
        raise RuntimeError(
            tr(
                "{value} reported bytes_per_line {value1!r}; expected {value2} for {value3} pixels, four channels, and {value4}-bit samples",
                value=context,
                value1=bytes_per_line,
                value2=expected_bytes_per_line,
                value3=pixels_per_line,
                value4=returned_depth,
            )
        )


def _reinterpret_channels(arr: np.ndarray, width: int, lines: int) -> np.ndarray:
    """Recover the true channel count of a frame python-sane misread.

    python-sane's C reader hardcodes 3 samples/pixel for every non-gray frame
    and reads the stream in `3 * width`-sample chunks, so a 4-sample
    inline-RGBI stream (pieusb/coolscan3 convention: SANE_FRAME_RGB with
    bytes_per_line = 4 x pixels_per_line x sample size) arrives misshaped.
    Worse, a partial final chunk is *discarded* at EOF: when `4 * lines` is
    not a multiple of 3, the stream's trailing `(4 * lines mod 3) * width`
    samples are lost. The loss is confined to the tail of the last row, so we
    drop that one edge row rather than lose the IR plane.
    """
    if width <= 0 or lines <= 0:
        return arr
    total = int(arr.size)
    expected = 4 * width * lines
    missing = expected - total
    if missing in (width, 2 * width):
        flat = arr.reshape(-1)
        # Every sample through the penultimate row is present. Reshape only that complete prefix
        # as a zero-copy view: padding a full RGBI frame merely to discard its incomplete last
        # row can double peak RAM.
        complete = (lines - 1) * width * 4
        return flat[:complete].reshape(lines - 1, width, 4)
    if total % (width * lines):
        return arr
    nch = total // (width * lines)
    if nch not in (1, 3, 4):
        return arr
    if arr.ndim == 3 and arr.shape == (lines, width, nch):
        return arr
    return arr.reshape(lines, width, nch)


def _snap_progress_callback(progress: Callable[[float], None] | None) -> Callable[[int, int], None]:
    """Adapt python-sane's `arr_snap(progress=(current, total))` per-line callback
    to NegPy's fractional `progress(float)` callable, so the UI progress bar moves
    during the blocking read instead of only jumping 0% -> 100%.

    Forwarding only — does NOT raise to abort the read early. python-sane 2.9.2's
    C reader `Py_DECREF`s the callback's return value before checking
    `PyErr_Occurred()`; `Py_DECREF(NULL)` after a raised exception is undefined
    behaviour and segfaults against the real compiled `_sane` extension.
    Cancellation stays on the pre-start/post-read `threading.Event` checks in
    SaneBackend.scan() — a mid-read cancel is honored once arr_snap() returns.
    """

    def _cb(current: int, total: int) -> None:
        if progress is None or not total or total <= 0:
            return
        try:
            progress(min(1.0, max(0.0, current / total)))
        except Exception:
            pass

    return _cb


class SaneSession:
    """Exclusive hold on one scanner: opened once, N scans, released once.

    The handover seam for batch/roll workflows that must own the device for a
    whole strip — SANE hardware is single-open, and the Coolscan feeder
    auto-parks after any session closes mid-roll. While a session is open the
    backend refuses scan()/eject() on the device and list_devices() reuses the
    cached entry instead of probing (a probe would open the held device).
    eject() ends the session: the handle must close before scanimage's own open.
    """

    def __init__(self, backend: "SaneBackend", device_id: str, dev, opened_id: str, device: ScannerDevice | None) -> None:
        self._backend = backend
        self._dev = dev
        self.device_id = device_id
        self.opened_id = opened_id
        self.device = device
        self.closed = False

    def __enter__(self) -> "SaneSession":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def scan(
        self,
        params: ScanParams,
        progress: Callable[..., None],
        cancel: threading.Event,
    ) -> ScanResult:
        """Scan one frame on the held handle. Blocks until complete or cancelled.

        `progress` is `...` rather than `[[float], None]` because SANE reports one
        phase and so calls `progress(fraction)`, while ScannerSession declares the
        `(fraction, phase)` form callers must accept; only `...` is assignable to
        both. See ScannerBackend's progress obligation.
        """
        if self.closed:
            raise RuntimeError(tr("Scanner session for {value} is closed", value=self.device_id))
        return self._backend._scan_on_device(self._dev, self.device_id, params, progress, cancel)

    def eject(self) -> bool:
        """Press the vendor eject action, if any. Always ends the session.

        Capability-gated like SaneBackend.eject(): returns False as a clean
        no-op when the device has no usable 'eject' option. The handle is
        closed either way — scanimage needs the single open slot. A closed
        session returns False.
        """
        if self.closed:
            return False
        option_map = self._dev.opt if hasattr(self._dev, "opt") else {}
        eject_option = _find_eject_option(option_map)
        has_eject = eject_option is not None and _option_is_usable(option_map[eject_option])
        self.close()
        if not has_eject:
            return False
        _scanimage_eject(self.opened_id)
        return True

    def close(self) -> None:
        """Release the device. Idempotent."""
        if self.closed:
            return
        self.closed = True
        try:
            self._dev.close()
        finally:
            self._backend._release_session(self)


class SaneBackend:
    """python-sane implementation of ScannerBackend. Only module that imports `sane`."""

    def __init__(self) -> None:
        if sys.platform.startswith("linux"):
            _preload_libsane()
        try:
            import sane  # noqa: F811
        except ImportError:
            raise ScannerUnavailable(tr("python-sane not importable. {value}", value=_resolve_install_hint())) from None
        self._sane = sane
        self._sane_initialized = False
        self._devices_cache: list[ScannerDevice] | None = None
        # Stale device id -> its post-re-enumeration id (see _open_device).
        self._id_remap: dict[str, str] = {}
        # device_id -> exclusive session holding the device (see open_session).
        self._active_sessions: dict[str, SaneSession] = {}
        self._session_lock = threading.Lock()
        self._canoscan = CanoScan9000F(self._fresh_device, self._snap_film)

    def _ensure_initialized(self) -> None:
        if self._sane_initialized:
            return
        self._sane.init()
        self._sane_initialized = True

    def list_devices(self) -> list[ScannerDevice]:
        if self._devices_cache is not None:
            return self._devices_cache

        try:
            self._ensure_initialized()
        except Exception as e:
            logger.error(f"SANE init failed: {e}")
            return []

        raw_devices = self._sane.get_devices()
        logger.info(f"SANE found {count_of(len(raw_devices), 'raw device')}: {[r[0] for r in raw_devices]}")
        devices: list[ScannerDevice] = []
        for raw in raw_devices:
            held = self._session_holding(raw[0])
            if held is not None:
                # Single-open hardware: probing would open the held device.
                if held.device is not None:
                    devices.append(held.device)
                else:
                    logger.warning(f"Device {raw[0]} is held by an active session — skipping probe")
                continue
            try:
                dev = self._open_canoscan(raw[0]) if is_canoscan_9000f(_strip_net_prefix(raw[0])) else self._sane.open(raw[0])
                caps = self._detect_caps(dev, raw[0], raw[3] if len(raw) > 3 else "")
                dev.close()
                if caps.sources:
                    devices.append(
                        ScannerDevice(
                            id=raw[0],
                            vendor=raw[1] if len(raw) > 1 else "Unknown",
                            model=raw[2] if len(raw) > 2 else raw[0],
                            capabilities=caps,
                        )
                    )
                else:
                    logger.warning(f"Device {raw[0]} has no recognised film sources — skipping")
            except Exception as e:
                logger.warning(f"Could not probe device {raw[0]}: {e}")

        # Sort so film-capable devices come first
        devices.sort(key=lambda d: (len(d.capabilities.sources) == 0, d.model))
        self._devices_cache = devices
        return devices

    def refresh_devices(self) -> list[ScannerDevice]:
        """Clear cache and rescan.

        Enough to pick up film loaded after NegPy started, despite coolscan3(5)
        BUGS claiming the --frame option is fixed at backend init: coolscan3
        senses the adapter in cs3_full_inquiry(), which sane_open() calls, so
        the re-open below rebuilds the frame option from the live strip. Do not
        add a sane.exit()/init() cycle here — sane_exit() frees the device list
        that open handles still point into.
        """
        self._devices_cache = None
        return self.list_devices()

    def _open_device(self, device_id: str):
        """Open a device, self-healing across USB re-enumeration.

        A mid-session USB re-enumeration changes the libusb address embedded in
        the SANE id (observed on the LS-50: ...:003:006 → ...:003:007), so the
        cached id goes stale and sane.open() raises "Invalid argument". On
        failure, re-list, remap to the same physical scanner, retry once, and
        remember the remap so later opens skip straight to the fresh id. Returns
        (dev, opened_id) — callers that keep addressing the device (eject) must
        use opened_id, not the stale one they passed in.
        """
        if is_canoscan_9000f(_strip_net_prefix(device_id)):
            return self._open_canoscan(device_id), device_id
        target = self._id_remap.get(device_id, device_id)
        try:
            return self._sane.open(target), target
        except Exception:
            fresh_id = self._find_reenumerated_id(device_id)
            if fresh_id is None or fresh_id == target:
                raise
            dev = self._sane.open(fresh_id)
            self._id_remap[device_id] = fresh_id
            logger.info(f"Scanner {device_id} re-enumerated; remapped to {fresh_id}")
            return dev, fresh_id

    def open_session(self, device_id: str) -> SaneSession:
        """Open an exclusive scanning session — the batch/roll handover seam.

        The device is opened once (self-healing via _open_device) and stays
        open until SaneSession.close()/eject(). One session per device.
        """
        try:
            self._ensure_initialized()
        except Exception as exc:
            raise RuntimeError(tr("Failed to initialize SANE before opening a session: {value}", value=exc)) from exc

        with self._session_lock:
            if self._session_holding(device_id) is not None:
                raise RuntimeError(tr("Scanner {value} is already held by an active session", value=device_id))
            dev, opened_id = self._open_device(device_id)
            device = next((d for d in (self._devices_cache or []) if d.id == device_id), None)
            session = SaneSession(self, device_id, dev, opened_id, device)
            self._active_sessions[device_id] = session
        return session

    def _session_holding(self, device_id: str) -> SaneSession | None:
        """The active session holding `device_id`, matching stale or remapped ids.

        Lock-free read: the only check-then-act race worth serializing is
        open_session's duplicate check, which holds _session_lock itself.
        """
        for session in self._active_sessions.values():
            if device_id in (session.device_id, session.opened_id):
                return session
        return None

    def _release_session(self, session: SaneSession) -> None:
        with self._session_lock:
            if self._active_sessions.get(session.device_id) is session:
                del self._active_sessions[session.device_id]

    def _find_reenumerated_id(self, device_id: str) -> str | None:
        """After an open failure, re-enumerate and return the scanner's new id.

        Matches by vendor+model when the stale device is still cached, else by
        the sole device sharing the backend/transport prefix (the single-scanner
        case). Returns None when no unambiguous match exists.
        """
        stale = {d.id: d for d in (self._devices_cache or [])}.get(device_id)
        try:
            fresh = self.refresh_devices()
        except Exception:
            return None
        if stale is not None:
            same = [d for d in fresh if d.vendor == stale.vendor and d.model == stale.model]
            if len(same) == 1:
                return same[0].id
        prefix = device_id.rsplit(":", 2)[0]
        same_prefix = [d for d in fresh if d.id.rsplit(":", 2)[0] == prefix]
        if len(same_prefix) == 1:
            return same_prefix[0].id
        return None

    def scan(
        self,
        device_id: str,
        params: ScanParams,
        progress: Callable[..., None],
        cancel: threading.Event,
    ) -> ScanResult:
        """Execute a one-shot scan via SANE (open, scan, close). Blocks until complete or cancelled."""

        try:
            self._ensure_initialized()
        except Exception as exc:
            raise RuntimeError(tr("Failed to initialize SANE before scanning: {value}", value=exc)) from exc

        if self._session_holding(device_id) is not None:
            raise RuntimeError(tr("Scanner {value} is held by an active session: scan through that session", value=device_id))

        if is_canoscan_9000f(_strip_net_prefix(device_id)):
            return self._canoscan.scan(device_id, self._model_name(device_id), params, progress, cancel)

        try:
            dev, _ = self._open_device(device_id)
        except Exception as e:
            raise _as_scan_error(e, tr("Failed to open scanner {value}: {value1}", value=device_id, value1=e)) from e

        try:
            return self._scan_on_device(dev, device_id, params, progress, cancel)
        finally:
            try:
                dev.close()
            except Exception:
                pass

    def _scan_on_device(
        self,
        dev,
        device_id: str,
        params: ScanParams,
        progress: Callable[..., None],
        cancel: threading.Event,
    ) -> ScanResult:
        """Scan one frame on an already-open handle. sane_cancel()s the frame when
        done (required between frames on a held session) but never closes."""
        if is_canoscan_9000f(_strip_net_prefix(device_id)):
            return self._canoscan.scan(device_id, self._model_name(device_id), params, progress, cancel)
        try:
            # IR capture strategy decides the scan mode (RGBI yields a 4th channel inline).
            ir_strategy = self._ir_strategy(dev, device_id) if params.capture_ir else None
            if params.capture_ir and ir_strategy is None:
                raise RuntimeError(tr("IR capture requested but the device exposes no usable infrared mechanism"))

            # caps.sources (Negative/Positive/Transparency) only gates the Scan button in the
            # UI today — nothing actually switches the device's `source` away from its power-on
            # default. On a flatbed+TPU device (Epson V-series etc.) that default is the
            # reflective flatbed lamp/calibration, which run against a translucent negative
            # produces badly blown highlights: light passes through the film, bounces off the
            # lid's reflective backing, and returns through the film a second time before the
            # sensor sees it. Switch to the transparency source whenever the device has one, and
            # set film_type to match, before every scan (options can reset between opens/passes,
            # so this is unconditional rather than "only if not already set"). This must happen
            # before mode/depth/resolution are set below: switching source re-ranges other
            # options on this backend (confirmed for the geometry options, tl_x/br_x/etc.), and
            # setting resolution first would apply it against the wrong (Flatbed) option state,
            # only to have it silently reset once source switches.
            option_map = dev.opt if hasattr(dev, "opt") else {}
            transparency_source = _resolve_transparency_source(option_map)
            if transparency_source is not None:
                try:
                    dev.source = transparency_source
                except Exception as e:
                    raise RuntimeError(tr("Could not set source={value!r}: {value1}", value=transparency_source, value1=e)) from e
                # Re-read: switching source can change which options (film_type, color
                # correction, resolution, etc.) become active/inactive or reset their value.
                option_map = dev.opt if hasattr(dev, "opt") else {}

            film_type_value = _resolve_film_type(option_map, params.film_type)
            if film_type_value is not None:
                try:
                    dev.film_type = film_type_value
                except Exception as e:
                    raise RuntimeError(tr("Could not set film_type={value!r}: {value1}", value=film_type_value, value1=e)) from e

            # Not every backend has a `mode` option, and coolscan3 exposes none, so touch only the
            # options the device has. Set after source/film_type above, since those can reset
            # depth/resolution to backend defaults on this device.
            if hasattr(dev, "opt") and "mode" in dev.opt:
                rgbi = ir_strategy == "rgbi" or ir_strategy == "rgbi-hw3"
                dev.mode = "RGBI" if rgbi else _resolve_color_mode(dev.opt, params.depth)
            dev.depth = params.depth

            # `resolution` alone is sometimes an artificially narrow convenience subset of what
            # the device can actually do (confirmed on this project's reference Epson V500,
            # epkowa/interpreter backend: `resolution` tops out at 1600dpi while the native
            # per-axis ladders reach 6400). When the device exposes settable-per-axis resolution
            # options, use those instead: `x_resolution` at the exact target (the sensor-pitch
            # axis has a native step at every target worth offering), `y_resolution` at the
            # nearest native value at or below it (the carriage/stepper axis, whose ladder can
            # differ from x's and even lose top-end values depending on source — confirmed: this
            # device's y ladder drops 3200/6400 entirely under the Transparency Unit). Any gap
            # between the two is resampled up in software after the read, below. This is what
            # _detect_dpi() offers in the UI, so an exact match is expected in normal use; fail
            # loudly rather than silently substitute a nearby value if it's ever missing — a
            # silent substitution here risks the same class of bug as setting resolution against
            # stale geometry did earlier, since crop/window math downstream assumes the DPI
            # actually applied.
            resampled_dpis = _resolve_resampled_resolutions(option_map)
            y_native_dpi: int | None = None
            if resampled_dpis:
                if params.dpi not in resampled_dpis:
                    raise RuntimeError(
                        tr(
                            "{value}dpi is not reachable on this device's per-axis resolution options; choose one of {value1}",
                            value=params.dpi,
                            value1=sorted(resampled_dpis),
                        )
                    )
                y_native_dpi = resampled_dpis[params.dpi]
                if y_native_dpi != params.dpi and params.capture_ir:
                    # Resampling the y axis means resampling IR too, to keep the two aligned
                    # for dust masking — but _align_ir_to_rgb documents that interpolating the
                    # IR channel at all risks softening a thin dust defect's minimum below what
                    # the detection pipeline's noise floor expects (a downsample case measured
                    # there, 0.22 -> 0.31, "shattered"). Untested for the upsample case this is,
                    # and not worth guessing on a precision-sensitive measurement: fail loudly
                    # and let the caller pick a DPI native on both axes instead.
                    raise RuntimeError(
                        tr(
                            "{value}dpi needs resampling the y axis from its native {value1}dpi, which is not supported together with IR capture. Choose a DPI native on both axes for IR scans: {value2}",
                            value=params.dpi,
                            value1=y_native_dpi,
                            value2=_resolve_square_resolutions(option_map),
                        )
                    )
                dev.x_resolution = params.dpi
                dev.y_resolution = y_native_dpi
            else:
                dev.resolution = params.dpi

            # Validate the complete requested option set before applying any of it, so a missing
            # option never leaves the feeder half-positioned.
            option_map = dev.opt if hasattr(dev, "opt") else {}
            ir_opt = _find_coolscan3_ir_option(option_map, device_id) if ir_strategy == "option" else None
            required_options: list[tuple[str, str]] = []
            if params.frame is not None:
                required_options.append(
                    ("frame", tr("Frame {value} requested but the device has no frame-selection option", value=params.frame))
                )
            if params.auto_exposure:
                required_options.append(("ae", tr("Auto-exposure requested but the device has no 'ae' option")))
            if ir_strategy == "option":
                if ir_opt is None:
                    raise RuntimeError(tr("IR option strategy selected but the device's IR option is unavailable"))
                required_options.append((ir_opt, tr("IR option strategy selected but the device's IR option is unavailable")))
            for option_name, absent_message in required_options:
                _require_writable_option(option_map, option_name, absent_message)
            samples = int(params.samples)
            max_samples = _detect_max_samples(option_map)
            if not 1 <= samples <= max_samples:
                raise RuntimeError(tr("Samples must be 1..{value}, not {value1}", value=max_samples, value1=samples))

            # Position the film before autofocus, auto-exposure or scan start. The scan blacks out
            # at the frame boundary, so below 0 is unreachable.
            offset_mm = clamp_frame_offset_mm(params.frame_offset_mm, _feed_pitch_mm(option_map))
            if params.frame is not None:
                try:
                    dev.frame = params.frame
                except Exception as e:
                    raise RuntimeError(tr("Could not set frame={value}: {value1}", value=params.frame, value1=e)) from e
                # coolscan3 clamps a frame past the loaded strip to its last one and reports only
                # an inexact set, so read it back rather than rescan that frame under this number.
                actual = getattr(dev, "frame", params.frame)
                if int(actual) != int(params.frame):
                    raise RuntimeError(
                        tr(
                            "Frame {value} is past the end of the loaded film (the scanner stopped at frame {value1})",
                            value=params.frame,
                            value1=actual,
                        )
                    )

            _apply_frame_offset(dev, offset_mm)

            # Autofocus where the device supports it. The LS-5000 powers up at an uncalibrated
            # focus position and is unfocused otherwise.
            if params.autofocus and hasattr(dev, "opt") and "autofocus" in dev.opt:
                try:
                    dev.autofocus = True
                except Exception as e:
                    raise RuntimeError(tr("Could not enable autofocus: {value}", value=e)) from e

            # Hardware auto-exposure must meter the already-positioned frame.
            if params.auto_exposure:
                try:
                    dev.ae = True
                except Exception as e:
                    raise RuntimeError(tr("Could not enable auto-exposure: {value}", value=e)) from e

            # Written on every scan, 1 included: the backend keeps the last value across scans.
            if max_samples > 1:
                samples_name = _find_samples_option(option_map)
                assert samples_name is not None
                value = samples if _samples_option_is_count(option_map[samples_name]) else samples > 1
                try:
                    setattr(dev, samples_name, value)
                except Exception as e:
                    raise RuntimeError(tr("Could not set samples={value}: {value1}", value=samples, value1=e)) from e

            # Manual scan exposure time (SANE `scan-exposure-time`), applied only when the device
            # exposes the option. A device without it ignores the request silently, so a saved
            # setting never breaks a different scanner.
            if params.exposure_time_us is not None:
                _et_name = _find_scan_exposure_time_option(option_map)
                if _et_name is not None:
                    try:
                        setattr(dev, _et_name, int(params.exposure_time_us))
                    except Exception as e:
                        raise RuntimeError(
                            tr("Could not set scan-exposure-time={value}: {value1}", value=params.exposure_time_us, value1=e)
                        ) from e

            # Inline IR through a boolean option (coolscan3 `infrared`): the 4th sample rides in the
            # same frame, with no mode or source change. IR was explicitly requested, so fail loud
            # rather than drop it.
            if ir_strategy == "option":
                if ir_opt is None:
                    raise RuntimeError(tr("IR option strategy selected but the device's IR option is unavailable"))
                try:
                    setattr(dev, ir_opt, True)
                except Exception as e:
                    raise RuntimeError(
                        tr("IR capture requested but enabling option {value!r} failed: {value1}", value=ir_opt, value1=e)
                    ) from e

            if device_id.startswith(_PIEUSB_PREFIX):
                self._set_pieusb_flags(dev, params.capture_ir)

            # offset + extent must stay within one pitch, or the overrun comes back black.
            window = params.window
            extent_cap = _frame_extent_cap(option_map, offset_mm)
            if extent_cap is not None:
                window = cap_window_extent(window, extent_cap)
            _apply_scan_window(dev, option_map, window)

            if progress:
                try:
                    progress(0.0)
                except Exception:
                    pass

            if cancel.is_set():
                dev.cancel()
                raise RuntimeError(tr("Scan cancelled before start"))

            dev.start()
            rgb_array = None
            ir_array = None
            ir_valid_mask: np.ndarray | None = None

            # Frame geometry truth, for the channel reinterpretation below. python-sane assumes 3
            # samples per pixel; see _reinterpret_channels.
            try:
                frame_format, last_frame, (px_per_line, n_lines), returned_depth, bytes_per_line = dev.get_parameters()
            except Exception:
                frame_format = None
                last_frame = None
                px_per_line = n_lines = -1
                returned_depth = bytes_per_line = -1

            if ir_strategy == "option":
                _validate_inline_rgbi_parameters(
                    frame_format=frame_format,
                    last_frame=last_frame,
                    pixels_per_line=px_per_line,
                    lines=n_lines,
                    returned_depth=returned_depth,
                    bytes_per_line=bytes_per_line,
                    requested_depth=params.depth,
                    context=f"Inline infrared frame for strategy {ir_strategy!r}",
                )

            # Read the RGB frame with arr_snap(), the numpy path. snap() goes through PIL, which is
            # 8-bit only and truncates 16-bit RGB buffers.
            try:
                rgb_array = dev.arr_snap(progress=_snap_progress_callback(progress))
            except Exception as e:
                dev.cancel()
                raise _as_scan_error(e, f"RGB scan failed: {e}") from e

            # Inline-IR frames carry infrared as the 4th channel. Recover the true shape, which
            # python-sane misreads on 4-sample frames, and split it off.
            if ir_strategy == "option" or ir_strategy == "rgbi-hw3":
                rgb_array = _reinterpret_channels(rgb_array, px_per_line, n_lines)
                if rgb_array.ndim == 3 and rgb_array.shape[2] == 4:
                    rgb_array, ir_array = _split_rgbi(rgb_array)
                else:
                    dev.cancel()
                    raise RuntimeError(
                        tr("IR strategy '{value}' yielded no 4th channel (shape={value1})", value=ir_strategy, value1=rgb_array.shape)
                    )
            elif ir_strategy == "rgbi" and rgb_array.ndim == 3 and rgb_array.shape[2] == 4:
                # Generic RGBI devices: native four-channel ndarrays split directly.
                rgb_array, ir_array = _split_rgbi(rgb_array)

            expected_dtype = np.uint16 if _sane_container_depth(params.depth) == 16 else np.uint8
            if rgb_array.dtype != expected_dtype:
                logger.warning(
                    f"Scanner returned {rgb_array.dtype} for depth={params.depth}; "
                    f"shape={rgb_array.shape}, min={rgb_array.min()}, max={rgb_array.max()}"
                )

            if cancel.is_set():
                dev.cancel()
                raise RuntimeError(tr("Scan cancelled"))

            # Legacy IR: a separate scan through an IR source string (Plustek). It is its own full
            # pass, so it reports its own 0 to 1 like the RGB pass above and needs no ir_strategy
            # conditionality.
            if ir_strategy == "source":
                try:
                    old_source = dev.source
                    ir_source = self._get_ir_source(dev)
                    if ir_source:
                        dev.source = ir_source
                    # A source switch can reset/re-range geometry options on some
                    # backends — re-apply so the IR pass covers the same window as
                    # RGB. A silent mismatch here means two differently-shaped
                    # arrays, and preview_manager's loader-side guard then drops
                    # the IR plane outright as "belongs to another frame."
                    _apply_scan_window(dev, option_map, window)
                    if progress:
                        try:
                            progress(0.0)
                        except Exception:
                            pass
                    dev.start()
                    ir_array = dev.arr_snap(progress=_snap_progress_callback(progress))
                    dev.source = old_source
                    ir_array = _align_ir_to_rgb(rgb_array, ir_array)
                except Exception as e:
                    logger.warning(f"IR scan failed, continuing without IR: {e}")
                    ir_array = None

            if progress:
                try:
                    progress(1.0)
                except Exception:
                    pass

            # Upsample the carriage/stepper (y/row) axis to match the sensor (x/column) axis
            # when the requested DPI needed native y < target — see _resolve_resampled_resolutions
            # above. x is never resampled: on the reference device it always had a native step at
            # the target already. IR capture together with a resampled DPI is rejected earlier
            # (see the guard above), so only rgb_array is ever touched here.
            if y_native_dpi is not None and y_native_dpi != params.dpi:
                rgb_array = _resample_rows_to_dpi(rgb_array, native_dpi=y_native_dpi, target_dpi=params.dpi)

            if ir_array is not None and ir_valid_mask is None:
                ir_valid_mask = np.ones(ir_array.shape[:2], dtype=np.bool_)

            return ScanResult(
                rgb=rgb_array,
                ir=ir_array[:, :, 0] if ir_array is not None and ir_array.ndim == 3 else ir_array,
                dpi=params.dpi,
                device_model=self._model_name(device_id),
                ir_valid_mask=ir_valid_mask,
            )

        finally:
            try:
                dev.cancel()
            except Exception:
                pass

    def _model_name(self, device_id: str) -> str:
        """Vendor and model from the cached device list, because an open device has neither."""
        device = next((d for d in (self._devices_cache or []) if d.id == device_id), None)
        return f"{device.vendor} {device.model}" if device else device_id

    @staticmethod
    def _snap_film(dev, progress: Callable[[float], None]) -> np.ndarray:
        try:
            dev.start()
            return dev.arr_snap(progress=_snap_progress_callback(progress))
        except Exception as e:
            raise _as_scan_error(e, f"Film scan failed: {e}") from e

    def _measure_holder(self, device_id: str, film_type: str, cancel: threading.Event, progress: Callable[..., None] | None):
        self._ensure_initialized()
        return self._canoscan.measure(device_id, film_type=film_type, progress=progress, cancel=cancel)

    def _open_canoscan(self, device_id: str, held: SaneSession | None = None):
        """Open a CanoScan 9000F, also after it slept or its cable moved.

        `pixma` names the device by its model, so the name stays the same while the USB address
        behind it goes stale. Only a new start of SANE reads the address again. That frees every
        open handle, so it waits while a session other than `held`, whose handle is closed, is open.
        """
        try:
            return self._sane.open(device_id)
        except Exception as e:
            if any(session is not held for session in list(self._active_sessions.values())):
                raise
            logger.info(f"Scanner {device_id} did not open ({e}); starting SANE again")
            self._sane.exit()
            self._sane.init()
            self._sane.get_devices()
            return self._sane.open(device_id)

    @contextmanager
    def _fresh_device(self, device_id: str) -> Iterator[Any]:
        """The device, opened again for one pass. A session that holds it takes the new handle."""
        held = self._session_holding(device_id)
        if held is not None:
            held._dev.close()
        try:
            dev = self._open_canoscan(device_id, held)
        except Exception as e:
            raise _as_scan_error(e, tr("Failed to open scanner {value}: {value1}", value=device_id, value1=e)) from e
        if held is not None:
            held._dev = dev
            yield dev
            return
        try:
            yield dev
        finally:
            dev.close()

    def detect_frames(self, device_id: str, *, film_format: str | None = None, film_type: str = "negative") -> int:
        """Frames in the film holder of a CanoScan 9000F, measured again on every call. 0 on any other device."""
        del film_format  # the width of the holder window tells 35mm from 120
        if not is_canoscan_9000f(_strip_net_prefix(device_id)):
            return 0
        return len(self._measure_holder(device_id, film_type, threading.Event(), None).frames)

    def open_roll(self, device: ScannerDevice, *, dpi: int, film_format: str | None = None, film_type: str = "negative") -> RollSession:
        del film_format
        if is_canoscan_9000f(_strip_net_prefix(device.id)):
            return HolderRollSession(device, lambda cancel, progress: self._measure_holder(device.id, film_type, cancel, progress))
        return PerFrameRollSession(self, device, dpi=dpi)

    def eject(self, device_id: str) -> bool:
        """Trigger the device's vendor eject action, if it exposes one.

        Mirrors Nikon Scan's behaviour of ejecting film at completion instead of
        leaving it parked (the LS-5000 feeder auto-parks a few minutes after any
        session closes; a parked feeder needs a power-cycle to recover mid-roll).
        Capability-gated: returns False as a clean no-op when the device has no
        active, settable 'eject' option.

        python-sane cannot press a SANE_TYPE_BUTTON, so once capability is
        confirmed the handle is closed and the button is pressed via `scanimage
        --eject` (see _scanimage_eject). Raises when the open/close or the eject fail.
        """

        try:
            self._ensure_initialized()
        except Exception as exc:
            raise RuntimeError(tr("Failed to initialize SANE before eject: {value}", value=exc)) from exc

        if self._session_holding(device_id) is not None:
            raise RuntimeError(tr("Scanner {value} is held by an active session: eject through that session", value=device_id))

        try:
            dev, opened_id = self._open_device(device_id)
        except Exception as exc:
            raise RuntimeError(tr("Failed to open scanner {value} to eject: {value1}", value=device_id, value1=exc)) from exc

        try:
            option_map = dev.opt if hasattr(dev, "opt") else {}
            eject_option = _find_eject_option(option_map)
            has_eject = eject_option is not None and _option_is_usable(option_map[eject_option])
        except Exception as exc:
            try:
                dev.close()
            except Exception:
                pass
            raise RuntimeError(tr("Could not inspect eject capability on {value!r}: {value1}", value=device_id, value1=exc)) from exc

        # Close before pressing: SANE allows a single open handle and scanimage opens its own.
        try:
            dev.close()
        except Exception as exc:
            raise RuntimeError(tr("Could not close scanner device {value!r} before eject: {value1}", value=device_id, value1=exc)) from exc

        if not has_eject:
            return False

        # opened_id, not device_id: a re-enumeration may have remapped the address.
        _scanimage_eject(opened_id)
        return True

    def _set_pieusb_flags(self, dev, capture_ir) -> None:
        """Apply hardware-specific optimizations for pieusb scanners."""
        opts = {
            "sharpen": True,
            "shading_analysis": True,
            "advance": True,
            "calibration": "from internal test",
            "correct_shading": True,
        }
        if capture_ir:
            opts["clean_image"] = False
            opts["correct_infrared"] = True

        for name, val in opts.items():
            try:
                setattr(dev, name, val)
            except Exception as e:
                logger.warning(f"Could not set SANE pieusb option {name}={val}: {e}")

    def _detect_caps(self, dev, device_id: str = "", device_type: str = "") -> ScannerCapabilities:
        """Read dev.opt to build ScannerCapabilities.

        Switches to the transparency source first, when the device has one, so geometry
        (max_area_mm, and therefore the crop-window coordinate space) reflects what a real
        film scan will actually see. On a flatbed+TPU device (Epson V-series etc.) the two
        sources cover physically different areas — this device's flatbed platen is
        215.9x297.2mm but its transparency unit is only 68.6x237.0mm — so probing with the
        power-on default (Flatbed) reports the wrong area and any crop window computed
        against it lands on the wrong, badly undersized region once the real scan switches
        source. Best-effort: falls back to whatever source the device already had if the
        switch fails, rather than aborting capability detection entirely.
        """
        opt = dev.opt if hasattr(dev, "opt") else {}
        transparency_source = _resolve_transparency_source(opt)
        if transparency_source is not None:
            try:
                dev.source = transparency_source
                opt = dev.opt if hasattr(dev, "opt") else {}
            except Exception as e:
                logger.warning(f"Could not switch {device_id!r} to {transparency_source!r} for capability probe: {e}")
        caps = _caps_from_options(opt, device_id, device_type)
        return film_capabilities(caps) if is_canoscan_9000f(_strip_net_prefix(device_id)) else caps

    @staticmethod
    def _ir_strategy(dev, device_id) -> str | None:
        """How to capture IR for this device: 'rgbi' (RGBI scan mode), 'option'
        (boolean IR option, 4th channel inline — coolscan3), 'source' (Plustek
        second scan), 'rgbi-hw3' (just 4th channel inline) or None."""
        opt = dev.opt if hasattr(dev, "opt") else {}
        backend_id = _strip_net_prefix(device_id)
        if device_id.startswith(_PIEUSB_PREFIX):
            return "rgbi-hw3"
        if _mode_has_rgbi(opt):
            return "rgbi"
        # Inline-boolean IR is a coolscan3 contract: the 4th sample in the same frame. coolscan2
        # exposes the same option name but delivers IR as a separate later frame, so do not
        # claim it here.
        if backend_id.startswith(_COOLSCAN3_PREFIX) and _find_coolscan3_ir_option(opt, device_id) is not None:
            return "option"
        if SaneBackend._get_ir_source(dev):
            return "source"
        return None

    @staticmethod
    def _get_ir_source(dev) -> str | None:
        """Find an IR-specific source string if available."""
        if not hasattr(dev, "opt"):
            return None
        return _find_ir_source(dev.opt)
