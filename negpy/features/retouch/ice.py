"""ICE dust removal by nkscan, on a scan as it came off the scanner."""

from dataclasses import replace
from typing import Any, Optional

import negpy_core
import numpy as np

from negpy.features.retouch.models import IceSettings
from negpy.infrastructure.loaders.coolscan import ScanOrigin
from negpy.kernel.system.i18n import mark
from negpy.kernel.system.logging import get_logger

logger = get_logger(__name__)

# What became of ICE in a decode. "" is a decode it had no part in, which leaves IR Removal to the render.
ICE_CLEANED, ICE_MISSING, ICE_FAILED = "cleaned", "missing", "failed"
ICE_MESSAGES = {
    ICE_MISSING: mark("ICE is not available, so this photo is not cleaned. Update nkscan, or set Method to Standard."),
    ICE_FAILED: mark("ICE cannot read this scan, so this photo is not cleaned. Set Method to Standard."),
}

# The relative change where the Marked overlay starts and where it is at full strength. Below the
# first, ICE has moved little more than the grain.
_MARK_FROM, _MARK_FULL = 0.06, 0.2

# The infrared level a Coolscan meters clear film to. ICE's "too dark to rebuild" level is fixed against it.
_CLEAR_IR = 0.85 * 65535.0
# Past this gain the infrared holds too few levels to tell dust from noise, and ICE refuses the scan.
_MAX_IR_GAIN = 8.0

_PLANES = ("red", "green", "blue")


def ice_available() -> bool:
    """False without nkscan, or with one that cleans only during a scan."""
    try:
        import nkscan
    except ImportError:
        return False
    return hasattr(nkscan, "clean_dust")


def _samples(plane: np.ndarray) -> np.ndarray:
    """The 16-bit samples of a plane, exact for one the loader divided by 65535."""
    if plane.dtype == np.uint16:
        return plane
    return np.rint(plane * np.float32(65535.0)).astype(np.uint16)


def _metered_ir(ir: np.ndarray, valid: Optional[np.ndarray]) -> np.ndarray:
    """*ir* raised until clear film is as bright as on a Coolscan, with no dust where *valid* is False."""
    sample = ir[::4, ::4] if valid is None else ir[::4, ::4][valid[::4, ::4].astype(bool)]
    if not sample.any():
        return ir
    # Over half the bright end: a film holder can cover most of a scan.
    clear = float(np.median(sample[sample > np.percentile(sample, 99) / 2]))
    gain = min(max(_CLEAR_IR / clear, 1.0), _MAX_IR_GAIN)
    if gain > 1.0:
        ir = np.minimum(np.rint(ir * np.float32(gain)), np.float32(65535.0)).astype(np.uint16)
    return ir if valid is None else np.where(valid.astype(bool), ir, np.uint16(min(clear * gain, 65535.0)))


def ice_clean(
    rgb: np.ndarray,
    ir: np.ndarray,
    scan: ScanOrigin,
    *,
    threshold: Optional[float] = None,
    fine: bool = False,
    calibration: Any = None,
    valid: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, Any]:
    """(cleaned uint16 RGB, mask of the rebuilt pixels, calibration to reuse).

    Give it the whole scan before any orientation, slice, gain or gamma: ICE's dither follows the
    pixel's place in the frame. *threshold* is how far below clear film infrared must fall to count
    as dust, as a fraction of full scale; None is ICE's own. A scan from an unknown scanner takes nkscan's
    default constants, and *valid* marks where its infrared is real."""
    import nkscan

    settings = nkscan.DustSettings(scan.model, scan.dpi, film=scan.film, quality="fine" if fine else "normal")
    if threshold is not None:
        settings.margin = 1.0 - threshold
    planes = _samples(rgb)
    infrared = _samples(ir) if scan.model is not None else _metered_ir(_samples(ir), valid)
    result = nkscan.clean_dust({name: planes[..., i] for i, name in enumerate(_PLANES)}, infrared, settings, calibration)
    return np.stack([result.colors[name] for name in _PLANES], axis=-1), result.mask, result.calibration


def ice_scan(
    rgb: np.ndarray, ir: np.ndarray, scan: ScanOrigin, ice: IceSettings, valid: Optional[np.ndarray] = None
) -> tuple[np.ndarray, dict]:
    """The cleaned RGB, and the loader metadata of the run: its status, the relative change
    of each pixel and the share of the frame ICE rebuilt. A scan ICE cannot clean comes back as it was.
    B&W gives no status, which leaves it to the standard repair."""
    scan = replace(scan, film=scan.film or ice.film)
    if scan.film == "mono":
        return rgb, {}
    if not ice_available():
        logger.warning("ICE needs an nkscan with clean_dust; the scan is not cleaned")
        return rgb, {"ice_status": ICE_MISSING}
    try:
        cleaned, mask, _calibration = ice_clean(rgb, ir, scan, threshold=ice.threshold, fine=ice.fine, valid=valid)
    except Exception as e:
        logger.warning("ICE could not clean the scan: %s", e)
        return rgb, {"ice_status": ICE_FAILED}
    # Dust dims every channel alike, so green stands for the three.
    before, after = rgb[..., 1].astype(np.float32), cleaned[..., 1].astype(np.float32)
    change = np.abs(after - before) / np.maximum(np.maximum(after, before), np.float32(1.0))
    return cleaned, {"ice_status": ICE_CLEANED, "ice_change": change, "ice_share": float(mask.mean())}


def ice_mark(change: np.ndarray, max_edge: int) -> np.ndarray:
    """The strength of the Marked overlay, 0 to 1. Averaged down to *max_edge* first, which evens out the grain."""
    h, w = change.shape
    scale = max_edge / max(h, w)
    if scale < 1.0:
        change = negpy_core.resize_area(np.ascontiguousarray(change), (max(1, round(w * scale)), max(1, round(h * scale))))
    return np.clip((change - np.float32(_MARK_FROM)) / np.float32(_MARK_FULL - _MARK_FROM), 0.0, 1.0)
