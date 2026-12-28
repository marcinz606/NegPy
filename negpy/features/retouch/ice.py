"""ICE dust removal by nkscan, on a Coolscan scan as it came off the scanner."""

from typing import Any, Optional

import negpy_core
import numpy as np

from negpy.features.retouch.models import IceSettings
from negpy.infrastructure.loaders.coolscan import CoolscanScan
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


def ice_clean(
    rgb: np.ndarray, ir: np.ndarray, scan: CoolscanScan, *, threshold: Optional[float] = None, fine: bool = False, calibration: Any = None
) -> tuple[np.ndarray, np.ndarray, Any]:
    """(cleaned uint16 RGB, mask of the rebuilt pixels, calibration to reuse).

    Give it the whole scan before any orientation, slice, gain or gamma: ICE's dither follows the
    pixel's place in the frame. *threshold* is how far below clear film infrared must fall to count
    as dust, as a fraction of full scale; None is ICE's own."""
    import nkscan

    settings = nkscan.DustSettings(scan.model, scan.dpi, film=scan.film, quality="fine" if fine else "normal")
    if threshold is not None:
        settings.margin = 1.0 - threshold
    planes = _samples(rgb)
    result = nkscan.clean_dust({name: planes[..., i] for i, name in enumerate(_PLANES)}, _samples(ir), settings, calibration)
    return np.stack([result.colors[name] for name in _PLANES], axis=-1), result.mask, result.calibration


def ice_scan(rgb: np.ndarray, ir: np.ndarray, scan: CoolscanScan, ice: IceSettings) -> tuple[np.ndarray, dict]:
    """The cleaned RGB, and the loader metadata of the run: its status, the relative change
    of each pixel and the share of the frame ICE rebuilt. A scan ICE cannot clean comes back as it was."""
    if not ice_available():
        logger.warning("ICE needs an nkscan with clean_dust; the scan is not cleaned")
        return rgb, {"ice_status": ICE_MISSING}
    try:
        cleaned, mask, _calibration = ice_clean(rgb, ir, scan, threshold=ice.threshold, fine=ice.fine)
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
