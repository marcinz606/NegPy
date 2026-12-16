"""Film strip, picture and film base regions, with their metering windows."""

from dataclasses import dataclass
from typing import Optional, Tuple

import negpy_core
import numpy as np

from negpy.domain.types import ImageBuffer
from negpy.features.geometry.logic import (
    _normalize_detection_input,
    apply_fine_rotation,
    apply_geometry_orientation,
    apply_keystone,
    apply_radial_distortion,
)

# The mask chain measures on a bounded detection grid.
RECOGNIZE_DETECT_RES = 1800

# The picture meter's inset, as a percentage of the diagonal.
DEFAULT_METER_INSET_PERCENT = 5.0

# The film base meter's inset, in detection-grid pixels.
DEFAULT_BASE_INSET_PX = 6.0

Rect = Tuple[float, float, float, float]


@dataclass(frozen=True)
class RecognizedRegions:
    """What the recognition found on one frame. Every rect is normalized in the
    transformed image, the same space as the manual analysis rect."""

    film_strip: Optional[Rect] = None
    """The outer film box (the strip's edge)."""

    picture: Optional[Rect] = None
    """The picture box (the exposed area)."""

    metering: Optional[Rect] = None
    """The picture metering window: the picture box shrunk along its diagonal."""

    film_base: Optional[Rect] = None
    """The film base block beside the picture box."""

    base_metering: Optional[Rect] = None
    """The film base metering window: the film base block shrunk by a fixed pixel margin."""

    base_log: Optional[tuple] = None
    """Raw per-channel log10 transmittance; the bounds apply the crosstalk unmix."""

    coverage: float = 0.0
    """The share of the frame the film base mask covers."""

    reason: Optional[str] = None
    """A stable failure key for the UI, or None on success."""


def recognize_regions(
    img: ImageBuffer,
    geometry: object = None,
    meter_inset_percent: float = DEFAULT_METER_INSET_PERCENT,
    base_inset_px: float = DEFAULT_BASE_INSET_PX,
) -> RecognizedRegions:
    """Recognize the picture box, the film base and the two metering windows.

    The chain measures on a downscaled copy of the transformed frame, so a large scan
    costs the same as a small one. A frame the chain cannot read returns empty rects and
    the reason, never a guess.
    """
    if img is None or img.ndim != 3 or img.shape[2] != 3 or min(img.shape[:2]) < 8:
        return RecognizedRegions(reason="frame_too_small")

    det, _ = _normalize_detection_input(np.asarray(img, dtype=np.float32), RECOGNIZE_DETECT_RES)
    det = np.ascontiguousarray(det, dtype=np.float32)
    if geometry is not None:
        det = _orient(det, geometry)
    h, w = det.shape[:2]

    # The existing gate is a fallback; the mask chain can find a closed picture itself.
    found_film = negpy_core.film_and_picture(det)
    if found_film is None:
        return RecognizedRegions(reason="no_film_edge")
    film_roi, gate = found_film
    picture_pixels = (float(gate[2]), float(gate[0]), float(gate[3]), float(gate[1]))
    found = negpy_core.recognize_regions(det, picture_pixels)
    coverage = float(found[3])
    reason = found[4]
    picture = found[0] or _rect_of(gate, w, h)
    film_base = found[1]
    if film_base is None:
        return RecognizedRegions(
            film_strip=found[5] or (_rect_of(film_roi, w, h) if film_roi is not None else None),
            picture=picture,
            coverage=coverage,
            reason=reason or "no_solid_base",
        )

    base_rect = (float(film_base[0]), float(film_base[1]), float(film_base[2]), float(film_base[3]))
    # The metering windows are derived in pixel space: the normalized space is
    # anisotropic, so shrinking there shears the rectangle.
    metering = _inset_diagonal(picture, meter_inset_percent)
    base_metering = _inset_pixels(base_rect, base_inset_px, w, h)

    base_log = measure_base_log_in(base_metering, det)
    if base_log is None:
        reason = "base_metering_too_small" if base_metering is None else "base_reading_failed"

    return RecognizedRegions(
        film_strip=found[5] or (_rect_of(film_roi, w, h) if film_roi is not None else None),
        picture=picture,
        metering=metering,
        film_base=base_rect,
        base_metering=base_metering,
        base_log=base_log,
        coverage=coverage,
        reason=reason,
    )


def _orient(img: np.ndarray, geometry: object) -> np.ndarray:
    """The frame as the render produces it, so the detection sees what the meters read."""
    det = apply_geometry_orientation(img, geometry.rotation, geometry.flip_horizontal, geometry.flip_vertical)
    if geometry.fine_rotation != 0.0:
        det = apply_fine_rotation(det, geometry.fine_rotation)
    if geometry.distortion_k1 != 0.0:
        det = apply_radial_distortion(det, geometry.distortion_k1)
    return apply_keystone(det, geometry.converge_v, geometry.converge_h)


def _rect_of(roi: tuple, width: int, height: int) -> Rect:
    """A pixel ROI as a normalized rect."""
    y1, y2, x1, x2 = roi
    return (x1 / width, y1 / height, x2 / width, y2 / height)


def _inset_diagonal(rect: Rect, inset_percent: float = DEFAULT_METER_INSET_PERCENT) -> Optional[Rect]:
    """A rect shrunk along its diagonal: the scale factor does not depend on the aspect
    ratio, so a long strip does not lose a slice of its length."""
    x0, y0, x1, y1 = rect
    if x1 <= x0 or y1 <= y0:
        return None
    ratio = 1.0 - inset_percent / 100.0
    if ratio <= 0.0:
        return None
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    half_w = (x1 - x0) * ratio / 2.0
    half_h = (y1 - y0) * ratio / 2.0
    return (cx - half_w, cy - half_h, cx + half_w, cy + half_h)


def _inset_pixels(rect: Rect, inset_px: float, width: int, height: int) -> Optional[Rect]:
    """A rect shrunk by the same pixel margin on all four sides. The margin is a width in
    pixels, so a thin band loses as much as a thick one."""
    if inset_px <= 0.0:
        return rect
    x0, y0, x1, y1 = rect
    left = x0 * width + inset_px
    top = y0 * height + inset_px
    right = x1 * width - inset_px
    bottom = y1 * height - inset_px
    if right <= left or bottom <= top:
        return None
    return (left / width, top / height, right / width, bottom / height)


def measure_base_log_in(rect: Optional[Rect], img: ImageBuffer) -> Optional[tuple]:
    """The log10 transmittance inside a normalized rect: the median of its pixels, per
    channel. None when the rect holds nothing."""
    if rect is None:
        return None
    h, w = img.shape[:2]
    x0, y0, x1, y1 = rect
    px0 = max(0, int(np.floor(x0 * w)))
    py0 = max(0, int(np.floor(y0 * h)))
    px1 = min(w, int(np.ceil(x1 * w)))
    py1 = min(h, int(np.ceil(y1 * h)))
    if px1 - px0 < 2 or py1 - py0 < 2:
        return None
    patch = np.asarray(img[py0:py1, px0:px1], dtype=np.float32).reshape(-1, 3)
    medians = np.median(patch, axis=0)
    if not np.all(np.isfinite(medians)) or np.any(medians <= 0.0):
        return None
    return tuple(float(np.log10(max(float(v), 1e-6))) for v in medians)
