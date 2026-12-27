"""Roll-aware crop calibration built on the single-frame film detector.

The module is deliberately free of Qt, storage, and file-loading concerns.  It
accepts transformed preview buffers, collects deterministic crop evidence, builds
a robust roll template, and resolves only frames that retain film-edge evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Sequence

import negpy_core
import numpy as np

from negpy.domain.types import ROI, ImageBuffer
from negpy.features.geometry.logic import (
    BORDER_SIDES,
    AutocropDetection,
    _border_inside_occupancy,
    _closest_standard_ratio,
    _detect_sprocket_band,
    _detection_luma,
    _enforce_ratio_by_occupancy,
    _get_threshold_autocrop_coords,
    _picture_occupancy_profiles,
    _place_window_by_occupancy,
    _settle_border_ramps,
    _trim_opaque_border,
    _trim_sprocket_band,
    apply_fine_rotation,
    get_autocrop_coords,
    detect_film_bounds_with_confidence,
    enforce_roi_aspect_ratio,
    measure_film_border,
    measure_film_edges,
)
from negpy.features.geometry.models import FINE_ROTATION_LIMIT
from negpy.features.geometry.skew import trusted_frame_skew
from negpy.kernel.system.logging import get_logger

logger = get_logger(__name__)


_TRUSTED_CONFIDENCE = 0.58
_MAX_AUTOMATIC_DESKEW = 8.0
_DEFAULT_SAFETY_BORDER = 0.01
# The rebate width is a roll property, so require enough agreeing frames that a few
# bright frame edges cannot move the median.
_MIN_BORDER_SAMPLES = 5
# A fit disagreeing with the consensus by more than this is reading something other than
# the film edge, so it is dropped.
_MAX_EDGE_FIT_DELTA = 0.5
_MIN_FITTED_ANGLES = 3
# How far a confirmed fit may sit from the roll before the roll wins anyway. Wide, because
# tilt is not a roll property: frames sit in the holder however they were put there, and the
# measured spread runs past 3 degrees on a roll whose angle MAD is under 0.2. Not unbounded,
# because a fit can still lock onto the wrong edge, and one that disagrees with every other
# frame by more than this probably has.
_CONFIRMED_ANGLE_TOL = 2.5
# Confidence given to a frame whose rect is the threshold box rather than a detected film
# box. Low: the box is the frame, and every real measurement on it came from the border walk.
_FALLBACK_CONFIDENCE = 0.30
# How much of the frame the threshold box must cover before a roll may fall back to it. The
# fallback rests on that box being no crop by itself; a box well inside the frame is a crop,
# and taking it as the film box crops to whatever the threshold happened to enclose.
_MIN_FALLBACK_COVERAGE = 0.9
# Confidence for a frame the roll never saw, resolved from its own crop alone. It carries a
# single frame's evidence, so it cannot claim what a pooled frame does.
_OWN_CROP_CONFIDENCE = 0.5
# Trusted frames a roll template needs. One wrong box would otherwise place every frame that
# has no box of its own. A group this small or smaller has no second frame to ask.
_MIN_TRUSTED_FRAMES = 2


# Minimum mean picture occupancy just inward of a measured border edge to trust that the
# walk actually entered the exposed picture rather than stopping at a holder ramp or inside
# a pitch-dark shadow that matches the unexposed film base.
_MIN_INSIDE_OCCUPANCY = 0.24
# Maximum MAD of the roll's pooled exposed picture width/height to enforce gate reconciliation.
_MAX_PIC_GATE_MAD = 0.025


@dataclass(frozen=True)
class CropEvidence:
    """Single-frame evidence in the final, deskewed display coordinate space."""

    key: str
    canvas_shape: tuple[int, int]
    roi: ROI | None
    correction_angle: float
    confidence: float
    target_ratio: str = "3:2"
    rebate_trim: float = 1.0
    # Set when a line fit confirmed correction_angle. Independent of `confidence`, which scores
    # the box rather than its tilt.
    angle_confident: bool = False
    supported_sides: frozenset[str] = frozenset()
    supported_corners: frozenset[str] = frozenset()
    evidence_sources: tuple[str, ...] = ()
    geometry_score: float = 0.0
    vertical_edge_contrast: float = 0.0
    vertical_edge_profile: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.float32),
        compare=False,
        repr=False,
    )
    # Per-side thickness in BORDER_SIDES order, as a fraction of the film box side. NaN
    # marks a side with no clean transition, () a frame that was never measured.
    border: tuple[float, ...] = ()
    # The same sides read by the ring alone, which trims only where the edge is brighter
    # than the picture. The walk behind `border` has no such test, so a roll too short to
    # pool a median takes this instead -- see _resolve_border.
    bright_border: tuple[float, ...] = ()
    # Per-side minimum inset past periodic sprocket perforations (BORDER_SIDES order, fraction
    # of film box side). Never shrinks below these in Image mode.
    sprocket_border: tuple[float, ...] = ()
    # True when periodic sprocket perforations were confirmed on this frame, proving real
    # film structure even when the scene itself is dark/low-contrast.
    has_sprockets: bool = False
    # Per-row and per-column [0, 1] picture occupancy profiles in canvas coordinates, used
    # to place fixed-ratio or roll-gate windows away from leftover border/rebate.
    row_occupancy: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.float32),
        compare=False,
        repr=False,
    )
    col_occupancy: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.float32),
        compare=False,
        repr=False,
    )
    # The threshold-walk box, set only when the film detector found no box. It is what
    # single-frame Auto Crop falls back to, and only a roll where *no* frame found a box
    # ever uses it -- see _threshold_fallback_frames.
    fallback_roi: ROI | None = None
    reason: str = ""


@dataclass(frozen=True)
class RollCropTemplate:
    """Robust normalized geometry shared by trustworthy frames in a roll."""

    width: float
    fallback_width: float
    height: float
    center_x: float
    top: float
    correction_angle: float
    width_mad: float
    center_mad: float
    top_mad: float
    angle_mad: float
    confidence: float
    sample_count: int
    # Roll median per side (BORDER_SIDES order); () when too few frames measured one.
    border: tuple[float, ...] = ()
    border_sample_count: int = 0
    # Built from threshold boxes because no frame in the roll found a film box. The rect it
    # carries is close to the whole frame, so only the border inset makes a crop of it.
    from_fallback: bool = False
    # Pooled post-border exposed picture gate dimensions (width/height/center/top) from frames
    # that cleanly read opposite picture edges. Anchors single-sided dark frames and rescues
    # over-cropped dark shadows without assuming a fixed strip position or aspect ratio.
    pic_width: float = 0.0
    pic_width_mad: float = 0.0
    pic_center_x: float = 0.5
    pic_width_samples: int = 0
    pic_height: float = 0.0
    pic_height_mad: float = 0.0
    pic_top: float = 0.0
    pic_height_samples: int = 0


@dataclass(frozen=True)
class ResolvedCrop:
    """Explicit crop payload ready for controller-side conflict checks."""

    key: str
    crop_rect: tuple[float, float, float, float]
    correction_angle: float
    confidence: float
    calibrated: bool


def _vertical_edge_profile(img: ImageBuffer) -> tuple[np.ndarray, float]:
    """Return a contrast-normalized vertical-edge profile for template fallback; negpy_core
    holds the rules."""
    profile, contrast = negpy_core.batch_edge_profile(np.ascontiguousarray(img, dtype=np.float32))
    return profile, contrast


def _top_edge_slope(lum: np.ndarray, roi: ROI) -> float | None:
    """Residual tilt of the film box's top edge, in degrees, or None when unreadable; negpy_core
    holds the fit. Sign matches the film detector's quad angle: the measured image-coordinate
    residual is already the additive fix."""
    return negpy_core.top_edge_slope(np.ascontiguousarray(lum, dtype=np.float32), tuple(int(v) for v in roi))


def _side_border(lum: np.ndarray, roi: ROI) -> dict[str, float]:
    """Per-side border thickness, from the edge walk with the ring measurement behind it.

    The walk reads the holder mask and the film-base sliver a camera scan compresses into
    a few pixels; the ring reads a wide bright rebate, which the walk scores as picture
    whenever it sits below bed level. A side the walk finds nothing on falls back, so a
    NaN abstention still reaches the roll median.
    """
    walked = measure_film_edges(lum, roi)
    measured = measure_film_border(lum, roi)
    return {name: walked[name] if walked[name] > 0.0 else measured[name] for name in BORDER_SIDES}


def _bright_side_border(lum: np.ndarray, roi: ROI) -> tuple[float, ...]:
    """Ring-only border thickness: the sides that are measurably brighter than the picture."""
    measured = measure_film_border(lum, roi)
    return tuple(measured[name] for name in BORDER_SIDES)


def _bridge_luma_for_sub(
    lum: np.ndarray,
    inner_roi: ROI,
    bridge_luma: float | None,
) -> float | None:
    """Rescale full-frame sprocket bridge luminance into the sprocket-free sub-image scale."""
    if bridge_luma is None or not np.isfinite(bridge_luma):
        return None
    sy1, sy2, sx1, sx2 = inner_roi
    sub = lum[sy1:sy2, sx1:sx2]
    if sub.size == 0:
        return bridge_luma
    sub_p995 = float(np.percentile(sub, 99.5))
    if not np.isfinite(sub_p995) or sub_p995 <= 1e-6:
        return bridge_luma
    return float(bridge_luma / sub_p995)


def _measure_box_borders(
    image: ImageBuffer,
    lum: np.ndarray,
    roi: ROI,
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...], bool, np.ndarray, np.ndarray]:
    """Measure per-side border, bright border, sprocket floor, and occupancy inside `roi`.

    When periodic sprocket perforations sit on any outer edge, they are stripped before the
    border walks and luminance is re-normalized inside the sprocket-free interior so bare
    light through the holes does not compress the film-base-to-picture contrast. Any side
    whose narrow interior strip still reads as flat film base or mask abstains (`NaN`) so
    the roll template anchors it instead of treating a holder stop as a clean picture edge.
    """
    h, w = image.shape[:2]
    y1, y2, x1, x2 = (int(v) for v in roi)
    bh, bw = y2 - y1, x2 - x1
    if bh < 16 or bw < 16:
        empty = np.empty(0, dtype=np.float32)
        return (
            tuple(_side_border(lum, roi)[name] for name in BORDER_SIDES),
            _bright_side_border(lum, roi),
            (0.0, 0.0, 0.0, 0.0),
            False,
            empty,
            empty,
        )

    inner_roi, sp_insets, _, bridge_luma = _trim_sprocket_band(lum, roi)
    has_sprockets = any(sp_insets)
    st, sb, sl, sr = sp_insets
    sp_fracs = (st / bh, sb / bh, sl / bw, sr / bw)

    if has_sprockets:
        sy1, sy2, sx1, sx2 = inner_roi
        sub_img = np.ascontiguousarray(image[sy1:sy2, sx1:sx2], dtype=np.float32)
        sub_lum = _detection_luma(sub_img)
        sh, sw = sy2 - sy1, sx2 - sx1
        sub_box = (0, sh, 0, sw)
        raw_side = _side_border(sub_lum, sub_box)
        settled_side = _settle_border_ramps(sub_lum, sub_box, tuple(raw_side[name] for name in BORDER_SIDES))
        raw_bright = measure_film_border(sub_lum, sub_box)
        settled_bright = _settle_border_ramps(sub_lum, sub_box, tuple(raw_bright[name] for name in BORDER_SIDES))
        bridge_sub = _bridge_luma_for_sub(lum, inner_roi, bridge_luma)
        s_row_occ, s_col_occ, _ = _picture_occupancy_profiles(sub_img, sub_box, bridge_sub)
        row_occ = np.zeros(h, dtype=np.float32)
        col_occ = np.zeros(w, dtype=np.float32)
        row_occ[sy1:sy2] = s_row_occ
        col_occ[sx1:sx2] = s_col_occ

        def _combine(sp_px: int, val: float, inner_ext: int, full_ext: int) -> float:
            if not np.isfinite(val):
                return float("nan")
            return (sp_px + val * inner_ext) / full_ext

        border = (
            _combine(st, settled_side[0], sh, bh),
            _combine(sb, settled_side[1], sh, bh),
            _combine(sl, settled_side[2], sw, bw),
            _combine(sr, settled_side[3], sw, bw),
        )
        bright = (
            _combine(st, settled_bright[0], sh, bh),
            _combine(sb, settled_bright[1], sh, bh),
            _combine(sl, settled_bright[2], sw, bw),
            _combine(sr, settled_bright[3], sw, bw),
        )
    else:
        raw_side = _side_border(lum, roi)
        border = _settle_border_ramps(lum, roi, tuple(raw_side[name] for name in BORDER_SIDES))
        bright = _settle_border_ramps(lum, roi, _bright_side_border(lum, roi))
        row_occ, col_occ, _ = _picture_occupancy_profiles(image, roi)

    # Abstain (NaN) on any side whose narrow interior strip still reads as flat film base
    # or opaque border rather than picture (such as a holder-only stop beside a deep shadow).
    in_occ = _border_inside_occupancy(row_occ, col_occ, roi, border)
    cleaned: list[float] = []
    for idx, val in enumerate(border):
        if np.isfinite(val) and val < 0.075 and in_occ[idx] < _MIN_INSIDE_OCCUPANCY:
            cleaned.append(float("nan"))
        else:
            cleaned.append(val)
    return tuple(cleaned), bright, sp_fracs, has_sprockets, row_occ, col_occ


def _border_without_a_film_box(image: ImageBuffer) -> tuple[ROI, tuple[float, ...], tuple[float, ...]]:
    """Threshold box and border widths for a frame whose film box was never found.

    The rect for such a frame normally comes from the roll template, but the *border* does
    not have to: reading the edges needs no box, only the frame. Holders the film detector
    cannot read at all would otherwise contribute no samples, the roll would never reach its
    minimum, and no frame in it would be inset — the whole roll keeps its border.

    The box comes back too because a roll on which *every* frame lands here has no template
    to take a rect from either.
    """
    lum = _detection_luma(image)
    box = _trim_opaque_border(lum, _get_threshold_autocrop_coords(image, None))
    border, bright, _, _, _, _ = _measure_box_borders(image, lum, box)
    return box, border, bright


def _sprocket_rail_angle(image: ImageBuffer) -> float | None:
    """Deskew angle fitted to periodic sprocket-hole inner edges, within automatic limits."""
    h, w = image.shape[:2]
    _, rail_angle, _ = _detect_sprocket_band(_detection_luma(image), (0, h, 0, w))
    if rail_angle is None or not np.isfinite(rail_angle) or abs(rail_angle) > _MAX_AUTOMATIC_DESKEW:
        return None
    return float(rail_angle)


def _edge_fit(image: ImageBuffer) -> float | None:
    """The rotation the four-edge fit trusts, within the automatic deskew limit, else None."""
    try:
        skew = trusted_frame_skew(image, fit_keystone=False)
    except Exception:
        # A fit that raises on every frame must not degrade the whole roll in silence.
        logger.exception("four-edge fit failed; frame falls back to the contour angle")
        return None
    if skew is None:
        return None
    if not np.isfinite(skew.fine_rotation) or abs(skew.fine_rotation) > _MAX_AUTOMATIC_DESKEW:
        return None
    return float(skew.fine_rotation)


def _no_box_evidence(
    key: str,
    image: ImageBuffer,
    detection: AutocropDetection,
    correction: float,
    angle_confident: bool,
    target_ratio: str,
    rebate_trim: float,
) -> CropEvidence:
    """A frame with no film box at any rotation; its border walk feeds the roll's fallback template."""
    h, w = image.shape[:2]
    fallback_roi, fallback_border, fallback_bright = _border_without_a_film_box(image)
    lum = _detection_luma(image)
    inner_roi, sp_insets, _, bridge_luma = _trim_sprocket_band(lum, fallback_roi)
    has_sprockets = any(sp_insets)
    y1, y2, x1, x2 = fallback_roi
    bh, bw = max(1, y2 - y1), max(1, x2 - x1)
    sp_fracs = (sp_insets[0] / bh, sp_insets[1] / bh, sp_insets[2] / bw, sp_insets[3] / bw)
    if has_sprockets:
        sy1, sy2, sx1, sx2 = inner_roi
        sub_img = np.ascontiguousarray(image[sy1:sy2, sx1:sx2], dtype=np.float32)
        bridge_sub = _bridge_luma_for_sub(lum, inner_roi, bridge_luma)
        s_row_occ, s_col_occ, _ = _picture_occupancy_profiles(sub_img, (0, sy2 - sy1, 0, sx2 - sx1), bridge_sub)
        row_occ = np.zeros(h, dtype=np.float32)
        col_occ = np.zeros(w, dtype=np.float32)
        row_occ[sy1:sy2] = s_row_occ
        col_occ[sx1:sx2] = s_col_occ
    else:
        row_occ, col_occ, _ = _picture_occupancy_profiles(image, fallback_roi)
    return CropEvidence(
        key,
        (h, w),
        None,
        correction,
        0.0,
        target_ratio=target_ratio,
        rebate_trim=rebate_trim,
        angle_confident=angle_confident,
        vertical_edge_contrast=detection.vertical_edge_contrast,
        vertical_edge_profile=np.asarray(detection.vertical_edge_profile, dtype=np.float32),
        border=fallback_border,
        bright_border=fallback_bright,
        sprocket_border=sp_fracs,
        has_sprockets=has_sprockets,
        row_occupancy=row_occ,
        col_occupancy=col_occ,
        fallback_roi=fallback_roi,
        reason="no_consensus",
    )


def detect_crop_candidate(
    key: str,
    image: ImageBuffer,
    *,
    target_ratio: str = "3:2",
    rebate_trim: float = 1.0,
) -> CropEvidence:
    """Collect crop, deskew, and edge evidence for one transformed preview.

    The caller must apply flat-field correction, coarse rotation, flips, existing
    fine rotation, and distortion first.  A portrait canvas takes no part in the roll,
    which is landscape, and carries its own single-frame crop instead.
    """
    h, w = image.shape[:2]
    profile, profile_contrast = _vertical_edge_profile(image)
    if w <= h:
        skew = _edge_fit(image)
        if skew is None:
            skew = _sprocket_rail_angle(image)
        # The roll template cannot place this frame, but the single-frame detector reads it
        # like any other. Abstaining would leave batch worse than Auto on the same frame.
        own_angle = skew if skew is not None else 0.0
        own_image = apply_fine_rotation(image, own_angle) if abs(own_angle) > 1e-4 else image
        try:
            own_roi = get_autocrop_coords(own_image, target_ratio_str=target_ratio, rebate_trim=rebate_trim)
        except Exception:
            own_roi = None
        return CropEvidence(
            key,
            (h, w),
            None,
            own_angle,
            0.0,
            target_ratio=target_ratio,
            rebate_trim=rebate_trim,
            angle_confident=skew is not None,
            vertical_edge_contrast=profile_contrast,
            vertical_edge_profile=profile,
            fallback_roi=own_roi,
            reason="unsupported_orientation",
        )

    initial = detect_film_bounds_with_confidence(image)
    correction = float(initial.correction_angle) if initial.roi is not None else 0.0
    if not np.isfinite(correction) or abs(correction) > _MAX_AUTOMATIC_DESKEW:
        correction = 0.0

    # Before rotating, not after: the re-detection below then measures the ROI at the final
    # angle, so no rect has to be remapped.
    #
    # The top-edge fit returns the whole angle; agreeing with the contour's, it replaces and confirms it.
    # Otherwise the four-edge fit or periodic sprocket-rail fit decides.
    fitted = _top_edge_slope(_detection_luma(image), initial.roi) if initial.roi is not None else None
    angle_confident = fitted is not None and abs(fitted - correction) <= _MAX_EDGE_FIT_DELTA
    if angle_confident:
        correction = float(np.clip(fitted, -_MAX_AUTOMATIC_DESKEW, _MAX_AUTOMATIC_DESKEW))
    else:
        skew = _edge_fit(image)
        sp_angle = _sprocket_rail_angle(image)
        if skew is None and sp_angle is not None:
            # Retry the four-edge fit inside the sprocket-free strip so bright perforations
            # do not drown out the film-gate lines.
            inner_roi, sp_insets, _, _ = _trim_sprocket_band(_detection_luma(image), (0, h, 0, w))
            if any(sp_insets):
                sy1, sy2, sx1, sx2 = inner_roi
                skew = _edge_fit(np.ascontiguousarray(image[sy1:sy2, sx1:sx2], dtype=np.float32))
        if skew is not None and sp_angle is not None and abs(skew - sp_angle) > 0.7:
            # Physical perforations anchor strip tilt when a scene line pulls the four-edge fit off.
            skew = sp_angle
        if skew is None:
            skew = sp_angle
        if skew is not None:
            correction = skew
            angle_confident = True
        elif initial.roi is None:
            return _no_box_evidence(key, image, initial, 0.0, False, target_ratio, rebate_trim)

    corrected = apply_fine_rotation(image, correction) if abs(correction) > 1e-4 else image
    # The detector is deterministic, so an unrotated frame reuses its detection.
    final = initial if corrected is image else detect_film_bounds_with_confidence(corrected)
    if final.roi is None:
        if initial.roi is None:
            # Keeps the fallback payload: an opaque-holder roll's template rests on it.
            return _no_box_evidence(key, corrected, final, correction, angle_confident, target_ratio, rebate_trim)
        return CropEvidence(
            key,
            corrected.shape[:2],
            None,
            correction,
            0.0,
            target_ratio=target_ratio,
            rebate_trim=rebate_trim,
            angle_confident=angle_confident,
            vertical_edge_contrast=final.vertical_edge_contrast,
            vertical_edge_profile=np.asarray(final.vertical_edge_profile, dtype=np.float32),
            reason="deskew_no_consensus",
        )

    # The film box, not the exposed image area: only the measurement happens here, and
    # resolve_roll_crops decides using the whole roll.
    lum = _detection_luma(corrected)
    roi = _trim_opaque_border(lum, final.roi)
    y1, y2, x1, x2 = roi
    if y2 <= y1 or x2 <= x1:
        return CropEvidence(
            key,
            corrected.shape[:2],
            None,
            correction,
            0.0,
            target_ratio=target_ratio,
            rebate_trim=rebate_trim,
            angle_confident=angle_confident,
            vertical_edge_contrast=final.vertical_edge_contrast,
            vertical_edge_profile=np.asarray(final.vertical_edge_profile, dtype=np.float32),
            reason="invalid_geometry",
        )
    border, bright_border, sp_fracs, has_sprockets, row_occ, col_occ = _measure_box_borders(corrected, lum, roi)

    confidence = float(np.clip(final.confidence, 0.0, 1.0))
    return CropEvidence(
        key=key,
        canvas_shape=corrected.shape[:2],
        roi=roi,
        correction_angle=correction,
        confidence=confidence,
        target_ratio=target_ratio,
        rebate_trim=rebate_trim,
        angle_confident=angle_confident,
        supported_sides=final.supported_sides,
        supported_corners=final.supported_corners,
        evidence_sources=final.evidence_sources,
        geometry_score=float(np.clip(final.geometry_score, 0.0, 1.0)),
        vertical_edge_contrast=final.vertical_edge_contrast,
        vertical_edge_profile=np.asarray(final.vertical_edge_profile, dtype=np.float32),
        border=border,
        bright_border=bright_border,
        sprocket_border=sp_fracs,
        has_sprockets=has_sprockets,
        row_occupancy=row_occ,
        col_occupancy=col_occ,
    )


def _normalized_roi(roi: ROI, shape: tuple[int, int]) -> tuple[float, float, float, float]:
    h, w = shape
    y1, y2, x1, x2 = roi
    return x1 / w, y1 / h, x2 / w, y2 / h


def _pixel_roi(rect: tuple[float, float, float, float], shape: tuple[int, int]) -> ROI:
    h, w = shape
    x1, y1, x2, y2 = rect
    return (
        max(0, min(h, int(round(y1 * h)))),
        max(0, min(h, int(round(y2 * h)))),
        max(0, min(w, int(round(x1 * w)))),
        max(0, min(w, int(round(x2 * w)))),
    )


def _mad(values: np.ndarray, center: float | None = None) -> float:
    if values.size == 0:
        return 0.0
    pivot = float(np.median(values)) if center is None else center
    return float(np.median(np.abs(values - pivot)))


def _roll_border(evidence: Sequence[CropEvidence]) -> tuple[tuple[float, ...], int]:
    """Median border thickness per side across every frame that measured one.

    Pooled over all detections, not the trusted subset: thickness is a property of the
    film gate, so more samples beat stricter ones.

    The sample gate is per side. A roll where one side is measured by too few frames --
    an edge whose picture runs full-bleed on most frames, or a holder the film detector
    reads on only a handful -- still has a usable median for the other three, and
    discarding all four leaves the whole roll untrimmed. Short sides report NaN.
    """
    measured = [item.border for item in evidence if len(item.border) == len(BORDER_SIDES)]
    if not measured:
        return (), 0
    columns = np.asarray(measured, dtype=np.float64)
    medians: list[float] = []
    counts: list[int] = []
    for index in range(len(BORDER_SIDES)):
        values = columns[:, index]
        values = values[np.isfinite(values)]
        counts.append(values.size)
        medians.append(float(np.median(values)) if values.size >= _MIN_BORDER_SAMPLES else float("nan"))
    if not any(np.isfinite(value) for value in medians):
        return (), max(counts)
    return tuple(medians), max(counts)


def _threshold_fallback_frames(evidence: Sequence[CropEvidence]) -> list[CropEvidence]:
    """Frames carrying a threshold box, presented as detections, for a roll where the film detector found no box
    (film that overfills the sensor leaves no bed). Single-frame Auto Crop falls back to the same box; the border
    walk that already ran trims it."""
    boxes = [item for item in evidence if item.roi is None and item.fallback_roi is not None]
    if not boxes:
        return []
    # Roll-level, not per frame: the premise is about the roll's whole geometry, and a
    # per-frame test would take half a roll and leave the rest with no crop at all.
    coverage = float(np.median([_roi_coverage(item.fallback_roi, item.canvas_shape) for item in boxes]))
    if coverage < _MIN_FALLBACK_COVERAGE:
        return []
    return [
        replace(item, roi=item.fallback_roi, confidence=_FALLBACK_CONFIDENCE, evidence_sources=("threshold-fallback",)) for item in boxes
    ]


def _roi_coverage(roi: ROI, shape: tuple[int, int]) -> float:
    """Share of the canvas the ROI covers."""
    height, width = shape
    y1, y2, x1, x2 = roi
    if height <= 0 or width <= 0:
        return 0.0
    return max(0.0, (y2 - y1)) * max(0.0, (x2 - x1)) / float(height * width)


def _pool_picture_gate(
    items: Sequence[CropEvidence],
    use_fallback: bool,
) -> tuple[float, float, float, int, float, float, float, int]:
    """Pool post-border exposed picture width and height across frames whose opposite sides
    both produced finite border measurements."""
    p_widths: list[float] = []
    p_centers: list[float] = []
    p_heights: list[float] = []
    p_tops: list[float] = []
    for item in items:
        if len(item.border) != len(BORDER_SIDES):
            continue
        box = item.fallback_roi if use_fallback else item.roi
        if box is None:
            continue
        bx1, by1, bx2, by2 = _normalized_roi(box, item.canvas_shape)
        bw, bh = bx2 - bx1, by2 - by1
        if bw <= 0.0 or bh <= 0.0:
            continue
        bt, bb, bl, br = item.border
        if np.isfinite(bl) and np.isfinite(br):
            pw = bw * (1.0 - bl - br)
            if 0.25 <= pw <= 1.0:
                p_widths.append(pw)
                p_centers.append(bx1 + bw * (bl + (1.0 - bl - br) * 0.5))
        if np.isfinite(bt) and np.isfinite(bb):
            ph = bh * (1.0 - bt - bb)
            if 0.25 <= ph <= 1.0:
                p_heights.append(ph)
                p_tops.append(by1 + bt * bh)

    if len(p_widths) >= _MIN_BORDER_SAMPLES:
        wa = np.asarray(p_widths, dtype=np.float64)
        ca = np.asarray(p_centers, dtype=np.float64)
        pw_med = float(np.median(wa))
        pw_mad = _mad(wa, pw_med)
        pc_med = float(np.median(ca))
        pw_n = len(p_widths)
    else:
        pw_med = pw_mad = 0.0
        pc_med = 0.5
        pw_n = len(p_widths)

    if len(p_heights) >= _MIN_BORDER_SAMPLES:
        ha = np.asarray(p_heights, dtype=np.float64)
        ta = np.asarray(p_tops, dtype=np.float64)
        ph_med = float(np.median(ha))
        ph_mad = _mad(ha, ph_med)
        pt_med = float(np.median(ta))
        ph_n = len(p_heights)
    else:
        ph_med = ph_mad = pt_med = 0.0
        ph_n = len(p_heights)

    return pw_med, pw_mad, pc_med, pw_n, ph_med, ph_mad, pt_med, ph_n


def build_roll_template(evidence: Sequence[CropEvidence]) -> RollCropTemplate | None:
    """Build a median/MAD roll template from multi-side, trustworthy detections."""
    trusted = [
        item
        for item in evidence
        if item.roi is not None
        and item.confidence >= _TRUSTED_CONFIDENCE
        and item.geometry_score >= 0.35
        and (len(item.supported_sides) >= 2 or len(item.supported_corners) >= 1)
    ]
    if len(trusted) < _MIN_TRUSTED_FRAMES < len(evidence):
        trusted = []
    from_fallback = False
    if not trusted:
        trusted = _threshold_fallback_frames(evidence)
        from_fallback = True
    if not trusted:
        return None

    # On a real-box roll, pool borders from frames that actually have a film box so full-canvas
    # fallback borders never mix into template-relative insets (prevents double-cropping).
    if not from_fallback:
        boxed_evidence = [item for item in evidence if item.roi is not None]
        border, border_samples = _roll_border(boxed_evidence)
    else:
        border, border_samples = _roll_border(evidence)

    pw_med, pw_mad, pc_med, pw_n, ph_med, ph_mad, pt_med, ph_n = _pool_picture_gate(evidence, from_fallback)

    rects = np.asarray([_normalized_roi(item.roi, item.canvas_shape) for item in trusted], dtype=np.float64)
    widths = rects[:, 2] - rects[:, 0]
    heights = rects[:, 3] - rects[:, 1]
    centers = (rects[:, 0] + rects[:, 2]) * 0.5
    tops = rects[:, 1]
    angles = np.asarray([item.correction_angle for item in trusted], dtype=np.float64)

    width_med = float(np.median(widths))
    angle_med = float(np.median(angles))
    width_tol = max(0.025, 3.5 * _mad(widths, width_med))
    angle_tol = max(0.45, 3.5 * _mad(angles, angle_med))
    keep = (np.abs(widths - width_med) <= width_tol) & (np.abs(angles - angle_med) <= angle_tol)
    if not np.any(keep):
        keep = np.ones(widths.shape, dtype=bool)

    widths = widths[keep]
    heights = heights[keep]
    centers = centers[keep]
    tops = tops[keep]
    angles = angles[keep]
    kept_items = [item for item, accepted in zip(trusted, keep, strict=True) if accepted]

    fitted = np.asarray([item.correction_angle for item in kept_items if item.angle_confident], dtype=np.float64)
    if fitted.size >= _MIN_FITTED_ANGLES:
        angles = fitted

    return RollCropTemplate(
        width=float(np.median(widths)),
        fallback_width=float(np.percentile(widths, 75)),
        height=float(np.median(heights)),
        center_x=float(np.median(centers)),
        top=float(np.median(tops)),
        correction_angle=float(np.median(angles)),
        width_mad=_mad(widths),
        center_mad=_mad(centers),
        top_mad=_mad(tops),
        angle_mad=_mad(angles),
        confidence=float(np.median([item.confidence for item in kept_items])),
        sample_count=len(kept_items),
        border=border,
        border_sample_count=border_samples,
        from_fallback=from_fallback,
        pic_width=pw_med,
        pic_width_mad=pw_mad,
        pic_center_x=pc_med,
        pic_width_samples=pw_n,
        pic_height=ph_med,
        pic_height_mad=ph_mad,
        pic_top=pt_med,
        pic_height_samples=ph_n,
    )


def _clamp_rect(rect: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = rect
    x1, x2 = sorted((float(np.clip(x1, 0.0, 1.0)), float(np.clip(x2, 0.0, 1.0))))
    y1, y2 = sorted((float(np.clip(y1, 0.0, 1.0)), float(np.clip(y2, 0.0, 1.0))))
    return x1, y1, x2, y2


def _map_rect_between_rotations(
    rect: tuple[float, float, float, float],
    shape: tuple[int, int],
    source_angle: float,
    target_angle: float,
) -> tuple[float, float, float, float]:
    """Map a normalized rectangle into a canvas with a different fine rotation.

    ``apply_fine_rotation`` keeps the canvas size fixed and rotates around its
    center. Mapping all four corners and taking their enclosing box preserves the
    original crop without clipping when a weak angle is replaced by roll consensus.
    """
    delta = float(target_angle - source_angle)
    if abs(delta) <= 1e-7:
        return rect
    h, w = shape
    x1, y1, x2, y2 = rect
    points = np.asarray(
        [
            (x1 * w, y1 * h),
            (x2 * w, y1 * h),
            (x2 * w, y2 * h),
            (x1 * w, y2 * h),
        ],
        dtype=np.float64,
    )
    matrix = negpy_core.rotation_matrix((w / 2.0, h / 2.0), delta, 1.0)
    mapped = points @ matrix[:, :2].T + matrix[:, 2]
    # Quantize outward before normalizing. Later conversion back to a half-open
    # pixel ROI must not round an extremum inward, especially when one edge touches
    # the canvas and the uniform safety border is consequently limited to zero.
    left = max(0, min(w, int(np.floor(np.min(mapped[:, 0])))))
    top = max(0, min(h, int(np.floor(np.min(mapped[:, 1])))))
    right = max(0, min(w, int(np.ceil(np.max(mapped[:, 0])))))
    bottom = max(0, min(h, int(np.ceil(np.max(mapped[:, 1])))))
    return _clamp_rect(
        (
            left / w,
            top / h,
            right / w,
            bottom / h,
        )
    )


def _calibrate_detected_rect(
    item: CropEvidence,
    roi: ROI,
    template: RollCropTemplate,
) -> tuple[tuple[float, float, float, float], bool]:
    x1, y1, x2, y2 = _normalized_roi(roi, item.canvas_shape)
    width, height = x2 - x1, y2 - y1
    center = (x1 + x2) * 0.5
    calibrated = False

    width_tol = max(0.035, 4.0 * template.width_mad)
    center_tol = max(0.035, 4.0 * template.center_mad)
    top_tol = max(0.03, 4.0 * template.top_mad)

    target_width = width
    if 0.0 < template.width - width <= max(0.10, width_tol) or (
        item.confidence < _TRUSTED_CONFIDENCE and abs(width - template.width) > width_tol
    ):
        target_width = template.width
        calibrated = True

    if target_width != width:
        if "left" in item.supported_sides and "right" not in item.supported_sides:
            x2 = x1 + target_width
        elif "right" in item.supported_sides and "left" not in item.supported_sides:
            x1 = x2 - target_width
        else:
            x1, x2 = center - target_width * 0.5, center + target_width * 0.5

    if item.confidence < _TRUSTED_CONFIDENCE:
        if abs(center - template.center_x) > center_tol:
            x1, x2 = template.center_x - target_width * 0.5, template.center_x + target_width * 0.5
            calibrated = True
        if abs(y1 - template.top) > top_tol or abs(height - template.height) > max(0.04, 4.0 * template.top_mad):
            y1, y2 = template.top, template.top + template.height
            calibrated = True

    return _clamp_rect((x1, y1, x2, y2)), calibrated


def _rect_from_edge_profile(item: CropEvidence, template: RollCropTemplate) -> tuple[float, float, float, float] | None:
    """A film box from the frame's vertical-edge profile where the roll puts the edges; negpy_core
    holds the rules."""
    fields = (
        template.center_x,
        template.width,
        template.fallback_width,
        template.top,
        template.height,
        template.center_mad,
        template.width_mad,
    )
    profile = np.ascontiguousarray(item.vertical_edge_profile, dtype=np.float32).ravel()
    return negpy_core.rect_from_edge_profile(profile, float(item.vertical_edge_contrast), fields)


def _resolve_border(
    frame: tuple[float, ...],
    roll: tuple[float, ...],
    bright: tuple[float, ...] = (),
) -> tuple[float, ...]:
    """Prefer the frame's own border, falling back to the roll median per side.

    How much bed the detector leaves inside the film box varies frame to frame, so
    pooling that measurement across the roll trims the wrong amount. The median is only
    the safety net for sides that abstained (NaN).

    A roll too short to pool any median at all falls back to `bright` instead of `frame`.
    Pooling is what tells a rebate from a bright scene edge, and with too few samples to
    pool, the brightness test is the only evidence left that a side has a border to trim.
    """
    if len(roll) != len(BORDER_SIDES):
        return _bright_only_border(bright)
    if len(frame) != len(BORDER_SIDES):
        frame = (float("nan"),) * len(BORDER_SIDES)
    # A side neither the frame nor the roll could measure trims nothing, rather than
    # carrying NaN into the inset arithmetic.
    return tuple(
        own if np.isfinite(own) else (fallback if np.isfinite(fallback) else 0.0) for own, fallback in zip(frame, roll, strict=True)
    )


def _bright_only_border(bright: tuple[float, ...]) -> tuple[float, ...]:
    """The ring measurement as an inset, and only where an opposite pair both read one.

    A lone bright side is a uniform scene region far more often than a rebate, and
    trimming to it carves the picture down to a dark subject.
    """
    if len(bright) != len(BORDER_SIDES):
        return ()
    amounts = {name: (value if np.isfinite(value) else 0.0) for name, value in zip(BORDER_SIDES, bright, strict=True)}
    paired = {"top", "bottom"} if amounts["top"] > 0.0 and amounts["bottom"] > 0.0 else set()
    if amounts["left"] > 0.0 and amounts["right"] > 0.0:
        paired |= {"left", "right"}
    if not paired:
        return ()
    return tuple(amounts[name] if name in paired else 0.0 for name in BORDER_SIDES)


def _inset_rect_by_border(
    rect: tuple[float, float, float, float],
    border: tuple[float, ...],
) -> tuple[float, float, float, float]:
    """Trim the rebate off a film-box rect. Sides are insets of that rect."""
    if len(border) != len(BORDER_SIDES):
        return rect
    x1, y1, x2, y2 = rect
    width, height = x2 - x1, y2 - y1
    if width <= 0.0 or height <= 0.0:
        return rect
    amounts = dict(zip(BORDER_SIDES, border, strict=True))
    y1 += amounts["top"] * height
    y2 -= amounts["bottom"] * height
    x1 += amounts["left"] * width
    x2 -= amounts["right"] * width
    if y2 - y1 <= 0.0 or x2 - x1 <= 0.0:
        return rect
    return _clamp_rect((x1, y1, x2, y2))


def _reconcile_axis_border(
    box_lo: float,
    box_hi: float,
    own_lo: float,
    own_hi: float,
    roll_lo: float,
    roll_hi: float,
    floor_lo: float,
    floor_hi: float,
    pic_len: float,
    pic_mad: float,
    pic_samples: int,
    pic_lo_fallback: float,
    occupancy: np.ndarray,
    axis_px: int,
    bright_lo: float = float("nan"),
    bright_hi: float = float("nan"),
) -> tuple[float, float]:
    """Reconcile one axis's (start_inset, end_inset) against the roll's exposed picture gate.

    Clean opposite sides within tolerance stay untouched. When one side abstained (dark edge)
    or walked far off the roll's picture size (dark shadow over-crop or holder-only stop),
    the clean opposite side anchors the roll's constant `pic_len`. When both sides are dark,
    the `pic_len` window slides by picture occupancy (falling back to the roll median).
    """
    span = box_hi - box_lo
    if span <= 0.0:
        return 0.0, 0.0

    # Clamp helper: never shrink below the sprocket floor on either side.
    def _clamp_pair(lo_in: float, hi_in: float) -> tuple[float, float]:
        lo_in = max(floor_lo, min(0.35, lo_in))
        hi_in = max(floor_hi, min(0.35, hi_in))
        if lo_in + hi_in >= 0.65:
            return floor_lo, floor_hi
        return lo_in, hi_in

    lo_ok = np.isfinite(own_lo)
    hi_ok = np.isfinite(own_hi)
    r_lo = roll_lo if np.isfinite(roll_lo) else floor_lo
    r_hi = roll_hi if np.isfinite(roll_hi) else floor_hi
    has_gate = pic_samples >= _MIN_BORDER_SAMPLES and pic_len > 0.25 and pic_mad <= _MAX_PIC_GATE_MAD

    if not has_gate:
        return _clamp_pair(own_lo if lo_ok else r_lo, own_hi if hi_ok else r_hi)

    target_frac = min(1.0 - floor_lo - floor_hi, pic_len / span)
    tol = max(0.015, 4.0 * pic_mad) / span
    has_occ = occupancy.size == axis_px and axis_px > 0

    def _window_occ(lo_in: float, hi_in: float) -> float:
        p0 = max(0, min(axis_px, int(round((box_lo + lo_in * span) * axis_px))))
        p1 = max(p0, min(axis_px, int(round((box_hi - hi_in * span) * axis_px))))
        return float(np.sum(occupancy[p0:p1])) if p1 > p0 else 0.0

    def _pick_from_candidates(candidates: list[tuple[float, float]]) -> tuple[float, float] | None:
        feasible = [
            (lo_c, hi_c)
            for lo_c, hi_c in candidates
            if lo_c <= 0.32 and hi_c <= 0.32 and lo_c >= floor_lo - 0.008 and hi_c >= floor_hi - 0.008
        ]
        if not feasible:
            return None
        if len(feasible) == 1:
            return _clamp_pair(*feasible[0])
        # Multiple anchors are geometrically feasible; prefer the window that captures meaningfully
        # more picture occupancy (avoiding leftover rebate), else smaller roll-median deviation.
        if has_occ:
            scored = [(_window_occ(*_clamp_pair(lo_c, hi_c)), lo_c, hi_c) for lo_c, hi_c in feasible]
            best_s = max(s for s, _, _ in scored)
            min_gain = 0.008 * target_frac * span * axis_px
            near_best = [(lo_c, hi_c) for s, lo_c, hi_c in scored if best_s - s <= min_gain]
            if len(near_best) < len(feasible):
                feasible = near_best
        best = min(feasible, key=lambda pair: abs(pair[0] - r_lo) + abs(pair[1] - r_hi))
        return _clamp_pair(*best)

    def _pick_anchor(cand_lo_anchor: bool, cand_hi_anchor: bool) -> tuple[float, float] | None:
        cands: list[tuple[float, float]] = []
        if cand_lo_anchor:
            cands.append((own_lo, 1.0 - own_lo - target_frac))
        if cand_hi_anchor:
            cands.append((1.0 - own_hi - target_frac, own_hi))
        return _pick_from_candidates(cands)

    if lo_ok and hi_ok:
        cand_frac = 1.0 - own_lo - own_hi
        if abs(cand_frac - target_frac) <= tol:
            return _clamp_pair(own_lo, own_hi)
        # Disagreed with roll gate (over-cropped dark shadow or under-cropped dark edge):
        # pick the feasible anchor that maximizes picture occupancy / agrees with the roll.
        if cand_frac < target_frac - tol:
            cands = [
                (own_lo, 1.0 - own_lo - target_frac),
                (1.0 - own_hi - target_frac, own_hi),
            ]
            # When the edge walk ran deep into a dark shadow while the ring measurement
            # already stopped at the bright rebate-to-picture edge, include that proven
            # edge as an anchor candidate as well.
            if np.isfinite(bright_lo) and bright_lo > floor_lo and own_lo - bright_lo > 0.012:
                cands.append((bright_lo, 1.0 - bright_lo - target_frac))
            if np.isfinite(bright_hi) and bright_hi > floor_hi and own_hi - bright_hi > 0.012:
                cands.append((1.0 - bright_hi - target_frac, bright_hi))
            picked = _pick_from_candidates(cands)
            if picked is not None:
                return picked
        else:
            # Under-cropped: trust sides near the roll median as well as any side that proved
            # a bright rebate-to-picture transition via the ring measurement (so a shifted
            # strip can anchor on its bright side while occupancy still breaks ties if both
            # sides are viable).
            lo_bright = np.isfinite(bright_lo) and bright_lo > 0.0
            hi_bright = np.isfinite(bright_hi) and bright_hi > 0.0
            lo_clean = own_lo >= r_lo - 0.5 * tol or lo_bright
            hi_clean = own_hi >= r_hi - 0.5 * tol or hi_bright
            picked = _pick_anchor(lo_clean, hi_clean)
            if picked is not None:
                return picked
        # Both sides under-cropped or geometrically infeasible: fall through to occupancy/roll.
    elif lo_ok:
        picked = _pick_anchor(True, False)
        if picked is not None:
            return picked
    elif hi_ok:
        picked = _pick_anchor(False, True)
        if picked is not None:
            return picked

    # Neither side cleanly anchored: place a `pic_len` window by picture occupancy inside the
    # sprocket-free span, overriding the roll median only when occupancy improves meaningfully
    # (preventing small noise ripples on dark frames from drifting off the roll's film gate).
    lo_fb = (pic_lo_fallback - box_lo) / span
    fb_valid = 0.0 <= lo_fb <= 0.35 and 0.0 <= 1.0 - lo_fb - target_frac <= 0.35
    fb_pair = _clamp_pair(lo_fb, 1.0 - lo_fb - target_frac) if fb_valid else _clamp_pair(r_lo, r_hi)

    if has_occ:
        s_px = int(round((box_lo + floor_lo * span) * axis_px))
        e_px = int(round((box_hi - floor_hi * span) * axis_px))
        t_px = target_frac * span * axis_px
        if e_px - s_px > t_px + 1.0:
            slice_occ = occupancy[s_px:e_px]
            if slice_occ.size > 0 and float(np.max(slice_occ) - np.min(slice_occ)) > 0.12:
                placed = _place_window_by_occupancy(s_px, e_px, t_px, occupancy, 1.0)
                lo_in = (placed / axis_px - box_lo) / span
                hi_in = 1.0 - lo_in - target_frac
                occ_pair = _clamp_pair(lo_in, hi_in)
                min_gain = 0.003 * t_px
                if _window_occ(*occ_pair) - _window_occ(*fb_pair) > min_gain:
                    return occ_pair

    return fb_pair


def _reconcile_gate_border(
    rect: tuple[float, float, float, float],
    own_border: tuple[float, ...],
    roll_border: tuple[float, ...],
    bright_border: tuple[float, ...],
    sprocket_border: tuple[float, ...],
    template: RollCropTemplate,
    row_occ: np.ndarray,
    col_occ: np.ndarray,
    canvas_shape: tuple[int, int],
) -> tuple[float, ...]:
    """Resolve per-side border insets using roll-gate reconciliation and sprocket floors."""
    base = _resolve_border(own_border, roll_border, bright_border)
    if len(base) != len(BORDER_SIDES):
        return base
    floors = sprocket_border if len(sprocket_border) == len(BORDER_SIDES) else (0.0, 0.0, 0.0, 0.0)
    if len(roll_border) != len(BORDER_SIDES):
        return tuple(max(b, f) for b, f in zip(base, floors, strict=True))
    own = own_border if len(own_border) == len(BORDER_SIDES) else (float("nan"),) * len(BORDER_SIDES)
    bright = bright_border if len(bright_border) == len(BORDER_SIDES) else (float("nan"),) * len(BORDER_SIDES)
    x1, y1, x2, y2 = rect
    h, w = canvas_shape
    bt, bb = _reconcile_axis_border(
        y1,
        y2,
        own[0],
        own[1],
        roll_border[0],
        roll_border[1],
        floors[0],
        floors[1],
        template.pic_height,
        template.pic_height_mad,
        template.pic_height_samples,
        template.pic_top,
        row_occ,
        h,
        bright[0],
        bright[1],
    )
    bl, br = _reconcile_axis_border(
        x1,
        x2,
        own[2],
        own[3],
        roll_border[2],
        roll_border[3],
        floors[2],
        floors[3],
        template.pic_width,
        template.pic_width_mad,
        template.pic_width_samples,
        template.pic_center_x - 0.5 * template.pic_width,
        col_occ,
        w,
        bright[2],
        bright[3],
    )
    return (bt, bb, bl, br)


def _apply_target_ratio(
    roi: ROI,
    shape: tuple[int, int],
    target_ratio: str,
    row_occ: np.ndarray | None = None,
    col_occ: np.ndarray | None = None,
) -> ROI:
    """Re-impose the target ratio, sliding toward picture occupancy when available."""
    h, w = shape
    ratio = target_ratio
    if ratio == "Free":
        ratio = _closest_standard_ratio(roi, (h, w), fallback="3:2").value
    if row_occ is not None and col_occ is not None and row_occ.size == h and col_occ.size == w:
        return _enforce_ratio_by_occupancy(roi, h, w, ratio, row_occ, col_occ, 1.0)
    return enforce_roi_aspect_ratio(roi, h, w, ratio)


def add_uniform_safety_border(
    roi: ROI,
    shape: tuple[int, int],
    ratio: float = _DEFAULT_SAFETY_BORDER,
) -> ROI:
    """Expand by one common pixel amount, reduced when any edge lacks room."""
    h, w = shape
    y1, y2, x1, x2 = roi
    requested = max(0, int(round(min(h, w) * ratio)))
    available = max(0, min(y1, x1, h - y2, w - x2))
    pad = min(requested, available)
    return y1 - pad, y2 + pad, x1 - pad, x2 + pad


def _own_crop(item: CropEvidence) -> list[ResolvedCrop]:
    """The frame's own single-frame crop, for a frame the roll cannot place."""
    if item.fallback_roi is None:
        return []
    h, w = item.canvas_shape
    y1, y2, x1, x2 = item.fallback_roi
    if y2 <= y1 or x2 <= x1 or h <= 0 or w <= 0:
        return []
    rect = tuple(float(np.clip(v, 0.0, 1.0)) for v in (x1 / w, y1 / h, x2 / w, y2 / h))
    return [
        ResolvedCrop(
            key=item.key,
            crop_rect=rect,
            correction_angle=item.correction_angle,
            confidence=_OWN_CROP_CONFIDENCE,
            calibrated=False,
        )
    ]


def _needs_border_enrichment(template: RollCropTemplate) -> bool:
    return (
        template.border_sample_count < _MIN_BORDER_SAMPLES
        or template.pic_width_samples < _MIN_BORDER_SAMPLES
        or template.pic_height_samples < _MIN_BORDER_SAMPLES
    )


def _enrich_template_borders(
    target: RollCropTemplate,
    donor: RollCropTemplate,
) -> RollCropTemplate:
    """Borrow physical border and picture-gate pools from a fuller template."""
    use_border = target.border_sample_count < _MIN_BORDER_SAMPLES and donor.border_sample_count >= _MIN_BORDER_SAMPLES
    use_width = target.pic_width_samples < _MIN_BORDER_SAMPLES and donor.pic_width_samples >= _MIN_BORDER_SAMPLES
    use_height = target.pic_height_samples < _MIN_BORDER_SAMPLES and donor.pic_height_samples >= _MIN_BORDER_SAMPLES
    return replace(
        target,
        border=donor.border if use_border else target.border,
        border_sample_count=donor.border_sample_count if use_border else target.border_sample_count,
        pic_width=donor.pic_width if use_width else target.pic_width,
        pic_width_mad=donor.pic_width_mad if use_width else target.pic_width_mad,
        pic_center_x=donor.pic_center_x if use_width else target.pic_center_x,
        pic_width_samples=donor.pic_width_samples if use_width else target.pic_width_samples,
        pic_height=donor.pic_height if use_height else target.pic_height,
        pic_height_mad=donor.pic_height_mad if use_height else target.pic_height_mad,
        pic_top=donor.pic_top if use_height else target.pic_top,
        pic_height_samples=donor.pic_height_samples if use_height else target.pic_height_samples,
    )


def resolve_roll_crops(
    evidence: Sequence[CropEvidence],
    *,
    safety_border: float = _DEFAULT_SAFETY_BORDER,
) -> list[ResolvedCrop]:
    """Resolve trustworthy and template-supported frames; ambiguous frames abstain."""
    # A portrait frame's rect and fitted angle describe a different canvas.
    pooled = [item for item in evidence if item.reason != "unsupported_orientation"]
    ratios = list(dict.fromkeys(item.target_ratio for item in evidence))
    templates = {ratio: build_roll_template([item for item in pooled if item.target_ratio == ratio]) for ratio in ratios}
    # Share physical border and picture-gate pools between Free and a single dominant
    # explicit ratio when one side has too few frames on its own (for example when a user
    # switches a handful of frames between Free and 3:2 before re-running batch crop).
    # Two different explicit ratios (such as 3:2 and 4:3) still never borrow from each other.
    free_template = templates.get("Free")
    if free_template is not None:
        if free_template.border_sample_count >= _MIN_BORDER_SAMPLES:
            for ratio in ratios:
                if ratio == "Free":
                    continue
                tmpl = templates.get(ratio)
                if tmpl is not None and _needs_border_enrichment(tmpl):
                    templates[ratio] = _enrich_template_borders(tmpl, free_template)
        if _needs_border_enrichment(free_template):
            explicit_donors = [
                tmpl
                for ratio, tmpl in templates.items()
                if ratio != "Free" and tmpl is not None and tmpl.border_sample_count >= _MIN_BORDER_SAMPLES
            ]
            if len(explicit_donors) == 1:
                templates["Free"] = _enrich_template_borders(free_template, explicit_donors[0])

    # A portrait frame resolves before the roll is consulted, and whether or not the roll
    # produced a template: it took no part in either, so neither can place it.
    results = [crop for item in evidence if item.reason == "unsupported_orientation" for crop in _own_crop(item)]
    if not any(template is not None for template in templates.values()):
        return results

    for item in evidence:
        if item.reason == "unsupported_orientation":
            continue
        template = templates.get(item.target_ratio)
        if template is None:
            continue

        calibrated = False
        from_template_box = False
        # Only a fallback template reaches for the threshold box. Where the roll found real
        # boxes, a weak frame still goes to the edge profile: that reads the roll's geometry,
        # where the threshold box is near enough the whole frame to be no crop at all.
        roi = item.roi
        if roi is None and template.from_fallback:
            roi = item.fallback_roi

        if roi is not None:
            rect, calibrated = _calibrate_detected_rect(item, roi, template)
            if item.roi is None:
                calibrated = True
                confidence = min(0.55, template.confidence * 0.72)
            else:
                confidence = item.confidence
        else:
            rect = _rect_from_edge_profile(item, template)
            if rect is None:
                # A dark frame (such as a night scene or dark slide) with no vertical edge
                # contrast still carries real film evidence when periodic sprocket holes or a
                # film-edge skew fit were confirmed. Flat noise / blank light-table shots carry
                # neither and continue to abstain.
                can_recover = (
                    (item.has_sprockets or item.angle_confident)
                    and template.sample_count >= _MIN_TRUSTED_FRAMES
                    and template.width_mad <= 0.03
                    and template.top_mad <= 0.03
                )
                if not can_recover:
                    continue
                rect = _clamp_rect(
                    (
                        template.center_x - 0.5 * template.width,
                        template.top,
                        template.center_x + 0.5 * template.width,
                        template.top + template.height,
                    )
                )
            from_template_box = True
            calibrated = True
            confidence = min(0.55, template.confidence * 0.72)

        angle = item.correction_angle
        angle_tol = max(0.55, 4.0 * template.angle_mad)
        # A confirmed fit outranks the roll outright. Tilt is not a roll constant: frames sit
        # in the holder however they were put there, and the measured spread runs past 3 degrees
        # on a roll whose median MAD is under 0.2. An angle the fit measured on the film's own
        # top edge is better evidence than the consensus, and yielding to the roll rotates the
        # frame off its own edges. Everything else still yields: a box that scored poorly, or
        # one whose angle no fit could confirm.
        angle_trusted = item.confidence >= _TRUSTED_CONFIDENCE
        divergence = abs(angle - template.correction_angle)
        # The wider of a fixed allowance and what this roll's own spread justifies. A frame that
        # measured its own tilt, through a fit on its top edge or a box scored well enough to
        # trust, keeps it within that, because a roll can be genuinely bimodal. Where film was
        # re-seated partway through a roll, a handful of frames sat degrees off the median and
        # were each rotated off their own edges to meet a consensus that did not describe them.
        own_measurement = item.angle_confident or angle_trusted
        if from_template_box or not (own_measurement and divergence <= max(_CONFIRMED_ANGLE_TOL, angle_tol)):
            target_angle = template.correction_angle
            rect = _map_rect_between_rotations(rect, item.canvas_shape, angle, target_angle)
            angle = target_angle
            calibrated = True
        angle = float(np.clip(angle, -FINE_ROTATION_LIMIT, FINE_ROTATION_LIMIT))

        # When `rect` came from a real-box template (not the full-canvas fallback), `item.border`
        # was measured on the full uncropped canvas and must not be subtracted a second time.
        own_border = (float("nan"),) * len(BORDER_SIDES) if from_template_box else item.border
        sprocket_floor = () if from_template_box else item.sprocket_border
        border = _reconcile_gate_border(
            rect,
            own_border,
            template.border,
            () if from_template_box else item.bright_border,
            sprocket_floor,
            template,
            item.row_occupancy,
            item.col_occupancy,
            item.canvas_shape,
        )
        if item.rebate_trim != 1.0:
            border = tuple(value * item.rebate_trim for value in border)
        inset = _inset_rect_by_border(rect, border)
        trimmed = inset != rect
        roi = _pixel_roi(inset, item.canvas_shape)
        if trimmed:
            # Only the inset breaks the ratio, so only the inset re-imposes it. An untrimmed
            # rect passes through exactly, keeping half-open pixel bounds.
            roi = _apply_target_ratio(roi, item.canvas_shape, item.target_ratio, item.row_occupancy, item.col_occupancy)
        # A measured inset already lands on the rebate edge, so padding it back out by an
        # unrelated fraction would restore the rebate.
        pad_ratio = 0.0 if trimmed else safety_border
        y1, y2, x1, x2 = add_uniform_safety_border(roi, item.canvas_shape, pad_ratio)
        h, w = item.canvas_shape
        if y2 <= y1 or x2 <= x1:
            continue
        manual_rect = (x1 / w, y1 / h, x2 / w, y2 / h)
        results.append(
            ResolvedCrop(
                key=item.key,
                crop_rect=tuple(float(np.clip(v, 0.0, 1.0)) for v in manual_rect),
                correction_angle=angle,
                confidence=float(np.clip(confidence, 0.0, 1.0)),
                calibrated=calibrated,
            )
        )
    return results
