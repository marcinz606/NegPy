import cv2
import numpy as np
import pytest
from negpy.features.geometry.logic import (
    AUTOCROP_DETECT_RES,
    BORDER_SIDES,
    _closest_standard_ratio,
    _detection_luma,
    _main_frame,
    _trim_holder_band,
    _normalize_detection_input,
    _refine_roi_to_image,
    _roi_from_measured_border,
    detect_closest_aspect_ratio,
    detect_film_bounds_with_confidence,
    get_autocrop_coords,
    get_manual_crop_coords,
    get_manual_rect_coords,
    match_orientation,
    measure_film_border,
    measure_film_edges,
    rotate_geometry_and_analysis,
    scale_roi_inset,
    toggle_flip,
)
from negpy.features.geometry.processor import CropProcessor, GeometryProcessor
from negpy.features.geometry.models import AutocropMode, GeometryConfig
from negpy.domain.interfaces import PipelineContext
from negpy.kernel.image.logic import apply_geometry_orientation
from negpy.domain.models import CROP_RATIO_CHOICES, AspectRatio, canonical_crop_ratio


def test_get_manual_crop_coords_zero_offset():
    img = np.zeros((100, 200, 3), dtype=np.float32)
    roi = get_manual_crop_coords(img, offset_px=0)
    assert roi == (0, 100, 0, 200)


def test_get_manual_crop_coords_positive_offset():
    img = np.zeros((100, 200, 3), dtype=np.float32)
    roi = get_manual_crop_coords(img, offset_px=10)
    # 10 pixels from each side
    assert roi == (10, 90, 10, 190)


def test_get_manual_crop_coords_scale_factor():
    img = np.zeros((100, 200, 3), dtype=np.float32)
    roi = get_manual_crop_coords(img, offset_px=10, scale_factor=2.0)
    # 20 pixels from each side
    assert roi == (20, 80, 20, 180)


def test_get_manual_crop_coords_negative_offset():
    img = np.zeros((100, 200, 3), dtype=np.float32)
    # Negative offset should try to expand, but be clipped to image bounds if starting from (0, h, 0, w)
    roi = get_manual_crop_coords(img, offset_px=-10)
    assert roi == (0, 100, 0, 200)


def test_geometry_processor_manual_offset():
    img = np.zeros((100, 200, 3), dtype=np.float32)
    # Manual crop rect defined -> should skip auto-crop
    config = GeometryConfig(crop_rect=(0.1, 0.1, 0.9, 0.9), autocrop_offset=0)
    processor = GeometryProcessor(config)
    context = PipelineContext(scale_factor=1.0, original_size=(100, 200))

    processor.process(img, context)

    # Values based on (0.1, 0.1, 0.9, 0.9) of (100, 200)
    assert context.active_roi == (10, 90, 20, 180)


def test_geometry_processor_no_manual_rect_no_offset():
    img = np.zeros((100, 200, 3), dtype=np.float32)
    # No manual crop and auto-crop disabled -> should keep the full image.
    config = GeometryConfig(autocrop_offset=0)
    processor = GeometryProcessor(config)
    context = PipelineContext(scale_factor=1.0, original_size=(100, 200))

    processor.process(img, context)

    assert context.active_roi is None


def test_geometry_processor_never_detects():
    """An armed auto crop carries no rect yet, and the processor does not go looking for
    one: detection belongs to ImageProcessor, upstream of both engines, so a preview and
    an export of one edit cannot resolve different frames."""
    img = np.ones((240, 360, 3), dtype=np.float32)
    img[50:190, 90:270] = 0.05

    config = GeometryConfig(crop_from_auto=True, autocrop_offset=0, autocrop_ratio="Free")
    context = PipelineContext(scale_factor=1.0, original_size=(240, 360))

    GeometryProcessor(config).process(img, context)

    assert context.active_roi is None


def test_get_autocrop_coords_detects_dark_frame_on_light_bed():
    img = np.ones((240, 360, 3), dtype=np.float32)
    img[50:190, 90:270] = 0.05

    roi = get_autocrop_coords(img, offset_px=0, scale_factor=1.0, target_ratio_str="Free")

    y1, y2, x1, x2 = roi
    assert 35 <= y1 <= 70
    assert 170 <= y2 <= 205
    assert 75 <= x1 <= 110
    assert 250 <= x2 <= 285


def test_trim_opaque_border_removes_holder_bands():
    from negpy.features.geometry.logic import _trim_opaque_border

    lum = np.full((100, 120), 0.4, dtype=np.float32)
    lum[90:, :] = 0.0  # opaque holder band at the bottom (10px)
    lum[:, :6] = 0.0  # opaque sliver on the left (6px)

    y1, y2, x1, x2 = _trim_opaque_border(lum, (0, 100, 0, 120))
    assert (y1, y2, x1, x2) == (0, 90, 6, 120)


def test_trim_opaque_border_noop_without_black_band():
    from negpy.features.geometry.logic import _trim_opaque_border

    lum = np.full((100, 120), 0.4, dtype=np.float32)
    roi = (10, 90, 5, 115)
    assert _trim_opaque_border(lum, roi) == roi


def test_trim_opaque_border_keeps_dark_negative_content():
    # Dark negative content still transmits film base (lum ~ 0.08) — well above the
    # opaque threshold, so it must NOT be trimmed as if it were a holder band.
    from negpy.features.geometry.logic import _trim_opaque_border

    lum = np.full((100, 120), 0.4, dtype=np.float32)
    lum[80:, :] = 0.08
    assert _trim_opaque_border(lum, (0, 100, 0, 120)) == (0, 100, 0, 120)


def test_trim_opaque_border_keeps_an_all_black_roi_whole():
    # Every side runs to the cap without finding a boundary, so none of them is one.
    from negpy.features.geometry.logic import _trim_opaque_border

    lum = np.zeros((100, 100), dtype=np.float32)

    assert _trim_opaque_border(lum, (0, 100, 0, 100)) == (0, 100, 0, 100)


def test_trim_opaque_border_keeps_a_slide_shadow_running_to_the_edge():
    # A slide's shadows reach true black, so dark picture at the frame edge reads like
    # the holder mask. It is told apart by running past the cap: a mask band ends.
    from negpy.features.geometry.logic import _trim_opaque_border

    lum = np.full((100, 200), 0.4, dtype=np.float32)
    lum[:, :60] = 0.0

    assert _trim_opaque_border(lum, (0, 100, 0, 200)) == (0, 100, 0, 200)


def test_trim_opaque_border_still_trims_a_band_that_ends_inside_the_cap():
    from negpy.features.geometry.logic import _trim_opaque_border

    lum = np.full((100, 200), 0.4, dtype=np.float32)
    lum[:, :30] = 0.0

    assert _trim_opaque_border(lum, (0, 100, 0, 200)) == (0, 100, 30, 200)


def test_get_autocrop_coords_fallback_preserves_valid_roi_for_flat_image():
    img = np.ones((120, 200, 3), dtype=np.float32) * 0.5

    roi = get_autocrop_coords(img, offset_px=0, scale_factor=1.0, target_ratio_str="Free")

    y1, y2, x1, x2 = roi
    assert 0 <= y1 < y2 <= 120
    assert 0 <= x1 < x2 <= 200
    assert y2 - y1 > 0
    assert x2 - x1 > 0


def test_crop_consistency_across_resolutions():
    # Simulate a full res image and a preview image
    full_h, full_w = 3000, 4500
    prev_h, prev_w = 1000, 1500

    config = GeometryConfig(crop_from_auto=True, crop_rect=(0.1, 0.1, 0.9, 0.9), autocrop_offset=10)
    processor = GeometryProcessor(config)

    ctx_full = PipelineContext(
        scale_factor=max(full_h, full_w) / float(max(full_h, full_w)),
        original_size=(full_h, full_w),
    )
    processor.process(np.zeros((full_h, full_w, 3)), ctx_full)

    ctx_prev = PipelineContext(
        scale_factor=max(prev_h, prev_w) / float(max(full_h, full_w)),
        original_size=(prev_h, prev_w),
    )
    processor.process(np.zeros((prev_h, prev_w, 3)), ctx_prev)

    y1_f, y2_f, x1_f, x2_f = ctx_full.active_roi
    y1_p, y2_p, x1_p, x2_p = ctx_prev.active_roi

    assert abs(y1_f / full_h - y1_p / prev_h) < 0.001
    assert abs(x1_f / full_w - x1_p / prev_w) < 0.001


def test_map_coords_to_geometry_flips():
    from negpy.features.geometry.logic import map_coords_to_geometry

    orig_shape = (1000, 2000)  # H, W
    nx, ny = 0.2, 0.3  # Top left quadrant

    # Horizontal flip
    fnx, fny = map_coords_to_geometry(nx, ny, orig_shape, flip_horizontal=True)
    assert abs(fnx - 0.8) < 0.001
    assert abs(fny - 0.3) < 0.001

    # Vertical flip
    fnx, fny = map_coords_to_geometry(nx, ny, orig_shape, flip_vertical=True)
    assert abs(fnx - 0.2) < 0.001
    assert abs(fny - 0.7) < 0.001

    # Both
    fnx, fny = map_coords_to_geometry(nx, ny, orig_shape, flip_horizontal=True, flip_vertical=True)
    assert abs(fnx - 0.8) < 0.001
    assert abs(fny - 0.7) < 0.001


def test_get_manual_rect_coords_transformed_dims():
    from negpy.features.geometry.logic import get_manual_rect_coords

    # The rect is normalized in the already-transformed image, so it scales directly by
    # the passed (transformed) dims — no rotation/flip re-mapping, no bounding box.
    img = np.zeros((200, 100, 3), dtype=np.float32)  # transformed H=200, W=100
    roi = get_manual_rect_coords(img, (0.0, 0.0, 0.5, 0.5), offset_px=0)
    assert roi == (0, 100, 0, 50)


def test_get_manual_rect_coords_offset_inset():
    from negpy.features.geometry.logic import get_manual_rect_coords

    img = np.zeros((100, 100, 3), dtype=np.float32)
    roi = get_manual_rect_coords(img, (0.2, 0.2, 0.8, 0.8), offset_px=5)
    # 0.2..0.8 of 100 = 20..80, inset 5px each side => 25..75
    assert roi == (25, 75, 25, 75)


def test_manual_crop_no_inflation_under_fine_rotation():
    # Regression (#task6): the manual crop rect lives in transformed (display) space, so
    # fine rotation — which preserves the image dims — must resolve to the identical ROI
    # instead of inflating it via a corner-mapped bounding box.
    rect = (0.2, 0.2, 0.8, 0.8)
    img = np.zeros((400, 600, 3), dtype=np.float32)

    ctx_base = PipelineContext(scale_factor=1.0, original_size=(400, 600))
    GeometryProcessor(GeometryConfig(crop_rect=rect, autocrop_offset=0)).process(img, ctx_base)

    ctx_rot = PipelineContext(scale_factor=1.0, original_size=(400, 600))
    GeometryProcessor(GeometryConfig(crop_rect=rect, autocrop_offset=0, fine_rotation=4.0)).process(img, ctx_rot)

    assert ctx_base.active_roi == ctx_rot.active_roi
    # Exactly the fractional slice of the transformed frame, un-inflated.
    assert ctx_base.active_roi == (80, 320, 120, 480)


def test_translate_within_bounds():
    from pytest import approx
    from negpy.features.geometry.logic import translate_normalized_rect

    rect = (0.2, 0.2, 0.6, 0.5)
    result = translate_normalized_rect(rect, 0.1, 0.05)
    assert result == approx((0.3, 0.25, 0.7, 0.55))


def test_translate_clamps_at_right_edge():
    from pytest import approx
    from negpy.features.geometry.logic import translate_normalized_rect

    rect = (0.6, 0.2, 0.9, 0.5)
    nx1, ny1, nx2, ny2 = translate_normalized_rect(rect, 0.5, 0.0)
    assert nx2 == approx(1.0)
    assert nx1 == approx(0.7)  # 1.0 - width 0.3
    assert (ny1, ny2) == approx((0.2, 0.5))


def test_translate_clamps_at_left_edge():
    from pytest import approx
    from negpy.features.geometry.logic import translate_normalized_rect

    rect = (0.2, 0.2, 0.6, 0.5)
    nx1, ny1, nx2, ny2 = translate_normalized_rect(rect, -0.5, 0.0)
    assert nx1 == approx(0.0)
    assert nx2 == approx(0.4)  # width preserved
    assert (ny1, ny2) == approx((0.2, 0.5))


def test_translate_clamps_top_and_bottom():
    from pytest import approx
    from negpy.features.geometry.logic import translate_normalized_rect

    rect = (0.2, 0.2, 0.6, 0.5)
    _, ny1_top, _, ny2_top = translate_normalized_rect(rect, 0.0, -0.5)
    assert ny1_top == approx(0.0)
    assert ny2_top == approx(0.3)  # height 0.3 preserved

    _, ny1_bot, _, ny2_bot = translate_normalized_rect(rect, 0.0, 0.9)
    assert ny2_bot == approx(1.0)
    assert ny1_bot == approx(0.7)  # 1.0 - 0.3


def test_translate_clamps_diagonally():
    from pytest import approx
    from negpy.features.geometry.logic import translate_normalized_rect

    rect = (0.6, 0.6, 0.9, 0.9)
    result = translate_normalized_rect(rect, 0.5, 0.5)
    assert result == approx((0.7, 0.7, 1.0, 1.0))


def test_translate_zero_delta_is_identity():
    from negpy.features.geometry.logic import translate_normalized_rect

    rect = (0.2, 0.3, 0.7, 0.8)
    assert translate_normalized_rect(rect, 0.0, 0.0) == rect


def test_translate_full_size_rect_no_movement():
    from negpy.features.geometry.logic import translate_normalized_rect

    rect = (0.0, 0.0, 1.0, 1.0)
    assert translate_normalized_rect(rect, 0.5, -0.5) == rect


def test_straighten_horizontal_right_end_down_rotates_ccw():
    from pytest import approx
    from negpy.features.geometry.logic import straighten_delta_degrees

    # Horizon drawn with the right end lower: lift it by rotating CCW (stored +).
    assert straighten_delta_degrees(100.0, 5.0) == approx(2.8624, abs=1e-3)
    # Same physical line drawn from the other end gives the same correction.
    assert straighten_delta_degrees(-100.0, -5.0) == approx(2.8624, abs=1e-3)


def test_straighten_horizontal_right_end_up_rotates_cw():
    from pytest import approx
    from negpy.features.geometry.logic import straighten_delta_degrees

    assert straighten_delta_degrees(100.0, -5.0) == approx(-2.8624, abs=1e-3)


def test_straighten_vertical_intent_snaps_to_plumb():
    from pytest import approx
    from negpy.features.geometry.logic import straighten_delta_degrees

    # Building edge drawn bottom-to-top with the top leaning right (CW tilt):
    # correct by rotating CCW (stored +).
    assert straighten_delta_degrees(10.0, -100.0) == approx(5.7106, abs=1e-3)
    # Top leaning left corrects CW (stored -).
    assert straighten_delta_degrees(-10.0, -100.0) == approx(-5.7106, abs=1e-3)


def test_straighten_exact_axes_need_no_correction():
    from negpy.features.geometry.logic import straighten_delta_degrees

    assert straighten_delta_degrees(50.0, 0.0) == 0.0
    assert straighten_delta_degrees(0.0, 50.0) == 0.0


def test_straighten_result_bounded_to_quarter_turn():
    from negpy.features.geometry.logic import straighten_delta_degrees

    for dx, dy in ((1, 1), (-1, 1), (1, -3), (7, 2), (-5, -9)):
        assert -45.0 <= straighten_delta_degrees(float(dx), float(dy)) <= 45.0


def test_rotate_rect_ccw_quarter_turn():
    from pytest import approx
    from negpy.features.geometry.logic import rotate_normalized_rect

    # A rect in the top-left maps to the bottom-left after one CCW turn: content at
    # (u, v) moves to (v, 1 - u), so (0.1,0.1)->(0.1,0.9) and (0.4,0.3)->(0.3,0.6).
    rect = (0.1, 0.1, 0.4, 0.3)
    assert rotate_normalized_rect(rect, 1) == approx((0.1, 0.6, 0.3, 0.9))


def test_rotate_rect_cw_is_inverse_of_ccw():
    from pytest import approx
    from negpy.features.geometry.logic import rotate_normalized_rect

    rect = (0.15, 0.2, 0.6, 0.55)
    ccw = rotate_normalized_rect(rect, 1)
    assert rotate_normalized_rect(ccw, -1) == approx(rect)


def test_rotate_rect_180_flips_both_axes():
    from pytest import approx
    from negpy.features.geometry.logic import rotate_normalized_rect

    rect = (0.1, 0.2, 0.4, 0.5)
    assert rotate_normalized_rect(rect, 2) == approx((0.6, 0.5, 0.9, 0.8))


def test_rotate_rect_four_turns_is_identity():
    from pytest import approx
    from negpy.features.geometry.logic import rotate_normalized_rect

    rect = (0.15, 0.2, 0.6, 0.55)
    assert rotate_normalized_rect(rect, 4) == approx(rect)


def test_match_orientation_keeps_the_rect_on_the_same_pixels():
    """Every orientation to every other, checked on the pixels the pipeline shows."""
    source = np.arange(40 * 60, dtype=np.float32).reshape(40, 60)
    orientations = [(k, h, v) for k in range(4) for h in (False, True) for v in (False, True)]

    def content(orientation, rect):
        shown = apply_geometry_orientation(source, *orientation)
        height, width = shown.shape
        x1, y1, x2, y2 = (round(c * n) for c, n in zip(rect, (width, height, width, height)))
        return np.sort(shown[y1:y2, x1:x2], axis=None)

    rect = (0.2, 0.15, 0.8, 0.5)
    for start in orientations:
        geo = GeometryConfig(rotation=start[0], flip_horizontal=start[1], flip_vertical=start[2], crop_rect=rect, fine_rotation=0.5)
        for end in orientations:
            target = GeometryConfig(rotation=end[0], flip_horizontal=end[1], flip_vertical=end[2])
            turned, analysis_rect = match_orientation(geo, rect, target)
            assert (turned.rotation, turned.flip_horizontal, turned.flip_vertical) == end
            np.testing.assert_array_equal(content(end, turned.crop_rect), content(start, rect))
            assert analysis_rect == turned.crop_rect
            mirrored = (start[1] != start[2]) != (end[1] != end[2])
            assert turned.fine_rotation == (-0.5 if mirrored else 0.5)


def test_offset_only_insets_full_image():
    config = GeometryConfig(autocrop_offset=10)
    processor = GeometryProcessor(config)
    ctx = PipelineContext(scale_factor=1.0, original_size=(100, 200))
    processor.process(np.zeros((100, 200, 3), dtype=np.float32), ctx)
    assert ctx.active_roi == (10, 90, 10, 190)


def test_offset_only_respects_scale_factor():
    config = GeometryConfig(autocrop_offset=10)
    processor = GeometryProcessor(config)
    ctx = PipelineContext(scale_factor=0.5, original_size=(100, 200))
    processor.process(np.zeros((100, 200, 3), dtype=np.float32), ctx)
    assert ctx.active_roi == (5, 95, 5, 195)


def test_offset_zero_yields_no_roi():
    config = GeometryConfig(autocrop_offset=0)
    processor = GeometryProcessor(config)
    ctx = PipelineContext(scale_factor=1.0, original_size=(100, 200))
    processor.process(np.zeros((100, 200, 3), dtype=np.float32), ctx)
    assert ctx.active_roi is None


def test_negative_offset_yields_full_image_roi():
    config = GeometryConfig(autocrop_offset=-5)
    processor = GeometryProcessor(config)
    ctx = PipelineContext(scale_factor=1.0, original_size=(100, 200))
    processor.process(np.zeros((100, 200, 3), dtype=np.float32), ctx)
    # Negative offset hits the >0 guard → no inset → no ROI
    assert ctx.active_roi is None


def test_manual_crop_applies_offset():
    config = GeometryConfig(crop_rect=(0.1, 0.1, 0.9, 0.9), autocrop_offset=20)
    processor = GeometryProcessor(config)
    ctx = PipelineContext(scale_factor=1.0, original_size=(100, 200))
    processor.process(np.zeros((100, 200, 3), dtype=np.float32), ctx)
    # Manual crop rect inset by autocrop_offset (20px at scale_factor=1.0)
    assert ctx.active_roi == (30, 70, 40, 160)


def test_manual_rect_coords_fractional_inset_scale_invariant():
    # Verify get_manual_rect_coords is scale-invariant:
    # calling at preview dims (sf=1.0) then upscaling == calling at full-res dims (sf=3.75).
    # This pins the invariant violated by the pre-fix GPU double-scale bug.
    PREV_H, PREV_W = 1066, 1600
    FULL_H, FULL_W = 4000, 6000
    scale_factor = FULL_W / PREV_W  # 3.75
    manual_rect = (0.1, 0.1, 0.9, 0.9)
    offset_px = 30

    roi_prev = get_manual_rect_coords(
        (PREV_H, PREV_W),
        manual_rect,
        offset_px=offset_px,
        scale_factor=1.0,
    )
    sy, sx = FULL_H / PREV_H, FULL_W / PREV_W
    roi_prev_scaled = (
        int(roi_prev[0] * sy),
        int(roi_prev[1] * sy),
        int(roi_prev[2] * sx),
        int(roi_prev[3] * sx),
    )

    roi_full = get_manual_rect_coords(
        (FULL_H, FULL_W),
        manual_rect,
        offset_px=offset_px,
        scale_factor=scale_factor,
    )

    # Integer truncation at both stages causes ≤2px divergence; bug would cause ~250px error
    for a, b in zip(roi_prev_scaled, roi_full):
        assert abs(a - b) <= 2, f"scale invariant broken: {roi_prev_scaled} vs {roi_full}"


def test_autocrop_margin_scale_invariant():
    # Verify the margin formula inside get_autocrop_coords is scale-invariant.
    # The detection step is not scale-invariant (fixed-size kernels), so we test
    # apply_margin_to_roi directly with a known pre-margin ROI at both scales.
    # This pins the arithmetic the GPU engine relies on after the double-scale fix.
    from negpy.features.geometry.logic import apply_margin_to_roi

    PREV_H, PREV_W = 1066, 1600
    FULL_H, FULL_W = 4000, 6000
    scale_factor = FULL_W / PREV_W  # 3.75
    offset_px = 20

    # Known pre-margin ROI (10%-90% of image) — represents a proportional detection result
    roi_prev_init = (int(0.1 * PREV_H), int(0.9 * PREV_H), int(0.1 * PREV_W), int(0.9 * PREV_W))
    roi_full_init = (int(0.1 * FULL_H), int(0.9 * FULL_H), int(0.1 * FULL_W), int(0.9 * FULL_W))

    # get_autocrop_coords: margin = (2 + offset_px) * scale_factor
    roi_prev = apply_margin_to_roi(roi_prev_init, PREV_H, PREV_W, (2 + offset_px) * 1.0)
    roi_full = apply_margin_to_roi(roi_full_init, FULL_H, FULL_W, (2 + offset_px) * scale_factor)

    sy, sx = FULL_H / PREV_H, FULL_W / PREV_W
    roi_prev_scaled = (
        int(roi_prev[0] * sy),
        int(roi_prev[1] * sy),
        int(roi_prev[2] * sx),
        int(roi_prev[3] * sx),
    )

    # Integer truncation causes ≤2px divergence; pre-fix bug caused ~(sf²-sf)*offset ≈ 200px error
    for a, b in zip(roi_prev_scaled, roi_full):
        assert abs(a - b) <= 2, f"margin scale invariant broken: {roi_prev_scaled} vs {roi_full}"


# ── detect_closest_aspect_ratio ──────────────────────────────────────────


def test_detect_closest_aspect_ratio_landscape_3_2():
    # 240x360 image with dark frame inset; contour detection pads ~13px in width.
    # 140h × 210w dark area yields detected ratio ~1.63 → snaps to "3:2".
    img = np.ones((240, 360, 3), dtype=np.float32)
    img[50:190, 75:285] = 0.05
    ratio = detect_closest_aspect_ratio(img)
    assert ratio == "3:2"


def test_detect_closest_aspect_ratio_landscape_4_3():
    # 300x400 image; 200h × 266w dark inset is 1.33 → snaps to "4:3".
    # (Rect was 250w=1.25 before; the old inflated contour bounds happened to read
    # it as ~1.34. Detection is accurate now, so the fixture must actually be 4:3.)
    img = np.ones((300, 400, 3), dtype=np.float32)
    img[50:250, 70:336] = 0.05
    ratio = detect_closest_aspect_ratio(img)
    assert ratio == "4:3"


def test_detect_closest_aspect_ratio_portrait_2_3():
    # Portrait 2:3 frame: 360x240 image, dark area 60:300 (h=240) x 40:200 (w=160) -> 2:3.
    # (Rect centered with 40px margins; the previous 20px right margin was inside the
    # fixed-size morphology kernels' bleed range, inflating the detected box.)
    img = np.ones((360, 240, 3), dtype=np.float32)
    img[60:300, 40:200] = 0.05
    ratio = detect_closest_aspect_ratio(img)
    assert ratio == "2:3"


def test_detect_closest_aspect_ratio_square():
    img = np.ones((300, 300, 3), dtype=np.float32)
    img[30:270, 30:270] = 0.05  # Large dark square, contour detection yields ~1.06 → snaps to "1:1"
    ratio = detect_closest_aspect_ratio(img)
    assert ratio == "1:1"


def test_closest_ratio_keeps_a_square_frame_on_a_3_2_sensor():
    # A 6x6 frame photographed on a 3:2 camera. The image-dimension sanity check used to
    # overrule every format rounder than the sensor, so the one shape this frame is not
    # -- 3:2 -- is exactly what it returned, and autocrop threw away a third of the picture.
    assert _closest_standard_ratio((0, 1000, 0, 1000), (1069, 1600)) == "1:1"
    assert _closest_standard_ratio((0, 1000, 0, 1010), (1069, 1600)) == "1:1"


def test_closest_ratio_still_overrules_a_box_longer_than_its_image():
    # What the sanity check is for: a detection that ran along the frame reads 2.7:1 on a
    # genuine 3:2 scan. A stretched box is longer than the image holding it, never rounder.
    assert _closest_standard_ratio((0, 400, 0, 1080), (1069, 1600)) == "3:2"


def test_detect_closest_aspect_ratio_fallback_on_flat_image():
    img = np.ones((120, 200, 3), dtype=np.float32) * 0.5
    ratio = detect_closest_aspect_ratio(img, fallback="3:2")
    # Flat image: detection may produce degenerate or threshold-based ROI.
    # Result must be a valid AspectRatio enum value (not Free or Original).
    assert ratio in {r.value for r in AspectRatio if r not in (AspectRatio.FREE, AspectRatio.ORIGINAL)}


def test_detect_closest_aspect_ratio_excludes_free_and_original():
    # Awkward ratio: function must not return "Free" or "Original".
    img = np.ones((300, 900, 3), dtype=np.float32)
    img[60:240, 100:800] = 0.05  # ~3.89:1, panoramic
    ratio = detect_closest_aspect_ratio(img)
    assert ratio not in ("Free", "Original")


def test_detect_closest_aspect_ratio_orientation_landscape_picks_landscape_set():
    img = np.ones((240, 360, 3), dtype=np.float32)
    img[60:180, 80:280] = 0.05  # landscape ~5:3
    ratio = detect_closest_aspect_ratio(img)
    w_r, h_r = map(float, ratio.split(":"))
    assert w_r >= h_r  # landscape or 1:1


def test_detect_closest_aspect_ratio_orientation_portrait_picks_portrait_set():
    img = np.ones((360, 240, 3), dtype=np.float32)
    img[80:280, 60:180] = 0.05  # portrait ~3:5
    ratio = detect_closest_aspect_ratio(img)
    w_r, h_r = map(float, ratio.split(":"))
    assert w_r <= h_r  # portrait or 1:1


def test_detect_closest_aspect_ratio_image_dims_sanity_check():
    # 3:2 image (360x240) with a wide dark inset (~2.7:1) that would normally snap to
    # 65:24. The image-dims sanity check should override and return 3:2 instead.
    img = np.ones((240, 360, 3), dtype=np.float32)
    img[90:150, 20:340] = 0.05  # 60h × 320w ≈ 5.3:1 dark band
    ratio = detect_closest_aspect_ratio(img)
    assert ratio == "3:2"


def test_closest_standard_ratio_noisy_3_2_scan_not_misclassified():
    # Regression: 7:5 (1.4) and 16:10 (1.6) were added to the crop-ratio *picker*
    # (CROP_RATIO_CHOICES) but ended up in the same enum _closest_standard_ratio
    # scanned for detection candidates too — close enough to 3:2 (1.5) in log-ratio
    # space that ordinary contour-detection noise (sprocket holes, margin trimming)
    # on a genuine 35mm 3:2 scan got misclassified as "7:5" or "16:10" instead of
    # "3:2". Detection must only consider FILM_FORMAT_RATIOS (real scan formats),
    # not print/screen output sizes — this sweeps ROIs measuring a few percent off
    # an exact 3:2 in both directions and checks none of them flip.
    img_shape = (1000, 1500)  # h, w — image itself is exactly 3:2
    for cw in (1420, 1450, 1480, 1500, 1520, 1550, 1580):
        roi = (0, 1000, 0, cw)  # y1, y2, x1, x2
        ratio = _closest_standard_ratio(roi, img_shape)
        assert ratio == "3:2", f"cw={cw} (ratio={cw / 1000:.3f}) misclassified as {ratio!r}"


def _normalized_roi(roi, h, w):
    y1, y2, x1, x2 = roi
    return (y1 / h, y2 / h, x1 / w, x2 / w)


@pytest.mark.parametrize("rotation_k", [0, 1, 2, 3])
@pytest.mark.parametrize("flip_h", [False, True])
def test_manual_crop_roi_consistent_preview_vs_export(rotation_k, flip_h):
    # The export path reuses GeometryProcessor at full-res scale_factor while the
    # preview runs it downsampled. A manual crop (+ rotation/flip) must resolve to the
    # same fractional region in both, or export won't match the preview (#218).
    full_h, full_w = 3000, 4500
    prev_h, prev_w = 1000, 1500

    config = GeometryConfig(crop_rect=(0.15, 0.2, 0.7, 0.85), rotation=rotation_k, flip_horizontal=flip_h)
    proc = GeometryProcessor(config)

    ctx_full = PipelineContext(scale_factor=1.0, original_size=(full_h, full_w))
    img_full = proc.process(np.zeros((full_h, full_w, 3), dtype=np.float32), ctx_full)

    ctx_prev = PipelineContext(scale_factor=max(prev_h, prev_w) / float(max(full_h, full_w)), original_size=(prev_h, prev_w))
    img_prev = proc.process(np.zeros((prev_h, prev_w, 3), dtype=np.float32), ctx_prev)

    # active_roi lives in post-rotation pixel space; normalize by the rotated frame dims.
    norm_full = _normalized_roi(ctx_full.active_roi, *img_full.shape[:2])
    norm_prev = _normalized_roi(ctx_prev.active_roi, *img_prev.shape[:2])
    for a, b in zip(norm_full, norm_prev):
        assert abs(a - b) < 0.005


@pytest.mark.parametrize("rotation_k", [0, 1, 2, 3])
def test_manual_crop_extracts_same_marker_at_preview_and_export(rotation_k):
    # End-to-end content parity: a marker filling the crop rect must survive the crop
    # identically at full-res (export) and downsampled (preview) resolution. The crop
    # rect is now in transformed (display) space, so a centered marker + centered rect
    # stay aligned under any 90° rotation.
    full_h, full_w = 600, 900
    full = np.zeros((full_h, full_w, 3), dtype=np.float32)
    full[210:390, 315:585] = 1.0  # centered block, normalized (0.35..0.65) in both axes
    prev = cv2.resize(full, (300, 200), interpolation=cv2.INTER_AREA)

    config = GeometryConfig(crop_rect=(0.35, 0.35, 0.65, 0.65), rotation=rotation_k)
    proc = GeometryProcessor(config)
    cropper = CropProcessor(config)

    ctx_full = PipelineContext(scale_factor=1.0, original_size=(full_h, full_w))
    out_full = cropper.process(proc.process(full, ctx_full), ctx_full)

    ctx_prev = PipelineContext(scale_factor=full_w / 300.0, original_size=(200, 300))
    out_prev = cropper.process(proc.process(prev, ctx_prev), ctx_prev)

    # Crop region equals the marker → both crops are (near) fully white regardless of rotation.
    assert out_full.size > 0 and out_prev.size > 0
    assert out_full.mean() > 0.95
    assert out_prev.mean() > 0.9


def _three_tier_negative() -> np.ndarray:
    # Synthetic raw negative: light bed (1.0) >> film base/rebate (0.78) > exposed frame (0.25).
    img = np.full((480, 720, 3), 1.0, dtype=np.float32)
    img[80:400, 100:620] = 0.78  # film strip incl. rebate
    img[105:375, 135:585] = 0.25  # exposed frame, 270h x 450w
    return img


def _three_tier_negative_at(long_edge: int) -> np.ndarray:
    # Same scene as _three_tier_negative, fraction-defined, at arbitrary resolution.
    h, w = round(long_edge * 480 / 720), long_edge
    img = np.full((h, w, 3), 1.0, dtype=np.float32)
    img[round(h * 80 / 480) : round(h * 400 / 480), round(w * 100 / 720) : round(w * 620 / 720)] = 0.78
    img[round(h * 105 / 480) : round(h * 375 / 480), round(w * 135 / 720) : round(w * 585 / 720)] = 0.25
    return img


def test_autocrop_default_ratio_keeps_a_square_frame_square():
    # A 6x6 frame on a 3:2 camera. Autocrop reads the format off the frame it found, so
    # the shipped default must not be a fixed 3:2 -- that center-cropped every format
    # other than 35mm down to a fraction of the picture.
    img = np.full((480, 720, 3), 1.0, dtype=np.float32)
    img[60:420, 180:540] = 0.78  # square film strip incl. rebate
    img[85:395, 205:515] = 0.25  # square exposed frame

    y1, y2, x1, x2 = get_autocrop_coords(img, offset_px=0, scale_factor=1.0, target_ratio_str=GeometryConfig().autocrop_ratio)

    assert (x2 - x1) / (y2 - y1) == pytest.approx(1.0, abs=0.05)


def test_autocrop_film_mode_keeps_rebate():
    img = _three_tier_negative()

    roi = get_autocrop_coords(img, offset_px=0, scale_factor=1.0, target_ratio_str="Free", mode="film")

    y1, y2, x1, x2 = roi
    # ROI reaches into the rebate (outside the exposed frame at 105:375, 135:585),
    # near film bounds 80:400, 100:620 (Free snaps the 1.6:1 film box to 3:2).
    assert y1 < 105 and y2 > 375
    assert x1 < 135 and x2 > 585
    assert 65 <= y1 <= 100
    assert 380 <= y2 <= 420
    assert 95 <= x1 <= 130
    assert 590 <= x2 <= 630


def test_autocrop_image_mode_excludes_rebate():
    img = _three_tier_negative()

    roi = get_autocrop_coords(img, offset_px=0, scale_factor=1.0, target_ratio_str="Free", mode="image")

    y1, y2, x1, x2 = roi
    # ROI hugs the exposed frame (105:375, 135:585), and the rebate band stays excluded.
    assert 88 <= y1 <= 120
    assert 360 <= y2 <= 392
    assert 135 <= x1 <= 145
    assert 575 <= x2 <= 585


def test_autocrop_modes_nest():
    img = _three_tier_negative()

    film = get_autocrop_coords(img, offset_px=0, scale_factor=1.0, target_ratio_str="Free", mode="film")
    image = get_autocrop_coords(img, offset_px=0, scale_factor=1.0, target_ratio_str="Free", mode="image")

    fy1, fy2, fx1, fx2 = film
    iy1, iy2, ix1, ix2 = image
    assert fy1 <= iy1 and fy2 >= iy2
    assert fx1 <= ix1 and fx2 >= ix2
    assert (iy2 - iy1) * (ix2 - ix1) < (fy2 - fy1) * (fx2 - fx1)


def test_autocrop_free_keeps_the_shape_it_finds():
    # A 5:3 frame is no standard ratio. A cut to 3:2 would take a tenth of the picture.
    img = np.full((480, 720, 3), 1.0, dtype=np.float32)
    img[80:400, 100:620] = 0.78
    img[115:385, 135:585] = 0.25

    y1, y2, x1, x2 = get_autocrop_coords(img, offset_px=0, scale_factor=1.0, target_ratio_str="Free", mode="image")

    assert (x2 - x1) / (y2 - y1) == pytest.approx(450 / 270, rel=0.02)


def test_a_box_near_the_ratio_grows_to_it():
    from negpy.features.geometry.logic import _grow_roi_to_ratio

    # 2% short of 3:2: the short axis grows, and the long one keeps its picture.
    assert _grow_roi_to_ratio((100, 394, 100, 550), 600, 900, "3:2") == (97, 397, 100, 550)
    assert _grow_roi_to_ratio((100, 400, 100, 541), 600, 900, "3:2") == (100, 400, 96, 546)
    # At the scan edge the growth goes to the other side.
    assert _grow_roi_to_ratio((0, 294, 100, 550), 600, 900, "3:2") == (0, 300, 100, 550)
    # Further from the ratio it is another format, which the ratio cuts.
    assert _grow_roi_to_ratio((100, 370, 100, 550), 600, 900, "3:2") == (100, 370, 100, 550)
    assert _grow_roi_to_ratio((100, 394, 100, 550), 600, 900, "Free") == (100, 394, 100, 550)


@pytest.mark.parametrize("ratio", ["Free", "3:2"])
def test_autocrop_keeps_a_slide_to_its_black_border(ratio):
    # The walk past a clear rebate would cut into a picture that has none.
    img = np.full((800, 1200, 3), 0.004, dtype=np.float32)
    img[60:740, 90:1110] = np.random.default_rng(5).uniform(0.3, 0.7, (680, 1020, 1))

    y1, y2, x1, x2 = get_autocrop_coords(img, target_ratio_str=ratio, slide=True)

    assert max(y1 - 60, 740 - y2, x1 - 90, 1110 - x2) <= 3
    assert get_autocrop_coords(img, target_ratio_str=ratio)[2] > x1


def _with_sprocket_holes(img: np.ndarray) -> np.ndarray:
    # Bright (bed-level) sprocket holes punched in both rebate bands.
    img = img.copy()
    for x in range(110, 610, 40):
        img[84:94, x : x + 10] = 1.0
        img[386:396, x : x + 10] = 1.0
    return img


def _low_contrast_bw_negative() -> np.ndarray:
    # B&W negative with dark rebate: rebate/image separation too small for tier path.
    img = np.full((480, 720, 3), 1.0, dtype=np.float32)
    img[80:400, 100:620] = 0.40
    img[105:375, 135:585] = 0.25
    return img


def test_autocrop_image_mode_handles_tilt():
    from negpy.features.geometry.logic import apply_fine_rotation

    img = apply_fine_rotation(_three_tier_negative(), 1.5)

    roi = get_autocrop_coords(img, offset_px=0, scale_factor=1.0, target_ratio_str="Free", mode="image")

    y1, y2, x1, x2 = roi
    # Same frame as the straight fixture, bands widened for the tilt.
    assert 78 <= y1 <= 130
    assert 350 <= y2 <= 402
    assert 127 <= x1 <= 180
    assert 540 <= x2 <= 593


def test_autocrop_film_mode_survives_sprocket_holes():
    img = _with_sprocket_holes(_three_tier_negative())

    roi = get_autocrop_coords(img, offset_px=0, scale_factor=1.0, target_ratio_str="Free", mode="film")

    y1, y2, x1, x2 = roi
    assert 65 <= y1 <= 100
    assert 380 <= y2 <= 420
    assert 95 <= x1 <= 130
    assert 590 <= x2 <= 630


def test_autocrop_image_mode_survives_sprocket_holes():
    img = _with_sprocket_holes(_three_tier_negative())

    roi = get_autocrop_coords(img, offset_px=0, scale_factor=1.0, target_ratio_str="Free", mode="image")

    y1, y2, x1, x2 = roi
    assert 88 <= y1 <= 120
    assert 360 <= y2 <= 392
    assert 135 <= x1 <= 145
    assert 575 <= x2 <= 585


def test_autocrop_image_mode_bright_region_touching_edge():
    # Thin-negative band (deep shadow ~ near rebate level) touching the top frame edge:
    # must stay classified as image, not get cropped away.
    img = _three_tier_negative()
    img[105:145, 135:585] = 0.70

    roi = get_autocrop_coords(img, offset_px=0, scale_factor=1.0, target_ratio_str="Free", mode="image")

    y1, _, _, _ = roi
    assert 95 <= y1 <= 125


def test_tier_refinement_handles_low_contrast_dark_rebate():
    # B&W negative with a dark (0.40) but uniform rebate: the per-side plateau
    # detection must still find it and exclude it from the image crop.
    img = _low_contrast_bw_negative()

    roi = get_autocrop_coords(img, offset_px=0, scale_factor=1.0, target_ratio_str="Free", mode="image")
    y1, y2, x1, x2 = roi
    assert 85 <= y1 <= 125
    assert 355 <= y2 <= 395
    assert 115 <= x1 <= 175
    assert 545 <= x2 <= 605


def test_tier_refinement_rejects_when_separation_too_small():
    from negpy.features.geometry.logic import _detection_luma, _refine_film_roi_by_tiers

    # Rebate barely distinguishable from the image (0.78 vs 0.75): the separation
    # gate must reject so the Sobel path decides instead.
    img = np.full((480, 720, 3), 1.0, dtype=np.float32)
    img[80:400, 100:620] = 0.78
    img[105:375, 135:585] = 0.75

    assert _refine_film_roi_by_tiers(_detection_luma(img), (73, 406, 93, 626)) is None


def test_autocrop_resolution_stability():
    # Detection is internally normalized to AUTOCROP_DETECT_RES (1800): 2400 gets
    # downsampled, 900 does not — the normalized ROIs must agree regardless.
    img_a, img_b = _three_tier_negative_at(900), _three_tier_negative_at(2400)

    roi_a = get_autocrop_coords(img_a, offset_px=0, scale_factor=1.0, target_ratio_str="3:2", mode="image")
    roi_b = get_autocrop_coords(img_b, offset_px=0, scale_factor=1.0, target_ratio_str="3:2", mode="image")

    norm_a = _normalized_roi(roi_a, *img_a.shape[:2])
    norm_b = _normalized_roi(roi_b, *img_b.shape[:2])
    for a, b in zip(norm_a, norm_b):
        assert abs(a - b) < 0.015

    # Pairwise agreement is not sufficient: platform-specific floating-point ties
    # can move both results to the same wrong side of a smoothed edge.  The exposed
    # frame and the centered 3:2 crop both occupy 9/16 of each image dimension.
    expected = (7 / 32, 25 / 32, 7 / 32, 25 / 32)
    for normalized in (norm_a, norm_b):
        np.testing.assert_allclose(normalized, expected, rtol=0.0, atol=0.01)


def test_autocrop_parity_preview_vs_fullres():
    # GPU contract: detect on an INTER_AREA-downsampled image with margin carried by
    # scale_factor, upscale ROI — must match full-res detection (CPU path).
    full = _three_tier_negative_at(3600)
    h, w = full.shape[:2]

    roi_full = get_autocrop_coords(full, offset_px=10, scale_factor=3600 / 1600, target_ratio_str="3:2", mode="image")

    small = cv2.resize(full, (round(w * 0.5), round(h * 0.5)), interpolation=cv2.INTER_AREA)
    roi_small = get_autocrop_coords(small, offset_px=10, scale_factor=1800 / 1600, target_ratio_str="3:2", mode="image")
    roi_up = tuple(v * 2 for v in roi_small)

    norm_full = _normalized_roi(roi_full, h, w)
    norm_up = _normalized_roi(roi_up, h, w)
    for a, b in zip(norm_full, norm_up):
        assert abs(a - b) < 0.01


def test_autocrop_borderless_scan_returns_full_frame():
    # Full-frame scan with no light bed or holder visible: mid-tone textured content
    # with a dark region. Detection must not latch onto the dark blob — both modes
    # should return (near) the full frame.
    h, w = 480, 720
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = 0.45 + 0.25 * np.sin(xx / 17.0) * np.cos(yy / 23.0)  # textured mid-tones
    img = np.repeat(base[..., None], 3, axis=2).astype(np.float32)
    img[40:240, 180:560] = 0.12  # dark sky-like blob

    for mode in ("film", "image"):
        y1, y2, x1, x2 = get_autocrop_coords(img, offset_px=0, scale_factor=1.0, target_ratio_str="Free", mode=mode)
        area = (y2 - y1) * (x2 - x1)
        assert area >= 0.90 * h * w, f"mode={mode}: cropped to {area / (h * w):.2f} of frame"


def test_autocrop_image_mode_full_bleed_frame_keeps_film_box():
    # Image content fills the entire film area (no rebate). Image mode must return
    # the film box, not carve an arbitrary inner crop out of the picture.
    h, w = 480, 720
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.full((h, w, 3), 1.0, dtype=np.float32)  # light bed
    texture = 0.30 + 0.20 * np.sin(xx / 13.0) * np.cos(yy / 19.0)
    img[80:400, 100:620] = np.repeat(texture[80:400, 100:620, None], 3, axis=2)

    # The property under test, stated directly: a textured edge with no border on it is
    # not a border. The picture here swings 0.10-0.50, so it crosses any relative level
    # test; what refuses it is the gradient gate, since a sine that gentle never steps.
    lum = _detection_luma(_normalize_detection_input(img, AUTOCROP_DETECT_RES)[0])
    assert measure_film_edges(lum, (80, 400, 100, 620)) == dict.fromkeys(BORDER_SIDES, 0.0)

    y1, y2, x1, x2 = get_autocrop_coords(img, offset_px=0, scale_factor=1.0, target_ratio_str="Free", mode="image")

    # Film box is 80:400, 100:620 — crop must cover (almost) all of it. The shortfall is
    # the "Free" ratio squaring off a 1.63 film area, plus the few px of bed the contour
    # box runs wide and the walk then takes back; neither is a carve into the picture.
    assert (y2 - y1) * (x2 - x1) >= 0.85 * 320 * 520
    assert y1 >= 60 and y2 <= 420 and x1 >= 80 and x2 <= 640  # and stay near the film


def test_find_rebate_level_requires_opposite_pair():
    from negpy.features.geometry.logic import _find_rebate_level

    lum = np.full((200, 200), 0.2, dtype=np.float32)
    lum[:8, :] = 1.0  # a few bed-level pixels so the global P99 anchor sits high
    roi = (0, 200, 0, 200)

    one_side = lum.copy()
    one_side[:, -16:] = 0.8  # lone bright strip (e.g. a sunlit window edge)
    assert _find_rebate_level(one_side, roi) is None

    pair = lum.copy()
    pair[:, :16] = 0.8
    pair[:, -16:] = 0.8  # rebate border on both left and right
    res = _find_rebate_level(pair, roi)
    assert res is not None and abs(res[0] - 0.8) < 0.05


def test_tier_refinement_rejects_split_occupancy_sliver():
    from negpy.features.geometry.logic import _detection_luma, _refine_film_roi_by_tiers

    # Full-bleed frame whose picture reaches the left and right film edges as a uniform
    # bright band, so those two sides read as a rebate pair, and whose middle carries a
    # wide bright region. Column occupancy then breaks in two and the longest run keeps
    # 255 of the box's 520 px — under the half-a-side floor, so the tiers must be refused
    # and the Sobel path left to decide. Mirrored too: the run that wins is the one the
    # flip puts first, so a frame flipped horizontally fails on the opposite side.
    film_roi = (80, 400, 100, 620)
    img = np.full((480, 720, 3), 1.0, dtype=np.float32)  # light bed
    img[80:400, 100:620] = 0.30  # picture
    img[80:400, 100:130] = 0.90  # bright left edge, read as rebate
    img[80:400, 590:620] = 0.90  # bright right edge, read as rebate
    img[80:400, 385:545] = 0.90  # bright content splitting the picture

    for oriented in (img, np.ascontiguousarray(np.fliplr(img))):
        assert _refine_film_roi_by_tiers(_detection_luma(oriented), film_roi) is None

    # Control: the same rebate pair without the split still refines to the picture.
    intact = img.copy()
    intact[80:400, 385:545] = 0.30
    refined = _refine_film_roi_by_tiers(_detection_luma(intact), film_roi)
    assert refined is not None and refined[0][3] - refined[0][2] >= 0.80 * 520


_HIGH_KEY_FILM_ROI = (20, 460, 20, 700)


def _high_key_film(thin_rows: bool = True) -> np.ndarray:
    """Clear rebate around a picture on a light bed. With `thin_rows`, half of each row of the
    picture's lower part reads as bright as the rebate, so row occupancy dips under the run threshold."""
    rng = np.random.default_rng(4)
    img = np.full((480, 720, 3), 1.0, dtype=np.float32)
    img[20:460, 20:700] = 0.80
    img[60:420, 70:650] = 0.30
    if thin_rows:
        img[280:420, 70:650] = np.where(rng.random((140, 580, 1)) < 0.5, 0.80, 0.30)
    return img


def test_tier_refinement_refuses_a_run_that_ends_inside_the_picture():
    from negpy.features.geometry.logic import _detection_luma, _refine_film_roi_by_tiers

    lum = _detection_luma(_high_key_film())
    y1, y2, x1, x2 = _HIGH_KEY_FILM_ROI
    assert _refine_film_roi_by_tiers(lum, _HIGH_KEY_FILM_ROI) is None
    flipped = np.ascontiguousarray(np.flipud(lum))
    assert _refine_film_roi_by_tiers(flipped, (480 - y2, 480 - y1, x1, x2)) is None

    # Control: with clear rebate past the run, the same picture refines to its own edge.
    refined = _refine_film_roi_by_tiers(_detection_luma(_high_key_film(thin_rows=False)), _HIGH_KEY_FILM_ROI)
    assert refined is not None and abs(refined[0][1] - 420) <= 6


def test_tier_refinement_keeps_a_tilted_picture():
    from negpy.features.geometry.logic import _detection_luma, _refine_film_roi_by_tiers, apply_fine_rotation

    # A tilted edge spreads across rows, so the mean of the rows past the run stays high.
    tilted = apply_fine_rotation(_high_key_film(thin_rows=False), 2.0)
    refined = _refine_film_roi_by_tiers(_detection_luma(tilted), _HIGH_KEY_FILM_ROI)
    assert refined is not None and refined[0][1] - refined[0][0] <= 400


def test_tier_refinement_keeps_a_picture_beside_a_narrow_frame_gap():
    from negpy.features.geometry.logic import _detection_luma, _refine_film_roi_by_tiers

    # The next frame starts 8 px past the picture, inside the reach of the rebate check.
    img = _high_key_film(thin_rows=False)
    img[60:420, 20:62] = 0.30
    refined = _refine_film_roi_by_tiers(_detection_luma(img), _HIGH_KEY_FILM_ROI)
    assert refined is not None and abs(refined[0][2] - 70) <= 8


def test_autocrop_image_mode_single_bright_side_not_rebate():
    # High-key full-bleed frame with a uniform bright strip on ONE side only (a
    # sunlit window edge) plus a dark subject. The bright strip must NOT be taken
    # for film rebate — image mode must keep the frame, not crop to the subject.
    h, w = 480, 720
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    texture = 0.45 + 0.20 * np.sin(xx / 13.0) * np.cos(yy / 19.0)
    img = np.repeat(texture[..., None], 3, axis=2).astype(np.float32)
    img[:, -40:] = 0.80  # uniform bright strip on the right edge only
    img[120:300, 200:480] = 0.15  # dark subject

    for mode in ("film", "image"):
        y1, y2, x1, x2 = get_autocrop_coords(img, offset_px=0, scale_factor=1.0, target_ratio_str="Free", mode=mode)
        area = (y2 - y1) * (x2 - x1)
        assert area >= 0.85 * h * w, f"mode={mode}: cropped to {area / (h * w):.2f} of frame"


def test_place_window_by_occupancy_maximizes_coverage():
    from negpy.features.geometry.logic import _place_window_by_occupancy

    occ = np.zeros(14, dtype=np.float32)
    occ[4:10] = 1.0
    assert _place_window_by_occupancy(0, 14, 6, occ, 1.0) == 4


def test_place_window_by_occupancy_ties_center():
    from negpy.features.geometry.logic import _place_window_by_occupancy

    occ = np.ones(20, dtype=np.float32)
    assert _place_window_by_occupancy(0, 20, 10, occ, 1.0) == 5


def test_place_window_by_occupancy_clamps_to_bounds():
    from negpy.features.geometry.logic import _place_window_by_occupancy

    occ = np.zeros(20, dtype=np.float32)
    occ[16:] = 1.0
    assert _place_window_by_occupancy(0, 20, 8, occ, 1.0) == 12


def test_aspect_placement_uniform_occupancy_matches_centering():
    # Symmetric fixture: occupancy is uniform inside the frame, so occupancy
    # placement must reproduce the centered crop of the pre-placement behavior.
    img = _three_tier_negative()

    roi = get_autocrop_coords(img, offset_px=0, scale_factor=1.0, target_ratio_str="3:2", mode="image")

    y1, y2, x1, x2 = roi
    assert abs((x1 - 135) - (585 - x2)) <= 6  # crop centered within the frame
    assert abs((x2 - x1) / (y2 - y1) - 1.5) < 0.02


def test_enforce_roi_aspect_ratio_centering_unchanged():
    from negpy.features.geometry.logic import enforce_roi_aspect_ratio

    # Pins the manual-crop path: plain centering, no occupancy involved.
    assert enforce_roi_aspect_ratio((100, 400, 50, 650), 480, 720, "3:2") == (100, 400, 125, 575)
    assert enforce_roi_aspect_ratio((100, 400, 50, 650), 480, 720, "Free") == (100, 400, 50, 650)


def test_autocrop_specific_ratio_holds_in_both_modes():
    img = _three_tier_negative()

    for mode in ("film", "image"):
        roi = get_autocrop_coords(img, offset_px=0, scale_factor=1.0, target_ratio_str="3:2", mode=mode)
        y1, y2, x1, x2 = roi
        aspect = (x2 - x1) / (y2 - y1)
        assert abs(aspect - 1.5) < 0.05, f"mode={mode}: aspect {aspect} not ~3:2"


# ── flip toggle (mirror parity under fine rotation) ──────────────────────


def test_toggle_flip_toggles_flag_and_negates_fine_rotation():
    from negpy.features.geometry.logic import toggle_flip

    geo = GeometryConfig(fine_rotation=5.0)
    flipped = toggle_flip(geo, horizontal=True)
    assert flipped.flip_horizontal is True
    assert flipped.fine_rotation == -5.0

    flipped_v = toggle_flip(geo, horizontal=False)
    assert flipped_v.flip_vertical is True
    assert flipped_v.fine_rotation == -5.0

    # Toggling the same axis again restores the original geometry exactly.
    assert toggle_flip(flipped, horizontal=True) == geo


def test_toggle_flip_zero_fine_rotation_stays_zero():
    from negpy.features.geometry.logic import toggle_flip

    assert toggle_flip(GeometryConfig(), horizontal=True).fine_rotation == 0.0


def test_mirror_normalized_rect():
    from pytest import approx
    from negpy.features.geometry.logic import mirror_normalized_rect

    assert mirror_normalized_rect((0.1, 0.2, 0.5, 0.7), horizontal=True) == approx((0.5, 0.2, 0.9, 0.7))
    assert mirror_normalized_rect((0.1, 0.2, 0.5, 0.7), horizontal=False) == approx((0.1, 0.3, 0.5, 0.8))


def test_toggle_flip_mirrors_crop_rect():
    from pytest import approx
    from negpy.features.geometry.logic import toggle_flip

    geo = GeometryConfig(fine_rotation=3.0, crop_rect=(0.1, 0.2, 0.5, 0.7))
    flipped_h = toggle_flip(geo, horizontal=True)
    assert flipped_h.crop_rect == approx((0.5, 0.2, 0.9, 0.7))
    flipped_v = toggle_flip(geo, horizontal=False)
    assert flipped_v.crop_rect == approx((0.1, 0.3, 0.5, 0.8))
    # Round trip restores the rect (corner order preserved).
    assert toggle_flip(flipped_h, horizontal=True).crop_rect == approx(geo.crop_rect)


# ── rotate/flip fan-out (geometry + analysis rect, no WorkspaceConfig) ───


def test_rotate_geometry_and_analysis_visual_direction_unmirrored():
    from negpy.features.geometry.logic import rotate_geometry_and_analysis

    geo = GeometryConfig(rotation=0)
    new_geo, new_rect = rotate_geometry_and_analysis(geo, None, direction=1)
    assert new_geo.rotation == 1
    assert new_rect is None


def test_rotate_geometry_and_analysis_mirrored_inverts_stored_rotation():
    from negpy.features.geometry.logic import rotate_geometry_and_analysis

    # Under a single mirror, the stored field turns opposite to the click's visual
    # direction, but the crop/analysis rects — display-space — still turn by it.
    geo = GeometryConfig(rotation=0, flip_horizontal=True, crop_rect=(0.0, 0.0, 0.5, 1.0))
    new_geo, new_rect = rotate_geometry_and_analysis(geo, (0.0, 0.0, 1.0, 0.5), direction=1)
    assert new_geo.rotation == 3
    assert new_geo.crop_rect == pytest.approx((0.0, 0.5, 1.0, 1.0))
    assert new_rect == pytest.approx((0.0, 0.0, 0.5, 1.0))


def test_rotate_geometry_and_analysis_both_flips_behaves_unmirrored():
    from negpy.features.geometry.logic import rotate_geometry_and_analysis

    # flip_horizontal == flip_vertical (both or neither) is a 180 with no net
    # handedness change, so rotation turns by the visual direction as usual.
    geo = GeometryConfig(rotation=0, flip_horizontal=True, flip_vertical=True)
    new_geo, _ = rotate_geometry_and_analysis(geo, None, direction=1)
    assert new_geo.rotation == 1


def test_flip_geometry_and_analysis_mirrors_both():
    from negpy.features.geometry.logic import flip_geometry_and_analysis

    geo = GeometryConfig(crop_rect=(0.1, 0.2, 0.5, 0.7))
    new_geo, new_rect = flip_geometry_and_analysis(geo, (0.0, 0.0, 0.5, 1.0), horizontal=True)
    assert new_geo.flip_horizontal is True
    assert new_geo.crop_rect == pytest.approx((0.5, 0.2, 0.9, 0.7))
    assert new_rect == pytest.approx((0.5, 0.0, 1.0, 1.0))


def test_flip_geometry_and_analysis_no_rect_stays_none():
    from negpy.features.geometry.logic import flip_geometry_and_analysis

    _, new_rect = flip_geometry_and_analysis(GeometryConfig(), None, horizontal=True)
    assert new_rect is None


@pytest.mark.parametrize("horizontal", [True, False])
def test_flip_with_negated_angle_is_exact_display_mirror_in_mapper(horizontal):
    # The reported bug: flipping while fine rotation is set must mirror the DISPLAYED
    # (rotated) image. The pipeline applies flip BEFORE fine rotation, and
    # mirror(rotate(+a, x)) == rotate(-a, mirror(x)) — so a raw-space point mapped
    # through (flip, -a) must land at the mirror of its (+a, no flip) position.
    from negpy.features.geometry.logic import map_coords_to_geometry

    orig_shape = (1000, 1500)
    for nx, ny in [(0.5, 0.5), (0.35, 0.4), (0.62, 0.58), (0.45, 0.3)]:
        bx, by = map_coords_to_geometry(nx, ny, orig_shape, fine_rotation=5.0)
        fx, fy = map_coords_to_geometry(
            nx,
            ny,
            orig_shape,
            fine_rotation=-5.0,
            flip_horizontal=horizontal,
            flip_vertical=not horizontal,
        )
        if horizontal:
            assert abs(fx - (1.0 - bx)) < 1e-6 and abs(fy - by) < 1e-6
        else:
            assert abs(fx - bx) < 1e-6 and abs(fy - (1.0 - by)) < 1e-6


# ── crop-tool rotation handles ───────────────────────────────────────────


def test_rotation_drag_angle_follows_cursor_like_a_wheel():
    from pytest import approx
    from negpy.features.geometry.logic import rotation_drag_angle

    # Right-side handle dragged upward (screen y decreases): the wheel turns
    # counter-clockwise, which is positive fine rotation.
    center, press = (0.0, 0.0), (100.0, 0.0)
    assert rotation_drag_angle(0.0, center, press, (100.0, -100.0)) == approx(45.0)
    # Same magnitude downward turns clockwise (negative).
    assert rotation_drag_angle(0.0, center, press, (100.0, 100.0)) == approx(-45.0)
    # Adds to the drag-start angle.
    assert rotation_drag_angle(2.0, center, press, (100.0, -100.0)) == approx(45.0)  # clamped
    assert rotation_drag_angle(2.0, center, press, (100.0, -10.0)) == approx(2.0 + np.degrees(np.arctan2(10.0, 100.0)))


def test_rotation_drag_angle_clamps_to_limit():
    from negpy.features.geometry.logic import rotation_drag_angle
    from negpy.features.geometry.models import FINE_ROTATION_LIMIT

    center, press = (0.0, 0.0), (100.0, 0.0)
    assert rotation_drag_angle(0.0, center, press, (-10.0, -100.0)) == FINE_ROTATION_LIMIT
    assert rotation_drag_angle(0.0, center, press, (-10.0, 100.0)) == -FINE_ROTATION_LIMIT


def test_rotation_drag_angle_robust_across_atan2_seam():
    from pytest import approx
    from negpy.features.geometry.logic import rotation_drag_angle

    # Left-side handle crossing the ±180° atan2 seam: a tiny upward move must
    # produce a tiny clockwise (negative) delta, not a ±360° jump.
    center = (0.0, 0.0)
    angle = rotation_drag_angle(0.0, center, (-100.0, 1.0), (-100.0, -1.0))
    assert angle == approx(-np.degrees(np.arctan2(1.0, 100.0)) * 2.0, abs=1e-6)
    assert abs(angle) < 2.0


def test_rotation_drag_angle_sensitivity():
    from pytest import approx
    from negpy.features.geometry.logic import rotation_drag_angle

    center, press = (0.0, 0.0), (100.0, 0.0)
    full = rotation_drag_angle(0.0, center, press, (100.0, -20.0))
    fine = rotation_drag_angle(0.0, center, press, (100.0, -20.0), sensitivity=0.2)
    assert fine == approx(full * 0.2)


def test_flip_with_negated_angle_mirrors_rendered_image():
    # Pixel-level check on GeometryProcessor: toggling a horizontal flip on a
    # fine-rotated image must produce the mirror of the previous render.
    from negpy.features.geometry.logic import toggle_flip

    # Smooth asymmetric image so sub-pixel interpolation differences stay small.
    h, w = 240, 360
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = 0.2 + 0.6 * (xx / w) * (yy / h) + 0.15 * np.sin(xx / 40.0)
    img = np.repeat(base[..., None], 3, axis=2).astype(np.float32)

    geo = GeometryConfig(fine_rotation=4.0)
    ctx_a = PipelineContext(scale_factor=1.0, original_size=(h, w))
    out_a = GeometryProcessor(geo).process(img, ctx_a)

    ctx_b = PipelineContext(scale_factor=1.0, original_size=(h, w))
    out_b = GeometryProcessor(toggle_flip(geo, horizontal=True)).process(img, ctx_b)

    # Interior comparison: the rotation's border-replicate wedges differ at the edges.
    m = 40
    np.testing.assert_allclose(out_b[m:-m, m:-m], np.fliplr(out_a)[m:-m, m:-m], atol=0.01)


def _render_geometry(img: np.ndarray, geo: GeometryConfig) -> np.ndarray:
    h, w = img.shape[:2]
    return GeometryProcessor(geo).process(img, PipelineContext(scale_factor=1.0, original_size=(h, w)))


def _asymmetric_image() -> np.ndarray:
    h, w = 240, 360
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = 0.2 + 0.6 * (xx / w) * (yy / h) + 0.15 * np.sin(xx / 40.0) + 0.1 * np.cos(yy / 25.0)
    return np.repeat(base[..., None], 3, axis=2).astype(np.float32)


_KEYSTONED = [
    GeometryConfig(converge_v=6.0, converge_h=-4.0),
    GeometryConfig(converge_v=6.0, converge_h=-4.0, rotation=1, flip_horizontal=True),
    GeometryConfig(converge_v=-5.0, converge_h=3.0, rotation=3, flip_vertical=True, fine_rotation=2.0),
]


@pytest.mark.parametrize("geo", _KEYSTONED)
@pytest.mark.parametrize("direction", [1, -1, 2])
def test_turning_a_keystoned_frame_turns_the_rendered_image(geo, direction):
    img = _asymmetric_image()
    before = _render_geometry(img, geo)
    turned = geo
    for _ in range(abs(direction)):
        turned, _rect = rotate_geometry_and_analysis(turned, None, 1 if direction > 0 else -1)
    after = _render_geometry(img, turned)

    # Interior only: the border-replicate wedges differ at the edges.
    m = 40
    np.testing.assert_allclose(after[m:-m, m:-m], np.rot90(before, k=direction)[m:-m, m:-m], atol=0.01)


@pytest.mark.parametrize("geo", _KEYSTONED)
@pytest.mark.parametrize("horizontal", [True, False])
def test_flipping_a_keystoned_frame_mirrors_the_rendered_image(geo, horizontal):
    img = _asymmetric_image()
    before = _render_geometry(img, geo)
    after = _render_geometry(img, toggle_flip(geo, horizontal))

    m = 40
    mirrored = np.fliplr(before) if horizontal else np.flipud(before)
    np.testing.assert_allclose(after[m:-m, m:-m], mirrored[m:-m, m:-m], atol=0.01)


def test_turns_and_flips_leave_no_keystone_as_positive_zero():
    import math

    geo = GeometryConfig()
    for turned in (rotate_geometry_and_analysis(geo, None, 1)[0], toggle_flip(geo, True), toggle_flip(geo, False)):
        assert math.copysign(1.0, turned.converge_v) == 1.0
        assert math.copysign(1.0, turned.converge_h) == 1.0


def test_crop_ratio_choices_has_no_reciprocal_duplicates():
    # The crop tool auto-orients a ratio to match the current drag (see
    # overlay._oriented_target_ratio / geometry.logic._resolve_ratio_dims), so the
    # picker must never offer both a shape and its reciprocal (e.g. "3:2" and "2:3")
    # — that would just be the same crop twice.
    seen: set[float] = set()
    for ratio in CROP_RATIO_CHOICES:
        if ratio in (AspectRatio.FREE,):
            continue
        w_r, h_r = map(float, ratio.value.split(":"))
        shape = round(min(w_r / h_r, h_r / w_r), 6)  # orientation-independent
        assert shape not in seen, f"{ratio.value!r} duplicates a shape already in CROP_RATIO_CHOICES"
        seen.add(shape)


def test_crop_ratio_choices_covers_common_print_and_screen_sizes():
    values = {r.value for r in CROP_RATIO_CHOICES}
    for expected in ("7:5", "16:9", "16:10", "8.5:11", "1:1.4142"):
        assert expected in values


def test_canonical_crop_ratio_maps_portrait_forms_to_the_picker_entry():
    choice_values = {r.value for r in CROP_RATIO_CHOICES}
    for hidden, canonical in (
        ("2:3", "3:2"),
        ("3:4", "4:3"),
        ("4:5", "5:4"),
        ("7:6", "6:7"),
        ("5:7", "7:5"),
        ("24:65", "65:24"),
        ("9:16", "16:9"),
        ("10:16", "16:10"),
        ("11:8.5", "8.5:11"),
        ("1.4142:1", "1:1.4142"),
    ):
        assert canonical_crop_ratio(hidden) == canonical
        assert canonical in choice_values


def test_canonical_crop_ratio_passes_through_unrecognized_values():
    assert canonical_crop_ratio("Free") == "Free"
    assert canonical_crop_ratio("3:2") == "3:2"


def _film_box(top=8, bottom=8, left=12, right=12, shape=(400, 600), border=0.95, image=0.35):
    box = np.full(shape, image, dtype=np.float32)
    box[:top, :] = border
    box[shape[0] - bottom :, :] = border
    box[:, :left] = border
    box[:, shape[1] - right :] = border
    return box


def test_measure_film_border_recovers_known_per_side_widths():
    box = _film_box(top=8, bottom=20, left=12, right=30)

    measured = measure_film_border(box, (0, 400, 0, 600))

    assert measured["top"] == pytest.approx(8 / 400)
    assert measured["bottom"] == pytest.approx(20 / 400)
    assert measured["left"] == pytest.approx(12 / 600)
    assert measured["right"] == pytest.approx(30 / 600)


def test_measure_film_border_reports_nan_when_bright_content_reaches_the_edge():
    # The rebate is real on top but the lower third is a uniform bright sky running to
    # the frame edge -- indistinguishable from film base within one frame, so the side
    # must abstain rather than report a plausible-looking number.
    box = _film_box(top=8, bottom=0, left=0, right=0)
    box[260:, :] = 0.70

    measured = measure_film_border(box, (0, 400, 0, 600))

    assert measured["top"] == pytest.approx(8 / 400)
    assert np.isnan(measured["bottom"])


def test_measure_film_border_reports_zero_for_a_full_bleed_edge():
    box = _film_box(top=8, bottom=0, left=0, right=0)

    measured = measure_film_border(box, (0, 400, 0, 600))

    assert measured["bottom"] == 0.0
    assert measured["left"] == 0.0
    assert measured["right"] == 0.0


def test_measure_film_border_survives_a_bed_sliver_at_the_box_edge():
    # Real film boxes rarely start exactly on the rebate: a few px of darker bed ramp up
    # into it first. Walking from index 0 crosses the threshold immediately and calls a
    # bordered side full-bleed, so the walk has to start at the brightest sample.
    box = _film_box(top=20, bottom=20, left=20, right=20)
    ramp = np.linspace(0.2, 0.95, 6, dtype=np.float32)
    box[:6, :] = ramp[:, None]
    box[:, :6] = np.minimum(box[:, :6], ramp[None, :])

    measured = measure_film_border(box, (0, 400, 0, 600))

    assert measured["top"] == pytest.approx(20 / 400)
    assert measured["left"] == pytest.approx(20 / 600)


def test_measured_border_route_insets_a_box_the_tier_path_cannot_read():
    # A 4% strip of this box is 16px, so the tier path's probe straddles the 8px rebate
    # and the picture, and abstains. That is the case that left the rebate on.
    roi, row_occ, col_occ = _refine_roi_to_image(_film_box(), (0, 400, 0, 600))

    assert roi == (8, 392, 12, 588)
    assert row_occ is None and col_occ is None


def test_measured_border_needs_an_opposite_pair():
    # One bright side alone is usually a sunlit wall, not film base.
    lone = _film_box(top=8, bottom=0, left=0, right=0)

    assert _roi_from_measured_border(lone, (0, 400, 0, 600)) is None


def test_measured_border_abstaining_side_inherits_its_opposite():
    box = _film_box(top=8, bottom=8, left=0, right=0)
    box[260:, :] = 0.70  # bright sky to the bottom edge: that side abstains

    roi = _roi_from_measured_border(box, (0, 400, 0, 600))

    assert roi == (8, 392, 0, 600)


def test_measured_border_caps_a_side_against_its_opposite():
    # A long walk on one side cannot cut deeper than twice its opposite, same film gate.
    box = _film_box(top=20, bottom=4, left=12, right=12)

    roi = _roi_from_measured_border(box, (0, 400, 0, 600))

    assert roi[0] == 8  # capped at 2 x 4px, not the measured 20px
    assert roi[1] == 396


def _camera_scan_box(mask=4, base=3, shape=(400, 600), image=0.35, sides=BORDER_SIDES):
    """A camera scan filling the sensor: opaque holder mask, then a clear film-base
    sliver, then the picture. Both tiers are a few pixels wide, which is what the
    4%-wide ring in measure_film_border cannot resolve."""
    box = np.full(shape, image, dtype=np.float32)
    strip = np.concatenate(
        [
            np.zeros(mask, np.float32),
            np.linspace(0.02, 1.0, 3, dtype=np.float32),  # the mid-gray ramp between tiers
            np.full(base, 1.0, np.float32),
        ]
    )
    k = strip.size
    if "top" in sides:
        box[:k, :] = strip[:, None]
    if "bottom" in sides:
        box[-k:, :] = strip[::-1, None]
    if "left" in sides:
        box[:, :k] = strip[None, :]
    if "right" in sides:
        box[:, -k:] = strip[None, ::-1]
    return box


def test_edge_walk_removes_both_the_holder_mask_and_the_film_base():
    # 4px mask + 3px ramp + 3px base = 10px per side, none of which is picture.
    measured = measure_film_edges(_camera_scan_box(), (0, 400, 0, 600))

    assert measured["top"] == pytest.approx(10 / 400)
    assert measured["bottom"] == pytest.approx(10 / 400)
    assert measured["left"] == pytest.approx(10 / 600)
    assert measured["right"] == pytest.approx(10 / 600)


def test_edge_walk_trims_only_the_sides_that_carry_a_border():
    # A frame sitting off-centre in the holder shows a border on some sides and none on
    # others, so sides are independent -- requiring an opposite pair would leave it on.
    box = _camera_scan_box(sides=("top", "left"))

    measured = measure_film_edges(box, (0, 400, 0, 600))

    assert measured["top"] == pytest.approx(10 / 400)
    assert measured["left"] == pytest.approx(10 / 600)
    assert measured["bottom"] == 0.0
    assert measured["right"] == 0.0


def test_edge_walk_keeps_a_bright_picture_edge():
    # Thin negative: the picture runs to the frame edge at 0.88, well above the picture
    # elsewhere but below bed. Trimming it costs real frame, so nothing may move.
    box = np.full((400, 600), 0.35, dtype=np.float32)
    box[:, :60] = 0.88

    measured = measure_film_edges(box, (0, 400, 0, 600))

    assert measured["left"] == 0.0


def test_edge_walk_abstains_on_a_border_covering_a_minority_of_its_side():
    # A tilted frame can put base into one corner only. Cutting the whole side back to
    # clear a wedge costs picture along the rest of it, so the side abstains and the
    # wedge survives -- deskewing first (the batch path) is what actually fixes this.
    box = np.full((400, 600), 0.35, dtype=np.float32)
    box[:80, :6] = 1.0

    measured = measure_film_edges(box, (0, 400, 0, 600))

    assert measured["left"] == 0.0


def test_edge_walk_is_capped_when_picture_runs_to_the_edge():
    # Nothing distinguishes a frame that is bright to its own edge, so the cap is what
    # bounds the loss: 3% of the side, never the 50% a runaway walk would take. The deeper
    # walk cannot rescue it either -- reaching its whole allowance is itself the proof
    # that no boundary was found inside it.
    box = np.full((400, 600), 1.0, dtype=np.float32)
    box[:, 300:] = 0.35

    measured = measure_film_edges(box, (0, 400, 0, 600))

    assert measured["left"] == pytest.approx(0.03)


def test_edge_walk_finds_a_rebate_below_bed_level():
    # A thin negative puts its own highlights at the normalization anchor, leaving the
    # rebate underneath it. No absolute level finds this; the picture on the same line does.
    box = np.full((400, 600), 0.30, dtype=np.float32)
    box[:10, :] = 0.72  # rebate: above the picture, nowhere near bed

    measured = measure_film_edges(box, (0, 400, 0, 600))

    assert measured["top"] == pytest.approx(10 / 400)
    assert measured["bottom"] == 0.0


def test_edge_walk_reaches_a_rebate_sitting_behind_the_holder_mask():
    # A misaligned holder puts a wide opaque mask outside the rebate, so the bright band
    # is not adjacent to the frame edge. Reading it as a run from the edge finds a dark
    # pixel at index 0 and reports nothing, leaving half the border in the frame.
    box = np.full((400, 600), 0.12, dtype=np.float32)
    box[:, :16] = np.concatenate(
        [
            np.full(6, 0.02, dtype=np.float32),  # holder mask
            np.linspace(0.10, 0.80, 4, dtype=np.float32),  # its soft edge
            np.full(6, 0.90, dtype=np.float32),  # rebate: below bed, above the picture
        ]
    )[None, :]

    assert measure_film_edges(box, (0, 400, 0, 600))["left"] == pytest.approx(16 / 600)


def test_edge_walk_clears_a_film_base_stacked_inside_a_holder_mask():
    # Two firm tiers: mask outside, clear base inside. Their boundary is the stronger step
    # of the two -- near-black against clear base beats clear base against picture -- so a
    # gradient asked to pick one picks that, and the base stays in the frame as a bright
    # sliver. Firm evidence proves itself, so the walk trusts how far it reaches.
    box = np.full((400, 600), 0.36, dtype=np.float32)
    box[:, :16] = np.concatenate(
        [
            np.full(3, 0.02, dtype=np.float32),  # holder mask
            np.linspace(0.08, 0.90, 5, dtype=np.float32),  # its soft edge
            np.full(8, 0.98, dtype=np.float32),  # film base, well above bed level
        ]
    )[None, :]

    assert measure_film_edges(box, (0, 400, 0, 600))["left"] == pytest.approx(16 / 600)


def test_edge_walk_finds_a_holder_edge_darker_than_the_picture():
    # A holder edge shades along the side -- near-black at one end, mid-grey at the other
    # -- so the absolute mask cut catches only the dark end and abstains on the rest of a
    # border that runs the full side. Read against the picture on the line, it is whole.
    box = np.full((400, 600), 0.62, dtype=np.float32)
    strip = np.linspace(0.02, 0.22, 400, dtype=np.float32)  # dark at the top, grey at the bottom
    box[:, :18] = strip[:, None]

    assert measure_film_edges(box, (0, 400, 0, 600))["left"] == pytest.approx(18 / 600)


def test_edge_walk_takes_the_border_edge_from_the_gradient_not_the_level():
    # With a bright picture on the line, "darker than the reference" stays true well into
    # the picture's own shadows, so the run overshoots and ends mid-ramp. The boundary is
    # the step, and the cut has to land on it rather than where the level test gave out.
    box = np.full((400, 600), 0.30, dtype=np.float32)
    box[:, 12:] = np.linspace(0.30, 0.95, 588, dtype=np.float32)[None, :]  # picture ramps up
    box[:, :12] = 0.04  # the border

    assert measure_film_edges(box, (0, 400, 0, 600))["left"] == pytest.approx(12 / 600)


def test_edge_walk_keeps_a_bright_subject_that_tapers_into_the_picture():
    # The counter-case to the one above, and the reason the run must end in a step: a
    # large bright subject at the frame edge is also above the picture beside it, but it
    # shades off rather than stopping. Reading it as rebate carves the frame away.
    box = np.full((400, 600), 0.30, dtype=np.float32)
    box[:, :80] = np.linspace(0.88, 0.30, 80, dtype=np.float32)[None, :]

    assert measure_film_edges(box, (0, 400, 0, 600))["left"] == 0.0


def test_edge_walk_reaches_a_border_thicker_than_the_trusted_cap():
    # A holder leaving a wide margin, a sprocket rail or the neighbouring frame all run
    # several times _EDGE_TRIM_CAP. Stopping at the cap leaves a band the eye reads as an
    # uncropped edge, so a border that proves itself may go to _EDGE_DEEP_CAP.
    box = np.full((400, 600), 0.30, dtype=np.float32)
    box[:, :52] = 0.62  # 8.7% of the side: nearly three times the trusted cap

    assert measure_film_edges(box, (0, 400, 0, 600))["left"] == pytest.approx(52 / 600)


def test_edge_walk_refuses_a_deep_reading_whose_edge_is_not_straight():
    # Past the trusted cap a wrong answer costs real picture, so the deeper reading has to
    # look like a film edge: a cut line. Subject content passing the level tests resolves
    # to a boundary that follows the subject instead, and is refused.
    box = np.full((400, 600), 0.30, dtype=np.float32)
    edge = 20 + (28 * np.sin(np.arange(400) / 9.0)).astype(int)  # ragged, not a cut line
    for row, depth in enumerate(edge):
        box[row, : max(1, depth)] = 0.62

    assert measure_film_edges(box, (0, 400, 0, 600))["left"] <= 0.03


def test_edge_walk_refuses_a_deep_reading_whose_outer_pixels_are_not_one_material():
    # Mask, bed and film base each hold their level along the whole side. A picture
    # running to the frame edge does not, and that is what separates the two once the
    # walk is allowed to reach a depth worth real picture.
    box = np.full((400, 600), 0.30, dtype=np.float32)
    box[:, :52] = (0.30 + 0.32 * np.sin(np.arange(400) / 11.0))[:, None]

    assert measure_film_edges(box, (0, 400, 0, 600))["left"] <= 0.03


def test_edge_walk_route_insets_a_camera_scan_the_other_routes_cannot_read():
    roi, row_occ, col_occ = _refine_roi_to_image(_camera_scan_box(), (0, 400, 0, 600))

    assert roi == (10, 390, 10, 590)
    assert row_occ is None and col_occ is None


def test_edge_walk_reads_a_wide_scanner_rebate_the_same_as_the_ring():
    # A rebate below bed level is found by the relative test rather than the absolute
    # one, so the walk now covers the scanner case too. The two must agree: whichever
    # route _refine_roi_to_image happens to take, the frame lands in the same place.
    box = _film_box()

    assert measure_film_edges(box, (0, 400, 0, 600)) == pytest.approx(measure_film_border(box, (0, 400, 0, 600)))
    assert _refine_roi_to_image(box, (0, 400, 0, 600))[0] == (8, 392, 12, 588)


def test_film_surround_must_be_near_clipping_to_read_as_bed():
    from negpy_core import film_surround_is_plausible as _film_surround_is_plausible

    # A blown region on a thin negative clears the brightness bar but not the histogram
    # top, where the light bed sits. Accepting it cropped a frame to a third of itself.
    lum = np.full((400, 600), 0.90, dtype=np.float32)
    lum[120:300, 200:420] = 0.45

    assert not _film_surround_is_plausible(lum, (120, 300, 200, 420))

    lum[:, :] = np.where(lum > 0.5, 1.0, lum)  # the same box, now sitting on real bed
    assert _film_surround_is_plausible(lum, (120, 300, 200, 420))


def test_a_dark_picture_in_an_opaque_surround_reads_as_held():
    from negpy_core import film_surround_is_plausible as _film_surround_is_plausible

    # A holder mask and a slide's film base read near black on a linear scan, so a dark dune scene
    # inside them sits less than 0.15 above them and is still held.
    lum = np.full((400, 600), 0.004, dtype=np.float32)
    lum[12:388, 18:582] = 0.14

    assert _film_surround_is_plausible(lum, (12, 388, 18, 582))

    lum[lum < 0.1] = 0.05  # a dim surround, not an opaque one
    assert not _film_surround_is_plausible(lum, (12, 388, 18, 582))


def test_a_film_box_must_cover_a_quarter_of_the_frame():
    from negpy_core import film_box_covers_enough as _film_box_covers_enough

    # A positive whose bed clips to white leaves a dark subject satisfying every other
    # check on its own geometry. Film fills most of a scan, so a box this small is not it.
    lum = np.zeros((400, 600), dtype=np.float32)

    assert not _film_box_covers_enough(lum, (120, 300, 250, 350))
    assert _film_box_covers_enough(lum, (20, 380, 30, 570))


def test_a_small_high_scoring_box_is_rejected_by_the_detector():
    # A dark bar on a clipped surround: plausible bed, plausible geometry, far too small.
    lum = np.full((400, 600), 1.0, dtype=np.float32)
    lum[140:280, 270:340] = 0.1
    image = np.repeat(lum[:, :, None], 3, axis=2)

    detection = detect_film_bounds_with_confidence(image)

    assert detection.roi is None


def test_rebate_trim_scales_the_inset_between_film_edge_and_image_edge():
    film_roi, refined = (0, 400, 0, 600), (8, 392, 12, 588)

    assert scale_roi_inset(film_roi, refined, 0.0) == film_roi
    assert scale_roi_inset(film_roi, refined, 1.0) == refined
    assert scale_roi_inset(film_roi, refined, 1.5) == (12, 388, 18, 582)


def test_rebate_trim_is_inert_when_nothing_was_refined_away():
    # Film mode and unrefined detections hand back the film box, so every inset is zero.
    film_roi = (0, 400, 0, 600)

    assert scale_roi_inset(film_roi, film_roi, 0.0) == film_roi
    assert scale_roi_inset(film_roi, film_roi, 1.5) == film_roi


def test_rebate_trim_keeps_the_roi_rather_than_collapsing_it():
    assert scale_roi_inset((0, 400, 0, 600), (150, 250, 12, 588), 3.0) == (150, 250, 12, 588)


def test_an_inset_wider_than_the_crop_never_inverts_the_roi():
    from negpy.features.geometry.logic import apply_margin_to_roi

    y1, y2, x1, x2 = apply_margin_to_roi((100, 140, 200, 260), 1000, 1000, 100.0)
    assert y2 > y1 and x2 > x1


def test_a_small_crop_with_a_large_crop_offset_renders():
    from dataclasses import replace

    from negpy.domain.models import WorkspaceConfig
    from negpy.services.rendering.engine import DarkroomEngine

    cfg = WorkspaceConfig()
    cfg = replace(cfg, geometry=replace(cfg.geometry, crop_rect=(0.4, 0.4, 0.5, 0.5), autocrop_offset=100))
    img = np.random.default_rng(0).uniform(0.1, 0.9, (400, 600, 3)).astype(np.float32)

    out = np.asarray(DarkroomEngine().process(img, cfg, "small-crop"))

    assert out.size > 0 and np.isfinite(out).all()


def test_off_frame_mask_vertices_keep_their_place():
    from negpy.features.geometry.logic import map_coords_to_geometry

    assert map_coords_to_geometry(-0.2, 1.3, (100, 200)) == pytest.approx((-0.2, 1.3), abs=1e-6)


def test_film_edges_on_a_box_too_small_for_a_border_walk_are_zero():
    # A 16-px box rounds its trim cap to zero lines; the walk must abstain, not raise.
    from negpy.features.geometry.logic import measure_film_edges

    lum = np.random.default_rng(0).random((16, 16)).astype(np.float32)
    assert measure_film_edges(lum, (0, 16, 0, 16)) == {"top": 0.0, "bottom": 0.0, "left": 0.0, "right": 0.0}


def test_resolved_autocrop_and_meter_keys_advance_across_quarter_turns_and_flips():
    from dataclasses import replace

    from negpy.domain.models import WorkspaceConfig
    from negpy.features.geometry.logic import (
        autocrop_detection_key,
        meter_detection_key,
        mirror_normalized_rect,
        move_meter_rect_and_key,
        rotate_geometry_and_analysis,
        rotate_normalized_rect,
        toggle_flip,
    )
    from negpy.services.rendering.image_processor import _resolve_armed_autocrop, _resolve_meter_rect

    img = np.ones((400, 600, 3), dtype=np.float32)
    img[40:360, 60:540] = 0.08

    geo0 = GeometryConfig(crop_from_auto=True, crop_rect=(0.1, 0.2, 0.85, 0.9), autocrop_ratio="3:2")
    geo0 = replace(geo0, crop_detect_key=autocrop_detection_key(geo0))
    for direction in (-1, 1, 2):
        turned, _ = rotate_geometry_and_analysis(geo0, None, direction)
        assert turned.crop_detect_key == autocrop_detection_key(turned)
        cfg, redetected = _resolve_armed_autocrop(img, replace(WorkspaceConfig(), geometry=turned))
        assert redetected is None and cfg.geometry == turned

    for horizontal in (True, False):
        mirrored = toggle_flip(geo0, horizontal)
        assert mirrored.crop_detect_key == autocrop_detection_key(mirrored)
        cfg, redetected = _resolve_armed_autocrop(img, replace(WorkspaceConfig(), geometry=mirrored))
        assert redetected is None and cfg.geometry == mirrored

    # Armed-but-unresolved or stale keys remain stale so detection still runs.
    stale = replace(geo0, crop_detect_key="stale")
    turned_stale, _ = rotate_geometry_and_analysis(stale, None, -1)
    assert turned_stale.crop_detect_key == "stale"

    # Resolved meter_rect + meter_key advance without re-running resolve_meter_rect or dropping local bounds.
    uncropped = GeometryConfig(crop_from_auto=False)
    m_key0 = meter_detection_key(uncropped, img.shape)
    proc0 = replace(
        WorkspaceConfig().process,
        meter_rect=(0.1, 0.15, 0.9, 0.85),
        meter_key=m_key0,
        local_floors=(-2.0, -2.0, -2.0),
        local_ceils=(-0.5, -0.5, -0.5),
    )
    turned_uncropped, _ = rotate_geometry_and_analysis(uncropped, None, -1)
    m_rect1, m_key1 = move_meter_rect_and_key(
        proc0.meter_rect, proc0.meter_key, uncropped, turned_uncropped, lambda r: rotate_normalized_rect(r, -1)
    )
    cfg_m = replace(WorkspaceConfig(), geometry=turned_uncropped, process=replace(proc0, meter_rect=m_rect1, meter_key=m_key1))
    resolved_m, box = _resolve_meter_rect(img, cfg_m)
    assert box is None and resolved_m is cfg_m
    assert resolved_m.process.is_local_initialized

    mirrored_uncropped = toggle_flip(uncropped, True)
    m_rect_f, m_key_f = move_meter_rect_and_key(
        proc0.meter_rect, proc0.meter_key, uncropped, mirrored_uncropped, lambda r: mirror_normalized_rect(r, True)
    )
    cfg_mf = replace(WorkspaceConfig(), geometry=mirrored_uncropped, process=replace(proc0, meter_rect=m_rect_f, meter_key=m_key_f))
    resolved_mf, box_f = _resolve_meter_rect(img, cfg_mf)
    assert box_f is None and resolved_mf is cfg_mf


def _strip(frames, base, shape=(600, 900), picture=(0.08, 0.3), bed=None, seed=0):
    """A strip along x: pictures at the (x1, x2) spans in `frames`, film base at level `base`
    between them. `bed` adds bare light of that level in the left 5%."""
    h, w = shape
    rng = np.random.default_rng(seed)
    lum = np.full((h, w), base, np.float32)
    for x1, x2 in frames:
        lum[:, x1:x2] = rng.uniform(*picture, (h, x2 - x1)).astype(np.float32)
    lum += rng.normal(0, 0.004, (h, w)).astype(np.float32)
    if bed is not None:
        lum[:, : w // 20] = bed
    return np.clip(lum, 0, None)


def test_main_frame_keeps_the_picture_between_two_partial_neighbors():
    # A 645 frame in a 3:2 scan: part of the frame before, the frame, part of the frame after.
    lum = _strip([(0, 180), (230, 670), (720, 900)], base=0.7)
    assert _main_frame(lum, (0, 600, 0, 900)) == (0, 600, 230, 670)


def test_main_frame_splits_along_either_axis():
    lum = _strip([(0, 180), (230, 670), (720, 900)], base=0.7)
    assert _main_frame(np.ascontiguousarray(lum.T), (0, 900, 0, 600)) == (230, 670, 0, 600)


def test_main_frame_reads_a_slide_strip_by_its_black_gaps():
    lum = _strip([(0, 180), (230, 670), (720, 900)], base=0.0, picture=(0.1, 0.9))
    lum[:, 180:230] = lum[:, 670:720] = 0.002
    assert _main_frame(lum, (0, 600, 0, 900)) == (0, 600, 230, 670)


def test_main_frame_keeps_a_deep_shadow_band_of_a_slide():
    # Picture shadow is dark, but lighter than the unexposed film between frames.
    lum = _strip([(0, 900)], base=0.0, picture=(0.1, 0.9))
    lum[:, 300:360] = 0.012
    assert _main_frame(lum, (0, 600, 0, 900)) == (0, 600, 0, 900)


@pytest.mark.parametrize("rebate_trim", [0.5, 1.0, 1.5])
def test_rebate_trim_does_not_scale_the_main_frame_cut(rebate_trim):
    lum = _strip([(0, 180), (230, 670), (720, 900)], base=0.7)
    img = np.repeat(lum[..., None], 3, axis=2)
    _, _, x1, x2 = get_autocrop_coords(img, target_ratio_str=AspectRatio.FREE, rebate_trim=rebate_trim)
    assert x1 >= 225 and x2 <= 675 and x2 - x1 > 380


def test_main_frame_finds_a_gap_that_a_holder_band_hides():
    # The band makes every column uneven, so the gaps show only inside the rows the row pass keeps.
    lum = _strip([(0, 200), (230, 670), (700, 900)], base=0.7)
    lum[:90] = 0.14
    lum[90:110] = 0.7
    assert _main_frame(lum, (0, 600, 0, 900)) == (110, 600, 230, 670)


def test_main_frame_trims_the_sliver_of_a_neighbor_on_a_strip():
    lum = _strip([(0, 200), (230, 670), (700, 712)], base=0.7)
    assert _main_frame(lum, (0, 600, 0, 900)) == (0, 600, 230, 670)


def test_a_main_frame_cut_into_a_dark_scene_edge_grows_back_to_the_ratio():
    from negpy.features.geometry.logic import _grow_back_to_ratio

    roi = (0, 600, 0, 1200)
    # A clear band at the picture's left went with the gap: the larger cut grows back first.
    assert _grow_back_to_ratio((0, 600, 300, 1050), roi, "3:2") == (0, 600, 150, 1050)
    assert _grow_back_to_ratio((0, 600, 140, 1050), roi, "3:2") == (0, 600, 140, 1050)
    assert _grow_back_to_ratio((0, 600, 300, 1050), roi, AspectRatio.FREE) == (0, 600, 300, 1050)


def test_main_frame_drops_bare_light_beside_the_strip():
    lum = _strip([(120, 560), (610, 900)], base=0.7, bed=1.0)
    assert _main_frame(lum, (0, 600, 0, 900)) == (0, 600, 120, 560)


def test_main_frame_prefers_the_centered_picture_of_two_alike():
    lum = _strip([(0, 300), (340, 640), (680, 900)], base=0.7)
    assert _main_frame(lum, (0, 600, 0, 900)) == (0, 600, 340, 640)


def test_main_frame_keeps_both_frames_of_a_pair_alike():
    # A half-frame pair or a stereo pair: neither picture is the main one.
    roi = (0, 600, 0, 900)
    assert _main_frame(_strip([(10, 435), (465, 890)], base=0.7), roi) == roi


def test_main_frame_leaves_a_single_frame_alone():
    roi = (0, 600, 0, 900)
    assert _main_frame(_strip([(0, 900)], base=0.7), roi) == roi
    # Rebate on both sides and no second picture: only a caller that asks for the ends loses it.
    lum = _strip([(40, 860)], base=0.7)
    assert _main_frame(lum, roi) == roi
    assert _main_frame(lum, roi, ends=True) == (0, 600, 40, 860)
    # A blank band wider than rebate is a bright or dark scene edge.
    assert _main_frame(_strip([(60, 840)], base=0.7), roi, ends=True) == roi


def test_main_frame_keeps_the_picture_past_a_bright_band():
    # A pale curb across a negative reads like a gap. The piece past it ends at its own border.
    lum = _strip([(0, 900)], base=0.7)
    lum[380:420] = lum[560:] = 0.7
    assert _main_frame(lum, (0, 600, 0, 900)) == (0, 600, 0, 900)
    assert _main_frame(lum, (0, 560, 0, 900)) == (0, 560, 0, 900)


def test_main_frame_is_not_split_by_the_perforations_of_a_slide():
    # The band above a slide's perforations is black, and so is most of each perforation line.
    lum = _strip([(0, 900)], base=0.0, picture=(0.1, 0.9))
    lum[540:] = 0.002
    lum[570:] = np.where(np.arange(900) % 100 < 30, 0.9, 0.002)
    assert _main_frame(lum, (0, 600, 0, 900)) == (0, 600, 0, 900)


def test_main_frame_drops_the_perforations_of_a_negative():
    lum = _strip([(0, 900)], base=0.7)
    lum[480:] = 0.7
    lum[510:560] = np.where(np.arange(900) % 100 < 30, 0.05, 0.7)
    assert _main_frame(lum, (0, 600, 0, 900)) == (0, 480, 0, 900)


def test_main_frame_finds_the_gap_beside_a_thin_frame():
    # The base is under 0.2 decades above a thin picture, and is still the brightest flat line.
    lum = _strip([(0, 200), (230, 670), (700, 900)], base=0.28, picture=(0.14, 0.22))
    assert _main_frame(lum, (0, 600, 0, 900)) == (0, 600, 230, 670)


def test_main_frame_keeps_a_flat_bright_band_at_the_picture_edge():
    # Open shadow in a negative reads like film base. With no picture past it, it is not a gap.
    lum = _strip([(0, 900)], base=0.7)
    lum[:120] = 0.7
    roi = (0, 600, 0, 900)
    assert _main_frame(lum, roi) == roi


def test_main_frame_ignores_a_gap_wider_than_a_frame_gap():
    lum = _strip([(0, 300), (500, 900)], base=0.7)
    roi = (0, 600, 0, 900)
    assert _main_frame(lum, roi) == roi


@pytest.mark.parametrize("mode, splits", [(AutocropMode.IMAGE, True), (AutocropMode.FILM, False)])
def test_autocrop_keeps_the_main_picture_of_a_strip_in_image_mode_only(mode, splits):
    lum = _strip([(0, 180), (230, 670), (720, 900)], base=0.7)
    img = np.repeat(lum[..., None], 3, axis=2)
    y1, y2, x1, x2 = get_autocrop_coords(img, target_ratio_str=AspectRatio.FREE, mode=mode)
    assert (x1 >= 225 and x2 <= 675 and x2 - x1 > 380) == splits


def _holder_scan() -> np.ndarray:
    """Picture at 0.15 inside a rebate at 0.47, as a scan anchored on bare light reads them."""
    lum = np.full((1000, 1500), 0.47, np.float32)
    lum[40:960, 60:1440] = 0.15
    return lum


def test_holder_band_trims_a_dim_mask_that_ends_at_the_rebate():
    lum = _holder_scan()
    lum[:, :20] = 0.04
    assert _trim_holder_band(lum, (0, 1000, 0, 1500)) == (0, 1000, 20, 1500)


def test_holder_band_trims_a_perforation_row_that_ends_at_the_rebate():
    lum = _holder_scan()
    for x in range(0, 1500, 60):
        lum[980:, x : x + 25] = 1.0
    assert _trim_holder_band(lum, (0, 1000, 0, 1500)) == (0, 980, 0, 1500)


def test_holder_band_keeps_dense_picture_that_reaches_the_edge():
    lum = np.full((1000, 1500), 0.15, np.float32)
    lum[:, :20] = 0.04
    assert _trim_holder_band(lum, (0, 1000, 0, 1500)) == (0, 1000, 0, 1500)


def test_holder_band_keeps_a_band_that_passes_the_cap():
    lum = _holder_scan()
    lum[:, :50] = 0.04
    assert _trim_holder_band(lum, (0, 1000, 0, 1500)) == (0, 1000, 0, 1500)
