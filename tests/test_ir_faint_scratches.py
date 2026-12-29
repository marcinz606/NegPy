"""Crops from synthetic 4000 dpi scans. All values are linear transmittances."""

import tracemalloc
from time import perf_counter

import cv2
import numpy as np
import pytest

from negpy.domain.models import WorkspaceConfig
from negpy.features.retouch.ir_scratch import faint_scratch_mask
from negpy.features.retouch.logic import (
    apply_hair_inpaint,
    apply_ir_attenuation,
    apply_score_repair,
    downsample_ir,
    ir_attenuation_onset,
    ir_defect_score,
    ir_detect_cutoff,
    ir_detect_target,
    ir_ratio,
    ir_ratio_and_gain,
    ir_repair_masks,
    ir_repair_score,
    preview_planes,
    route_wide_defects,
)
from negpy.features.retouch.models import RetouchConfig
from negpy.kernel.image.logic import uint16_to_float32
from negpy.services.export.linear_output import _apply_ice
from negpy.services.rendering.image_processor import ImageProcessor
from negpy.services.rendering.preview_manager import _preview_dims

_ONSET = ir_attenuation_onset(0.66)


def _scene(slide: bool, seed: int = 1879):
    rng = np.random.default_rng(seed)
    rows, cols = np.indices((384, 576))
    tone = 0.41 + 0.00024 * cols + 0.00011 * rows
    pane = (cols > 230) & (cols < 435) & (rows < 103)
    wire = (abs(rows - 42 - 0.17 * cols) < 0.95) & (cols < 212)
    tone[pane] += 0.23
    tone[wire] -= 0.28
    tone[25:105, 450:550] += (0.09 * np.sin(1.6 * cols) * np.cos(0.35 * rows))[25:105, 450:550]
    tint = (0.94, 1.0, 0.86) if slide else (1.0, 0.62, 0.38)
    rgb = (tone if slide else 1 - tone)[..., None] * tint
    rgb *= 1 + rng.normal(0, 0.012, rgb.shape)
    ratio = 1 + rng.normal(0, 0.03, tone.shape)
    ratio[pane] *= 0.94
    rebate = (cols < 12) | (cols >= 564) | (rows < 12) | (rows >= 372)
    rgb[rebate] = 0.015
    ratio[rebate] = 0.02
    detail = (cols < 18) | (cols >= 558) | (rows < 18) | (rows >= 366) | ((rows < 110) & (cols < 442))
    return rgb.astype(np.float32), ratio.astype(np.float32), detail


def _plate(slide: bool, seed: int = 1879):
    clean, ratio, detail = _scene(slide, seed)
    rgb = clean.copy()
    rows, cols = np.indices(ratio.shape)
    hair = (abs(cols - 491 - 26 * np.sin(rows / 38)) < 3) & (rows > 135) & (rows < 342)
    moderate = (abs(rows - 276 + 0.12 * cols) < 1.5) & (cols > 52) & (cols < 376)
    long = (rows == np.rint(133 + 0.18 * cols)) & (cols > 45) & (cols < 422)
    weak = long & (cols > 190) & (cols < 222)
    short = (abs(cols - 251 - 0.012 * (rows - 320) ** 2) < 1) & (rows > 287) & (rows < 350)
    for mark, ir_drop, visible_drop in ((hair, 0.45, 0.6), (moderate, 0.22, 0.27), (long, 0.04, 0.12), (short, 0.04, 0.12)):
        ratio[mark] *= 1 - ir_drop
        rgb[mark] *= 1 - visible_drop
    ratio[weak] *= 0.98 / 0.96
    masks = dict(hair=hair, moderate=moderate, long=long, weak=weak, short=short, detail=detail)
    return clean, rgb, ratio, masks


@pytest.mark.parametrize("slide", [False, True])
@pytest.mark.parametrize("seed", [1879, 4000, 713])
def test_clean_film_preserves_wires_steps_and_rebates(slide, seed):
    rgb, ratio, detail = _scene(slide, seed)
    extra = faint_scratch_mask(ratio, rgb, _ONSET)
    assert not extra[detail].any()
    assert extra.mean() < 0.001


@pytest.mark.parametrize("drop", [0.06, 0.45])
def test_crossing_lines_need_a_common_direction(drop):
    rgb = np.full((128, 128, 3), 0.5, np.float32)
    ratio = np.ones((128, 128), np.float32)
    rgb[63:65] *= 0.7
    ratio[:, 60:68] *= 1 - drop
    assert not faint_scratch_mask(ratio, rgb, _ONSET).any()


def _wire_image(scene: np.ndarray, slide: bool):
    tint = (0.94, 1.0, 0.86) if slide else (1.0, 0.62, 0.38)
    return (scene if slide else 1 - scene)[..., None] * np.array(tint, np.float32)


def _max_consecutive_erased_run(erased: np.ndarray) -> int:
    # Each row is one wire. A clean pixel separates the runs on adjacent wires.
    edges = np.diff(np.pad(erased, ((0, 0), (1, 1))).ravel().astype(np.int8))
    return int((np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)).max(initial=0))


def _primary_repair(rgb, ir, threshold=0.66):
    onset = ir_attenuation_onset(threshold)
    ratio, gain, degenerate, _ = ir_ratio_and_gain(ir, rgb, onset)
    assert not degenerate
    score = ir_defect_score(ratio, ir_detect_cutoff(threshold, True), onset)
    return ratio, score, apply_score_repair(apply_ir_attenuation(rgb, gain), score)


@pytest.mark.parametrize("slide", [True, False])
@pytest.mark.parametrize("sigma", [0.8, 1.5])
def test_correlated_ir_grain_does_not_erase_repeated_scene_lines(slide, sigma):
    rng = np.random.default_rng(4000)
    scene = np.full((384, 384), 0.5, np.float32)
    scene[:, ::10] = 0.35 if slide else 0.65
    rgb = _wire_image(scene, slide)
    grain = cv2.GaussianBlur(rng.standard_normal(scene.shape, dtype=np.float32), (7, 7), sigma)
    ratio = 1 + grain * (0.03 / grain.std())
    extra = faint_scratch_mask(ratio, rgb, _ONSET)
    assert _max_consecutive_erased_run(extra[:, ::10].T) == 0
    assert extra.mean() < 0.001
    ir = ratio * 0.8
    _, _, baseline = _primary_repair(rgb, ir)
    repaired = _apply_ice(rgb, ir, RetouchConfig(ir_dust_remove=True))
    erased = np.any(repaired[:, ::10] != baseline[:, ::10], axis=2)
    assert _max_consecutive_erased_run(erased.T) == 0


@pytest.mark.parametrize("slide", [True, False])
def test_short_ir_dip_cannot_seed_a_wire(slide):
    scene = np.full((128, 256), 0.5, np.float32)
    scene[64, 30:226] = 0.125 if slide else 0.875
    rgb = _wire_image(scene, slide)
    ir = np.full(scene.shape, 0.8, np.float32)
    ir[64, 130:138] *= 0.96
    ratio, _, baseline = _primary_repair(rgb, ir)
    assert np.count_nonzero(ratio[64] < 0.99) == 8
    repaired = _apply_ice(rgb, ir, RetouchConfig(ir_dust_remove=True))
    erased = np.any(repaired != baseline, axis=2)
    assert _max_consecutive_erased_run(erased[64:65, 30:226]) == 0
    assert not erased[ir == 0.8].any()


@pytest.mark.parametrize("sigma", [0.0001, 0.005, 0.01, 0.02, 0.03])
def test_grain_around_a_localized_dip_cannot_supply_the_rest_of_a_seed(sigma):
    rgb = np.full((128, 256, 3), 0.5, np.float32)
    rgb[64, 30:226] = 0.125
    ratio = np.random.default_rng(1879).normal(1, sigma, rgb.shape[:2]).astype(np.float32)
    ratio[64, 130:138] *= 0.76
    assert not faint_scratch_mask(ratio, rgb, _ONSET).any()


def test_trace_stops_where_ir_support_ends():
    rgb = np.full((128, 256, 3), 0.5, np.float32)
    rgb[64, 30:226] *= 0.7
    ratio = np.ones(rgb.shape[:2], np.float32)
    ratio[64, 30:120] = 0.96
    extra = faint_scratch_mask(ratio, rgb, _ONSET)
    assert extra[64, 30:120].all()
    assert not extra[ratio == 1].any()


def test_visible_neighbor_without_an_ir_trough_stays_intact():
    rgb = np.full((128, 256, 3), 0.5, np.float32)
    ratio = np.ones(rgb.shape[:2], np.float32)
    rgb[64, 30:226] *= 0.7
    rgb[65, 30:226] *= 0.88
    ratio[64, 30:226] = 0.94
    np.testing.assert_array_equal(faint_scratch_mask(ratio, rgb, _ONSET), ratio < 1)


def test_weak_span_needs_an_overlapping_seed():
    rgb = np.full((96, 176, 3), 0.5, np.float32)
    ratio = np.ones(rgb.shape[:2], np.float32)
    rgb[48, 28:148] *= 0.97
    ratio[48, 28:148] = 0.986
    assert not faint_scratch_mask(ratio, rgb, _ONSET).any()
    ratio[48, 28:80] = 0.96
    extra = faint_scratch_mask(ratio, rgb, _ONSET)
    assert extra[48, 40:104].all()
    assert not extra[48, 140:].any()


def test_broad_mark_keeps_its_primary_repair():
    rgb = np.full((96, 176, 3), 0.5, np.float32)
    ratio = np.ones(rgb.shape[:2], np.float32)
    rgb[45:52, :] *= 0.7
    rgb[48, :] *= 0.9
    ratio[45:52, :] = 0.78
    assert not faint_scratch_mask(ratio, rgb, _ONSET).any()


def test_more_conservative_threshold_never_starts_repairing_a_broad_band():
    rgb = np.full((128, 256, 3), 0.5, np.float32)
    rgb[64, 30:226] = 0.125
    ir = np.full(rgb.shape[:2], 0.8, np.float32)
    ir[62:67, 30:226] = 0.8 * (0.97 - 0.1 / 6)
    previous = np.ones(ir.shape, bool)
    for threshold in (0.0, 0.5, 0.66, 0.67, 1.0):
        ratio, primary, baseline = _primary_repair(rgb, ir, threshold)
        assert ratio[64, 100] == pytest.approx(0.87, abs=1e-6)
        onset = ir_attenuation_onset(threshold)
        score, overlay = ir_repair_score(ratio, rgb, ir_detect_cutoff(threshold, True), onset)
        np.testing.assert_array_equal(score, primary)
        np.testing.assert_array_equal(overlay, ratio < onset)
        repaired = _apply_ice(rgb, ir, RetouchConfig(ir_dust_remove=True, ir_threshold=threshold))
        np.testing.assert_array_equal(repaired, baseline)
        changed = np.any(repaired != rgb, axis=2)
        assert not (changed & ~previous).any()
        previous = changed


def test_scratch_mask_only_shrinks_as_threshold_rises():
    rgb = np.full((128, 256, 3), 0.5, np.float32)
    ratio = np.ones(rgb.shape[:2], np.float32)
    for row, drop in ((32, 0.04), (64, 0.022), (96, 0.02)):
        rgb[row, 30:226] *= 0.88
        ratio[row, 30:226] = 1 - drop
    previous = np.ones(ratio.shape, bool)
    for threshold, count in ((0.0, 588), (0.5, 392), (0.66, 196), (0.67, 196), (1.0, 196)):
        extra = faint_scratch_mask(ratio, rgb, ir_attenuation_onset(threshold))
        assert extra[32, 30:226].all()
        assert extra.sum() == count
        assert not (extra & ~previous).any()
        previous = extra


def test_export_skips_overlay_and_keeps_preview_scores():
    _, rgb, ratio, masks = _plate(True)
    cutoff = ir_detect_cutoff(0.66, True)
    preview, overlay = ir_repair_score(ratio, rgb, cutoff, _ONSET)
    export, unused = ir_repair_score(ratio, rgb, cutoff, _ONSET, overlay=False)
    assert unused is None
    assert overlay is not None and overlay[masks["long"]].mean() > 0.8
    np.testing.assert_array_equal(export, preview)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_bad_corner_sample_does_not_disable_detection(value):
    rgb = np.full((128, 256, 3), 0.5, np.float32)
    ratio = np.ones(rgb.shape[:2], np.float32)
    rgb[64, 30:226] *= 0.88
    ratio[64, 30:226] = 0.96
    rgb[0, 0] = value
    np.testing.assert_array_equal(faint_scratch_mask(ratio, rgb, _ONSET), ratio < 1)


@pytest.mark.parametrize("row", [0, 18, 19, 109, 110, 127])
def test_border_requires_two_real_flanks(row):
    rgb = np.full((128, 257, 3), 0.5, np.float32)
    ratio = np.ones(rgb.shape[:2], np.float32)
    rgb[row, 30:226] *= 0.88
    ratio[row, 30:226] = 0.96
    expected = (ratio < 1) & (row not in (0, 127))
    np.testing.assert_array_equal(faint_scratch_mask(ratio, rgb, _ONSET), expected)
    np.testing.assert_array_equal(faint_scratch_mask(ratio.T, rgb.transpose(1, 0, 2), _ONSET), expected.T)


@pytest.mark.parametrize("shape", [(1, 256), (255, 1), (3, 3), (19, 39)])
def test_tiny_planes_have_no_trace(shape):
    assert not faint_scratch_mask(np.ones(shape, np.float32), np.ones((*shape, 3), np.float32), _ONSET).any()


@pytest.mark.parametrize("angle, width", [(0, 2), (20, 1), (45, 3), (70, 1), (90, 2), (135, 1)])
def test_raster_rounding_and_width(angle, width):
    rows, columns = np.indices((224, 224)) - 112
    radians = np.deg2rad(angle)
    along = rows * np.sin(radians) + columns * np.cos(radians)
    across = rows * np.cos(radians) - columns * np.sin(radians)
    mark = (abs(along) < 88) & (abs(across + 0.1) < width / 2)
    rgb = np.full((*mark.shape, 3), 0.5, np.float32)
    rgb[mark] *= 0.88
    ratio = np.random.default_rng(1879).normal(1, 0.03, mark.shape).astype(np.float32)
    ratio[mark] *= 0.96
    extra = faint_scratch_mask(ratio, rgb, _ONSET)
    assert extra[mark].mean() > 0.85
    assert not extra[~mark].any()


@pytest.mark.parametrize("slide", [False, True])
def test_recover_thin_curved_and_fading_scratches(slide):
    _, rgb, ratio, masks = _plate(slide)
    extra = faint_scratch_mask(ratio, rgb, _ONSET)
    assert extra[masks["moderate"]].mean() > 0.70
    assert extra[masks["long"]].mean() > 0.80
    assert extra[masks["weak"]].mean() > 0.55
    assert extra[masks["short"]].mean() > 0.55
    assert not extra[ratio < 0.65].any()
    assert not extra[cv2.dilate(masks["hair"].astype(np.uint8), np.ones((9, 9), np.uint8)) != 0].any()
    assert not extra[masks["detail"]].any()


@pytest.mark.parametrize("slide", [False, True])
def test_linear_output_repairs_scratches_without_changing_hair_repair(slide):
    clean, rgb, ir, masks = _plate(slide)
    ir *= 0.8
    cfg = RetouchConfig(ir_dust_remove=True)
    ratio, gain, degenerate, _ = ir_ratio_and_gain(ir, rgb, _ONSET)
    assert not degenerate
    score = ir_defect_score(ratio, ir_detect_cutoff(cfg.ir_threshold, cfg.ir_attenuation), _ONSET)
    baseline = apply_score_repair(apply_ir_attenuation(rgb, gain), score)
    repaired = _apply_ice(rgb, ir, cfg)
    halo = cv2.dilate(masks["hair"].astype(np.uint8), np.ones((9, 9), np.uint8)) != 0
    np.testing.assert_array_equal(repaired[halo], baseline[halo])
    for name in ("hair", "moderate", "long", "short"):
        mark = masks[name]
        before = np.abs(rgb[mark] - clean[mark]).mean()
        after = np.abs(repaired[mark] - clean[mark]).mean()
        assert after < 0.85 * before, name


@pytest.mark.parametrize("attenuation", [False, True])
def test_preview_and_linear_output_share_the_aligned_trace_and_overlay(attenuation):
    _, rgb, ir, masks = _plate(True)
    rgb = np.repeat(np.repeat(rgb, 2, axis=0), 2, axis=1)
    cfg = WorkspaceConfig(retouch=RetouchConfig(ir_dust_remove=True, ir_attenuation=attenuation))
    processor = ImageProcessor()
    baked, overlay, degenerate, _ = processor._ir_bake(rgb, ir, cfg, "plate")
    assert not degenerate and overlay is not None
    assert overlay[masks["long"]].mean() > 0.8
    assert not overlay[masks["detail"]].any()
    cached, repeated, _, _ = processor._ir_bake(rgb, ir, cfg, "plate")
    np.testing.assert_array_equal(overlay, repeated)
    np.testing.assert_array_equal(cached, baked)
    np.testing.assert_array_equal(_apply_ice(rgb, ir, cfg.retouch), baked)


def test_nearby_scratch_preserves_routed_hair_donors():
    y, x = np.indices((384, 576))
    ridge = 200 + 12 * np.sin(y / 50)
    hair = (abs(x - ridge) < 4.5) & (y > 130) & (y < 265)
    scratch = (x == np.rint(ridge) + 4 + 6) & (y > 128) & (y < 268)
    tone = np.full(y.shape, 0.5, np.float32)
    tone -= 0.09 * np.exp(-(((x - ridge) / 10) ** 2))
    clean = np.repeat(tone[..., None], 3, axis=2)
    rgb = clean.copy()
    rgb[hair] *= 0.4
    rgb[scratch] *= 0.88
    ir = np.full(y.shape, 0.8, np.float32)
    ir *= np.random.default_rng(1879).normal(1, 0.02, ir.shape)
    ir[hair] *= 0.55
    ir[scratch] *= 0.96

    _, primary, filled = _primary_repair(rgb, ir)
    routed = route_wide_defects(primary)
    assert routed is not None and routed[hair].all()
    baseline = apply_hair_inpaint(filled, [routed])
    processor = ImageProcessor()
    cfg = WorkspaceConfig(retouch=RetouchConfig(ir_dust_remove=True))
    baked, _, degenerate, actual = processor._ir_bake(rgb, ir, cfg, "curved hair")
    assert not degenerate and actual is not None
    np.testing.assert_array_equal(actual, routed)
    repaired = processor._hair_inpaint(baked, [actual], "curved hair")
    assert np.abs(repaired[hair] - clean[hair]).mean() <= np.abs(baseline[hair] - clean[hair]).mean()
    np.testing.assert_array_equal(repaired[hair], baseline[hair])


def _scan(height=960, width=5958, seed=1879):
    rng = np.random.default_rng(seed)
    x = np.arange(width)
    rgb = rng.standard_normal((height, width, 3), dtype=np.float32)
    rgb *= 0.012
    rgb += 1
    rgb *= np.array([0.47, 0.52, 0.44], np.float32)
    rgb *= (1 + 0.08 * np.sin(x / 240)).astype(np.float32)[None, :, None]
    ir = rng.standard_normal((height, width), dtype=np.float32)
    ir *= 0.012
    ir += 1
    ir *= 0.8
    # Wires and fabric have no IR counterpart.
    rgb[30 : height // 6, ::20] *= 0.7
    rgb[height // 6 : height // 4, ::6] *= 0.85
    x = x[160:-160]
    lines = []
    for y, thickness, visible, drop in (
        (height * 0.31 + 0.018 * x, 1, 0.06, 0.04),
        (height * 0.60 - 0.021 * x, 2, 0.045, 0.03),
        (height * 0.79 + 52 * np.sin(x / 174), 2, 0.10, 0.055),
    ):
        row = np.rint(y).astype(int)
        for offset in range(thickness):
            rgb[row + offset, x] *= 1 - visible
            ir[row + offset, x] *= 1 - drop
        lines.append((row + (thickness - 1) / 2, x))
    for _ in range(514):
        col = rng.integers(8, width - 8)
        row = rng.integers(8, height - 8)
        size = rng.integers(1, 5)
        ir[row : row + size, col : col + size] *= 0.45
        rgb[row : row + size, col : col + size] *= 0.55
    return np.rint(rgb * 65535).astype(np.uint16), ir, lines


def _line_hits(mask, lines, shape):
    sy, sx = np.divide(mask.shape, shape)
    return np.array([mask[((y + 0.5) * sy).astype(int), ((x + 0.5) * sx).astype(int)] for y, x in lines])


@pytest.mark.parametrize("threshold", [0.66, 0.0])
def test_downsampled_preview_marks_the_scratches_repaired_at_export(threshold):
    scan, ir, lines = _scan()
    dims, _ = _preview_dims(*ir.shape, full_resolution=False)
    assert dims is not None and dims[0] == 1600
    planes = preview_planes(scan, dims)
    assert planes is not None
    preview = planes[0]
    preview_ir = downsample_ir(ir, 1600, dims=dims)
    cfg = WorkspaceConfig(retouch=RetouchConfig(ir_dust_remove=True, ir_threshold=threshold))
    baked, overlay, degenerate, routed = ImageProcessor()._ir_bake(preview, preview_ir, cfg, "preview")
    assert not degenerate and overlay is not None and routed is None
    marked = _line_hits(overlay, lines, ir.shape)
    changed = _line_hits(np.any(baked != preview, axis=2), lines, ir.shape)
    assert (marked & changed).mean(axis=1).min() > 0.75

    rgb = uint16_to_float32(scan)
    repaired = _apply_ice(rgb, ir, cfg.retouch)
    exported = _line_hits(np.any(repaired != rgb, axis=2), lines, ir.shape)
    assert exported.mean(axis=1).min() > 0.75
    assert (marked & exported).mean(axis=1).min() > 0.70

    target = ir_detect_target(ir.shape[1], ir.shape[1])
    assert target == 3600
    for sidecar, picture in ((preview_ir, preview), (downsample_ir(ir, target), rgb)):
        ratio, light, degenerate, _ = ir_ratio(sidecar, picture)
        assert not degenerate
        onset = ir_attenuation_onset(threshold)
        aligned = faint_scratch_mask(ratio, light, onset)
        misaligned, _, _, _ = ir_ratio(np.roll(sidecar, 41, axis=0), light)
        shifted = faint_scratch_mask(misaligned, light, onset)
        assert _line_hits(aligned, lines, ir.shape).mean(axis=1).min() > 0.75
        assert shifted.sum() < 0.07 * aligned.sum()


@pytest.mark.parametrize("width", [1600, 3600])
def test_only_routed_cores_protect_the_inpaint_donors(width):
    ratio = np.ones((240, width), np.float32)
    rgb = np.full((*ratio.shape, 3), 0.5, np.float32)
    y = 120
    rgb[y, 40:-40] *= 0.9
    ratio[y, 40:-40] = 0.96
    # 514 deep specks, including crossings and a row inside the donor margin.
    rows, cols = np.divmod(np.arange(514), 100)
    ratio[y + (rows - 2) * 11, 50 + 15 * cols] = 0.4
    cutoff = ir_detect_cutoff(0.66, True)
    primary = ir_defect_score(ratio, cutoff, _ONSET)
    assert route_wide_defects(primary) is None
    score, overlay = ir_repair_score(ratio, rgb, cutoff, _ONSET)
    assert overlay is not None and overlay[y, 40:-40].all()
    assert route_wide_defects(score) is None
    assert not overlay[y + 1].any()

    ratio[80:160, 770:800] = 0.4
    primary = ir_defect_score(ratio, cutoff, _ONSET)
    routed = route_wide_defects(primary)
    assert routed is not None
    score, overlay, actual = ir_repair_masks(ratio, rgb, cutoff, _ONSET)
    np.testing.assert_array_equal(actual, routed)
    lo, hi = np.flatnonzero(routed[y])[[0, -1]]
    np.testing.assert_array_equal(score[y, lo - 16 : hi + 17], primary[y, lo - 16 : hi + 17])
    assert overlay is not None and overlay[y, lo - 32] and overlay[y, hi + 32]


def test_wide_hair_borrows_grain_beyond_the_inpaint_pad():
    ratio = np.ones((240, 3600), np.float32)
    rgb = np.full((*ratio.shape, 3), 0.5, np.float32)
    ratio[50:190, 1788:1812] = 0.4
    rgb[ratio < 1] = 0.24
    cutoff = ir_detect_cutoff(0.66, True)
    primary = ir_defect_score(ratio, cutoff, _ONSET)
    routed = route_wide_defects(primary)
    assert routed is not None
    edge = np.flatnonzero(routed[120])[-1]
    for gap in (24, 33):
        ratio[40:-40, edge + gap] = 0.96
        rgb[40:-40, edge + gap] *= 0.9
    score, overlay = ir_repair_score(ratio, rgb, cutoff, _ONSET)
    assert overlay is not None and overlay[50:-50, edge + 33].all()
    baseline = apply_hair_inpaint(apply_score_repair(rgb, primary), [routed])
    repaired = apply_hair_inpaint(apply_score_repair(rgb, score), [routed])
    np.testing.assert_array_equal(repaired[routed > 0], baseline[routed > 0])


def _diagonal_stripes(height, width):
    phase = (np.arange(height)[:, None] + np.arange(width)) % 8
    stripes = (phase > 0) & (phase < 4)
    rgb = np.full((height, width, 3), 0.5, np.float32)
    ratio = np.ones(stripes.shape, np.float32)
    rgb[stripes] = 0.25
    ratio[stripes] = 0.96
    return rgb, ratio


def test_dense_texture_does_not_hide_an_isolated_scratch():
    rgb, ratio = _diagonal_stripes(384, 576)
    rgb[:, 400:] = 0.5
    ratio[:, 400:] = 1
    rgb[40:340, 500] *= 0.88
    ratio[40:340, 500] = 0.96
    extra = faint_scratch_mask(ratio, rgb, _ONSET)
    assert extra[40:340, 500].all()
    assert not extra[:, :360].any()


def test_many_separate_scratches_continue_across_batches():
    rgb = np.full((1067, 1600, 3), 0.5, np.float32)
    ratio = np.ones(rgb.shape[:2], np.float32)
    rgb[40:-40, 40:-40:24] *= 0.84
    ratio[40:-40, 40:-40:24] = 0.96
    ratio[286:306, 40:-40:24] = 0.986
    np.testing.assert_array_equal(faint_scratch_mask(ratio, rgb, _ONSET), ratio < 1)


@pytest.mark.slow
@pytest.mark.metrics
@pytest.mark.parametrize("height,width,baseline", [(1067, 1600, 3.71), (2400, 3600, 19.62)])
def test_dense_diagonal_candidate_budget(height, width, baseline):
    rgb, ratio = _diagonal_stripes(height, width)
    tracemalloc.start()
    try:
        start = perf_counter()
        extra = faint_scratch_mask(ratio, rgb, _ONSET)
        elapsed = perf_counter() - start
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 10 * ratio.size + 8 * 1024**2
    assert elapsed < baseline / 10
    assert not extra.any()
