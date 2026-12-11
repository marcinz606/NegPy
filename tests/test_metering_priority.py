"""Which region the meters read, and where the black point comes from: the hand-drawn
answer wins when there is one, the automatic one when there is not."""

import numpy as np

from negpy.domain.interfaces import PipelineContext
from negpy.features.exposure.normalization import (
    _crop_mask,
    analyze_log_exposure_bounds_from_log,
    measure_anchor_from_log,
    measure_textural_range_from_log,
    prefilter_log_grid,
    resolve_analysis_region,
)
from negpy.features.exposure.priority import (
    DMIN_AUTO,
    DMIN_FALLBACK,
    DMIN_MANUAL,
    SOURCE_AUTO,
    SOURCE_MANUAL,
    SOURCE_METER_RECT,
    resolve_dmin_choice,
    resolve_metering_choice,
)
from negpy.features.exposure.processor import NormalizationProcessor
from negpy.features.exposure.recognize import recognize_regions
from negpy.features.process.models import ProcessConfig, ProcessMode

_MANUAL = (0.10, 0.10, 0.20, 0.20)
_RECOGNIZED = (0.60, 0.60, 0.80, 0.80)
_METER_RECT = (0.30, 0.30, 0.40, 0.40)


def test_the_hand_drawn_region_wins_over_the_recognized_one():
    choice = resolve_metering_choice(_MANUAL, None, _RECOGNIZED, True)
    assert choice.rect == _MANUAL
    assert choice.source == SOURCE_MANUAL


def test_the_switch_off_gives_the_hand_drawn_region():
    choice = resolve_metering_choice(_MANUAL, None, _RECOGNIZED, False)
    assert choice.rect == _MANUAL
    assert choice.source == SOURCE_MANUAL


def test_the_switch_on_with_nothing_recognized_falls_back_to_the_hand_drawn_region():
    choice = resolve_metering_choice(_MANUAL, None, None, True)
    assert choice.rect == _MANUAL
    assert choice.source == SOURCE_MANUAL


def test_the_detected_picture_box_is_the_last_answer():
    choice = resolve_metering_choice(None, _METER_RECT, _RECOGNIZED, False)
    assert choice.rect == _METER_RECT
    assert choice.source == SOURCE_METER_RECT


def test_the_recognized_region_applies_when_no_region_was_drawn():
    choice = resolve_metering_choice(None, None, _RECOGNIZED, True)
    assert choice.rect == _RECOGNIZED
    assert choice.source == SOURCE_AUTO


def test_the_whole_frame_is_the_last_answer():
    choice = resolve_metering_choice(None, None, None, False)
    assert choice.rect is None


def test_the_hand_picked_dmin_wins_over_the_recognized_base():
    choice = resolve_dmin_choice((1.0, 2.0, 3.0), (0.1, 0.2, 0.3), True)
    assert choice.value == (1.0, 2.0, 3.0)
    assert choice.source == DMIN_MANUAL


def test_the_dmin_switch_off_gives_the_hand_picked_point():
    choice = resolve_dmin_choice((1.0, 2.0, 3.0), (0.1, 0.2, 0.3), False)
    assert choice.value == (1.0, 2.0, 3.0)
    assert choice.source == DMIN_MANUAL


def test_the_recognized_base_applies_when_no_point_was_picked():
    choice = resolve_dmin_choice(None, (0.1, 0.2, 0.3), True)
    assert choice.value == (0.1, 0.2, 0.3)
    assert choice.source == DMIN_AUTO


def test_the_dmin_switch_on_with_nothing_recognized_falls_back():
    choice = resolve_dmin_choice((1.0, 2.0, 3.0), None, True)
    assert choice.value == (1.0, 2.0, 3.0)
    assert choice.source == DMIN_MANUAL


def test_no_answer_at_all_leaves_the_analyzed_thin_end():
    choice = resolve_dmin_choice(None, None, False)
    assert choice.value is None
    assert choice.source == DMIN_FALLBACK


def test_the_hand_drawn_region_overrides_the_recognized_one_in_the_meters():
    roi, buffer = resolve_analysis_region(
        (100, 200),
        None,
        0.05,
        _MANUAL,
        None,
        _RECOGNIZED,
        True,
    )
    # The image is 100 rows by 200 columns, so x scales by 200 and y by 100.
    assert roi == (10, 20, 20, 40)
    assert buffer == 0.0


def test_the_hand_drawn_region_overrides_the_recognized_one_when_the_switch_is_off():
    roi, buffer = resolve_analysis_region(
        (100, 200),
        None,
        0.05,
        _MANUAL,
        None,
        _RECOGNIZED,
        False,
    )
    assert roi == (10, 20, 20, 40)
    assert buffer == 0.0


def _negative() -> np.ndarray:
    h, w = 400, 600
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, :] = (0.75, 0.45, 0.22)
    img[60:340, 120:480] = (0.10, 0.09, 0.08)
    yy, xx = np.mgrid[60:340, 120:480]
    img[60:340, 120:480, 0] += (xx - 120) / 360.0 * 0.15
    return img


def _bounds_with(auto_metering=False, auto_base_dmin=False, manual_dmin=None, crosstalk_matrix=None):
    img = _negative()
    regions = recognize_regions(img)
    ctx = PipelineContext(scale_factor=1.0, original_size=(400, 600))
    ctx.metrics["recognized_regions"] = regions
    cfg = ProcessConfig(
        process_mode=ProcessMode.C41,
        analysis_buffer=0.0,
        auto_metering=auto_metering,
        auto_film_base_dmin=auto_base_dmin,
        manual_dmin=manual_dmin,
        crosstalk_strength=1.0 if crosstalk_matrix is not None else 0.0,
        crosstalk_matrix=crosstalk_matrix,
    )
    NormalizationProcessor(cfg).process(img, ctx)
    return ctx.metrics["log_bounds_base"], regions


def test_the_recognized_base_sets_the_thin_end():
    bounds, regions = _bounds_with(auto_base_dmin=True)
    np.testing.assert_allclose(bounds.ceils, regions.base_log, atol=1e-6)


def test_a_hand_picked_dmin_wins_when_the_switch_is_off():
    picked = (-0.5, -0.6, -0.7)
    bounds, _ = _bounds_with(auto_base_dmin=False, manual_dmin=picked)
    np.testing.assert_allclose(bounds.ceils, picked, atol=1e-6)


def test_a_hand_picked_dmin_wins_over_the_recognized_base():
    picked = (-0.5, -0.6, -0.7)
    bounds, regions = _bounds_with(auto_base_dmin=True, manual_dmin=picked)
    np.testing.assert_allclose(bounds.ceils, picked, atol=1e-6)


def test_the_recognized_base_enters_the_unmixed_bounds_space():
    matrix = (1.0, 0.2, 0.0, 0.0, 1.0, 0.1, 0.1, 0.0, 1.0)
    bounds, regions = _bounds_with(auto_base_dmin=True, crosstalk_matrix=matrix)
    unmix = np.asarray(matrix, dtype=np.float32).reshape(3, 3)
    unmix /= np.maximum(unmix.sum(axis=1, keepdims=True), 1e-6)
    expected = unmix @ np.asarray(regions.base_log, dtype=np.float32)
    np.testing.assert_allclose(bounds.ceils, expected, atol=1e-6)


def test_the_tiled_gpu_path_receives_the_recognition(monkeypatch):
    from negpy.domain.models import WorkspaceConfig
    from negpy.services.rendering.gpu_engine import GPUEngine

    engine = GPUEngine.__new__(GPUEngine)
    monkeypatch.setattr(engine, "_init_resources", lambda: None)
    monkeypatch.setattr(engine, "evict_stale_textures", lambda: None)
    monkeypatch.setattr(engine, "requires_tiling", lambda *args, **kwargs: True)
    recognized = recognize_regions(_negative())
    captured = {}

    def process_tiled(*args, **kwargs):
        captured.update(kwargs)
        return np.empty((1, 1, 3), dtype=np.float32), {}

    monkeypatch.setattr(engine, "_process_tiled", process_tiled)
    engine.process(_negative(), WorkspaceConfig(), recognized_regions=recognized)
    assert captured["recognized_regions"] is recognized


def test_the_ai_region_never_replaces_the_recognized_window() -> None:
    """The AI region is a mask inside the region the meters read, not a region of its own."""
    choice = resolve_metering_choice(None, None, (0.6, 0.6, 0.8, 0.8), True)
    assert choice.source == SOURCE_AUTO
    assert choice.rect == (0.6, 0.6, 0.8, 0.8)


def test_the_ai_region_never_replaces_the_hand_drawn_one() -> None:
    """The user drew it, so the region the meters read stays theirs."""
    choice = resolve_metering_choice((0.1, 0.1, 0.2, 0.2), None, (0.6, 0.6, 0.8, 0.8), True)
    assert choice.source == SOURCE_MANUAL
    assert choice.rect == (0.1, 0.1, 0.2, 0.2)


def _grid(mask: np.ndarray | None = None) -> np.ndarray:
    """A block-median grid of a synthetic negative."""
    rng = np.random.default_rng(7)
    image = rng.random((256, 256, 3), dtype=np.float32) * 0.6 + 0.2
    return prefilter_log_grid(image, None, 0.0)


def test_the_ai_region_does_not_reach_past_the_hand_drawn_one() -> None:
    """The region stops at the box the user drew, so the meters read nothing outside it."""
    image = np.zeros((200, 200, 3), dtype=np.float32)
    image[:, :100] = 0.2
    image[:, 100:] = 0.9
    rng = np.random.default_rng(7)
    image += rng.random((200, 200, 3), dtype=np.float32) * 0.01

    mask = np.ones((200, 200), dtype=np.uint8)
    roi = (0, 200, 0, 100)

    cropped = _crop_mask(mask, roi, 0.0)
    inside = measure_textural_range_from_log(prefilter_log_grid(image, roi, 0.0), None, 0.0, mask=cropped)
    whole = measure_textural_range_from_log(prefilter_log_grid(image, None, 0.0), None, 0.0)
    assert inside != whole, "the region outside the box must not be read"


def test_the_masked_reading_differs_from_the_whole_frame() -> None:
    """The region decides what the meters read, so it changes the reading."""
    grid = _grid()
    mask = np.zeros(grid.shape[:2], dtype=np.uint8)
    mask[20:60, 20:60] = 1
    whole = measure_textural_range_from_log(grid, None, 0.0)
    region = measure_textural_range_from_log(grid, None, 0.0, mask=mask)
    assert whole != region, "the region must change the reading"


def test_the_reading_without_a_mask_is_the_whole_frame() -> None:
    """No region means the frame reads as it did before."""
    grid = _grid()
    mask = np.zeros(grid.shape[:2], dtype=np.uint8)
    mask[20:60, 20:60] = 1
    assert measure_textural_range_from_log(grid, None, 0.0) == measure_textural_range_from_log(grid, None, 0.0, mask=None)


def test_the_bounds_read_the_region_alone() -> None:
    """The bounds come from the region's cells, so they differ from the whole frame."""
    grid = _grid()
    mask = np.zeros(grid.shape[:2], dtype=np.uint8)
    mask[20:60, 20:60] = 1
    whole = analyze_log_exposure_bounds_from_log(grid, None, 0.0)
    region = analyze_log_exposure_bounds_from_log(grid, None, 0.0, mask=mask)
    assert whole.floors != region.floors or whole.ceils != region.ceils


def test_the_anchor_reads_the_region_alone() -> None:
    """The anchor moves with the region."""
    grid = _grid()
    bounds = analyze_log_exposure_bounds_from_log(grid, None, 0.0)
    mask = np.zeros(grid.shape[:2], dtype=np.uint8)
    mask[20:60, 20:60] = 1
    assert measure_anchor_from_log(grid, bounds, None, 0.0) != measure_anchor_from_log(grid, bounds, None, 0.0, mask=mask)
