"""ML AWB: the dense end's color from the light a model reads. The model is faked here."""

from dataclasses import replace

import numpy as np
import pytest

from negpy.domain.interfaces import PipelineContext
from negpy.domain.models import WorkspaceConfig
from negpy.features.exposure.auto_wb import (
    DEFAULT_CONTRAST,
    MAX_SCANNER_SHIFT,
    MIN_CONTRAST_FRAMES,
    SCENE_SHIFT,
    SCENE_SIZE,
    SUNLIT_WHITE,
    auto_wb_for,
    auto_wb_sets_white,
    film_contrast,
    scene_picture,
    slopes_for_frame,
)
from negpy.features.exposure.normalization import analyze_log_exposure_bounds_from_log
from negpy.features.process.models import ProcessConfig, ProcessMode
from negpy.infrastructure.gpu.device import GPUDevice
from negpy.services.assets.white_model import run_white_model_again
from negpy.services.rendering import engine as engine_module
from negpy.services.rendering import gpu_engine as gpu_module
from negpy.services.rendering.engine import DarkroomEngine

TYPICAL = 0.6 * np.array([DEFAULT_CONTRAST[0], 1.0, DEFAULT_CONTRAST[1]])
GAMMAS = TYPICAL * np.array([SUNLIT_WHITE[0], 1.0, SUNLIT_WHITE[1]])
BASE = np.array([-0.3, -0.7, -0.9])
# The bluish light under which `_negative` has the density ranges of a typical frame.
SKY = (10.0 ** (TYPICAL / GAMMAS) - 1.0) / 9.0
ON = ProcessConfig(auto_wb=True)
GRAY = np.full(3, 1.0 / 3.0)


def _negative(light=(1.0, 1.0, 1.0), size=(256, 384), gammas=GAMMAS) -> np.ndarray:
    """Log transmittance of a gray scene under *light* on a film with *gammas* over BASE."""
    rng = np.random.default_rng(0)
    scene = np.sort(rng.uniform(0.0, 9.0, size[0] * size[1])).reshape(size)
    exposure = scene[..., None] * np.asarray(light)
    return np.ascontiguousarray(BASE - gammas * np.log10(1.0 + exposure), dtype=np.float32)


def _other_scan(grid) -> np.ndarray:
    """The same film under separate red, green and blue light."""
    return (grid * np.array([0.88, 1.0, 0.88])).astype(np.float32)


def _ratios(bounds) -> np.ndarray:
    span = np.subtract(bounds.ceils, bounds.floors)
    return span[[0, 2]] / span[1]


def _measure(grid, process=ON, light=GRAY, **kwargs):
    learned = auto_wb_for(process, None, lambda picture: light)
    return analyze_log_exposure_bounds_from_log(grid, color_clip=1.0, auto_wb=learned, **kwargs)


def test_the_picture_gives_back_the_scene_in_linear_light():
    light = np.array([1.0, 0.8, 0.5])
    picture = scene_picture(_negative(light), BASE, GAMMAS)

    assert picture.shape == (SCENE_SIZE, SCENE_SIZE, 3)
    assert picture.min() >= 0.0 and picture.max() <= 1.0
    lit = picture[picture[..., 0] < 0.9]
    assert np.allclose(lit / lit[:, 1:2], light / light[1], atol=0.02)


@pytest.mark.parametrize("contrast", [DEFAULT_CONTRAST, (0.83, 1.17)])
def test_a_white_thing_in_sunlight_is_not_a_typical_frame(contrast):
    """It prints neutral, and the model sees it neutral from the shadows to the highlights."""
    seen = []
    process = replace(ON, auto_wb_contrast=contrast)
    film = 0.6 * np.array([contrast[0] * SUNLIT_WHITE[0], 1.0, contrast[1] * SUNLIT_WHITE[1]])

    learned = auto_wb_for(process, None, lambda picture: seen.append(picture) or GRAY)
    bounds = analyze_log_exposure_bounds_from_log(_negative(gammas=film), color_clip=1.0, auto_wb=learned)

    assert np.ptp(seen[0], axis=2).max() < 0.01
    assert _ratios(bounds) == pytest.approx(film[[0, 2]] / film[1], abs=1e-3)
    assert _ratios(bounds)[0] > 1.05 * contrast[0] and _ratios(bounds)[1] < 0.98 * contrast[1]


def test_a_warm_light_puts_white_deeper_in_red_and_thinner_in_blue():
    neutral, warm = _ratios(_measure(_negative())), _ratios(_measure(_negative(), light=np.array([0.5, 0.3, 0.2])))

    assert warm[0] > neutral[0] and warm[1] < neutral[1]


@pytest.mark.parametrize("stops", [-1.0, 0.0, 0.4, 2.0])
def test_a_light_is_corrected_in_full(stops):
    """Warm or cool, in stops of red against blue."""
    grid = _negative()
    light = np.array([2.0 ** (stops / 2), 1.0, 2.0 ** (-stops / 2)])

    got, metered = _measure(grid, light=light), analyze_log_exposure_bounds_from_log(grid, color_clip=1.0)
    span = np.subtract(metered.ceils, metered.floors)
    white = span[1] * GAMMAS / GAMMAS[1] + GAMMAS * np.log10(light)
    assert _ratios(got) == pytest.approx(white[[0, 2]] / white[1], abs=1e-6)


def test_strength_runs_from_the_metered_white_to_the_models():
    grid = _negative((1.0, 0.8, 0.6))
    light = np.array([0.3, 0.3, 0.4])
    metered = analyze_log_exposure_bounds_from_log(grid, color_clip=1.0)
    full = _measure(grid, light=light)
    half = _measure(grid, replace(ON, auto_wb_strength=0.5), light)

    assert auto_wb_for(replace(ON, auto_wb_strength=0.0), None, lambda p: light) is None
    assert np.log(_ratios(half)) == pytest.approx(0.5 * np.log(_ratios(metered)) + 0.5 * np.log(_ratios(full)), abs=1e-6)


def test_brightness_stays_where_the_meter_put_it():
    grid = _negative((1.0, 0.8, 0.6))
    metered = analyze_log_exposure_bounds_from_log(grid, color_clip=1.0)
    learned = _measure(grid, light=np.array([0.2, 0.3, 0.5]))

    assert sum(learned.floors) == pytest.approx(sum(metered.floors), abs=1e-6)
    assert sum(learned.ceils) == pytest.approx(sum(metered.ceils), abs=1e-6)


@pytest.mark.parametrize("light", [None, np.array([np.nan, 0.3, 0.3]), np.array([0.0, 0.5, 0.5])])
def test_no_usable_light_leaves_the_metered_bounds(light):
    grid = _negative((1.0, 0.8, 0.6))

    got, metered = _measure(grid, light=light), analyze_log_exposure_bounds_from_log(grid, color_clip=1.0)
    assert (got.floors, got.ceils) == (metered.floors, metered.ceils)


@pytest.mark.parametrize("process", [ProcessConfig(), replace(ON, process_mode=ProcessMode.BW), replace(ON, process_mode=ProcessMode.E6)])
def test_only_a_color_negative_with_the_toggle_on_uses_it(process):
    assert auto_wb_for(process, None, lambda picture: GRAY) is None


def test_without_the_model_the_toggle_changes_nothing():
    assert auto_wb_for(ON, None, None) is None


def test_the_clip_sliders_do_not_change_the_picture_the_model_reads():
    grid, seen = _negative(), []

    def read(picture):
        seen.append(picture.tobytes())
        return GRAY

    learned = auto_wb_for(ON, None, read)
    for scan in (grid, _other_scan(grid)):
        for luma, color in ((0.0, 1.0), (0.5, 1.0), (-0.2, 1.0), (0.0, 0.2)):
            analyze_log_exposure_bounds_from_log(scan, percentile_clip=luma, color_clip=color, auto_wb=learned)

        assert len(seen) == 4 and len(set(seen)) == 1
        seen.clear()


def test_crosstalk_unmixes_the_contrast_too():
    unmix = np.array([[1.2, -0.2, 0.0], [-0.1, 1.2, -0.1], [0.0, -0.2, 1.2]])

    mixed = auto_wb_for(ON, unmix, lambda p: GRAY)

    assert mixed.gammas == pytest.approx(tuple(unmix @ GAMMAS))
    assert mixed.typical == pytest.approx(tuple(unmix @ TYPICAL))


def test_the_contrast_is_the_median_of_the_librarys_frames():
    frame = lambda red, blue: ((-1.0 - red, -2.0, -1.0 - blue), (-1.0, -1.0, -1.0))  # noqa: E731
    frames = [frame(0.9, 1.1)] * MIN_CONTRAST_FRAMES + [frame(0.5, 2.0)] * 3

    assert film_contrast(frames) == pytest.approx((0.9, 1.1))
    assert film_contrast(frames[: MIN_CONTRAST_FRAMES - 1]) is None
    assert film_contrast([]) is None


def test_another_scanners_contrast_gives_the_same_picture():
    """A scanner that sees red and blue density steeper or flatter only changes the slopes."""
    scale = np.array([1.12, 1.0, 0.88])
    grid = _negative((1.0, 0.8, 0.6))

    ours = scene_picture(grid, BASE, GAMMAS)
    theirs = scene_picture((grid * scale).astype(np.float32), BASE * scale, GAMMAS * scale)

    assert np.allclose(ours, theirs, atol=1e-4)


@pytest.mark.parametrize(
    "red, blue, moved",
    [
        (0.4, -0.4, 0.0),  # a warm light
        (-0.3, 0.3, 0.0),  # a cool one
        (-SCENE_SHIFT, -SCENE_SHIFT, 0.0),  # green leaves
        (-0.18, -0.18, -0.18 + SCENE_SHIFT),  # another scanner
        (0.18, 0.18, 0.18 - SCENE_SHIFT),
        (0.12, -0.48, -0.18 + SCENE_SHIFT),  # another scanner under a warm light
        (-2.0, -2.0, -MAX_SCANNER_SHIFT),  # a frame of one color
    ],
)
def test_the_slopes_follow_a_frame_only_where_red_and_blue_move_together(red, blue, moved):
    for typical in (TYPICAL, np.array([0.5, 0.8, 0.9])):  # as it is, and after a crosstalk unmix
        film = typical * GAMMAS / TYPICAL
        slopes = slopes_for_frame(film, typical, 2.0 * typical * np.exp([red, 0.0, blue]))

        assert np.log(slopes / film) == pytest.approx([moved, 0.0, moved], abs=1e-9)


@pytest.mark.parametrize("contrast", [DEFAULT_CONTRAST, None])
def test_a_roll_from_another_scanner_gets_nearly_the_same_picture(contrast):
    """The library's contrast and the built-in one both belong to the first scanner."""
    grid, seen = _negative(SKY), []
    learned = auto_wb_for(replace(ON, auto_wb_contrast=contrast), None, lambda picture: seen.append(picture) or GRAY)
    for scan in (grid, _other_scan(grid)):
        analyze_log_exposure_bounds_from_log(scan, color_clip=1.0, auto_wb=learned)
    unmoved = scene_picture(_other_scan(grid), BASE * np.array([0.88, 1.0, 0.88]), GAMMAS)

    ours, theirs = seen
    assert np.abs(theirs - ours).mean() > 0.0
    assert np.abs(theirs - ours).mean() < 0.7 * np.abs(unmoved - ours).mean()


def test_the_white_follows_the_slopes_of_another_scanner():
    scan = _other_scan(_negative(SKY))
    metered = analyze_log_exposure_bounds_from_log(scan, color_clip=1.0)
    slopes = slopes_for_frame(GAMMAS, TYPICAL, np.abs(np.subtract(metered.ceils, metered.floors)))

    assert slopes[0] < 0.99 * GAMMAS[0]
    assert _ratios(_measure(scan)) == pytest.approx(slopes[[0, 2]] / slopes[1], abs=1e-6)


def test_the_config_keeps_the_contrast_through_json():
    config = WorkspaceConfig(process=replace(ON, auto_wb_contrast=(0.9, 1.1)))
    flat = config.to_dict()
    flat["auto_wb_contrast"] = list(flat["auto_wb_contrast"])

    assert WorkspaceConfig.from_flat_dict(flat).process == config.process


def _engine_bounds(engine, image, settings):
    if isinstance(engine, DarkroomEngine):
        context = PipelineContext(original_size=image.shape[:2], scale_factor=1.0, process_mode=settings.process.process_mode)
        engine.process(image, settings, source_hash="learned", context=context)
        return context.metrics["log_bounds"]
    _, metrics = engine.process_to_texture(image, settings, scale_factor=1.0, readback_metrics=True, analysis_source_hash="learned")
    return metrics["log_bounds"]


@pytest.mark.parametrize("backend", ["cpu", "gpu"])
def test_both_engines_meter_with_the_light(monkeypatch, backend):
    if backend == "gpu" and not GPUDevice.get().is_available:
        pytest.skip("GPU not available")
    module = engine_module if backend == "cpu" else gpu_module
    engine = DarkroomEngine() if backend == "cpu" else gpu_module.GPUEngine()
    image = np.power(10.0, _negative((1.0, 0.8, 0.6))).astype(np.float32)
    light, seen = np.array([0.2, 0.3, 0.5]), []
    monkeypatch.setattr(module, "light_reader", lambda: lambda picture: seen.append(picture.shape) or light)

    try:
        metered = _engine_bounds(engine, image, WorkspaceConfig())
        assert not seen
        learned = _engine_bounds(engine, image, WorkspaceConfig(process=ON))
        _engine_bounds(engine, image, WorkspaceConfig(process=ON))
        assert seen == [(SCENE_SIZE, SCENE_SIZE, 3)], "the same photo and settings measure once"
        run_white_model_again()
        again = _engine_bounds(engine, image, WorkspaceConfig(process=ON))
        assert len(seen) == 2, "a command measures again"
    finally:
        if backend == "gpu":
            engine.destroy_all()

    assert _ratios(again) == pytest.approx(_ratios(learned))
    # The slopes of the film and that light, whatever the meter found.
    span = np.subtract(metered.ceils, metered.floors)
    white = span[1] * GAMMAS / GAMMAS[1] + GAMMAS * np.log10(light / light[1])
    assert _ratios(learned) == pytest.approx(white[[0, 2]] / white[1], abs=1e-4)


@pytest.mark.skipif(not GPUDevice.get().is_available, reason="GPU not available")
def test_a_tiled_export_matches_the_whole_frame(monkeypatch):
    image = np.power(10.0, _negative((1.0, 0.8, 0.6), (300, 420))).astype(np.float32)
    monkeypatch.setattr(gpu_module, "light_reader", lambda: lambda picture: np.array([0.2, 0.3, 0.5]))

    def render(settings, tiled):
        monkeypatch.setattr(gpu_module, "TILING_THRESHOLD_PX", 1 if tiled else 10**9)
        monkeypatch.setattr(gpu_module, "TILE_SIZE_LOW_VRAM", 128)
        engine = gpu_module.GPUEngine()
        try:
            return np.asarray(engine.process(image, settings, memory_bounded=tiled, render_size_ref=420.0)[0])
        finally:
            engine.destroy_all()

    on, off = WorkspaceConfig(process=ON), WorkspaceConfig()
    learned = render(on, tiled=True)

    assert np.abs(learned - render(off, tiled=True)).mean() > 0.01
    assert np.abs(learned - render(on, tiled=False)).mean() < 0.002


def test_a_color_average_or_a_picked_dmax_replaces_the_models_white():
    averaged = replace(ON, use_color_average=True)

    assert auto_wb_sets_white(ON)
    assert auto_wb_sets_white(averaged)  # no roll baseline measured yet
    assert not auto_wb_sets_white(replace(averaged, locked_floors=(-2.0, -2.0, -2.0), locked_ceils=(-1.0, -1.0, -1.0)))
    assert not auto_wb_sets_white(replace(ON, manual_dmax=(-2.0, -2.0, -2.0)))
    assert not auto_wb_sets_white(replace(ON, auto_wb_strength=0.0))
    assert not auto_wb_sets_white(replace(ON, process_mode=ProcessMode.E6))
    assert not auto_wb_sets_white(ProcessConfig())
