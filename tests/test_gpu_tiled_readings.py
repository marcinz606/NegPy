"""A tiled render reports the readings its tiles printed with: they are saved and print the frame's next render."""

from dataclasses import replace

import numpy as np
import pytest

from negpy.domain.models import WorkspaceConfig
from negpy.features.process.models import ProcessMode
from negpy.infrastructure.gpu.device import GPUDevice
from negpy.services.rendering.gpu_engine import GPUEngine

pytestmark = pytest.mark.skipif(not GPUDevice.get().is_available, reason="GPU not available")

BASE_LOG = (-0.2, -0.4, -0.8)


def _grainy_negative(h=300, w=2400):
    """Grain finer than the meters' downsample, over a nearly black film holder: what the two downsamples disagree on."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ramp = (xx / w) * 0.4 + (yy / h) * 0.2
    img = np.dstack([0.45 - ramp * 0.5, 0.3 - ramp * 0.35, 0.16 - ramp * 0.18])
    img[:, -w // 8 :] = 0.004
    grain = np.exp(np.random.default_rng(3).normal(0.0, 0.5, img.shape))
    return np.clip(img * grain, 1e-5, 1.0).astype(np.float32)


@pytest.fixture(scope="module")
def engine():
    engine = GPUEngine()
    yield engine
    engine.destroy_all()


@pytest.fixture(scope="module")
def img():
    return _grainy_negative()


def _config(**sections):
    config = WorkspaceConfig()
    config = replace(config, process=replace(config.process, process_mode=ProcessMode.C41))
    return replace(config, **{name: replace(getattr(config, name), **fields) for name, fields in sections.items()})


def _tiled(engine, img, config, **kwargs):
    out, metrics = engine._process_tiled(img, config, scale_factor=1.5, source_base_log=BASE_LOG, **kwargs)
    return np.array(out), metrics


def _bounds(b):
    return (*b.floors, *b.ceils)


CONFIGS = [
    _config(),
    _config(geometry={"crop_rect": (0.07, 0.09, 0.8, 0.9), "rotation": 1}),
    _config(process={"process_mode": ProcessMode.BW}),
    _config(process={"white_point_offset": 0.1, "black_point_offset": -0.05}),
    _config(process={"locked_floors": (-2.0, -2.1, -2.2), "locked_ceils": (-0.3, -0.5, -0.8), "use_color_average": True}),
    _config(exposure={"auto_exposure": False, "auto_normalize_contrast": False}),
    _config(exposure={"contrast_mask_strength": 0.6, "diffusion": 0.5}),
]


@pytest.mark.parametrize("config", CONFIGS)
def test_a_render_with_the_reported_bounds_is_the_same_picture(engine, img, config):
    first, reported = _tiled(engine, img, config)
    base = reported["log_bounds_base"]
    saved = replace(config, process=replace(config.process, local_floors=base.floors, local_ceils=base.ceils))
    again, repeated = _tiled(engine, img, saved)
    np.testing.assert_array_equal(again, first)
    for name in ("log_bounds", "log_bounds_base", "final_bounds"):
        assert _bounds(reported[name]) == _bounds(repeated[name]), name
    for name in ("textural_range", "shadow_point", "highlight_point", "norm_density_range", "contrast_mask_centre"):
        assert reported[name] == repeated[name], name
    if config.exposure.auto_exposure:  # the tiles print with no anchor without it
        assert reported["metered_anchor"] == repeated["metered_anchor"]
    for name in ("density_above_base", "neutral_axis_refs"):
        np.testing.assert_equal(reported[name], repeated[name], name)


@pytest.mark.parametrize("config", CONFIGS[:4])
def test_an_export_of_the_open_frame_is_the_picture_on_screen(engine, img, config):
    """It is handed the bounds the preview reported."""
    first, reported = _tiled(engine, img, config)
    export, _ = _tiled(engine, img, config, bounds_override=reported["log_bounds"])
    np.testing.assert_array_equal(export, first)


@pytest.mark.parametrize("config", [CONFIGS[0], CONFIGS[3]])
def test_the_readings_are_those_of_the_direct_render(engine, img, config):
    """Both meter the same downsample, so the size at which a frame starts to tile does not show."""
    _, tiled = _tiled(engine, img, config)
    _, direct = engine.process_to_texture(img, config, scale_factor=1.5, apply_layout=False, source_base_log=BASE_LOG)
    for name in ("log_bounds", "log_bounds_base", "final_bounds"):
        np.testing.assert_allclose(_bounds(tiled[name]), _bounds(direct[name]), atol=1e-5, err_msg=name)
    for name in ("metered_anchor", "textural_range", "shadow_point", "highlight_point", "norm_density_range", "density_above_base"):
        np.testing.assert_allclose(tiled[name], direct[name], atol=1e-5, err_msg=name)


def test_a_slide_keeps_the_fixed_window_it_prints_through(engine, img):
    config = _config(process={"process_mode": ProcessMode.E6})
    _, tiled = _tiled(engine, img, config)
    _, direct = engine.process_to_texture(img, config, scale_factor=1.5, apply_layout=False)
    assert _bounds(tiled["final_bounds"]) == _bounds(direct["final_bounds"])


def test_a_neutral_axis_the_tiles_did_not_find_is_not_reported(engine, img, monkeypatch):
    """The reference pass can find one where the tiles' own meter finds none and prints without it."""
    found = iter([((-0.9, -1.1, -1.3), (-1.6, -1.8, -2.0), (-0.5, -0.7, -0.9), 0.8), None])
    monkeypatch.setattr("negpy.services.rendering.gpu_engine.measure_neutral_axis_from_log", lambda *_args, **_kwargs: next(found))
    _, metrics = _tiled(engine, img, _config(exposure={"cast_removal_strength": 1.0}))
    assert metrics["neutral_axis_refs"] is None and next(found, "both meters ran") == "both meters ran"


def test_locked_levels_build_no_meter_grid_for_a_readout(engine, img, monkeypatch):
    from negpy.services.rendering import gpu_engine

    calls, real = [], gpu_engine.prefilter_log_grid
    monkeypatch.setattr(gpu_engine, "prefilter_log_grid", lambda *a, **k: calls.append(1) or real(*a, **k))
    locked = {"locked_floors": (-2.0, -2.1, -2.2), "locked_ceils": (-0.3, -0.5, -0.8), "use_luma_average": True, "use_color_average": True}
    still = {"auto_exposure": False, "auto_normalize_contrast": False, "cast_removal_strength": 0.0}
    _, metrics = _tiled(engine, img, _config(process=locked, exposure=still))
    assert len(calls) == 1 and metrics["density_above_base"] is not None
