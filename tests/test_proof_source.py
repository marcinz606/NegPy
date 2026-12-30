"""What the proof view prints a large photo from: a small copy, the window of its crop, and the repairs left in the caches."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from negpy.domain.models import WorkspaceConfig
from negpy.features.altprocess.models import AltProcess
from negpy.features.lab.logic import gaussian_kernel_1d, glow_reach_px
from negpy.features.process.models import ProcessMode
from negpy.features.sabattier.logic import line_sigma_px
from negpy.services.rendering import image_processor
from negpy.services.rendering.gpu_engine import TILE_HALO, crop_window
from negpy.services.rendering.image_processor import ImageProcessor

EDGE = 100.0


@pytest.fixture
def processor():
    with patch.object(image_processor.GPUDevice, "get") as gpu:
        gpu.return_value.is_available = False
        yield ImageProcessor()


def _photo(h=400, w=600) -> np.ndarray:
    photo = np.random.default_rng(1).normal(0.3, 0.002, (h, w, 3)).astype(np.float32)
    photo[100:104, 200:204] = 0.02  # dust blocks the light
    return photo


def _config(**geometry) -> WorkspaceConfig:
    config = WorkspaceConfig()
    return replace(config, geometry=replace(config.geometry, **geometry), retouch=replace(config.retouch, dust_remove=True))


@pytest.mark.parametrize(
    "geometry, size",
    [
        ({}, (67, 100)),
        ({"crop_rect": (0.25, 0.25, 0.75, 0.75)}, (133, 200)),
        # Turned, the crop's long edge is half of the photo's short one.
        ({"rotation": 1, "crop_rect": (0.0, 0.0, 0.5, 0.25)}, (200, 300)),
    ],
)
def test_the_print_has_the_size_asked_for(processor, geometry, size):
    small = processor.proof_source(_photo(), _config(**geometry), "f", EDGE).pixels
    assert small.shape == (*size, 3) and small.dtype == np.float32


def test_a_photo_that_is_no_larger_than_the_print_stays_as_it_is(processor):
    assert processor.proof_source(_photo(), _config(crop_rect=(0.4, 0.4, 0.5, 0.5)), "f", 600.0) is None


def test_a_crop_smaller_than_the_print_keeps_its_size(processor):
    """The photo comes back repaired, so that its window is cut from the pixels that the canvas shows."""
    photo, config = _photo(), _config(crop_rect=(0.3, 0.2, 0.4, 0.3))
    baked, _, settings, window = processor.proof_source(photo, config, "f", EDGE)
    assert baked.shape == photo.shape and not np.array_equal(baked, photo) and settings == config
    assert np.array_equal(window.pixels, baked[window.y :, window.x :][: window.pixels.shape[0], : window.pixels.shape[1]])


@pytest.mark.parametrize("rotation", [0, 1, 2, 3])
def test_the_window_is_the_crop_and_what_the_effects_read_around_it(rotation):
    photo, crop = _photo(), (0.4, 0.4, 0.6, 0.6)
    turned = np.rot90(photo, rotation)
    h, w = turned.shape[:2]
    config = _config(crop_rect=crop, rotation=rotation)
    window = crop_window(photo, config)
    top, left = round(0.4 * h) - TILE_HALO, round(0.4 * w) - TILE_HALO
    assert (window.x, window.y) == (left, top)
    assert window.pixels.shape == (round(0.2 * h) + 2 * TILE_HALO, round(0.2 * w) + 2 * TILE_HALO, 3)
    assert np.array_equal(window.pixels, turned[top:, left:][: window.pixels.shape[0], : window.pixels.shape[1]])


def test_a_wide_effect_widens_the_window():
    photo = np.zeros((1000, 1000, 3), np.float32)
    config = _config(crop_rect=(0.45, 0.45, 0.55, 0.55))
    glowing = replace(config, lab=replace(config.lab, glow_amount=0.5))
    assert crop_window(photo, config).pixels.shape[0] == 100 + 2 * TILE_HALO
    assert crop_window(photo, glowing).pixels.shape[0] == 100 + 2 * (glow_reach_px((1000, 1000)) + 1)
    # The Mackie lines blur what the glow left, so they read further out than either.
    lines = replace(
        glowing,
        process=replace(config.process, process_mode=ProcessMode.BW),
        altproc=replace(config.altproc, alt_process=AltProcess.SABATTIER),
    )
    line_reach = len(gaussian_kernel_1d(line_sigma_px(lines.altproc.sabattier_agitation, (1000, 1000)))) // 2 + 1
    assert crop_window(photo, lines).pixels.shape[0] == 100 + 2 * (glow_reach_px((1000, 1000)) + 1 + line_reach)


def test_no_window_where_it_would_save_little_or_change_the_print():
    photo, tight = _photo(), _config(crop_rect=(0.4, 0.4, 0.6, 0.6))
    assert crop_window(photo, tight) is not None
    assert crop_window(photo, _config()) is None
    assert crop_window(photo, _config(crop_rect=(0.1, 0.1, 0.9, 0.9))) is None
    # Local contrast maps the tones of the whole photo, and Auto Masking reads its grain.
    for lab in (dict(clahe_strength=0.3), dict(sharpen=0.5, sharpen_auto_masking=True)):
        assert crop_window(photo, replace(tight, lab=replace(tight.lab, **lab))) is None
    assert crop_window(photo, replace(tight, lab=replace(tight.lab, sharpen=0.0, sharpen_auto_masking=True))) is not None


def test_sharpening_keeps_its_size_on_the_photo(processor):
    config = replace(_config(), lab=replace(WorkspaceConfig().lab, sharpen=1.0, sharpen_radius=3.0))
    whole = processor.proof_source(_photo(), config, "f", EDGE)
    tight = processor.proof_source(_photo(), replace(config, geometry=replace(config.geometry, crop_rect=(0.3, 0.2, 0.4, 0.3))), "f", EDGE)
    assert whole.settings.lab.sharpen_radius == pytest.approx(3.0 * EDGE / 600) and tight.settings.lab.sharpen_radius == 3.0


@pytest.mark.parametrize("found, crop", [("resolve_meter_rect", False), ("resolve_autocrop_rect", True)])
def test_the_crop_and_the_metering_area_are_found_on_the_photo_itself(processor, found, crop):
    """The first round can come before the canvas's first render has frozen them. Rounded, the small copy has
    another aspect, which is part of what the area is stored for."""
    photo, rect = _photo(400, 602), (0.1, 0.2, 0.8, 0.9)
    with patch.object(image_processor, found, return_value=rect) as find:
        source = processor.proof_source(photo, _config(crop_from_auto=crop), "f", EDGE)
        processor.run_pipeline(
            source.pixels,
            source.settings,
            source.name,
            render_size_ref=EDGE,
            prefer_gpu=False,
            readback_metrics=False,
            skip_flatfield=True,
            source_baked=True,
        )
    assert [call.args[0].shape for call in find.call_args_list] == [photo.shape]
    assert (source.settings.geometry.crop_rect if crop else source.settings.process.meter_rect) == rect
    assert f"{602 / 400:.2f}" != f"{source.pixels.shape[1] / source.pixels.shape[0]:.2f}" or crop


def test_what_the_repairs_did_is_in_the_name(processor):
    """The readings of a print are kept under it."""
    photo, config = _photo(), _config()
    names = set()
    for ir_dust_remove, planes in ((False, {}), (False, {"ir_buffer": photo[..., 0]}), (True, {"ir_buffer": photo[..., 0]})):
        retouch = replace(config.retouch, ir_dust_remove=ir_dust_remove)
        names.add(processor.proof_source(photo, replace(config, retouch=retouch), "f", EDGE, **planes).name)
    assert len(names) == 2


def test_the_small_copy_has_a_name_of_its_own(processor):
    """A drag's stand-in can have its size, and would take its pixels."""
    photo, config = _photo(), _config()
    source = processor.proof_source(photo, config, "f", EDGE)
    keys = image_processor._bake_keys("f", config, config.process.demosaic_preview, False)
    assert source.name not in ("f", *keys)


def test_the_repairs_run_once_at_full_size(processor):
    """The frame on the canvas has them, and needs them again when the view closes."""
    photo, config = _photo(), _config()
    render = dict(render_size_ref=EDGE, prefer_gpu=False, readback_metrics=False)
    with patch.object(image_processor, "detect_luma_score", wraps=image_processor.detect_luma_score) as detect:
        processor.run_pipeline(photo, config, "f", **render)
        small = processor.proof_source(photo, config, "f", EDGE).pixels
        processor.run_pipeline(small, config, "f proof", skip_flatfield=True, source_baked=True, **render)
        processor.run_pipeline(photo, config, "f", **render)
    assert detect.call_count == 1
    dusty = processor.proof_source(photo, replace(config, retouch=replace(config.retouch, dust_remove=False)), "f", EDGE)
    assert not np.array_equal(small, dusty.pixels)
