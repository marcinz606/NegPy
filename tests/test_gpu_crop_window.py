"""A print of a tight crop drawn from the crop alone: the pixels of the whole photo's print."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from negpy.domain.models import WorkspaceConfig
from negpy.features.altprocess.models import AltProcess
from negpy.features.lab.models import SharpenMethod
from negpy.features.local.models import LocalMask, MaskKey
from negpy.features.process.models import ProcessMode
from negpy.infrastructure.gpu.device import GPUDevice
from negpy.infrastructure.gpu.resources import GPUTexture
from negpy.services.rendering import gpu_engine
from negpy.services.rendering.gpu_engine import GPUEngine, crop_window
from negpy.services.rendering.image_processor import ImageProcessor

pytestmark = pytest.mark.skipif(not GPUDevice.get().is_available, reason="GPU not available")

H, W = 800, 1200
CROP = (0.31, 0.22, 0.71, 0.63)
DODGE = LocalMask(vertices=((0.35, 0.3), (0.6, 0.28), (0.62, 0.55), (0.4, 0.5)), stops=1.0, feather=0.02)
# A camera, so that a faded slide has a white to measure.
CAMERA = dict(cam_xyz=[[0.75, -0.25, -0.08], [-0.45, 1.2, 0.27], [-0.09, 0.2, 0.6]], camera_wb=[2.1, 1.0, 1.6, 1.0])
FADED = dict(fade_ratio_r=0.95, fade_ratio_g=0.7, fade_ratio_b=0.8, fade_white_anchor=True, fade_crossover=0.5)
PLANES = dict(contrast_mask_strength=1.0, diffusion=1.0)


@pytest.fixture(scope="module")
def photo() -> np.ndarray:
    """A negative with soft shapes, bright spots for the glow and nothing finer than a turn can resample."""
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    waves = 0.5 + 0.2 * np.sin(x / 37.0) * np.cos(y / 29.0) + 0.2 * np.sin((x + 2 * y) / 90.0)
    spots = np.exp(-(((x % 150) - 75) ** 2 + ((y % 130) - 65) ** 2) / 60.0)
    light = 0.06 + 0.3 * waves - 0.05 * spots
    return np.stack([light, 0.6 * light, 0.35 * light + 0.01 * waves], axis=2).astype(np.float32)


@pytest.fixture
def processor():
    processor = ImageProcessor()
    yield processor
    processor.destroy_all()


def _config(crop=CROP, mode=ProcessMode.C41, **parts) -> WorkspaceConfig:
    config = WorkspaceConfig()
    config = replace(config, process=replace(config.process, process_mode=mode), geometry=replace(config.geometry, crop_rect=crop))
    for name, fields in parts.items():
        config = replace(config, **{name: replace(getattr(config, name), **fields)})
    return config


def _print(processor, photo, config, window=None, name="f") -> np.ndarray:
    result, _ = processor.run_pipeline(
        photo,
        config,
        name,
        render_size_ref=float(W),
        readback_metrics=False,
        skip_flatfield=True,
        source_baked=True,
        window=window,
        **CAMERA,
    )
    assert isinstance(result, GPUTexture)  # a failure falls back to the CPU
    return np.asarray(result.readback())[:, :, :3] * 255.0


@pytest.mark.parametrize(
    "config",
    [
        _config(),
        _config(crop=(0.0, 0.0, 0.4, 0.45)),
        _config(crop=(0.6, 0.55, 1.0, 1.0), finish=dict(vignette_stops=1.0, border_size=1.0, carrier_width=2.0)),
        _config(geometry=dict(rotation=3, flip_horizontal=True, autocrop_offset=6)),
        _config(geometry=dict(fine_rotation=2.3, converge_v=4.0, distortion_k1=0.03)),
        _config(crop=(0.0, 0.0, 0.45, 0.45), geometry=dict(distortion_k1=-0.15)),
        # Turned out of the frame and tilted back in: a second warp cannot find these pixels any more.
        _config(crop=(0.0, 0.55, 0.3, 0.9), geometry=dict(fine_rotation=-10.0, converge_v=14.0)),
        _config(crop=(0.7, 0.6, 1.0, 1.0), geometry=dict(rotation=1, flip_vertical=True, fine_rotation=8.0, converge_h=-9.0)),
        _config(process=dict(analysis_rect=(0.02, 0.02, 0.2, 0.3))),
        _config(lab=dict(glow_amount=1.0, halation_strength=1.0)),
        _config(lab=dict(sharpen=1.0, sharpen_radius=3.0, sharpen_method=SharpenMethod.RL)),
        _config(exposure=PLANES),
        _config(exposure=PLANES, geometry=dict(rotation=1, fine_rotation=1.5)),
        _config(local=dict(masks=(DODGE, replace(DODGE, key=MaskKey.HIGHLIGHTS), replace(DODGE, stops=-0.5, magenta=0.5)))),
        _config(local=dict(masks=(DODGE,)), geometry=dict(rotation=1, fine_rotation=2.0)),
        _config(mode=ProcessMode.BW, altproc=dict(alt_process=AltProcess.SABATTIER, sabattier_agitation=0.0)),
        _config(mode=ProcessMode.E6),
        _config(mode=ProcessMode.E6, process=FADED),
    ],
    ids="plain corner paper turned warped distorted edge edge-turned analysis glow sharpen planes planes-turned masks masks-turned lines slide faded".split(),
)
def test_the_window_prints_what_the_whole_photo_does(processor, photo, config):
    window = crop_window(photo, config)
    assert window is not None and window.pixels.shape[0] * window.pixels.shape[1] * 2 <= H * W
    # The second print starts from the stages that the first one left.
    versions = [replace(config, exposure=replace(config.exposure, density=config.exposure.density + d)) for d in (0.0, 0.2)]
    whole = [_print(processor, photo, version) for version in versions]
    # Under a name of its own, or it would take the readings that the whole photo left.
    drawn = [_print(processor, photo, version, window, name="g") for version in versions]
    assert not np.array_equal(*whole)
    # The CPU warps the window, and rounds the positions that the shader does not.
    warped = any((config.geometry.fine_rotation, config.geometry.distortion_k1))
    for a, b in zip(whole, drawn):
        off = np.abs(a - b)
        assert a.shape == b.shape and off.max() < (2.5 if warped else 0.5) and off.mean() < 0.1


def test_a_moved_crop_of_the_same_size_prints_its_own_part(processor, photo):
    masks = dict(local=dict(masks=(DODGE,)))
    for crop in (CROP, (0.41, 0.32, 0.81, 0.73)):
        config = _config(crop=crop, **masks)
        got = _print(processor, photo, config, crop_window(photo, config))
    fresh = ImageProcessor()
    assert np.abs(got - _print(fresh, photo, config)).max() < 0.5
    fresh.destroy_all()


def test_a_smaller_window_at_the_same_place_takes_nothing_from_a_wider_one(processor, photo):
    """In the corner of the photo both start at 0, 0."""
    corner = _config(crop=(0.0, 0.0, 0.4, 0.45))
    glowing = replace(corner, lab=replace(corner.lab, glow_amount=1.0))
    _print(processor, photo, glowing, crop_window(photo, glowing))
    got = _print(processor, photo, corner, crop_window(photo, corner))
    fresh = ImageProcessor()
    assert np.abs(got - _print(fresh, photo, corner)).max() < 0.5
    fresh.destroy_all()


def test_a_turn_under_the_same_crop_prints_the_turned_photo(processor, photo):
    for angle in (0.0, 3.0):
        config = _config(geometry=dict(fine_rotation=angle))
        got = _print(processor, photo, config, crop_window(photo, config))
    fresh = ImageProcessor()
    assert np.abs(got - _print(fresh, photo, config)).max() < 2.5
    fresh.destroy_all()


def test_a_window_of_another_crop_is_not_used(processor, photo):
    config, other = _config(), _config(crop=(0.2, 0.2, 0.6, 0.6))
    want = _print(processor, photo, config)
    assert np.array_equal(_print(processor, photo, config, crop_window(photo, other)), want)


def test_a_crop_of_a_photo_past_the_tiling_limit_is_drawn_without_tiles(processor, photo):
    config = _config()
    with (
        patch.object(gpu_engine, "TILING_THRESHOLD_PX", H * W // 2),
        patch.object(GPUEngine, "_process_tiled", side_effect=AssertionError("tiled")),
    ):
        _print(processor, photo, config, crop_window(photo, config))
