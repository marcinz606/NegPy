"""Fine Rotation, distortion, Tilt and Swing keep the print's fine detail; the meters keep the resample they had."""

import gc
import math
import weakref
from dataclasses import replace
from unittest.mock import patch

import negpy_core
import numpy as np
import pytest
import wgpu

from negpy.domain.interfaces import PipelineContext
from negpy.domain.models import WorkspaceConfig
from negpy.features.exposure.normalization import downsample_for_meters
from negpy.features.geometry.logic import (
    _unwarp_point,
    apply_fine_rotation,
    apply_keystone,
    apply_radial_distortion,
    is_warped,
    warp_window,
)
from negpy.features.geometry.models import GeometryConfig
from negpy.features.geometry.processor import GeometryProcessor
from negpy.features.process.models import ProcessMode
from negpy.infrastructure.gpu.device import GPUDevice
from negpy.kernel.image.logic import apply_geometry_orientation
from negpy.kernel.system.config import render_scale_factor
from negpy.services.rendering.engine import DarkroomEngine

WARPS = {
    "turn": {"fine_rotation": 3.0},
    "distortion": {"distortion_k1": 0.05},
    "tilt": {"converge_v": 4.0, "converge_h": -2.0},
    "all": {"fine_rotation": -2.0, "distortion_k1": 0.03, "converge_v": 3.0},
}
warps = pytest.mark.parametrize("warp", WARPS.values(), ids=WARPS.keys())
gpu_only = pytest.mark.skipif(not GPUDevice.get().is_available, reason="GPU not available")


def _grain(h: int = 240, w: int = 330) -> np.ndarray:
    return np.random.default_rng(5).uniform(0.05, 0.6, (h, w, 3)).astype(np.float32)


def _lamps() -> np.ndarray:
    """Lamps one and two pixels wide, as bright as the sensor reads, on nearly opaque film."""
    img = np.full((201, 261, 3), 0.004, np.float32)
    img[20::40, 20::40] = 1.0
    img[40::40, 40::40] = img[41::40, 40::40] = 1.0
    return img


def _chain(img: np.ndarray, g: GeometryConfig) -> np.ndarray:
    turned = apply_radial_distortion(apply_fine_rotation(img, g.fine_rotation), g.distortion_k1)
    return apply_keystone(turned, g.converge_v, g.converge_h)


def _config(**geometry) -> WorkspaceConfig:
    config = WorkspaceConfig()
    return replace(config, geometry=replace(config.geometry, **geometry))


@pytest.mark.parametrize("cycles, least, bilinear", [(0.2, 0.98, 0.88), (0.3, 0.86, 0.76)])
def test_a_turn_keeps_fine_lines(cycles, least, bilinear):
    x = np.arange(400, dtype=np.float32)
    lines = np.repeat((0.5 + 0.4 * np.sin(2 * math.pi * cycles * x))[None], 300, axis=0).astype(np.float32)
    g = GeometryConfig(fine_rotation=3.0)

    def kept(img: np.ndarray) -> float:
        return float(img[80:-80, 80:-80].std() / lines[80:-80, 80:-80].std())

    assert kept(warp_window(lines, g)) > least
    assert kept(_chain(lines, g)) < bilinear


@warps
def test_a_small_bright_or_dark_spot_gets_no_halo(warp):
    """Bicubic alone reaches below zero beside a lamp, which the density stage prints as a ring."""
    lamps = _lamps()
    for img in (lamps, 1.004 - lamps):
        out = warp_window(img, GeometryConfig(**warp))
        assert out.min() >= img.min() and out.max() <= img.max()
        assert out.std() > 0.5 * img.std()


@warps
def test_the_picture_stays_in_place(warp):
    g = GeometryConfig(**warp)
    h, w = 240, 330
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    out = warp_window(np.stack([x, y], axis=-1), g)
    for px, py in ((60, 50), (165, 120), (270, 190), (70, 200)):
        assert out[py, px] == pytest.approx(_unwarp_point(px, py, g, w, h), abs=0.1)


@pytest.mark.parametrize("size", [(240, 330), (241, 331)], ids=str)
def test_the_warps_are_about_the_middle(size):
    """So a photo that mirrors itself still does."""
    img = _grain(*size)
    around, across, down = np.s_[::-1, ::-1], np.s_[:, ::-1], np.s_[::-1]
    for mirror, warp in (
        (around, {"fine_rotation": 40.0, "distortion_k1": 0.05}),
        (across, {"distortion_k1": -0.05, "converge_v": 6.0}),
        (down, {"converge_h": 6.0}),
    ):
        out = warp_window(img + img[mirror], GeometryConfig(**warp))
        assert float(np.percentile(np.abs(out - out[mirror]), 99)) < 3e-3


@warps
def test_a_part_has_the_bits_of_the_whole(warp):
    img, g = _grain(), GeometryConfig(**warp)
    whole = warp_window(img, g)
    scratch = np.full(img.size, np.nan, np.float32)
    for x1, y1, x2, y2 in ((0, 0, 330, 240), (64, 32, 200, 180), (300, 200, 330, 240)):
        part = warp_window(img, g, (x1, y1, x2, y2), scratch)
        assert np.shares_memory(part, scratch)
        np.testing.assert_array_equal(part, whole[y1:y2, x1:x2])
        np.testing.assert_array_equal(warp_window(img, g, (x1, y1, x2, y2)), part)
    np.testing.assert_array_equal(warp_window(img[..., 0], g), whole[..., 0])
    np.testing.assert_array_equal(warp_window(img[..., [0, 1, 2, 0]], g), whole[..., [0, 1, 2, 0]])


def test_without_a_warp_the_photo_is_not_resampled():
    img = _grain()
    for g in (GeometryConfig(), GeometryConfig(rotation=1, flip_horizontal=True)):
        assert not is_warped(g)
        assert np.shares_memory(warp_window(img, g), img)
        assert downsample_for_meters(img, 1600, g) is img
        context = PipelineContext(original_size=(240, 330), scale_factor=1.0)
        GeometryProcessor(GeometryConfig(fine_rotation=1.0), sharp=True, meter_size=1600).process(img, context)
        assert context.metered is not None
        turned = GeometryProcessor(g, sharp=True, meter_size=1600).process(img, context)
        np.testing.assert_array_equal(turned, GeometryProcessor(g).process(img, context))
        assert context.metered is None


@warps
@pytest.mark.parametrize("size", [None, 1600, 165, 200, 97], ids=str)
def test_the_meters_read_the_bilinear_frame(warp, size):
    """165 is half the frame, which `resize_area` averages with other rounding."""
    img, g = _grain(), GeometryConfig(**warp)
    np.testing.assert_array_equal(downsample_for_meters(img, size, g), downsample_for_meters(_chain(img, g), size))


@warps
def test_only_a_picture_is_sharp(warp):
    """The roll's readings and the detectors go by the default."""
    img, g = _grain(), GeometryConfig(**warp)
    context = PipelineContext(original_size=(240, 330), scale_factor=1.0)
    np.testing.assert_array_equal(GeometryProcessor(g).process(img, context), _chain(img, g))
    np.testing.assert_array_equal(GeometryProcessor(g, sharp=True).process(img, context), warp_window(img, g))
    assert context.metered is None


def test_the_cpu_engine_meters_a_large_photo_at_the_preview_size():
    config = _config(**WARPS["all"])
    img = _grain(1100, 1700)
    context = PipelineContext(original_size=(1100, 1700), scale_factor=1.0)
    DarkroomEngine().process(img, config, "s", context)
    np.testing.assert_array_equal(context.metered, downsample_for_meters(_chain(img, config.geometry), 1600))


@warps
@pytest.mark.parametrize("process_mode", [ProcessMode.C41, ProcessMode.E6])
def test_a_print_keeps_its_readings(warp, process_mode):
    config = _config(**warp)
    config = replace(config, process=replace(config.process, process_mode=process_mode))
    img = _grain()

    def readings(reads) -> dict:
        context = PipelineContext(original_size=(240, 330), scale_factor=1.0, process_mode=process_mode)
        with patch("negpy.features.geometry.processor.warp_window", reads):
            DarkroomEngine().process(img, config, "s", context)
        names = ("metered_anchor", "textural_range", "shadow_point", "highlight_point", "neutral_axis_refs", "scan_clip_fractions")
        bounds = context.metrics.get("final_bounds")
        return {n: context.metrics.get(n) for n in names} | {"bounds": bounds and (bounds.floors, bounds.ceils)}

    before, now = readings(_chain), readings(warp_window)
    assert before["metered_anchor"] is not None
    assert now == before


@gpu_only
@warps
@pytest.mark.parametrize("scene", [_grain, _lamps])
def test_both_engines_and_the_tiles_draw_the_same_detail(warp, scene):
    from negpy.services.rendering import gpu_engine

    img, config = scene(), _config(**warp)
    scale = render_scale_factor(img.shape)
    engine = gpu_engine.GPUEngine()
    try:
        texture, _ = engine.process_to_texture(img, config, scale_factor=scale, apply_layout=False, readback_metrics=False)
        direct = engine._readback_downsampled(texture)
        whole, _ = engine._process_tiled(img, config, scale_factor=scale)
        with patch.object(gpu_engine, "TILE_SIZE", 96):
            tiled, _ = engine._process_tiled(img, config, scale_factor=scale)
    finally:
        engine.destroy_all()
    np.testing.assert_allclose(tiled, whole, atol=5e-3)
    assert float(np.abs(tiled - whole).mean()) < 1e-5
    cpu = DarkroomEngine().process(img, config, "s")
    for other in (cpu, tiled):
        assert float(np.abs(other - direct).mean()) < 1e-3
        assert float(np.percentile(np.abs(other - direct), 99)) < 0.01


@gpu_only
def test_an_edit_of_a_large_photo_warps_its_meter_frame_once():
    from negpy.services.rendering import gpu_engine

    img, turned = _grain(), _config(**WARPS["all"])
    lighter = replace(turned, exposure=replace(turned.exposure, density=turned.exposure.density + 0.2))
    cropped = replace(turned, geometry=replace(turned.geometry, crop_rect=(0.1, 0.1, 0.9, 0.9)))
    flipped = replace(turned, geometry=replace(turned.geometry, flip_vertical=True))
    # The photo, its edit, and whether the meters' frame is warped again.
    steps = (
        (img, turned, True),
        (img, lighter, False),
        (img, cropped, False),
        (img, flipped, True),
        (img, _config(fine_rotation=1.0), True),
        (img, _config(), False),
        (img[:, ::-1].copy(), _config(fine_rotation=1.0), True),
        (img, _config(fine_rotation=1.0), True),
    )
    engine = gpu_engine.GPUEngine()
    try:
        for photo, config, warps_again in steps:
            with patch.object(gpu_engine, "downsample_for_meters", side_effect=downsample_for_meters) as shrink:
                print_, metrics = engine._process_tiled(photo, config, scale_factor=1.0)
            assert any(len(call.args) == 3 for call in shrink.call_args_list) == warps_again
            fresh_engine = gpu_engine.GPUEngine()
            try:
                fresh, fresh_metrics = fresh_engine._process_tiled(photo, config, scale_factor=1.0)
            finally:
                fresh_engine.destroy_all()
            np.testing.assert_array_equal(print_, fresh)
            assert metrics["metered_anchor"] == fresh_metrics["metered_anchor"]
    finally:
        engine.destroy_all()


@gpu_only
def test_the_kept_meter_frame_follows_the_photo_and_each_warp():
    from negpy.services.rendering import gpu_engine

    engine = gpu_engine.GPUEngine()
    photo = _grain()
    first = GeometryConfig(fine_rotation=1.0, distortion_k1=0.02, converge_v=2.0, converge_h=1.0)

    def assert_right(img: np.ndarray, g: GeometryConfig) -> None:
        turned = apply_geometry_orientation(img, g.rotation, g.flip_horizontal, g.flip_vertical)
        size = gpu_engine.APP_CONFIG.preview_render_size
        np.testing.assert_array_equal(engine._meter_frame(img, turned, g), downsample_for_meters(turned, size, g))

    try:
        for change in (
            {"rotation": 2},
            {"flip_horizontal": True},
            {"flip_vertical": True},
            {"fine_rotation": 2.0},
            {"distortion_k1": 0.03},
            {"converge_v": 3.0},
            {"converge_h": 2.0},
        ):
            assert_right(photo, first)
            assert_right(photo, replace(first, **change))
        with patch.object(gpu_engine, "APP_CONFIG", replace(gpu_engine.APP_CONFIG, preview_render_size=150)):
            assert_right(photo, replace(first, converge_h=2.0))
        assert_right(_lamps(), first)
        assert_right(photo, first)
        freed = weakref.ref(photo)
        del photo
        gc.collect()
        assert freed() is None
        engine.cleanup()
        assert engine._warped_meters is None
    finally:
        engine.destroy_all()


def _drawn(img: np.ndarray, config: WorkspaceConfig) -> np.ndarray:
    """What the geometry shader writes."""
    from negpy.services.rendering.gpu_engine import GPUEngine

    pooled = GPUEngine._get_intermediate_texture

    def readable(self, w, h, usage, label):
        return pooled(self, w, h, usage | wgpu.TextureUsage.COPY_SRC, label)

    engine = GPUEngine()
    try:
        with patch.object(GPUEngine, "_get_intermediate_texture", readable):
            engine.process_to_texture(img, config, scale_factor=1.0, apply_layout=False, readback_metrics=False)
        return next(t for key, t in engine._tex_cache.items() if key[3] == "geom").readback()[:, :, :3]
    finally:
        engine.destroy_all()


@gpu_only
@warps
@pytest.mark.parametrize("size", [(240, 330), (241, 331)], ids=str)
def test_the_shader_warps_as_the_core(warp, size):
    """The core takes steps of 1/1024 pixel. A point that they move over the border of a pixel gets other limits."""
    img = _grain(*size)
    apart = np.abs(_drawn(img, _config(**warp)) - warp_window(img, GeometryConfig(**warp)))
    assert float(np.percentile(apart, 99.9)) < 1e-3
    assert (apart > 2e-3).mean() < 3e-4


@gpu_only
def test_the_shader_copies_a_quarter_turn():
    img = _grain()
    drawn = _drawn(img, _config(rotation=1, flip_horizontal=True))
    np.testing.assert_allclose(drawn, apply_geometry_orientation(img, 1, True, False), atol=1e-4)


def test_straighten_refuses_a_wrong_target():
    img = _grain()
    args = (img, np.eye(3), (1.0, 0.0), (1.0, 0.0))
    with pytest.raises(ValueError):
        negpy_core.straighten(*args, (0, 0, 10, 10), np.zeros((10, 11, 3), np.float32))
    with pytest.raises(ValueError):
        negpy_core.straighten(*args, (5, 5, 5, 10))
