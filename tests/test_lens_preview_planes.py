"""A lens-corrected preview streams its rows into the preview planes. The result must equal the
separate steps, a frame in float32, `remap` channel by channel, then the two downsamples, bit for bit."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

import negpy_core
from negpy.features.lens.logic import _applied, apply_lens, corrected_rows, fill_scale
from negpy.features.lens.models import LensCorrections, LensMetadata
from negpy.features.lens.warps import PanasonicWarp, RectilinearWarp, SonyWarp
from negpy.features.retouch import logic as retouch
from negpy.features.retouch.logic import downsample_ir, preview_planes_of_rows
from negpy.kernel.image.logic import apply_exif_orientation, uint16_to_float32
from negpy.services.assets.half_frame import slice_half
from negpy.services.rendering import preview_manager as pm

SONY = SonyWarp((0, 40, 160, 420, 800, 1300), (0, 60, 90, 200, 310, 500), (0, -50, -120, -180, -300, -420))
SONY_PINCUSHION = SonyWarp((0, -30, -190, -500, -900, -1500))
PANASONIC = PanasonicWarp(1.0, -0.04, 0.02, -0.005)
MID = (1.01, -0.03, 0.01, 0.0, 0.0005, -0.0004)
RECTILINEAR = RectilinearWarp(((1.0103, -0.0301, 0.01, 0.0, 0.0005, -0.0004), MID, (1.0098, -0.0299, 0.01, 0.0, 0.0005, -0.0004)))
LENSES = {
    "sony": (SONY,),
    "sony, outward": (SONY_PINCUSHION,),
    "panasonic": (PANASONIC,),
    "rectilinear": (RECTILINEAR,),
    "one plane, then three": (RectilinearWarp((MID,)), RECTILINEAR),
}
BOTH, DISTORTION, CA = LensCorrections(True, True), LensCorrections(True, False), LensCorrections(False, True)


def _frame(h: int, w: int) -> np.ndarray:
    rng = np.random.default_rng(h * 31 + w)
    rgb = rng.integers(0, 65536, size=(h, w, 3), dtype=np.uint16)
    # Hard edges, where bicubic undershoots below zero.
    rgb[h // 3 : h // 2] = np.where(np.arange(w)[:, None] // 5 % 2, 65535, 0)
    return rgb


def _separate(img: np.ndarray, lens: LensMetadata, orientation: int, corrections: LensCorrections) -> np.ndarray:
    """The correction as separate planes of a float32 frame."""
    source = np.ascontiguousarray(apply_exif_orientation(img, {6: 8, 8: 6}.get(orientation, orientation)))
    applied = _applied(lens, corrections)
    last = replace(lens, fill_scale=fill_scale(lens, source.shape, corrections))
    for i, warp in enumerate(applied):
        result = np.empty_like(source)
        for channel in range(3):
            plane = np.ascontiguousarray(source[..., channel])
            for start in range(0, len(source), 256):
                stop = min(start + 256, len(source))
                maps = warp.remap(last if i == len(applied) - 1 else lens, source.shape, start, stop, channel, corrections)
                result[start:stop, :, channel] = negpy_core.remap(plane, *maps, "cubic")
        source = np.maximum(result, 0.0)
    return np.ascontiguousarray(apply_exif_orientation(source, orientation))


def _same(a: np.ndarray, b: np.ndarray) -> None:
    assert a.dtype == b.dtype == np.float32 and a.shape == b.shape
    # Adding 0 makes a -0 the 0 it equals.
    np.testing.assert_array_equal((a + 0.0).view(np.uint32), (b + 0.0).view(np.uint32))


@pytest.mark.parametrize("corrections", [BOTH, DISTORTION, CA], ids=["both", "distortion", "ca"])
@pytest.mark.parametrize("name", LENSES)
def test_the_correction_equals_separate_planes(name, corrections):
    lens = LensMetadata(warps=LENSES[name])
    rgb = _frame(601, 403)
    x = uint16_to_float32(rgb)
    for orientation in (1, 6):
        want = _separate(x, lens, orientation, corrections)
        _same(uint16_to_float32(apply_lens(rgb, lens, orientation, corrections)), want)
        _same(apply_lens(x, lens, orientation, corrections), want)


@pytest.mark.parametrize("warp", [SONY, PANASONIC], ids=["sony", "panasonic"])
@pytest.mark.parametrize("by_blocks", [False, True])
@pytest.mark.parametrize("dims", [(301, 200), (149, 101), (134, 201), (403, 600)])
@pytest.mark.parametrize("window", [(0, 603, 0, 402), (13, 590, 7, 391), (256, 512, 0, 402), (300, 555, 100, 300)])
def test_planes_of_streamed_rows_equal_the_separate_steps(monkeypatch, window, dims, by_blocks, warp):
    lens = LensMetadata(warps=(warp,))
    rgb = _frame(603, 402)
    top, bottom, left, right = window
    h, w = bottom - top, right - left
    dims = (min(dims[0], w), min(dims[1], h))
    if by_blocks:
        monkeypatch.setattr(retouch, "_IR_DOWNSAMPLE_WORK_BYTES", h * w * 3)
    got = preview_planes_of_rows(corrected_rows(rgb, lens, BOTH, window), (h, w), dims)
    part = np.ascontiguousarray(_separate(uint16_to_float32(rgb), lens, 1, BOTH)[top:bottom, left:right])
    assert got is not None
    _same(got[0], negpy_core.resize_area(part, dims))
    _same(got[1], downsample_ir(part, 0, dims=dims))


def test_a_window_does_not_move_the_map_blocks(monkeypatch):
    """Panasonic's map can depend on the rows solved with it, so they stay the frame's 256."""
    blocks = []
    remap = PanasonicWarp.remap
    monkeypatch.setattr(PanasonicWarp, "remap", lambda self, lens, shape, *a: blocks.append(a[:2]) or remap(self, lens, shape, *a))
    lens = LensMetadata(warps=(PANASONIC,))
    rgb = _frame(603, 402)
    fill_scale(lens, rgb.shape, BOTH)  # reads single rows, and is cached
    blocks.clear()
    assert sum(len(rows) for rows in corrected_rows(rgb, lens, BOTH, (300, 555, 100, 300))) == 255
    assert blocks == [(256, 512), (512, 603)]


@pytest.mark.parametrize("by_blocks", [False, True])
@pytest.mark.parametrize("dims", [(55, 41), (40, 33), (99, 198), (16, 9), (97, 131)])
def test_rows_come_in_blocks_of_any_height(monkeypatch, dims, by_blocks):
    """Down to fewer rows than one output row reads."""
    rgb = _frame(198, 99)
    x = uint16_to_float32(rgb)
    if by_blocks:
        monkeypatch.setattr(retouch, "_IR_DOWNSAMPLE_WORK_BYTES", rgb.size)
    want = negpy_core.resize_area(x, dims), downsample_ir(x, 0, dims=dims)
    rng = np.random.default_rng(dims[0])
    for tallest in (1, 2, 7, 60):
        cuts = np.cumsum(rng.integers(1, tallest + 1, len(x)))
        got = preview_planes_of_rows(np.split(x, cuts[cuts < len(x)]), x.shape[:2], dims)
        assert got is not None
        _same(got[0], want[0])
        _same(got[1], want[1])


def test_a_flat_field_reads_uint16_over_65535(monkeypatch):
    from negpy.features.flatfield import logic
    from negpy.features.flatfield.models import FlatFieldConfig

    rgb = _frame(20, 30)
    gain = np.random.default_rng(0).uniform(0.8, 1.4, (10, 15, 3)).astype(np.float32)
    monkeypatch.setattr(logic, "_resolve", lambda _: SimpleNamespace(gain=gain, sensor_layout=False))
    config = FlatFieldConfig(apply=True, profile_id="p")
    _same(logic.apply_flatfield(rgb, config, orientation=1), logic.apply_flatfield(uint16_to_float32(rgb), config, orientation=1))
    assert logic.apply_flatfield(rgb, FlatFieldConfig(), orientation=1) is rgb


def test_rows_must_fit_the_image():
    planes = negpy_core.PreviewPlanes((8, 8), (3, 3), 3, False)
    planes.add(np.zeros((5, 8, 3), np.float32))
    with pytest.raises(ValueError, match="missing"):
        planes.finish()
    with pytest.raises(ValueError, match="fit"):
        planes.add(np.zeros((4, 8, 3), np.float32))
    with pytest.raises(ValueError, match="whole"):
        planes.add(np.zeros((8, 8, 3), np.uint16))
    assert preview_planes_of_rows([], (8, 8), (9, 3)) is None
    # One whole uint16 image or float32 blocks, never both.
    planes = negpy_core.PreviewPlanes((8, 8), (3, 3), 3, False)
    planes.add(np.zeros((1, 8, 3), np.float32))
    with pytest.raises(ValueError, match="whole"):
        planes.add(np.zeros((8, 8, 3), np.uint16))
    planes = negpy_core.PreviewPlanes((8, 8), (3, 3), 3, False)
    planes.add(np.zeros((8, 8, 3), np.uint16))
    with pytest.raises(ValueError, match="fit"):
        planes.add(np.zeros((1, 8, 3), np.float32))


def test_the_sampler_takes_any_map_without_a_panic():
    x = uint16_to_float32(_frame(9, 7))
    yy, xx = np.mgrid[0:9, 0:7].astype(np.float32)
    sampler = negpy_core.LensSampler()
    assert sampler.sample(x, [(xx[:, :0].copy(), yy[:, :0].copy())]).shape == (9, 0, 3)
    assert sampler.sample(x, [(xx[:0], yy[:0])]).shape == (0, 7, 3)
    # Its own last result as the source: kept apart from the new one.
    first = sampler.sample(x, [(xx, yy)])
    _same(first, x)
    _same(sampler.sample(first, [(xx[::-1].copy(), yy[::-1].copy())]), x[::-1, ::-1][:, ::-1])
    _same(first, x)
    for bad in (np.nan, np.inf, -np.inf, 1e30):
        maps = [(np.full_like(xx, bad), np.full_like(yy, bad))]
        _same(
            sampler.sample(_frame(9, 7), maps),
            np.stack([np.maximum(negpy_core.remap(x[..., c].copy(), *maps[0], "cubic"), 0) for c in range(3)], -1),
        )


@pytest.mark.parametrize("gain", [False, True])
@pytest.mark.parametrize("half", [None, (1, 0.5, None, 0.02, "x"), (2, 0.47, (0.05, 0.1, 0.93, 0.97), 0.03, "y")])
@pytest.mark.parametrize("orientation", [1, 6])
@pytest.mark.parametrize("limit", [190, 310, 5000])
def test_a_corrected_preview_load_is_unchanged(tmp_path, monkeypatch, orientation, half, gain, limit):
    """Also where the preview is not shrunk at all (``limit`` 5000)."""
    rgb, lens = _frame(638, 957), LensMetadata(warps=(SONY,))
    path = tmp_path / "s.tif"
    tifffile.imwrite(path, rgb, photometric="rgb")
    get_loader = pm.loader_factory.get_loader

    def with_lens(*a, **k):
        raw, meta = get_loader(*a, **k)
        return raw, {**meta, "orientation": orientation, "lens_correction": lens}

    monkeypatch.setattr(pm.loader_factory, "get_loader", with_lens)
    monkeypatch.setattr(pm.APP_CONFIG, "preview_render_size", limit)
    # A flat field, whatever the frame's layout, as one factor for each channel.
    factors = np.float32([1.1, 0.9, 1.3])
    if gain:
        monkeypatch.setattr(pm, "apply_flatfield", lambda img, *_, **__: uint16_to_float32(img) * factors)
    got, _, meta = pm.PreviewManager().load_linear_preview(str(path), lens_corrections=BOTH, half_slice=half)

    monkeypatch.setattr(pm.loader_factory, "get_loader", get_loader)
    monkeypatch.setattr(pm, "apply_flatfield", lambda img, *_, **__: img)
    monkeypatch.setattr(pm.APP_CONFIG, "preview_render_size", 5000)
    decoded = pm.PreviewManager().load_linear_preview(str(path))[0]
    x = apply_exif_orientation(decoded, orientation)
    x = _separate(x * factors if gain else x, lens, orientation, BOTH)
    if half is not None:
        part = slice_half(x, half[0], half[1], crop_rect=half[2], gutter_thickness=half[3], split_axis=half[4])
        x = np.ascontiguousarray(part)
    if max(x.shape) > limit:
        scale = limit / max(x.shape)
        dims = (int(x.shape[1] * scale), int(x.shape[0] * scale))
        _same(got, negpy_core.resize_area(x, dims))
        _same(meta["detect_preview"], downsample_ir(x, 0, dims=dims))
    else:
        _same(got, x)
        assert meta["detect_preview"] is None
