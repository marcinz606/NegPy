"""`preview_planes` against the separate steps it replaces: the same arrays, every value."""

import numpy as np
import pytest

from negpy.features.retouch import logic
from negpy.features.retouch.logic import downsample_ir, preview_planes
from negpy.kernel.image.logic import apply_exif_orientation, uint16_to_float32
from negpy.services.assets.half_frame import slice_half
from negpy.services.rendering import preview_manager as pm

import negpy_core


def _frame(h: int, w: int) -> np.ndarray:
    rng = np.random.default_rng(h * 31 + w)
    rgb = rng.integers(0, 65536, size=(h, w, 3), dtype=np.uint16)
    rgb[h // 3 : h // 2] //= 7
    rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1] = 65535, 0, 0, 65535
    return rgb


def _same(a: np.ndarray, b: np.ndarray) -> None:
    assert a.dtype == b.dtype == np.float32 and a.shape == b.shape
    np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))


# (h, w), (dw, dh): pool sizes 1, 3, 5 and 7, portrait and landscape, ratios just above 1 and 2.
CASES = [
    ((401, 601), (577, 385)),
    ((638, 957), (614, 409)),
    ((601, 402), (207, 311)),
    ((301, 999), (249, 75)),
    ((700, 701), (101, 99)),
    ((1063, 1595), (533, 355)),
    ((97, 131), (130, 96)),
    # Whole ratios, which OpenCV sums another way: on both axes (2, 3, 4 and 5), then on one.
    ((402, 602), (301, 201)),
    ((402, 603), (201, 134)),
    ((240, 364), (91, 60)),
    ((205, 310), (62, 41)),
    ((301, 602), (301, 151)),
    ((402, 601), (251, 201)),
    ((240, 301), (301, 100)),
    # The block-wise path rounds six row weights differently from resize_area here.
    ((2405, 40), (23, 1463)),
]


@pytest.mark.parametrize("blocks", [False, True])
@pytest.mark.parametrize("shape, dims", CASES)
def test_planes_equal_the_separate_steps(monkeypatch, shape, dims, blocks):
    """`blocks` sends the old min-pooling through its block-wise path, as a full frame does."""
    rgb = _frame(*shape)
    x = uint16_to_float32(rgb)
    if blocks:
        monkeypatch.setattr(logic, "_IR_DOWNSAMPLE_WORK_BYTES", rgb.size)
    got = preview_planes(rgb, dims)
    assert got is not None
    _same(got[0], negpy_core.resize_area(x, dims))
    _same(got[1], downsample_ir(x, 0, dims=dims))


def test_enlarging_and_other_types_are_left_to_the_steps():
    rgb = _frame(120, 180)
    assert preview_planes(rgb, (200, 100)) is None  # one axis grows
    assert preview_planes(rgb[..., :1], (77, 51)) is None
    assert preview_planes(uint16_to_float32(rgb), (77, 51)) is None


@pytest.mark.parametrize("orientation", [1, 3, 6])
@pytest.mark.parametrize("full", [False, True])
# Whole frames, then the halves of a side-by-side and of a stacked scan, cropped and with a gutter.
@pytest.mark.parametrize("half", [None, (1, 0.5, None, 0.02, "x"), (2, 0.47, (0.05, 0.1, 0.93, 0.97), 0.03, "y")])
def test_a_preview_load_is_unchanged(tmp_path, monkeypatch, orientation, full, half):
    import tifffile

    path = tmp_path / "s.tif"
    tifffile.imwrite(path, _frame(638, 957), photometric="rgb")
    get_loader = pm.loader_factory.get_loader

    def oriented(*a, **k):
        raw, meta = get_loader(*a, **k)
        return raw, {**meta, "orientation": orientation}

    monkeypatch.setattr(pm.loader_factory, "get_loader", oriented)
    monkeypatch.setattr(pm.APP_CONFIG, "preview_render_size", 190)
    monkeypatch.setattr(pm, "effective_max_texture_size", lambda *_: 310)
    calls = []

    def load(planes):
        monkeypatch.setattr(pm, "preview_planes", planes)
        return pm.PreviewManager().load_linear_preview(str(path), full_resolution=full, half_slice=half)

    def spy(*a):
        calls.append(preview_planes(*a))
        return calls[-1]

    got, dims, meta = load(spy)
    want, want_dims, want_meta = load(lambda *_: None)
    assert len(calls) == 1 and calls[0] is not None
    _same(got, want)
    if half is not None:
        frame = apply_exif_orientation(np.zeros((638, 957, 3), np.uint16), orientation)
        args = dict(crop_rect=half[2], gutter_thickness=half[3], split_axis=half[4])
        h, w = slice_half(frame, half[0], half[1], **args).shape[:2]
        scale = (310 if full else 190) / max(h, w)
        assert got.shape == (int(h * scale), int(w * scale), 3)
    else:
        assert (got.shape[0] > got.shape[1]) == (orientation == 6)
    _same(meta["detect_preview"], want_meta["detect_preview"])
    assert dims == want_dims
    assert meta.get("vram_capped_long_edge") == want_meta.get("vram_capped_long_edge") == (310 if full else None)
