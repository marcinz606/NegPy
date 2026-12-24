"""
Contract tests for PreviewManager.load_linear_preview.

These guard decode parameters and output shape/dtype so preview-speed work
(half_size, demosaic mode, cache keys) does not regress silently.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import rawpy
from xtrans_cfa import XTRANS_CFA
from PIL import Image

from negpy.features.process.models import DemosaicMode
from negpy.infrastructure.loaders.tiff_loader import NonStandardFileWrapper
from negpy.services.rendering.preview_manager import PreviewManager


def test_load_linear_preview_nonstandard_wrapper_round_trip() -> None:
    """Uses NonStandardFileWrapper (no rawpy) to exercise float/resize path — no half_size fast path."""
    data = np.full((120, 160, 3), 0.25, dtype=np.float32)
    ctx = NonStandardFileWrapper(data)
    meta = {"color_space": "Adobe RGB"}

    with patch("negpy.services.rendering.preview_manager.loader_factory") as lf:
        lf.get_loader.return_value = (ctx, meta)
        buf, dims, out_meta = PreviewManager().load_linear_preview("/fake/path.tif")

    assert out_meta == meta
    assert dims == (120, 160)
    assert buf.shape == (120, 160, 3)
    assert buf.dtype == np.float32
    assert np.allclose(buf, 0.25, atol=1e-5)


def test_load_linear_preview_downscales_to_preview_render_size() -> None:
    """When long edge exceeds preview_render_size, output is scaled down."""
    h, w = 800, 600
    data = np.full((h, w, 3), 0.5, dtype=np.float32)
    ctx = NonStandardFileWrapper(data)
    fake_cfg = SimpleNamespace(
        preview_render_size=400,
        canvas_zoom_min=0.25,
        canvas_zoom_max=8.0,
        preview_cache_max_entries=8,
        preview_cache_max_bytes=10**9,
    )

    with (
        patch("negpy.services.rendering.preview_manager.loader_factory") as lf,
        patch("negpy.services.rendering.preview_manager.APP_CONFIG", fake_cfg),
    ):
        lf.get_loader.return_value = (ctx, {"color_space": "Adobe RGB"})
        buf, dims, _ = PreviewManager().load_linear_preview("/fake/path.tif")

    assert dims == (800, 600)
    assert max(buf.shape[0], buf.shape[1]) == 400
    assert buf.dtype == np.float32


def test_load_linear_preview_hq_downscales_to_vram_cap_on_integrated_gpu() -> None:
    """full_resolution=True on an integrated GPU still gets capped, unlike the uncapped
    full-res path — this is the fix for the OOM crash on large scans on shared-VRAM GPUs."""
    h, w = 8000, 6000
    data = np.full((h, w, 3), 0.5, dtype=np.float32)
    ctx = NonStandardFileWrapper(data)
    fake_cfg = SimpleNamespace(
        preview_render_size=1600,
        max_texture_size=None,
        canvas_zoom_min=0.25,
        canvas_zoom_max=8.0,
        preview_cache_max_entries=8,
        preview_cache_max_bytes=10**9,
    )
    fake_gpu = SimpleNamespace(is_integrated=True)

    with (
        patch("negpy.services.rendering.preview_manager.loader_factory") as lf,
        patch("negpy.services.rendering.preview_manager.APP_CONFIG", fake_cfg),
        patch("negpy.services.rendering.preview_manager.GPUDevice") as gpu_device_cls,
    ):
        gpu_device_cls.get.return_value = fake_gpu
        lf.get_loader.return_value = (ctx, {"color_space": "Adobe RGB"})
        buf, dims, out_meta = PreviewManager().load_linear_preview("/fake/path.tif", full_resolution=True)

    assert dims == (8000, 6000)
    assert max(buf.shape[0], buf.shape[1]) == 6144
    assert out_meta["vram_capped_long_edge"] == 6144


def test_load_linear_preview_hq_explicit_max_texture_size_wins_over_integrated_default() -> None:
    """An explicit max_texture_size (override.toml/Preferences) takes precedence over the
    integrated-GPU default."""
    h, w = 8000, 6000
    data = np.full((h, w, 3), 0.5, dtype=np.float32)
    ctx = NonStandardFileWrapper(data)
    fake_cfg = SimpleNamespace(
        preview_render_size=1600,
        max_texture_size=2048,
        canvas_zoom_min=0.25,
        canvas_zoom_max=8.0,
        preview_cache_max_entries=8,
        preview_cache_max_bytes=10**9,
    )
    fake_gpu = SimpleNamespace(is_integrated=True)

    with (
        patch("negpy.services.rendering.preview_manager.loader_factory") as lf,
        patch("negpy.services.rendering.preview_manager.APP_CONFIG", fake_cfg),
        patch("negpy.services.rendering.preview_manager.GPUDevice") as gpu_device_cls,
    ):
        gpu_device_cls.get.return_value = fake_gpu
        lf.get_loader.return_value = (ctx, {"color_space": "Adobe RGB"})
        buf, _, out_meta = PreviewManager().load_linear_preview("/fake/path.tif", full_resolution=True)

    assert max(buf.shape[0], buf.shape[1]) == 2048
    assert out_meta["vram_capped_long_edge"] == 2048


def test_load_linear_preview_hq_uncapped_on_discrete_gpu() -> None:
    """A discrete GPU (not integrated) with no explicit max_texture_size stays uncapped,
    matching the pre-fix full-resolution behavior."""
    h, w = 8000, 6000
    data = np.full((h, w, 3), 0.5, dtype=np.float32)
    ctx = NonStandardFileWrapper(data)
    fake_cfg = SimpleNamespace(
        preview_render_size=1600,
        max_texture_size=None,
        canvas_zoom_min=0.25,
        canvas_zoom_max=8.0,
        preview_cache_max_entries=8,
        preview_cache_max_bytes=10**9,
    )
    fake_gpu = SimpleNamespace(is_integrated=False)

    with (
        patch("negpy.services.rendering.preview_manager.loader_factory") as lf,
        patch("negpy.services.rendering.preview_manager.APP_CONFIG", fake_cfg),
        patch("negpy.services.rendering.preview_manager.GPUDevice") as gpu_device_cls,
    ):
        gpu_device_cls.get.return_value = fake_gpu
        lf.get_loader.return_value = (ctx, {"color_space": "Adobe RGB"})
        buf, dims, out_meta = PreviewManager().load_linear_preview("/fake/path.tif", full_resolution=True)

    assert dims == (8000, 6000)
    assert max(buf.shape[0], buf.shape[1]) == 8000
    assert "vram_capped_long_edge" not in out_meta


def test_load_linear_preview_fast_path_line_and_half() -> None:
    """Default (non-HQ) raw: LINEAR + half_size."""
    rgb_u16 = np.zeros((32, 24, 3), dtype=np.uint16)
    rgb_u16[..., 0] = 1000

    raw = MagicMock()
    raw.white_level = 16383
    raw.camera_white_level_per_channel = None
    raw.black_level_per_channel = [0, 0, 0, 0]
    raw.raw_type = rawpy.RawType.Flat
    raw.raw_pattern = np.zeros((2, 2), dtype=np.uint8)
    raw.sizes = SimpleNamespace(raw_height=32, raw_width=24, iheight=32, iwidth=24)
    raw.postprocess = MagicMock(return_value=rgb_u16)

    class _Ctx:
        def __enter__(self) -> MagicMock:
            return raw

        def __exit__(self, *args: object) -> None:
            return None

    with patch("negpy.services.rendering.preview_manager.loader_factory") as lf:
        lf.get_loader.return_value = (_Ctx(), {"color_space": "Adobe RGB"})
        buf, dims, _ = PreviewManager().load_linear_preview(
            "/fake/path.dng",
            color_space="Adobe RGB",
            use_camera_wb=False,
        )

    raw.postprocess.assert_called_once()
    _, kwargs = raw.postprocess.call_args
    assert kwargs["gamma"] == (1, 1)
    assert kwargs["no_auto_bright"] is True
    assert kwargs["use_camera_wb"] is False
    assert kwargs["user_wb"] == [1, 1, 1, 1]
    assert kwargs["output_bps"] == 16
    assert kwargs["demosaic_algorithm"] == rawpy.DemosaicAlgorithm.LINEAR
    assert kwargs.get("half_size") is True
    assert kwargs["user_flip"] == 0

    assert dims == (32, 24)
    assert buf.shape == (32, 24, 3)
    assert buf.dtype == np.float32


def test_cancelled_preview_releases_native_raw_before_conversion() -> None:
    rgb_u16 = np.zeros((32, 24, 3), dtype=np.uint16)
    cancelled = False

    class _Raw:
        def __init__(self) -> None:
            self.raw_type = rawpy.RawType.Flat
            self.raw_pattern = np.zeros((2, 2), dtype=np.uint8)
            self.sizes = SimpleNamespace(raw_height=32, raw_width=24, iheight=32, iwidth=24)
            self.closed = False
            self.white_level = 16383
            self.camera_white_level_per_channel = None
            self.black_level_per_channel = [0, 0, 0, 0]

        def postprocess(self, **_kwargs):
            nonlocal cancelled
            cancelled = True
            return rgb_u16

        def close(self) -> None:
            self.closed = True

    raw = _Raw()

    class _Ctx:
        def __enter__(self):
            return raw

        def __exit__(self, *_args: object) -> None:
            raw.close()

    with (
        patch("negpy.services.rendering.preview_manager.loader_factory") as loader,
        patch("negpy.services.rendering.preview_manager.rawpy.RawPy", _Raw),
        patch("negpy.services.rendering.preview_manager.uint16_to_float32") as convert,
        pytest.raises(InterruptedError),
    ):
        loader.get_loader.return_value = (_Ctx(), {"color_space": "Adobe RGB"})
        PreviewManager().load_linear_preview(
            "/fake/path.dng",
            color_space="Adobe RGB",
            should_cancel=lambda: cancelled,
        )

    assert raw.closed
    convert.assert_not_called()


def test_load_linear_preview_hq_uses_best_demosaic_no_half() -> None:
    """full_resolution: AHD (Bayer) and no half_size."""
    rgb_u16 = np.zeros((64, 48, 3), dtype=np.uint16)
    raw = MagicMock()
    raw.white_level = 16383
    raw.camera_white_level_per_channel = None
    raw.black_level_per_channel = [0, 0, 0, 0]
    raw.raw_type = rawpy.RawType.Flat
    raw.raw_pattern = np.zeros((2, 2), dtype=np.uint8)
    raw.sizes = SimpleNamespace(raw_height=64, raw_width=48, iheight=64, iwidth=48)
    raw.postprocess = MagicMock(return_value=rgb_u16)

    class _Ctx:
        def __enter__(self) -> MagicMock:
            return raw

        def __exit__(self, *args: object) -> None:
            return None

    with patch("negpy.services.rendering.preview_manager.loader_factory") as lf:
        lf.get_loader.return_value = (_Ctx(), {"color_space": "Adobe RGB"})
        PreviewManager().load_linear_preview("/fake/path.dng", color_space="Adobe RGB", use_camera_wb=False, full_resolution=True)

    _, kwargs = raw.postprocess.call_args
    assert kwargs["demosaic_algorithm"] == rawpy.DemosaicAlgorithm.AHD
    assert kwargs.get("half_size") is not True


@pytest.mark.parametrize("cfa_block", [2, 6])
def test_load_linear_preview_hq_demosaic_xtrans_vs_bayer(cfa_block: int) -> None:
    """HQ: AHD for both. On a 6x6 CFA LibRaw substitutes Markesteijn and reads the value
    only as a pass count, so what matters there is that it stays above PPG (3-pass)."""
    rgb_u16 = np.ones((32, 32, 3), dtype=np.uint16) * 128

    raw = MagicMock()
    raw.white_level = 16383
    raw.camera_white_level_per_channel = None
    raw.black_level_per_channel = [0, 0, 0, 0]
    raw.raw_type = rawpy.RawType.Flat
    raw.raw_pattern = np.zeros((cfa_block, cfa_block), dtype=np.uint8)
    raw.sizes = SimpleNamespace(raw_height=32, raw_width=32, iheight=32, iwidth=32)
    raw.postprocess = MagicMock(return_value=rgb_u16)

    class _Ctx:
        def __enter__(self) -> MagicMock:
            return raw

        def __exit__(self, *args: object) -> None:
            return None

    with patch("negpy.services.rendering.preview_manager.loader_factory") as lf:
        lf.get_loader.return_value = (_Ctx(), {"color_space": "Adobe RGB"})
        PreviewManager().load_linear_preview("/fake/path.dng", full_resolution=True)

    _, kwargs = raw.postprocess.call_args
    assert kwargs["demosaic_algorithm"] == rawpy.DemosaicAlgorithm.AHD
    if cfa_block == 6:
        assert kwargs["demosaic_algorithm"].value > rawpy.DemosaicAlgorithm.PPG.value


@pytest.mark.parametrize(
    "cfa_block,use_camera_wb,half_expected,demosaic_expected",
    [
        # An unknown 6x6 CFA: half_size aliases it; PPG is LibRaw's 1-pass Markesteijn there.
        (6, False, False, rawpy.DemosaicAlgorithm.PPG),
        (6, True, False, rawpy.DemosaicAlgorithm.PPG),
        (2, False, True, rawpy.DemosaicAlgorithm.LINEAR),
        (2, True, True, rawpy.DemosaicAlgorithm.LINEAR),
    ],
)
def test_load_linear_preview_fast_half_size_gated_on_a_6x6_cfa(
    cfa_block: int, use_camera_wb: bool, half_expected: bool, demosaic_expected: object
) -> None:
    rgb_u16 = np.ones((32, 32, 3), dtype=np.uint16) * 128

    raw = MagicMock()
    raw.white_level = 16383
    raw.camera_white_level_per_channel = None
    raw.black_level_per_channel = [0, 0, 0, 0]
    raw.raw_type = rawpy.RawType.Flat
    raw.raw_pattern = np.zeros((cfa_block, cfa_block), dtype=np.uint8)
    raw.sizes = SimpleNamespace(raw_height=32, raw_width=32, iheight=32, iwidth=32, top_margin=0, left_margin=0)
    raw.raw_color.return_value = 0
    raw.postprocess = MagicMock(return_value=rgb_u16)

    class _Ctx:
        def __enter__(self) -> MagicMock:
            return raw

        def __exit__(self, *args: object) -> None:
            return None

    with patch("negpy.services.rendering.preview_manager.loader_factory") as lf:
        lf.get_loader.return_value = (_Ctx(), {"color_space": "Adobe RGB"})
        PreviewManager().load_linear_preview("/fake/path.dng", color_space="Adobe RGB", use_camera_wb=use_camera_wb, full_resolution=False)

    _, kwargs = raw.postprocess.call_args
    assert kwargs["demosaic_algorithm"] == demosaic_expected
    assert (kwargs.get("half_size") is True) == half_expected


class _XTransRaw:
    """An X-Trans frame of one color that records what reaches LibRaw."""

    raw_type = rawpy.RawType.Flat
    raw_pattern = XTRANS_CFA
    color_desc = b"RGBG"
    white_level = 16383
    camera_white_level_per_channel = None
    black_level_per_channel = [0, 0, 0, 0]
    camera_whitebalance = [2.0, 1.0, 1.5, 0.0]
    sizes = SimpleNamespace(raw_height=36, raw_width=48, iheight=36, iwidth=48, top_margin=0, left_margin=0)

    def raw_color(self, row: int, column: int) -> int:
        return int(self.raw_pattern[row % 6, column % 6])

    def __init__(self) -> None:
        self.raw_image_visible = np.full((36, 48), 4000, dtype=np.uint16)
        self.decodes: list = []

    def __enter__(self) -> "_XTransRaw":
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def postprocess(self, **kwargs: object) -> np.ndarray:
        self.decodes.append(kwargs)
        return np.zeros((36, 48, 3), dtype=np.uint16)


def test_an_xtrans_preview_bins_the_mosaic_and_reports_the_full_size() -> None:
    raw = _XTransRaw()
    with patch("negpy.services.rendering.preview_manager.loader_factory") as lf:
        lf.get_loader.return_value = (raw, {"color_space": "Adobe RGB"})
        out, dims, _meta = PreviewManager().load_linear_preview("/fake/path.raf", color_space="Adobe RGB")
    assert not raw.decodes
    assert out.shape == (12, 16, 3)
    assert dims == (36, 48)
    np.testing.assert_allclose(out, 4000 / 16383, atol=1e-4)


@pytest.mark.parametrize("settings", [{"highlight_mode": 2}, {"demosaic": "AHD"}, {"full_resolution": True}])
def test_an_xtrans_preview_that_needs_libraw_decodes_full_size(settings: dict) -> None:
    raw = _XTransRaw()
    with patch("negpy.services.rendering.preview_manager.loader_factory") as lf:
        lf.get_loader.return_value = (raw, {"color_space": "Adobe RGB"})
        PreviewManager().load_linear_preview("/fake/path.raf", color_space="Adobe RGB", **settings)
    (kwargs,) = raw.decodes
    assert "half_size" not in kwargs


def test_xtrans_detection_bins_the_mosaic() -> None:
    raw = _XTransRaw()
    with patch("negpy.services.rendering.preview_manager.loader_factory") as lf:
        lf.get_loader.return_value = (raw, {})
        out = PreviewManager().decode_for_detection("/fake/path.raf")
    assert not raw.decodes
    assert out is not None and out.shape == (12, 16, 3)


def test_load_linear_preview_decodes_in_raw_colorspace() -> None:
    """Preview must decode in rawpy ColorSpace.raw — the pipeline assumes raw-space linear input.

    Guards against decoding into a display space (e.g. Adobe), which silently shifts
    color and breaks normalization / process-mode detection.
    """
    rgb_u16 = np.zeros((32, 24, 3), dtype=np.uint16)
    raw = MagicMock()
    raw.white_level = 16383
    raw.camera_white_level_per_channel = None
    raw.black_level_per_channel = [0, 0, 0, 0]
    raw.raw_type = rawpy.RawType.Flat
    raw.raw_pattern = np.zeros((2, 2), dtype=np.uint8)
    raw.sizes = SimpleNamespace(raw_height=32, raw_width=24, iheight=32, iwidth=24)
    raw.postprocess = MagicMock(return_value=rgb_u16)

    class _Ctx:
        def __enter__(self) -> MagicMock:
            return raw

        def __exit__(self, *args: object) -> None:
            return None

    with patch("negpy.services.rendering.preview_manager.loader_factory") as lf:
        lf.get_loader.return_value = (_Ctx(), {"color_space": "Adobe RGB"})
        PreviewManager().load_linear_preview("/fake/path.dng", color_space="Adobe RGB", use_camera_wb=False)

    _, kwargs = raw.postprocess.call_args
    assert kwargs["output_color"] == rawpy.ColorSpace.raw


def test_load_linear_preview_bakes_exif_orientation() -> None:
    """Orientation from metadata is baked into pixels (postprocess runs user_flip=0)."""
    data = np.zeros((120, 160, 3), dtype=np.float32)
    data[0, 0, :] = 1.0  # top-left marker
    ctx = NonStandardFileWrapper(data)

    with patch("negpy.services.rendering.preview_manager.loader_factory") as lf:
        # orientation 3 == rot180: top-left marker must land bottom-right.
        lf.get_loader.return_value = (ctx, {"color_space": "Adobe RGB", "orientation": 3})
        buf, dims, _ = PreviewManager().load_linear_preview("/fake/path.tif")

    assert dims == (120, 160)  # 180° keeps dims
    assert buf.shape == (120, 160, 3)
    assert np.allclose(buf[119, 159, :], 1.0, atol=1e-4)
    assert np.allclose(buf[0, 0, :], 0.0, atol=1e-4)


def test_load_linear_preview_orientation_swaps_reported_dims() -> None:
    """90° orientation swaps both the buffer and the reported full-res dims."""
    data = np.full((120, 160, 3), 0.25, dtype=np.float32)
    ctx = NonStandardFileWrapper(data)

    with patch("negpy.services.rendering.preview_manager.loader_factory") as lf:
        lf.get_loader.return_value = (ctx, {"color_space": "Adobe RGB", "orientation": 6})
        buf, dims, _ = PreviewManager().load_linear_preview("/fake/path.tif")

    assert dims == (160, 120)
    assert buf.shape == (160, 120, 3)


def test_load_linear_preview_builds_ir_preview() -> None:
    """An IR channel in metadata is surfaced as ir_preview, oriented and sized to the preview."""
    data = np.full((120, 160, 3), 0.5, dtype=np.float32)
    ir = np.full((120, 160), 0.3, dtype=np.float32)
    ctx = NonStandardFileWrapper(data)

    with patch("negpy.services.rendering.preview_manager.loader_factory") as lf:
        lf.get_loader.return_value = (ctx, {"color_space": "Adobe RGB", "orientation": 1, "ir": ir})
        buf, _dims, out_meta = PreviewManager().load_linear_preview("/fake/path.tif")

    assert out_meta["ir_preview"] is not None
    assert out_meta["ir_preview"].shape == buf.shape[:2]
    assert out_meta["ir_preview"].dtype == np.float32
    assert np.allclose(out_meta["ir_preview"], 0.3, atol=1e-4)


def test_load_linear_preview_ir_preview_resized_with_downscale() -> None:
    """IR preview tracks the downscaled preview dims, not the full-res IR shape."""
    data = np.full((120, 160, 3), 0.5, dtype=np.float32)
    ir = np.full((120, 160), 0.3, dtype=np.float32)
    ctx = NonStandardFileWrapper(data)
    fake_cfg = SimpleNamespace(
        preview_render_size=80,
        canvas_zoom_min=0.25,
        canvas_zoom_max=8.0,
        preview_cache_max_entries=8,
        preview_cache_max_bytes=10**9,
    )

    with (
        patch("negpy.services.rendering.preview_manager.loader_factory") as lf,
        patch("negpy.services.rendering.preview_manager.APP_CONFIG", fake_cfg),
    ):
        lf.get_loader.return_value = (ctx, {"color_space": "Adobe RGB", "ir": ir})
        buf, _dims, out_meta = PreviewManager().load_linear_preview("/fake/path.tif")

    assert out_meta["ir_preview"].shape == buf.shape[:2]
    assert max(out_meta["ir_preview"].shape) == 80


def test_ir_preview_survives_the_stacked_dng_fast_path() -> None:
    """A SilverFast HDRi DNG keeps its libraw decode, making it the one IR carrier that reaches
    the fast path (the others arrive as NonStandardFileWrapper, which use_fast excludes).
    half_size is still requested, and IR survives only because libraw ignores it on a stacked
    LinearRaw and returns full-res — should that ever start halving, ir_preview goes None and
    IR Removal greys out with no error anywhere."""
    rgb_u16 = np.full((120, 160, 3), 20000, dtype=np.uint16)
    ir = np.full((120, 160), 0.9, dtype=np.float32)

    raw = MagicMock()
    raw.white_level = 16383
    raw.camera_white_level_per_channel = None
    raw.black_level_per_channel = [0, 0, 0, 0]
    raw.raw_type = rawpy.RawType.Stack
    raw.raw_pattern = np.zeros((2, 2), dtype=np.uint8)
    raw.sizes = SimpleNamespace(raw_height=120, raw_width=160, iheight=120, iwidth=160)
    raw.postprocess = MagicMock(return_value=rgb_u16)

    class _Ctx:
        def __enter__(self) -> MagicMock:
            return raw

        def __exit__(self, *args: object) -> None:
            return None

    with patch("negpy.services.rendering.preview_manager.loader_factory") as lf:
        lf.get_loader.return_value = (_Ctx(), {"color_space": None, "orientation": 1, "ir": ir})
        buf, _dims, out_meta = PreviewManager().load_linear_preview("/fake/HighDef.dng", use_camera_wb=False)

    _, kwargs = raw.postprocess.call_args
    assert kwargs.get("half_size") is True, "the fast path is what makes this the case worth pinning"
    assert out_meta["ir_preview"] is not None
    assert out_meta["ir_preview"].shape == buf.shape[:2]
    assert np.allclose(out_meta["ir_preview"], 0.9, atol=1e-4)


def test_ir_preview_survives_warm_cache_hit() -> None:
    """A warm cache hit must still carry ir_preview — the cache stores/returns metadata."""
    data = np.full((120, 160, 3), 0.5, dtype=np.float32)
    ir = np.full((120, 160), 0.3, dtype=np.float32)
    ctx = NonStandardFileWrapper(data)
    pm = PreviewManager()

    with patch("negpy.services.rendering.preview_manager.loader_factory") as lf:
        lf.get_loader.return_value = (ctx, {"color_space": "Adobe RGB", "ir": ir})
        # Cold: populates the cache (file_hash + explicit color_space activate the cache path).
        pm.load_linear_preview("/fake/path.tif", color_space="Adobe RGB", file_hash="abc123")
        # Warm: must hit the cache without re-opening the loader.
        lf.get_loader.reset_mock()
        buf, _dims, out_meta = pm.load_linear_preview("/fake/path.tif", color_space="Adobe RGB", file_hash="abc123")

    lf.get_loader.assert_not_called()
    assert out_meta["ir_preview"] is not None
    assert out_meta["ir_preview"].shape == buf.shape[:2]
    assert np.allclose(out_meta["ir_preview"], 0.3, atol=1e-4)


def test_load_linear_preview_no_ir_preview_when_absent() -> None:
    """No IR channel -> ir_preview is None (not missing)."""
    data = np.full((64, 64, 3), 0.5, dtype=np.float32)
    ctx = NonStandardFileWrapper(data)

    with patch("negpy.services.rendering.preview_manager.loader_factory") as lf:
        lf.get_loader.return_value = (ctx, {"color_space": "Adobe RGB"})
        _buf, _dims, out_meta = PreviewManager().load_linear_preview("/fake/path.tif")

    assert out_meta["ir_preview"] is None


def test_output_dimensions_from_raw_sizes_not_postprocessed_shape() -> None:
    """When postprocessed array is half-res, dims use raw.sizes."""
    # Simulated half decode output 16x12 but full image is 32x24
    rgb_u16 = np.ones((16, 12, 3), dtype=np.uint16) * 1000
    raw = MagicMock()
    raw.white_level = 16383
    raw.camera_white_level_per_channel = None
    raw.black_level_per_channel = [0, 0, 0, 0]
    raw.raw_type = rawpy.RawType.Flat
    raw.raw_pattern = np.zeros((2, 2), dtype=np.uint8)
    raw.sizes = SimpleNamespace(raw_height=32, raw_width=24, iheight=32, iwidth=24)
    raw.postprocess = MagicMock(return_value=rgb_u16)

    class _Ctx:
        def __enter__(self) -> MagicMock:
            return raw

        def __exit__(self, *args: object) -> None:
            return None

    with patch("negpy.services.rendering.preview_manager.loader_factory") as lf:
        lf.get_loader.return_value = (_Ctx(), {"color_space": "Adobe RGB"})
        _buf, dims, _ = PreviewManager().load_linear_preview("/fake/path.dng")

    assert dims == (32, 24)


def test_half_preview_reports_sliced_full_resolution_dimensions() -> None:
    """A half-size decode must not make Original Size use preview pixels."""
    rgb_u16 = np.ones((50, 100, 3), dtype=np.uint16) * 1000
    raw = MagicMock()
    raw.raw_type = rawpy.RawType.Flat
    raw.raw_pattern = np.zeros((2, 2), dtype=np.uint8)
    raw.sizes = SimpleNamespace(raw_height=100, raw_width=200, iheight=100, iwidth=200)
    raw.white_level = 16383
    raw.camera_white_level_per_channel = None
    raw.black_level_per_channel = [0, 0, 0, 0]
    raw.postprocess = MagicMock(return_value=rgb_u16)

    class _Ctx:
        def __enter__(self) -> MagicMock:
            return raw

        def __exit__(self, *args: object) -> None:
            return None

    with patch("negpy.services.rendering.preview_manager.loader_factory") as lf:
        lf.get_loader.return_value = (_Ctx(), {"color_space": "Adobe RGB"})
        buf, dims, _ = PreviewManager().load_linear_preview(
            "/fake/path.dng",
            half_slice=(2, 0.4, (0.1, 0.1, 0.9, 0.9), 0.05, "x"),
        )

    assert buf.shape == (40, 46, 3)
    assert dims == (80, 92)


def test_half_splash_reports_sliced_full_resolution_dimensions() -> None:
    raw = MagicMock()
    raw.sizes = SimpleNamespace(raw_height=100, raw_width=200, iheight=100, iwidth=200)
    splash = Image.fromarray(np.zeros((50, 100, 3), dtype=np.uint8))

    with patch("negpy.services.rendering.preview_manager.embedded_preview", return_value=splash):
        result = PreviewManager._try_splash_from_open_raw(
            raw,
            "/fake/path.dng",
            half_slice=(2, 0.4, (0.1, 0.1, 0.9, 0.9), 0.05, "x"),
        )

    assert result is not None
    buf, dims = result
    assert buf.shape == (40, 46, 3)
    assert dims == (80, 92)


def test_explicit_demosaic_drops_half_size() -> None:
    """A chosen algorithm decodes full-size: libraw ignores it while binning 2x2 quads."""
    rgb_u16 = np.zeros((32, 24, 3), dtype=np.uint16)

    raw = MagicMock()
    raw.white_level = 16383
    raw.camera_white_level_per_channel = None
    raw.black_level_per_channel = [0, 0, 0, 0]
    raw.raw_type = rawpy.RawType.Flat
    raw.raw_pattern = np.zeros((2, 2), dtype=np.uint8)
    raw.sizes = SimpleNamespace(raw_height=32, raw_width=24, iheight=32, iwidth=24)
    raw.postprocess = MagicMock(return_value=rgb_u16)

    class _Ctx:
        def __enter__(self) -> MagicMock:
            return raw

        def __exit__(self, *args: object) -> None:
            return None

    with patch("negpy.services.rendering.preview_manager.loader_factory") as lf:
        lf.get_loader.return_value = (_Ctx(), {"color_space": "Adobe RGB"})
        PreviewManager().load_linear_preview(
            "/fake/path.dng",
            color_space="Adobe RGB",
            use_camera_wb=False,
            demosaic=DemosaicMode.VNG,
        )

    _, kwargs = raw.postprocess.call_args
    assert kwargs["demosaic_algorithm"] == rawpy.DemosaicAlgorithm.VNG
    assert "half_size" not in kwargs


def test_peek_linear_preview_hits_a_decode_load_linear_preview_cached() -> None:
    ctx = NonStandardFileWrapper(np.full((120, 160, 3), 0.25, dtype=np.float32))
    mgr = PreviewManager()
    with patch("negpy.services.rendering.preview_manager.loader_factory") as lf:
        lf.get_loader.return_value = (ctx, {"color_space": "Adobe RGB"})
        buf, dims, _meta = mgr.load_linear_preview("/fake/path.tif", "Adobe RGB", use_camera_wb=True, file_hash="peek-hash")
        lf.reset_mock()

        hit = mgr.peek_linear_preview("/fake/path.tif", "Adobe RGB", use_camera_wb=True, file_hash="peek-hash")
        wrong_wb = mgr.peek_linear_preview("/fake/path.tif", "Adobe RGB", use_camera_wb=False, file_hash="peek-hash")
        absent = mgr.peek_linear_preview("/fake/path.tif", "Adobe RGB", use_camera_wb=True, file_hash="other-hash")

        lf.get_loader.assert_not_called()
    assert hit is not None and hit[0] is buf and hit[1] == dims
    assert wrong_wb is None
    assert absent is None


def test_peek_linear_preview_without_a_hash_is_a_miss() -> None:
    assert PreviewManager().peek_linear_preview("/fake/path.tif", "Adobe RGB", use_camera_wb=True, file_hash=None) is None
