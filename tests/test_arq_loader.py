from pathlib import Path

import numpy as np
import pytest
import rawpy
import tifffile

from negpy.infrastructure.loaders.arq import ArqRaw, is_arq, merge_arq_colors
from negpy.infrastructure.loaders.constants import SUPPORTED_RAW_EXTENSIONS
from negpy.infrastructure.loaders.factory import LoaderFactory
from negpy.services.export.linear_output import _decode_camera_raw_buffer


def _write_arq(path: Path) -> None:
    """A tiny, real LibRaw-recognized Sony ARQ: four 14-bit color planes behind a TIFF.

    LibRaw only takes the ARQ decoder for a TIFF that carries a 4-sample uncompressed
    LinearRaw IFD and the Sony CFA-plane tags. The pixel values are irrelevant; the
    loader test needs LibRaw's real four-channel Stack result, not a mocked one.
    """
    height, width = 24, 96
    rows, cols = np.arange(height)[:, None], np.arange(width)[None, :]
    planes = np.stack(
        [
            (1000 + cols + rows).astype(np.uint16),
            (2000 + cols * 2 + rows).astype(np.uint16),
            (3000 + cols + rows * 2).astype(np.uint16),
            (4000 + cols + rows * 3).astype(np.uint16),
        ],
        axis=-1,
    )
    tags = [
        (271, 2, 0, "SONY", False),  # Make
        (272, 2, 0, "ILCE-1", False),  # Model
        (33421, 3, 2, (2, 2), False),  # CFARepeatPatternDim
        (50710, 1, 4, b"\x00\x01\x01\x02", False),  # CFAPlaneColor: R, G, G, B
        (29456, 3, 4, (512, 512, 512, 512), False),  # black level, four channels
        (29459, 3, 4, (1325, 1024, 1024, 3404), False),  # Sony as-shot white balance
        (50717, 3, 1, 16383, False),  # WhiteLevel
    ]
    tifffile.imwrite(path, planes, photometric=34892, planarconfig="contig", metadata=None, extratags=tags)


def test_arq_is_a_camera_raw_format() -> None:
    assert ".arq" in SUPPORTED_RAW_EXTENSIONS
    assert is_arq("frame.ARQ")
    assert not is_arq("frame.ARW")
    assert LoaderFactory().is_camera_raw("frame.arq")


def test_merge_arq_colors_averages_the_two_green_planes() -> None:
    image = np.array([[[1, 20, 30, 39]]], dtype=np.uint16)

    merged = merge_arq_colors(image, b"RGBG")

    assert merged.shape == (1, 1, 3)
    assert merged.tolist() == [[[1, 30, 30]]]


def test_merge_arq_colors_leaves_an_rgb_decode_alone() -> None:
    image = np.ones((2, 3, 3), dtype=np.uint8)

    assert merge_arq_colors(image, b"RGBG") is image


def test_merge_arq_colors_rejects_a_layout_without_three_planes() -> None:
    image = np.ones((2, 3, 4), dtype=np.uint16)

    with pytest.raises(ValueError, match="not an RGB layout"):
        merge_arq_colors(image, b"RGBC")


def test_arq_loader_merges_libraw_four_channel_stack(tmp_path) -> None:
    path = tmp_path / "frame.arq"
    _write_arq(path)
    options = {
        "gamma": (1, 1),
        "no_auto_bright": True,
        "adjust_maximum_thr": 0.0,
        "use_camera_wb": False,
        "user_wb": [1, 1, 1, 1],
        "output_bps": 16,
        "output_color": rawpy.ColorSpace.raw,
        "demosaic_algorithm": rawpy.DemosaicAlgorithm.LINEAR,
        "user_flip": 0,
    }

    context, metadata = LoaderFactory().get_loader(str(path))
    assert isinstance(context, ArqRaw)
    assert metadata["color_space"] is None
    with context as raw:
        rgb = raw.postprocess(**options)

    with rawpy.imread(str(path)) as raw:
        direct = raw.postprocess(**options)
        expected = merge_arq_colors(direct, raw.color_desc)

    assert rgb.shape == (24, 64, 3)
    np.testing.assert_array_equal(rgb, expected)


def test_arq_linear_output_decodes_three_channels(tmp_path) -> None:
    path = tmp_path / "frame.arq"
    _write_arq(path)

    rgb, wb, meta, lens = _decode_camera_raw_buffer(str(path))

    assert rgb.shape == (24, 64, 3)
    assert meta.demosaic is None
    assert wb.as_shot[:3] == (1325.0, 1024.0, 3404.0)
