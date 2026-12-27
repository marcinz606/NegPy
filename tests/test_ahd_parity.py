"""`ahd_postprocess` and `half_postprocess` against rawpy's own decodes. The output must be identical, every value.

Inputs are synthetic Bayer DNGs written here (all four CFA layouts, odd sizes, sizes on both sides
of the AHD tiles, per-cell black levels, and content that exercises the interpolation and clamps),
so the test runs anywhere. Set NEGPY_RAW_CORPUS to a folder of camera raws to check those as well.
"""

import os
import struct
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, Optional

import numpy as np
import pytest
import rawpy
import tifffile

from negpy.infrastructure.loaders import ahd
from negpy.infrastructure.loaders.ahd import ahd_postprocess, half_postprocess, half_samples, libraw_rgb_cam, postprocess_f32
from negpy.kernel.image.logic import uint16_to_float32

FIXED = dict(
    gamma=(1, 1),
    no_auto_bright=True,
    adjust_maximum_thr=0.0,
    output_bps=16,
    output_color=rawpy.ColorSpace.raw,
    user_flip=0,
    demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD,
)
SETTINGS = {
    "camera wb": dict(use_camera_wb=True),
    "unit wb, user_sat": dict(user_wb=[1, 1, 1, 1], user_sat=12000),
    "daylight wb": dict(),
}
CFA = {"RGGB": (0, 1, 1, 2), "BGGR": (2, 1, 1, 0), "GRBG": (1, 0, 2, 1), "GBRG": (1, 2, 0, 1)}


def _rational(x: float) -> tuple[int, int]:
    return int(round(x * 10000)), 10000


XYZ_TO_CAM = (0.6, -0.1, -0.05, -0.4, 1.3, 0.1, -0.05, 0.2, 0.6)
# Gives a DNG camera matrix whose first term LibRaw finds too small to use.
SMALL_RED = (0.73, 1.2, 1.11, 0.41, 0.31, 1.99, 1.56, -0.54, 0.65)


def write_cfa_dng(
    path: Path,
    mosaic: np.ndarray,
    cfa: tuple[int, int, int, int],
    black: tuple[int, ...] = (256,),
    white: int = 16383,
    xyz_to_cam: tuple[float, ...] = XYZ_TO_CAM,
    black_dim: tuple[int, int] = (2, 2),
    byteorder: Literal["<", ">"] = "<",
    neutral: Optional[tuple[float, ...]] = (0.5, 1.0, 0.7),
    extra: tuple[tuple, ...] = (),
) -> None:
    """A minimal Bayer DNG that LibRaw decodes: 2x2 CFA, black and white level, a colour matrix
    and an as-shot white balance. Several black levels repeat over `black_dim` (rows, columns).
    A tag in `extra` replaces the one written here."""
    tags = [
        (271, "s", 0, "NegPy", True),
        (272, "s", 0, "Synthetic", True),
        (50706, "B", 4, (1, 4, 0, 0), True),
        (50707, "B", 4, (1, 1, 0, 0), True),
        (50708, "s", 0, "NegPy Synthetic", True),
        (33421, "H", 2, (2, 2), True),
        (33422, "B", 4, cfa, True),
        (50710, "B", 3, (0, 1, 2), True),
        (50711, "H", 1, 1, True),
        *([(50713, "H", 2, black_dim, True)] if len(black) > 1 else []),
        (50714, "I", len(black), black, True),
        (50717, "I", 1, white, True),
        (50721, "2i", 9, tuple(v for x in xyz_to_cam for v in _rational(x)), True),
        (50778, "H", 1, 21, True),
        *([(50728, "2I", 3, tuple(v for x in neutral for v in _rational(x)), True)] if neutral else []),
    ]
    tags = [t for t in tags if t[0] not in {e[0] for e in extra}] + list(extra)
    tifffile.imwrite(path, mosaic, photometric=32803, extratags=tags, subfiletype=0, byteorder=byteorder)


def mosaic(content: str, h: int, w: int) -> np.ndarray:
    rng = np.random.default_rng(h * 7919 + w)
    if content == "random":
        # Full range, below black and above white included: every clamp and wrap is reached.
        return rng.integers(0, 16384, size=(h, w), dtype=np.uint16)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    smooth = 256 + 15000 * (0.5 + 0.5 * np.sin(xx / 37.0) * np.cos(yy / 23.0))
    img = smooth + rng.normal(0, 40, size=(h, w))
    # Hard edges and clipped blocks, where the two AHD directions disagree.
    img[h // 4 : h // 2, :] = np.where((xx[h // 4 : h // 2, :] // 9) % 2 == 0, 16383, 300)
    img[:, w // 3 : w // 3 + 5] = 16383
    return np.clip(img, 0, 16383).astype(np.uint16)


def compare(path: Path, kw: dict, half: bool = False) -> bool:
    """Whether negpy_core handled the file; what it returns must equal rawpy's decode."""
    with rawpy.imread(str(path)) as r:
        want = r.postprocess(**FIXED, **kw, half_size=half)
    with rawpy.imread(str(path)) as r:
        got = (half_postprocess if half else ahd_postprocess)(r, str(path), **kw)
    if got is None:
        return False
    assert got.dtype == want.dtype and got.shape == want.shape
    diff = np.argwhere(got != want)
    assert diff.size == 0, f"{len(diff)} values differ, first at {diff[0].tolist()}: {got[tuple(diff[0])]} vs {want[tuple(diff[0])]}"
    return True


# (164, 257) and (318, 507) end exactly on a band and a strip, (165, 258) one pixel into the next.
@pytest.mark.parametrize("cfa", list(CFA))
@pytest.mark.parametrize("size", [(37, 53), (164, 257), (165, 258), (318, 507), (600, 700), (1031, 517)])
@pytest.mark.parametrize("content", ["random", "edges"])
def test_synthetic_bayer_matches_rawpy(tmp_path, cfa, size, content):
    path = tmp_path / "s.dng"
    write_cfa_dng(path, mosaic(content, *size), CFA[cfa])
    for name, kw in SETTINGS.items():
        assert compare(path, kw), f"{name}: left to rawpy"


@pytest.mark.parametrize("cfa", list(CFA))
@pytest.mark.parametrize("size", [(36, 54), (37, 53), (38, 53), (37, 54), (600, 700)])
@pytest.mark.parametrize("content", ["random", "edges"])
def test_half_size_matches_rawpy(tmp_path, cfa, size, content):
    path = tmp_path / "s.dng"
    write_cfa_dng(path, mosaic(content, *size), CFA[cfa])
    for name, kw in SETTINGS.items():
        assert compare(path, kw, half=True), f"{name}: left to rawpy"


@pytest.mark.parametrize("cfa", list(CFA))
@pytest.mark.parametrize("size", [(36, 54), (37, 53), (600, 700), (1031, 517)])
def test_half_samples_are_pixels_of_the_half_size_decode(tmp_path, cfa, size):
    path, kw = tmp_path / "s.dng", SETTINGS["unit wb, user_sat"]
    write_cfa_dng(path, mosaic("random", *size), CFA[cfa])

    def window(height, width):
        assert (height, width) == ((size[0] + 1) // 2, (size[1] + 1) // 2)
        return slice(2, height - 1, 2), slice(1, width - 1, 3)

    with rawpy.imread(str(path)) as r:
        got = half_samples(r, str(path), window, **kw)
        after = r.postprocess(**FIXED, **kw, half_size=True)
    np.testing.assert_array_equal(got, after[window(*after.shape[:2])])


@pytest.mark.parametrize("size", [(37, 54), (36, 53)])
def test_half_samples_of_a_cut_cell_or_of_too_few_are_not_read(tmp_path, size):
    path = tmp_path / "s.dng"
    write_cfa_dng(path, mosaic("edges", *size), CFA["RGGB"])
    whole_h, whole_w = size[0] // 2, size[1] // 2
    with rawpy.imread(str(path)) as r:
        for rows, cols in [(None, None), (0, whole_w), (7, whole_w), (whole_h, 7)]:
            assert half_samples(r, str(path), lambda h, w: (slice(0, rows), slice(0, cols)), user_wb=[1, 1, 1, 1]) is None
        assert half_samples(r, str(path), lambda h, w: (slice(0, whole_h), slice(0, whole_w)), user_wb=[1, 1, 1, 1]) is not None


def test_half_samples_leave_pixels_that_are_not_square_to_libraw(tmp_path):
    path = tmp_path / "s.dng"
    write_cfa_dng(path, mosaic("edges", 64, 64), CFA["RGGB"], extra=((50718, "2I", 2, (2, 1, 1, 1), True),))
    with rawpy.imread(str(path)) as r:
        assert r.sizes.pixel_aspect != 1
        assert half_samples(r, str(path), lambda h, w: (slice(0, h), slice(0, w)), user_wb=[1, 1, 1, 1]) is None


def test_half_samples_leave_a_zero_that_libraw_repairs(tmp_path):
    values = mosaic("edges", 64, 64)
    values[20, 20] = 0
    for name, here in (("s.rw2", False), ("s.dng", True)):
        path = tmp_path / name
        write_cfa_dng(path, values, CFA["RGGB"])
        with rawpy.imread(str(path)) as r:
            samples = half_samples(r, str(path), lambda h, w: (slice(0, h), slice(0, w)), user_wb=[1, 1, 1, 1])
        assert (samples is not None) is here


def test_half_size_leaves_hidden_black_levels_to_rawpy(tmp_path):
    path = tmp_path / "s.dng"
    write_cfa_dng(path, mosaic("edges", 64, 64), CFA["RGGB"], black=(200, 260, 310, 290))
    assert not compare(path, SETTINGS["camera wb"], half=True)


@pytest.mark.parametrize("content", ["random", "edges"])
def test_libraw_levels_match_rawpy(tmp_path, monkeypatch, content):
    """The route for files whose black levels rawpy does not show: LibRaw applies them."""
    monkeypatch.setattr(ahd, "_levels", lambda *_: None)
    path = tmp_path / "s.dng"
    for cfa in CFA.values():
        write_cfa_dng(path, mosaic(content, 301, 403), cfa)
        assert all(compare(path, kw) for kw in SETTINGS.values())


def test_levels_are_taken_only_when_known(tmp_path):
    path = tmp_path / "s.dng"
    kw = (True, None, None)
    for black, known in [((256,), True), ((200, 260, 310, 290), False)]:
        write_cfa_dng(path, mosaic("edges", 64, 64), CFA["RGGB"], black=black)
        with rawpy.imread(str(path)) as r:
            assert (ahd._levels(r, str(path), *kw) is not None) == known
            assert ahd._levels(r, str(tmp_path / "s.crw"), *kw, ahd._read_tiff_tags(str(path))) is None
            assert ahd._levels(r, str(tmp_path / "missing.nef"), *kw) is None


def test_zero_pixels_are_checked_only_where_libraw_repairs_them(tmp_path):
    """Panasonic RW2: LibRaw fills zeros from their neighbours, so a file with one is not decoded from the sensor."""
    path = tmp_path / "s.dng"
    write_cfa_dng(path, mosaic("edges", 64, 80), CFA["RGGB"])
    with rawpy.imread(str(path)) as r:
        for name, checked in [("s.rw2", True), ("S.RW2", True), ("s.dng", False)]:
            tags = ahd._read_tiff_tags(str(path))
            assert ahd._sensor(r, str(tmp_path / name), True, None, None, tags)[-1] is checked


def test_an_image_at_black_matches_rawpy(tmp_path):
    path = tmp_path / "s.dng"
    write_cfa_dng(path, np.full((64, 80), 256, np.uint16), CFA["RGGB"])
    for kw in SETTINGS.values():
        compare(path, kw)
        compare(path, kw, half=True)


def test_black_level_per_cell_position(tmp_path):
    path = tmp_path / "s.dng"
    write_cfa_dng(path, mosaic("edges", 200, 300), CFA["GRBG"], black=(200, 260, 310, 290))
    for kw in SETTINGS.values():
        assert compare(path, kw)


@pytest.mark.parametrize("byteorder", ["<", ">"])
@pytest.mark.parametrize("dim, here", [((1, 2), True), ((2, 1), True), ((2, 2), True), ((2, 4), False), ((4, 2), False), ((4, 4), False)])
def test_only_a_black_pattern_that_fits_a_cell_is_decoded_here(tmp_path, dim, here, byteorder):
    """LibRaw applies a wider one to a half-size image per cell, so its cells are not the mosaic."""
    path = tmp_path / "s.dng"
    black = tuple(range(200, 200 + 30 * dim[0] * dim[1], 30))
    write_cfa_dng(path, mosaic("edges", 90, 120), CFA["RGGB"], black=black, black_dim=dim, byteorder=byteorder)
    for kw in SETTINGS.values():
        assert compare(path, kw) == here
        assert not compare(path, kw, half=True)


def test_a_dng_named_cr3_keeps_its_black_pattern(tmp_path):
    path = tmp_path / "s.cr3"
    write_cfa_dng(path, mosaic("edges", 90, 120), CFA["RGGB"], black=tuple(range(200, 680, 30)), black_dim=(4, 4))
    for kw in SETTINGS.values():
        assert not compare(path, kw)
        assert not compare(path, kw, half=True)


def test_uncertain_files_are_left_to_rawpy(tmp_path):
    path = tmp_path / "s.dng"
    write_cfa_dng(path, mosaic("edges", 64, 64), CFA["RGGB"])
    with rawpy.imread(str(path)) as r:
        assert libraw_rgb_cam(r, str(path)) is not None
        # The same file read as another format: its matrix is not the one LibRaw computes.
        assert libraw_rgb_cam(r, str(tmp_path / "s.nef")) is None
        assert ahd_postprocess(r, str(tmp_path / "s.nef")) is None
    assert ahd_postprocess(object(), str(path)) is None


@pytest.mark.parametrize("xyz_to_cam", [(0.0,) * 9, tuple(-x for x in XYZ_TO_CAM)])
def test_a_matrix_that_proves_nothing_is_left_to_rawpy(tmp_path, xyz_to_cam):
    """An empty or negative matrix gives the multipliers LibRaw starts from, whether it used it or not."""
    path = tmp_path / "s.dng"
    write_cfa_dng(path, mosaic("edges", 64, 80), CFA["RGGB"], xyz_to_cam=xyz_to_cam)
    with rawpy.imread(str(path)) as r:
        assert list(r.daylight_whitebalance[:3]) == [1, 1, 1]
        assert libraw_rgb_cam(r, str(path)) is None


def test_postprocess_takes_only_plain_decodes(tmp_path, monkeypatch):
    """Every other setting goes to rawpy, and either way the result is rawpy's."""
    monkeypatch.setattr(ahd.negpy_core, "AHD_HAS_SIMD", True)
    path = tmp_path / "s.dng"
    write_cfa_dng(path, mosaic("edges", 90, 120), CFA["GBRG"])
    taken = []
    for name in ("ahd_postprocess", "half_postprocess"):
        real = getattr(ahd, name)
        monkeypatch.setattr(ahd, name, lambda *a, real=real, name=name, **k: taken.append(name) or real(*a, **k))
    plain = dict(FIXED, use_camera_wb=True, user_wb=None, user_sat=None, highlight_mode=0, bright=1.0, half_size=False)
    half = dict(plain, half_size=True, demosaic_algorithm=rawpy.DemosaicAlgorithm.LINEAR)
    cases = [
        (plain, ["ahd_postprocess"]),
        (dict(plain, highlight_mode=rawpy.HighlightMode.Clip), ["ahd_postprocess"]),
        (dict(plain, half_size=True), ["half_postprocess"]),
        (half, ["half_postprocess"]),
        (dict(half, highlight_mode=5, bright=2.0), []),
        (dict(half, bright=2.0), []),
        (dict(plain, bright=2.0), []),
        (dict(half, gamma=(2.222, 4.5)), []),
        (dict(half, four_color_rgb=True), []),
        (dict(plain, highlight_mode=5, bright=2.0), []),
        (dict(plain, demosaic_algorithm=rawpy.DemosaicAlgorithm.VNG), []),
        (dict(plain, gamma=(2.222, 4.5)), []),
        (dict(plain, output_bps=8), []),
        (dict(plain, four_color_rgb=True), []),
        ({k: v for k, v in plain.items() if k != "user_flip"}, []),
        ({k: v for k, v in plain.items() if k != "demosaic_algorithm"}, []),
    ]
    for settings, want_taken in cases:
        taken.clear()
        with rawpy.imread(str(path)) as r:
            want = r.postprocess(**settings)
        with rawpy.imread(str(path)) as r:
            np.testing.assert_array_equal(ahd.postprocess(r, str(path), **settings), want)
        assert taken == want_taken, settings


@pytest.mark.parametrize(
    "simd, flags, here",
    [
        (True, {"OPENMP": True}, True),
        (True, {"OPENMP": False}, True),
        (False, {"OPENMP": True}, False),
        (False, {"OPENMP": False}, True),
        (False, None, True),
    ],
)
def test_ahd_runs_here_with_simd_or_a_single_core_libraw(tmp_path, monkeypatch, simd, flags, here):
    path = tmp_path / "s.dng"
    write_cfa_dng(path, mosaic("edges", 64, 80), CFA["RGGB"])
    taken = []
    for name in ("ahd_postprocess", "half_postprocess"):
        monkeypatch.setattr(ahd, name, lambda *a, name=name, **k: taken.append(name))
    monkeypatch.setattr(ahd.negpy_core, "AHD_HAS_SIMD", simd)
    monkeypatch.setattr(rawpy, "flags", flags)
    with rawpy.imread(str(path)) as r:
        ahd.postprocess(r, str(path), **FIXED)
        ahd.postprocess(r, str(path), **FIXED, half_size=True)
    assert taken == ["ahd_postprocess"] * here + ["half_postprocess"]


@pytest.mark.parametrize("black", [(256,), (200, 260, 310, 290)])
def test_postprocess_f32_matches_uint16_to_float32(tmp_path, monkeypatch, black):
    monkeypatch.setattr(ahd.negpy_core, "AHD_HAS_SIMD", True)
    path = tmp_path / "s.dng"
    write_cfa_dng(path, mosaic("edges", 301, 403), CFA["GRBG"], black=black)
    for kw in SETTINGS.values():
        for half in (False, True):
            with rawpy.imread(str(path)) as r:
                want = uint16_to_float32(r.postprocess(**FIXED, **kw, half_size=half))
            with rawpy.imread(str(path)) as r:
                got = postprocess_f32(r, str(path), **FIXED, **kw, half_size=half)
            assert got.dtype == np.float32 and got.shape == want.shape
            np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize(
    "file",
    [
        dict(),
        dict(neutral=None),
        dict(neutral=(0.0, 1.0, 0.7)),
        dict(white=100),
        dict(white=256),
        dict(xyz_to_cam=SMALL_RED),
        dict(extra=((50718, "2I", 2, (2, 1, 1, 1), True),)),
        dict(extra=((33422, "B", 4, (0, 1, 3, 2), True), (50710, "B", 4, (0, 1, 2, 3), True))),
        dict(extra=((50711, "H", 1, 2, True),)),
    ],
    ids=["plain", "no balance", "no red", "white below black", "white at black", "small red", "wide pixels", "four colours", "45 degrees"],
)
def test_odd_files_and_settings_match_rawpy(tmp_path, monkeypatch, file):
    monkeypatch.setattr(ahd.negpy_core, "AHD_HAS_SIMD", True)
    path = tmp_path / "s.dng"
    write_cfa_dng(path, mosaic("edges", 90, 121), CFA["RGGB"], **file)
    balances = [dict(use_camera_wb=True), dict(), dict(user_wb=[0, 1, 1, 1]), dict(user_wb=[2, 0, 1, 0]), dict(user_wb=[2, 1, 0, 1])]
    for kw in [*balances, dict(user_sat=0), dict(user_sat=-1), dict(user_sat=100)]:
        for half in (False, True):
            with rawpy.imread(str(path)) as r:
                want = r.postprocess(**FIXED, **kw, half_size=half)
            with rawpy.imread(str(path)) as r:
                got = ahd.postprocess(r, str(path), **FIXED, **kw, half_size=half)
            np.testing.assert_array_equal(got, want, err_msg=f"{kw}, half {half}")


def test_the_white_level_counts_from_the_lowest_black(tmp_path):
    path = str(tmp_path / "s.nef")
    raw = SimpleNamespace(daylight_whitebalance=[2.0, 1.0, 1.5, 0.0], black_level_per_channel=[200, 210, 190, 205], white_level=16383)
    tags = ahd._TiffTags(set(), set(), False)
    assert ahd._levels(raw, path, False, None, None, tags) == ([200, 210, 190, 205], [2.0, 1.0, 1.5, 0.0], 16383 - 190)


@pytest.mark.parametrize("order", ["<", ">"])
@pytest.mark.parametrize("dims", [[(4, 4), (1, 1)], [(1, 1), (4, 4)], [(2, 2), (1, 2)]])
def test_every_ifd_is_searched_for_a_wide_black_pattern(tmp_path, order, dims):
    path = tmp_path / "s.dng"
    data = {"<": b"II", ">": b"MM"}[order] + struct.pack(order + "HI", 42, 8)
    for i, dim in enumerate(dims):
        following = 8 + 18 * (i + 1) if i + 1 < len(dims) else 0
        data += struct.pack(order + "HHHIHHI", 1, 50713, 3, 2, *dim, following)
    path.write_bytes(data)
    assert ahd._read_tiff_tags(str(path)) == ({50713}, {50713}, any(max(d) > 2 for d in dims))


def test_corrupt_or_truncated_tiff_headers_fall_back_cleanly(tmp_path):
    bad = tmp_path / "bad.dng"
    for payload in (
        b"",
        b"II*\x00\x08\x00\x00\x00\x10\x00\x00\x00\x00\x00",  # truncated IFD entries
        b"II+\x00\x08\x00\x00\x00\x00\x00",  # BigTIFF magic 43
    ):
        bad.write_bytes(payload)
        assert not ahd._is_dng(str(bad))
        assert not ahd._without_black_pattern(str(bad))


@pytest.mark.parametrize("black", [(256,), (200, 260, 310, 290)])
def test_the_app_decodes_match_rawpy(tmp_path, monkeypatch, black):
    """Export, previews, detection, linear export and capture: the same pixels and metadata
    with the negpy_core decode as with rawpy alone."""
    monkeypatch.setattr(ahd.negpy_core, "AHD_HAS_SIMD", True)
    from negpy.domain.models import WorkspaceConfig
    from negpy.infrastructure.capture.raw_demosaic import linear_demosaic
    from negpy.services.export.linear_output import _decode_camera_raw_buffer
    from negpy.services.rendering.image_processor import ImageProcessor
    from negpy.services.rendering.preview_manager import PreviewManager

    path = tmp_path / "s.dng"
    write_cfa_dng(path, mosaic("edges", 301, 402), CFA["RGGB"], black=black)

    default = WorkspaceConfig()
    config = replace(default, process=replace(default.process, demosaic_export="AHD"))

    def decodes():
        rgb, meta = ImageProcessor()._decode_sensor_rgb(str(path), linear_raw=False, demosaic="AHD")
        export_f32, _, _ = ImageProcessor()._load_source_f32(str(path), config)
        preview, dims, _ = PreviewManager().load_linear_preview(str(path), full_resolution=True, demosaic="AHD")
        small, small_dims, _ = PreviewManager().load_linear_preview(str(path))
        detection = PreviewManager().decode_for_detection(str(path))
        fast, _ = ImageProcessor()._decode_sensor_rgb(str(path), linear_raw=True, fast=True)
        linear, wb, _, lens = _decode_camera_raw_buffer(str(path), "AHD")
        capture = [linear_demosaic(str(path), half_size=h) for h in (False, True)]
        full = [rgb, export_f32, meta["cam_xyz"], meta["camera_wb"], preview, dims, linear, wb, lens]
        return [*full, small, small_dims, detection, fast, *capture]

    taken = []
    for name in ("ahd_postprocess", "half_postprocess"):
        real = getattr(ahd, name)
        monkeypatch.setattr(
            ahd, name, lambda *a, real=real, name=name, **k: taken.append((name, k.get("as_float32", False))) or real(*a, **k)
        )
    got = decodes()
    # (decode, straight to float32): only the export is.
    want = {("ahd_postprocess", True): 2, ("ahd_postprocess", False): 3, ("half_postprocess", False): 4}
    assert Counter(taken) == want
    for name in ("ahd_postprocess", "half_postprocess"):
        monkeypatch.setattr(ahd, name, lambda *a, **k: None)
    for g, w in zip(got, decodes(), strict=True):
        if isinstance(w, np.ndarray):
            np.testing.assert_array_equal(g, w)
        else:
            assert g == w


CORPUS = os.environ.get("NEGPY_RAW_CORPUS")


@pytest.mark.skipif(not CORPUS, reason="set NEGPY_RAW_CORPUS to a folder of camera raws")
def test_camera_raws_match_rawpy():
    files = sorted(p for p in Path(CORPUS or ".").iterdir() if p.is_file())
    assert files, "NEGPY_RAW_CORPUS has no files"
    for p in files:
        for name, kw in SETTINGS.items():
            for half in (False, True):
                case = f"{p.name}, {name}, {'half' if half else 'full'} size"
                try:
                    done = compare(p, kw, half)
                except AssertionError as e:
                    raise AssertionError(f"{case}: {e}") from None
                print(f"{case}: {'negpy_core' if done else 'left to rawpy'}")
