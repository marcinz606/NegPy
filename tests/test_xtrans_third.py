"""The one-third-size X-Trans decode: block alignment, LibRaw-equivalent scaling, and when it runs."""

from types import SimpleNamespace

import numpy as np
import pytest
import rawpy
from test_ahd_parity import write_cfa_dng
from xtrans_cfa import XTRANS_CFA, write_xtrans_dng

from negpy.infrastructure.loaders.helpers import NonStandardFileWrapper, fast_neutral_samples, fast_postprocess
from negpy.infrastructure.loaders.xtrans import find_block_phase, xtrans_third

_BLACK = 1020
_WHITE = 16383


def _raw(mosaic: np.ndarray, pattern: np.ndarray = XTRANS_CFA) -> SimpleNamespace:
    return SimpleNamespace(
        raw_pattern=pattern,
        raw_color=lambda y, x: int(pattern[y % len(pattern), x % len(pattern)]),
        sizes=SimpleNamespace(top_margin=0, left_margin=0),
        color_desc=b"RGBG",
        raw_image_visible=mosaic,
        black_level_per_channel=[_BLACK] * 4,
        white_level=_WHITE,
    )


def _flat_mosaic(pattern: np.ndarray, levels: tuple, shape: tuple = (36, 48)) -> np.ndarray:
    """A mosaic where each photosite holds the level of its color, above the black level."""
    reps = (shape[0] // 6 + 1, shape[1] // 6 + 1)
    colors = np.tile(pattern, reps)[: shape[0], : shape[1]]
    return (np.asarray(levels, dtype=np.uint16)[colors] + _BLACK).astype(np.uint16)


def test_phase_of_an_aligned_pattern_is_zero() -> None:
    assert find_block_phase(XTRANS_CFA) == (0, 0)


@pytest.mark.parametrize("oy", range(6))
@pytest.mark.parametrize("ox", range(6))
def test_each_shift_of_the_pattern_has_a_phase_with_whole_blocks(oy: int, ox: int) -> None:
    shifted = np.roll(XTRANS_CFA, (oy, ox), axis=(0, 1))
    phase = find_block_phase(shifted)
    assert phase is not None
    aligned = np.roll(shifted, (-phase[0], -phase[1]), axis=(0, 1))
    for by in (0, 3):
        for bx in (0, 3):
            block = aligned[by : by + 3, bx : bx + 3]
            assert [int((block == c).sum()) for c in range(3)] == [2, 5, 2]


def test_a_shift_of_one_photosite_changes_the_phase() -> None:
    """The offset (0, 0) on this shift gives blocks of 1 red and 3 blue."""
    shifted = np.roll(XTRANS_CFA, (0, 2), axis=(0, 1))
    block = shifted[:3, :3]
    assert sorted(int((block == c).sum()) for c in (0, 2)) == [1, 3]
    assert find_block_phase(shifted) != (0, 0)


def test_bayer_pattern_is_not_decoded() -> None:
    raw = _raw(np.zeros((12, 12), dtype=np.uint16), pattern=np.array([[0, 1], [3, 2]], dtype=np.uint8))
    assert xtrans_third(raw) is None


def test_flat_colors_decode_to_their_scaled_levels() -> None:
    levels = (1000, 4000, 2000)
    out = xtrans_third(_raw(_flat_mosaic(XTRANS_CFA, levels)))
    assert out is not None
    assert out.shape == (12, 16, 3) and out.dtype == np.uint16
    expected = np.rint(np.asarray(levels) * 65535.0 / (_WHITE - _BLACK))
    for c in range(3):
        assert np.all(out[..., c] == expected[c])


@pytest.mark.parametrize("oy,ox", [(1, 0), (0, 2), (2, 1)])
def test_shifted_pattern_gives_the_same_colors(oy: int, ox: int) -> None:
    """A wrong alignment mixes 1 red with 3 blue in a block and changes the mean."""
    levels = (1000, 4000, 2000)
    pattern = np.roll(XTRANS_CFA, (oy, ox), axis=(0, 1))
    out = xtrans_third(_raw(_flat_mosaic(pattern, levels), pattern=pattern))
    assert out is not None
    expected = np.rint(np.asarray(levels) * 65535.0 / (_WHITE - _BLACK))
    for c in range(3):
        assert np.all(out[..., c] == expected[c])


@pytest.mark.parametrize("margins", [(6, 6), (2, 0), (0, 2), (4, 2), (3, 0), (14, 0), (0, 14)])
def test_sensor_margins_do_not_change_the_colors(tmp_path, margins: tuple) -> None:
    mosaic = np.array([3000, 6000, 9000], dtype=np.uint16)[np.tile(XTRANS_CFA, (100, 100))]
    decoded = []
    for m in ((0, 0), margins):
        path = tmp_path / f"{m[0]}_{m[1]}.dng"
        write_xtrans_dng(path, mosaic, m)
        with rawpy.imread(str(path)) as raw:
            assert (raw.sizes.top_margin, raw.sizes.left_margin) == m
            decoded.append(xtrans_third(raw))
    assert decoded[0] is not None and decoded[1] is not None
    np.testing.assert_array_equal(decoded[1], decoded[0])


def test_white_balance_is_divided_by_the_smallest_gain() -> None:
    levels = (1000, 4000, 2000)
    out = xtrans_third(_raw(_flat_mosaic(XTRANS_CFA, levels)), wb=[751.0, 302.0, 424.0])
    assert out is not None
    gains = np.array([751.0, 302.0, 424.0]) / 302.0
    expected = np.rint(np.asarray(levels) * gains * 65535.0 / (_WHITE - _BLACK))
    assert np.all(np.abs(out[0, 0].astype(np.int64) - expected) <= 1)


def test_user_sat_sets_the_level_that_decodes_to_white() -> None:
    out = xtrans_third(_raw(_flat_mosaic(XTRANS_CFA, (5000, 5000, 5000))), user_sat=5000)
    assert out is not None
    assert np.all(out == 65535)


def test_photosites_below_black_decode_to_zero() -> None:
    mosaic = np.full((12, 12), _BLACK - 30, dtype=np.uint16)
    out = xtrans_third(_raw(mosaic))
    assert out is not None
    assert np.all(out == 0)


def test_size_that_is_not_a_multiple_of_six_is_cut_to_whole_blocks() -> None:
    out = xtrans_third(_raw(_flat_mosaic(XTRANS_CFA, (1000, 4000, 2000), shape=(40, 47))))
    assert out is not None
    assert out.shape == (13, 15, 3)
    expected = np.rint(np.array([1000, 4000, 2000]) * 65535.0 / (_WHITE - _BLACK))
    for c in range(3):
        assert np.all(out[..., c] == expected[c])


class _Libraw:
    """Records the one decode LibRaw runs, over a fake mosaic."""

    camera_whitebalance = [2.0, 1.0, 1.5, 0.0]

    def __init__(self, pattern: np.ndarray) -> None:
        self.__dict__.update(_raw(_flat_mosaic(pattern, (1000, 4000, 2000)), pattern).__dict__)
        self.decoded: list = []

    def postprocess(self, **kwargs: object) -> str:
        self.decoded.append(kwargs)
        return "libraw"


_AHD = {"demosaic_algorithm": rawpy.DemosaicAlgorithm.AHD}


def test_fast_decode_of_bayer_is_half_size() -> None:
    raw = _Libraw(np.array([[0, 1], [1, 2]], dtype=np.uint8))
    assert fast_postprocess(raw, "/x.raf", **_AHD) == "libraw"
    assert raw.decoded == [{**_AHD, "half_size": True}]


@pytest.mark.parametrize(
    "wb_args,gains",
    [
        ({"use_camera_wb": False, "user_wb": [1, 1, 1, 1]}, [1.0, 1.0, 1.0]),
        ({"use_camera_wb": True, "user_wb": None}, [2.0, 1.0, 1.5]),
        ({"use_camera_wb": False, "user_wb": [3.0, 2.0, 2.0, 2.0]}, [1.5, 1.0, 1.0]),
    ],
)
def test_fast_decode_of_xtrans_bins_with_the_white_balance_asked_for(wb_args: dict, gains: list) -> None:
    raw = _Libraw(XTRANS_CFA)
    out = fast_postprocess(raw, "/x.raf", highlight_mode=0, **wb_args, **_AHD)
    assert not raw.decoded
    expected = np.array([1000, 4000, 2000]) * gains * 65535.0 / (_WHITE - _BLACK)
    assert np.all(np.abs(out.astype(np.int64) - np.rint(expected)) <= 1)


@pytest.mark.parametrize(
    "pattern,highlight_mode",
    [(XTRANS_CFA, 2), (np.zeros((6, 6), dtype=np.uint8), 0)],
    ids=["highlight reconstruction", "unknown layout"],
)
def test_xtrans_that_cannot_bin_decodes_full_size_in_one_pass(pattern: np.ndarray, highlight_mode: int) -> None:
    raw = _Libraw(pattern)
    assert fast_postprocess(raw, "/x.raf", highlight_mode=highlight_mode, **_AHD) == "libraw"
    assert raw.decoded == [{"highlight_mode": highlight_mode, "demosaic_algorithm": rawpy.DemosaicAlgorithm.PPG}]


def test_fast_decode_leaves_a_decoded_source_at_full_size() -> None:
    wrapper = NonStandardFileWrapper(data=np.zeros((8, 6, 3), dtype=np.float32))
    assert fast_postprocess(wrapper, "/x.tif", gamma=(1, 1), output_bps=16).shape == (8, 6, 3)


@pytest.mark.parametrize("margins", [(0, 0), (4, 2), (14, 6)])
@pytest.mark.parametrize("sensor", ["bayer", "xtrans"])
@pytest.mark.parametrize("user_sat", [None, 9000])
def test_neutral_samples_are_pixels_of_the_fast_decode(tmp_path, sensor: str, margins: tuple, user_sat: int | None) -> None:
    path, (top, left) = tmp_path / "s.dng", margins
    mosaic = np.random.default_rng(1).integers(300, 16000, (300, 420), dtype=np.uint16)
    if sensor == "xtrans":
        write_xtrans_dng(path, mosaic, margins)
    else:
        active = (50829, "I", 4, (top, left, top + 300, left + 420), True)
        write_cfa_dng(path, np.pad(mosaic, ((top, 0), (left, 0))), (0, 1, 1, 2), extra=(active,))

    def window(height: int, width: int) -> tuple[slice, slice]:
        return slice(height // 8, height - height // 8, 3), slice(width // 8, width - width // 8, 3)

    with rawpy.imread(str(path)) as raw:
        assert (raw.sizes.top_margin, raw.sizes.left_margin) == margins
        got = fast_neutral_samples(raw, str(path), window, user_sat)
        settings = dict(gamma=(1, 1), no_auto_bright=True, adjust_maximum_thr=0.0, output_bps=16, user_flip=0)
        full = fast_postprocess(raw, str(path), **settings, output_color=rawpy.ColorSpace.raw, user_wb=[1, 1, 1, 1], user_sat=user_sat)
    np.testing.assert_array_equal(got, full[window(*full.shape[:2])])


@pytest.mark.parametrize("step", [1, 2, 3, 4])
def test_xtrans_samples_are_pixels_of_the_whole_decode(step: int) -> None:
    # A CFA whose whole blocks start one photosite in, on a side that then ends inside a block.
    raw = _raw(np.random.default_rng(2).integers(0, _WHITE, (102, 132), dtype=np.uint16), np.roll(XTRANS_CFA, (1, 2), axis=(0, 1)))
    assert find_block_phase(raw.raw_pattern) == (0, 1)
    full = xtrans_third(raw, (2.0, 1.0, 1.5), 12000)
    for first in (0, 1):
        at = slice(first, None, step), slice(1 - first, None, step + 1)
        np.testing.assert_array_equal(xtrans_third(raw, (2.0, 1.0, 1.5), 12000, lambda h, w: at), full[at])


def test_xtrans_samples_need_two_rows_and_two_columns() -> None:
    raw = _raw(np.full((36, 48), 5000, dtype=np.uint16))
    for rows, cols, taken in [(2, 2, True), (1, 2, False), (2, 1, False), (0, 2, False)]:
        got = xtrans_third(raw, window=lambda h, w: (slice(0, rows), slice(0, cols)))
        assert (got is not None) is taken
