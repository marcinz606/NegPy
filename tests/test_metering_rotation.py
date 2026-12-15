"""The meters read the same picture whatever way it is turned.

A scan carries no orientation, so a frame can be turned and the picture stays the
same. The measurement must stay with it: the meters read the picture's own pixels,
and a turn must not move the strip of pixels they read.
"""

import numpy as np
import pytest

from negpy.features.exposure.normalization import _block_median_grid, prefilter_log_grid
from negpy.services.ai.metering import _resize_mask


def _picture() -> np.ndarray:
    """A picture with a bright band at the top and a dark one at the bottom."""
    rng = np.random.default_rng(17)
    img = rng.random((1199, 1600, 3), dtype=np.float32) * 0.4 + 0.2
    img[:120] += 0.5
    img[-120:] -= 0.15
    return np.ascontiguousarray(img)


def _turned(img: np.ndarray, turns: int) -> np.ndarray:
    """The picture turned a quarter turn clockwise, `turns` times."""
    return np.ascontiguousarray(np.rot90(img, -turns % 4))


def test_the_grid_reads_the_same_cells_after_a_turn() -> None:
    """The grid the meters read holds the same cells after a turn."""
    img = _picture()
    grid = _block_median_grid(img)

    turned = _block_median_grid(_turned(img, 1))
    assert turned.shape == np.rot90(grid, -1 % 4).shape
    np.testing.assert_allclose(turned, np.rot90(grid, -1 % 4), atol=1e-6)


def test_the_grid_is_the_same_wherever_the_picture_is_turned() -> None:
    """A turn keeps the grid on the same picture, cell for cell."""
    img = _picture()
    straight = _block_median_grid(img)

    for turns in (1, 2, 3):
        turned = _block_median_grid(_turned(img, turns))
        expected = np.rot90(straight, -turns % 4)
        assert turned.shape == expected.shape, f"a {turns} turn changes the grid's shape"
        np.testing.assert_allclose(turned, expected, atol=1e-6)


def test_the_picture_is_trimmed_from_both_ends_alike() -> None:
    """The trim takes the same pixels from both ends, so a turn keeps the same strip."""
    img = _picture()
    straight = _block_median_grid(img)

    for turns in (1, 2, 3):
        turned = _block_median_grid(_turned(img, turns))
        expected = np.rot90(straight, -turns % 4)
        assert turned.shape == expected.shape
        np.testing.assert_allclose(turned, expected, atol=1e-6)


def test_the_meters_read_the_same_strip_after_a_turn() -> None:
    """The anchor reading does not follow the turn."""
    import negpy_core

    from negpy.features.exposure.normalization import (
        LogNegativeBounds,
        _activity_gate,
        _meter_norm,
    )
    from negpy.features.exposure.models import EXPOSURE_CONSTANTS

    img = _picture()
    bounds = LogNegativeBounds((-1.76, -1.79, -2.44), (-0.65, -0.74, -1.22))
    clip = float(EXPOSURE_CONSTANTS["anchor_trim_clip"])
    gate = _activity_gate()

    def anchor(grid: np.ndarray) -> float:
        return float(negpy_core.textured_anchor(np.ascontiguousarray(grid), _meter_norm(bounds), gate, clip))

    straight = prefilter_log_grid(img)
    for turns in (1, 2, 3):
        turned = prefilter_log_grid(_turned(img, turns))
        assert turned.shape == np.rot90(straight, -turns % 4).shape
        # The block means are summed in the grid's own order, so a turn changes the
        # order of the float32 sum and the reading moves in its last bits.
        assert anchor(turned) == pytest.approx(anchor(straight), abs=1e-6)


def test_the_region_survives_a_turn() -> None:
    """A region drawn on the picture stays on the same content after a turn."""
    mask = np.zeros((480, 640), dtype=np.uint8)
    mask[200:260, 300:360] = 1

    straight = _resize_mask(mask, 1600 / 640, 1199 / 480)
    for turns in (1, 2, 3):
        turned = np.ascontiguousarray(np.rot90(mask, -turns % 4))
        # A quarter turn swaps the picture's width and height, so the region is placed
        # on the frame the turn gives it.
        target_height, target_width = (1199, 1600) if turns % 2 == 0 else (1600, 1199)
        placed = _resize_mask(turned, target_width / turned.shape[1], target_height / turned.shape[0])
        expected = np.rot90(straight, -turns % 4)
        assert placed.shape == expected.shape
        np.testing.assert_array_equal(placed, expected)
