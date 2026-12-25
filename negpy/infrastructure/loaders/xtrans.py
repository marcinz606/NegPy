"""One-third-size decode of a Fuji X-Trans RAW, with no demosaic.

The X-Trans 6x6 CFA is four 3x3 blocks of 2 red, 5 green and 2 blue photosites. The mean of each
color in a block is one measured RGB pixel. LibRaw's `half_size` bins 2x2 and cannot do this: a 2x2
block of this CFA can have no red or no blue photosite.
"""

from typing import Any, Callable, Optional, Sequence, Tuple

import negpy_core
import numpy as np

_BLOCK = 3
_PERIOD = 6
# Photosites of each color (R, G, B) in a correctly aligned 3x3 block.
_BLOCK_COUNTS = (2, 5, 2)


def visible_pattern(raw: Any) -> np.ndarray:
    """The 6x6 CFA from the first visible photosite, as LibRaw color indices.

    `raw_pattern` starts at the corner of the full sensor, and rawpy fills it and
    `raw_colors_visible` with wrong values for a margin above 6.
    """
    top, left = raw.sizes.top_margin, raw.sizes.left_margin
    return np.array([[raw.raw_color(top + y, left + x) for x in range(_PERIOD)] for y in range(_PERIOD)], dtype=np.uint8)


def rgb_pattern(raw: Any) -> Optional[np.ndarray]:
    """The visible 6x6 CFA as RGB indices (R=0, G=1, B=2), or None for any other CFA."""
    if np.shape(raw.raw_pattern) != (_PERIOD, _PERIOD):
        return None
    pattern = visible_pattern(raw)
    desc = raw.color_desc.decode("ascii", errors="ignore").upper()
    if int(pattern.max()) >= len(desc):
        return None
    rgb = np.array(["RGB".find(letter) for letter in desc], dtype=np.int8)[pattern]
    return None if (rgb < 0).any() else rgb.astype(np.uint8)


def find_block_phase(pattern: np.ndarray) -> Optional[Tuple[int, int]]:
    """The (row, column) offset at which each 3x3 block holds 2 red, 5 green and 2 blue.

    The visible area does not always start on a block boundary. An offset that is wrong by one
    photosite gives blocks of 1 red and 3 blue, and that changes the color.
    """
    for oy in range(_BLOCK):
        for ox in range(_BLOCK):
            shifted = np.roll(pattern, (-oy, -ox), axis=(0, 1))
            blocks = shifted.reshape(2, _BLOCK, 2, _BLOCK).transpose(0, 2, 1, 3).reshape(4, _BLOCK * _BLOCK)
            if all(tuple(np.bincount(block, minlength=3)) == _BLOCK_COUNTS for block in blocks):
                return oy, ox
    return None


def xtrans_third(
    raw: Any,
    wb: Optional[Sequence[float]] = None,
    user_sat: Optional[int] = None,
    window: Optional[Callable[[int, int], tuple[slice, slice]]] = None,
) -> Optional[np.ndarray]:
    """Decode an X-Trans RAW to an (H/3, W/3, 3) uint16 buffer in sensor RGB.

    The levels follow LibRaw's `postprocess()` with `output_color=raw`, a linear gamma,
    `no_auto_bright` and highlight mode Clip: the black level comes off each photosite, the white
    balance gains are divided by the smallest one, each photosite clips at the saturation level
    after its gain, and the saturation level becomes 65535.

    `wb` is the (R, G, B) gains, or None for a neutral decode. `user_sat` is the saturation level
    with the black level taken off, or None for the file's white level.

    `window` gives the evenly spaced rows and columns wanted of an image of that height and width.
    Only their blocks are decoded.

    Returns None when the CFA is not X-Trans or its layout is unknown, or when `window` wants less than
    two rows or columns. The caller then needs the full decode.
    """
    pattern = rgb_pattern(raw)
    phase = None if pattern is None else find_block_phase(pattern)
    if pattern is None or phase is None:
        return None
    oy, ox = phase
    mosaic = raw.raw_image_visible[oy:, ox:]
    if min(mosaic.shape) < _BLOCK:
        return None
    pattern = np.roll(pattern, (-oy, -ox), axis=(0, 1))
    if window is not None:
        sides = [n // _BLOCK for n in mosaic.shape]
        blocks = [np.arange(n)[at] for n, at in zip(sides, window(*sides))]
        ys, xs = ((_BLOCK * at[:, None] + np.arange(_BLOCK)).ravel() for at in blocks)
        if min(ys.size, xs.size) < _PERIOD:
            return None
        mosaic = mosaic[np.ix_(ys, xs)]
        # Evenly spaced blocks all have one place in the CFA or alternate between two, so their first two repeat.
        pattern = pattern[np.ix_(ys[:_PERIOD] % _PERIOD, xs[:_PERIOD] % _PERIOD)]

    black = np.array((raw.black_level_per_channel or [0, 0, 0])[:3], dtype=np.float64)
    saturation = float(user_sat or raw.white_level - black.min())
    gains = np.ones(3) if wb is None else np.array(wb[:3], dtype=np.float64)
    if saturation <= 0 or not np.isfinite(gains).all() or gains.min() <= 0:
        return None
    gains /= gains.min()
    return negpy_core.xtrans_third(
        np.ascontiguousarray(mosaic),
        np.ascontiguousarray(pattern),
        black.tolist(),
        (saturation / gains).tolist(),
        (gains * 65535.0 / saturation).tolist(),
    )
