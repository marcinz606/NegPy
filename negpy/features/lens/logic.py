"""Inverse lens maps in the scanning camera's linear RGB coordinates."""

from collections.abc import Iterable, Iterator
from dataclasses import replace
from functools import lru_cache

import negpy_core
import numpy as np

from negpy.domain.types import ImageBuffer
from negpy.features.lens.models import LensCorrections, LensMetadata, LensWarp
from negpy.kernel.image.logic import apply_exif_orientation

# Rows sampled down the side edges in the fill-scale search; the top and bottom rows are read whole.
_FILL_EDGE_ROWS = 64
_FILL_STEPS = 24
# Below this the profile is not a lens correction; the edge is left replicated instead.
_FILL_MIN = 0.5
# Rows of one map.
_BLOCK_ROWS = 256


def _applied(lens: LensMetadata, corrections: LensCorrections) -> tuple[LensWarp, ...]:
    return tuple(w for w in lens.warps if corrections.distortion and w.has_distortion or corrections.ca and w.has_ca)


def _lookup(
    warp: LensWarp, lens: LensMetadata, shape: tuple[int, int], channel: int, corrections: LensCorrections, pts: np.ndarray
) -> np.ndarray:
    """One map read at the nearest pixel of each (x, y) point."""
    h, w = shape
    rows = np.clip(np.rint(pts[:, 1]).astype(int), 0, h - 1)
    cols = np.clip(np.rint(pts[:, 0]).astype(int), 0, w - 1)
    out = np.empty_like(pts)
    for row in np.unique(rows):
        mx, my = warp.remap(lens, shape, int(row), int(row) + 1, channel, corrections)
        sel = rows == row
        out[sel, 0] = mx[0, cols[sel]]
        out[sel, 1] = my[0, cols[sel]]
    return out


def _edge_reads(
    lens: LensMetadata, shape: tuple[int, int], corrections: LensCorrections, applied: tuple[LensWarp, ...], scale: float
) -> bool:
    """True when every output edge pixel reads inside the image at every stage of the warp chain.

    Each stage is checked before the next lookup clamps its points: apply_lens replicates the edge
    of every intermediate image, not only of the source.
    """
    h, w = shape

    def outside(pts: np.ndarray) -> bool:
        return bool(pts[:, 0].min() < 0 or pts[:, 0].max() > w - 1 or pts[:, 1].min() < 0 or pts[:, 1].max() > h - 1)

    step = max(1, h // _FILL_EDGE_ROWS)
    side_rows = range(step, h - 1, step)
    last = replace(lens, fill_scale=scale)
    for channel in range(3) if corrections.ca else (1,):
        parts = []
        for row in (0, h - 1):
            mx, my = applied[-1].remap(last, shape, row, row + 1, channel, corrections)
            parts.append(np.stack([mx[0], my[0]], axis=1))
        for row in side_rows:
            mx, my = applied[-1].remap(last, shape, row, row + 1, channel, corrections)
            parts.append(np.array([[mx[0, 0], my[0, 0]], [mx[0, -1], my[0, -1]]]))
        pts = np.concatenate(parts).astype(np.float64)
        if outside(pts):
            return False
        for warp in reversed(applied[:-1]):
            pts = _lookup(warp, lens, shape, channel, corrections, pts)
            if outside(pts):
                return False
    return True


def _search_fill_scale(lens: LensMetadata, shape: tuple[int, int], corrections: LensCorrections, applied: tuple[LensWarp, ...]) -> float:
    if _edge_reads(lens, shape, corrections, applied, 1.0):
        return 1.0
    if not _edge_reads(lens, shape, corrections, applied, _FILL_MIN):
        return 1.0
    lo, hi = _FILL_MIN, 1.0
    for _ in range(_FILL_STEPS):
        mid = 0.5 * (lo + hi)
        if _edge_reads(lens, shape, corrections, applied, mid):
            lo = mid
        else:
            hi = mid
    return lo


_cached_fill_scale = lru_cache(maxsize=16)(_search_fill_scale)


def fill_scale(lens: LensMetadata, shape: tuple[int, ...], corrections: LensCorrections) -> float:
    """Largest scale up to 1 at which the corrected frame reads no pixel from past the source edge.

    Never above 1, so a profile is not extrapolated past the frame it was calibrated on. A CA-only
    correction keeps 1: its green map is the identity, and scaling red and blue alone would misregister them.
    """
    applied = _applied(lens, corrections)
    if not corrections.distortion or not any(w.has_distortion for w in applied):
        return 1.0
    size = (int(shape[0]), int(shape[1]))
    try:
        hash((lens, applied))
    except TypeError:  # an unhashable warp cannot key the cache
        return _search_fill_scale(lens, size, corrections, applied)
    return _cached_fill_scale(lens, size, corrections, applied)


def lens_applies(lens: LensMetadata, shape: tuple[int, ...], corrections: LensCorrections) -> bool:
    """False where `apply_lens` returns its image as it is."""
    return bool(corrections) and lens.available and min(shape[:2]) >= 2 and bool(_applied(lens, corrections))


def _warp_rows(
    source: np.ndarray, warp: LensWarp, lens: LensMetadata, corrections: LensCorrections, window: tuple[int, int, int, int]
) -> Iterator[np.ndarray]:
    """The ``window`` (top, bottom, left, right) of ``source`` through one warp, in float32 blocks of
    rows from the top, each overwritten by the next. A uint16 source is over 65535. Flat-field gains
    can exceed white before sensor unmix, so only the bottom clips."""
    top, bottom, left, right = window
    sampler = negpy_core.LensSampler()
    # One map serves the three channels unless the warp moves them apart.
    channels = range(3) if corrections.ca and warp.has_ca else (1,)
    # The grid is the frame's, whatever the window: a warp may solve its map a block at a time.
    for start in range(0, source.shape[0], _BLOCK_ROWS):
        stop = min(start + _BLOCK_ROWS, source.shape[0])
        if stop <= top or start >= bottom:
            continue
        cut = np.s_[max(top - start, 0) : bottom - start, left:right]
        maps = [warp.remap(lens, source.shape, start, stop, channel, corrections) for channel in channels]
        yield sampler.sample(source, [(np.ascontiguousarray(mx[cut]), np.ascontiguousarray(my[cut])) for mx, my in maps])


def corrected_rows(
    source: np.ndarray,
    lens: LensMetadata,
    corrections: LensCorrections = LensCorrections(True, True),
    window: tuple[int, int, int, int] | None = None,
) -> Iterator[np.ndarray]:
    """The rows of `apply_lens` in blocks from the top, each overwritten by the next, for a caller that
    reduces them. ``source`` is in sensor orientation and `lens_applies` to it; ``window`` (top,
    bottom, left, right) limits the result to that part of the frame."""
    h, w = source.shape[:2]
    source = np.ascontiguousarray(source)
    applied = _applied(lens, corrections)
    # The last warp's map is read first, at the output pixel, so the fill scale belongs to it.
    scale = fill_scale(lens, source.shape, corrections)
    filled = replace(lens, fill_scale=scale) if scale != 1.0 else lens
    for warp in applied[:-1]:
        source = _stack(_warp_rows(source, warp, lens, corrections, (0, h, 0, w)), source.shape)
    yield from _warp_rows(source, applied[-1], filled, corrections, window or (0, h, 0, w))


def _stack(blocks: Iterable[np.ndarray], shape: tuple[int, ...]) -> np.ndarray:
    out = np.empty(shape, dtype=np.float32)
    row = 0
    for block in blocks:
        out[row : row + len(block)] = block
        row += len(block)
    return out


def apply_lens(
    img: ImageBuffer,
    lens: LensMetadata,
    orientation: int = 1,
    corrections: LensCorrections = LensCorrections(True, True),
) -> ImageBuffer:
    """Apply selected embedded warps, with bounded temporary map memory. Float32, also from uint16
    (over 65535), except that an image no warp applies to comes back as it is."""
    if not lens_applies(lens, img.shape, corrections):
        return img
    inverse_orientation = {6: 8, 8: 6}.get(orientation, orientation)
    source = apply_exif_orientation(img, inverse_orientation)
    return np.ascontiguousarray(apply_exif_orientation(_stack(corrected_rows(source, lens, corrections), source.shape), orientation))
