"""Registration of a separately exposed infrared frame onto its visible frame.

The two shots differ by camera shake and by the lens, which focuses infrared at another
distance and so at another magnification: a shift and a uniform scale. Dust and the film
holder block both lights, so they are what the two frames share.
"""

from typing import List, Optional, Tuple

import negpy_core
import numpy as np

from negpy.features.retouch.logic import downsample_ir
from negpy.kernel.system.logging import get_logger

logger = get_logger(__name__)

# Long edge the registration reads at: the dust must survive, and it bounds the cost.
_PROBE_EDGE = 2048
# Tiles along the long and the short edge of the frame.
_GRID = (6, 4)
# Largest offset accepted, as a fraction of the long edge. Past it the match is chance.
_MAX_SHIFT = 0.02
# Largest departure from equal magnification.
_MAX_SCALE = 0.02
# Correlation peak over the spread of the search window, in sigma, below which a tile shows no match.
_MIN_PEAK = 6.0
# Tiles that agree on one transform, and how closely in probe px.
_MIN_TILES = 4
_AGREE_PX = 1.5
# Widest mark the dips keep, in probe px.
_MARK_PX = 15
# Grain and sensor noise dips this many sigma past the median and says nothing.
_NOISE_SIGMA = 5.0
# Dips deeper than this say nothing more about where a defect is.
_DIP_CAP = 0.5


def _gray(img: np.ndarray) -> np.ndarray:
    plane = np.ascontiguousarray(img, dtype=np.float32)
    return plane if plane.ndim == 2 else np.ascontiguousarray(plane.mean(axis=2, dtype=np.float32))


def _dips(plane: np.ndarray) -> np.ndarray:
    """How far each pixel falls below the level a closing bridges over it, in log exposure. Small
    dark marks stay, and the picture around them mostly goes."""
    log = np.log(np.clip(plane, 1e-4, None))
    closed = negpy_core.morphology_ex(log, negpy_core.MORPH_CLOSE, negpy_core.ellipse_kernel((_MARK_PX, _MARK_PX)))
    dips = closed - log
    middle = float(np.median(dips))
    noise = 1.4826 * float(np.median(np.abs(dips - middle)))
    return np.clip(dips - (middle + _NOISE_SIGMA * noise), 0.0, _DIP_CAP)


def _tile_shift(ref: np.ndarray, mov: np.ndarray, reach: int) -> Optional[Tuple[float, float]]:
    """Where *ref* lies in *mov*, within *reach* px, or None without a clear match."""
    a, b = ref - ref.mean(), mov - mov.mean()
    shape = (a.shape[0] + reach, a.shape[1] + reach)
    corr = np.fft.irfft2(np.conj(np.fft.rfft2(a, shape)) * np.fft.rfft2(b, shape), shape)
    window = np.roll(corr, (reach, reach), axis=(0, 1))[: 2 * reach + 1, : 2 * reach + 1]
    spread = float(window.std())
    y, x = divmod(int(np.argmax(window)), window.shape[1])
    if spread <= 0 or (window[y, x] - window.mean()) < _MIN_PEAK * spread or not (0 < y < 2 * reach and 0 < x < 2 * reach):
        return None

    def vertex(lo: float, mid: float, hi: float) -> float:
        bend = lo - 2 * mid + hi
        return 0.5 * (lo - hi) / bend if bend < 0 else 0.0

    dx = vertex(window[y, x - 1], window[y, x], window[y, x + 1])
    dy = vertex(window[y - 1, x], window[y, x], window[y + 1, x])
    return float(x - reach + dx), float(y - reach + dy)


def _fit(points: np.ndarray, moved: np.ndarray, scaled: bool) -> np.ndarray:
    """(scale, tx, ty) of the least-squares ``moved = scale * points + t``."""
    p0, q0 = points.mean(axis=0), moved.mean(axis=0)
    spread = float(((points - p0) ** 2).sum())
    scale = float(((points - p0) * (moved - q0)).sum()) / spread if scaled and spread > 0 else 1.0
    return np.array([scale, *(q0 - scale * p0)])


def _agreed(points: np.ndarray, moved: np.ndarray) -> Optional[np.ndarray]:
    """The transform most tiles agree on: every pair proposes one, the best one is refitted on its tiles."""

    def inliers(fit: np.ndarray) -> np.ndarray:
        return np.abs(fit[0] * points + fit[1:] - moved).max(axis=1) <= _AGREE_PX

    best = np.zeros(len(points), bool)
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            fit = _fit(points[[i, j]], moved[[i, j]], True)
            if abs(fit[0] - 1.0) <= _MAX_SCALE and (keep := inliers(fit)).sum() > best.sum():
                best = keep
    return _fit(points[best], moved[best], True) if best.sum() >= _MIN_TILES else None


def register_ir(ir: np.ndarray, visible: np.ndarray) -> Optional[Tuple[float, float, float]]:
    """``(scale, tx, ty)`` that takes a *visible* position to its place in *ir*, or None where the two
    share too little to tell. The planes show one field at any two sizes, so positions are fractions of
    the long edge."""
    h, w = visible.shape[:2]
    shrink = min(1.0, _PROBE_EDGE / max(h, w), max(ir.shape[:2]) / max(h, w))
    size = (max(1, round(w * shrink)), max(1, round(h * shrink)))

    def probe(img: np.ndarray) -> np.ndarray:
        plane = _gray(img)
        return _dips(plane if plane.shape == size[::-1] else negpy_core.resize_area(plane, size))

    vis, inf = probe(visible), probe(ir)
    edge = max(size)
    reach = max(8, round(_MAX_SHIFT * edge))
    cols, rows = _GRID if w >= h else _GRID[::-1]
    points: List[Tuple[float, float]] = []
    moved: List[Tuple[float, float]] = []
    for r in range(rows):
        for c in range(cols):
            tile = slice(size[1] * r // rows, size[1] * (r + 1) // rows), slice(size[0] * c // cols, size[0] * (c + 1) // cols)
            found = _tile_shift(vis[tile], inf[tile], reach)
            if found is not None:
                x, y = 0.5 * (tile[1].start + tile[1].stop), 0.5 * (tile[0].start + tile[0].stop)
                points.append((x, y))
                moved.append((x + found[0], y + found[1]))
    fit = _agreed(np.array(points), np.array(moved)) if len(points) >= _MIN_TILES else None
    if fit is None:
        # Too few marks per tile: the whole frame can still give the shift.
        found = _tile_shift(vis, inf, reach)
        if found is None:
            return None
        fit = np.array([1.0, *found])
    return float(fit[0]), float(fit[1] / edge), float(fit[2] / edge)


def align_ir(ir: np.ndarray, visible: np.ndarray) -> np.ndarray:
    """*ir* moved onto *visible*, at its shape. Nearest pixel only, because interpolation softens the
    dip of a thin defect. Without a match the plane keeps its place."""
    fit = register_ir(ir, visible)
    if fit is None:
        logger.info("IR alignment: no match with the visible frame, plane used as shot")
        fit = (1.0, 0.0, 0.0)
    h, w = visible.shape[:2]
    ih, iw = ir.shape[:2]
    # A larger plane moves on its own grid, then shrinks with its minima kept.
    out_h, out_w = (h, w) if max(ih, iw) <= max(h, w) else (ih, iw)

    def lookup(out: int, src: int, shift: float) -> np.ndarray:
        at = fit[0] * (np.arange(out) + 0.5) / max(out_h, out_w) + shift
        return np.clip(np.floor(at * max(ih, iw)).astype(np.intp), 0, src - 1)

    moved = np.take(np.take(ir, lookup(out_h, ih, fit[2]), axis=0), lookup(out_w, iw, fit[1]), axis=1)
    return downsample_ir(moved, max(h, w), dims=(w, h))
