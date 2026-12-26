"""Where a rescan sits on another scan of the same film: scale, turn and offset, read from the picture.

Everything is measured on planes of one fixed size, so a preview and a full-resolution export
of the same files reach the same placement and the same verdict.
"""

import math
from typing import Sequence, Tuple

import negpy_core
import numpy as np

#: Long edge of the plane a placement is measured on.
MEASURE_EDGE = 1024
#: Long edge of the planes the scale search runs on.
_SEARCH_EDGE = 256
#: How far the search looks around each likely scale, and its step. A step is less than the drift
#: that blurs the correlation at the search size.
_SEARCH_SPAN = 0.06
_SEARCH_STEP = 0.01
#: Side of a tile whose own shift refines the placement, and how many must agree.
_TILE = 192
_MIN_TILES = 6
#: Correlation a tile needs with its counterpart to count.
_TILE_MATCH = 0.5
#: How much agreement a refinement may cost: a warp to whole pixels keeps grain that a better one blurs.
_REFINE_SLACK = 0.005
#: Border left out of the detail, as a fraction of the short side: the holder and the rebate.
DETAIL_MARGIN = 0.15
#: Blur whose residue is the detail, as a fraction of the long edge.
_DETAIL_SIGMA = 10.0 / 256.0

#: Part of the picture inside the margin that both scans must hold.
_MIN_OVERLAP = 0.5

#: Blurs (measuring pixels) between which the grain is read. The finer one leaves out the scanner's
#: noise and what an earlier resize already smoothed, so a preview and an export read the same.
_GRAIN_BAND = (1.0, 3.0)

Matrix = np.ndarray
#: A `detail` plane and the shape of the frame it came from.
Plane = Tuple[np.ndarray, Tuple[int, int]]


def _blur(a: np.ndarray, sigma: float) -> np.ndarray:
    return negpy_core.gaussian_blur(np.ascontiguousarray(a, dtype=np.float32), (0, 0), sigma, sigma, negpy_core.BORDER_REPLICATE)


def margin_of(shape: Tuple[int, int]) -> int:
    return int(DETAIL_MARGIN * min(shape))


def detail(plane: np.ndarray) -> np.ndarray:
    """log2 of a linear plane inside the margin, less its blur, at even local contrast. The holder's
    edge and the lamp's falloff are the same in every scan, and this leaves them out."""
    h, w = plane.shape
    m = margin_of((h, w))
    log = np.log2(np.maximum(plane[m : h - m, m : w - m], 0.0) + 1.0 / 1024.0).astype(np.float32)
    sigma = _DETAIL_SIGMA * max(h, w)
    d = log - _blur(log, sigma)
    power = _blur(d * d, 2.0 * sigma)
    return (d / np.sqrt(power + 0.25 * float(power.mean()) + 1e-9)).astype(np.float32)


def shrink(plane: np.ndarray, edge: int) -> np.ndarray:
    """*plane* with its long side at most *edge*."""
    h, w = plane.shape
    s = edge / max(h, w)
    if s >= 1.0:
        return np.ascontiguousarray(plane, dtype=np.float32)
    return negpy_core.resize_area(np.ascontiguousarray(plane, dtype=np.float32), (max(1, round(w * s)), max(1, round(h * s))))


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    x, y = a.ravel(), b.ravel()
    if x.size < 256 or x.std() < 1e-6 or y.std() < 1e-6:
        return -1.0
    return float(np.corrcoef(x, y)[0, 1])


def warp(plane: np.ndarray, matrix: Matrix, size: Tuple[int, int], fill: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """*plane* on a (h, w) canvas, *fill* where it does not reach, and the mask of where it does.
    A pixel on its edge blends with the border, so only a whole one counts."""
    h, w = size
    out = negpy_core.warp_affine(np.ascontiguousarray(plane, dtype=np.float32), matrix, (w, h), border="constant")
    covered = negpy_core.warp_affine(np.ones(plane.shape, dtype=np.float32), matrix, (w, h), border="constant") >= 0.999
    out[~covered] = fill
    return out, covered


def _offset(d: float) -> Matrix:
    return np.array([[1.0, 0.0, d], [0.0, 1.0, d]], dtype=np.float64)


def scale_matrix(sx: float, sy: float) -> Matrix:
    """The 2x3 matrix of a resize by (sx, sy), with pixel centers kept."""
    return np.array([[sx, 0.0, (sx - 1.0) / 2.0], [0.0, sy, (sy - 1.0) / 2.0]], dtype=np.float64)


def compose(outer: Matrix, inner: Matrix) -> Matrix:
    """The matrix that applies *inner*, then *outer*."""
    last = np.array([[0.0, 0.0, 1.0]])
    return (np.vstack([outer, last]) @ np.vstack([inner, last]))[:2]


def likely_scales(ref: Tuple[int, int], mov: Tuple[int, int]) -> Tuple[float, ...]:
    """Scales a scan can have for its size alone: the same resolution with another crop, or the
    same field at another resolution."""
    (h, w), (mh, mw) = ref, mov
    return tuple(dict.fromkeys((1.0, w / mw, h / mh)))


def nearby_scales(scales: Sequence[float]) -> Tuple[float, ...]:
    """Every step within the search span of each of *scales*, without near repeats."""
    n = round(_SEARCH_SPAN / _SEARCH_STEP)
    out: list[float] = []
    for s in sorted(s * (1.0 + i * _SEARCH_STEP) for s in scales for i in range(-n, n + 1)):
        if not out or s / out[-1] >= 1.0 + _SEARCH_STEP / 2.0:
            out.append(s)
    return tuple(out)


def search(ref: Plane, mov: Plane, scales: Sequence[float]) -> Tuple[float, Matrix]:
    """The best (agreement, matrix) of one frame on another over *scales*, each by one shift. Each is
    its `detail` and the shape it came from; the matrix is between the whole frames."""
    (ref_detail, ref_shape), (mov_detail, mov_shape) = ref, mov
    h, w = ref_detail.shape
    mh, mw = mov_detail.shape
    best = (-1.0, scale_matrix(1.0, 1.0))
    for s in scales:
        centered = np.array([[s, 0.0, (w - 1 - s * (mw - 1)) / 2.0], [0.0, s, (h - 1 - s * (mh - 1)) / 2.0]], dtype=np.float64)
        placed, _ = warp(mov_detail, centered, (h, w))
        (dx, dy), _response = negpy_core.phase_correlate(ref_detail, placed)
        matrix = centered.copy()
        matrix[:, 2] -= (dx, dy)
        placed, covered = warp(mov_detail, matrix, (h, w))
        score = correlation(ref_detail[covered], placed[covered]) if covered.mean() > _MIN_OVERLAP else -1.0
        if score > best[0]:
            best = (score, matrix)
    score, matrix = best
    trimmed = _offset(-margin_of(mov_shape))
    return score, compose(_offset(margin_of(ref_shape)), compose(matrix, trimmed))


def _refine(ref: np.ndarray, mov: np.ndarray, matrix: Matrix) -> Matrix:
    """*matrix* fitted to the shift of each tile. Affine: a scanner's two axes are driven apart, and
    the measuring size rounds them apart."""
    placed, covered = warp(mov, matrix, ref.shape)
    m = margin_of(ref.shape)
    ref_d, mov_d = detail(ref), detail(np.where(covered, placed, ref))
    h, w = ref_d.shape
    covered = covered[m : m + h, m : m + w]
    if min(h, w) < _TILE:
        return matrix
    src, dst = [], []
    for y in np.linspace(0, h - _TILE, max(2, round(1.5 * h / _TILE))).astype(int):
        for x in np.linspace(0, w - _TILE, max(2, round(1.5 * w / _TILE))).astype(int):
            tile = np.s_[y : y + _TILE, x : x + _TILE]
            if not covered[tile].all():
                continue
            a, b = np.ascontiguousarray(ref_d[tile]), np.ascontiguousarray(mov_d[tile])
            (dx, dy), _response = negpy_core.phase_correlate(a, b)
            if max(abs(dx), abs(dy)) > _TILE / 8:
                continue
            moved = negpy_core.warp_affine(b, np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]]), (_TILE, _TILE))
            k = int(max(abs(dx), abs(dy))) + 2
            if correlation(a[k:-k, k:-k], moved[k:-k, k:-k]) < _TILE_MATCH:
                continue
            cx, cy = m + x + (_TILE - 1) / 2.0, m + y + (_TILE - 1) / 2.0
            src.append((cx + dx, cy + dy))
            dst.append((cx, cy))
    if len(src) < _MIN_TILES:
        return matrix
    p, q = np.array(src), np.array(dst)
    keep = np.ones(len(p), dtype=bool)
    fit = scale_matrix(1.0, 1.0)
    for _ in range(3):
        if keep.sum() < _MIN_TILES or np.ptp(p[keep], axis=0).min() < _TILE / 4:
            return matrix
        rows = np.column_stack([p[keep], np.ones(int(keep.sum()))])
        fit = np.linalg.lstsq(rows, q[keep], rcond=None)[0].T
        miss = np.linalg.norm(p @ fit[:, :2].T + fit[:, 2] - q, axis=1)
        keep = miss <= max(0.5, 2.5 * float(np.median(miss)))
    return compose(fit, matrix)


def _agreement(ref: np.ndarray, mov: np.ndarray, matrix: Matrix) -> Tuple[float, float]:
    """(picture, grain): the correlation inside the margin, once *mov* is placed, of the picture's
    detail and of what only a scan of the same negative shares."""
    placed, covered = warp(mov, matrix, ref.shape)
    m = margin_of(ref.shape)
    inner = np.s_[m : ref.shape[0] - m, m : ref.shape[1] - m]
    use = covered[inner]
    if use.mean() <= _MIN_OVERLAP:
        return -1.0, -1.0
    placed = np.where(covered, placed, ref)
    a, b = detail(ref), detail(placed)

    def grain(plane: np.ndarray) -> np.ndarray:
        log = np.log2(np.maximum(plane, 0.0) + 1.0 / 1024.0)
        return (_blur(log, _GRAIN_BAND[0]) - _blur(log, _GRAIN_BAND[1]))[inner]

    return correlation(a[use], b[use]), correlation(grain(ref)[use], grain(placed)[use])


def measure(ref: np.ndarray, mov: np.ndarray) -> Tuple[float, float, Matrix]:
    """(picture, grain, matrix) of a linear gray plane on another. The matrix takes a pixel of *mov* to its
    pixel of *ref*, both at the size given. The picture agreement is near 0 for two pictures, the grain
    agreement low for two frames of one scene (`_agreement`)."""
    small_ref, small_mov = shrink(ref, MEASURE_EDGE), shrink(mov, MEASURE_EDGE)
    to_ref = scale_matrix(small_ref.shape[1] / ref.shape[1], small_ref.shape[0] / ref.shape[0])
    to_mov = scale_matrix(small_mov.shape[1] / mov.shape[1], small_mov.shape[0] / mov.shape[0])
    # A scale at the measuring size for each likely one at the size given.
    k = float(to_ref[0, 0] / to_mov[0, 0])
    a, b = shrink(small_ref, _SEARCH_EDGE), shrink(small_mov, _SEARCH_EDGE)
    ka, kb = a.shape[1] / small_ref.shape[1], b.shape[1] / small_mov.shape[1]
    scales = tuple(s * k * ka / kb for s in likely_scales(ref.shape, mov.shape))
    _score, found = search((detail(a), a.shape), (detail(b), b.shape), nearby_scales(scales))
    up = scale_matrix(small_ref.shape[1] / a.shape[1], small_ref.shape[0] / a.shape[0])
    down = scale_matrix(b.shape[1] / small_mov.shape[1], b.shape[0] / small_mov.shape[0])
    matrix = compose(up, compose(found, down))
    best = (_agreement(small_ref, small_mov, matrix), matrix)
    for _ in range(2):
        refined = _refine(small_ref, small_mov, best[1])
        score = _agreement(small_ref, small_mov, refined)
        if score[0] < best[0][0] - _REFINE_SLACK:
            break
        best = (score, refined)
    score, matrix = best
    back = scale_matrix(ref.shape[1] / small_ref.shape[1], ref.shape[0] / small_ref.shape[0])
    return *score, compose(back, compose(matrix, to_mov))


def stretch_of(matrix: Matrix) -> float:
    """How far a placement is from scale and turn alone: its longest axis over its shortest, 1 for none."""
    longest, shortest = np.linalg.svd(matrix[:, :2], compute_uv=False)
    return float(longest / max(float(shortest), 1e-9))


def scale_of(matrix: Matrix) -> float:
    return math.hypot(float(matrix[0, 0]), float(matrix[1, 0]))
