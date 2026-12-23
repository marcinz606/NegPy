"""Registration and blending for multi-part scan stitching.

All functions operate on scene-linear float32 buffers that are already
EXIF-oriented and flat-fielded — transforms estimated here are only valid on
buffers decoded the same way.
"""

from negpy.kernel.system.i18n import mark, tr
import math
from typing import Callable, List, Optional, Sequence, Tuple

import negpy_core
import numpy as np

from negpy.features.stitch.models import StitchConfig

PROXY_MAX_EDGE = 1600
MIN_INLIERS = 100

_NO_OVERLAP_MSG = mark("Could not find overlap between the selected frames")


class StitchError(RuntimeError):
    """Registration failure; the message is shown to the user verbatim."""


class StitchCancelled(StitchError):
    pass


def build_proxy(rgb: np.ndarray) -> Tuple[np.ndarray, float]:
    """Registration proxy: green channel, <=1600px, locally contrast-normalized uint8.

    Returns (proxy, scale) with proxy_coords = full_coords * scale.
    """
    gray = rgb[..., 1] if rgb.ndim == 3 else rgb
    scale = min(1.0, PROXY_MAX_EDGE / max(gray.shape))
    if scale < 1.0:
        size = (max(1, round(gray.shape[1] * scale)), max(1, round(gray.shape[0] * scale)))
        gray = negpy_core.resize_area(np.ascontiguousarray(gray, dtype=np.float32), size)
    return negpy_core.proxy_stretch(np.ascontiguousarray(gray, dtype=np.float32)), scale


def register_pair(ref_proxy: np.ndarray, mov_proxy: np.ndarray, min_inliers: int = MIN_INLIERS) -> Tuple[np.ndarray, int]:
    """Similarity transform (2x3) mapping ``mov_proxy`` coords to ``ref_proxy`` coords.

    SIFT + ratio test + RANSAC; ORB and phase correlation both fail on film
    negatives (feature-poor orange-mask content, sub-degree rotations).
    """
    found = negpy_core.register_pair(
        np.ascontiguousarray(ref_proxy, dtype=np.uint8), np.ascontiguousarray(mov_proxy, dtype=np.uint8), min_inliers
    )
    if found is None:
        raise StitchError(tr(_NO_OVERLAP_MSG))
    matrix, inliers = found
    return np.array(matrix, np.float64).reshape(2, 3), inliers


def scale_affine(matrix: np.ndarray, ref_scale: float, mov_scale: float) -> np.ndarray:
    """Proxy-coordinate affine -> full-resolution affine."""
    out = matrix.astype(np.float64).copy()
    out[:, :2] *= mov_scale / ref_scale
    out[:, 2] /= ref_scale
    return out


def chain_affine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compose 2x3 affines: (a ∘ b)(x) = a(b(x))."""
    a3 = np.vstack([a, (0.0, 0.0, 1.0)])
    b3 = np.vstack([b, (0.0, 0.0, 1.0)])
    return (a3 @ b3)[:2]


def compute_canvas(
    sizes: Sequence[Tuple[int, int]], transforms: Sequence[np.ndarray], k1: float = 0.0
) -> Tuple[Tuple[int, int], List[np.ndarray]]:
    """Union bounding box of the warped parts, each straightened by ``k1``. Returns ((W, H),
    transforms shifted to it)."""
    corners = []
    for (w, h), matrix in zip(sizes, transforms):
        outline = [(0, 0), (w, 0), (w, h), (0, h)]
        if k1 != 0.0:
            # A straightened edge bows, so its extreme can fall between the corners.
            t = np.linspace(0.0, 1.0, 33)
            edges = np.concatenate([np.c_[t * w, t * 0], np.c_[t * w, t * 0 + h], np.c_[t * 0, t * h], np.c_[t * 0 + w, t * h]])
            outline = [tuple(p) for p in straighten_points(edges, (w, h), k1).tolist()]
        # cv2.transform's order: its dispatched build fuses the first product.
        m = matrix.tolist()
        corners.append([[math.fma(r[0], x, r[1] * y) + r[2] for r in m] for x, y in outline])
    points = np.vstack(corners)
    lo = np.floor(points.min(axis=0))
    hi = np.ceil(points.max(axis=0))
    shift = np.array([[1.0, 0.0, -lo[0]], [0.0, 1.0, -lo[1]]], np.float64)
    shifted = [chain_affine(shift, m) for m in transforms]
    return (int(hi[0] - lo[0]), int(hi[1] - lo[1])), shifted


# Lens straightening. The k1 search range, its coarse step, the residual at which a match
# stops counting against a k1, in proxy pixels, and the share of the straight fit's cost a k1
# must reach to be kept: an overlap that cannot tell keeps the parts as they are.
_K1_RANGE = 0.08
_K1_STEP = 0.01
_K1_RESIDUAL = 8.0
_K1_KEEP = 0.8


def straighten_points(pts: np.ndarray, size_wh: Tuple[int, int], k1: float) -> np.ndarray:
    """Lens-straightened positions of ``pts`` (Nx2, x y) in a ``size_wh`` image: the inverse of
    the radial model ``warp_affine_radial`` samples by, solved by Newton steps on the radius."""
    if k1 == 0.0 or len(pts) == 0:
        return np.asarray(pts, np.float64)
    w, h = size_wh
    center = np.array([(w - 1) * 0.5, (h - 1) * 0.5])
    inv_hd2 = 4.0 / (w * w + h * h)
    d = np.asarray(pts, np.float64) - center
    r_src = np.hypot(d[:, 0], d[:, 1])
    r = r_src.copy()
    for _ in range(8):
        r -= (r * (1.0 + k1 * r * r * inv_hd2) - r_src) / (1.0 + 3.0 * k1 * r * r * inv_hd2)
    ratio = np.divide(r, r_src, out=np.ones_like(r), where=r_src > 0)
    return center + d * ratio[:, None]


def _fit_matches(matches, k1: float) -> Optional[np.ndarray]:
    """The proxy similarity of one pair's matches after straightening both sides by ``k1``."""
    mov_pts, ref_pts, mov_size, ref_size = matches
    found = negpy_core.fit_pair(
        np.ascontiguousarray(straighten_points(mov_pts, mov_size, k1), dtype=np.float32),
        np.ascontiguousarray(straighten_points(ref_pts, ref_size, k1), dtype=np.float32),
        mov_size,
        MIN_INLIERS,
    )
    return None if found is None else np.array(found[0], np.float64).reshape(2, 3)


def _k1_errors(matches, k1: float) -> Optional[np.ndarray]:
    """Each match's squared residual after straightening both sides by ``k1`` and fitting."""
    matrix = _fit_matches(matches, k1)
    if matrix is None:
        return None
    mov_pts, ref_pts, mov_size, ref_size = matches
    mov = straighten_points(mov_pts, mov_size, k1)
    ref = straighten_points(ref_pts, ref_size, k1)
    return ((mov @ matrix[:, :2].T + matrix[:, 2] - ref) ** 2).sum(axis=1)


def _k1_cost(matches, k1: float, keep: Optional[np.ndarray] = None) -> float:
    """Each 16x16 grid cell's mean truncated squared residual over the ``keep`` matches,
    averaged over the cells, so dense texture does not outvote the rest of the overlap."""
    err = _k1_errors(matches, k1)
    if err is None:
        return math.inf
    mov_pts, _, mov_size, _ = matches
    sel = np.ones(len(err), bool) if keep is None else keep
    if not sel.any():
        return math.inf
    err = np.minimum(err[sel], _K1_RESIDUAL**2)
    pts = mov_pts[sel]
    cells = (np.minimum(pts[:, 1] * 16 // mov_size[1], 15) * 16 + np.minimum(pts[:, 0] * 16 // mov_size[0], 15)).astype(int)
    _, inverse, counts = np.unique(cells, return_inverse=True, return_counts=True)
    weight = 1.0 / counts[inverse]
    return float((err * weight).sum() / weight.sum())


def estimate_k1(matches) -> Optional[float]:
    """The radial k1 in +-``_K1_RANGE`` that best fits one pair's matches, or None when the pair
    cannot tell it from a straight lens. A coarse sweep, then a golden-section search."""
    steps = int(round(_K1_RANGE / _K1_STEP))
    grid = [i * _K1_STEP for i in range(-steps, steps + 1)]
    costs = [_k1_cost(matches, k) for k in grid]
    best = grid[int(np.argmin(costs))]
    lo, hi = max(best - _K1_STEP, -_K1_RANGE), min(best + _K1_STEP, _K1_RANGE)
    golden = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = hi - golden * (hi - lo), lo + golden * (hi - lo)
    fa, fb = _k1_cost(matches, a), _k1_cost(matches, b)
    for _ in range(20):
        if fa < fb:
            hi, b, fb = b, a, fa
            a = hi - golden * (hi - lo)
            fa = _k1_cost(matches, a)
        else:
            lo, a, fa = a, b, fb
            b = lo + golden * (hi - lo)
            fb = _k1_cost(matches, b)
    k1 = (lo + hi) / 2.0
    # The gate compares only matches true at either k1: a false match costs the cap at
    # every k1 and would pull the ratio toward 1.
    straight, bent = _k1_errors(matches, 0.0), _k1_errors(matches, k1)
    if straight is None or bent is None:
        return None
    true = (straight < _K1_RESIDUAL**2) | (bent < _K1_RESIDUAL**2)
    return k1 if _k1_cost(matches, k1, true) < _K1_KEEP * _k1_cost(matches, 0.0, true) else None


def register_parts(
    parts: Sequence[np.ndarray],
    is_cancelled: Callable[[], bool] = lambda: False,
    on_progress: Callable[[int, int, str], None] = lambda *a: None,
) -> Tuple[List[np.ndarray], Tuple[int, int], float]:
    """Chained pairwise registration, each part against the one before it, with one lens k1.
    Returns the full-res part->canvas transforms of the straightened parts (the primary's
    identity-based), the canvas size and k1; raises StitchError on a pair with no overlap."""
    proxies = [build_proxy(p) for p in parts]
    pairs = []
    for i in range(1, len(parts)):
        if is_cancelled():
            raise StitchCancelled("Cancelled")
        on_progress(i, len(parts) - 1, tr("Registering frame {value}", value=i + 1))
        ref, mov = proxies[i - 1][0], proxies[i][0]
        # A pair that fails the inlier gate straight gets a second fit with the lens the
        # other pairs measure: the bow pushes an overlap's ends past RANSAC's threshold.
        found = negpy_core.match_points(ref, mov)
        if found is None:
            raise StitchError(tr(_NO_OVERLAP_MSG))
        pairs.append((found[0].astype(np.float64), found[1].astype(np.float64), mov.shape[::-1], ref.shape[::-1]))
    # One lens shot every part: the median of the pairs that can measure it.
    measured = [k for k in (estimate_k1(m) for m in pairs) if k is not None]
    k1 = float(np.median(measured)) if measured else 0.0
    transforms = [np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], np.float64)]
    for i, matches in enumerate(pairs, start=1):
        matrix = _fit_matches(matches, k1)
        if matrix is None:
            raise StitchError(tr(_NO_OVERLAP_MSG))
        full = scale_affine(matrix, proxies[i - 1][1], proxies[i][1])
        transforms.append(chain_affine(transforms[i - 1], full))
    sizes = [(p.shape[1], p.shape[0]) for p in parts]
    canvas, shifted = compute_canvas(sizes, transforms, k1)
    return shifted, canvas, k1


def scale_transforms(config: StitchConfig, decoded_sizes: Sequence[Tuple[int, int]]) -> Tuple[List[np.ndarray], Tuple[int, int]]:
    """Stored full-res transforms -> the scale the parts were actually decoded at.

    Per-part scale comes from ``stitch_sizes`` (preview decodes can round each
    part differently); canvas coordinates scale with the primary part.
    """
    ref_scale = decoded_sizes[0][0] / config.stitch_sizes[0][0]
    out = []
    for flat, (dec_w, _), (full_w, _) in zip(config.stitch_transforms, decoded_sizes, config.stitch_sizes):
        matrix = np.array(flat, np.float64).reshape(2, 3)
        part_scale = dec_w / full_w
        matrix[:, :2] *= ref_scale / part_scale
        matrix[:, 2] *= ref_scale
        out.append(matrix)
    canvas = (round(config.stitch_canvas[0] * ref_scale), round(config.stitch_canvas[1] * ref_scale))
    return out, canvas


def warp_into_canvas(
    img: np.ndarray,
    transform: np.ndarray,
    canvas_wh: Tuple[int, int],
    interpolation: str = "cubic",
    k1: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Warp a part, straightened by the lens ``k1`` in the same resample, and its validity mask
    into the canvas. The mask is a warp of ones with the part's own kernel, kept where it reads
    1: a pixel whose kernel reaches the zero border is off by the kernel's lobes, not only dimmed."""
    m = transform.astype(np.float32).astype(np.float64)
    src = np.ascontiguousarray(img, dtype=np.float32)
    ones = np.ones(img.shape[:2], np.float32)
    if k1 == 0.0:
        warped = negpy_core.warp_affine(src, m, canvas_wh, interpolation=interpolation, border="constant")
        mask = negpy_core.warp_affine(ones, m, canvas_wh, interpolation=interpolation, border="constant")
    else:
        warped = negpy_core.warp_affine_radial(src, m, canvas_wh, k1, interpolation=interpolation)
        mask = negpy_core.warp_affine_radial(ones, m, canvas_wh, k1, interpolation=interpolation)
    return warped, np.abs(mask - np.float32(1.0)) < np.float32(1e-3)


_MIN_OVERLAP_PX = 1000


# The gain map: its working long edge; blocks per long edge; the share of a block the overlap
# must fill for its median to count; the blur over the block grid, in blocks; the reach of the
# fill past the overlap, in those blurs; and the map's limits, as multiples of the global gain.
_GAIN_MAX_EDGE = 512
_GAIN_BLOCKS = 32
_GAIN_BLOCK_FILL = 0.3
_GAIN_BLOCK_SIGMA = 0.7
# Fill of the blocks the overlap misses: a Gaussian of this many blocks, against a prior of
# the global gains, so the map holds the overlap's ratio a few blocks out and then settles.
_GAIN_REACH_BLOCKS = 2.0
_GAIN_PRIOR = 0.1
_GAIN_LIMITS = (0.5, 2.0)


def gain_compensate(
    ref: np.ndarray, ref_mask: np.ndarray, mov: np.ndarray, mov_mask: np.ndarray, part_edge: Optional[int] = None
) -> np.ndarray:
    """Scale ``mov`` (in place) by a smooth per-channel gain map that matches it to ``ref``
    across their overlap: light drift between shots, and falloff that differs at each shot's
    edge. ``part_edge`` is a part's long edge on the canvas (the canvas's own by default). No-op
    on a tiny overlap; the global gains alone when the map cannot be built."""
    # The global gains are float64 means: a full-res overlap is tens of millions of rows, and a
    # float32 sum drifts per channel, so export gains would differ from the preview's.
    gains = negpy_core.compensation_gains(
        np.ascontiguousarray(ref, dtype=np.float32),
        np.ascontiguousarray(ref_mask),
        np.ascontiguousarray(mov, dtype=np.float32),
        np.ascontiguousarray(mov_mask),
        _MIN_OVERLAP_PX,
    )
    if gains is None:
        return mov
    gains = np.asarray(gains, np.float32)
    # A channel at zero in the reference has no log ratio to map.
    if np.all(np.isfinite(gains)) and np.all(gains > 0):
        try:
            negpy_core.multiply_resized(mov, gain_map(ref, ref_mask, mov, mov_mask, gains, part_edge))
            return mov
        except MemoryError:
            pass
    negpy_core.scale_channels(mov, [float(g) for g in gains])
    return mov


def gain_map(
    ref: np.ndarray, ref_mask: np.ndarray, mov: np.ndarray, mov_mask: np.ndarray, gains: np.ndarray, part_edge: Optional[int] = None
) -> np.ndarray:
    """The per-channel ratio ``ref / mov`` from the median log ratio of each block of the overlap,
    blurred over the block grid and settling on the global ``gains`` away from it. A block is a
    fixed share of the part, so the map reaches as far into a part on a long strip as on a pair.
    A median ignores the few pixels a misregistration puts on opposite sides of an edge."""
    h, w = ref_mask.shape
    edge = max(w, h) if part_edge is None else min(max(int(part_edge), 1), max(w, h))
    scale = min(1.0, _GAIN_MAX_EDGE / edge)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    small_ref = negpy_core.resize_area(np.ascontiguousarray(ref, dtype=np.float32), size)
    small_mov = negpy_core.resize_area(np.ascontiguousarray(mov, dtype=np.float32), size)
    # A small pixel next to a coverage edge averages in empty canvas, so the overlap is
    # sampled from both masks and kept one small pixel clear of either edge.
    overlap = negpy_core.resize_nearest(np.ascontiguousarray(ref_mask).view(np.uint8), size) & negpy_core.resize_nearest(
        np.ascontiguousarray(mov_mask).view(np.uint8), size
    )
    usable = (
        (negpy_core.distance_transform(np.ascontiguousarray(overlap, dtype=np.uint8), 3, 3) > 1)
        & (small_ref.min(axis=-1) > 1e-4)
        & (small_mov.min(axis=-1) > 1e-4)
    )
    log_ratio = np.log(np.maximum(small_ref, 1e-4) / np.maximum(small_mov, 1e-4))
    # Equal blocks that tile the working size on each axis, so the grid resized onto it puts
    # each cell's value on the block it measured.
    block = edge * scale / _GAIN_BLOCKS
    grid_w, grid_h = max(1, round(size[0] / block)), max(1, round(size[1] / block))
    grid = np.zeros((grid_h, grid_w, 3), np.float32)
    known = np.zeros((grid_h, grid_w), np.float32)
    ys, xs = np.nonzero(usable.any(axis=1))[0], np.nonzero(usable.any(axis=0))[0]
    if len(ys):
        rows_of = [(by * size[1] // grid_h, (by + 1) * size[1] // grid_h) for by in range(grid_h)]
        cols_of = [(bx * size[0] // grid_w, (bx + 1) * size[0] // grid_w) for bx in range(grid_w)]
        for by, (r0, r1) in enumerate(rows_of):
            if r1 <= ys[0] or r0 > ys[-1]:
                continue
            for bx, (c0, c1) in enumerate(cols_of):
                if c1 <= xs[0] or c0 > xs[-1]:
                    continue
                sel = usable[r0:r1, c0:c1]
                if sel.size and sel.mean() >= _GAIN_BLOCK_FILL:
                    grid[by, bx] = np.median(log_ratio[r0:r1, c0:c1][sel], axis=0)
                    known[by, bx] = 1.0

    def blur(x: np.ndarray, sigma: float) -> np.ndarray:
        return negpy_core.gaussian_blur(np.ascontiguousarray(x, dtype=np.float32), (0, 0), sigma, 0.0, negpy_core.BORDER_REFLECT_101)

    prior = np.float32(_GAIN_PRIOR)
    filled = (blur(grid * known[..., None], _GAIN_REACH_BLOCKS) + prior * np.log(gains)) / (
        blur(known, _GAIN_REACH_BLOCKS)[..., None] + prior
    )
    grid = blur(np.where(known[..., None] > 0, grid, filled), _GAIN_BLOCK_SIGMA)
    field = np.exp(negpy_core.resize_linear(grid, size))
    return np.ascontiguousarray(np.clip(field, gains * np.float32(_GAIN_LIMITS[0]), gains * np.float32(_GAIN_LIMITS[1])), dtype=np.float32)


def feather_blend(warped: Sequence[np.ndarray], masks: Sequence[np.ndarray]) -> np.ndarray:
    """Distance-transform-weighted average over the full overlap width.

    Averaging draws misregistered detail twice, so this is the fallback for when a
    seam cannot be cut, not the normal path. See ``seam_blend``.
    """
    return negpy_core.feather_blend(_contiguous(warped, np.float32), _contiguous(masks, bool))


def _contiguous(arrays: Sequence[np.ndarray], dtype) -> List[np.ndarray]:
    return [np.ascontiguousarray(a, dtype=dtype) for a in arrays]


_SEAM_MAX_EDGE = 1024
# Blend band around the cut, in full-res canvas px, scaled to whatever resolution the
# parts decoded at. Wide enough to hide the residual step gain compensation leaves,
# narrow enough that no edge the registration misplaced is drawn twice across it.
_SEAM_FEATHER_PX = 48.0


# Lit coverage. A part this far under the brightest part at one film spot is not lit there;
# light drift between shots stays well inside it. Below the floor no part can be read.
_LIT_RATIO = 0.25
_LIT_FLOOR = 0.05
# Coverage a part gives up around its unlit regions, in seam feathers: the light's falloff
# edge lies inside it.
_LIT_MARGIN_FEATHERS = 4.0
# Region depth, in margins: the largest distance from inside an unlit region to its edge. A
# stitch is treated as lit by a fixed window only when some region is deeper than the gate;
# a part's dark edge rows stay under it. Once it is, every region deeper than the speckle
# depth counts, so a thin unlit band beside a window gives up the cut too, while a pixel of
# misregistration at a sharp edge never costs coverage.
_LIT_GATE_MARGINS = 1.5
_LIT_SPECKLE_MARGINS = 0.25


def _unlit_regions(unlit: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Labels of the connected regions of ``unlit`` and each region's depth (label 0, the
    background, at depth 0)."""
    u8 = np.ascontiguousarray(unlit, dtype=np.uint8)
    count, labels, _, _ = negpy_core.connected_components_with_stats(u8, 8)
    depth = np.zeros(count, np.float32)
    if count > 1:
        inside = labels > 0
        np.maximum.at(depth, labels[inside], negpy_core.distance_transform(u8, 2, 3)[inside])
    return labels, depth


def lit_coverage(
    warped: Sequence[np.ndarray],
    masks: Sequence[np.ndarray],
    canvas_wh: Tuple[int, int],
    decoded_scale: float,
) -> List[np.ndarray]:
    """Each part's coverage, less where the part is unlit: a light window that stays while the
    film moves under it.

    Parts are compared with each other, because the same film spot has the same density in
    every part; dense film is dark in all of them and is never unlit. Runs at the seam scale.
    Returns ``masks`` itself when no part has a deep unlit region, when the parts do not link
    through lit strips, or when memory runs out, as ``find_seams`` does.
    """
    try:
        return _lit_coverage(warped, masks, canvas_wh, decoded_scale)
    except MemoryError:
        return list(masks)


def _lit_coverage(
    warped: Sequence[np.ndarray],
    masks: Sequence[np.ndarray],
    canvas_wh: Tuple[int, int],
    decoded_scale: float,
) -> List[np.ndarray]:
    if len(warped) < 2:
        return list(masks)
    w, h = canvas_wh
    scale = min(1.0, _SEAM_MAX_EDGE / max(w, h))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    near = [negpy_core.resize_nearest(np.ascontiguousarray(m).view(np.uint8), size) for m in masks]
    # A small pixel at a part's edge mixes picture and empty canvas and reads dark, so the
    # parts are compared only where all eight neighbours are covered too.
    valid = [negpy_core.distance_transform(n, 3, 3) > 1 for n in near]
    if not all(v.any() for v in valid):
        return list(masks)
    green = [
        np.where(v, negpy_core.resize_area(np.ascontiguousarray(img, dtype=np.float32), size)[..., 1], np.float32(0.0))
        for img, v in zip(warped, valid)
    ]
    top = np.max(green, axis=0)
    floor = _LIT_FLOOR * max(float(np.percentile(g[v], 99)) for g, v in zip(green, valid))
    shared = np.sum(valid, axis=0) >= 2
    margin = _LIT_MARGIN_FEATHERS * _SEAM_FEATHER_PX * decoded_scale * scale
    regions = [_unlit_regions(v & shared & (top > floor) & (g < _LIT_RATIO * top)) for g, v in zip(green, valid)]
    if not any(float(depth.max()) > _LIT_GATE_MARGINS * margin for _, depth in regions):
        return list(masks)

    lit = []
    for n, (labels, depth) in zip(near, regions):
        keep = depth > _LIT_SPECKLE_MARGINS * margin
        keep[0] = False
        unlit = keep[labels]
        if unlit.any():
            clear = negpy_core.distance_transform(np.ascontiguousarray(~unlit, dtype=np.uint8), 2, 3) > margin
            lit.append((n > 0) & clear)
        else:
            lit.append(n > 0)
    # The cut needs a lit strip to run in: every part has to reach every other through
    # strips that both sides light, of the same film area at every decode scale.
    min_lit = _MIN_OVERLAP_PX * (decoded_scale * scale) ** 2
    group = list(range(len(lit)))

    def root(i: int) -> int:
        while group[i] != i:
            i = group[i]
        return i

    for i in range(len(lit)):
        for j in range(i + 1, len(lit)):
            if (lit[i] & lit[j]).sum() >= min_lit:
                group[root(j)] = root(i)
    if len({root(i) for i in range(len(lit))}) > 1:
        return list(masks)
    any_lit = np.zeros(size[::-1], bool)
    for lit_i in lit:
        any_lit |= lit_i

    # Each part gives up only what another part lights and it does not; its own lit edges
    # stay. A removal reaches one small pixel into the edge blocks the nearest sample missed.
    cover = []
    for m, n, lit_i in zip(masks, near, lit):
        removed = (n > 0) & ~lit_i & any_lit
        beside = negpy_core.distance_transform(np.ascontiguousarray(~removed, dtype=np.uint8), 3, 3) <= 1
        removed |= beside & (n == 0)
        cover.append(m & ~(negpy_core.resize_nearest(removed.view(np.uint8), (w, h)) > 0))
    # A covered pixel that every part gave up at canvas scale has no weight and renders
    # black: every part that covers it gets it back.
    orphan = np.zeros((h, w), bool)
    for m in masks:
        orphan |= m
    for c in cover:
        orphan &= ~c
    if orphan.any():
        cover = [c | (m & orphan) for c, m in zip(cover, masks)]
    return cover


def _seam_cost_image(img: np.ndarray) -> np.ndarray:
    """Perceptual copy for the cut's color cost. Flat-field gain can push linear
    values past white, which would otherwise decide the seam on its own."""
    return negpy_core.oetf_encode(np.ascontiguousarray(img, dtype=np.float32), 1.0 / 2.2)


# The seam's pull to the middle of an overlap: the lift a part's cost image takes at its own
# coverage edge, falling to none at this share of the seam-scale long edge inside it.
_SEAM_EDGE_LIFT = 0.12
_SEAM_EDGE_REACH = 0.125


def _edge_lift(small_mask: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """A part's lift near its own coverage edge, up on red and down on green so that no gray
    shading cancels it. In an overlap the two parts' lifts cancel on its middle line, so where
    the parts agree, as in a clear sky, the cut runs there: at the edge, the cross-fade has
    no room, and one part shows unmatched shading on the far side."""
    depth = negpy_core.distance_transform(np.ascontiguousarray(small_mask, dtype=np.uint8), 2, 3)
    lift = np.clip(1.0 - depth / np.float32(_SEAM_EDGE_REACH * max(size)), 0.0, 1.0) * np.float32(_SEAM_EDGE_LIFT)
    return np.stack([lift, -lift, np.zeros_like(lift)], axis=-1).astype(np.float32)


def find_seams(warped: Sequence[np.ndarray], masks: Sequence[np.ndarray], canvas_wh: Tuple[int, int]) -> Optional[List[np.ndarray]]:
    """Partition the covered canvas between the parts along a minimum-error path.

    The cut is searched on a downscaled copy: where a seam runs is a low-frequency
    decision and does not repay canvas resolution. Returns None when no cut is
    possible, leaving the caller on ``feather_blend``.

    Dynamic programming rather than a graph cut: the graph cut costs superlinearly in
    the overlap, for no better seam.
    """
    if len(warped) < 2:
        return None
    w, h = canvas_wh
    scale = min(1.0, _SEAM_MAX_EDGE / max(w, h))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    # Everything through the upscale is guarded: the masks come back at canvas size, so
    # this is where an export tight on memory fails, and it has to degrade to the
    # average rather than end the export.
    try:
        small_masks = [negpy_core.resize_nearest(m.astype(np.uint8), size) for m in masks]
        small = [
            _seam_cost_image(negpy_core.resize_area(np.ascontiguousarray(img, dtype=np.float32), size)) + _edge_lift(m, size)
            for img, m in zip(warped, small_masks)
        ]
        cut = negpy_core.dp_seams(small, small_masks)
        seams = [(negpy_core.resize_nearest(m, (w, h)) > 0) & valid for m, valid in zip(cut, masks)]
        # Nearest-neighbour upscaling can leave a covered pixel assigned to no part, and
        # an unassigned pixel has no weight to normalize against. Give each one back to a
        # part that actually covers it.
        orphan = np.zeros((h, w), bool)
        for mask in masks:
            orphan |= mask
        for seam in seams:
            orphan &= ~seam
        if orphan.any():
            for seam, mask in zip(seams, masks):
                claim = orphan & mask
                seam |= claim
                orphan &= ~claim
    except (ValueError, MemoryError):
        return None
    return seams


def seam_blend(
    warped: Sequence[np.ndarray],
    masks: Sequence[np.ndarray],
    seams: Sequence[np.ndarray],
    feather_px: float,
) -> np.ndarray:
    """Cross-fade within ``feather_px`` of the cut; beyond it one part wins outright.

    Weight ramps on the *signed* distance to the cut, so it reaches across into the
    neighbour's side and the two parts actually mix there. A weight that only ramped
    inside a part's own side would leave the halves disjoint and the cut hard.

    Each part's weight is damped to zero at its own coverage edge, so an overlap narrower
    than the band does not end on a step in the weight sum.
    """
    return negpy_core.seam_blend(_contiguous(warped, np.float32), _contiguous(masks, bool), _contiguous(seams, bool), max(feather_px, 1.0))


def blend_ir(
    irs: Sequence[np.ndarray],
    transforms: Sequence[np.ndarray],
    canvas_wh: Tuple[int, int],
    seams: Optional[Sequence[np.ndarray]] = None,
    coverage: Optional[Sequence[np.ndarray]] = None,
    k1: float = 0.0,
) -> np.ndarray:
    """Defect mask for the assembled canvas. Uncovered pixels are 1.0 (loader
    convention: clean). ``coverage`` limits each part when there is no seam.

    With a seam, each pixel's mask comes from the part the pixel itself came from, so
    the mask describes what is actually on the canvas. Without one the blend is an
    average of every part, and the mask is a per-pixel max: film dust lands at the same
    canvas place in every part and survives, while a speck on the camera side lands in
    only one and is diluted rather than flagged.
    """
    w, h = canvas_wh
    acc = np.full((h, w), -1.0, np.float32)
    for i, (ir, transform) in enumerate(zip(irs, transforms)):
        warped, mask = warp_into_canvas(ir, transform, canvas_wh, interpolation="linear", k1=k1)
        if seams is not None:
            sel = seams[i]
        else:
            sel = mask if coverage is None else coverage[i]
        negpy_core.ir_blend_into(acc, np.ascontiguousarray(warped, dtype=np.float32), np.ascontiguousarray(sel, dtype=bool), seams is None)
    negpy_core.ir_finish(acc)
    return acc


def stitch_composite(
    parts: List[np.ndarray],
    irs: Sequence[Optional[np.ndarray]],
    config: StitchConfig,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Warp, find each part's lit coverage, gain-compensate, then seam-cut and blend the
    decoded parts into one frame.

    ``parts`` is consumed (slots dropped after warping) to cap peak memory.
    IR is carried only when every part has one.
    """
    transforms, canvas = scale_transforms(config, [(p.shape[1], p.shape[0]) for p in parts])
    decoded_scale = canvas[0] / max(config.stitch_canvas[0], 1)
    feather_px = _SEAM_FEATHER_PX * decoded_scale
    warped: List[np.ndarray] = []
    masks: List[np.ndarray] = []
    for i in range(len(parts)):
        img, mask = warp_into_canvas(parts[i], transforms[i], canvas, k1=config.stitch_k1)
        parts[i] = None  # type: ignore[call-overload]
        warped.append(img)
        masks.append(mask)
    # Unlit areas are judged on the parts as captured, so the gains come after.
    coverage = lit_coverage(warped, masks, canvas, decoded_scale)
    # Each part matches the first earlier part whose coverage overlaps its own, in order.
    part_edge = round(max(max(s) for s in config.stitch_sizes) * decoded_scale) if config.stitch_sizes else None
    for i in range(1, len(warped)):
        for j in range(i):
            if negpy_core.mask_overlap(coverage[j], coverage[i]) >= _MIN_OVERLAP_PX:
                gain_compensate(warped[j], coverage[j], warped[i], coverage[i], part_edge)
                break
    seams = find_seams(warped, coverage, canvas)
    if seams is None:
        blended = feather_blend(warped, coverage)
    else:
        blended = seam_blend(warped, coverage, seams, feather_px)
    rgb = np.ascontiguousarray(blended, dtype=np.float32)
    negpy_core.clip_unit(rgb)
    ir = None
    if irs and all(x is not None for x in irs):
        ir = blend_ir(irs, transforms, canvas, seams, coverage, config.stitch_k1)  # type: ignore[arg-type]
    return rgb, ir
