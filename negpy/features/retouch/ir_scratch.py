"""Thin dark scratches shared by the linear picture and its infrared plane."""

import negpy_core
import numpy as np

from negpy.features.retouch.logic import _HAIR_INPAINT_PAD, _IR_DETECT_MAX, _IR_DETECT_REF, _ir_detect_scale
from negpy.kernel.image.logic import get_luminance
from negpy.kernel.system.override import PREVIEW_SIZE_MIN

_BROAD = 0.90
_DEEP = 0.68
_BATCH = 2048
_LOCAL_DROP = 0.005
_NOISE_LAG = 4
_NOISE_FLOOR = 0.024


class _Footprint:
    """Lengths relative to the finest detection plane. Area sampling also dilutes the visible trough."""

    def __init__(self, ratio: np.ndarray, sigma: float):
        scale = min(1.0, _ir_detect_scale(ratio) * _IR_DETECT_REF / _IR_DETECT_MAX)
        # Below the smallest preview the input is a native crop.
        if max(ratio.shape) < PREVIEW_SIZE_MIN:
            scale = 1.0
        self.contrast = 0.009 * scale
        self.seed = 0.012 * scale
        self.neighbor = 1 - 0.027 * scale
        # The bar divides by sqrt(sample count). Scale the minimum mean dip with the footprint.
        self.noise_floor = _NOISE_FLOOR * scale**1.5
        # Resolved IR grain needs a longer trace even when area sampling dilutes the visible line.
        scale = min(1.0, max(scale, sigma / _NOISE_FLOOR))
        self.half = round(12 * scale)
        self.stride = round(8 * scale)
        self.anchor = self.flank = round(4 * scale)
        self.block = round(32 * scale)
        self.margin = self.anchor + self.flank
        self.radius = round(2 * scale)
        self.run = np.arange(-self.half, self.half + 1, dtype=np.int32)
        self.slopes = np.arange(-self.anchor, self.anchor + 1, dtype=np.int32)


def _line_noise(ratio: np.ndarray, luma: np.ndarray | None = None) -> tuple[float, np.ndarray]:
    """Estimate noise from sparse differences. For independent Gaussian samples,
    sigma = MAD(diff) / (sqrt(2) * 0.67449). A scan smoothed over adjacent
    pixels has fewer independent samples: var(diff at lag k) = 2 sigma² (1 - rho_k).
    """
    stride = max(5, int(np.sqrt(ratio.size / 8192)))
    base = ratio[:-_NOISE_LAG:stride, :-_NOISE_LAG:stride]
    flat = None
    if luma is not None:
        sample = luma[:-_NOISE_LAG:stride, :-_NOISE_LAG:stride]
        change = np.maximum(
            abs(luma[_NOISE_LAG::stride, :-_NOISE_LAG:stride] - sample), abs(luma[:-_NOISE_LAG:stride, _NOISE_LAG::stride] - sample)
        )
        quiet = change < 0.05 * sample
        if np.count_nonzero(quiet) >= 100:
            flat = quiet

    def deviation(lag):
        vertical = ratio[lag::stride, :-_NOISE_LAG:stride][: len(base)] - base
        horizontal = ratio[:-_NOISE_LAG:stride, lag::stride][:, : base.shape[1]] - base
        if flat is not None:
            vertical, horizontal = vertical[flat], horizontal[flat]
        differences = np.abs((vertical, horizontal))
        finite = differences[np.isfinite(differences)]
        return 1.0484 * float(np.median(finite)) if finite.size else 0.0

    sigma = deviation(_NOISE_LAG)

    def correlation(lag):
        if not sigma or base.size < 100:
            return 0.0
        estimate = 1 - (deviation(lag) / sigma) ** 2
        return estimate if estimate > 0.2 else 0.0

    first, second = correlation(1), correlation(2)
    along = 1 + 2 * (first + second)
    center = np.array([1, (1 + first) / 2, (3 + 4 * first + 2 * second) / 9], dtype=np.float32)
    return sigma * along**0.5, center + (1 + first) / 4


def _local_support(drop: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """A noisy sample needs IR dips on both sides within two steps along the ridge."""
    evidence = np.where(valid, np.clip(drop, -0.06, 0.06) - _LOCAL_DROP, 0)
    padded = np.pad(evidence, ((0, 0), (2, 2)))
    before = padded[:, :-4] + padded[:, 1:-3]
    after = padded[:, 3:-1] + padded[:, 4:]
    between = (before > 0) & (after > 0)
    return valid & ((evidence > 0) | between) & (before + evidence + after > 0)


def _fit_ridges(
    light: np.ndarray, ratio: np.ndarray, origins: np.ndarray, along: int, across: int, f: _Footprint
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Fit the tangent on the picture alone, so the fit cannot select IR noise.

    Opposite probes within sqrt(5) px reject broad troughs. Each end of the
    tangent can round to the next pixel independently. Interleave the integer
    slopes with half-steps, then allow a pixel of bend along the predicted line.
    """
    infrared = ratio.ravel()
    flank = f.flank * across
    # Reject flat IR before the tangent search. Only the picture selects the direction.
    drop = (infrared[origins - flank] + infrared[origins + flank]) * 0.5 - infrared[origins]
    origins = origins[(drop > _LOCAL_DROP) & (infrared[origins] >= _DEEP)]
    narrow = np.zeros(len(origins), dtype=bool)
    for normal in (2 * across, 2 * across + along, 2 * across - along):
        narrow |= np.minimum(light[origins - normal], light[origins + normal]) > (1 + f.contrast) * light[origins]
    origins = origins[narrow]
    if not origins.size:
        return None

    step = f.anchor * along + across * f.slopes

    def trough(indices):
        return np.minimum(light[indices - flank], light[indices + flank]) - light[indices]

    left = trough(origins[:, None] - step)
    right = trough(origins[:, None] + step)
    match = np.empty((len(origins), 4 * f.anchor + 1), dtype=np.float32)
    match[:, ::2] = np.minimum(left, right)
    match[:, 1::2] = np.maximum(np.minimum(left[:, :-1], right[:, 1:]), np.minimum(left[:, 1:], right[:, :-1]))
    best = match.argmax(axis=1)
    keep = match[np.arange(len(origins)), best] > f.contrast * light[origins]
    # The whole fitted path must leave room for the ridge adjustment and both IR strips.
    column = origins % along if across == 1 else origins // across
    span = ratio.shape[1] if across == 1 else ratio.shape[0]
    slopes = (best - 2 * f.anchor) / (2 * f.anchor)
    keep &= np.minimum(column, span - 1 - column) >= np.rint(abs(slopes) * f.half) + f.flank + 2
    if not keep.any():
        return None

    origins = origins[keep]
    drift = np.rint(slopes[keep, None] * f.run).astype(np.int32)
    path = origins[:, None] + f.run * along + drift * across
    ridge = trough(path)
    minus, plus = trough(path - across), trough(path + across)
    path += across * np.where(ridge >= np.maximum(minus, plus), 0, np.where(minus > plus, -1, 1)).astype(np.int32)
    valid = (np.maximum(ridge, np.maximum(minus, plus)) > f.contrast * light[path]) & (infrared[path] >= _DEEP)
    enough = valid.sum(axis=1) >= f.half
    if not enough.any():
        return None
    return origins[enough], path[enough], valid[enough]


def _trace(
    mask: np.ndarray,
    previous: np.ndarray | None,
    light: np.ndarray,
    ratio: np.ndarray,
    origins: np.ndarray,
    along: int,
    across: int,
    threshold: float,
    noise: np.ndarray,
    f: _Footprint,
) -> np.ndarray:
    """Write corroborated pixels and return only the origins that still need an overlapping seed."""
    ridges = _fit_ridges(light, ratio, origins, along, across, f)
    if ridges is None:
        return origins[:0]
    origins, path, valid = ridges
    infrared = ratio.ravel()
    flank = f.flank * across
    counts = valid.sum(axis=1)
    limit = f.neighbor * np.minimum(light[path - flank], light[path + flank])
    center = infrared[path]
    neighbors = np.zeros(path.shape, np.int8)
    near = np.zeros_like(center)
    for side in (-across, across):
        adjacent = light[path + side] < limit
        center += infrared[path + side] * adjacent
        neighbors += adjacent
        near += infrared[path + side * (1 + adjacent.astype(np.int32))]
    center /= neighbors + 1

    def shoulder(side):
        return (infrared[path + side * flank] + infrared[path + side * (flank + across)]) * 0.5

    def mean_drop(strip):
        return (np.clip(strip - center, -0.12, 0.12) * valid).sum(axis=1) / counts

    left, right = shoulder(-1), shoulder(1)
    lower, upper = mean_drop(left), mean_drop(right)
    strength = np.minimum((lower + upper) * 0.5, np.minimum(lower, upper) / 0.7)
    variance = (noise[neighbors] * valid).sum(axis=1)
    bar = threshold * np.sqrt(variance) / counts
    # Smooth IR grain can give strong contrast at the distant strips alone.
    strength = np.minimum(strength, 2 * mean_drop(near * 0.5))
    background = (left + right) * 0.5
    supported = _local_support(background - infrared[path], valid)
    weak = (strength >= 0.32 * bar) & (supported.sum(axis=1) >= f.half)
    if not weak.any():
        return origins[:0]
    weak[weak] = ~_on_broad_mark(path[weak], ratio, f)
    if previous is None:
        # A short dip on a wire must not supply most of the evidence, even on a short trace.
        dips = np.clip(background - center, 0, 0.12) * valid
        windows = np.lib.stride_tricks.sliding_window_view(dips, max(6, f.run.size // 3), axis=1)
        distributed = 3 * windows.sum(axis=2).max(axis=1) <= 2 * dips.sum(axis=1)
        accepted = weak & (strength >= bar) & distributed
    else:
        accepted = weak & ((previous[path] & supported).sum(axis=1) >= f.anchor)
    if accepted.any():
        path, supported, background, limit = path[accepted], supported[accepted], background[accepted], limit[accepted]
        mask[path[supported]] = True
        for side in (-across, across):
            adjacent = supported & (light[path + side] < limit)
            if adjacent.any():
                adjacent = _local_support(background - infrared[path + side], adjacent)
                mask[path[adjacent] + side] = True
                outer = adjacent & (light[path - side] >= limit) & (light[path + 2 * side] < limit)
                if outer.any():
                    outer = _local_support(background - infrared[path + 2 * side], outer)
                    mask[path[outer] + 2 * side] = True
    return origins[weak & ~accepted]


def _on_broad_mark(path: np.ndarray, ratio: np.ndarray, f: _Footprint) -> np.ndarray:
    """Reject a ridge inside a broad primary mark, including its soft tip."""
    anchors = path[:, f.half - f.anchor : f.half + f.anchor + 1 : f.anchor]
    row, column = np.divmod(anchors, ratio.shape[1])
    size = 2 * f.radius + 1
    patches = np.lib.stride_tricks.sliding_window_view(ratio, (size, size))[row - f.radius, column - f.radius]
    return (np.count_nonzero(patches < _BROAD, axis=(-2, -1)) >= 0.8 * size**2).any(axis=1)


def _origins(image: np.ndarray, along: int, across: int, contrast: float, f: _Footprint) -> np.ndarray:
    rows = image[f.half : -f.half : f.stride]
    center = rows[:, f.margin : -f.margin]
    left = center < (1 - contrast) * rows[:, f.margin - f.flank : -f.margin - f.flank]
    right = center < (1 - contrast) * rows[:, f.margin + f.flank : -f.margin + f.flank]
    possible = left & right
    # At short flank distances only the middle of a stripe clears both sides. Count its edges too.
    width = possible.shape[1]
    if width >= f.block:
        edges = left | right
        end = width - width % f.block
        blocks = edges[:, :end].reshape(len(rows), -1, f.block)
        possible[:, :end].reshape(blocks.shape)[blocks.sum(axis=2, dtype=np.uint8) > f.block // 4] = False
        possible[edges[:, -f.block :].sum(axis=1) > f.block // 4, -f.block :] = False
    row, column = np.divmod(np.flatnonzero(possible), width)
    return ((f.half + row * f.stride) * along + (column + f.margin) * across).astype(np.int32)


def _protect_donors(mask: np.ndarray, routed: np.ndarray) -> None:
    """Keep the inpaint context and its mirrored grain samples out of the scratch fill."""
    routed = np.ascontiguousarray(routed, dtype=np.uint8)
    kernel = np.ones((2 * _HAIR_INPAINT_PAD + 1,) * 2, np.uint8)
    protected = negpy_core.morphology_ex(routed, negpy_core.MORPH_DILATE, kernel)
    mask[protected.view(bool)] = False
    if not mask.any():
        return

    # A wide core can borrow grain beyond the crop pad. Mirror through its nearest clean pixel as in add_clean_grain.
    y, x = np.nonzero(routed)
    if not y.size:
        return
    top, left = max(0, y.min() - 2), max(0, x.min() - 2)
    crop = np.ascontiguousarray(routed[top : y.max() + 3, left : x.max() + 3])
    holes = negpy_core.morphology_ex(crop, negpy_core.MORPH_DILATE, negpy_core.ellipse_kernel((3, 3)))
    _, labels = negpy_core.distance_transform_labels(holes)
    y, x = np.nonzero(holes)
    clean = np.flatnonzero(holes == 0)
    if not clean.size:
        return
    cy, cx = np.divmod(clean[labels[y, x] - 1], holes.shape[1])
    protected.fill(0)
    protected[np.clip(top + 2 * cy - y, 0, mask.shape[0] - 1), np.clip(left + 2 * cx - x, 0, mask.shape[1] - 1)] = 1
    # Four sigma of the grain blur and one pixel for the mask resample.
    grain = negpy_core.morphology_ex(protected, negpy_core.MORPH_DILATE, np.ones((11, 11), np.uint8))
    mask[grain.view(bool)] = False


def faint_scratch_mask(ratio: np.ndarray, img_det: np.ndarray, onset: float, routed: np.ndarray | None = None) -> np.ndarray:
    """Extra fill pixels at detection scale. Both inputs must use the same grid.

    At default sensitivity a seed needs a 4.2-sigma mean dip, with at least
    70% of that contrast on each side. Subsample search rows, not the traces.
    """
    height, width = ratio.shape
    if img_det.shape != (height, width, 3):
        raise ValueError("The visible and infrared planes must have the same size.")
    mask = np.zeros((height, width), dtype=bool)
    if min(height, width) <= 2 * _NOISE_LAG:
        return mask
    luma = get_luminance(img_det)
    ratio = np.ascontiguousarray(ratio, dtype=np.float32)
    sigma, noise = _line_noise(ratio, luma)
    f = _Footprint(ratio, sigma)
    if min(height, width) <= 2 * f.half:
        return mask
    threshold = (4.2 + 12 * (0.871 - onset)) * max(sigma, f.noise_floor)
    sample, neighbor = luma[::19, :-1:19], luma[::19, 1::19]
    finite = np.isfinite(sample) & np.isfinite(neighbor)
    contrast = np.abs(sample[finite] - neighbor[finite]) / np.maximum(sample[finite], 1e-5)
    seed_contrast = float(np.clip(2.5 * np.median(contrast), f.seed, 0.12)) if contrast.size else f.seed
    work = [(_origins(luma, width, 1, seed_contrast, f), width, 1), (_origins(luma.T, 1, width, seed_contrast, f), 1, width)]
    # Refit only the weak origins. Each pass reads the same snapshot across batches and directions.
    marked = 0
    for generation in range(3):
        previous = mask.ravel().copy() if generation else None
        for i, (origins, along, across) in enumerate(work):
            pending = 0
            for offset in range(0, len(origins), _BATCH):
                batch = origins[offset : offset + _BATCH]
                weak = _trace(mask.ravel(), previous, luma.ravel(), ratio, batch, along, across, threshold, noise, f)
                origins[pending : pending + weak.size] = weak
                pending += weak.size
            work[i] = (origins[:pending], along, across)
        total = np.count_nonzero(mask)
        if total == marked or not any(origins.size for origins, _, _ in work):
            break
        marked = total
    if total and routed is not None:
        _protect_donors(mask, routed)
    return mask
