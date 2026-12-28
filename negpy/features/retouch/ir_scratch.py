"""Thin dark scratches shared by the linear picture and its infrared plane."""

import negpy_core
import numpy as np

from negpy.kernel.image.logic import get_luminance

_HALF = 12
_STRIDE = 8
_ANCHOR = 4
_FLANK = 4
_BROAD = 0.90
_DEEP = 0.68
_HALO = 16  # Include the donor context of the routed hair inpaint.
_BATCH = 2048
_BLOCK = 32
_MARGIN = _ANCHOR + _FLANK
_LOCAL_DROP = 0.005
_RUN = np.arange(-_HALF, _HALF + 1, dtype=np.int32)
_SLOPES = np.arange(-_ANCHOR, _ANCHOR + 1, dtype=np.int32)


def _line_noise(ratio: np.ndarray, luma: np.ndarray | None = None) -> tuple[float, np.ndarray]:
    """Estimate noise from sparse differences. For independent Gaussian samples,
    sigma = MAD(diff) / (sqrt(2) * 0.67449). A scan smoothed over adjacent
    pixels has fewer independent samples: var(diff at lag k) = 2 sigma² (1 - rho_k).
    """
    stride = max(5, int(np.sqrt(ratio.size / 8192)))
    base = ratio[:-_FLANK:stride, :-_FLANK:stride]
    flat = None
    if luma is not None:
        sample = luma[:-_FLANK:stride, :-_FLANK:stride]
        change = np.maximum(abs(luma[_FLANK::stride, :-_FLANK:stride] - sample), abs(luma[:-_FLANK:stride, _FLANK::stride] - sample))
        quiet = change < 0.05 * sample
        if np.count_nonzero(quiet) >= 100:
            flat = quiet

    def deviation(lag):
        vertical = ratio[lag::stride, :-_FLANK:stride][: len(base)] - base
        horizontal = ratio[:-_FLANK:stride, lag::stride][:, : base.shape[1]] - base
        if flat is not None:
            vertical, horizontal = vertical[flat], horizontal[flat]
        differences = np.abs((vertical, horizontal))
        finite = differences[np.isfinite(differences)]
        return 1.0484 * float(np.median(finite)) if finite.size else 0.0

    sigma = deviation(_FLANK)

    def correlation(lag):
        if not sigma or base.size < 100:
            return 0.0
        estimate = 1 - (deviation(lag) / sigma) ** 2
        return estimate if estimate > 0.2 else 0.0

    first, second = correlation(1), correlation(2)
    along = 1 + 2 * (first + second)
    center = np.array([1, (1 + first) / 2, (3 + 4 * first + 2 * second) / 9], dtype=np.float32)
    return max(0.024, sigma * along**0.5), center + (1 + first) / 4


def _local_support(drop: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """A noisy sample needs IR dips on both sides within two steps along the ridge."""
    evidence = np.where(valid, np.clip(drop, -0.06, 0.06) - _LOCAL_DROP, 0)
    padded = np.pad(evidence, ((0, 0), (2, 2)))
    before = padded[:, :-4] + padded[:, 1:-3]
    after = padded[:, 3:-1] + padded[:, 4:]
    between = (before > 0) & (after > 0)
    return valid & ((evidence > 0) | between) & (before + evidence + after > 0)


def _fit_ridges(
    light: np.ndarray, ratio: np.ndarray, origins: np.ndarray, along: int, across: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Fit the tangent on the picture alone, so the fit cannot select IR noise.

    Opposite probes within sqrt(5) px reject broad troughs. Each end of the
    tangent can round to the next pixel independently. Interleave the integer
    slopes with half-steps, then allow a pixel of bend along the predicted line.
    """
    infrared = ratio.ravel()
    flank = _FLANK * across
    narrow = np.zeros(len(origins), dtype=bool)
    for normal in (2 * across, 2 * across + along, 2 * across - along):
        narrow |= np.minimum(light[origins - normal], light[origins + normal]) > 1.025 * light[origins]
    origins = origins[narrow & (infrared[origins] >= _DEEP)]
    if not origins.size:
        return None

    step = _ANCHOR * along + across * _SLOPES

    def trough(indices):
        return np.minimum(light[indices - flank], light[indices + flank]) - light[indices]

    left = trough(origins[:, None] - step)
    right = trough(origins[:, None] + step)
    match = np.empty((len(origins), 4 * _ANCHOR + 1), dtype=np.float32)
    match[:, ::2] = np.minimum(left, right)
    match[:, 1::2] = np.maximum(np.minimum(left[:, :-1], right[:, 1:]), np.minimum(left[:, 1:], right[:, :-1]))
    best = match.argmax(axis=1)
    keep = match[np.arange(len(origins)), best] > 0.025 * light[origins]
    # The whole fitted path must leave room for the ridge adjustment and both IR strips.
    column = origins % along if across == 1 else origins // across
    span = ratio.shape[1] if across == 1 else ratio.shape[0]
    slopes = (best - 2 * _ANCHOR) / (2 * _ANCHOR)
    keep &= np.minimum(column, span - 1 - column) >= np.rint(abs(slopes) * _HALF) + _FLANK + 2
    if not keep.any():
        return None

    origins = origins[keep]
    drift = np.rint(slopes[keep, None] * _RUN).astype(np.int32)
    path = origins[:, None] + _RUN * along + drift * across
    ridge = trough(path)
    minus, plus = trough(path - across), trough(path + across)
    path += across * np.where(ridge >= np.maximum(minus, plus), 0, np.where(minus > plus, -1, 1)).astype(np.int32)
    valid = (np.maximum(ridge, np.maximum(minus, plus)) > 0.025 * light[path]) & (infrared[path] >= _DEEP)
    enough = valid.sum(axis=1) >= _HALF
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
) -> np.ndarray:
    """Write corroborated pixels and return only the origins that still need an overlapping seed."""
    ridges = _fit_ridges(light, ratio, origins, along, across)
    if ridges is None:
        return origins[:0]
    origins, path, valid = ridges
    infrared = ratio.ravel()
    flank = _FLANK * across
    counts = valid.sum(axis=1)
    limit = 0.96 * np.minimum(light[path - flank], light[path + flank])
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
    weak = (strength >= 0.32 * bar) & (supported.sum(axis=1) >= _HALF)
    if not weak.any():
        return origins[:0]
    weak[weak] = ~_on_broad_mark(path[weak], ratio)
    if previous is None:
        # One third of the path cannot supply more than two thirds of the seed evidence.
        dips = np.clip(background - center, 0, 0.12) * valid
        windows = np.lib.stride_tricks.sliding_window_view(dips, _RUN.size // 3, axis=1)
        distributed = 3 * windows.sum(axis=2).max(axis=1) <= 2 * dips.sum(axis=1)
        accepted = weak & (strength >= bar) & distributed
    else:
        accepted = weak & ((previous[path] & supported).sum(axis=1) >= 4)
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


def _on_broad_mark(path: np.ndarray, ratio: np.ndarray) -> np.ndarray:
    """Reject the whole span, including a soft tip, if any anchor sits inside a
    primary mark. A three-pixel diagonal covers at most 19 of 25 samples.
    """
    anchors = path[:, _HALF - _ANCHOR : _HALF + _ANCHOR + 1 : _ANCHOR]
    row, column = np.divmod(anchors, ratio.shape[1])
    patches = np.lib.stride_tricks.sliding_window_view(ratio, (5, 5))[row - 2, column - 2]
    return (np.count_nonzero(patches < _BROAD, axis=(-2, -1)) >= 20).any(axis=1)


def _origins(image: np.ndarray, along: int, across: int, contrast: float) -> np.ndarray:
    rows = image[_HALF:-_HALF:_STRIDE]
    flank = np.minimum(rows[:, _MARGIN - _FLANK : -_MARGIN - _FLANK], rows[:, _MARGIN + _FLANK : -_MARGIN + _FLANK])
    flank *= 1 - contrast
    possible = rows[:, _MARGIN:-_MARGIN] < flank
    # Dense texture gives no clean background. Check the last full block before clearing any overlap.
    width = possible.shape[1]
    if width >= _BLOCK:
        tail = possible[:, -_BLOCK:]
        dense = tail.sum(axis=1) > _BLOCK // 4
        blocks = possible[:, : width - width % _BLOCK].reshape(len(rows), -1, _BLOCK)
        blocks[blocks.sum(axis=2, dtype=np.uint8) > _BLOCK // 4] = False
        tail[dense] = False
    row, column = np.divmod(np.flatnonzero(possible), width)
    return ((_HALF + row * _STRIDE) * along + (column + _MARGIN) * across).astype(np.int32)


def faint_scratch_mask(ratio: np.ndarray, img_det: np.ndarray, onset: float) -> np.ndarray:
    """Extra fill pixels at detection scale. Both inputs must use the same grid.

    At default sensitivity a seed needs a 4.2-sigma mean dip, with at least
    70% of that contrast on each side. Subsample search rows, not the traces.
    """
    height, width = ratio.shape
    if img_det.shape != (height, width, 3):
        raise ValueError("The visible and infrared planes must have the same size.")
    mask = np.zeros((height, width), dtype=bool)
    if min(height, width) <= 2 * _HALF:
        return mask
    luma = get_luminance(img_det)
    ratio = np.ascontiguousarray(ratio, dtype=np.float32)
    sigma, noise = _line_noise(ratio, luma)
    threshold = (4.2 + 12 * (0.871 - onset)) * sigma
    sample, neighbor = luma[::19, :-1:19], luma[::19, 1::19]
    finite = np.isfinite(sample) & np.isfinite(neighbor)
    contrast = np.abs(sample[finite] - neighbor[finite]) / np.maximum(sample[finite], 1e-5)
    seed_contrast = float(np.clip(4 * np.median(contrast), 0.028, 0.12)) if contrast.size else 0.028
    work = [(_origins(luma, width, 1, seed_contrast), width, 1), (_origins(luma.T, 1, width, seed_contrast), 1, width)]
    # Refit only the weak origins. Each pass reads the same snapshot across batches and directions.
    marked = 0
    for generation in range(3):
        previous = mask.ravel().copy() if generation else None
        for i, (origins, along, across) in enumerate(work):
            pending = 0
            for offset in range(0, len(origins), _BATCH):
                batch = origins[offset : offset + _BATCH]
                weak = _trace(mask.ravel(), previous, luma.ravel(), ratio, batch, along, across, threshold, noise)
                origins[pending : pending + weak.size] = weak
                pending += weak.size
            work[i] = (origins[:pending], along, across)
        total = np.count_nonzero(mask)
        if total == marked or not any(origins.size for origins, _, _ in work):
            break
        marked = total
    if total:
        deep = ratio < _DEEP
        if deep.any():
            kernel = np.ones((2 * _HALO + 1,) * 2, np.uint8)
            protected = negpy_core.morphology_ex(deep.view(np.uint8), negpy_core.MORPH_DILATE, kernel)
            mask[protected.view(bool)] = False
    return mask
