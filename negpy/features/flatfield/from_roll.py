"""Flat field from a roll's own negatives. Clear film lets the same share of light through everywhere, so
its brightness along the film's border shows how even the light is."""

from enum import StrEnum
from typing import List, NamedTuple, Optional, Sequence, Tuple

import negpy_core
import numpy as np

from negpy.features.flatfield.logic import _GAIN_MAX, _GAIN_MIN, _GAIN_WORK_SIZE, work_copy

# Frames are read at this long side. The cell counts below are in its pixels.
_WORK_SIZE = 360
#: Fewer frames than this with a clear border give no estimate.
ROLL_MIN_FRAMES = 6
#: A longer roll is sampled evenly down to this many frames.
ROLL_MAX_FRAMES = 16

# Densities below are log10 of the linear scan, so 0.30 is one stop.
_HOLDER_DEPTH = 1.9  # darker than clear film by this much, and joined to the edge: the holder
_BORDER_CELLS = 16.0
_HOLDER_MARGIN = 5
_LIGHT_MARGIN = 13  # bare light spreads further over the film beside it
_MIN_BORDER_CELLS = 150
_MIN_INSIDE_CELLS = 60
_CELLS_PER_FRAME = 1200
_CLIPPED = 0.98

_UPPER = 0.97  # clear film is the brightest film, so the fit runs along the top of the readings
_FIT_SCALE = 0.004
_FIT_STEPS = 40
_INSIDE_ROUNDS = 3
_INSIDE_TOLERANCE = 0.006
# Pull on the curved terms toward none: a direction the border does not show stays uncorrected.
_CURVE_PRIOR = 0.5
# Clear film must show along this share of the outline in the roll's middle frame, counted in stretches by angle.
_MIN_OUTLINE = 0.22
# And along this share of two sides that face each other: from one side, or two that meet, the far side is a guess.
_MIN_SIDE = 0.25
_STRETCHES = 32
_STRETCH_CELLS = 12
# Along the border, clear film keeps within this much of its own level: darker is picture, brighter is bare light.
_CLEAR_BAND = (0.15, 0.05)
# Until the light's tilt is known, clear film on the weak side may be this much darker.
_TILT_ROOM = 0.4
# With the tint following density on this much of the film it is black and white, where bare light passes for clear film.
_ONE_TINT = 0.72
#: The roll's halves may differ by this much (rms density along the borders).
HALVES_LIMIT = 0.012

_POWERS = ((0, 1), (0, 2), (1, 0), (1, 1), (2, 0))  # of x and y; the constant is each frame's own
_CURVED = np.diag([float(i + j == 2) for i, j in _POWERS])


class RollFlatReason(StrEnum):
    TOO_FEW = "too_few"
    MOVED = "moved"


class FrameLevels(NamedTuple):
    """One frame at the working size: log10 levels, their local spread, and where a channel clips."""

    levels: np.ndarray
    spread: np.ndarray
    clipped: np.ndarray


class RollFlatField(NamedTuple):
    gain: Optional[np.ndarray]
    used: int
    falloff: float = 0.0  # share of light missing at the darkest part of the film
    reason: Optional[RollFlatReason] = None
    halves: float = 0.0


class _Cells(NamedTuple):
    levels: np.ndarray
    border: np.ndarray
    inside: np.ndarray
    film: np.ndarray
    one_tint: float  # share of the film whose tint follows from its density


def read_levels(image: np.ndarray) -> FrameLevels:
    """Reduce a linear, sensor-layout frame to what the estimate needs."""
    small = np.ascontiguousarray(work_copy(image, _WORK_SIZE), dtype=np.float32)
    levels = negpy_core.gaussian_blur(np.log10(np.maximum(small, 1e-5)).astype(np.float32), (9, 9), 1.0)
    green = np.ascontiguousarray(levels[..., 1])
    mean = negpy_core.box_filter(green, (5, 5))
    spread = np.sqrt(np.maximum(negpy_core.box_filter(green * green, (5, 5)) - mean * mean, 0.0))
    return FrameLevels(levels, spread, small.max(axis=-1) >= _CLIPPED)


def sample_frames(count: int) -> List[int]:
    """The frames to read: all, or an even spread over a long roll."""
    return np.unique(np.linspace(0, count - 1, min(count, ROLL_MAX_FRAMES)).round().astype(int)).tolist() if count else []


def _dilate(mask: np.ndarray, size: int) -> np.ndarray:
    return negpy_core.morphology_ex(np.ascontiguousarray(mask, dtype=np.uint8), 1, np.ones((size, size), np.uint8)) > 0


def _joined_to_edge(mask: np.ndarray) -> np.ndarray:
    opened = negpy_core.morphology_ex(np.ascontiguousarray(mask, dtype=np.uint8), 2, np.ones((3, 3), np.uint8))
    labels = negpy_core.connected_components_with_stats(np.pad(opened, 1, constant_values=1))[1]
    return (labels == labels[0, 0])[1:-1, 1:-1]


def _tint(levels: np.ndarray) -> np.ndarray:
    return levels - levels[..., 1:2]


def _clear_tint(frames: Sequence[Tuple[np.ndarray, np.ndarray]], percentile: float) -> np.ndarray:
    """The color of clear film: the median over the frames of their brightest cells under a mask."""
    tints = []
    for levels, mask in frames:
        cells = levels[mask]
        if len(cells) < _MIN_BORDER_CELLS:
            continue
        top = np.percentile(cells[:, 1], percentile)
        tints.append(np.median(_tint(cells[np.abs(cells[:, 1] - top) < 0.03]), axis=0))
    return np.median(tints, axis=0) if tints else np.zeros(3, np.float32)


def _one_tint(film: np.ndarray) -> float:
    """The share of the film whose tint follows from its density: nearly all of it on black and white film, even
    where silver or a stain is not quite neutral, and far less where a picture has color."""
    if not len(film):
        return 1.0
    density, tint = film[:, 1:2] - film[:, 1:2].mean(), _tint(film) - _tint(film).mean(axis=0)
    slope = (density * tint).sum(axis=0) / max(float((density**2).sum()), 1e-9)
    return float((np.abs(tint - density * slope).max(axis=1) < 0.02).mean())


def _find_cells(frames: Sequence[FrameLevels]) -> List[_Cells]:
    """Per frame, the clear film along its border and the areas inside that have the color of clear film."""
    tint = _clear_tint([(f.levels, np.ones(f.spread.shape, bool)) for f in frames], 98.0)
    found = []
    for f in frames:
        alike = (np.abs(_tint(f.levels) - tint) < 0.06).all(axis=-1)
        green = f.levels[..., 1]
        top = np.percentile(green[alike] if alike.sum() >= _MIN_BORDER_CELLS else green, 98.0)
        over = f.levels - (top + tint)
        holder = _joined_to_edge(green < top - _HOLDER_DEPTH)
        light = f.clipped | ((over.min(axis=-1) > 0.10) & (over[..., 1:].max(axis=-1) > 0.16))
        light |= (over[..., 2] - over[..., 0] > 0.30) & (over[..., 2] > 0.25)
        film = ~_dilate(holder, _HOLDER_MARGIN) & ~_dilate(light, _LIGHT_MARGIN)
        depth = negpy_core.distance_transform(np.pad(film, 1).astype(np.uint8), 2, 3)[1:-1, 1:-1]
        found.append((f, film, depth))
    tint = _clear_tint([(f.levels, film & (d > 1) & (d <= _BORDER_CELLS) & (f.spread < 0.02)) for f, film, d in found], 85.0)
    cells = []
    for f, film, depth in found:
        off = np.abs(_tint(f.levels) - tint).max(axis=-1)
        border = film & (depth > 1) & (depth <= _BORDER_CELLS) & (f.spread < 0.02) & (off < 0.035)
        inside = film & (depth > _BORDER_CELLS) & (f.spread < 0.015) & (off < 0.03)
        cells.append(_Cells(f.levels, border, inside, film, _one_tint(f.levels[film])))
    return cells


def _basis(shape: Tuple[int, int]) -> np.ndarray:
    """The curve's terms at every cell, with the long side running from -1 to 1."""
    h, w = shape
    half = max(h, w) / 2.0
    y, x = np.mgrid[0:h, 0:w]
    x, y = (x - (w - 1) / 2.0) / half, (y - (h - 1) / 2.0) / half
    return np.stack([x**i * y**j for i, j in _POWERS], axis=-1)


def _pick(mask: np.ndarray) -> np.ndarray:
    at = np.flatnonzero(mask)
    return at if len(at) <= _CELLS_PER_FRAME else at[np.linspace(0, len(at) - 1, _CELLS_PER_FRAME).astype(int)]


def _solve(terms: np.ndarray, values: np.ndarray, frame: np.ndarray, count: int, prior: float) -> Tuple[np.ndarray, np.ndarray]:
    """One channel's curve and each frame's own level, along the upper edge of the readings."""
    level = np.array([np.percentile(values[frame == i], 75) for i in range(count)])
    error = values - level[frame]
    curve = np.zeros(terms.shape[1])
    pull = _CURVED * prior**2 * len(terms) / 900.0 + 1e-6 * np.eye(terms.shape[1])
    for _ in range(_FIT_STEPS):
        weight = np.where(error > 0, _UPPER, 1.0 - _UPPER) / np.maximum(np.abs(error), _FIT_SCALE)
        weight /= weight.mean()
        total = np.bincount(frame, weight, count)
        center = np.stack([np.bincount(frame, weight * t, count) for t in terms.T], axis=1) / total[:, None]
        mean = np.bincount(frame, weight * values, count) / total
        centered = terms - center[frame]
        weighted = centered * weight[:, None]
        curve = np.linalg.solve(weighted.T @ centered + pull, weighted.T @ (values - mean[frame]))
        level = mean - center @ curve
        error = values - level[frame] - terms @ curve
    return curve, level


def _fit(cells: Sequence[_Cells], basis: np.ndarray, prior: float = _CURVE_PRIOR) -> np.ndarray:
    """The light's shape as one smooth curve per channel (terms, channels). Areas inside the picture join
    once they reach the level the border predicts for clear film."""
    flat = basis.reshape(-1, basis.shape[-1])
    levels = [c.levels.reshape(-1, 3) for c in cells]
    border = [_pick(c.border) for c in cells]
    picked = border
    curves = np.zeros((flat.shape[1], 3))
    for round_ in range(_INSIDE_ROUNDS + 1):
        at = np.concatenate(picked)
        frame = np.repeat(np.arange(len(cells)), [len(p) for p in picked])
        values = np.concatenate([lv[p] for lv, p in zip(levels, picked)]).astype(np.float64)
        solved = [_solve(flat[at], values[:, c], frame, len(cells), prior) for c in range(3)]
        curves = np.stack([s[0] for s in solved], axis=1)
        if round_ == _INSIDE_ROUNDS:
            break
        shape = flat @ curves
        picked = []
        for i, c in enumerate(cells):
            clear = c.inside.ravel() & (levels[i] - shape - [s[1][i] for s in solved] > -_INSIDE_TOLERANCE).all(axis=1)
            picked.append(np.concatenate([border[i], _pick(clear)]) if clear.sum() >= _MIN_INSIDE_CELLS else border[i])
    return curves


def _border_difference(cells: Sequence[_Cells], basis: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """How far two estimates part along the borders, inside each frame: the part the borders can tell."""
    flat = basis.reshape(-1, basis.shape[-1]) @ (a - b)
    parts = [flat[_pick(c.border)] for c in cells]
    return float(np.sqrt(np.mean(np.concatenate([p - p.mean(axis=0) for p in parts]) ** 2)))


def _keep_clear(found: Sequence[_Cells], tilt: np.ndarray, below: float = _CLEAR_BAND[0]) -> List[_Cells]:
    """The border readings near the border's own level once the *tilt* of the light is taken out."""
    kept = []
    for c in found:
        green = c.levels[..., 1] - tilt
        if c.border.any():
            above = green - np.percentile(green[c.border], 85, method="nearest")
            c = c._replace(border=c.border & (above > -below) & (above < _CLEAR_BAND[1]))
        kept.append(c)
    return kept


def _light_tilt(found: Sequence[_Cells], basis: np.ndarray, color: bool) -> np.ndarray:
    """How the light leans over the frame: a third of a stop between two sides would take the weak one's clear film
    out of the band. None on black and white film, where bare light beside the film would pass for a tilt."""
    level = np.zeros(basis.shape[:2])
    cells = [c for c in _keep_clear(found, level, below=_TILT_ROOM) if c.border.sum() >= _MIN_BORDER_CELLS]
    if not (color and cells):
        return level
    return basis @ (_fit(cells, basis)[:, 1] * (1.0 - np.diag(_CURVED)))


def _outline_share(cells: _Cells, tilt: np.ndarray) -> np.ndarray:
    """The share of the film's outline that shows clear film, for the left, top, right and bottom side. Dark
    picture edges in a scan with no border pass for clear film in a few places only."""
    rows, cols = np.nonzero(cells.border)
    if not len(rows):
        return np.zeros(4)
    green = cells.levels[rows, cols, 1] - tilt[rows, cols]
    near = np.abs(green - np.percentile(green, 85)) < 0.08
    film_rows, film_cols = np.flatnonzero(cells.film.any(axis=1)), np.flatnonzero(cells.film.any(axis=0))
    y = (rows[near] - film_rows.mean()) / max(np.ptp(film_rows), 1)
    x = (cols[near] - film_cols.mean()) / max(np.ptp(film_cols), 1)
    stretch = ((np.arctan2(y, x) / np.pi + 1.0) / 2.0 * _STRETCHES).astype(int) % _STRETCHES
    clear = np.bincount(stretch, minlength=_STRETCHES) >= _STRETCH_CELLS
    return np.roll(clear, _STRETCHES // 8).reshape(4, -1).mean(axis=1)


def estimate_roll_flat(frames: Sequence[FrameLevels]) -> RollFlatField:
    """The gain map that evens out the light the frames share, or why there is none. The frames come in
    the order of the roll and share one size."""
    if len(frames) < ROLL_MIN_FRAMES:
        return RollFlatField(None, len(frames), reason=RollFlatReason.TOO_FEW)
    basis = _basis(frames[0].spread.shape)
    every = _find_cells(frames)
    color = bool(np.median([c.one_tint for c in every]) <= _ONE_TINT)
    tilt = _light_tilt(every, basis, color)
    found = _keep_clear(every, tilt)
    clear = [i for i, c in enumerate(found) if c.border.sum() >= _MIN_BORDER_CELLS]
    cells = [found[i] for i in clear]
    outline = np.array([_outline_share(c, tilt) for c in found])
    side = np.median(outline, axis=0)
    facing = max(min(side[0], side[2]), min(side[1], side[3]))
    if len(cells) < ROLL_MIN_FRAMES or np.median(outline.mean(axis=1)) < _MIN_OUTLINE or facing < _MIN_SIDE:
        return RollFlatField(None, len(cells), reason=RollFlatReason.TOO_FEW)
    film = np.mean([c.film for c in cells], axis=0) > 0.5
    if not film.any():
        return RollFlatField(None, len(cells), reason=RollFlatReason.TOO_FEW)
    half = len(cells) // 2
    first, second = ([every[i] for i in part] for part in (clear[:half], clear[half:]))
    halves = _border_difference(cells, basis, _half_fit(first, basis, color), _half_fit(second, basis, color))
    if halves > HALVES_LIMIT:
        return RollFlatField(None, len(cells), reason=RollFlatReason.MOVED, halves=halves)
    gain, falloff = _gain_map(_fit(cells, basis), film)
    return RollFlatField(gain, len(cells), falloff, None, halves)


def _half_fit(half: Sequence[_Cells], basis: np.ndarray, color: bool) -> np.ndarray:
    """One half's curve with the light's tilt of that half alone: where the light moved far, the tilt of the whole
    roll would take the clear film of the other frames out of the band, and the halves would agree."""
    return _fit(_keep_clear(half, _light_tilt(half, basis, color)), basis)


def _gain_map(curves: np.ndarray, film: np.ndarray) -> Tuple[np.ndarray, float]:
    """The gain at the profile's size. Beyond the film the curve has no readings, so its value at the film's
    edge carries on."""
    rows, cols = np.flatnonzero(film.any(axis=1)), np.flatnonzero(film.any(axis=0))
    h, w = film.shape
    y = np.clip(np.arange(h), rows[0], rows[-1])
    x = np.clip(np.arange(w), cols[0], cols[-1])
    light = 10.0 ** (_basis(film.shape)[np.ix_(y, x)] @ curves)
    lit = light[film]
    falloff = 1.0 - float((lit[:, 1] / lit[:, 1].max()).min())
    gain = np.clip(lit.mean(axis=0) / light, _GAIN_MIN, _GAIN_MAX).astype(np.float32)
    return work_copy(gain, _GAIN_WORK_SIZE), falloff
