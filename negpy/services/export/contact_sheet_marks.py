"""Grease pencil marks on a contact sheet: what a frame carries, where it is stored, how it is drawn. Lengths in mm."""

import math
import zlib
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any, Mapping, Optional

import numpy as np
from PIL import Image, ImageDraw

from negpy.domain.interfaces import PENCIL_MARKS_KEY, IRepository
from negpy.services.assets.rolls import unforked_hash
from negpy.services.film_edge.paint import RGB, blend, clip_box, px

MARKS_KEY = PENCIL_MARKS_KEY

BOX, CIRCLE, CROSS = "box", "circle", "cross"
SYMBOLS = (BOX, CIRCLE, CROSS)

PENCIL_YELLOW: RGB = (250, 205, 38)
PENCIL_RED: RGB = (216, 38, 34)
SYMBOL_RGB = {BOX: PENCIL_YELLOW, CIRCLE: PENCIL_YELLOW, CROSS: PENCIL_RED}

# The smallest crop side, as a fraction of the print; a shorter drag is a slip of the hand.
MIN_CROP = 0.04
# A side dragged down to exactly MIN_CROP can round to just under it.
_CROP_ROUNDING = 1e-6
# Pencil width as a fraction of the frame's short side, held between the two limits.
_WIDTH_OF_FRAME = 0.052
_WIDTH_LIMITS = (0.8, 2.2)
_CROP_WIDTH = 0.7
_GRAIN_MM = 0.14
# The circle is a superellipse: a higher exponent is squarer. At this reach its corners clear the frame's.
_LOOP_SQUARENESS = 4.5
_LOOP_REACH = 1.2
_OPACITY = 0.95

Rect = tuple[float, float, float, float]  # x, y, width, height
Edges = tuple[float, float, float, float]  # x0, y0, x1, y1


@dataclass(frozen=True)
class SheetMark:
    """`crop` is in fractions of the upright print, so it holds for any strip turn, order or paper, but only
    while the frame's `print_token` stays the same."""

    symbol: str = ""
    crop: Optional[Edges] = None
    # The hand of this mark; read from the frame's hash, never stored.
    seed: int = field(default=0, compare=False)

    def __bool__(self) -> bool:
        return bool(self.symbol) or self.crop is not None

    def toggled(self, symbol: str) -> "SheetMark":
        return replace(self, symbol="" if symbol == self.symbol else symbol)

    def to_dict(self) -> dict[str, Any]:
        return {"symbol": self.symbol, "crop": list(self.crop) if self.crop else None}


def mark_seed(file_hash: str) -> int:
    return zlib.crc32(unforked_hash(file_hash).encode("utf-8"))


def valid_crop(value: Any) -> Optional[Edges]:
    """*value* held inside the print, or None when it is no usable rectangle."""
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value):
        return None
    x0, y0, x1, y1 = (min(1.0, max(0.0, float(v))) for v in value)
    smallest = MIN_CROP - _CROP_ROUNDING
    return (x0, y0, x1, y1) if x1 - x0 >= smallest and y1 - y0 >= smallest else None


def _store(repo: IRepository) -> dict[str, Any]:
    saved = repo.get_global_setting(MARKS_KEY, default=None)
    return dict(saved) if isinstance(saved, Mapping) else {}


def load_marks(repo: IRepository, prints: Mapping[str, str]) -> dict[str, SheetMark]:
    """The saved mark of each frame that has one. *prints* maps a frame's hash to its `print_token`: crop lines
    saved under another token would frame another part of the picture, so they are left out."""
    store = _store(repo)
    marks = {}
    for file_hash, token in prints.items():
        entry = store.get(unforked_hash(file_hash))
        if not isinstance(entry, Mapping):
            continue
        symbol = entry.get("symbol")
        crop = valid_crop(entry.get("crop")) if entry.get("print", token) == token else None
        mark = SheetMark(symbol if symbol in SYMBOLS else "", crop, mark_seed(file_hash))
        if mark:
            marks[file_hash] = mark
    return marks


def save_marks(repo: IRepository, marks: Mapping[str, Optional[SheetMark]], prints: Mapping[str, str]) -> None:
    """Writes the given frames' marks, None to forget one; every other frame's entry stays. *prints* as in `load_marks`."""
    store = _store(repo)
    for file_hash, mark in marks.items():
        if mark:
            store[unforked_hash(file_hash)] = {**mark.to_dict(), "print": prints[file_hash]}
        else:
            store.pop(unforked_hash(file_hash), None)
    repo.save_global_setting(MARKS_KEY, store)


def turn_edges(edges: Edges, k: int) -> Edges:
    """Where fractional *edges* land once `np.rot90(tile, k)` turns the tile; -k turns them back."""
    x0, y0, x1, y1 = edges
    for _ in range(k % 4):
        x0, y0, x1, y1 = y0, 1.0 - x1, y1, 1.0 - x0
    return x0, y0, x1, y1


def _line(rng: np.random.Generator, a: tuple[float, float], b: tuple[float, float], sway: float) -> np.ndarray:
    """A hand-drawn line: a slow bow with a little tremor on it."""
    p, q = np.asarray(a, np.float64), np.asarray(b, np.float64)
    length = float(np.hypot(*(q - p)))
    t = np.linspace(0.0, 1.0, max(2, int(length / 0.3)))
    normal = np.array([-(q - p)[1], (q - p)[0]]) / max(length, 1e-6)
    phase = rng.uniform(0, 2 * math.pi, 2)
    bow = np.sin(math.pi * t) * rng.uniform(-1, 1)
    tremor = 0.3 * np.sin(t * length / 2.6 + phase[0]) + 0.15 * np.sin(t * length / 0.9 + phase[1])
    return p + (q - p) * t[:, None] + normal * (sway * (bow + tremor))[:, None]


def _strokes(rng: np.random.Generator, symbol: str, window: Rect, width: float) -> list[np.ndarray]:
    x, y, w, h = window
    jitter = 0.03 * min(w, h)

    def near(at_x: float, at_y: float) -> tuple[float, float]:
        dx, dy = rng.uniform(-jitter, jitter, 2)
        return at_x + dx, at_y + dy

    if symbol == CROSS:
        inset = 0.07 * min(w, h)
        left, right, top, bottom = x + inset, x + w - inset, y + inset, y + h - inset
        sway = min(0.7, 0.025 * min(w, h))
        return [_line(rng, near(left, top), near(right, bottom), sway), _line(rng, near(right, top), near(left, bottom), sway)]
    if symbol == CIRCLE:
        # A squarish loop about the frame, so the picture inside stays clear; the end runs past the start.
        start = rng.uniform(-2.2, -1.3)
        t = np.linspace(0.0, 1.0, max(16, int(math.pi * (w + h) / 0.3)))
        angle = start + t * 2 * math.pi * rng.uniform(1.05, 1.12)
        across, down = np.abs(np.cos(angle)) / (w / 2), np.abs(np.sin(angle)) / (h / 2)
        reach = (across**_LOOP_SQUARENESS + down**_LOOP_SQUARENESS) ** (-1 / _LOOP_SQUARENESS)
        phase = rng.uniform(0, 2 * math.pi, 2)
        reach *= _LOOP_REACH + rng.uniform(0.03, 0.06) * (t - 0.5) + 0.012 * np.sin(angle + phase[0]) + 0.01 * np.sin(3 * angle + phase[1])
        angle = angle + rng.uniform(-0.03, 0.03)
        return [np.stack([x + w / 2 + reach * np.cos(angle), y + h / 2 + reach * np.sin(angle)], axis=1)]
    # Outside the frame by half the line and the hand's sway, so the picture stays clear.
    out = 1.1 * width
    left, right, top, bottom = x - out, x + w + out, y - out, y + h + out
    jitter = 0.25 * width
    corners = [near(left, top), near(right, top), near(right, bottom), near(left, bottom)]
    end = near(left, top - rng.uniform(0.0, 0.8) * width)
    path = [*corners, end]
    return [np.concatenate([_line(rng, a, b, 0.3 * width) for a, b in zip(path, path[1:])])]


def _crop_strokes(rng: np.random.Generator, crop: Rect, width: float) -> list[np.ndarray]:
    x, y, w, h = crop
    over = rng.uniform(1.0, 2.2, 8) * width
    ends = [
        ((x - over[0], y), (x + w + over[1], y)),
        ((x + w, y - over[2]), (x + w, y + h + over[3])),
        ((x + w + over[4], y + h), (x - over[5], y + h)),
        ((x, y + h + over[6]), (x, y - over[7])),
    ]
    return [_line(rng, a, b, 0.25 * width) for a, b in ends]


def _smooth(low: float, high: float, value: np.ndarray) -> np.ndarray:
    t = np.clip((value - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _coverage(strokes: list[np.ndarray], width: float, s: float, rng: np.random.Generator) -> tuple[int, int, np.ndarray]:
    """(left, top, alpha) of the strokes, in pixels."""
    points = np.concatenate(strokes)
    pad = width
    left, top = points.min(axis=0) - pad
    right, bottom = points.max(axis=0) + pad
    x0, y0 = int(math.floor(left * s)), int(math.floor(top * s))
    x1, y1 = int(math.ceil(right * s)), int(math.ceil(bottom * s))
    size = (max(1, x1 - x0), max(1, y1 - y0))

    # The paper's tooth sits on a grid in mm, so every resolution shows the same gaps.
    cells = (max(1, math.ceil((right - left) / _GRAIN_MM)), max(1, math.ceil((bottom - top) / _GRAIN_MM)))
    tooth = rng.random((cells[1], cells[0]), dtype=np.float32)
    grain = [
        Image.fromarray(_smooth(low, high, tooth)).resize(size, Image.Resampling.BILINEAR) for low, high in ((0.02, 0.22), (0.3, 0.75))
    ]

    ss = 4 if s < 8 else 2
    layers = [Image.new("L", (size[0] * ss, size[1] * ss), 0) for _ in range(2)]
    draws = [ImageDraw.Draw(layer) for layer in layers]
    for stroke in strokes:
        along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(stroke, axis=0).T))])
        pressure = 1.0 + 0.09 * np.sin(along / 3.1 + rng.uniform(0, 6)) + 0.05 * np.sin(along / 0.8 + rng.uniform(0, 6))
        # The pencil lifts at the end of a stroke.
        pressure = pressure * np.clip(0.5 + (along[-1] - along) / (6 * width), 0.5, 1.0)
        for (mx, my), press in zip(stroke, pressure):
            cx, cy = (mx * s - x0) * ss, (my * s - y0) * ss
            for draw, share in zip(draws, (0.68, 1.0)):
                r = 0.5 * width * press * share * s * ss
                draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=255)
    core, full = (np.asarray(layer.resize(size, Image.Resampling.BOX), np.float32) / 255.0 for layer in layers)
    core_grain, edge_grain = (np.asarray(g, np.float32) for g in grain)
    alpha = _OPACITY * (core * core_grain + np.clip(full - core, 0.0, 1.0) * edge_grain)

    return x0, y0, alpha


def _mark_coverage(symbol: str, seed: int, window: tuple[float, float], crop: Optional[Rect], s: float) -> tuple[int, int, np.ndarray]:
    """One mark's strokes about the frame's corner; *crop* draws the crop lines instead of *symbol*."""
    width = min(_WIDTH_LIMITS[1], max(_WIDTH_LIMITS[0], _WIDTH_OF_FRAME * min(window)))
    if crop is not None:
        rng = np.random.default_rng([seed, len(SYMBOLS)])
        return _coverage(_crop_strokes(rng, crop, width * _CROP_WIDTH), width * _CROP_WIDTH, s, rng)
    rng = np.random.default_rng([seed, SYMBOLS.index(symbol)])
    return _coverage(_strokes(rng, symbol, (0.0, 0.0, *window), width), width, s, rng)


def pencil_rectangle(size: tuple[float, float], width: float, s: float, seed: int) -> list[tuple[int, int, np.ndarray]]:
    """(left, top, alpha) in pixels of each crop line about a rectangle of *size*. One patch per line, not one
    over the whole rectangle, because the screen redraws it on every drag step."""
    rng = np.random.default_rng([seed, len(SYMBOLS)])
    return [_coverage([stroke], width, s, rng) for stroke in _crop_strokes(rng, (0.0, 0.0, *size), width)]


# The preview repaints the whole sheet for each tile and drag step; an export draws each mark once.
_preview_coverage = lru_cache(maxsize=256)(_mark_coverage)


def draw_mark(canvas: np.ndarray, mark: SheetMark, window: Rect, crop: Optional[Rect], s: float, draft: bool = False) -> None:
    """Draws *mark* over the frame at *window*; *crop* is its crop on the paper."""
    x, y, w, h = window
    coverage = _preview_coverage if draft else _mark_coverage
    size = (round(w, 3), round(h, 3))
    layers = []
    if crop is not None:
        inside = (round(crop[0] - x, 3), round(crop[1] - y, 3), round(crop[2], 3), round(crop[3], 3))
        layers.append((coverage("", mark.seed, size, inside, s), PENCIL_RED))
    if mark.symbol in SYMBOL_RGB:
        layers.append((coverage(mark.symbol, mark.seed, size, None, s), SYMBOL_RGB[mark.symbol]))
    for (left, top, alpha), color in layers:
        x0, y0 = px(x, s) + left, px(y, s) + top
        cx0, cy0, cx1, cy1 = clip_box(x0, y0, x0 + alpha.shape[1], y0 + alpha.shape[0], canvas.shape[1], canvas.shape[0])
        if cx1 > cx0 and cy1 > cy0:
            blend(canvas[cy0:cy1, cx0:cx1], alpha[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0], color)
