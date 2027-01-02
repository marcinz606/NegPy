"""Magnum-style grease-pencil (Chinagraph) markings for contact sheets."""

import functools
import math
import os
import random
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from negpy.services.export.contact_sheet_layout import SheetPlan
from negpy.services.film_edge.paint import RGB, EDGE_CAP_EM, Palette, blend, edge_font

GREASE_COLORS: dict[str, RGB] = {
    "red": (218, 48, 40),
    "yellow": (238, 198, 42),
    "white": (244, 242, 236),
    "blue": (52, 132, 214),
    "black": (24, 24, 26),
}

MARK_KINDS: tuple[str, ...] = ("circle", "crop", "cross", "check", "star", "freehand")
DEFAULT_CROP_RECT: tuple[float, float, float, float] = (0.12, 0.12, 0.88, 0.88)


@dataclass(frozen=True)
class FrameMark:
    """Single grease-pencil mark attached to a frame in normalized [0, 1] coordinates."""

    kind: str
    color: str = "red"
    rect: Optional[tuple[float, float, float, float]] = None
    strokes: tuple[tuple[tuple[float, float], ...], ...] = ()
    offset: tuple[float, float] = (0.0, 0.0)


@dataclass(frozen=True)
class FrameAnnotation:
    """All grease-pencil marks and optional darkroom print note for one frame."""

    marks: tuple[FrameMark, ...] = ()
    note: str = ""
    note_color: str = "red"
    note_offset: tuple[float, float] = (0.0, 0.0)

    def is_empty(self) -> bool:
        """Return True when the frame has neither marks nor a note."""
        return not self.marks and not self.note.strip()


@dataclass(frozen=True)
class PaperMark:
    """Grease-pencil mark or note placed on the blank paper area in normalized [0, 1] sheet coordinates."""

    page: int = 0
    kind: str = "note"
    color: str = "red"
    pos: tuple[float, float] = (0.5, 0.5)
    strokes: tuple[tuple[tuple[float, float], ...], ...] = ()
    note: str = ""


def mark_norm_bounds(mark: FrameMark) -> tuple[float, float, float, float]:
    """Return normalized `(x0, y0, x1, y1)` bounding box of `mark` including its offset."""
    ox, oy = mark.offset
    if mark.kind == "circle":
        return (0.03 + ox, 0.03 + oy, 0.97 + ox, 0.97 + oy)
    if mark.kind == "crop":
        rx0, ry0, rx1, ry1 = mark.rect or DEFAULT_CROP_RECT
        return (min(rx0, rx1) + ox, min(ry0, ry1) + oy, max(rx0, rx1) + ox, max(ry0, ry1) + oy)
    if mark.kind == "cross":
        return (0.12 + ox, 0.12 + oy, 0.88 + ox, 0.88 + oy)
    if mark.kind == "check":
        return (0.18 + ox, 0.20 + oy, 0.84 + ox, 0.78 + oy)
    if mark.kind == "star":
        return (0.62 + ox, 0.04 + oy, 0.98 + ox, 0.40 + oy)
    if mark.kind == "freehand" and mark.strokes:
        xs = [p[0] for s in mark.strokes for p in s]
        ys = [p[1] for s in mark.strokes for p in s]
        if xs and ys:
            pad = 0.04
            return (min(xs) - pad + ox, min(ys) - pad + oy, max(xs) + pad + ox, max(ys) + pad + oy)
    return (0.1 + ox, 0.1 + oy, 0.9 + ox, 0.9 + oy)


def note_norm_bounds(ann: FrameAnnotation) -> tuple[float, float, float, float]:
    """Return approximate normalized `(x0, y0, x1, y1)` bounding box for `ann.note`."""
    ox, oy = ann.note_offset
    half_w = min(0.46, max(0.14, len(ann.note.strip()) * 0.038))
    return (0.5 - half_w + ox, 0.78 + oy, 0.5 + half_w + ox, 0.97 + oy)


def hit_test_annotation(ann: Optional[FrameAnnotation], nx: float, ny: float) -> Optional[str]:
    """Return the hit target token (`'note'` or `'mark:<i>'`), checking smaller/topmost items first."""
    if ann is None or ann.is_empty():
        return None
    candidates: list[tuple[float, str]] = []
    if ann.note.strip():
        x0, y0, x1, y1 = note_norm_bounds(ann)
        if x0 - 0.03 <= nx <= x1 + 0.03 and y0 - 0.03 <= ny <= y1 + 0.03:
            area = max(0.001, (x1 - x0) * (y1 - y0))
            candidates.append((area * 0.9, "note"))
    for idx, mark in enumerate(ann.marks):
        x0, y0, x1, y1 = mark_norm_bounds(mark)
        pad = 0.04
        if x0 - pad <= nx <= x1 + pad and y0 - pad <= ny <= y1 + pad:
            area = max(0.001, (x1 - x0) * (y1 - y0))
            # Slightly prefer marks later in the list on ties.
            candidates.append((area - idx * 1e-4, f"mark:{idx}"))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def target_norm_bounds(ann: Optional[FrameAnnotation], target: Optional[str]) -> Optional[tuple[float, float, float, float]]:
    """Return normalized bounding box for a hit target token from `hit_test_annotation`."""
    if ann is None or target is None:
        return None
    if target == "note" and ann.note.strip():
        return note_norm_bounds(ann)
    if target.startswith("mark:"):
        try:
            idx = int(target.split(":", 1)[1])
        except ValueError:
            return None
        if 0 <= idx < len(ann.marks):
            return mark_norm_bounds(ann.marks[idx])
    return None


def grease_rgb(color: str) -> RGB:
    """Return the RGB tuple for a grease-pencil color name, defaulting to red."""
    return GREASE_COLORS.get(color, GREASE_COLORS["red"])


def _seed_for(slot: int, mark_index: int, kind: str) -> int:
    acc = (slot + 1) * 10007 + (mark_index + 1) * 997
    for ch in kind:
        acc = (acc * 31 + ord(ch)) & 0xFFFFFFFF
    return acc


def _subdivide_wobble(
    pts: Sequence[tuple[float, float]],
    step_px: float,
    wobble_px: float,
    rng: random.Random,
) -> list[tuple[float, float]]:
    """Subdivide a polyline and add subtle low-frequency hand-drawn drift."""
    if len(pts) < 2:
        return list(pts)
    out: list[tuple[float, float]] = []
    phase = rng.uniform(0.0, math.tau)
    freq = rng.uniform(0.03, 0.06)
    dist_acc = 0.0
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        dx, dy = x1 - x0, y1 - y0
        seg_len = math.hypot(dx, dy)
        if seg_len < 1e-3:
            continue
        nx, ny = -dy / seg_len, dx / seg_len
        steps = max(1, int(math.ceil(seg_len / max(3.0, step_px))))
        for j in range(steps):
            t = j / steps
            px_x = x0 + dx * t
            px_y = y0 + dy * t
            d = dist_acc + seg_len * t
            # Subtle confident drift instead of heavy wobble.
            offset = math.sin(d * freq + phase) * wobble_px + rng.uniform(-0.12, 0.12) * wobble_px
            out.append((px_x + nx * offset, px_y + ny * offset))
        dist_acc += seg_len
    out.append(pts[-1])
    return out


def _draw_grease_polyline(
    canvas: np.ndarray,
    pts: Sequence[tuple[float, float]],
    stroke_w: float,
    color: RGB,
    rng: random.Random,
    *,
    wobble_factor: float = 0.03,
    subdivide: bool = True,
) -> None:
    """Paint a smooth, organic Chinagraph wax-pencil stroke with hand-drawn pressure."""
    if len(pts) < 2:
        return
    h_img, w_img = canvas.shape[:2]
    wobble_px = max(0.1, stroke_w * wobble_factor)
    dense = _subdivide_wobble(pts, max(3.0, stroke_w * 0.9), wobble_px, rng) if subdivide else list(pts)
    if len(dense) < 2:
        return

    xs = [p[0] for p in dense]
    ys = [p[1] for p in dense]
    pad = int(math.ceil(stroke_w * 1.9 + wobble_px + 3))
    x0 = max(0, int(math.floor(min(xs))) - pad)
    y0 = max(0, int(math.floor(min(ys))) - pad)
    x1 = min(w_img, int(math.ceil(max(xs))) + pad)
    y1 = min(h_img, int(math.ceil(max(ys))) + pad)
    bw, bh = x1 - x0, y1 - y0
    if bw <= 0 or bh <= 0:
        return

    layer = Image.new("L", (bw, bh), 0)
    draw = ImageDraw.Draw(layer)
    local_pts = [(p[0] - x0, p[1] - y0) for p in dense]

    # Hand-drawn pressure: light start, fuller pressure through the middle, lifting at the end.
    n = len(local_pts)
    for i in range(n - 1):
        t = i / max(1, n - 1)
        arch = math.sin(math.pi * min(1.0, max(0.0, t))) ** 0.75
        pressure = 0.55 + 0.55 * arch
        seg_w = max(1, int(round(stroke_w * pressure)))
        opacity = int(round(min(244, max(175, 178 + 64 * arch))))
        p0 = local_pts[i]
        p1 = local_pts[i + 1]
        draw.line((p0, p1), fill=opacity, width=seg_w)
        r = max(0.5, seg_w * 0.48)
        draw.ellipse((p0[0] - r, p0[1] - r, p0[0] + r, p0[1] + r), fill=opacity)
    last = local_pts[-1]
    end_r = max(0.5, stroke_w * 0.28)
    draw.ellipse((last[0] - end_r, last[1] - end_r, last[0] + end_r, last[1] + end_r), fill=180)

    alpha = np.asarray(layer, dtype=np.float32) / 255.0
    # Deterministic wax grain: subtle Chinagraph paper texture without jagged edges.
    grain_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    grain = grain_rng.uniform(0.76, 1.0, size=alpha.shape).astype(np.float32)
    alpha = np.clip(alpha * grain, 0.0, 0.94)
    blend(canvas[y0:y1, x0:x1], alpha, color)


def _paint_circle(canvas: np.ndarray, box: tuple[float, float, float, float], stroke_w: float, color: RGB, rng: random.Random) -> None:
    x, y, w, h = box
    cx, cy = x + w * 0.5, y + h * 0.5
    rx, ry = w * 0.47, h * 0.47
    tilt = rng.uniform(-0.04, 0.04)
    cos_t, sin_t = math.cos(tilt), math.sin(tilt)
    start_angle = rng.uniform(0.0, math.tau)
    # Hand-drawn loop: sometimes slightly open, sometimes slightly overlapping.
    sweep = math.tau + rng.uniform(-0.22, 0.24)
    end_drift = rng.uniform(-0.04, 0.05)
    steps = 64
    pts: list[tuple[float, float]] = []
    for i in range(steps + 1):
        frac = i / steps
        t = start_angle + sweep * frac
        breathe = 1.0 + 0.015 * math.sin(2.0 * t + 0.7) + 0.008 * math.cos(3.0 * t) + end_drift * (frac**2)
        ex = rx * breathe * math.cos(t)
        ey = ry * breathe * math.sin(t)
        px_x = cx + ex * cos_t - ey * sin_t
        px_y = cy + ex * sin_t + ey * cos_t
        pts.append((px_x, px_y))
    _draw_grease_polyline(canvas, pts, stroke_w, color, rng, wobble_factor=0.025)


def _paint_crop(
    canvas: np.ndarray,
    box: tuple[float, float, float, float],
    rect: tuple[float, float, float, float],
    stroke_w: float,
    color: RGB,
    rng: random.Random,
) -> None:
    x, y, w, h = box
    rx0, ry0, rx1, ry1 = rect
    left = x + min(rx0, rx1) * w
    right = x + max(rx0, rx1) * w
    top = y + min(ry0, ry1) * h
    bottom = y + max(ry0, ry1) * h
    cw = max(4.0, right - left)
    ch = max(4.0, bottom - top)
    arm = min(cw, ch) * 0.28
    over = stroke_w * 0.35

    # Four crisp L-shaped enlarger crop brackets with minimal overshoot.
    brackets = (
        ((left - over, top + arm), (left, top), (left + arm, top - over * 0.2)),
        ((right - arm, top), (right, top), (right + over * 0.2, top + arm)),
        ((right + over, bottom - arm), (right, bottom), (right - arm, bottom + over * 0.2)),
        ((left + arm, bottom), (left, bottom), (left - over * 0.2, bottom - arm)),
    )
    for b in brackets:
        _draw_grease_polyline(canvas, b, stroke_w, color, rng, wobble_factor=0.02)

    # Subtle framing lines connecting the brackets.
    edges = (
        ((left + arm * 1.1, top), (right - arm * 1.1, top)),
        ((right, top + arm * 1.1), (right, bottom - arm * 1.1)),
        ((right - arm * 1.1, bottom), (left + arm * 1.1, bottom)),
        ((left, bottom - arm * 1.1), (left, top + arm * 1.1)),
    )
    for e in edges:
        if math.hypot(e[1][0] - e[0][0], e[1][1] - e[0][1]) > stroke_w * 2:
            _draw_grease_polyline(canvas, e, max(1.0, stroke_w * 0.55), color, rng, wobble_factor=0.02)


def _paint_cross(canvas: np.ndarray, box: tuple[float, float, float, float], stroke_w: float, color: RGB, rng: random.Random) -> None:
    x, y, w, h = box
    pad_x, pad_y = w * 0.12, h * 0.12
    s1 = ((x + pad_x, y + pad_y), (x + w - pad_x, y + h - pad_y))
    s2 = ((x + w - pad_x, y + pad_y), (x + pad_x, y + h - pad_y))
    _draw_grease_polyline(canvas, s1, stroke_w, color, rng, wobble_factor=0.035)
    _draw_grease_polyline(canvas, s2, stroke_w, color, rng, wobble_factor=0.035)


def _paint_check(canvas: np.ndarray, box: tuple[float, float, float, float], stroke_w: float, color: RGB, rng: random.Random) -> None:
    x, y, w, h = box
    pts = (
        (x + w * 0.18, y + h * 0.54),
        (x + w * 0.42, y + h * 0.78),
        (x + w * 0.84, y + h * 0.20),
    )
    _draw_grease_polyline(canvas, pts, stroke_w * 1.1, color, rng, wobble_factor=0.03)


def _paint_star(canvas: np.ndarray, box: tuple[float, float, float, float], stroke_w: float, color: RGB, rng: random.Random) -> None:
    x, y, w, h = box
    cx, cy = x + w * 0.80, y + h * 0.22
    radius = min(w, h) * 0.18
    # Classic 5-point continuous hand-drawn star order: 0 -> 2 -> 4 -> 1 -> 3 -> 0.
    order = (0, 2, 4, 1, 3, 0)
    pts: list[tuple[float, float]] = []
    for step_i, idx in enumerate(order):
        angle = -math.pi / 2 + idx * (math.tau / 5) + rng.uniform(-0.03, 0.03)
        r = radius * (1.0 + (rng.uniform(-0.06, 0.06) if step_i == len(order) - 1 else rng.uniform(-0.03, 0.03)))
        pts.append((cx + r * math.cos(angle), cy + r * math.sin(angle)))
    _draw_grease_polyline(canvas, pts, max(1.0, stroke_w * 0.85), color, rng, wobble_factor=0.025)


def _paint_freehand(
    canvas: np.ndarray,
    box: tuple[float, float, float, float],
    strokes: Sequence[Sequence[tuple[float, float]]],
    stroke_w: float,
    color: RGB,
    rng: random.Random,
) -> None:
    x, y, w, h = box
    for stroke in strokes:
        if len(stroke) < 2:
            continue
        pts = [(x + nx * w, y + ny * h) for nx, ny in stroke]
        _draw_grease_polyline(canvas, pts, stroke_w, color, rng, wobble_factor=0.02, subdivide=False)


_HANDWRITTEN_FONT_CANDIDATES: tuple[str, ...] = (
    r"C:\Windows\Fonts\segoeprb.ttf",
    r"C:\Windows\Fonts\segoepr.ttf",
    r"C:\Windows\Fonts\Inkfree.ttf",
    r"C:\Windows\Fonts\segoescb.ttf",
    "/System/Library/Fonts/MarkerFelt.ttc",
    "/System/Library/Fonts/Noteworthy.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf",
)


@functools.lru_cache(maxsize=32)
def _note_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in _HANDWRITTEN_FONT_CANDIDATES:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return edge_font(size)


def _paint_note(
    canvas: np.ndarray,
    box: tuple[float, float, float, float],
    note: str,
    color: RGB,
    s: float,
    seed: int = 0,
    offset: tuple[float, float] = (0.0, 0.0),
) -> None:
    text = note.strip()
    if not text:
        return
    x, y, w, h = box
    ox, oy = offset
    h_img, w_img = canvas.shape[:2]
    font_size = max(10, int(round(min(w, h) * 0.14 / EDGE_CAP_EM)))
    font = _note_font(font_size)
    probe = Image.new("L", (1, 1), 0)
    probe_draw = ImageDraw.Draw(probe)
    tw = probe_draw.textlength(text, font=font)
    stroke_w = max(0, int(round(font_size * 0.03)))
    pad_x = max(4, int(round(font_size * 0.4)))
    pad_y = max(2, int(round(font_size * 0.25)))
    bw = int(math.ceil(tw)) + 2 * pad_x + 2 * stroke_w
    bh = int(math.ceil(font_size * 1.45)) + 2 * pad_y

    tx = int(round(x + max(2.0, (w - bw) * 0.5) + ox * w))
    ty = int(round(y + h - bh - max(2.0, s * 0.8) + oy * h))
    bx0, by0 = max(0, tx), max(0, ty)
    bx1, by1 = min(w_img, tx + bw), min(h_img, ty + bh)
    rw, rh = bx1 - bx0, by1 - by0
    if rw <= 0 or rh <= 0:
        return

    # Paint Chinagraph note directly on the frame (no dark backing box).
    layer = Image.new("L", (rw, rh), 0)
    draw = ImageDraw.Draw(layer)
    draw.text(
        (pad_x + (tx - bx0), pad_y + (ty - by0)),
        text,
        font=font,
        fill=242,
        stroke_width=stroke_w,
        stroke_fill=242,
    )
    alpha = np.asarray(layer, dtype=np.float32) / 255.0
    # Match the same deterministic Chinagraph wax grain used on drawn marks.
    grain_rng = np.random.default_rng(seed & 0x7FFFFFFF)
    grain = grain_rng.uniform(0.74, 1.0, size=alpha.shape).astype(np.float32)
    alpha = np.clip(alpha * grain, 0.0, 0.94)
    blend(canvas[by0:by1, bx0:bx1], alpha, color)


def paint_frame_annotation(
    canvas: np.ndarray,
    box: tuple[float, float, float, float],
    ann: Optional[FrameAnnotation],
    slot: int = 0,
    s: float = 4.0,
) -> None:
    """Render a single frame's grease-pencil marks and note into `box` on `canvas`."""
    if ann is None or ann.is_empty():
        return
    bx, by, w_px, h_px = box
    stroke_w = max(1.6, min(w_px, h_px) * 0.038)
    for mark_idx, mark in enumerate(ann.marks):
        rng = random.Random(_seed_for(slot, mark_idx, mark.kind))
        rgb = grease_rgb(mark.color)
        ox, oy = mark.offset
        mark_box = (bx + ox * w_px, by + oy * h_px, w_px, h_px)
        if mark.kind == "circle":
            _paint_circle(canvas, mark_box, stroke_w, rgb, rng)
        elif mark.kind == "crop":
            _paint_crop(canvas, mark_box, mark.rect or DEFAULT_CROP_RECT, stroke_w, rgb, rng)
        elif mark.kind == "cross":
            _paint_cross(canvas, mark_box, stroke_w, rgb, rng)
        elif mark.kind == "check":
            _paint_check(canvas, mark_box, stroke_w, rgb, rng)
        elif mark.kind == "star":
            _paint_star(canvas, mark_box, stroke_w, rgb, rng)
        elif mark.kind == "freehand":
            _paint_freehand(canvas, mark_box, mark.strokes, stroke_w, rgb, rng)
    if ann.note.strip():
        _paint_note(canvas, box, ann.note, grease_rgb(ann.note_color), s, seed=_seed_for(slot, 99, "note"), offset=ann.note_offset)


def frame_boxes_for_page(plan: SheetPlan, page: int, s: float) -> list[tuple[int, tuple[float, float, float, float]]]:
    """Return `(slot, (x_px, y_px, w_px, h_px))` for every frame drawn on `page`."""
    if not plan.pages or not 0 <= page < len(plan.pages):
        return []
    page_plan = plan.pages[page]
    boxes: list[tuple[int, tuple[float, float, float, float]]] = []
    if page_plan.rows:
        for row in page_plan.rows:
            for frame in row.frames:
                boxes.append((frame.slot, (frame.x * s, frame.y * s, frame.width * s, frame.height * s)))
        return boxes
    geo = plan.geometry
    for strip in page_plan.strips:
        top_px = (strip.y + geo.image_top) * s
        h_px = geo.frame_across * s
        w_px = geo.frame_along * s
        for slot in range(strip.first, strip.first + strip.count):
            left_mm = strip.x + geo.frame_center(slot) - strip.roll_start - geo.frame_along / 2
            boxes.append((slot, (left_mm * s, top_px, w_px, h_px)))
    return boxes


def paint_sheet_annotations(
    canvas: np.ndarray,
    plan: SheetPlan,
    page: int,
    s: float,
    annotations: Sequence[Optional[FrameAnnotation]],
    _pal: Optional[Palette] = None,
) -> None:
    """Render Magnum-style grease-pencil markings and print notes onto `canvas`."""
    for slot, box in frame_boxes_for_page(plan, page, s):
        if slot >= len(annotations):
            continue
        paint_frame_annotation(canvas, box, annotations[slot], slot=slot, s=s)


def paper_mark_norm_bounds(mark: PaperMark) -> tuple[float, float, float, float]:
    """Return normalized `(x0, y0, x1, y1)` sheet bounds for a `PaperMark`."""
    if mark.kind == "freehand" and mark.strokes:
        xs = [p[0] for s in mark.strokes for p in s]
        ys = [p[1] for s in mark.strokes for p in s]
        if xs and ys:
            return (min(xs) - 0.02, min(ys) - 0.02, max(xs) + 0.02, max(ys) + 0.02)
    px, py = mark.pos
    if mark.kind == "note":
        hw = min(0.25, max(0.06, len(mark.note.strip()) * 0.014))
        hh = 0.032
        return (px - hw, py - hh, px + hw, py + hh)
    return (px - 0.06, py - 0.04, px + 0.06, py + 0.04)


def hit_test_paper_marks(paper_marks: Sequence[PaperMark], page: int, nx: float, ny: float) -> Optional[int]:
    """Return index into `paper_marks` for the topmost mark on `page` at normalized `(nx, ny)`."""
    for idx in range(len(paper_marks) - 1, -1, -1):
        pm = paper_marks[idx]
        if pm.page != page:
            continue
        x0, y0, x1, y1 = paper_mark_norm_bounds(pm)
        if x0 - 0.015 <= nx <= x1 + 0.015 and y0 - 0.015 <= ny <= y1 + 0.015:
            return idx
    return None


def paint_paper_marks(
    canvas: np.ndarray,
    page: int,
    s: float,
    paper_marks: Sequence[PaperMark],
    *,
    white_paper: bool = False,
) -> None:
    """Render grease-pencil notes and marks placed on the blank paper area."""
    h_img, w_img = canvas.shape[:2]
    if h_img <= 0 or w_img <= 0:
        return
    stroke_w = max(1.6, 1.15 * s)
    stamp_w, stamp_h = 26.0 * s, 18.0 * s
    for idx, pm in enumerate(paper_marks):
        if pm.page != page:
            continue
        effective_color = "black" if (white_paper and pm.color == "white") else pm.color
        rgb = grease_rgb(effective_color)
        rng = random.Random(_seed_for(9000 + page * 100, idx, pm.kind))
        if pm.kind == "freehand":
            _paint_freehand(canvas, (0.0, 0.0, float(w_img), float(h_img)), pm.strokes, stroke_w, rgb, rng)
            continue
        if pm.kind == "note":
            text = pm.note.strip()
            if not text:
                continue
            font_size = max(10, int(round(3.6 * s / EDGE_CAP_EM)))
            font = _note_font(font_size)
            probe = Image.new("L", (1, 1), 0)
            tw = ImageDraw.Draw(probe).textlength(text, font=font)
            sw = max(0, int(round(font_size * 0.03)))
            pad_x = max(4, int(round(font_size * 0.35)))
            pad_y = max(2, int(round(font_size * 0.2)))
            bw = int(math.ceil(tw)) + 2 * pad_x + 2 * sw
            bh = int(math.ceil(font_size * 1.45)) + 2 * pad_y
            tx = int(round(pm.pos[0] * w_img - bw * 0.5))
            ty = int(round(pm.pos[1] * h_img - bh * 0.5))
            bx0, by0 = max(0, tx), max(0, ty)
            bx1, by1 = min(w_img, tx + bw), min(h_img, ty + bh)
            rw, rh = bx1 - bx0, by1 - by0
            if rw <= 0 or rh <= 0:
                continue
            layer = Image.new("L", (rw, rh), 0)
            ImageDraw.Draw(layer).text(
                (pad_x + (tx - bx0), pad_y + (ty - by0)),
                text,
                font=font,
                fill=242,
                stroke_width=sw,
                stroke_fill=242,
            )
            alpha = np.asarray(layer, dtype=np.float32) / 255.0
            grain_rng = np.random.default_rng(_seed_for(9000 + page, idx, "pnote") & 0x7FFFFFFF)
            grain = grain_rng.uniform(0.74, 1.0, size=alpha.shape).astype(np.float32)
            blend(canvas[by0:by1, bx0:bx1], np.clip(alpha * grain, 0.0, 0.94), rgb)
            continue
        box = (pm.pos[0] * w_img - stamp_w * 0.5, pm.pos[1] * h_img - stamp_h * 0.5, stamp_w, stamp_h)
        if pm.kind == "circle":
            _paint_circle(canvas, box, stroke_w, rgb, rng)
        elif pm.kind == "crop":
            _paint_crop(canvas, box, DEFAULT_CROP_RECT, stroke_w, rgb, rng)
        elif pm.kind == "cross":
            _paint_cross(canvas, box, stroke_w, rgb, rng)
        elif pm.kind == "check":
            _paint_check(canvas, box, stroke_w, rgb, rng)
        elif pm.kind == "star":
            _paint_star(canvas, box, stroke_w, rgb, rng)
