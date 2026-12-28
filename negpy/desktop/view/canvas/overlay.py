from negpy.kernel.system.i18n import tr
import logging
import math
import os
import sys
import time
from dataclasses import replace
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Tuple

import negpy_core
import numpy as np
import qtawesome as qta
from PyQt6.QtCore import QEvent, QLineF, QPointF, QRectF, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QCursor,
    QFont,
    QImage,
    QKeySequence,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPainterPathStroker,
    QPen,
    QPixmap,
    QPolygonF,
    QShortcut,
    QTransform,
)
from PyQt6.QtWidgets import QApplication, QWidget

from negpy.desktop.auto_sliders import shown_values
from negpy.desktop.converters import ImageConverter
from negpy.desktop.session import RETOUCH_TOOLS, UNCROPPED_PREVIEW_TOOLS, AppState, ToolMode
from negpy.desktop.view.canvas.film_view import FilmView, NormRect
from negpy.desktop.view.canvas.crop_guides import CropGuide, guide_shapes
from negpy.desktop.view.canvas.printing_notes import notes_outline, notes_sheet, paint_card, paint_map
from negpy.desktop.view.styles.color_vision import palette_for
from negpy.desktop.view.styles.templates import is_text_input_focused, with_alpha
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.stats import PIN_COLORS
from negpy.domain.types import LUMA_B, LUMA_G, LUMA_R
from negpy.features.exposure.analysis import (
    RING_GRID,
    STRIP_DENSITIES,
    STRIP_GRADES,
    STRIP_GRID,
    clip_masks,
    encoded_of_zone,
    loupe_acutance,
    paper_grid,
    paper_limits,
    paper_grid_cells,
    proof_grid,
    ring_cc,
    ring_nearest_cell,
    rotate_grid,
    rotated_cell,
    strip_cell_at,
    strip_nearest_cell,
    zone_anchors,
    zone_field,
    zone_grid,
    zone_region_labels,
    zone_shares,
)
from negpy.features.exposure.bw_filter import printed_exposure, printed_local
from negpy.features.exposure.densitometer import zone_roman
from negpy.features.exposure.papers import profiles_for_mode
from negpy.features.geometry.logic import (
    compute_geometry_crop_rect,
    flip_pixel_rect,
    resize_crop_on_photo,
    rotation_drag_angle,
    slide_crop_on_photo,
    smooth_polyline,
    straighten_delta_degrees,
    translate_normalized_rect,
    turn_pixel_rect,
)
from negpy.features.exposure.logic import tone_key_weight_np
from negpy.features.exposure.placement import key_edges
from negpy.features.local.logic import limited_indices, min_points, outline_points, overlapping_masks, rasterise
from negpy.features.local.models import MaskShape
from negpy.features.process.path import RenderPath, render_path
from negpy.features.retouch.models import HEAL_SIZE_REF
from negpy.features.retouch.logic import trace_scratch
from negpy.infrastructure.gpu.resources import GPUTexture
from negpy.services.view.coordinate_mapping import CoordinateMapping
from negpy.services.view.printing_notes import mask_notes, recipe_lines

logger = logging.getLogger(__name__)

_LASSO_SNAP_PX = 12.0
_CROP_HANDLE_PX = 10.0
_EDGE_HANDLE_LENGTH_PX = 14.0
_EDGE_HANDLE_THICKNESS_PX = 4.0
_AUTO_PAN_EDGE_ZONE_FRACTION = 0.02
_AUTO_PAN_INTERVAL_MS = 16
_LATE_PAINT_MS = 100
_KEEP_READY_MS = 400
_AUTO_PAN_MAX_SPEED_PX_S = 1200.0
_AUTO_PAN_SPEED_MULTIPLIER = 4.0
_AUTO_PAN_MAX_TICK_S = 0.05
_CROP_MIN_SCREEN_PX = 24.0
# Drag distance required before an outside-the-rect press starts redrawing an
# existing crop (stray-click guard).
_CROP_REDRAW_SLOP_PX = 16.0
_ROT_HANDLE_RADIUS_PX = 11.0  # hit + draw radius of the edge rotation handles
_ROT_HANDLE_OFFSET_PX = 24.0  # gap between crop edge and handle center (outside the box)
_ROT_FINE_SENSITIVITY = 0.2  # Shift-drag sensitivity, like the crop-move fine drag
_ROTATION_GRID_DIVISIONS = 10
_GRID_ALPHA = 70
_MASK_RASTER_MAX = 384  # px cap for feathered overlay rasters

# The shape that each tool draws, and the tools that permit mask edits.
_SHAPE_FOR_TOOL = {
    ToolMode.LOCAL_DRAW: MaskShape.POLYGON,
    ToolMode.LOCAL_OVAL: MaskShape.OVAL,
    ToolMode.LOCAL_GRADIENT: MaskShape.GRADIENT,
}
_LOCAL_TOOLS = (ToolMode.NONE, *_SHAPE_FOR_TOOL)

_IR_CORRECTED_ALPHA = 55  # dim wash over repaired regions
_ICE_ALPHA = 200  # where ICE changed the photo most
_CLIP_WASH_ALPHA = 200  # clipped pixels must read as marks over any print
_RETOUCH_PIN_SIZE_PX = 16.0
_RETOUCH_PIN_HIT_PX = 9.5
_RETOUCH_HIT_SLOP_PX = 4.0


def _build_retouch_nib_paths() -> Tuple[QPainterPath, QPainterPath, QPainterPath]:
    """Standalone darkroom spotting nib (16 px nominal) and its single/twin ferrule bands."""
    nib = QPainterPath()
    nib.moveTo(-7.5, 0.0)
    nib.quadTo(-2.5, -3.4, 2.0, -2.6)
    nib.lineTo(8.0, -2.2)
    nib.arcTo(QRectF(5.8, -2.2, 4.4, 4.4), 90.0, -180.0)
    nib.lineTo(2.0, 2.6)
    nib.quadTo(-2.5, 3.4, -7.5, 0.0)
    nib.closeSubpath()

    single = QPainterPath()
    single.addRect(QRectF(1.8, -3.0, 2.2, 6.0))

    twin = QPainterPath()
    twin.addRect(QRectF(1.5, -3.0, 1.7, 6.0))
    twin.addRect(QRectF(4.2, -3.0, 1.3, 6.0))
    return nib, nib.intersected(single), nib.intersected(twin)


_RETOUCH_NIB_PATH, _RETOUCH_FERRULE_PATH, _RETOUCH_CLONE_FERRULE_PATH = _build_retouch_nib_paths()


def _polyline_midpoint(pts: List[QPointF]) -> QPointF:
    """Arc-length midpoint of `pts`, where a stroke's pin sits."""
    if len(pts) == 1:
        return pts[0]
    seg_lens = [math.hypot(b.x() - a.x(), b.y() - a.y()) for a, b in zip(pts, pts[1:])]
    half = 0.5 * sum(seg_lens)
    if half <= 1e-6:
        return pts[0]
    acc = 0.0
    for a, b, seg in zip(pts, pts[1:], seg_lens):
        if acc + seg >= half and seg > 1e-6:
            t = (half - acc) / seg
            return QPointF(a.x() + (b.x() - a.x()) * t, a.y() + (b.y() - a.y()) * t)
        acc += seg
    return pts[-1]


def _tint_qimage(layers: List[Tuple[np.ndarray, QColor]], alpha: int) -> QImage:
    """Premultiplied wash: each boolean mask in its color, later layers over earlier ones."""
    gh, gw = layers[0][0].shape[:2]
    buf = np.zeros((gh, gw, 4), dtype=np.uint8)
    a = alpha / 255.0
    for mask, color in layers:
        buf[mask] = (int(color.red() * a), int(color.green() * a), int(color.blue() * a), alpha)
    return QImage(buf.data, gw, gh, gw * 4, QImage.Format.Format_RGBA8888_Premultiplied).copy()


_ZONE_LINE_ALPHA = 150
_ZONE_LINE_SHADOW_ALPHA = 110  # dark underlay so the white edges hold over blown highlights
_ZONE_LABEL_MIN_PX = 16.0  # below this cell size the numerals collide into noise
_ZONE_TINT_ALPHA = 153  # False Color lets the photo show through
_ZONE_CLIP_ALPHA = 230  # paper black / paper white read as flat paper
_ZONE_SPOT_DIM_ALPHA = 190
_ZONE_LABEL_MIN_INSET_PX = 8.0  # a numeral needs this much of its region around it on screen
_ZONE_OUTLINE_MIN_AREA = 20.0  # field px; smaller specks are noise, not regions


def zone_colors(style: str, color_vision: str) -> List[Tuple[QColor, int]]:
    """(color, alpha) per zone 0..10 for a Zone Overlay look; the canvas and its legend share it."""
    palette = palette_for(color_vision)
    if style in ("grid", "zone_map"):
        shadow, highlight = palette.pair
        grays = [QColor.fromRgbF(encoded_of_zone(z), encoded_of_zone(z), encoded_of_zone(z)) for z in range(1, 10)]
        return [(QColor(shadow), 255), *((g, 255) for g in grays), (QColor(highlight), 255)]
    return [
        (QColor(THEME.mark_shadow), _ZONE_CLIP_ALPHA),
        *((QColor(c), _ZONE_TINT_ALPHA) for c in palette.zone_ramp),
        (QColor(THEME.mark_photo), _ZONE_CLIP_ALPHA),
    ]


# A paper grid label beside the one in force, which is full white and bold.
_LABEL_DIM = with_alpha(THEME.mark_photo, 200)
_STRIP_LABEL_MIN_PX = 34.0  # below this patch size the two axis labels overlap
_STRIP_LABEL_INSET_PX = 6.0

_NOTES_CARD_INSET_PX = 12.0
_NOTES_CARD_TOP_PX = 40.0  # clears the HUD's top-left filename pill

_PIN_RADIUS_PX = 7.0  # zone-placement pin ring
_PIN_GRAB_PX = 16.0  # grab radius, wider than the drawn ring
_SPLIT_GRAB_PX = 12.0  # before/after divider grab half-width
_SPLIT_HANDLE_PX = 11.0  # drawn knob radius

_PROBE_OFFSET_PX = 18.0  # chip corner from the pointer
_PROBE_TOOLS = (ToolMode.NONE, ToolMode.WB_PICK, ToolMode.ZONE_PLACE)

_LOUPE_RADIUS_PX = 200.0
# Device px per canvas px while the export render is not there yet. 2x always out-magnifies
# the canvas below 200% zoom.
_LOUPE_PREVIEW_MAG = 2.0
_LOUPE_BADGE_H = 22.0


_BADGE_H = 22.0
_BADGE_DOT_PX = 6.0


def view_badge_width(painter: QPainter, text: str, dot: bool = True) -> float:
    return painter.fontMetrics().horizontalAdvance(text) + 2 * THEME.space_lg + (_BADGE_DOT_PX + THEME.space_md if dot else 0.0)


def draw_view_badge(painter: QPainter, text: str, x: float, y: float, width: Optional[float] = None, dot: bool = True) -> None:
    """White text on a dark plate; a white dot says a view is on."""
    badge = QRectF(x, y, view_badge_width(painter, text, dot) if width is None else width, _BADGE_H)
    painter.setBrush(with_alpha(THEME.mark_shadow, 170))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawRoundedRect(badge, THEME.radius_md, THEME.radius_md)
    left = THEME.space_lg
    if dot:
        painter.setBrush(QColor(THEME.mark_photo))
        painter.drawEllipse(QPointF(badge.left() + left + _BADGE_DOT_PX / 2, badge.center().y()), _BADGE_DOT_PX / 2, _BADGE_DOT_PX / 2)
        left += _BADGE_DOT_PX + THEME.space_md
    painter.setPen(with_alpha(THEME.mark_photo, 245))
    painter.drawText(badge.adjusted(left, 0, -THEME.space_lg, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)


def draw_point_mark(painter: QPainter, p: QPointF, label: str, color: QColor, radius: float = _PIN_RADIUS_PX) -> None:
    """A probed spot on the photo: a ring on a mark_shadow edge, a center dot and a caption to its right."""
    shadow = with_alpha(THEME.mark_shadow, 160)
    painter.save()
    painter.setFont(_overlay_label_font(painter))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    for pen_color, width in ((shadow, 3.5), (color, 1.5)):
        pen = QPen(pen_color, width)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.drawEllipse(p, radius, radius)
        # Centre dot: the ring alone leaves the probed pixel to guesswork.
        painter.drawEllipse(p, width * 0.25, width * 0.25)
    box = QRectF(p.x() + radius + 4.0, p.y() - 11.0, 140.0, 22.0)
    align = Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft
    painter.setPen(shadow)
    painter.drawText(box.translated(1.0, 1.0), align, label)
    painter.setPen(color)
    painter.drawText(box, align, label)
    painter.restore()


def probe_lines(reading: Any) -> Tuple[str, str]:
    """The cursor probe's two lines: zone and print density, then ΔD per channel."""
    dd = reading.dd_rgb
    return f"{zone_roman(reading.zone)} · D {reading.print_density:.2f}", f"ΔD {dd[0]:.2f}·{dd[1]:.2f}·{dd[2]:.2f}"


def hit_resize_handle(pos: QPointF, handles: Dict[str, QPointF]) -> Optional[str]:
    for name, pt in handles.items():
        dx, dy = pos.x() - pt.x(), pos.y() - pt.y()
        if dx * dx + dy * dy <= _CROP_HANDLE_PX * _CROP_HANDLE_PX:
            return name
    return None


def resize_cursor(handle: str) -> Qt.CursorShape:
    if handle in ("tl", "br"):
        return Qt.CursorShape.SizeFDiagCursor
    if handle in ("tr", "bl"):
        return Qt.CursorShape.SizeBDiagCursor
    return Qt.CursorShape.SizeHorCursor if handle in ("left", "right") else Qt.CursorShape.SizeVerCursor


def _draw_dashed_frame(painter: QPainter, rect: QRectF) -> None:
    """A white dash over a dark line, so the frame reads on a light and a dark photo alike."""
    painter.setBrush(Qt.BrushStyle.NoBrush)
    for color, style in ((with_alpha(THEME.mark_shadow, 160), Qt.PenStyle.SolidLine), (QColor(THEME.mark_photo), Qt.PenStyle.DashLine)):
        pen = QPen(color, 1, style)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.drawRect(rect)


def draw_resize_handles(
    painter: QPainter,
    corners: Dict[str, QPointF],
    edges: Optional[Dict[str, QPointF]] = None,
    viewport: Optional[QRectF] = None,
) -> None:
    handle_pen = QPen(QColor(THEME.mark_photo), 1.5, Qt.PenStyle.SolidLine)
    handle_pen.setCosmetic(True)
    painter.setPen(handle_pen)
    painter.setBrush(with_alpha(THEME.mark_shadow, 170))
    for pt in corners.values():
        painter.drawRect(QRectF(pt.x() - 5, pt.y() - 5, 10, 10))
    for name, pt in (edges or {}).items():
        if name in ("top", "bottom"):
            rect = QRectF(
                pt.x() - _EDGE_HANDLE_LENGTH_PX / 2.0,
                pt.y() - _EDGE_HANDLE_THICKNESS_PX / 2.0,
                _EDGE_HANDLE_LENGTH_PX,
                _EDGE_HANDLE_THICKNESS_PX,
            )
        else:
            rect = QRectF(
                pt.x() - _EDGE_HANDLE_THICKNESS_PX / 2.0,
                pt.y() - _EDGE_HANDLE_LENGTH_PX / 2.0,
                _EDGE_HANDLE_THICKNESS_PX,
                _EDGE_HANDLE_LENGTH_PX,
            )
        if viewport is not None:
            if name in ("top", "bottom"):
                y = min(max(rect.y(), viewport.top()), viewport.bottom() - rect.height())
                rect.moveTop(y)
            else:
                x = min(max(rect.x(), viewport.left()), viewport.right() - rect.width())
                rect.moveLeft(x)
        painter.drawRect(rect)


def loupe_src_rect(buf_w: int, buf_h: int, cx: float, cy: float, side: float) -> QRectF:
    """A `side`-square sample window on the buffer, centred on (cx, cy) and **shifted** to stay
    inside it — a partly out-of-bounds source rect blits garbage. Clamped to the buffer when
    `side` exceeds it."""
    side = max(1.0, min(side, float(buf_w), float(buf_h)))
    x = min(max(cx - side / 2.0, 0.0), max(buf_w - side, 0.0))
    y = min(max(cy - side / 2.0, 0.0), max(buf_h - side, 0.0))
    return QRectF(x, y, side, side)


def export_loupe_center(
    nx: float, ny: float, content_rect: Optional[Tuple[int, int, int, int]], buf_w: int, buf_h: int
) -> Tuple[float, float]:
    """A content-normalized canvas point on the export buffer, inside the rect its picture
    fills (the whole buffer when None)."""
    x, y, w, h = content_rect or (0, 0, buf_w, buf_h)
    return x + nx * w, y + ny * h


def zone_pin_caption(index: int, pin: Any) -> str:
    """`1 · IV⅓ → VI`: what the pin reads now, and the zone it is asked to print on
    while the two differ."""
    from negpy.features.exposure.densitometer import zone_roman

    head = f"{index + 1} · {pin.label}" if pin.label else f"{index + 1}"
    target = zone_roman(pin.target_zone)
    return f"{head} → {target}" if pin.label and target != pin.label else head


# Tools that paint with the round brush and commit the stroke on release.
_BRUSH_TOOLS = (ToolMode.DUST_PICK, ToolMode.CLONE)


def _overlay_label_font(painter: QPainter):
    """Bold title type: the size the zone numerals and the test-strip axis labels both read at
    over a photograph."""
    font = painter.font()
    font.setBold(True)
    font.setPixelSize(THEME.font_size_title)
    return font


def grid_interior_fractions(divisions: int) -> List[float]:
    """Interior division fractions, e.g. 3 -> [1/3, 2/3], 10 -> [.1 .. .9]."""
    return [i / divisions for i in range(1, divisions)]


def _distance_to_polyline(pos: QPointF, pts: List[QPointF]) -> float:
    """Shortest screen distance from `pos` to a polyline (a single point counts)."""
    if not pts:
        return float("inf")
    if len(pts) == 1:
        return math.hypot(pos.x() - pts[0].x(), pos.y() - pts[0].y())
    best = float("inf")
    for a, b in zip(pts, pts[1:]):
        abx, aby = b.x() - a.x(), b.y() - a.y()
        apx, apy = pos.x() - a.x(), pos.y() - a.y()
        denom = abx * abx + aby * aby
        t = 0.0 if denom <= 1e-12 else max(0.0, min(1.0, (apx * abx + apy * aby) / denom))
        cx, cy = a.x() + t * abx, a.y() + t * aby
        best = min(best, math.hypot(pos.x() - cx, pos.y() - cy))
    return best


def _segment_split_chord_gap(pos: QPointF, a: QPointF, b: QPointF, radius: float, split_x: float) -> Optional[float]:
    """Distance from `pos` (`pos.x() >= split_x`) to segment `a -> b`'s capsule along `x == split_x`."""
    vx, vy = b.x() - a.x(), b.y() - a.y()
    if abs(vx) <= 1e-9:
        dx_split = split_x - a.x()
        if abs(dx_split) >= radius:
            return None
        h = math.sqrt(max(0.0, radius * radius - dx_split * dx_split))
        y_lo = min(a.y(), b.y()) - h
        y_hi = max(a.y(), b.y()) + h
    else:
        t_a = (split_x - radius - a.x()) / vx
        t_b = (split_x + radius - a.x()) / vx
        t0 = max(0.0, min(t_a, t_b))
        t1 = min(1.0, max(t_a, t_b))
        if t0 > t1:
            return None
        seg_len = math.hypot(vx, vy)
        du = radius * vy / seg_len if seg_len > 1e-9 else 0.0
        ts = [t0, t1]
        for target_x in (split_x - du, split_x + du):
            ts.append(min(t1, max(t0, (target_x - a.x()) / vx)))
        y_lo, y_hi = float("inf"), float("-inf")
        for t in ts:
            xt = a.x() + t * vx
            yt = a.y() + t * vy
            h = math.sqrt(max(0.0, radius * radius - (split_x - xt) ** 2))
            y_lo = min(y_lo, yt - h)
            y_hi = max(y_hi, yt + h)
    dy = 0.0 if y_lo <= pos.y() <= y_hi else min(abs(pos.y() - y_lo), abs(pos.y() - y_hi))
    return math.hypot(pos.x() - split_x, dy)


def _visible_capsule_score(pos: QPointF, pts: List[QPointF], radius: float, split_x: Optional[float]) -> Optional[Tuple[float, float]]:
    """`(gap, spine_dist)` from `pos` to the visible `x >= split_x` half of a capsule, or `None` when covered."""
    if not pts:
        return None
    if split_x is None or min(p.x() for p in pts) >= split_x:
        d = _distance_to_polyline(pos, pts)
        return (max(0.0, d - radius), d)
    if max(p.x() for p in pts) + radius <= split_x:
        return None
    segments = [(pts[0], pts[0])] if len(pts) == 1 else list(zip(pts, pts[1:]))
    best_gap = float("inf")
    best_d = float("inf")
    for a, b in segments:
        if max(a.x(), b.x()) + radius <= split_x:
            continue
        abx, aby = b.x() - a.x(), b.y() - a.y()
        denom = abx * abx + aby * aby
        t = 0.0 if denom <= 1e-12 else max(0.0, min(1.0, ((pos.x() - a.x()) * abx + (pos.y() - a.y()) * aby) / denom))
        cx, cy = a.x() + t * abx, a.y() + t * aby
        d = math.hypot(pos.x() - cx, pos.y() - cy)
        if d <= radius:
            gap: Optional[float] = 0.0
        elif cx >= split_x or cx + (radius / d) * (pos.x() - cx) >= split_x:
            gap = d - radius
        else:
            gap = _segment_split_chord_gap(pos, a, b, radius, split_x)
        if gap is not None and (gap, d) < (best_gap, best_d):
            best_gap, best_d = gap, d
    return None if best_gap == float("inf") else (best_gap, best_d)


def feathered_mask_image(
    shape: MaskShape,
    local_pts: List[Tuple[float, float]],
    w: int,
    h: int,
    sigma_px: float,
    color: QColor,
    max_alpha: int,
    invert: bool = False,
    weight: Optional[np.ndarray] = None,
) -> QImage:
    """A tinted premultiplied-alpha QImage of a feathered mask.

    `local_pts` are the control points, in raster pixels, and `sigma_px` is also in
    raster pixels. The engine rasteriser makes the alpha, so the tint agrees with
    the render. `weight` (h, w) is a tone limit's key weight (tone_weight).
    """
    norm = [(x / w, y / h) for x, y in local_pts]
    alpha = rasterise(shape, norm, h, w, sigma_px, invert)
    if weight is not None:
        alpha = alpha * weight
    a = alpha * (max_alpha / 255.0)
    buf = np.empty((h, w, 4), dtype=np.uint8)
    buf[..., 0] = (color.red() * a).astype(np.uint8)
    buf[..., 1] = (color.green() * a).astype(np.uint8)
    buf[..., 2] = (color.blue() * a).astype(np.uint8)
    buf[..., 3] = (a * 255.0).astype(np.uint8)
    img = QImage(buf.data, w, h, w * 4, QImage.Format.Format_RGBA8888_Premultiplied)
    return img.copy()  # QImage-from-buffer does not own the memory


def tone_weight(
    lum: np.ndarray,
    edges: Tuple[float, float],
    u: np.ndarray,
    v: np.ndarray,
    roi: Optional[Tuple[int, int, int, int]],
    crop_full: bool,
) -> np.ndarray:
    """A tone limit's key weight over a tint raster, 0 off the frame. `u` are the columns'
    and `v` the rows' content-normalized coords, read into the normalized-log luma `lum`
    as densitometer.map_display_to_norm reads one pixel; roi is (y1, y2, x1, x2)."""
    nh, nw = lum.shape
    if crop_full or roi is None:
        px, py = u * nw, v * nh
    else:
        y1, y2, x1, x2 = roi
        px, py = x1 + u * (x2 - x1), y1 + v * (y2 - y1)
    ix = np.clip(px.astype(np.int64), 0, nw - 1)
    iy = np.clip(py.astype(np.int64), 0, nh - 1)
    inside = ((v >= 0.0) & (v < 1.0))[:, None] & ((u >= 0.0) & (u < 1.0))[None, :]
    return np.where(inside, tone_key_weight_np(lum[iy[:, None], ix[None, :]], *edges), 0.0).astype(np.float32)


_LINE_HOVER_DEBOUNCE_MS = 90


class CanvasOverlay(QWidget):
    """
    Transparent overlay for image interaction (crop, guides) and CPU rendering fallback.
    """

    clicked = pyqtSignal(float, float)
    pan_requested = pyqtSignal(float, float)
    crop_rect_changed = pyqtSignal(float, float, float, float, bool)
    crop_rotation_changed = pyqtSignal(float, bool)  # (fine_rotation_deg, persist)
    crop_confirmed = pyqtSignal()
    analysis_rect_changed = pyqtSignal(float, float, float, float, bool)
    analysis_confirmed = pyqtSignal()
    cursor_moved = pyqtSignal(float, float)
    cursor_left = pyqtSignal()
    local_mask_created = pyqtSignal(str, list)  # (shape value, viewport-normalised points)
    scratch_completed = pyqtSignal(list)
    clone_stroke_completed = pyqtSignal(list)  # viewport-normalized points
    clone_source_picked = pyqtSignal(float, float)  # viewport-normalized x, y
    dust_exclusion_painted = pyqtSignal(list)  # viewport-normalized points of a right-drag
    heal_delete_requested = pyqtSignal(str, int)  # ("stroke"|"spot"|"line"|"clone", index)
    local_mask_selected = pyqtSignal(int)
    local_mask_edited = pyqtSignal(int, list)  # (mask index, viewport-normalized vertices)
    local_vertex_deleted = pyqtSignal(int, int)  # (mask index, vertex index)
    straighten_completed = pyqtSignal(float)  # fine-rotation delta, stored convention (CCW+)
    level_line_held = pyqtSignal()  # at the press and every _KEEP_READY_MS after it
    keystone_line_marked = pyqtSignal(str, float, float, float, float)
    test_strip_picked = pyqtSignal(int, int)  # (row, col) of the clicked patch
    paper_strip_kept = pyqtSignal()  # Enter over a paper shown full frame
    zone_pin_moved = pyqtSignal(int, float, float, bool)  # (pin index, nx, ny, drag ended)
    zone_placement_confirmed = pyqtSignal()  # Enter over the canvas: commit the solved print
    zoom_toggle_requested = pyqtSignal(QPointF)  # double-click with no tool armed
    zone_shares_changed = pyqtSignal(object)  # each zone's share of a newly measured frame
    zone_pointer_changed = pyqtSignal(object)  # zone under the pointer, or None

    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self._qimage: Optional[QImage] = None
        self._current_size: Optional[Tuple[int, int]] = None
        self._content_rect: Optional[Tuple[int, int, int, int]] = None
        # Set while the canvas shows the whole film, turned.
        self.film: Optional[FilmView] = None

        # Crop tool interaction state: corner or single-edge resize, interior move,
        # edge-midpoint rotate, or fresh draw (outside the existing rect).
        self._crop_rect_norm: Optional[Tuple[float, float, float, float]] = None
        self._crop_drag_mode: Optional[str] = None  # "corner" | "edge" | "move" | "rotate" | "draw"
        self._crop_edge_which: Optional[str] = None
        self._crop_anchor_screen: Optional[QPointF] = None
        self._crop_press_norm: Optional[Tuple[float, float]] = None
        self._crop_orig_rect: Optional[Tuple[float, float, float, float]] = None
        self._crop_draw_armed: bool = False
        self._crop_redraw_hint_shown: bool = False
        self._crop_draw_p1: Optional[QPointF] = None
        self._crop_draw_p2: Optional[QPointF] = None

        # Rotation-handle drag state (writes geometry.fine_rotation live).
        self._rotate_center: Optional[QPointF] = None
        self._rotate_press: Optional[QPointF] = None
        self._rotate_start_fine: float = 0.0
        self._rotate_current: Optional[float] = None
        self._rot_handle_pixmap: Optional[QPixmap] = None
        self._rotate_cursor: Optional[QCursor] = None

        # Freehand analysis-region interaction (transformed-normalized, like the crop rect).
        self._analysis_rect_norm: Optional[Tuple[float, float, float, float]] = None
        self._analysis_drag_mode: Optional[str] = None  # "move" | "draw"
        self._analysis_press_norm: Optional[Tuple[float, float]] = None
        self._analysis_orig_rect: Optional[Tuple[float, float, float, float]] = None
        self._analysis_draw_p1: Optional[QPointF] = None
        self._analysis_draw_p2: Optional[QPointF] = None

        self._tool_mode: ToolMode = ToolMode.NONE
        self._mouse_pos: QPointF = QPointF(-1.0, -1.0)

        # Lasso (polygon mask) interaction state
        self._lasso_pts: List[QPointF] = []
        self._lasso_drawing: bool = False

        # The oval and card-edge tools drag out a shape. They do not click each point.
        self._shape_draw_p1: Optional[QPointF] = None
        self._shape_draw_p2: Optional[QPointF] = None

        # Scratch heal (open polyline) interaction state
        self._scratch_pts: List[QPointF] = []
        self._heal_drag_pts: List[QPointF] = []
        # Right-drag path painting an optical-removal exclusion. Non-empty from the press to
        # the release, which is also what holds the context menu back (contextMenuEvent).
        self._exclude_drag_pts: List[QPointF] = []
        # Per mask, in list order: the outline (hit test, notes) and the control points
        # (drag handles). Only a polygon has the same points in both lists.
        self._local_mask_screen_polys: List[List[QPointF]] = []
        self._local_mask_screen_ctrl: List[List[QPointF]] = []
        self._mask_img_cache: Dict[tuple, QImage] = {}
        # (render_serial, luma) of the normalized log, which a tone-limited tint keys on.
        self._tone_luma_cache: Optional[Tuple[Any, np.ndarray]] = None

        # Geometry-aligned IR layer raster, cached by (uv_grid, preview_ir) identity so it
        # rebuilds only when the render or source changes.
        self._ir_layer_cache: Optional[Tuple[tuple, QImage]] = None
        # Same, for the auto-corrected-region magenta wash (ir_corrected_mask +
        # inpainted hair masks), keyed per mask object identity.
        self._wash_cache: Dict[int, Tuple[tuple, QImage]] = {}
        # Placed heals in viewport-normalized coords, keyed on (uv_grid, retouch config) identity,
        # and their screen shapes, keyed on that plus the content rect.
        self._heal_norm_cache: Optional[Tuple[Any, Any, tuple]] = None
        self._heal_shape_cache: Optional[Tuple[tuple, tuple, list]] = None
        self._heal_layer_cache: Optional[Tuple[list, tuple, QPixmap]] = None
        self._hovered_heal: Optional[Tuple[str, int]] = None
        self._heal_hover_key: Optional[tuple] = None
        self._hovered_heal_outline_cache: Optional[Tuple[tuple, QPainterPath]] = None
        self._menu_pos: Optional[QPointF] = None

        # The rendered frame as NumPy, for the instruments that measure pixels (zone grid,
        # grain loupe, notes sheet). The GPU path hands over a texture instead, read back only
        # when one of those asks: a per-frame readback would undo the point of it.
        self._display_buffer: Optional[np.ndarray] = None
        self._gpu_texture: Optional[Any] = None
        self._host_qimage_cache: Optional[Tuple[tuple, QImage]] = None
        # Zone Overlay: the frame's zone field, its numeral anchors, the painted map keyed by look,
        # and per-zone outlines in field pixels. All rebuilt lazily for each new frame.
        self._zone_field: Optional[np.ndarray] = None
        self._zone_anchors: List[Tuple[int, int, int, float]] = []
        self._zone_image: Optional[Tuple[tuple, QImage]] = None
        self._zone_outlines: Dict[int, List[QPolygonF]] = {}
        # The Grid look's cells and one numeral anchor per region, also rebuilt per frame.
        self._zone_cells: Optional[np.ndarray] = None
        self._zone_labels: List[Tuple[int, int, int]] = []
        self._zone_hover: Optional[int] = None
        # Clipping Overlay and zone-highlight washes for the displayed frame, keyed by what they mark.
        self._frame_washes: Dict[tuple, Optional[QImage]] = {}

        # Test strip mosaic, converted once and keyed by the buffer it came from.
        self._strip_cache: Optional[Tuple[tuple, QImage]] = None
        self._strip_hover: Optional[Tuple[int, int]] = None

        # Working screen points while a selected-mask vertex is dragged/added.
        self._local_edit_verts: Optional[List[QPointF]] = None
        self._local_drag_vertex: Optional[int] = None
        # Set when the handle moves the full mask, as an oval centre does.
        self._local_drag_anchor: Optional[QPointF] = None
        # Masks whose tint a gesture on the selected one holds off: it and the ones it
        # overlaps, fixed for the gesture.
        self._local_muted_masks: frozenset = frozenset()

        # Straighten tool: reference-line drag (press -> drag -> release applies).
        self._straighten_p1: Optional[QPointF] = None
        self._straighten_p2: Optional[QPointF] = None
        self._keystone_lines: Dict[str, Tuple[QPointF, QPointF]] = {}
        self._keystone_draw_p1: Optional[QPointF] = None
        self._keystone_draw_p2: Optional[QPointF] = None

        self._auto_pan_active = False
        self._auto_pan_pointer: Optional[QPointF] = None
        self._auto_pan_last_tick: Optional[float] = None

        # Zone-placement pin being dragged (the controller re-reads the tone as it moves).
        self._pin_drag_index: Optional[int] = None

        # Densitometer reading under the pointer, for the cursor probe chip.
        self._probe_reading: Optional[Any] = None

        # Before/after split: the stashed baseline frame, its content rect, its converted
        # QImage (cached like the host one) and whether the divider is under the mouse.
        self._compare_qimage_cache: Optional[Tuple[tuple, QImage]] = None
        self._split_dragging: bool = False

        self.zoom_level: float = 1.0
        self.pan_x: float = 0.0
        self.pan_y: float = 0.0
        self.fit_margin: float = 0.0

        self._view_rect: QRectF = QRectF()
        # Where half-drawn points are pinned: the picture in the view, which is the crop in a film view.
        self._pin_rect: QRectF = QRectF()
        self._pinned_film: Optional[FilmView] = None

        self._display_cs: str = ""
        self._monitor_icc_bytes: Optional[bytes] = None
        self._proof: Optional[tuple] = None
        self._display_rotation: int = 0
        self._gpu_display_rotation: int = 0
        self._gpu_display_flip_h: bool = False

        self._buffer_overlay_ratio: float = 0.0
        self._buffer_overlay_visible: bool = False
        self._buffer_slider_dragging: bool = False
        self._buffer_hide_timer = QTimer(self)
        self._buffer_hide_timer.setSingleShot(True)
        self._buffer_hide_timer.timeout.connect(self._hide_buffer_overlay)

        self._rotation_grid_visible: bool = False
        self._rotation_grid_timer = QTimer(self)
        self._rotation_grid_timer.setSingleShot(True)
        self._rotation_grid_timer.timeout.connect(self._hide_rotation_grid)

        self._crop_preview_rect: Optional[Tuple[float, float, float, float]] = None
        self._crop_preview_visible: bool = False
        self._crop_preview_timer = QTimer(self)
        self._crop_preview_timer.setSingleShot(True)
        self._crop_preview_timer.timeout.connect(self._hide_crop_preview)

        # Guide for the line tool. A trace is a slope search over the whole frame, too heavy
        # per mouse-move, so it runs on a debounce and the last result is painted.
        self._line_hover: Optional[tuple] = None
        self._line_hover_pos: Optional[QPointF] = None
        self._line_hover_source: Optional[tuple] = None
        self._line_hover_timer = QTimer(self)
        self._line_hover_timer.setSingleShot(True)
        self._line_hover_timer.timeout.connect(self._trace_line_hover)

        self._auto_pan_timer = QTimer(self)
        self._auto_pan_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._auto_pan_timer.setInterval(_AUTO_PAN_INTERVAL_MS)
        self._auto_pan_timer.timeout.connect(self._auto_pan_tick)

        # A paint that waits for a picture comes without it if the draw fails.
        self._late_paint = QTimer(self)
        self._late_paint.setSingleShot(True)
        self._late_paint.setInterval(_LATE_PAINT_MS)
        self._late_paint.timeout.connect(self.update)

        self.setMouseTracking(True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        # Widget-context shortcuts (Enter finish, Backspace take-back) need focus, which
        # clicking the canvas to draw grants. No widget-scope Esc here: a second Esc binding is
        # ambiguous against the window-scope cancel_tool one, so only activatedAmbiguously
        # fires and the key goes dead mid-draw. That handler owns the Esc ladder through
        # cancel_in_progress().
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)

        # Enter finishes an in-progress scratch/lasso polyline or confirms the
        # crop, same as double-click.
        for key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            sc = QShortcut(QKeySequence(key), self)
            sc.setContext(Qt.ShortcutContext.WidgetShortcut)
            sc.activated.connect(self._finish_draw_if_active)

        self._backspace_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Backspace), self)
        self._backspace_shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        self._backspace_shortcut.setAutoRepeat(False)
        self._backspace_shortcut.activated.connect(self.handle_retouch_backspace)

        self._delete_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Delete), self)
        self._delete_shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        self._delete_shortcut.setAutoRepeat(False)
        self._delete_shortcut.activated.connect(self.delete_hovered_heal)

        if sys.platform == "win32":
            self.setAttribute(Qt.WidgetAttribute.WA_StaticContents, False)

    def _update_with_film(self) -> None:
        """Paint again, but with the next picture while one is on its way: until then nothing on screen moves."""
        gpu = getattr(self.parent(), "gpu_widget", None)
        if gpu is None or not gpu.film_coming():
            self.update()
        elif not self._late_paint.isActive():
            self._late_paint.start()

    def set_probe_reading(self, reading: Optional[Any]) -> None:
        self._probe_reading = reading
        if self.state.cursor_probe:
            self.update()

    def set_transform(self, zoom: float, px: float, py: float) -> None:
        self.zoom_level = zoom
        self.pan_x = px
        self.pan_y = py
        self._recalc_view_rect()
        self.sync_retouch_hover()

    def show_analysis_buffer(self, ratio: float) -> None:
        self._buffer_overlay_ratio = max(0.0, min(ratio, 0.3))
        self._buffer_overlay_visible = True
        if not self._buffer_slider_dragging:
            self._buffer_hide_timer.start(1000)
        self.update()

    def set_analysis_buffer_dragging(self, dragging: bool) -> None:
        """Hold the overlay while the slider is pressed; a stationary press fires no
        valueChanged to keep restarting the hide timer."""
        self._buffer_slider_dragging = dragging
        if dragging:
            self._buffer_hide_timer.stop()
        elif self._buffer_overlay_visible:
            self._buffer_hide_timer.start(1000)

    def _hide_buffer_overlay(self) -> None:
        self._buffer_overlay_visible = False
        self.update()

    def show_rotation_grid(self) -> None:
        """Show the rule-of-thirds alignment grid while Fine Rot is adjusted. After a drag it goes with the
        release; after a key, a typed value or a wheel step it lingers 1s."""
        self._rotation_grid_visible = True
        self._rotation_grid_timer.start(1000)
        self._update_with_film()

    def _hide_rotation_grid(self) -> None:
        self._rotation_grid_visible = False
        self.update()

    def hide_rotation_guides(self) -> None:
        self._rotation_grid_timer.stop()
        self._crop_preview_timer.stop()
        self._rotation_grid_visible = self._crop_preview_visible = False
        self.update()

    def show_crop_preview(self) -> None:
        """Previews the wedge Crop by Default would trim, while Fine Rot/Tilt/Swing are
        adjusted; lingers 1s. Measured against the raw pre-transform frame, since the
        rendered preview is already cropped to the safe rect and would show nothing left
        to trim."""
        geo = self.state.config.geometry
        raw = self.state.preview_raw
        if not (geo.crop_to_valid and not geo.crop_from_auto) or raw is None:
            return
        h, w = raw.shape[:2]
        if geo.rotation % 2 == 1:
            w, h = h, w
        rect = compute_geometry_crop_rect(geo.fine_rotation, geo.converge_v, geo.converge_h, w, h)
        if rect == (0.0, 0.0, 1.0, 1.0):
            return
        self._crop_preview_rect = rect
        self._crop_preview_visible = True
        self._crop_preview_timer.start(1000)
        self.update()

    def _hide_crop_preview(self) -> None:
        self._crop_preview_visible = False
        self.update()

    def set_tool_mode(self, mode: ToolMode) -> None:
        if mode != self._tool_mode:
            self._stop_auto_pan()
            self._split_dragging = False
        self._tool_mode = mode
        if mode == ToolMode.CROP_MANUAL:
            self._crop_rect_norm = self.state.config.geometry.crop_rect
        else:
            self._crop_rect_norm = None
            self._end_crop_drag()
            # Drop any contextual crop cursor so the widget inherits the tool default.
            self.unsetCursor()
        if mode == ToolMode.ANALYSIS_DRAW:
            self._analysis_rect_norm = self.state.config.process.analysis_rect
        else:
            self._analysis_rect_norm = None
            self._end_analysis_drag()
        if mode != ToolMode.LOCAL_DRAW:
            self._lasso_pts = []
            self._lasso_drawing = False
        self._end_local_edit()
        if mode not in (ToolMode.LOCAL_OVAL, ToolMode.LOCAL_GRADIENT):
            self._shape_draw_p1 = None
            self._shape_draw_p2 = None
        if mode != ToolMode.SCRATCH_PICK:
            self._scratch_pts = []
        if mode != ToolMode.SCRATCH_LINE:
            self._clear_line_hover()
        if mode not in _BRUSH_TOOLS:
            self._heal_drag_pts = []
        if mode != ToolMode.STRAIGHTEN:
            self._straighten_p1 = None
            self._straighten_p2 = None
        if mode != ToolMode.KEYSTONE_LINES:
            self._keystone_lines = {}
            self._keystone_draw_p1 = None
            self._keystone_draw_p2 = None
        if mode != ToolMode.ZONE_PLACE:
            self._pin_drag_index = None
        self._pin_rect = self._gesture_rect()
        self.sync_retouch_hover()

    def clear_keystone_lines(self) -> None:
        self._keystone_lines.clear()
        self.update()

    def set_local_slider_drag(self, dragging: bool) -> None:
        """Hold tints off the canvas while a Burn, Feather or Grade slider is dragged, so the
        value being set is judged on the picture."""
        self._mute_masks_for_gesture(dragging)
        self.update()

    def _mute_masks_for_gesture(self, active: bool) -> None:
        """Take the tint off the selected mask and off every mask it overlaps, for as long as
        a gesture on it runs. Stacked tints hide the area being judged worse than one does.
        The set is fixed at the start, so a vertex dragged across a neighbour does not make
        it blink."""
        idx = getattr(self.state, "local_selected_mask", -1)
        if not active or idx < 0:
            self._local_muted_masks = frozenset()
            return
        self._local_muted_masks = frozenset({idx}) | overlapping_masks(self.state.config.local, idx)

    def _end_local_edit(self) -> None:
        self._local_edit_verts = None
        self._local_drag_vertex = None
        self._local_drag_anchor = None
        self._local_muted_masks = frozenset()

    def _end_crop_drag(self) -> None:
        self._stop_auto_pan()
        self._crop_drag_mode = None
        self._crop_anchor_screen = None
        self._crop_press_norm = None
        self._crop_orig_rect = None
        self._crop_draw_armed = False
        self._crop_draw_p1 = None
        self._crop_draw_p2 = None
        self._crop_edge_which = None
        self._rotate_center = None
        self._rotate_press = None
        self._rotate_current = None

    def _end_analysis_drag(self) -> None:
        self._analysis_drag_mode = None
        self._analysis_press_norm = None
        self._analysis_orig_rect = None
        self._analysis_draw_p1 = None
        self._analysis_draw_p2 = None

    def cancel_in_progress(self) -> bool:
        """First rung of the Esc ladder: clear in-progress tool geometry (lasso
        points, scratch polyline, straighten line). Returns True when something was
        cleared — the caller only puts the tool down when nothing was in progress."""
        if self._tool_mode == ToolMode.LOCAL_DRAW and self._lasso_drawing:
            self._lasso_pts = []
            self._lasso_drawing = False
            self.update()
            return True
        if self._shape_draw_p1 is not None:
            self._shape_draw_p1 = None
            self._shape_draw_p2 = None
            self.update()
            return True
        if self._tool_mode == ToolMode.SCRATCH_PICK and self._scratch_pts:
            self._scratch_pts = []
            self._sync_heal_hover()
            self.update()
            return True
        if self._tool_mode == ToolMode.STRAIGHTEN and self._straighten_p1 is not None:
            self._stop_auto_pan()
            self._straighten_p1 = None
            self._straighten_p2 = None
            self.update()
            return True
        if self._tool_mode == ToolMode.KEYSTONE_LINES and self._keystone_draw_p1 is not None:
            self._stop_auto_pan()
            self._keystone_draw_p1 = None
            self._keystone_draw_p2 = None
            self.update()
            return True
        # Esc goes on to revert the whole session, so a held drag must not write after it.
        if self._tool_mode == ToolMode.CROP_MANUAL:
            self._end_crop_drag()
        elif self._tool_mode == ToolMode.ANALYSIS_DRAW:
            self._end_analysis_drag()
        return False

    def update_buffer(
        self,
        buffer: Optional[np.ndarray],
        color_space: str,
        content_rect: Optional[Tuple[int, int, int, int]] = None,
        gpu_size: Optional[Tuple[int, int]] = None,
        monitor_icc_bytes: Optional[bytes] = None,
        proof: Optional[tuple] = None,
        gpu_texture: Optional[Any] = None,
    ) -> None:
        self._content_rect = content_rect
        self._display_buffer = buffer if isinstance(buffer, np.ndarray) else None
        self._gpu_texture = gpu_texture
        self._display_rotation = 0
        self._gpu_display_rotation = 0
        self._gpu_display_flip_h = False
        self._host_qimage_cache = None
        self._zone_field = None  # rebuilt lazily on the next zones paint
        self._zone_image = None
        self._zone_outlines = {}
        self._zone_cells = None
        self._frame_washes = {}
        # Kept so a strip mosaic gets the same display transform as this buffer did.
        self._display_cs = color_space
        self._monitor_icc_bytes = monitor_icc_bytes
        self._proof = proof
        if buffer is not None:
            self._qimage = ImageConverter.to_qimage(buffer, color_space, monitor_icc_bytes, proof)
            self._current_size = (self._qimage.width(), self._qimage.height())
        else:
            self._qimage = None
            self._current_size = gpu_size

        self._sync_crop_rect()
        if self._tool_mode == ToolMode.ANALYSIS_DRAW and self._analysis_drag_mode is None:
            self._analysis_rect_norm = self.state.config.process.analysis_rect

        self._recalc_view_rect()
        self.sync_retouch_hover()

    def refresh_compare(self) -> None:
        """Repaint the split after the stashed baseline frame changed (or went away)."""
        self._compare_qimage_cache = None
        self._split_dragging = False
        self.sync_retouch_hover()

    def on_compare_hold_changed(self) -> None:
        self.sync_retouch_hover()

    def on_config_updated(self) -> None:
        self.sync_retouch_hover()

    def on_file_changed(self) -> None:
        self._scratch_pts = []
        self._heal_drag_pts = []
        self._exclude_drag_pts = []
        self._clear_line_hover()
        self.sync_retouch_hover()

    def drop_gpu_texture(self) -> None:
        """Forget the displayed texture before the engine frees its pool."""
        self._gpu_texture = None
        self._display_rotation = 0
        self._gpu_display_rotation = 0
        self._gpu_display_flip_h = False

    def _clear_display_caches_after_transform(self) -> None:
        self._host_qimage_cache = None
        self._zone_field = None
        self._zone_image = None
        self._zone_outlines = {}
        self._zone_cells = None
        self._frame_washes = {}
        self._compare_qimage_cache = None
        self._sync_crop_rect()
        if self._tool_mode == ToolMode.ANALYSIS_DRAW and self._analysis_drag_mode is None:
            self._analysis_rect_norm = self.state.config.process.analysis_rect

    def rotate_display(self, direction: int) -> None:
        """Turn the currently displayed buffer/rect in place while the settle render catches up."""
        turns = direction % 4
        if not turns:
            return
        cur_w, cur_h = (0, 0)
        if self._qimage is not None:
            cur_w, cur_h = self._qimage.width(), self._qimage.height()
        elif self._current_size is not None:
            cur_w, cur_h = self._current_size
        if cur_w <= 0 or cur_h <= 0:
            if self.state.compare_before is not None and self._qimage is None:
                self._display_rotation = (self._display_rotation + turns) % 4
                if self._gpu_display_flip_h:
                    self._gpu_display_rotation = (self._gpu_display_rotation - turns) % 4
                else:
                    self._gpu_display_rotation = (self._gpu_display_rotation + turns) % 4
                self._clear_display_caches_after_transform()
                self.update()
            return
        self._display_rotation = (self._display_rotation + turns) % 4
        if self._content_rect is not None:
            self._content_rect = turn_pixel_rect(self._content_rect, cur_w, cur_h, turns)
        if self._qimage is not None:
            self._qimage = self._qimage.transformed(QTransform().rotate(-90 * direction))
            self._current_size = (self._qimage.width(), self._qimage.height())
            if self._display_buffer is not None:
                self._display_buffer = np.rot90(self._display_buffer, k=turns)
        else:
            if self._gpu_display_flip_h:
                self._gpu_display_rotation = (self._gpu_display_rotation - turns) % 4
            else:
                self._gpu_display_rotation = (self._gpu_display_rotation + turns) % 4
            if turns % 2 == 1:
                self._current_size = (cur_h, cur_w)
            if self._display_buffer is not None:
                self._display_buffer = np.rot90(self._display_buffer, k=turns)
        self._clear_display_caches_after_transform()
        self._recalc_view_rect()
        self.update()

    def flip_display(self, horizontal: bool) -> None:
        """Mirror the currently displayed buffer/rect in place while the settle render catches up."""
        cur_w, cur_h = (0, 0)
        if self._qimage is not None:
            cur_w, cur_h = self._qimage.width(), self._qimage.height()
        elif self._current_size is not None:
            cur_w, cur_h = self._current_size
        if cur_w <= 0 or cur_h <= 0:
            if self.state.compare_before is not None and self._qimage is None:
                if not horizontal:
                    self._gpu_display_rotation = (self._gpu_display_rotation + 2) % 4
                self._gpu_display_flip_h = not self._gpu_display_flip_h
                self._clear_display_caches_after_transform()
                self.update()
            return
        if self._content_rect is not None:
            self._content_rect = flip_pixel_rect(self._content_rect, cur_w, cur_h, horizontal)
        if self._qimage is not None:
            scale = QTransform().scale(-1.0, 1.0) if horizontal else QTransform().scale(1.0, -1.0)
            self._qimage = self._qimage.transformed(scale)
            if self._display_buffer is not None:
                self._display_buffer = np.fliplr(self._display_buffer) if horizontal else np.flipud(self._display_buffer)
        else:
            if not horizontal:
                self._gpu_display_rotation = (self._gpu_display_rotation + 2) % 4
            self._gpu_display_flip_h = not self._gpu_display_flip_h
            if self._display_buffer is not None:
                self._display_buffer = np.fliplr(self._display_buffer) if horizontal else np.flipud(self._display_buffer)
        self._clear_display_caches_after_transform()
        self._recalc_view_rect()
        self.update()

    def content_aligned(self) -> bool:
        return self.film is None and self._shows_print()

    def _shows_print(self) -> bool:
        """The picture on screen is a print, although an earlier one can stand in, turned as a film (`_on_film`)."""
        return (
            not self.state.flat_peek
            and not self.state.negative_peek
            and not self.state.flatfield_peek
            and self._tool_mode not in UNCROPPED_PREVIEW_TOOLS
            and not self.state.canvas_value("crop_preview_full")
        )

    def _stands_in(self) -> bool:
        return self._shows_print() and self.film is not None and self.film.paper is not None

    def _host_buffer(self) -> Optional[np.ndarray]:
        """The displayed frame as NumPy, in working space. Reads the GPU texture back on
        first ask and holds it until the next frame replaces it. A film is here as rendered: see `shown_frame`."""
        if self._display_buffer is None and self._gpu_texture is not None and not self._edit_pending():
            try:
                buf = self._gpu_texture.read_rgb()
            except Exception:
                logger.exception("Failed to read back the GPU frame for a canvas instrument")
                self._gpu_texture = None
                return None
            rot = self._gpu_display_rotation % 4
            if rot:
                buf = np.rot90(buf, k=rot)
            if self._gpu_display_flip_h:
                buf = np.fliplr(buf)
            self._display_buffer = np.ascontiguousarray(buf)
        elif self._display_buffer is not None and not self._display_buffer.flags.c_contiguous:
            self._display_buffer = np.ascontiguousarray(self._display_buffer)
        return self._display_buffer

    def shown_frame(self) -> Optional[np.ndarray]:
        """The displayed frame as NumPy, a film as the canvas lays it out."""
        buf = self._host_buffer()
        return buf if buf is None or self.film is None else self.film.picture(buf)

    def _host_qimage(self) -> Optional[QImage]:
        """The displayed frame under its own display transform. `_qimage` already is one
        on the CPU path; the GPU path draws from the texture, so build it here."""
        if self._qimage is not None:
            return self._qimage
        buf = self._host_buffer()
        if buf is None:
            return None
        key = (id(buf), self._display_cs, self._monitor_icc_bytes, self._proof)
        if self._host_qimage_cache is not None and self._host_qimage_cache[0] == key:
            return self._host_qimage_cache[1]
        img = ImageConverter.to_qimage(buf, self._display_cs, self._monitor_icc_bytes, self._proof)
        self._host_qimage_cache = (key, img)
        return img

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._recalc_view_rect()
        self.sync_retouch_hover()

    def _view_rect_for_size(self, img_w: int, img_h: int) -> QRectF:
        w, h = self.width(), self.height()
        if w <= 0 or h <= 0 or img_w <= 0 or img_h <= 0:
            return QRectF()
        margin = 2.0 * self.fit_margin
        scale_fit = min(max(1.0, w - margin) / img_w, max(1.0, h - margin) / img_h)
        total_scale = scale_fit * self.zoom_level
        final_w = img_w * total_scale
        final_h = img_h * total_scale
        # Zoom scales about the widget center to match the GPU shader.
        center_x = (w / 2) + (self.pan_x * w)
        center_y = (h / 2) + (self.pan_y * h)
        return QRectF(center_x - (final_w / 2), center_y - (final_h / 2), final_w, final_h)

    def _sync_crop_rect(self) -> None:
        if self._tool_mode == ToolMode.CROP_MANUAL and self._crop_drag_mode in (None, "rotate"):
            self._crop_rect_norm = self.film.rect if self.film is not None else self.state.config.geometry.crop_rect

    def show_film(self, film: FilmView) -> None:
        self.film = film
        self._sync_crop_rect()
        self._recalc_view_rect()
        self._update_with_film()

    def _picture_rect(self, img_w: int, img_h: int) -> QRectF:
        if self.film is None:
            return self._view_rect_for_size(img_w, img_h)
        fit_w, fit_h, x, y, w, h = self.film.placement
        fit = self._view_rect_for_size(fit_w, fit_h)
        s = fit.width() / fit_w
        return QRectF(fit.x() + x * s, fit.y() + y * s, w * s, h * s)

    def _recalc_view_rect(self) -> None:
        old_rect, old_pin = self._view_rect, self._pin_rect
        size = None
        if self._qimage:
            size = self._qimage.size()
        elif self._current_size:
            size = QSize(self._current_size[0], self._current_size[1])

        if size is None or size.isNull():
            self._view_rect = self._pin_rect = QRectF()
            return

        self._view_rect = self._picture_rect(size.width(), size.height())
        self._pin_rect = self._gesture_rect()
        if not self._in_viewport(self._mouse_pos):
            self._mouse_pos = self._parked_mouse_pos()
        if self._view_rect != old_rect:
            self._heal_hover_key = None
            if self._tool_mode == ToolMode.SCRATCH_LINE:
                self._clear_line_hover()
        self._remap_inflight_points(old_pin, self._pin_rect)
        self._pinned_film = self.film

    def _gesture_rect(self) -> QRectF:
        """What the points of a gesture stay on: the crop, or all that is shown in a tool for the uncropped frame."""
        if self._tool_mode in UNCROPPED_PREVIEW_TOOLS:
            return self._view_rect
        box = self._film_box()
        return self._content_view_rect() if box is None else box

    def _remap_inflight_points(self, old: QRectF, new: QRectF) -> None:
        """Repin in-progress screen points to the image when its rect on screen changes
        (zoom/pan/resize mid-draw), so the preview tracks the image, not the screen."""
        if old.isEmpty() or new.isEmpty() or old == new:
            return

        def remap(p: QPointF) -> QPointF:
            nx = (p.x() - old.x()) / old.width()
            ny = (p.y() - old.y()) / old.height()
            return QPointF(new.x() + nx * new.width(), new.y() + ny * new.height())

        if self._lasso_pts:
            self._lasso_pts = [remap(p) for p in self._lasso_pts]
        if self._shape_draw_p1 is not None:
            self._shape_draw_p1 = remap(self._shape_draw_p1)
        if self._shape_draw_p2 is not None:
            self._shape_draw_p2 = remap(self._shape_draw_p2)
        if self._scratch_pts:
            self._scratch_pts = [remap(p) for p in self._scratch_pts]
        if self._heal_drag_pts:
            self._heal_drag_pts = [remap(p) for p in self._heal_drag_pts]
        if self._exclude_drag_pts:
            self._exclude_drag_pts = [remap(p) for p in self._exclude_drag_pts]
        # A new film view is a refit as the hand turns it. A pivot that followed would feed the angle back into itself.
        if self.film is self._pinned_film:
            if self._rotate_center is not None:
                self._rotate_center = remap(self._rotate_center)
            if self._rotate_press is not None:
                self._rotate_press = remap(self._rotate_press)
        if self._local_edit_verts is not None:
            self._local_edit_verts = [remap(p) for p in self._local_edit_verts]
        if self._straighten_p1 is not None:
            self._straighten_p1 = remap(self._straighten_p1)
        if self._straighten_p2 is not None:
            self._straighten_p2 = remap(self._straighten_p2)
        if self._keystone_draw_p1 is not None:
            self._keystone_draw_p1 = remap(self._keystone_draw_p1)
        if self._keystone_draw_p2 is not None:
            self._keystone_draw_p2 = remap(self._keystone_draw_p2)
        self._keystone_lines = {name: (remap(p1), remap(p2)) for name, (p1, p2) in self._keystone_lines.items()}
        if self._crop_anchor_screen is not None:
            self._crop_anchor_screen = remap(self._crop_anchor_screen)
        if self._crop_draw_p1 is not None:
            self._crop_draw_p1 = remap(self._crop_draw_p1)
        if self._crop_draw_p2 is not None:
            self._crop_draw_p2 = remap(self._crop_draw_p2)
        if self._analysis_draw_p1 is not None:
            self._analysis_draw_p1 = remap(self._analysis_draw_p1)
        if self._analysis_draw_p2 is not None:
            self._analysis_draw_p2 = remap(self._analysis_draw_p2)

    def _begin_auto_pan(self, pos: QPointF) -> None:
        self._auto_pan_active = True
        self._auto_pan_pointer = QPointF(pos)
        self._auto_pan_last_tick = time.monotonic()
        self._refresh_auto_pan_timer()

    def _track_auto_pan_pointer(self, pos: QPointF) -> None:
        if not self._auto_pan_active:
            return
        self._auto_pan_pointer = QPointF(pos)
        self._refresh_auto_pan_timer()

    def _stop_auto_pan(self) -> None:
        self._auto_pan_active = False
        self._auto_pan_pointer = None
        self._auto_pan_last_tick = None
        self._auto_pan_timer.stop()

    def _auto_pan_velocity(self) -> QPointF:
        if not self._auto_pan_active or self._auto_pan_pointer is None:
            return QPointF()
        width, height = float(self.width()), float(self.height())
        if width <= 0.0 or height <= 0.0 or self._view_rect.isEmpty():
            return QPointF()

        pos = self._auto_pan_pointer
        zone_x = width * _AUTO_PAN_EDGE_ZONE_FRACTION
        zone_y = height * _AUTO_PAN_EDGE_ZONE_FRACTION
        excess_x = excess_y = 0.0
        direction_x = direction_y = 0.0

        if self._view_rect.left() < 0.0 and pos.x() < zone_x:
            excess_x = zone_x - pos.x()
            direction_x = 1.0
        if self._view_rect.right() > width and pos.x() > width - zone_x:
            excess_x = pos.x() - (width - zone_x)
            direction_x = -1.0
        if self._view_rect.top() < 0.0 and pos.y() < zone_y:
            excess_y = zone_y - pos.y()
            direction_y = 1.0
        if self._view_rect.bottom() > height and pos.y() > height - zone_y:
            excess_y = pos.y() - (height - zone_y)
            direction_y = -1.0

        ratio_x, ratio_y = excess_x / width, excess_y / height
        if ratio_x <= 0.0 and ratio_y <= 0.0:
            return QPointF()

        if ratio_x >= ratio_y:
            speed = min(_AUTO_PAN_MAX_SPEED_PX_S * _AUTO_PAN_SPEED_MULTIPLIER * ratio_x, _AUTO_PAN_MAX_SPEED_PX_S)
            return QPointF(direction_x * speed, 0.0)
        speed = min(_AUTO_PAN_MAX_SPEED_PX_S * _AUTO_PAN_SPEED_MULTIPLIER * ratio_y, _AUTO_PAN_MAX_SPEED_PX_S)
        return QPointF(0.0, direction_y * speed)

    def _refresh_auto_pan_timer(self) -> None:
        if not self._auto_pan_active:
            return
        if self._auto_pan_velocity().isNull():
            self._auto_pan_timer.stop()
            self._auto_pan_last_tick = None
        elif not self._auto_pan_timer.isActive():
            self._auto_pan_last_tick = time.monotonic()
            self._auto_pan_timer.start()

    def _auto_pan_tick(self, now: Optional[float] = None) -> None:
        current = time.monotonic() if now is None else now
        velocity = self._auto_pan_velocity()
        if velocity.isNull() or self._auto_pan_pointer is None:
            self._auto_pan_timer.stop()
            self._auto_pan_last_tick = None
            return

        previous = self._auto_pan_last_tick if self._auto_pan_last_tick is not None else current
        elapsed = min(max(current - previous, 0.0), _AUTO_PAN_MAX_TICK_S)
        self._auto_pan_last_tick = current
        if elapsed <= 0.0:
            return

        self.pan_requested.emit(velocity.x() * elapsed, velocity.y() * elapsed)
        self._update_tracked_gesture(self._auto_pan_pointer, QApplication.keyboardModifiers())

    def _update_tracked_gesture(self, pos: QPointF, modifiers: Qt.KeyboardModifier) -> bool:
        if self._crop_drag_mode == "corner" and self._crop_anchor_screen is not None:
            cur_screen = QPointF(
                float(np.clip(pos.x(), self._view_rect.left(), self._view_rect.right())),
                float(np.clip(pos.y(), self._view_rect.top(), self._view_rect.bottom())),
            )
            anchor = self._crop_anchor_screen
            moved = (2 if cur_screen.x() >= anchor.x() else 0, 3 if cur_screen.y() >= anchor.y() else 1)
            rect = self._resized_on_photo(self._apply_aspect_and_min(anchor, cur_screen), moved)
            self._crop_rect_norm = rect
            self.crop_rect_changed.emit(*rect, False)
            self.update()
            return True

        if (
            self._crop_drag_mode == "edge"
            and self._crop_edge_which is not None
            and self._crop_rect_norm is not None
            and not self._view_rect.isEmpty()
        ):
            cur_screen = QPointF(
                float(np.clip(pos.x(), self._view_rect.left(), self._view_rect.right())),
                float(np.clip(pos.y(), self._view_rect.top(), self._view_rect.bottom())),
            )
            cursor_nx, cursor_ny = self._screen_to_norm(cur_screen)
            x1, y1, x2, y2 = self._crop_rect_norm
            min_w = min(_CROP_MIN_SCREEN_PX / self._view_rect.width(), 1.0)
            min_h = min(_CROP_MIN_SCREEN_PX / self._view_rect.height(), 1.0)
            if self._crop_edge_which == "left":
                moved = 0
                new_rect = (float(np.clip(cursor_nx, 0.0, max(0.0, x2 - min_w))), y1, x2, y2)
            elif self._crop_edge_which == "right":
                moved = 2
                new_rect = (x1, y1, float(np.clip(cursor_nx, min(1.0, x1 + min_w), 1.0)), y2)
            elif self._crop_edge_which == "top":
                moved = 1
                new_rect = (x1, float(np.clip(cursor_ny, 0.0, max(0.0, y2 - min_h))), x2, y2)
            else:
                moved = 3
                new_rect = (x1, y1, x2, float(np.clip(cursor_ny, min(1.0, y1 + min_h), 1.0)))
            new_rect = self._resized_on_photo(new_rect, (moved,))
            self._crop_rect_norm = new_rect
            self.crop_rect_changed.emit(*new_rect, False)
            self.update()
            return True

        if self._crop_drag_mode == "move" and self._crop_press_norm is not None and self._crop_orig_rect is not None:
            curr_norm = self._screen_to_norm(pos)
            fine = bool(modifiers & Qt.KeyboardModifier.ShiftModifier)
            sensitivity = 0.5 if fine else 1.0
            dx = (curr_norm[0] - self._crop_press_norm[0]) * sensitivity
            dy = (curr_norm[1] - self._crop_press_norm[1]) * sensitivity
            new_rect = translate_normalized_rect(self._crop_orig_rect, dx, dy)
            if self.state.preview_raw is not None:
                new_rect = slide_crop_on_photo(new_rect, self.state.preview_raw.shape, self.state.config.geometry)
            if any(abs(a - b) > 5e-4 for a, b in zip(new_rect, self._crop_rect_norm or new_rect)):
                self._crop_rect_norm = new_rect
                self.crop_rect_changed.emit(*new_rect, False)
                self.update()
            return True

        if self._tool_mode == ToolMode.STRAIGHTEN and self._straighten_p1 is not None:
            self._straighten_p2 = QPointF(
                float(np.clip(pos.x(), self._view_rect.left(), self._view_rect.right())),
                float(np.clip(pos.y(), self._view_rect.top(), self._view_rect.bottom())),
            )
            self.update()
            return True

        if self._tool_mode == ToolMode.KEYSTONE_LINES and self._keystone_draw_p1 is not None:
            self._keystone_draw_p2 = QPointF(
                float(np.clip(pos.x(), self._view_rect.left(), self._view_rect.right())),
                float(np.clip(pos.y(), self._view_rect.top(), self._view_rect.bottom())),
            )
            self.update()
            return True

        if self._crop_drag_mode == "draw" and self._crop_draw_p1 is not None:
            mx = float(np.clip(pos.x(), self._view_rect.left(), self._view_rect.right()))
            my = float(np.clip(pos.y(), self._view_rect.top(), self._view_rect.bottom()))
            if not self._crop_draw_armed:
                if (QPointF(mx, my) - self._crop_draw_p1).manhattanLength() < _CROP_REDRAW_SLOP_PX:
                    return True
                self._crop_draw_armed = True

            dx = mx - self._crop_draw_p1.x()
            dy = my - self._crop_draw_p1.y()
            target_ratio = self._oriented_target_ratio(dx, dy)
            if target_ratio is None:
                self._crop_draw_p2 = QPointF(mx, my)
            else:
                if abs(dx) > abs(dy) * target_ratio:
                    dx = abs(dy) * target_ratio * (1 if dx >= 0 else -1)
                else:
                    dy = abs(dx) / target_ratio * (1 if dy >= 0 else -1)
                self._crop_draw_p2 = QPointF(self._crop_draw_p1.x() + dx, self._crop_draw_p1.y() + dy)
            self.update()
            return True
        return False

    def paintEvent(self, event) -> None:
        if event.rect().contains(self.rect()):
            self._late_paint.stop()
        painter = QPainter(self)

        parent_bg = getattr(self.parent(), "_bg_color", QColor(THEME.canvas_bg_black))
        gpu = getattr(self.parent(), "gpu_widget", None)
        gpu_live = bool(gpu is not None and gpu.isVisible())
        if not gpu_live:
            painter.fillRect(event.rect(), parent_bg)

        if sys.platform in ("darwin", "win32"):
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
            if not gpu_live:
                painter.fillRect(event.rect(), parent_bg)
            elif gpu.presents_to_screen():
                # The hole reveals only a native surface underneath. Under a bitmap present the
                # frame is in this backing store and the fill wipes it (white canvas on macOS,
                # black on Windows).
                painter.fillRect(event.rect(), Qt.GlobalColor.transparent)
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)

        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        if not self._view_rect.isEmpty():
            if self._qimage:
                painter.drawImage(self._view_rect, self._qimage)

        with self._as_on_screen():
            self._draw_ui(painter)

    @contextmanager
    def _as_on_screen(self) -> Iterator[None]:
        """Paint for the film the canvas shows. The newest one is a draw ahead, and marks for it leave the picture."""
        newest, rect = self.film, self._view_rect
        gpu = getattr(self.parent(), "gpu_widget", None)
        behind = gpu is not None and newest is not None and not rect.isEmpty() and not gpu.presents_to_screen()
        shown = gpu.film_on_screen() if behind else None
        if shown is not None and shown.laid_out_as(newest):
            self.film = shown
            self._view_rect = self._picture_rect(1, 1)
        try:
            yield
        finally:
            self.film, self._view_rect = newest, rect

    def _draw_ui(self, painter: QPainter) -> None:
        content_aligned = self.content_aligned()
        if self._compare_hold_active() and content_aligned and not self.state.test_strip and self._gpu_compare_active():
            self._local_mask_screen_polys = []
            self._local_mask_screen_ctrl = []
            self._draw_compare_hold(painter)
            return
        if getattr(self.parent(), "_gpu_surface_latched", False) and content_aligned and not self.state.test_strip:
            self._local_mask_screen_polys = []
            self._local_mask_screen_ctrl = []
            return
        if self._view_rect.isEmpty():
            return

        gpu_split_clipped = False
        if self._compare_split_active() and content_aligned and self._gpu_compare_active():
            target = self._content_view_rect()
            split_w = self._split_screen_x() - target.left()
            if not target.isEmpty() and split_w > 0.0:
                full_path = QPainterPath()
                full_path.addRect(QRectF(self.rect()))
                before_path = QPainterPath()
                before_path.addRect(QRectF(target.left(), target.top(), split_w, target.height()))
                painter.save()
                painter.setClipPath(full_path.subtracted(before_path))
                gpu_split_clipped = True

        stands_in = self._stands_in()
        visible_rect = self._film_box() if stands_in else self._view_rect

        if (
            self.state.dust_overlay_mode != "off"
            and not self.state.test_strip
            and not self.state.compare_hold
            and not self.state.negative_peek
            and not self.state.flat_peek
            and not self.state.flatfield_peek
            and not self.state.embedded_peek
            and not self._non_export_peek_up()
            and not self.state.canvas_value("splash")
            and not self.state.canvas_value("flat_intent")
        ):
            with self._on_film(painter):
                self._draw_dust_overlay(painter)

        if self._tool_mode == ToolMode.CROP_MANUAL:
            self._draw_crop_tool(painter)

        if self._tool_mode == ToolMode.ANALYSIS_DRAW:
            self._draw_analysis_tool(painter)

        if self._tool_mode in (ToolMode.DMIN_PICK, ToolMode.DMAX_PICK):
            self._draw_bounds_picks(painter)

        if (
            self._buffer_overlay_visible
            and self._buffer_overlay_ratio > 1e-4
            and self._tool_mode not in UNCROPPED_PREVIEW_TOOLS
            and not self.state.canvas_value("crop_preview_full")
        ):
            d = self._content_view_rect()
            margin_w = d.width() * self._buffer_overlay_ratio
            margin_h = d.height() * self._buffer_overlay_ratio
            inner = QRectF(d.x() + margin_w, d.y() + margin_h, d.width() - 2 * margin_w, d.height() - 2 * margin_h)

            painter.setBrush(with_alpha(THEME.mark_shadow, 140))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRect(QRectF(d.x(), d.y(), d.width(), margin_h))
            painter.drawRect(QRectF(d.x(), inner.bottom(), d.width(), margin_h))
            painter.drawRect(QRectF(d.x(), inner.y(), margin_w, inner.height()))
            painter.drawRect(QRectF(inner.right(), inner.y(), margin_w, inner.height()))

            _draw_dashed_frame(painter, inner)

        pan_owned = self._pan_owned()
        if not pan_owned and self._draws_exclusion_brush() and self._retouch_repairs_visible(self._mouse_pos):
            self._draw_brush(painter, THEME.warn_amber)

        if (
            not pan_owned
            and self._tool_mode != ToolMode.NONE
            and self._in_viewport(self._mouse_pos)
            and visible_rect.contains(self._mouse_pos)
        ):
            if self._tool_mode in (ToolMode.DUST_PICK, ToolMode.SCRATCH_PICK) or (
                self._tool_mode == ToolMode.CLONE and not self.state.clone_picking
            ):
                if self._retouch_repairs_visible(self._mouse_pos):
                    self._draw_brush(painter)
            elif self._tool_mode not in _SHAPE_FOR_TOOL and (
                self._tool_mode not in RETOUCH_TOOLS or self._retouch_repairs_visible(self._mouse_pos)
            ):
                pen = QPen(with_alpha(THEME.mark_photo, 80), 1, Qt.PenStyle.DotLine)
                pen.setCosmetic(True)
                painter.setPen(pen)
                painter.drawLine(QPointF(visible_rect.x(), self._mouse_pos.y()), QPointF(visible_rect.right(), self._mouse_pos.y()))
                painter.drawLine(QPointF(self._mouse_pos.x(), visible_rect.top()), QPointF(self._mouse_pos.x(), visible_rect.bottom()))

        if self.state.config.local.masks and (self.state.local_masks_shown or self._tool_mode in _SHAPE_FOR_TOOL):
            with self._on_film(painter):
                self._draw_local_masks(painter)
        else:
            # Hit-testing reads these, so a hidden mask keeps no handle to grab.
            self._local_mask_screen_polys = []
            self._local_mask_screen_ctrl = []
        if self._tool_mode == ToolMode.LOCAL_DRAW:
            self._draw_lasso_in_progress(painter)
        if self._tool_mode in (ToolMode.LOCAL_OVAL, ToolMode.LOCAL_GRADIENT):
            self._draw_shape_in_progress(painter)
        if self._tool_mode in RETOUCH_TOOLS:
            self._draw_placed_heals(painter)
        if self._tool_mode == ToolMode.SCRATCH_LINE and self._retouch_repairs_visible():
            self._draw_line_hover(painter)
        if self._tool_mode == ToolMode.SCRATCH_PICK and self._retouch_repairs_visible():
            self._draw_scratch_in_progress(painter)
        if (
            self._tool_mode in _BRUSH_TOOLS
            and not (self._tool_mode == ToolMode.CLONE and self.state.clone_picking)
            and self._retouch_repairs_visible()
        ):
            self._draw_heal_drag_in_progress(painter)
        if self._tool_mode == ToolMode.CLONE and self._retouch_repairs_visible():
            self._draw_clone_source(painter)
        # Committed patches show with the detection overlay or a retouch tool, where the
        # question "what is the detector doing here" is being asked; a drag always shows.
        if (stands_in or self._retouch_repairs_visible()) and (
            self._exclude_drag_pts
            or (
                self.state.config.retouch.dust_exclusion_strokes
                and (
                    self.state.dust_overlay_mode != "off"
                    or self._tool_mode in (ToolMode.DUST_PICK, ToolMode.SCRATCH_PICK, ToolMode.SCRATCH_LINE)
                )
            )
        ):
            self._draw_dust_exclusions(painter)
        if self._tool_mode == ToolMode.STRAIGHTEN:
            self._draw_straighten_line(painter)
        if self._tool_mode == ToolMode.KEYSTONE_LINES:
            self._draw_keystone_lines_tool(painter)

        # UNCROPPED_PREVIEW_TOOLS show the uncropped frame, where the boxes would not line up. The tool test hides
        # them as the tool opens; crop_preview_full keeps them hidden while that frame is still on screen after it closes.
        content_aligned = self.content_aligned()
        if self.state.test_strip and content_aligned:
            # Takes the content rect over from the zone grid: both would claim it.
            self._draw_test_strip(painter)

        maps = self._shows_print() and not self.state.test_strip
        if maps:
            with self._on_film(painter):
                if self.state.zones_overlay:
                    self._draw_zone_map(painter)
                if self.state.clipping_overlay:
                    self._draw_clipping_overlay(painter)
                # The Zone Overlay draws the spotlight itself, in place of its map.
                if self.state.zone_highlight is not None and not self.state.zones_overlay:
                    self._draw_zone_spotlight(painter, int(self.state.zone_highlight))

        # Pins are content-anchored, so they hide with the strip (whose mosaic
        # replaces the frame) and in the uncropped tool views.
        if self.state.zone_pins and content_aligned and not self.state.test_strip:
            self._draw_zone_pins(painter)

        # Not over the compare baseline: that half has no masks applied, so a map drawn on
        # it marks burns the picture underneath has not had.
        if self.state.printing_notes and maps and not self._compare_split_active():
            self._draw_printing_notes(painter)

        window = None if self._tool_mode == ToolMode.CROP_MANUAL else self._film_box()
        if window is not None and self.film is not None and self.film.paper is None:
            self._dim_around(painter, window)
            _draw_dashed_frame(painter, window)

        if self._rotation_grid_visible:
            self._draw_rotation_grid(painter, self._film_box() or visible_rect)

        if self._crop_preview_visible and self._crop_preview_rect and (window is None or self.film.paper is not None):
            self._draw_crop_preview(painter, window or self._content_view_rect())

        if gpu_split_clipped:
            painter.restore()

        # Keyed off the stashed baseline, not state.compare_mode: the toggle flips before its
        # render lands, and half a split with no before frame is just the edit.
        if self._compare_split_active() and content_aligned:
            self._draw_compare_split(painter)

        # Exclusive with the split above, so the two badges cannot land on each other.
        if (
            self.state.negative_peek
            or self.state.embedded_peek
            or self.state.flat_peek
            or self.state.flatfield_peek
            or self.state.export_size_view
        ):
            self._draw_peek_badge(painter)

        # Last: the glass sits over everything else and claims no content rect, so it stays out
        # of the exclusion ladder above. It is suppressed wherever something else replaced the
        # frame with a *different* QImage than `_qimage` holds (the test strip's mosaic, the raw
        # IR layer), because magnifying `_qimage` there would show pixels that are not on screen.
        if (
            self.state.grain_focuser
            and (self.film is None or self.film.paper is None)
            and not self.state.test_strip
            and self.state.dust_overlay_mode != "ir"
        ):
            self._draw_grain_loupe(painter)

        if self.state.cursor_probe and content_aligned and not self.state.test_strip and self._tool_mode in _PROBE_TOOLS:
            self._draw_cursor_probe(painter)

        # Over everything: the marks above describe the edit, not the baseline.
        if self._compare_hold_active() and content_aligned and not self.state.test_strip:
            self._draw_compare_hold(painter)

    def _film_box(self) -> Optional[QRectF]:
        """Screen rect of the crop in the whole film. The crop tool has its own, ahead of the film's in a drag."""
        if self.film is None:
            return None
        x1, y1, x2, y2 = (self._tool_mode == ToolMode.CROP_MANUAL and self._crop_rect_norm) or self.film.crop
        return QRectF(self._norm_to_screen(x1, y1), self._norm_to_screen(x2, y2))

    def _dim_around(self, painter: QPainter, window: QRectF) -> None:
        """Darken the picture outside `window`. QPainterPath.subtracted() can keep all of it when the two share edges."""
        around = QPainterPath()
        around.addRect(QRectF(self.rect()))
        around.addRect(window)
        painter.save()
        painter.setClipPath(around, Qt.ClipOperation.IntersectClip)
        painter.fillPath(self._shown_area(), with_alpha(THEME.mark_shadow, 180))
        painter.restore()

    def _shown_area(self) -> QPainterPath:
        """What the canvas shows of the picture: the frame, or the turned film."""
        area = QPainterPath()
        if self.film is None:
            area.addRect(self._view_rect)
        else:
            area.addPolygon(QPolygonF([self._norm_to_screen(x, y) for x, y in self.film.shown()]))
            area.closeSubpath()
        return area

    @contextmanager
    def _on_film(self, painter: QPainter) -> Iterator[None]:
        """Marks placed through the uv grid, which a film view has from before its turn. On a print they end at its crop."""
        if self.film is None or self._view_rect.isEmpty():
            yield
            return
        v = self._view_rect
        to_screen = np.array([[v.width(), 0.0, v.x()], [0.0, v.height(), v.y()], [0.0, 0.0, 1.0]])
        m = to_screen @ np.linalg.inv(self.film.to_film) @ np.linalg.inv(to_screen)
        painter.save()
        if self.film.paper is not None:
            painter.setClipRect(self._film_box())
        # QTransform multiplies row vectors.
        painter.setTransform(QTransform(*(float(n) for n in m.T.ravel())), True)
        try:
            yield
        finally:
            painter.restore()

    def _draw_grid(self, painter: QPainter, rect: QRectF, divisions: int, alpha: int) -> None:
        """Even N×N reference grid (interior lines only) across `rect`, screen-aligned."""
        pen = QPen(with_alpha(THEME.mark_photo, alpha), 1, Qt.PenStyle.SolidLine)
        pen.setCosmetic(True)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(pen)
        for f in grid_interior_fractions(divisions):
            x = rect.left() + rect.width() * f
            y = rect.top() + rect.height() * f
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))

    def _draw_rotation_grid(self, painter: QPainter, visible_rect: QRectF) -> None:
        """Dense leveling grid shown while Fine Rot is adjusted (Lightroom-style)."""
        self._draw_grid(painter, visible_rect, _ROTATION_GRID_DIVISIONS, _GRID_ALPHA)

    def _draw_crop_preview(self, painter: QPainter, visible_rect: QRectF) -> None:
        """Reconstructs the raw frame's extent around the already-cropped preview and
        darkens the margin Crop by Default trimmed, an outward twin of the analysis-
        buffer margin draw (that one darkens inward, from an uncropped frame)."""
        if self._crop_preview_rect is None:
            return
        x1, y1, x2, y2 = self._crop_preview_rect
        kw, kh = x2 - x1, y2 - y1
        if kw <= 1e-6 or kh <= 1e-6:
            return
        d = visible_rect
        full_w, full_h = d.width() / kw, d.height() / kh
        full = QRectF(d.left() - full_w * x1, d.top() - full_h * y1, full_w, full_h)

        painter.setBrush(with_alpha(THEME.mark_shadow, 140))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRect(QRectF(full.left(), full.top(), full.width(), d.top() - full.top()))
        painter.drawRect(QRectF(full.left(), d.bottom(), full.width(), full.bottom() - d.bottom()))
        painter.drawRect(QRectF(full.left(), d.top(), d.left() - full.left(), d.height()))
        painter.drawRect(QRectF(d.right(), d.top(), full.right() - d.right(), d.height()))

        _draw_dashed_frame(painter, d)

    def _draw_crop_guides(self, painter: QPainter, rect: QRectF) -> None:
        """Selected composition guide (thirds, phi, spiral, ...) inside the crop rect."""
        shapes = guide_shapes(CropGuide(self.state.crop_guide), rect.width(), rect.height(), self.state.crop_guide_orientation)
        if not shapes:
            return
        pen = QPen(with_alpha(THEME.mark_photo, _GRID_ALPHA), 1, Qt.PenStyle.SolidLine)
        pen.setCosmetic(True)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(pen)
        ox, oy = rect.left(), rect.top()
        for poly in shapes:
            painter.drawPolyline(QPolygonF([QPointF(ox + x, oy + y) for x, y in poly]))

    def _gpu_display_orient(self) -> Tuple[int, bool]:
        gpu = getattr(self.parent(), "gpu_widget", None)
        rot = int(getattr(gpu, "display_rotation", self._gpu_display_rotation)) % 4
        flip_h = bool(getattr(gpu, "display_flip_h", self._gpu_display_flip_h))
        return rot, flip_h

    def _compare_before_qimage(self) -> Optional[QImage]:
        """The stashed baseline frame under the current display transform."""
        buf = self.state.compare_before
        if isinstance(buf, GPUTexture):
            rot, flip_h = self._gpu_display_orient()
            key = (id(buf), self._display_cs, self._monitor_icc_bytes, self._proof, rot, flip_h)
            if self._compare_qimage_cache is not None and self._compare_qimage_cache[0] == key:
                return self._compare_qimage_cache[1]
            try:
                arr = buf.read_rgb()
            except Exception:
                return None
            if rot:
                arr = np.rot90(arr, k=rot)
            if flip_h:
                arr = np.fliplr(arr)
            arr = np.ascontiguousarray(arr)
            img = ImageConverter.to_qimage(arr, self._display_cs, self._monitor_icc_bytes, self._proof)
            self._compare_qimage_cache = (key, img)
            return img
        if not isinstance(buf, np.ndarray):
            return None
        key = (id(buf), self._display_cs, self._monitor_icc_bytes, self._proof)
        if self._compare_qimage_cache is not None and self._compare_qimage_cache[0] == key:
            return self._compare_qimage_cache[1]
        img = ImageConverter.to_qimage(buf, self._display_cs, self._monitor_icc_bytes, self._proof)
        self._compare_qimage_cache = (key, img)
        return img

    def _compare_before_src(self, before: QImage) -> QRectF:
        """The picture inside the baseline frame, so the edit's border or mat cannot shift it."""
        crect = self.state.compare_before_rect
        if crect is not None and crect[2] > 0 and crect[3] > 0:
            off_x, off_y, cw, ch = crect
            raw = self.state.compare_before
            if isinstance(raw, GPUTexture) and raw.width > 0 and raw.height > 0:
                rot, flip_h = self._gpu_display_orient()
                tw, th = raw.width, raw.height
                for _ in range(rot):
                    off_x, off_y, cw, ch, tw, th = off_y, tw - (off_x + cw), ch, cw, th, tw
                if flip_h:
                    off_x = tw - (off_x + cw)
            return QRectF(float(off_x), float(off_y), float(cw), float(ch))
        return QRectF(0.0, 0.0, float(before.width()), float(before.height()))

    def _edit_pending(self) -> bool:
        """The displayed texture holds another render until the next edit frame lands."""
        return bool(getattr(self.parent(), "_compare_awaiting_edit", False))

    def _compare_hold_active(self) -> bool:
        parent = self.parent()
        if parent is not None and hasattr(parent, "hold_latched"):
            return bool(parent.hold_latched())
        return self.state.compare_hold

    def _gpu_compare_active(self) -> bool:
        parent = self.parent()
        if self._edit_pending() and not self._compare_hold_active():
            return False
        gpu = getattr(parent, "gpu_widget", None)
        return bool(gpu is not None and gpu.isVisible() and isinstance(self.state.compare_before, GPUTexture))

    def _compare_hold_target_rect(self) -> QRectF:
        before = self.state.compare_before
        if self._gpu_compare_active() and isinstance(before, GPUTexture) and (not self._current_size or self._edit_pending()):
            rot, flip_h = self._gpu_display_orient()
            bw, bh = before.width, before.height
            crect = self.state.compare_before_rect
            if crect is not None and bw > 0 and bh > 0:
                off_x, off_y, cw, ch = crect
                tw, th = bw, bh
                for _ in range(rot):
                    off_x, off_y, cw, ch, tw, th = off_y, tw - (off_x + cw), ch, cw, th, tw
                if flip_h:
                    off_x = tw - (off_x + cw)
                crect = (off_x, off_y, cw, ch)
            if rot % 2 == 1:
                bw, bh = bh, bw
            vrect = self._view_rect_for_size(bw, bh)
            if crect is None or vrect.isEmpty() or bw <= 0 or bh <= 0:
                return vrect
            off_x, off_y, cw, ch = crect
            if cw <= 0 or ch <= 0 or (off_x, off_y, cw, ch) == (0, 0, bw, bh):
                return vrect
            sx, sy = vrect.width() / bw, vrect.height() / bh
            return QRectF(vrect.x() + off_x * sx, vrect.y() + off_y * sy, cw * sx, ch * sy)
        return self._content_view_rect()

    def _draw_compare_hold(self, painter: QPainter) -> None:
        """The baseline over the whole picture while the compare key is held."""
        target = self._compare_hold_target_rect()
        if target.isEmpty():
            return
        if not self._gpu_compare_active():
            before = self._compare_before_qimage()
            if before is None:
                return
            painter.drawImage(target, before, self._compare_before_src(before))
        draw_view_badge(
            painter, self.state.compare_reference_label or tr("BEFORE"), target.left() + THEME.space_xl, target.top() + THEME.space_xl
        )

    def _split_screen_x(self) -> float:
        rect = self._content_view_rect()
        return rect.x() + float(np.clip(self.state.compare_split, 0.0, 1.0)) * rect.width()

    def _compare_split_active(self) -> bool:
        if self._edit_pending():
            return False
        return self.state.compare_mode and isinstance(self.state.compare_before, (np.ndarray, GPUTexture))

    def _draw_compare_split(self, painter: QPainter) -> None:
        """Baseline frame left of the divider, the edit right of it.

        Each half is mapped through its own content rect, so a border or mat on the edit —
        which the baseline never has — cannot shift the picture across the divider.
        """
        target = self._content_view_rect()
        if target.isEmpty():
            return

        x = self._split_screen_x()
        if not self._gpu_compare_active():
            before = self._compare_before_qimage()
            if before is None:
                return
            src = self._compare_before_src(before)
            painter.save()
            painter.setClipRect(QRectF(target.left(), target.top(), x - target.left(), target.height()))
            painter.drawImage(target, before, src)
            painter.restore()

        pen = QPen(with_alpha(THEME.mark_photo, 210), 1.0)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(with_alpha(THEME.mark_shadow, 150))
        painter.drawLine(QPointF(x, target.top()), QPointF(x, target.bottom()))

        centre = QPointF(x, target.center().y())
        painter.drawEllipse(centre, _SPLIT_HANDLE_PX, _SPLIT_HANDLE_PX)
        painter.setPen(with_alpha(THEME.mark_photo, 230))
        knob = QRectF(centre.x() - _SPLIT_HANDLE_PX, centre.y() - _SPLIT_HANDLE_PX, 2 * _SPLIT_HANDLE_PX, 2 * _SPLIT_HANDLE_PX)
        painter.drawText(knob, Qt.AlignmentFlag.AlignCenter, "◂▸")

        before_text = self.state.compare_reference_label or tr("BEFORE")
        if x - target.left() > max(92.0, view_badge_width(painter, before_text) + 2 * THEME.space_xl):
            draw_view_badge(painter, before_text, target.left() + THEME.space_xl, target.top() + THEME.space_xl)
        if target.right() - x > 92:
            after = tr("AFTER")
            draw_view_badge(
                painter, after, target.right() - THEME.space_xl - view_badge_width(painter, after), target.top() + THEME.space_xl
            )

    def _draw_peek_badge(self, painter: QPainter) -> None:
        """Name the peek on the canvas. Otherwise only the toolbar says the view is on."""
        if self.state.negative_peek:
            text = tr("NEGATIVE")
        elif self.state.embedded_peek:
            text = tr("EMBEDDED")
        elif self.state.flatfield_peek:
            text = tr("FLAT FIELD")
        elif self.state.export_size_view:
            text = tr("EXPORT SIZE") if self.state.canvas_value("export_view") else tr("EXPORT SIZE · RENDERING")
        else:
            text = tr("FLAT SCAN")
        rect = self._content_view_rect()
        if rect.isEmpty():
            return
        draw_view_badge(painter, text, rect.left() + THEME.space_xl, rect.top() + THEME.space_xl)

    def refresh_brush_cursor(self, previous_size: Optional[float] = None) -> None:
        """Repaint only the cursor brush footprint (and clone reticle) unless a stroke is live."""
        if self._scratch_pts or self._heal_drag_pts or self._exclude_drag_pts:
            self.update()
            return
        r = self._brush_screen_radius(self.state.config.retouch.manual_dust_size)
        if previous_size is not None:
            r = max(r, self._brush_screen_radius(previous_size))
        pad = r + 4.0
        self.update(QRectF(self._mouse_pos.x() - pad, self._mouse_pos.y() - pad, pad * 2.0, pad * 2.0).toAlignedRect())
        if self._tool_mode == ToolMode.CLONE:
            src_pt = self._clone_source_screen()
            if src_pt is not None:
                self.update(QRectF(src_pt.x() - pad, src_pt.y() - pad, pad * 2.0, pad * 2.0).toAlignedRect())

    def _draw_brush(self, painter: QPainter, fill: Optional[str] = None) -> None:
        radius = self._brush_screen_radius(self.state.config.retouch.manual_dust_size)

        painter.setBrush(Qt.BrushStyle.NoBrush)
        pen = QPen(QColor(THEME.mark_photo), 1.0, Qt.PenStyle.SolidLine)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.drawEllipse(self._mouse_pos, radius, radius)

        mark = QColor(fill or THEME.mark_photo)
        mark.setAlpha(60)
        painter.setBrush(mark)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(self._mouse_pos, radius, radius)

    def _brush_screen_radius(self, size: float) -> float:
        """A heal's footprint is a fraction of the whole source frame, not of the crop."""
        scale = self._screen_per_raw_px()
        h_raw, w_raw = self.state.original_res
        if scale is None:
            rect = self._content_view_rect()
            return (size / (2.0 * HEAL_SIZE_REF)) * max(rect.width(), rect.height())
        return (size / (2.0 * HEAL_SIZE_REF)) * max(w_raw, h_raw) * scale

    def _screen_per_raw_px(self) -> Optional[float]:
        """Screen pixels per source pixel, read off the uv grid of the shown render."""
        with self.state.metrics_lock:
            uv = self.state.last_metrics.get("uv_grid")
        h_raw, w_raw = self.state.original_res
        rect = self._content_view_rect()
        if uv is None or uv.ndim != 3 or uv.shape[1] < 2 or not (h_raw and w_raw) or rect.isEmpty():
            return None
        row = uv.shape[0] // 2
        du, dv = (uv[row, 1] - uv[row, 0])[:2]
        raw_per_grid = float(np.hypot(du * w_raw, dv * h_raw))
        if raw_per_grid <= 0.0:
            return None
        return rect.width() / uv.shape[1] / raw_per_grid

    def _preview_curve_path(self, pts: List[QPointF]) -> QPainterPath:
        """Smoothed path through the placed points plus the live cursor."""
        scr = [(p.x(), p.y()) for p in pts]
        live = (
            not self._pan_owned() and self._retouch_repairs_visible(self._mouse_pos)
            if self._tool_mode == ToolMode.SCRATCH_PICK
            else self._in_viewport(self._mouse_pos) and self._content_view_rect().contains(self._mouse_pos)
        )
        if live:
            scr.append((self._mouse_pos.x(), self._mouse_pos.y()))
        if len(scr) >= 3:
            scr = smooth_polyline(scr, closed=False)
        path = QPainterPath(QPointF(*scr[0]))
        for x, y in scr[1:]:
            path.lineTo(QPointF(x, y))
        return path

    def _draw_scratch_in_progress(self, painter: QPainter) -> None:
        if not self._scratch_pts:
            return
        width = max(1.5, 2.0 * self._brush_screen_radius(self.state.config.retouch.manual_dust_size))

        band = QColor(THEME.mark_photo)
        band.setAlpha(60)
        pen = QPen(band, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        path = self._preview_curve_path(self._scratch_pts)
        painter.drawPath(path)

        centerline = QPen(QColor(THEME.mark_photo), 1.0, Qt.PenStyle.SolidLine)
        centerline.setCosmetic(True)
        painter.setPen(centerline)
        painter.drawPath(path)
        painter.setBrush(with_alpha(THEME.mark_photo, 180))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(self._scratch_pts[0], 3.0, 3.0)

    @staticmethod
    def _heal_region_path(pts: List[QPointF], radius: float) -> QPainterPath:
        """Smooth round-capped capsule of `pts` with half-width `radius`."""
        r = max(1.0, radius)
        deduped: List[QPointF] = []
        for pt in pts:
            if not deduped or math.hypot(pt.x() - deduped[-1].x(), pt.y() - deduped[-1].y()) > 1e-3:
                deduped.append(pt)
        if len(deduped) <= 1:
            region = QPainterPath()
            if deduped:
                region.addEllipse(deduped[0], r, r)
            return region
        spine = QPainterPath(deduped[0])
        for pt in deduped[1:]:
            spine.lineTo(pt)
        stroker = QPainterPathStroker()
        stroker.setWidth(2.0 * r)
        stroker.setCapStyle(Qt.PenCapStyle.RoundCap)
        stroker.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        region = stroker.createStroke(spine)
        region.setFillRule(Qt.FillRule.WindingFill)
        return region

    def _clone_source_screen(self) -> Optional[QPointF]:
        """The Clone source on screen: the cursor while picking, the picked source, or the brush plus the offset."""
        if self.state.clone_picking:
            return self._mouse_pos if not self._pan_owned() and self._retouch_repairs_visible(self._mouse_pos) else None
        with self.state.metrics_lock:
            uv_grid = self.state.last_metrics.get("uv_grid")
        source, offset = self.state.clone_source, self.state.clone_offset
        if uv_grid is None or (source is None and offset is None):
            return None
        if offset is None and source is not None and self._heal_drag_pts:
            start = self._map_to_image_coords(self._heal_drag_pts[0])
            if start is not None:
                rx, ry = CoordinateMapping.map_click_to_raw(start[0], start[1], uv_grid)
                offset = (source[0] - rx, source[1] - ry)
        if offset is None:
            assert source is not None
            return self._raw_to_screen(source[0], source[1], uv_grid)
        if self._pan_owned() or not self._retouch_repairs_visible(self._mouse_pos):
            return None
        here = self._map_to_image_coords(self._mouse_pos)
        if here is None:
            return None
        rx, ry = CoordinateMapping.map_click_to_raw(here[0], here[1], uv_grid)
        return self._raw_to_screen(rx + offset[0], ry + offset[1], uv_grid)

    def _draw_clone_source(self, painter: QPainter) -> None:
        center = self._clone_source_screen()
        if center is None:
            return
        radius = self._brush_screen_radius(self.state.config.retouch.manual_dust_size)
        pen = QPen(QColor(THEME.mark_photo), 1.0, Qt.PenStyle.DashLine)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(center, radius, radius)
        arm = min(radius, 6.0)
        painter.drawLine(QPointF(center.x() - arm, center.y()), QPointF(center.x() + arm, center.y()))
        painter.drawLine(QPointF(center.x(), center.y() - arm), QPointF(center.x(), center.y() + arm))

    def _draw_heal_drag_in_progress(self, painter: QPainter) -> None:
        """Translucent mask of the area being painted with the heal tool (click-drag)."""
        if len(self._heal_drag_pts) < 2:
            return
        radius = max(1.5, self._brush_screen_radius(self.state.config.retouch.manual_dust_size))
        fill = QColor(THEME.mark_photo)
        fill.setAlpha(60)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(fill)
        painter.drawPath(self._heal_region_path(self._heal_drag_pts, radius))

    def _draw_dust_exclusions(self, painter: QPainter) -> None:
        """Bands held back from optical removal: the committed strokes, plus the one under a
        right-drag in progress. Each stroke fills as one region, so its own dabs do not
        composite into a chain of darker blobs."""
        conf = self.state.config.retouch
        fill = QColor(THEME.warn_amber)
        fill.setAlpha(60)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(fill)

        if conf.dust_exclusion_strokes:
            with self.state.metrics_lock:
                uv_grid = self.state.last_metrics.get("uv_grid")
            if uv_grid is not None:
                with self._on_film(painter):
                    for points, size in conf.dust_exclusion_strokes:
                        screen_pts = [self._raw_to_screen(px, py, uv_grid) for px, py in points]
                        self._fill_brush_band(painter, screen_pts, max(1.5, self._brush_screen_radius(size)))

        if self._exclude_drag_pts:
            self._fill_brush_band(painter, self._exclude_drag_pts, max(1.5, self._brush_screen_radius(conf.manual_dust_size)))
        painter.setBrush(Qt.BrushStyle.NoBrush)

    def _fill_brush_band(self, painter: QPainter, pts: List[QPointF], radius: float) -> None:
        """The swept band of a brush path, smoothed past two points like the mask is."""
        if len(pts) == 1:
            painter.drawEllipse(pts[0], radius, radius)
            return
        if len(pts) >= 3:
            pts = [QPointF(x, y) for x, y in smooth_polyline([(p.x(), p.y()) for p in pts], closed=False)]
        painter.drawPath(self._heal_region_path(pts, radius))

    def _hold_level_line(self) -> None:
        if self._straighten_p1 is not None:
            self.level_line_held.emit()
            QTimer.singleShot(_KEEP_READY_MS, self._hold_level_line)

    def _draw_straighten_line(self, painter: QPainter) -> None:
        """Reference line being dragged with the straighten tool, plus a badge
        previewing the correction (display convention: positive = clockwise)."""
        if self._straighten_p1 is None or self._straighten_p2 is None:
            return
        p1, p2 = self._straighten_p1, self._straighten_p2

        pen = QPen(QColor(THEME.mark_photo), 1.5, Qt.PenStyle.SolidLine)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawLine(p1, p2)
        painter.setBrush(with_alpha(THEME.mark_photo, 200))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(p1, 3.0, 3.0)
        painter.drawEllipse(p2, 3.0, 3.0)

        dx, dy = p2.x() - p1.x(), p2.y() - p1.y()
        if math.hypot(dx, dy) < 8.0:
            return
        delta = straighten_delta_degrees(dx, dy)
        vertical = abs(abs(math.degrees(math.atan2(dy, dx))) - 90.0) < 45.0
        label = tr("Plumb {value:+.2f}°", value=-delta) if vertical else tr("Level {value:+.2f}°", value=-delta)
        mid = QPointF((p1.x() + p2.x()) / 2.0, (p1.y() + p2.y()) / 2.0)
        badge = QRectF(mid.x() - 52, mid.y() - 26, 104, 22)
        painter.setBrush(with_alpha(THEME.mark_shadow, 170))
        painter.drawRoundedRect(badge, THEME.radius_md, THEME.radius_md)
        painter.setPen(QColor(THEME.mark_photo))
        painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, label)

    def _classify_keystone_edge(self, p1: QPointF, p2: QPointF) -> str:
        dx, dy = p2.x() - p1.x(), p2.y() - p1.y()
        vertical = abs(abs(math.degrees(math.atan2(dy, dx))) - 90.0) < 45.0
        rect = self._content_view_rect()
        mid = QPointF((p1.x() + p2.x()) / 2.0, (p1.y() + p2.y()) / 2.0)
        if vertical:
            return "left" if mid.x() < rect.center().x() else "right"
        return "top" if mid.y() < rect.center().y() else "bottom"

    def _draw_keystone_lines_tool(self, painter: QPainter) -> None:
        labels = {"left": tr("Left"), "right": tr("Right"), "top": tr("Top"), "bottom": tr("Bottom")}
        # A placed line sits on a dark under-line; the one being drawn is bare.
        shadow_pen = QPen(with_alpha(THEME.mark_shadow, 160), 3.5, Qt.PenStyle.SolidLine)
        shadow_pen.setCosmetic(True)
        mark_pen = QPen(QColor(THEME.mark_photo), 1.5, Qt.PenStyle.SolidLine)
        mark_pen.setCosmetic(True)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for name, (p1, p2) in self._keystone_lines.items():
            painter.setPen(shadow_pen)
            painter.drawLine(p1, p2)
            painter.setPen(mark_pen)
            painter.drawLine(p1, p2)
            mid = QPointF((p1.x() + p2.x()) / 2.0, (p1.y() + p2.y()) / 2.0)
            badge = QRectF(mid.x() - 26.0, mid.y() - 11.0, 52.0, 20.0)
            painter.setBrush(with_alpha(THEME.mark_shadow, 170))
            painter.drawRoundedRect(badge, THEME.radius_md, THEME.radius_md)
            painter.setPen(QColor(THEME.mark_photo))
            painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, labels[name])
            painter.setPen(mark_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)

        if self._keystone_draw_p1 is None or self._keystone_draw_p2 is None:
            return
        p1, p2 = self._keystone_draw_p1, self._keystone_draw_p2
        white_pen = QPen(QColor(THEME.mark_photo), 1.5, Qt.PenStyle.SolidLine)
        white_pen.setCosmetic(True)
        painter.setPen(white_pen)
        painter.drawLine(p1, p2)
        painter.setBrush(with_alpha(THEME.mark_photo, 200))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(p1, 3.0, 3.0)
        painter.drawEllipse(p2, 3.0, 3.0)
        painter.setBrush(Qt.BrushStyle.NoBrush)

    def _content_host_buffer(self) -> Optional[np.ndarray]:
        """The displayed frame's image content as NumPy, border padding cut away."""
        src = self._host_buffer()
        if src is not None and self._content_rect is not None:
            ox, oy, cw, ch = self._content_rect
            src = src[oy : oy + ch, ox : ox + cw]
        return src

    def _scope_lut(self) -> Optional[np.ndarray]:
        """The proof the Analysis scopes binned this frame through (Proof Scopes), else None."""
        lut = self.state.last_metrics.get("scope_lut")
        return lut if isinstance(lut, np.ndarray) else None

    def _content_scope_buffer(self) -> Optional[np.ndarray]:
        """The frame the zone and clipping washes read: proofed while the scopes are, so they agree."""
        src = self._content_host_buffer()
        lut = self._scope_lut()
        if src is None or lut is None:
            return src
        from negpy.infrastructure.display.icc_lut import apply_lut_f32

        return apply_lut_f32(np.ascontiguousarray(src[..., :3]), lut)

    def _frame_wash(self, key: tuple, build) -> Optional[QImage]:
        if key not in self._frame_washes:
            src = self._content_scope_buffer()
            self._frame_washes[key] = None if src is None else build(src)
        return self._frame_washes[key]

    def _draw_clipping_overlay(self, painter: QPainter) -> None:
        """Pixels at paper black and paper white, in the Color vision pair."""
        shadow, highlight = palette_for(self.state.color_vision).pair

        def build(src: np.ndarray) -> Optional[QImage]:
            masks = clip_masks(src, limits=paper_limits(self._scope_lut()))
            if masks is None:
                return None
            low, high = masks
            return _tint_qimage([(low, QColor(shadow)), (high, QColor(highlight))], _CLIP_WASH_ALPHA)

        img = self._frame_wash(("clip", shadow, highlight), build)
        if img is not None:
            painter.drawImage(self._content_view_rect(), img)

    def _zone_map_field(self) -> Optional[np.ndarray]:
        if self._zone_field is None:
            src = self._content_scope_buffer()
            self._zone_field = None if src is None else zone_field(src)
            if self._zone_field is not None:
                self._zone_anchors = zone_anchors(self._zone_field)
                self.zone_shares_changed.emit(zone_shares(self._zone_field))
        return self._zone_field

    def _zone_map_image(self, zones: np.ndarray) -> QImage:
        colors = zone_colors(self.state.zones_style, self.state.color_vision)
        key = (id(zones), self.state.zones_style, self.state.color_vision)
        if self._zone_image is None or self._zone_image[0] != key:
            lut = np.array([(c.red() * a // 255, c.green() * a // 255, c.blue() * a // 255, a) for c, a in colors], np.uint8)
            rgba = np.ascontiguousarray(lut[zones])
            h, w = zones.shape
            img = QImage(rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888_Premultiplied).copy()
            self._zone_image = (key, img)
        return self._zone_image[1]

    def _zone_outline(self, zones: np.ndarray, zone: int) -> List[QPolygonF]:
        if zone not in self._zone_outlines:
            mask = np.ascontiguousarray(zones == zone, dtype=np.uint8)
            self._zone_outlines[zone] = [
                QPolygonF([QPointF(float(x) + 0.5, float(y) + 0.5) for x, y in c])
                for c in negpy_core.contour_outlines(mask, float(_ZONE_OUTLINE_MIN_AREA), 1.0)
            ]
        return self._zone_outlines[zone]

    def _draw_zone_map(self, painter: QPainter) -> None:
        """Adams zones over the content, as a False Color tint or a Zone Map of gray steps.
        Hovering the frame outlines the pointer's zone; a highlighted zone (a legend or strip
        cell under the pointer) is shown alone.

        ponytail: the field is built once per frame at ZONE_FIELD_MAX_EDGE, so deep zoom
        shows its pixels. Rebuild from the visible sub-rect if that ever matters."""
        if self.state.zone_highlight is not None:
            self._draw_zone_spotlight(painter, int(self.state.zone_highlight))
            return
        zones = self._zone_map_field()
        rect = self._content_view_rect()
        if zones is None or rect.isEmpty():
            return
        grid = self.state.zones_style == "grid"
        if grid:
            self._draw_zone_grid(painter)
        else:
            painter.drawImage(rect, self._zone_map_image(zones))
        if self._zone_hover is not None:
            self._draw_zone_outline(painter, zones, rect, self._zone_hover)
        if grid:
            return

        h, w = zones.shape
        sx, sy = rect.width() / w, rect.height() / h
        painter.save()
        painter.setFont(_overlay_label_font(painter))
        for x, y, zone, inset in self._zone_anchors:
            if inset * min(sx, sy) < _ZONE_LABEL_MIN_INSET_PX:
                continue
            at = QPointF(rect.x() + (x + 0.5) * sx, rect.y() + (y + 0.5) * sy)
            cell = QRectF(at.x() - 40.0, at.y() - 20.0, 80.0, 40.0)
            label = zone_roman(float(zone))
            # Drop shadow first, or white numerals vanish against a light zone.
            painter.setPen(with_alpha(THEME.mark_shadow, 160))
            painter.drawText(cell.translated(1.0, 1.0), Qt.AlignmentFlag.AlignCenter, label)
            painter.setPen(with_alpha(THEME.mark_photo, 235))
            painter.drawText(cell, Qt.AlignmentFlag.AlignCenter, label)
        painter.restore()

    def _draw_zone_grid(self, painter: QPainter) -> None:
        """Adams-zone map over the image content: a fixed grid whose internal edges are
        drawn only where the zone changes, so neighbouring cells of the same zone merge
        into one region carrying a single numeral. Paper black (0) and paper white (X)
        take the Color vision pair.

        ponytail: the grid is image-space, built once per render, so it scales with zoom
        instead of reflowing under the cursor while panning; zoom deep enough and you're
        inside one cell. Rebuild from the visible sub-rect if that ever matters."""
        if self._zone_cells is None:
            src = self._content_host_buffer()
            if src is None:
                return
            self._zone_cells = zone_grid(src)
            if self._zone_cells is None:
                return
            self._zone_labels = zone_region_labels(self._zone_cells)

        zones = self._zone_cells
        rows, cols = zones.shape
        rect = self._content_view_rect()
        cw = rect.width() / cols
        ch = rect.height() / rows

        edges: List[QLineF] = []
        for r in range(rows):
            y0, y1 = rect.y() + r * ch, rect.y() + (r + 1) * ch
            for c in range(1, cols):
                if zones[r, c] != zones[r, c - 1]:
                    x = rect.x() + c * cw
                    edges.append(QLineF(QPointF(x, y0), QPointF(x, y1)))
        for r in range(1, rows):
            y = rect.y() + r * ch
            for c in range(cols):
                if zones[r, c] != zones[r - 1, c]:
                    x0 = rect.x() + c * cw
                    edges.append(QLineF(QPointF(x0, y), QPointF(x0 + cw, y)))

        painter.setBrush(Qt.BrushStyle.NoBrush)
        for color, width in (
            (with_alpha(THEME.mark_shadow, _ZONE_LINE_SHADOW_ALPHA), 3.5),
            (with_alpha(THEME.mark_photo, _ZONE_LINE_ALPHA), 1.5),
        ):
            pen = QPen(color, width)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.drawRect(rect)
            painter.drawLines(edges)

        if min(cw, ch) < _ZONE_LABEL_MIN_PX:
            return
        widget_rect = QRectF(self.rect())
        label_white = with_alpha(THEME.mark_photo, 230)
        clip_shadow, clip_highlight = palette_for(self.state.color_vision).pair
        clip_colors = {0: QColor(clip_shadow), 10: QColor(clip_highlight)}
        shadow = with_alpha(THEME.mark_shadow, 160)
        painter.save()
        painter.setFont(_overlay_label_font(painter))
        for col, row, zone in self._zone_labels:
            cell = QRectF(rect.x() + col * cw, rect.y() + row * ch, cw, ch)
            if not widget_rect.intersects(cell):
                continue
            label = zone_roman(float(zone))
            # Drop shadow first, or white numerals vanish against a blown highlight.
            painter.setPen(shadow)
            painter.drawText(cell.translated(1.0, 1.0), Qt.AlignmentFlag.AlignCenter, label)
            painter.setPen(clip_colors.get(zone, label_white))
            painter.drawText(cell, Qt.AlignmentFlag.AlignCenter, label)
        painter.restore()

    def _draw_zone_outline(self, painter: QPainter, zones: np.ndarray, rect: QRectF, zone: int) -> None:
        h, w = zones.shape
        painter.save()
        painter.translate(rect.topLeft())
        painter.scale(rect.width() / w, rect.height() / h)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for color, width in ((with_alpha(THEME.mark_shadow, _ZONE_LINE_SHADOW_ALPHA), 3.0), (with_alpha(THEME.mark_photo, 235), 1.5)):
            pen = QPen(color, width)
            pen.setCosmetic(True)
            painter.setPen(pen)
            for poly in self._zone_outline(zones, zone):
                painter.drawPolygon(poly)
        painter.restore()

    def _draw_zone_spotlight(self, painter: QPainter, zone: int) -> None:
        """One zone shown alone, the rest dimmed: what hovering a zone strip or legend cell does,
        with the Zone Overlay up or not."""
        zones = self._zone_map_field()
        rect = self._content_view_rect()
        if zones is None or rect.isEmpty():
            return
        dim = self._frame_wash(
            ("zone_spot", zone), lambda _src: _tint_qimage([(zones != zone, QColor(THEME.mark_shadow))], _ZONE_SPOT_DIM_ALPHA)
        )
        if dim is not None:
            painter.drawImage(rect, dim)
        self._draw_zone_outline(painter, zones, rect, zone)

    def _set_zone_hover(self, zone: Optional[int]) -> None:
        if zone != self._zone_hover:
            self._zone_hover = zone
            self.zone_pointer_changed.emit(zone)

    def _update_zone_hover(self, pos: QPointF) -> None:
        """The zone of the frame under the pointer, or None off the frame."""
        zone = None
        zones = self._zone_field
        rect = self._content_view_rect()
        if zones is not None and rect.contains(pos):
            h, w = zones.shape
            x = min(w - 1, int((pos.x() - rect.x()) / rect.width() * w))
            y = min(h - 1, int((pos.y() - rect.y()) / rect.height() * h))
            zone = int(zones[y, x])
        self._set_zone_hover(zone)

    def _draw_zone_pins(self, painter: QPainter) -> None:
        """Zone-placement pins: a numbered ring per probed spot with its caption."""
        for i, (pin, p) in enumerate(zip(self.state.zone_pins, self._zone_pin_screen_points())):
            color = QColor(PIN_COLORS[i]) if i < len(PIN_COLORS) else with_alpha(THEME.mark_photo, 230)
            radius = _PIN_RADIUS_PX + (2.0 if i == self._pin_drag_index else 0.0)
            draw_point_mark(painter, p, zone_pin_caption(i, pin), color, radius)

    def _draw_bounds_picks(self, painter: QPainter) -> None:
        """Where Dmin and Dmax were picked, while either pick tool shows the uncropped frame."""
        proc, rect = self.state.config.process, self._content_view_rect()
        for at, label in ((proc.manual_dmin_at, tr("Dmin")), (proc.manual_dmax_at, tr("Dmax"))):
            if at is not None and not rect.isEmpty():
                p = QPointF(rect.x() + at[0] * rect.width(), rect.y() + at[1] * rect.height())
                draw_point_mark(painter, p, label, QColor(THEME.mark_photo))

    def _on_shown_picture(self, pos: QPointF) -> Optional[Tuple[float, float]]:
        """`pos` in the 0..1 coordinates of the picture on the canvas, or None when it is off it."""
        v = self._view_rect
        if v.isEmpty():
            return None
        x, y = (pos.x() - v.x()) / v.width(), (pos.y() - v.y()) / v.height()
        if self.film is not None:
            x, y = self.film.on_film(x, y)
        return (x, y) if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 else None

    def _draw_grain_loupe(self, painter: QPainter) -> None:
        """The darkroom grain magnifier: a circular window at the cursor showing the frame's
        export pixels 1:1 on device pixels, with an acutance figure so sharpness is a number.

        Samples under the canvas's own display transform, applied exactly once: a second pass
        would double-proof it. Until the export render for this edit lands, it magnifies the
        canvas frame at `_LOUPE_PREVIEW_MAG` and the badge says so.
        """
        rect = self._content_view_rect()
        on_picture = self._on_shown_picture(self._mouse_pos)
        if rect.isEmpty() or not self._in_viewport(self._mouse_pos) or on_picture is None:
            return
        mx, my = self._mouse_pos.x(), self._mouse_pos.y()
        export_side = 2.0 * _LOUPE_RADIUS_PX * self.devicePixelRatioF()
        view = self.state.export_view
        # Export pixels stand in only for the print: a peek or the uncropped tool view is another frame.
        on_print = self.state.peek_frame is None and not self.state.canvas_value("crop_preview_full")
        shows_export = bool(self.state.canvas_value("export_view"))
        on_canvas = QRectF(self._view_rect)
        if shows_export or view is None or not on_print:
            img, buf = self._host_qimage(), self._host_buffer()
            if img is None:
                return
            if shows_export:
                side, tail = export_side, tr("export {width} × {height} px", width=img.width(), height=img.height())
            else:
                side = 2.0 * _LOUPE_RADIUS_PX / _LOUPE_PREVIEW_MAG
                tail = tr("rendering export…") if on_print else tr("preview res")
            # Buffer px per screen px: the loupe works in buffer space, not content space.
            scale = img.width() / self._view_rect.width()
            src = loupe_src_rect(img.width(), img.height(), on_picture[0] * img.width(), on_picture[1] * img.height(), side)
            if self.film is not None and buf is not None and self.film.vignette[0] != 0.0:
                # The vignette moves on the film with each step of a drag, so only the pixels near the glass get it.
                (w, h), pad = (img.width(), img.height()), int(side)
                left, top = max(0, int(src.x()) - pad), max(0, int(src.y()) - pad)
                near = buf[top : int(src.bottom()) + pad, left : int(src.right()) + pad]
                buf = np.ascontiguousarray(self.film.vignetted_part(near, left, top, (w, h)))
                img = ImageConverter.to_qimage(buf, self._display_cs, self._monitor_icc_bytes, self._proof)
                sx, sy = on_canvas.width() / w, on_canvas.height() / h
                on_canvas = QRectF(on_canvas.x() + left * sx, on_canvas.y() + top * sy, img.width() * sx, img.height() * sy)
                src.translate(-left, -top)
        else:
            buf = view["buffer"]
            h, w = buf.shape[:2]
            cx, cy = export_loupe_center((mx - rect.x()) / rect.width(), (my - rect.y()) / rect.height(), view["content_rect"], w, h)
            src = loupe_src_rect(w, h, cx, cy, export_side)
            x0, y0 = int(src.x()), int(src.y())
            patch = np.ascontiguousarray(buf[y0 : y0 + int(src.height()), x0 : x0 + int(src.width())])
            img = ImageConverter.to_qimage(patch, self._display_cs, self._monitor_icc_bytes, self._proof)
            src = QRectF(0.0, 0.0, img.width(), img.height())
            buf = patch
            tail = tr("export {width} × {height} px", width=w, height=h)
        dest = QRectF(mx - _LOUPE_RADIUS_PX, my - _LOUPE_RADIUS_PX, 2.0 * _LOUPE_RADIUS_PX, 2.0 * _LOUPE_RADIUS_PX)

        painter.save()
        clip = QPainterPath()
        clip.addEllipse(dest)
        painter.setClipPath(clip)
        # Nearest neighbour on purpose: running out of data must look like it. Smoothing would
        # invent grain that is not in the scan.
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        if self.film is None:
            painter.drawImage(dest, img, src)
        else:
            painter.translate(self._mouse_pos)
            painter.scale(dest.width() * scale / side, dest.width() * scale / side)
            painter.translate(-self._mouse_pos)
            with self._on_film(painter):
                painter.drawImage(on_canvas, img)
        painter.restore()

        pen = QPen(with_alpha(THEME.mark_photo, 200), 1.5)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(dest)

        acutance = 0.0
        if buf is not None:
            x0, y0 = int(src.x()), int(src.y())
            acutance = loupe_acutance(buf[y0 : y0 + int(src.height()), x0 : x0 + int(src.width())])
        label = tr("acutance {acutance:.1f} · {detail}", acutance=acutance, detail=tail)

        badge_w = painter.fontMetrics().horizontalAdvance(label) + 2 * THEME.space_lg
        badge = QRectF(dest.center().x() - badge_w / 2.0, dest.bottom() + 6.0, badge_w, _LOUPE_BADGE_H)
        painter.setBrush(with_alpha(THEME.mark_shadow, 170))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(badge, THEME.radius_md, THEME.radius_md)
        painter.setPen(with_alpha(THEME.mark_photo, 245))
        painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, label)

    def _draw_cursor_probe(self, painter: QPainter) -> None:
        """The densitometer reading in a chip beside the pointer, past the loupe when that is up."""
        reading = self._probe_reading
        if reading is None or not self._content_view_rect().contains(self._mouse_pos):
            return
        zone_line, dd_line = probe_lines(reading)
        fm = painter.fontMetrics()
        pad = THEME.space_lg
        w = max(fm.horizontalAdvance(zone_line), fm.horizontalAdvance(dd_line)) + 2 * pad
        h = 2 * fm.height() + 2 * THEME.space_sm
        offset = _LOUPE_RADIUS_PX + THEME.space_lg if self.state.grain_focuser else _PROBE_OFFSET_PX
        x = self._mouse_pos.x() + offset
        y = self._mouse_pos.y() + _PROBE_OFFSET_PX
        if x + w > self.width():
            x = self._mouse_pos.x() - offset - w
        if y + h > self.height():
            y = self._mouse_pos.y() - _PROBE_OFFSET_PX - h
        chip = QRectF(x, y, w, h)
        painter.setBrush(with_alpha(THEME.mark_shadow, 170))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(chip, THEME.radius_md, THEME.radius_md)
        top = QRectF(chip.x() + pad, chip.y() + THEME.space_sm, w - 2 * pad, fm.height())
        clip_shadow, clip_highlight = palette_for(self.state.color_vision).pair
        clip_colors = {"0": QColor(clip_shadow), "X": QColor(clip_highlight)}
        painter.setPen(clip_colors.get(zone_roman(reading.zone), with_alpha(THEME.mark_photo, 245)))
        painter.drawText(top, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, zone_line)
        painter.setPen(with_alpha(THEME.mark_photo, 200))
        painter.drawText(top.translated(0, fm.height()), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, dd_line)

    def on_test_strip_changed(self) -> None:
        """Strip came up or went away — drop the hover highlight and the picker cursor."""
        self._strip_hover = None
        if self.state.test_strip:
            # A proof's controls are all single-key and a focused sidebar spin box eats those as
            # text. Printing from the sidebar button strands focus in one, because it disables
            # itself mid-print and hands focus to the next widget in the chain.
            self.setFocus()
        else:
            self._strip_cache = None
        self.sync_retouch_hover()

    def _strip_qimage(self) -> Optional[QImage]:
        """The mosaic, the paper grid or the paper shown full frame, under the canvas's own display
        transform, cached by buffer identity."""
        mosaic = self.state.test_strip_mosaic
        if mosaic is None:
            return None
        tiles = self.state.test_strip_tiles
        if tiles is not None and self.state.test_strip_expanded is not None:
            mosaic = tiles[self.state.test_strip_expanded]
        elif self._paper_grid_up() and self.state.test_strip_grid is not None:
            mosaic = self.state.test_strip_grid
        key = (id(mosaic), self._display_cs, self._monitor_icc_bytes, self._proof)
        if self._strip_cache is not None and self._strip_cache[0] == key:
            return self._strip_cache[1]
        img = ImageConverter.to_qimage(mosaic, self._display_cs, self._monitor_icc_bytes, self._proof)
        self._strip_cache = (key, img)
        return img

    def _strip_base_grid(self) -> Tuple[int, int]:
        """(rows, cols) of the proof's unrotated ladder."""
        if self.state.test_strip_kind == "paper":
            return 1, len(self.state.test_strip_tiles or ())
        return RING_GRID if self.state.test_strip_kind == "color" else STRIP_GRID

    def _paper_grid_up(self) -> bool:
        return self.state.test_strip_kind == "paper" and self.state.test_strip_layout == "grid"

    def _strip_grid(self) -> Tuple[int, int]:
        """(rows, cols) of the proof as it sits on the canvas, after its rotation. The paper grid
        holds whole frames, so it does not turn."""
        if self._paper_grid_up():
            return paper_grid(len(self.state.test_strip_tiles or ()))
        return proof_grid(self._strip_base_grid(), self.state.test_strip_rotation)

    def _strip_cell_at(self, nx: float, ny: float) -> Optional[Tuple[int, int]]:
        """The patch under a content-normalized point; None off every paper grid cell."""
        if not self._paper_grid_up():
            return strip_cell_at(nx, ny, self._strip_grid())
        cols = self._strip_grid()[1]
        for i, (x0, y0, x1, y1) in enumerate(paper_grid_cells(len(self.state.test_strip_tiles or ()))):
            if x0 <= nx < x1 and y0 <= ny < y1:
                return divmod(i, cols)
        return None

    def _draw_cell_labels(self, painter: QPainter, patches: List[Tuple[int, int, QRectF]], texts: List[str], current: int) -> None:
        """Each paper grid cell named at its top; the print stock in force is in bold."""
        painter.save()
        plain = _overlay_label_font(painter)
        bold = QFont(plain)
        bold.setBold(True)
        flags = Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter | Qt.TextFlag.TextWordWrap
        for i, (text, (_row, _col, cell)) in enumerate(zip(texts, patches)):
            box = cell.adjusted(_STRIP_LABEL_INSET_PX, _STRIP_LABEL_INSET_PX, -_STRIP_LABEL_INSET_PX, -_STRIP_LABEL_INSET_PX)
            painter.setFont(bold if i == current else plain)
            painter.setPen(with_alpha(THEME.mark_shadow, 190))
            painter.drawText(box.translated(1.0, 1.0), flags, text)
            painter.setPen(QColor(THEME.mark_photo) if i == current else _LABEL_DIM)
            painter.drawText(box, flags, text)
        painter.restore()

    def _strip_patch_rects(self, rect: QRectF) -> List[Tuple[int, int, QRectF]]:
        """(row, col, screen rect) per patch. Edges are computed from the same fractions
        the mosaic was sliced on, so the drawn separators sit on the real seams."""
        rows, cols = self._strip_grid()
        if self._paper_grid_up():
            cells = paper_grid_cells(len(self.state.test_strip_tiles or ()))
            return [
                (
                    *divmod(i, cols),
                    QRectF(
                        rect.x() + x0 * rect.width(), rect.y() + y0 * rect.height(), (x1 - x0) * rect.width(), (y1 - y0) * rect.height()
                    ),
                )
                for i, (x0, y0, x1, y1) in enumerate(cells)
            ]
        xs = [rect.x() + rect.width() * c / cols for c in range(cols + 1)]
        ys = [rect.y() + rect.height() * r / rows for r in range(rows + 1)]
        return [(r, c, QRectF(xs[c], ys[r], xs[c + 1] - xs[c], ys[r + 1] - ys[r])) for r in range(rows) for c in range(cols)]

    def _draw_strip_labels(
        self,
        painter: QPainter,
        patches: List[Tuple[int, int, QRectF]],
        top_texts: List[str],
        left_texts: List[str],
        current: Tuple[int, int],
    ) -> None:
        """`top_texts` along the top edge, `left_texts` down the left, each axis labelled once.
        The rung matching the settings in force is bold and full white."""
        painter.save()
        plain = _overlay_label_font(painter)
        bold = QFont(plain)
        bold.setBold(True)
        inset = _STRIP_LABEL_INSET_PX
        for row, col, cell in patches:
            for text, flags, on_axis in (
                (
                    top_texts[col] if row == 0 else "",
                    Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter | Qt.TextFlag.TextWordWrap,
                    col == current[1],
                ),
                (
                    left_texts[row] if col == 0 else "",
                    Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                    row == current[0],
                ),
            ):
                if not text:
                    continue
                box = cell.adjusted(inset, inset, -inset, -inset)
                painter.setFont(bold if on_axis else plain)
                painter.setPen(with_alpha(THEME.mark_shadow, 190))
                painter.drawText(box.translated(1.0, 1.0), flags, text)
                painter.setPen(QColor(THEME.mark_photo) if on_axis else _LABEL_DIM)
                painter.drawText(box, flags, text)
        painter.restore()

    def _draw_test_strip(self, painter: QPainter) -> None:
        """A darkroom proof mosaic: the frame sliced into a grid, each patch printed at its own
        settings. Click a patch to keep it.

        Unrotated, the tone strip's columns darken left to right and its rows soften top to
        bottom, so the diagonals read light/dark and hard/soft; the color ring-around centres
        on neutral and steps out to ±4cc on the magenta and yellow axes, so the direction of a
        cast is visible instead of guessed. The 90° rotate controls turn either ladder while it
        is up, bringing the far rungs onto a different part of the frame.

        The mosaic replaces the canvas frame over the content rect rather than tinting it —
        these are real renders, and a wash over them would misreport the tone being judged.
        """
        img = self._strip_qimage()
        if img is None:
            return
        rect = self._content_view_rect()
        if rect.isEmpty():
            return
        painter.drawImage(rect, img)
        # A paper shown full frame is named in the toolbar, so it carries no marks.
        if self.state.test_strip_expanded is not None:
            return

        patches = self._strip_patch_rects(rect)
        rows, cols = self._strip_grid()

        # No grid: the patches read as one print, the way a real test strip does. Only the patch
        # under the cursor gets an outline, so a click's target is obvious. The current settings
        # are marked on their labels instead.
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for row, col, cell in patches:
            if (row, col) != self._strip_hover:
                continue
            for color, width in ((with_alpha(THEME.mark_shadow, _ZONE_LINE_SHADOW_ALPHA), 3.5), (with_alpha(THEME.mark_photo, 235), 1.5)):
                pen = QPen(color, width)
                pen.setCosmetic(True)
                painter.setPen(pen)
                painter.drawRect(cell)

        if min(rect.width() / cols, rect.height() / rows) < _STRIP_LABEL_MIN_PX:
            return
        exposure = self.state.config.exposure
        base_grid = self._strip_base_grid()
        rotation = self.state.test_strip_rotation
        if self.state.test_strip_kind == "paper":
            papers = profiles_for_mode(self.state.config.process.process_mode)
            keys = [key for key, _ in papers]
            shown = keys.index(exposure.paper_profile) if exposure.paper_profile in keys else 0
            if self._paper_grid_up():
                self._draw_cell_labels(painter, patches, [tr(profile.short) for _, profile in papers], shown)
                return
            # Only the band's own axis carries its name.
            pairs = [(tr(profile.short), "") for _, profile in papers]
            current = (0, shown)
        elif self.state.test_strip_kind == "color":
            # :+g so a fractional step prints as one rather than rounding away.
            pairs = [(f"Y {ring_cc(c):+g}", f"M {ring_cc(r):+g}") for r in range(base_grid[0]) for c in range(base_grid[1])]
            current = ring_nearest_cell(exposure.wb_magenta, exposure.wb_yellow)
        else:
            pairs = [(f"D {d:.1f}", f"R {g:.0f}") for g in STRIP_GRADES for d in STRIP_DENSITIES]
            current = strip_nearest_cell(exposure.density, exposure.grade)
        # An odd quarter-turn transposes which ladder runs along which axis, so each patch
        # carries both labels and the axis picks one.
        placed = rotate_grid(pairs, base_grid, rotation)
        axis = rotation % 2
        self._draw_strip_labels(
            painter,
            patches,
            [placed[c][axis] for c in range(cols)],
            [placed[r * cols][1 - axis] for r in range(rows)],
            rotated_cell(current, base_grid, rotation),
        )

    def _placed_heals_norm(self, conf: Any, uv_grid: np.ndarray) -> tuple:
        """(heal stroke points, spot centers, clone stroke points, scratch line endpoints),
        viewport-normalized. The cache holds both keys, so their ids cannot be reused while it lives."""
        cached = self._heal_norm_cache
        if cached is not None and cached[0] is uv_grid and cached[1] is conf:
            return cached[2]
        strokes = tuple(
            [CoordinateMapping.map_raw_to_viewport(px, py, uv_grid) for px, py in stroke[0]] for stroke in conf.manual_heal_strokes
        )
        spots = tuple(CoordinateMapping.map_raw_to_viewport(rx, ry, uv_grid) for rx, ry, _size in conf.manual_dust_spots)
        clones = tuple([CoordinateMapping.map_raw_to_viewport(px, py, uv_grid) for px, py in stroke[0]] for stroke in conf.clone_strokes)
        lines = tuple(
            (CoordinateMapping.map_raw_to_viewport(nx0, ny0, uv_grid), CoordinateMapping.map_raw_to_viewport(nx1, ny1, uv_grid))
            for nx0, ny0, nx1, ny1, _width in conf.scratch_lines
        )
        value = (strokes, spots, clones, lines)
        self._heal_norm_cache = (uv_grid, conf, value)
        return value

    def _norm_to_content(self, nx: float, ny: float, rect: QRectF) -> QPointF:
        return QPointF(rect.x() + nx * rect.width(), rect.y() + ny * rect.height())

    def _placed_heal_geometry(self, conf: Any, uv_grid: np.ndarray) -> list:
        """Placed repairs as `(kind, index, pin_pt, smoothed_pts, radius)` in screen coordinates."""
        norm = self._placed_heals_norm(conf, uv_grid)
        rect = self._content_view_rect()
        key = (rect.x(), rect.y(), rect.width(), rect.height())
        cached = self._heal_shape_cache
        if cached is not None and cached[0] == key and cached[1] is norm:
            return cached[2]
        entries: list = []
        for i, (stroke, pts) in enumerate(zip(conf.manual_heal_strokes, norm[0])):
            screen_pts = [self._norm_to_content(nx, ny, rect) for nx, ny in pts]
            radius = max(2.0, self._brush_screen_radius(stroke[1]))
            if len(screen_pts) >= 3:
                screen_pts = [QPointF(x, y) for x, y in smooth_polyline([(p.x(), p.y()) for p in screen_pts], closed=False)]
            entries.append(("stroke", i, _polyline_midpoint(screen_pts), screen_pts, radius))
        for i, ((_rx, _ry, size), (nx, ny)) in enumerate(zip(conf.manual_dust_spots, norm[1])):
            center = self._norm_to_content(nx, ny, rect)
            radius = max(2.0, self._brush_screen_radius(size))
            entries.append(("spot", i, center, [center], radius))
        for i, (stroke, pts) in enumerate(zip(conf.clone_strokes, norm[2])):
            screen_pts = [self._norm_to_content(nx, ny, rect) for nx, ny in pts]
            radius = max(2.0, self._brush_screen_radius(stroke[1]))
            if len(screen_pts) >= 3:
                screen_pts = [QPointF(x, y) for x, y in smooth_polyline([(p.x(), p.y()) for p in screen_pts], closed=False)]
            entries.append(("clone", i, _polyline_midpoint(screen_pts), screen_pts, radius))
        for i, ((_nx0, _ny0, _nx1, _ny1, width), (p0, p1)) in enumerate(zip(conf.scratch_lines, norm[3])):
            a = self._norm_to_content(p0[0], p0[1], rect)
            b = self._norm_to_content(p1[0], p1[1], rect)
            radius = max(1.0, self._brush_screen_radius(width))
            pts_line = [a, b]
            entries.append(("line", i, _polyline_midpoint(pts_line), pts_line, radius))
        self._heal_shape_cache = (key, norm, entries)
        return entries

    def _draw_retouch_pin_badge(self, painter: QPainter, pin: QPointF, is_clone: bool, hovered: bool) -> None:
        scale = (_RETOUCH_PIN_SIZE_PX / 16.0) * (1.12 if hovered else 1.0)
        painter.save()
        painter.translate(pin)
        painter.scale(scale, scale)
        painter.rotate(-45.0)

        shadow_pen = QPen(
            with_alpha(THEME.mark_shadow, 224),
            2.8,
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.RoundCap,
            Qt.PenJoinStyle.RoundJoin,
        )
        painter.setPen(shadow_pen)
        painter.setBrush(QColor(THEME.mark_photo) if hovered else with_alpha(THEME.mark_photo, 245))
        painter.drawPath(_RETOUCH_NIB_PATH)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(THEME.warn_amber) if hovered else with_alpha(THEME.mark_shadow, 185))
        painter.drawPath(_RETOUCH_CLONE_FERRULE_PATH if is_clone else _RETOUCH_FERRULE_PATH)
        painter.restore()

    def _placed_heal_layer(self, entries: list, min_pin_x: Optional[float] = None) -> QPixmap:
        dpr = self.devicePixelRatioF()
        key = (self.width(), self.height(), dpr, min_pin_x)
        cached = self._heal_layer_cache
        if cached is not None and cached[0] is entries and cached[1] == key:
            return cached[2]
        pix = QPixmap(max(1, round(self.width() * dpr)), max(1, round(self.height() * dpr)))
        pix.setDevicePixelRatio(dpr)
        pix.fill(Qt.GlobalColor.transparent)
        p = QPainter(pix)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        for kind, _i, pin, _pts, _radius in entries:
            if min_pin_x is not None and pin.x() < min_pin_x:
                continue
            self._draw_retouch_pin_badge(p, pin, kind == "clone", hovered=False)
        p.end()
        self._heal_layer_cache = (entries, key, pix)
        return pix

    def _viewport_rect(self) -> QRectF:
        if self.testAttribute(Qt.WidgetAttribute.WA_Resized) or self._view_rect.isEmpty():
            return QRectF(self.rect())
        return QRectF(self.rect()).united(QRectF(0.0, 0.0, max(0.0, self._view_rect.right()), max(0.0, self._view_rect.bottom())))

    def _in_viewport(self, pos: QPointF) -> bool:
        return self._viewport_rect().contains(pos)

    def _parked_mouse_pos(self) -> QPointF:
        return QPointF(min(-1.0, self._view_rect.left() - 1.0), min(-1.0, self._view_rect.top() - 1.0))

    def _pan_owned(self) -> bool:
        parent = self.parent()
        if parent is None:
            return False
        if getattr(parent, "_is_panning", False):
            return True
        return bool(getattr(parent, "_space_pan_held", False) and not self.state.test_strip)

    def _non_export_peek_up(self) -> bool:
        peek = self.state.peek_frame
        return peek is not None and not bool(peek.get("export_view"))

    def _retouch_view_open(self, pos: Optional[QPointF] = None) -> bool:
        if (
            self.state.test_strip
            or self.state.compare_hold
            or self.state.negative_peek
            or self.state.flat_peek
            or self.state.flatfield_peek
            or self.state.embedded_peek
            or self._non_export_peek_up()
            or self.state.canvas_value("splash")
            or self.state.canvas_value("flat_intent")
            or self.state.canvas_value("crop_preview_full")
            or self.film is not None
        ):
            return False
        with self.state.metrics_lock:
            has_frame = bool(self.state.current_file_path) or "base_positive" in self.state.last_metrics
            uv_ready = self.state.last_metrics.get("uv_grid") is not None
        if has_frame and not uv_ready:
            return False
        if self._compare_split_active():
            if float(self.state.compare_split) >= 1.0 - 1e-6:
                return False
            if pos is not None and pos.x() < self._split_screen_x():
                return False
        return True

    def _retouch_repairs_visible(self, pos: Optional[QPointF] = None) -> bool:
        if not self._retouch_view_open(pos):
            return False
        rect = self._content_view_rect()
        if rect.isEmpty():
            return False
        return pos is None or (self._in_viewport(pos) and rect.contains(pos))

    def _editable_retouch_rect(self) -> QRectF:
        if self._stands_in():
            return self._film_box() or QRectF()
        rect = self._content_view_rect()
        if rect.isEmpty() or not self._retouch_repairs_visible():
            return QRectF()
        if self._compare_split_active():
            left = max(rect.left(), self._split_screen_x())
            return QRectF(left, rect.top(), max(0.0, rect.right() - left), rect.height())
        return rect

    def _takes_repairs(self, pos: Optional[QPointF] = None) -> bool:
        """Also on a print that stands in, where the placed ones are not drawn."""
        rect = self._editable_retouch_rect()
        return not rect.isEmpty() and (pos is None or rect.contains(pos))

    def _draw_placed_heals(self, painter: QPainter) -> None:
        """Uniform pins at rest and a smooth capsule outline on hover while a retouch tool is active."""
        conf = self.state.config.retouch
        if not self._retouch_repairs_visible() or not (
            conf.manual_heal_strokes or conf.manual_dust_spots or conf.scratch_lines or conf.clone_strokes
        ):
            self._hovered_heal = None
            self._heal_hover_key = None
            return
        with self.state.metrics_lock:
            uv_grid = self.state.last_metrics.get("uv_grid")
        if uv_grid is None:
            self._hovered_heal = None
            self._heal_hover_key = None
            return

        rect = self._content_view_rect()
        split_active = self._compare_split_active()
        clip_left = max(rect.left(), self._split_screen_x()) if split_active else rect.left()
        if clip_left >= rect.right():
            self._hovered_heal = None
            self._heal_hover_key = None
            return

        entries = self._placed_heal_geometry(conf, uv_grid)
        hover_pos = self._menu_pos if self._menu_pos is not None else self._mouse_pos
        hover_key = (
            id(entries),
            self._tool_mode,
            self.state.clone_picking,
            self._retouch_hit_reach(),
            split_active,
            self.state.compare_split if split_active else 0.0,
            self._text_input_owns_keys(),
            self._pan_owned(),
            hover_pos.x(),
            hover_pos.y(),
            bool(self._heal_drag_pts or self._exclude_drag_pts or self._scratch_pts),
        )
        if self._heal_hover_key != hover_key:
            self._hovered_heal = self._current_heal_hover()
            self._heal_hover_key = hover_key

        if len(self._heal_drag_pts) >= 2 or len(self._exclude_drag_pts) >= 2 or self._scratch_pts:
            return

        min_pin_x = clip_left if split_active else None
        painter.save()
        painter.setClipRect(QRectF(clip_left, rect.top(), rect.right() - clip_left, rect.height()))
        painter.drawPixmap(0, 0, self._placed_heal_layer(entries, min_pin_x=min_pin_x))
        if self._hovered_heal is not None:
            self._draw_hovered_heal(painter, conf, entries, self._hovered_heal, min_pin_x=min_pin_x)
        painter.restore()

    def _draw_hovered_heal(
        self, painter: QPainter, conf: Any, entries: list, hit: Tuple[str, int], min_pin_x: Optional[float] = None
    ) -> None:
        """Reveals the hovered repair's smooth capsule outline and lights its pin."""
        kind, index = hit
        n_strokes = len(conf.manual_heal_strokes)
        n_spots = len(conf.manual_dust_spots)
        n_clones = len(conf.clone_strokes)
        entry_idx = {
            "stroke": index if 0 <= index < n_strokes else -1,
            "spot": n_strokes + index if 0 <= index < n_spots else -1,
            "clone": n_strokes + n_spots + index if 0 <= index < n_clones else -1,
            "line": n_strokes + n_spots + n_clones + index if 0 <= index < len(conf.scratch_lines) else -1,
        }.get(kind, -1)
        if not (0 <= entry_idx < len(entries)):
            return

        entry = entries[entry_idx]
        _kind, _i, pin, screen_pts, radius = entry
        cached = self._hovered_heal_outline_cache
        if cached is not None and cached[0] is entry:
            outline = cached[1]
        else:
            raw_capsule = self._heal_region_path(screen_pts, radius)
            outline = raw_capsule.simplified() if len(screen_pts) >= 3 else raw_capsule
            self._hovered_heal_outline_cache = (entry, outline)

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(with_alpha(THEME.mark_photo, 32))
        painter.drawPath(outline)

        painter.setBrush(Qt.BrushStyle.NoBrush)
        line_style = Qt.PenStyle.DashLine if kind == "clone" else Qt.PenStyle.SolidLine
        for color, width, style in (
            (with_alpha(THEME.mark_shadow, 165), 2.8, Qt.PenStyle.SolidLine),
            (QColor(THEME.mark_photo), 1.4, line_style),
        ):
            pen = QPen(color, width, style)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.drawPath(outline)

        if min_pin_x is None or pin.x() >= min_pin_x:
            self._draw_retouch_pin_badge(painter, pin, kind == "clone", hovered=True)
        painter.restore()

    def _trace_line_hover(self) -> None:
        """Trace the scratch under the cursor so the guide shows what a click would repair."""
        pos = self._line_hover_pos
        preview = self.state.preview_raw
        if (
            pos is None
            or preview is None
            or self._tool_mode != ToolMode.SCRATCH_LINE
            or self._pan_owned()
            or not self._retouch_view_open(pos)
        ):
            return
        with self.state.metrics_lock:
            uv_grid = self.state.last_metrics.get("uv_grid")
        coords = self._map_to_image_coords(pos)
        if uv_grid is None or coords is None:
            return
        rx, ry = CoordinateMapping.map_click_to_raw(coords[0], coords[1], uv_grid)
        found = trace_scratch(preview, rx, ry, self.state.config.retouch.scratch_threshold)
        if found != self._line_hover:
            self._line_hover = found
            self.update()

    def _draw_scratch_line(self, painter: QPainter, line, uv_grid, color: QColor, band_alpha: int) -> None:
        """A traced line as the band it actually repairs — the width is the point of the guide."""
        nx0, ny0, nx1, ny1, width = line
        band = QColor(color)
        band.setAlpha(band_alpha)
        pen = QPen(band, max(2.0, 2.0 * self._brush_screen_radius(width)), Qt.PenStyle.SolidLine)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.drawLine(self._raw_to_screen(nx0, ny0, uv_grid), self._raw_to_screen(nx1, ny1, uv_grid))

    def _draw_line_hover(self, painter: QPainter) -> None:
        """Guide for the line tool: the scratch the cursor is over, before committing it."""
        if self._tool_mode != ToolMode.SCRATCH_LINE or self._line_hover is None:
            return
        with self.state.metrics_lock:
            uv_grid = self.state.last_metrics.get("uv_grid")
        if uv_grid is None:
            return
        painter.save()
        self._draw_scratch_line(painter, self._line_hover, uv_grid, QColor(THEME.mark_photo), 70)
        painter.restore()

    def _draw_dust_overlay(self, painter: QPainter) -> None:
        """Display-only visualization of the auto/IR dust-detection set. Modes:
        'marked' (washes over the image), 'ir' (the geometry-aligned raw IR channel, no
        markers)."""
        mode = self.state.dust_overlay_mode
        if mode == "ir":
            img = self._ir_layer_qimage()
            if img is not None:
                painter.drawImage(self._content_view_rect(), img)
            return

        # Dim wash over every repaired region. Every source reaches the render as a mask, so the
        # Color vision pair tells them apart: optically detected specks, then IR and inpainted defects.
        for mask, color in self._corrected_masks():
            wash = self._mask_wash_qimage(mask, color)
            if wash is not None:
                painter.drawImage(self._content_view_rect(), wash)
        ice = self._ice_wash_qimage()
        if ice is not None:
            painter.drawImage(self._content_view_rect(), ice)

    def _ice_wash_qimage(self) -> Optional[QImage]:
        """ICE's repairs, shaded by how much each pixel changed: it rebuilds much of a frame, most of
        it by no more than the grain. Remapped and cached as `_mask_wash_qimage` is."""
        amount = self.state.preview_ice
        with self.state.metrics_lock:
            uv_grid = self.state.last_metrics.get("uv_grid")
        if amount is None or uv_grid is None:
            return None
        color = QColor(palette_for(self.state.color_vision).pair[1])
        key = (id(uv_grid), id(amount), color.rgb())
        hit = self._wash_cache.get(id(amount))
        if hit is not None and hit[0] == key:
            return hit[1]
        h, w = amount.shape[:2]
        map_x = (uv_grid[..., 0] * (w - 1)).astype(np.float32)
        map_y = (uv_grid[..., 1] * (h - 1)).astype(np.float32)
        shown = negpy_core.remap(np.ascontiguousarray(amount, dtype=np.float32), map_x, map_y, border="constant")
        alpha = np.clip(shown, 0.0, 1.0)[..., None] * _ICE_ALPHA
        tint = np.array([color.redF(), color.greenF(), color.blueF(), 1.0], dtype=np.float32)
        buf = np.ascontiguousarray((alpha * tint).astype(np.uint8))
        img = QImage(buf.data, buf.shape[1], buf.shape[0], buf.shape[1] * 4, QImage.Format.Format_RGBA8888_Premultiplied).copy()
        self._wash_cache[id(amount)] = (key, img)
        return img

    def _ir_layer_qimage(self) -> Optional[QImage]:
        """Geometry-aligned IR layer: preview_ir resampled through the render's
        uv_grid so it matches the displayed (cropped/rotated) frame. Cached by
        object identity — rebuilds only when the render or source changes.

        ponytail: id()-keyed cache; a stale hit is possible only if both objects
        are GC'd and reallocated to the same ids between renders, and self-heals
        on the next geometry change."""
        ir = self.state.preview_ir
        if ir is None:
            return None
        with self.state.metrics_lock:
            uv_grid = self.state.last_metrics.get("uv_grid")
        if uv_grid is None:
            return None
        key = (id(uv_grid), id(ir))
        if self._ir_layer_cache is not None and self._ir_layer_cache[0] == key:
            return self._ir_layer_cache[1]
        h_ir, w_ir = ir.shape[:2]
        map_x = (uv_grid[..., 0] * (w_ir - 1)).astype(np.float32)
        map_y = (uv_grid[..., 1] * (h_ir - 1)).astype(np.float32)
        remapped = negpy_core.remap(np.ascontiguousarray(ir, dtype=np.float32), map_x, map_y, border="constant")
        gray = np.ascontiguousarray((np.clip(remapped, 0.0, 1.0) * 255.0).astype(np.uint8))
        gh, gw = gray.shape[:2]
        img = QImage(gray.data, gw, gh, gw, QImage.Format.Format_Grayscale8).copy()
        self._ir_layer_cache = (key, img)
        return img

    def _corrected_masks(self) -> List[Tuple[np.ndarray, QColor]]:
        """Repaired-region masks to wash, with the color that names their source."""
        with self.state.metrics_lock:
            # Detected dust and IR repairs are told apart by hue alone.
            luma_color, ir_color = (QColor(c) for c in palette_for(self.state.color_vision).pair)
            masks: List[Tuple[np.ndarray, QColor]] = []
            luma = self.state.last_metrics.get("detected_dust_mask")
            if luma is not None:
                masks.append((luma, luma_color))
            corr = self.state.last_metrics.get("ir_corrected_mask")
            if corr is not None:
                masks.append((corr, ir_color))
            hairs = self.state.last_metrics.get("hair_inpaint_masks")
            if hairs:
                masks.extend((h, ir_color) for h in hairs)
        return masks

    def _mask_wash_qimage(self, mask: np.ndarray, color: QColor) -> Optional[QImage]:
        """Dim wash over a detection-scale correction mask, remapped through the
        render's uv_grid; cached per mask identity."""
        with self.state.metrics_lock:
            uv_grid = self.state.last_metrics.get("uv_grid")
        if uv_grid is None:
            return None
        key = (id(uv_grid), id(mask), color.rgb())
        hit = self._wash_cache.get(id(mask))
        if hit is not None and hit[0] == key:
            return hit[1]
        h_m, w_m = mask.shape[:2]
        map_x = (uv_grid[..., 0] * (w_m - 1)).astype(np.float32)
        map_y = (uv_grid[..., 1] * (h_m - 1)).astype(np.float32)
        remapped = negpy_core.remap(np.ascontiguousarray(mask, dtype=np.float32), map_x, map_y, "nearest", "constant")
        img = _tint_qimage([(remapped > 0.5, color)], _IR_CORRECTED_ALPHA)
        if len(self._wash_cache) > 8:  # drop stale ids from prior frames
            self._wash_cache.clear()
        self._wash_cache[id(mask)] = (key, img)
        return img

    def _content_view_rect(self) -> QRectF:
        """Screen rect of the image content inside the (possibly padded) view."""
        if self._content_rect is None or self._view_rect.isEmpty() or not self._current_size:
            return self._view_rect
        dw, dh = self._current_size
        off_x, off_y, cw, ch = self._content_rect
        if cw <= 0 or ch <= 0 or (off_x, off_y, cw, ch) == (0, 0, dw, dh):
            return self._view_rect
        sx, sy = self._view_rect.width() / dw, self._view_rect.height() / dh
        return QRectF(self._view_rect.x() + off_x * sx, self._view_rect.y() + off_y * sy, cw * sx, ch * sy)

    def _raw_to_screen(self, rx: float, ry: float, uv_grid: np.ndarray, buckets: int = 100) -> QPointF:
        """Inverse UV-grid lookup: raw-normalised (0-1) -> screen position."""
        nx, ny = CoordinateMapping.map_raw_to_viewport(rx, ry, uv_grid, buckets)
        rect = self._content_view_rect()
        return QPointF(rect.x() + nx * rect.width(), rect.y() + ny * rect.height())

    def _norm_to_screen(self, nx: float, ny: float) -> QPointF:
        """Transformed-image normalized coords (0-1) -> screen position."""
        return QPointF(
            self._view_rect.x() + nx * self._view_rect.width(),
            self._view_rect.y() + ny * self._view_rect.height(),
        )

    def _screen_to_norm(self, screen_pos: QPointF) -> Tuple[float, float]:
        """Screen position -> transformed-image normalized coords, clamped to 0-1."""
        if self._view_rect.isEmpty():
            return 0.0, 0.0
        nx = (screen_pos.x() - self._view_rect.x()) / self._view_rect.width()
        ny = (screen_pos.y() - self._view_rect.y()) / self._view_rect.height()
        return float(np.clip(nx, 0.0, 1.0)), float(np.clip(ny, 0.0, 1.0))

    def _crop_corner_screen_points(self) -> Optional[Dict[str, QPointF]]:
        """Screen positions of the crop rect's four corners.

        The rect is stored in the transformed (display) image's normalized coords — the
        same space it is drawn on — so it maps linearly through the view rect and stays a
        true axis-aligned rectangle. The box shown is exactly the box `CropProcessor`
        slices (no fine-rotation bounding-box inflation).
        """
        if self._crop_rect_norm is None or self._view_rect.isEmpty():
            return None
        x1, y1, x2, y2 = self._crop_rect_norm
        return {
            "tl": self._norm_to_screen(x1, y1),
            "tr": self._norm_to_screen(x2, y1),
            "br": self._norm_to_screen(x2, y2),
            "bl": self._norm_to_screen(x1, y2),
        }

    def _hit_test_crop_corner(self, pos: QPointF, corners: Dict[str, QPointF]) -> Optional[str]:
        return hit_resize_handle(pos, corners)

    def _crop_edge_handle_screen_points(self) -> Optional[Dict[str, QPointF]]:
        if self._crop_rect_norm is None or self._view_rect.isEmpty() or self.state.config.geometry.autocrop_ratio != "Free":
            return None
        corners = self._crop_corner_screen_points()
        if corners is None:
            return None

        edge_ends = {
            "top": (corners["tl"], corners["tr"]),
            "bottom": (corners["bl"], corners["br"]),
            "left": (corners["tl"], corners["bl"]),
            "right": (corners["tr"], corners["br"]),
        }
        rotation_handles = self._crop_rotation_handle_points() or {}
        reserved = [
            *((point, _CROP_HANDLE_PX) for point in corners.values()),
            *((point, _ROT_HANDLE_RADIUS_PX) for point in rotation_handles.values()),
        ]
        result = {}

        for name, (start, end) in edge_ends.items():
            horizontal = name in ("top", "bottom")
            fixed = start.y() if horizontal else start.x()
            limit = float(self.width() if horizontal else self.height())
            fixed_limit = float(self.height() if horizontal else self.width())
            if fixed < 0.0 or fixed > fixed_limit:
                continue

            # Only the part of an edge inside the viewport can hold its handle.
            start_along = start.x() if horizontal else start.y()
            end_along = end.x() if horizontal else end.y()
            midpoint = (start_along + end_along) / 2.0
            visible_low = max(0.0, min(start_along, end_along))
            visible_high = min(limit, max(start_along, end_along))
            if visible_low > visible_high:
                continue

            # Prefer a visible bar with a small border gap, then relax the gap if needed.
            inset = _CROP_HANDLE_PX
            for margin in (inset, 0.0):
                low = max(visible_low, margin)
                high = min(visible_high, limit - margin)
                if low > high:
                    continue
                available = [(low, high)]

                # Keep edge handles clear of corner and rotation-handle grab radii.
                for point, other_radius in reserved:
                    across = (fixed - point.y()) if horizontal else (fixed - point.x())
                    combined_radius = _CROP_HANDLE_PX + other_radius
                    if abs(across) > combined_radius:
                        continue
                    along = point.x() if horizontal else point.y()
                    half_width = math.sqrt(max(0.0, combined_radius**2 - across**2))
                    blocked_start = along - half_width - 1e-3
                    blocked_end = along + half_width + 1e-3
                    remaining = []
                    for low, high in available:
                        if blocked_end < low or blocked_start > high:
                            remaining.append((low, high))
                        else:
                            if blocked_start > low:
                                remaining.append((low, min(high, blocked_start)))
                            if blocked_end < high:
                                remaining.append((max(low, blocked_end), high))
                    available = remaining
                    if not available:
                        break

                if not available:
                    continue

                # Keep the midpoint when possible; otherwise use the nearest safe position.
                along = min(
                    (min(max(midpoint, low), high) for low, high in available),
                    key=lambda value: (abs(value - midpoint), value),
                )
                result[name] = QPointF(along, fixed) if horizontal else QPointF(fixed, along)
                break

        return result

    def _hit_test_crop_edge(self, pos: QPointF, edges: Dict[str, QPointF]) -> Optional[str]:
        return hit_resize_handle(pos, edges)

    def _crop_rotation_handle_points(self) -> Optional[Dict[str, QPointF]]:
        """Screen positions of the four rotation handles: one per crop-box edge,
        centered on the edge midpoint and offset outward (outside the crop area).
        Clamped to the widget so they stay reachable when the box touches an edge."""
        if self._crop_rect_norm is None or self._view_rect.isEmpty():
            return None
        x1, y1, x2, y2 = self._crop_rect_norm
        tl = self._norm_to_screen(x1, y1)
        br = self._norm_to_screen(x2, y2)
        cx, cy = (tl.x() + br.x()) / 2.0, (tl.y() + br.y()) / 2.0
        off = _ROT_HANDLE_OFFSET_PX
        pts = {
            "top": QPointF(cx, tl.y() - off),
            "bottom": QPointF(cx, br.y() + off),
            "left": QPointF(tl.x() - off, cy),
            "right": QPointF(br.x() + off, cy),
        }
        m = _ROT_HANDLE_RADIUS_PX + 2.0
        return {
            name: QPointF(
                float(np.clip(p.x(), m, self.width() - m)),
                float(np.clip(p.y(), m, self.height() - m)),
            )
            for name, p in pts.items()
        }

    def _hit_test_rotation_handle(self, pos: QPointF) -> bool:
        handles = self._crop_rotation_handle_points()
        if handles is None:
            return False
        for pt in handles.values():
            dx, dy = pos.x() - pt.x(), pos.y() - pt.y()
            if dx * dx + dy * dy <= _ROT_HANDLE_RADIUS_PX * _ROT_HANDLE_RADIUS_PX:
                return True
        return False

    def _rotation_cursor(self) -> QCursor:
        """A rotate-icon cursor for hovering the crop rotation handles."""
        if self._rotate_cursor is None:
            pix = qta.icon("fa5s.sync-alt", color="white").pixmap(22, 22)
            self._rotate_cursor = QCursor(pix)
        return self._rotate_cursor

    def _update_crop_hover_cursor(self, pos: QPointF) -> None:
        """Set a contextual cursor while hovering the crop tool (not dragging), so the
        available action — rotate, resize, move, or draw — is obvious without clicking."""
        if self._crop_rect_norm is None or self._view_rect.isEmpty():
            self.unsetCursor()
            return
        if self._hit_test_rotation_handle(pos):
            self.setCursor(self._rotation_cursor())
            return
        corners = self._crop_corner_screen_points()
        corner = self._hit_test_crop_corner(pos, corners) if corners else None
        if corner is not None:
            self.setCursor(resize_cursor(corner))
            return
        edges = self._crop_edge_handle_screen_points()
        edge = self._hit_test_crop_edge(pos, edges) if edges else None
        if edge is not None:
            self.setCursor(resize_cursor(edge))
            return
        if corners is not None and QPolygonF(list(corners.values())).containsPoint(pos, Qt.FillRule.OddEvenFill):
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            return
        # Outside the box a fresh rectangle would be drawn, so keep the crosshair.
        if self._view_rect.contains(pos):
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.unsetCursor()

    def _rotation_handle_pixmap(self) -> QPixmap:
        if self._rot_handle_pixmap is None:
            # Rendered at 2x the drawn size so it stays crisp on hi-DPI screens.
            size = int((_ROT_HANDLE_RADIUS_PX - 3.0) * 4)
            self._rot_handle_pixmap = qta.icon("fa5s.sync-alt", color="white").pixmap(size, size)
        return self._rot_handle_pixmap

    def _oriented_target_ratio(self, dx: float, dy: float) -> Optional[float]:
        """Aspect-ratio constraint (w/h) for a crop drag, or None when unconstrained.

        The configured ratio string (e.g. "4:3") names a shape, not an orientation.
        After a 90° canvas rotation the crop box is portrait, so the same constraint
        must act as 3:4 — applying it as fixed landscape collapsed the box into a
        small sideways one on the first corner-adjust (#442). Orient by the drag's
        dominant axis: dragging taller than wide yields the portrait variant, wider
        yields landscape, so adjusting an existing box keeps its orientation.
        """
        ratio_str = self.state.config.geometry.autocrop_ratio
        if ratio_str == "Free":
            return None
        try:
            w_r, h_r = map(float, ratio_str.split(":"))
            ratio = w_r / h_r
        except (ValueError, ZeroDivisionError):
            return None
        if ratio <= 0.0:
            return None
        if abs(dy) > abs(dx):
            return min(ratio, 1.0 / ratio)
        return max(ratio, 1.0 / ratio)

    def _apply_aspect_and_min(self, anchor_screen: QPointF, cur_screen: QPointF) -> Tuple[float, float, float, float]:
        """Resizes a rect anchored at `anchor_screen` towards `cur_screen`, honoring the
        configured aspect ratio (if any) and a minimum rect size.

        Done entirely in screen-pixel space: normalised (0-1) fractions only equal
        physical aspect ratio when the displayed image is square, so applying a target
        ratio to normalised deltas distorts it by the image's actual width/height ratio.
        Screen pixels reflect the image as displayed, so ratios computed there are correct.
        """
        ax, ay = anchor_screen.x(), anchor_screen.y()
        nx, ny = cur_screen.x(), cur_screen.y()

        dx = nx - ax
        dy = ny - ay
        target_ratio = self._oriented_target_ratio(dx, dy)

        if target_ratio:
            if abs(dx) > abs(dy) * target_ratio:
                dx = abs(dy) * target_ratio * (1 if dx >= 0 else -1)
            else:
                dy = abs(dx) / target_ratio * (1 if dy >= 0 else -1)
            # Enforce the minimum size by scaling dx/dy up together, so the locked ratio survives
            # the first tiny move of a drag. Clamping each axis alone would distort the ratio.
            scale = max(_CROP_MIN_SCREEN_PX / max(abs(dx), 1e-6), _CROP_MIN_SCREEN_PX / max(abs(dy), 1e-6), 1.0)
            dx *= scale
            dy *= scale
        else:
            if abs(dx) < _CROP_MIN_SCREEN_PX:
                dx = _CROP_MIN_SCREEN_PX if dx >= 0 else -_CROP_MIN_SCREEN_PX
            if abs(dy) < _CROP_MIN_SCREEN_PX:
                dy = _CROP_MIN_SCREEN_PX if dy >= 0 else -_CROP_MIN_SCREEN_PX

        end_screen = QPointF(ax + dx, ay + dy)
        c1 = self._screen_to_norm(anchor_screen)
        c2 = self._screen_to_norm(end_screen)
        x1, x2 = sorted((c1[0], c2[0]))
        y1, y2 = sorted((c1[1], c2[1]))
        return (x1, y1, x2, y2)

    def _resized_on_photo(self, rect: NormRect, sides: Tuple[int, ...]) -> NormRect:
        """`rect` stopped at the photo's edge, after a drag that moves its `sides` (0 to 3, as in `rect`)."""
        raw, x1, y1, x2, y2 = self.state.preview_raw, *rect
        if raw is None:
            return rect
        locked = len(sides) > 1 and self._oriented_target_ratio(x2 - x1, y2 - y1) is not None
        return resize_crop_on_photo(rect, sides, locked, raw.shape, self.state.config.geometry, self._crop_orig_rect)

    def _drawn_crop(self) -> QRectF:
        """The new crop box under the drag, on screen."""
        start = self._crop_draw_p1
        box = QRectF(start, self._crop_draw_p2 or start).normalized().intersected(self._view_rect)
        if box.isEmpty():
            return box
        asked = (*self._screen_to_norm(box.topLeft()), *self._screen_to_norm(box.bottomRight()))
        held = self._resized_on_photo(asked, (0, 1, 2, 3))
        if held is asked:
            return box
        x1, y1, x2, y2 = held
        return QRectF(self._norm_to_screen(x1, y1), self._norm_to_screen(x2, y2))

    def _draw_crop_tool(self, painter: QPainter) -> None:
        if self._crop_drag_mode == "draw" and self._crop_draw_p1 is not None and self._crop_draw_armed:
            rect = self._drawn_crop()
            pen = QPen(QColor(THEME.mark_photo), 1, Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(pen)
            painter.drawRect(rect)
            self._draw_crop_guides(painter, rect)
            return

        corners = self._crop_corner_screen_points()
        if corners is None:
            return
        poly = QPolygonF([corners["tl"], corners["tr"], corners["br"], corners["bl"]])

        self._dim_around(painter, QRectF(corners["tl"], corners["br"]))

        pen = QPen(QColor(THEME.mark_photo), 1, Qt.PenStyle.DashLine)
        pen.setCosmetic(True)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(pen)
        painter.drawPolygon(poly)

        self._draw_crop_guides(painter, QRectF(corners["tl"], corners["br"]))

        draw_resize_handles(
            painter,
            corners,
            self._crop_edge_handle_screen_points(),
            QRectF(0.0, 0.0, float(self.width()), float(self.height())),
        )

        self._draw_rotation_handles(painter, corners)

    def _draw_rotation_handles(self, painter: QPainter, corners: Dict[str, QPointF]) -> None:
        """Edge rotation handles (outside the crop box) + live angle badge while dragging."""
        handles = self._crop_rotation_handle_points()
        if handles is None:
            return

        # Thin ticks connecting each edge midpoint to its handle.
        edge_mids = {
            "top": QPointF((corners["tl"].x() + corners["tr"].x()) / 2.0, corners["tl"].y()),
            "bottom": QPointF((corners["bl"].x() + corners["br"].x()) / 2.0, corners["bl"].y()),
            "left": QPointF(corners["tl"].x(), (corners["tl"].y() + corners["bl"].y()) / 2.0),
            "right": QPointF(corners["tr"].x(), (corners["tr"].y() + corners["br"].y()) / 2.0),
        }
        tick_pen = QPen(with_alpha(THEME.mark_photo, 120), 1, Qt.PenStyle.SolidLine)
        tick_pen.setCosmetic(True)
        painter.setPen(tick_pen)
        for name, pt in handles.items():
            painter.drawLine(edge_mids[name], pt)

        circle_pen = QPen(QColor(THEME.mark_photo), 1.5, Qt.PenStyle.SolidLine)
        circle_pen.setCosmetic(True)
        painter.setPen(circle_pen)
        painter.setBrush(with_alpha(THEME.mark_shadow, 170))
        pix = self._rotation_handle_pixmap()
        icon_r = _ROT_HANDLE_RADIUS_PX - 3.0
        for pt in handles.values():
            painter.drawEllipse(pt, _ROT_HANDLE_RADIUS_PX - 1.0, _ROT_HANDLE_RADIUS_PX - 1.0)
            painter.drawPixmap(QRectF(pt.x() - icon_r, pt.y() - icon_r, 2 * icon_r, 2 * icon_r), pix, QRectF(pix.rect()))

        if self._crop_drag_mode == "rotate" and self._rotate_current is not None:
            cx = (corners["tl"].x() + corners["br"].x()) / 2.0
            cy = (corners["tl"].y() + corners["br"].y()) / 2.0
            badge = QRectF(cx - 36, cy - 12, 72, 24)
            painter.setBrush(with_alpha(THEME.mark_shadow, 170))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(badge, THEME.radius_md, THEME.radius_md)
            painter.setPen(QColor(THEME.mark_photo))
            # The badge shows the display convention (positive = clockwise on screen), like the
            # Fine Rotation slider. _rotate_current uses the stored convention.
            painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, f"{-self._rotate_current:+.2f}°")

    def _analysis_rect_screen(self) -> Optional[QRectF]:
        """Screen rect for the current analysis region, or None if unset."""
        if self._analysis_drag_mode == "draw" and self._analysis_draw_p1 is not None:
            return QRectF(self._analysis_draw_p1, self._analysis_draw_p2 or self._analysis_draw_p1).normalized()
        if self._analysis_rect_norm is None or self._view_rect.isEmpty():
            return None
        x1, y1, x2, y2 = self._analysis_rect_norm
        return QRectF(self._norm_to_screen(x1, y1), self._norm_to_screen(x2, y2)).normalized()

    def _draw_analysis_tool(self, painter: QPainter) -> None:
        """Dashed analysis region: the exact area the exposure meters read."""
        rect = self._analysis_rect_screen()
        if rect is None:
            return
        _draw_dashed_frame(painter, rect.intersected(self._view_rect))

    def _draw_local_masks(self, painter: QPainter) -> None:
        if self._view_rect.isEmpty():
            return
        masks = self.state.config.local.masks
        self._local_mask_screen_polys = []
        self._local_mask_screen_ctrl = []
        # A slide prints no masks, so it draws no tint and no handle to grab.
        if not masks or render_path(self.state.config.process) is not RenderPath.PRINT:
            return

        with self.state.metrics_lock:
            uv_grid = self.state.last_metrics.get("uv_grid")
            metrics = dict(self.state.last_metrics)
        if uv_grid is None:
            return

        selected = getattr(self.state, "local_selected_mask", -1)
        limited = limited_indices(self.state.config.local)
        fresh_cache: Dict[tuple, QImage] = {}
        dodge_burn = palette_for(self.state.color_vision).dodge_burn
        for i, mask in enumerate(masks):
            is_selected = i == selected
            if len(mask.vertices) < min_points(mask.shape):
                self._local_mask_screen_polys.append([])
                self._local_mask_screen_ctrl.append([])
                continue
            ctrl = [self._raw_to_screen(rx, ry, uv_grid) for rx, ry in mask.vertices]
            working = self._local_edit_verts if is_selected else None
            draw_ctrl = working if working is not None else ctrl
            curve = outline_points(mask.shape, [(p.x(), p.y()) for p in draw_ctrl])
            self._local_mask_screen_polys.append([QPointF(x, y) for x, y in curve])
            self._local_mask_screen_ctrl.append(ctrl)

            if not mask.enabled or i in getattr(self.state, "local_hidden_masks", ()):
                continue
            outline = QColor(dodge_burn[1] if mask.stops > 0 else dodge_burn[0])
            max_alpha = 70 if is_selected else 32

            # A vertex drag skips the feathered fill; it re-rasters every frame. A gesture on
            # the selected mask drops its fill and the fills it overlaps, so the change under
            # them stays visible.
            if working is None and i not in self._local_muted_masks:
                # The engine feathers by the whole frame's short side, not the padded view's.
                scale = self._screen_per_raw_px()
                content = self._content_view_rect()
                sigma_screen = mask.feather * (
                    min(self.state.original_res) * scale if scale is not None else min(content.width(), content.height())
                )
                pad = 3.0 * sigma_screen + 2.0
                # A gradient has no boundary, and an inverted mask applies outside its own.
                # Rasterise both on the full frame, not on a padded bounding box.
                if mask.shape == MaskShape.GRADIENT or mask.invert:
                    box = self._content_view_rect()
                    x0, y0, bw, bh = box.x(), box.y(), box.width(), box.height()
                else:
                    xs = [x for x, _ in curve]
                    ys = [y for _, y in curve]
                    x0, y0 = min(xs) - pad, min(ys) - pad
                    bw, bh = max(xs) + pad - x0, max(ys) + pad - y0
                scale = min(1.0, _MASK_RASTER_MAX / max(bw, bh, 1.0))
                rw, rh = max(int(bw * scale), 2), max(int(bh * scale), 2)
                # Bbox-relative points are pan-invariant, so panning reuses the cache.
                local = tuple((round((p.x() - x0) * scale, 1), round((p.y() - y0) * scale, 1)) for p in draw_ctrl)

                tone = self._tone_tint(mask, metrics, x0, y0, bw, bh) if i in limited else None
                key = (mask.shape, mask.invert, local, rw, rh, round(sigma_screen * scale, 2), outline.rgb(), max_alpha, tone and tone[0])
                img = self._mask_img_cache.get(key)
                if img is None:
                    weight = tone[1](rw, rh) if tone else None
                    img = feathered_mask_image(mask.shape, local, rw, rh, sigma_screen * scale, outline, max_alpha, mask.invert, weight)
                fresh_cache[key] = img
                painter.drawImage(QRectF(x0, y0, bw, bh), img)

            if is_selected:
                outline_color = QColor(outline)
                outline_color.setAlpha(200)
                pen = QPen(outline_color, 2.6, Qt.PenStyle.SolidLine)
            else:
                pen = QPen(with_alpha(THEME.mark_photo, 110), 1.4, Qt.PenStyle.SolidLine)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            if mask.shape == MaskShape.GRADIENT:
                self._draw_gradient_axis(painter, draw_ctrl[0], draw_ctrl[1])
            else:
                painter.drawPolygon(QPolygonF([QPointF(x, y) for x, y in curve]))

            if is_selected and self._tool_mode in _LOCAL_TOOLS and not self._lasso_drawing:
                self._draw_local_handles(painter, mask.shape, draw_ctrl, outline)
        self._mask_img_cache = fresh_cache

    def _tone_tint(self, mask: Any, metrics: Dict[str, Any], x0: float, y0: float, bw: float, bh: float) -> Optional[Tuple[tuple, Any]]:
        """(cache key, weight builder) for a tone-limited mask's tint over the screen box
        (x0, y0, bw, bh); None before a render has published the normalized log."""
        lum = self._tone_luma(metrics)
        if lum is None:
            return None
        content = self._content_view_rect()
        if content.width() <= 0 or content.height() <= 0:
            return None
        conf = self.state.config
        edges = key_edges(mask, conf.exposure, conf.process.process_mode, metrics)
        roi = metrics.get("active_roi")
        crop_full = bool(metrics.get("crop_preview_full"))
        # Box relative to the content, so panning reuses the cache.
        bx, by = x0 - content.x(), y0 - content.y()
        key = (
            metrics.get("render_serial"),
            edges,
            roi,
            crop_full,
            round(bx, 1),
            round(by, 1),
            round(content.width(), 1),
            round(content.height(), 1),
        )

        def build(rw: int, rh: int) -> np.ndarray:
            u = (bx + (np.arange(rw) + 0.5) * bw / rw) / content.width()
            v = (by + (np.arange(rh) + 0.5) * bh / rh) / content.height()
            return tone_weight(lum, edges, u, v, roi, crop_full)

        return key, build

    def _tone_luma(self, metrics: Dict[str, Any]) -> Optional[np.ndarray]:
        """The normalized log's luma, read back once per render."""
        nl = metrics.get("normalized_log")
        if nl is None:
            return None
        serial = metrics.get("render_serial")
        if self._tone_luma_cache is not None and serial is not None and self._tone_luma_cache[0] == serial:
            return self._tone_luma_cache[1]
        arr = nl if isinstance(nl, np.ndarray) else np.asarray(nl.readback_region(0, 0, nl.width, nl.height), dtype=np.float32)
        lum = (LUMA_R * arr[..., 0] + LUMA_G * arr[..., 1] + LUMA_B * arr[..., 2]).astype(np.float32)
        self._tone_luma_cache = (serial, lum)
        return lum

    def _draw_gradient_axis(self, painter: QPainter, a: QPointF, b: QPointF) -> None:
        """Draw the card edge. A solid line shows full exposure, a dashed line shows
        zero exposure, and a third line joins them."""
        dx, dy = b.x() - a.x(), b.y() - a.y()
        length = math.hypot(dx, dy)
        if length < 1e-3:
            return
        # Make the perpendicular long enough to cross the frame at any angle.
        span = self._content_view_rect()
        reach = math.hypot(span.width(), span.height())
        px, py = -dy / length * reach, dx / length * reach
        pen = painter.pen()
        for point, style in ((a, Qt.PenStyle.SolidLine), (b, Qt.PenStyle.DashLine)):
            edge = QPen(pen)
            edge.setStyle(style)
            painter.setPen(edge)
            painter.drawLine(QPointF(point.x() - px, point.y() - py), QPointF(point.x() + px, point.y() + py))
        painter.setPen(pen)
        painter.drawLine(a, b)

    def _frame_name(self) -> str:
        path = self.state.current_file_path
        return os.path.basename(path) if path else ""

    def recipe(self, *, brief: bool = False, with_frame: bool = True) -> List[str]:
        """The print recipe with the metered values the sliders show."""
        conf = self.state.config
        meters = self.state.auto_meters.get(self.state.current_file_hash or "", {})
        exposure = replace(printed_exposure(conf.process, conf.exposure), **shown_values(conf, meters))
        local = printed_local(conf.process, conf.local)
        return recipe_lines(exposure, local, conf.finish, frame=self._frame_name() if with_frame else "", brief=brief)

    def _draw_printing_notes(self, painter: QPainter) -> None:
        """The printer's marked-up work print: hatched burns, open dodges, ±stop badges,
        and the print recipe. A hidden (eye-off) mask still burns, so it stays on the map;
        a disabled one prints nothing, so it is left off."""
        rect = self._content_view_rect()
        conf = self.state.config
        notes_by_number = {n.number: n for n in mask_notes(printed_local(conf.process, conf.local), conf.exposure.grade)}
        polys = [
            (notes_outline(mask.shape, ctrl, rect), notes_by_number[i + 1])
            for i, (mask, ctrl) in enumerate(zip(self.state.config.local.masks, self._local_mask_screen_ctrl))
            if mask.enabled and len(ctrl) >= min_points(mask.shape)
        ]
        with self._on_film(painter):
            paint_map(painter, polys, palette_for(self.state.color_vision).dodge_burn)
        rect = self._film_box() or rect
        paint_card(painter, QPointF(rect.x() + _NOTES_CARD_INSET_PX, rect.y() + _NOTES_CARD_TOP_PX), self.recipe())

    def printing_notes_sheet(self) -> Optional[QImage]:
        """The exportable notes sheet: the frame the canvas rendered, the map baked on
        it, and the recipe in a band below. None when there is nothing to annotate.

        Converted for sRGB, not the monitor: the sheet is saved as an untagged JPEG."""
        if self.film is not None and self._tool_mode != ToolMode.CROP_MANUAL:
            return None  # a drag, or its print on the way: the masks have no place on it yet
        buf = self.shown_frame()
        if buf is None:
            return None
        img = ImageConverter.to_qimage(buf, self._display_cs, None, self._proof)
        with self.state.metrics_lock:
            uv_grid = self.state.last_metrics.get("uv_grid")
        if self.film is not None and uv_grid is not None:
            uv_grid = self.film.turned(uv_grid)
        if uv_grid is None and self.state.config.local.masks:
            return None
        return notes_sheet(
            img,
            self._content_rect,
            printed_local(self.state.config.process, self.state.config.local),
            uv_grid,
            self.recipe(),
            palette_for(self.state.color_vision).dodge_burn,
            self.state.config.exposure.grade,
        )

    def _draw_local_handles(self, painter: QPainter, shape: MaskShape, ctrl_pts: List[QPointF], color: QColor) -> None:
        """Draw the vertex handles. Only a polygon gets the '+' discs, because only a
        polygon can take more points."""
        n = len(ctrl_pts)
        if n < 2:
            return

        # Edge-midpoint "add point" handles: white disc with a plus glyph.
        plus_pen = QPen(QColor(35, 35, 35, 235), 1.5)
        plus_pen.setCosmetic(True)
        for i in range(n if shape == MaskShape.POLYGON else 0):
            a, b = ctrl_pts[i], ctrl_pts[(i + 1) % n]
            m = QPointF((a.x() + b.x()) / 2.0, (a.y() + b.y()) / 2.0)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(with_alpha(THEME.mark_shadow, 130))
            painter.drawEllipse(m, 6.0, 6.0)
            painter.setBrush(with_alpha(THEME.mark_photo, 220))
            painter.drawEllipse(m, 5.0, 5.0)
            painter.setPen(plus_pen)
            painter.drawLine(QPointF(m.x() - 2.6, m.y()), QPointF(m.x() + 2.6, m.y()))
            painter.drawLine(QPointF(m.x(), m.y() - 2.6), QPointF(m.x(), m.y() + 2.6))

        # White halo behind a solid colored core so vertices read on any image.
        core = QColor(color)
        core.setAlpha(255)
        for p in ctrl_pts:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(with_alpha(THEME.mark_photo, 240))
            painter.drawEllipse(p, 7.0, 7.0)
            painter.setBrush(core)
            painter.drawEllipse(p, 5.0, 5.0)

    def _draw_lasso_in_progress(self, painter: QPainter) -> None:
        if not self._lasso_drawing or not self._lasso_pts:
            return

        pen = QPen(QColor(THEME.mark_photo), 1.5, Qt.PenStyle.SolidLine)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)

        painter.drawPath(self._preview_curve_path(self._lasso_pts))

        first = self._lasso_pts[0]
        near_close = len(self._lasso_pts) >= 3 and (self._mouse_pos - first).manhattanLength() < _LASSO_SNAP_PX * 2
        mark = QColor(THEME.mark_photo) if near_close else with_alpha(THEME.mark_photo, 180)
        painter.setBrush(mark)
        painter.setPen(Qt.PenStyle.NoPen)
        r = 5.0 if near_close else 3.0
        painter.drawEllipse(first, r, r)

    def _draw_shape_in_progress(self, painter: QPainter) -> None:
        """Draw the oval or the card edge during the drag, in the lasso white."""
        if self._shape_draw_p1 is None or self._shape_draw_p2 is None:
            return
        pen = QPen(QColor(THEME.mark_photo), 1.5, Qt.PenStyle.SolidLine)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        if self._tool_mode == ToolMode.LOCAL_GRADIENT:
            self._draw_gradient_axis(painter, self._shape_draw_p1, self._shape_draw_p2)
            return
        ctrl = self._oval_ctrl_from_drag(self._shape_draw_p1, self._shape_draw_p2)
        curve = outline_points(MaskShape.OVAL, [(p.x(), p.y()) for p in ctrl])
        painter.drawPolygon(QPolygonF([QPointF(x, y) for x, y in curve]))

    @staticmethod
    def _oval_ctrl_from_drag(p1: QPointF, p2: QPointF) -> List[QPointF]:
        """Convert a bounding-box drag to the oval centre and its two axis ends."""
        cx, cy = (p1.x() + p2.x()) / 2.0, (p1.y() + p2.y()) / 2.0
        return [QPointF(cx, cy), QPointF(p2.x(), cy), QPointF(cx, p2.y())]

    def _map_to_image_coords(self, screen_pos: QPointF) -> Optional[Tuple[float, float]]:
        coords = self._map_to_image_coords_unbounded(screen_pos)
        # Tools clamp a stroke to the picture's edge, which can come out a rounding error past 1.
        if coords is None or not all(-1e-6 <= c <= 1.0 + 1e-6 for c in coords):
            return None
        return min(max(coords[0], 0.0), 1.0), min(max(coords[1], 0.0), 1.0)

    def image_coords_at(self, screen_pos: QPointF) -> Optional[Tuple[float, float]]:
        """Viewport-normalized coordinates of a widget position, or None off the frame."""
        return self._map_to_image_coords(screen_pos)

    def _map_to_image_coords_unbounded(self, screen_pos: QPointF) -> Optional[Tuple[float, float]]:
        """As `_map_to_image_coords`, but keeps points off the frame.

        A mask handle can sit outside the picture. A card edge needs this: to burn a
        full corner at an angle, its line must start beyond that corner.
        """
        rect = self._content_view_rect()
        if rect.isEmpty():
            return None
        x, y = (screen_pos.x() - rect.x()) / rect.width(), (screen_pos.y() - rect.y()) / rect.height()
        return (x, y) if self.film is None else self.film.on_film(x, y)

    def _record_event_pos(self, pos: QPointF) -> bool:
        next_pos = pos if self._in_viewport(pos) else self._parked_mouse_pos()
        moved = next_pos != self._mouse_pos
        self._mouse_pos = next_pos
        if moved:
            self._heal_hover_key = None
        return moved

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._record_event_pos(event.position()):
            self.sync_retouch_hover()
        # While the strip is up the canvas is a picker: a click keeps a patch, and no tool or
        # pan gets the event.
        if event.button() == Qt.MouseButton.LeftButton and self.state.test_strip:
            if self.state.test_strip_expanded is not None:
                event.accept()
                return
            coords = self._map_to_image_coords(event.position())
            cell = self._strip_cell_at(*coords) if coords is not None else None
            if cell is not None:
                self.test_strip_picked.emit(*cell)
            if coords is not None:
                event.accept()
                return

        # A selected mask is editable even without the Draw Mask tool (grab a handle).
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._tool_mode == ToolMode.NONE
            and not self._pan_owned()
            and self._try_start_vertex_edit(event.position())
        ):
            event.accept()
            return

        # Before the pan branch: pan claims the left button whenever the view is zoomed in,
        # which would swallow every grab of the divider.
        if event.button() == Qt.MouseButton.LeftButton and not self._pan_owned() and self._hit_compare_split(event.position()):
            self._split_dragging = True
            self.setCursor(Qt.CursorShape.SplitHCursor)
            event.accept()
            return

        parent = self.parent()
        space_pan = parent is not None and bool(getattr(parent, "_space_pan_held", False))
        if event.button() == Qt.MouseButton.MiddleButton or (
            event.button() == Qt.MouseButton.LeftButton and self.zoom_level > 1.0 and (self._tool_mode == ToolMode.NONE or space_pan)
        ):
            if parent is not None:
                parent._is_panning = True
                parent._last_mouse_pos = event.position()
                parent.setCursor(Qt.CursorShape.ClosedHandCursor)
            self._hovered_heal = None
            self._sync_tool_cursor()
            self.update()
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and space_pan:
            event.accept()
            return

        # A right press over the frame arms an exclusion drag while Optical Removal is on.
        # It stays a press until the release says which it was: a drag paints, a click gets
        # the context menu the armed state held back.
        if event.button() == Qt.MouseButton.RightButton and self._pan_owned():
            event.accept()
            return
        if event.button() == Qt.MouseButton.RightButton and self.state.config.retouch.dust_remove and self._takes_repairs(event.position()):
            self._exclude_drag_pts = [event.position()]
            event.accept()
            return

        # Tool placements are left-click only: right-click falls through to the context menu
        # without dropping a lasso vertex, scratch point or heal.
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return

        if self._tool_mode in RETOUCH_TOOLS and not self._takes_repairs(event.position()):
            event.accept()
            return

        if self._tool_mode == ToolMode.LOCAL_DRAW:
            self._handle_lasso_press(event.position())
            event.accept()
            return

        if self._tool_mode in (ToolMode.LOCAL_OVAL, ToolMode.LOCAL_GRADIENT):
            self._handle_shape_press(event.position())
            event.accept()
            return

        if self._tool_mode == ToolMode.SCRATCH_PICK:
            if self._content_view_rect().contains(event.position()):
                self._scratch_pts.append(event.position())
                self._hovered_heal = None
                self.update()
            event.accept()
            return

        if self._tool_mode == ToolMode.CLONE and event.modifiers() & Qt.KeyboardModifier.AltModifier:
            coords = self._map_to_image_coords(event.position())
            if coords is not None:
                self.clone_source_picked.emit(*coords)
                self.update()
            event.accept()
            return

        if self._tool_mode in _BRUSH_TOOLS:
            # Heal commits on release: a plain click heals the spot, and a drag paints a
            # continuous stroke healed as one region, so one undo step and one render.
            if self._content_view_rect().contains(event.position()):
                self._heal_drag_pts = [event.position()]
                self._hovered_heal = None
                self.update()
            event.accept()
            return

        if self._tool_mode == ToolMode.STRAIGHTEN:
            # Left-click draws the reference line; other buttons pass through.
            if event.button() == Qt.MouseButton.LeftButton:
                if self._view_rect.contains(event.position()):
                    self._straighten_p1 = event.position()
                    self._straighten_p2 = event.position()
                    self._hold_level_line()
                    self._begin_auto_pan(event.position())
                    self.update()
                event.accept()
                return

        if self._tool_mode == ToolMode.KEYSTONE_LINES:
            if self._view_rect.contains(event.position()):
                self._keystone_draw_p1 = event.position()
                self._keystone_draw_p2 = event.position()
                self._begin_auto_pan(event.position())
                self.update()
            event.accept()
            return

        if self._tool_mode == ToolMode.ANALYSIS_DRAW:
            self._start_analysis_drag(event.position())
            self.update()
            event.accept()
            return

        # A placed pin is a handle, so grabbing one drags it and only a press on bare frame
        # drops a new pin.
        if self._tool_mode == ToolMode.ZONE_PLACE:
            hit = self._hit_zone_pin(event.position())
            if hit is not None:
                self._pin_drag_index = hit
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                event.accept()
                return

        coords = self._map_to_image_coords(event.position())
        if coords is not None:
            self.clicked.emit(*coords)

        # Not gated on coords. The crop rect lives in view-rect space, so its handles sit on the
        # frame edge, and outside the content rect entirely once a print border insets it.
        # _update_crop_hover_cursor hit-tests them by distance and offers the resize, so a press
        # within the same grab radius must take it.
        grab = self._view_rect.adjusted(-_CROP_HANDLE_PX, -_CROP_HANDLE_PX, _CROP_HANDLE_PX, _CROP_HANDLE_PX)
        if self._tool_mode == ToolMode.CROP_MANUAL and (
            grab.contains(event.position()) or self._hit_test_rotation_handle(event.position())
        ):
            self._start_crop_drag(event.position())
            if self._crop_drag_mode in ("corner", "edge", "move", "draw"):
                self._begin_auto_pan(event.position())

        if coords is not None or self._crop_drag_mode is not None:
            self.update()

    def _zone_pin_screen_points(self) -> List[QPointF]:
        rect = self._content_view_rect()
        if rect.isEmpty():
            return []
        return [QPointF(rect.x() + p.nx * rect.width(), rect.y() + p.ny * rect.height()) for p in self.state.zone_pins]

    def _hit_compare_split(self, pos: QPointF) -> bool:
        """True when `pos` is on the before/after divider. Only with no tool armed: a tool
        owns its clicks, and the divider spans the whole frame height."""
        if (
            not self._compare_split_active()
            or self._compare_hold_active()
            or not self.content_aligned()
            or self._tool_mode != ToolMode.NONE
        ):
            return False
        rect = self._content_view_rect()
        if rect.isEmpty() or not (rect.top() <= pos.y() <= rect.bottom()):
            return False
        return abs(pos.x() - self._split_screen_x()) <= _SPLIT_GRAB_PX

    def _hit_zone_pin(self, pos: QPointF) -> Optional[int]:
        """Index of the pin under `pos` (nearest wins when they overlap), else None."""
        best, best_d = None, _PIN_GRAB_PX * _PIN_GRAB_PX
        for i, p in enumerate(self._zone_pin_screen_points()):
            d = (pos.x() - p.x()) ** 2 + (pos.y() - p.y()) ** 2
            if d <= best_d:
                best, best_d = i, d
        return best

    def _clamped_content_norm(self, pos: QPointF) -> Optional[Tuple[float, float]]:
        """Content-normalized `pos`, clamped to the frame so a drag past the edge keeps
        tracking."""
        rect = self._content_view_rect()
        if rect.isEmpty():
            return None
        px = float(np.clip(pos.x(), rect.left(), rect.right()))
        py = float(np.clip(pos.y(), rect.top(), rect.bottom()))
        return (px - rect.x()) / rect.width(), (py - rect.y()) / rect.height()

    def _start_analysis_drag(self, pos: QPointF) -> None:
        if self._view_rect.isEmpty():
            return
        rect = self._analysis_rect_screen()
        if rect is not None and rect.contains(pos):
            self._analysis_drag_mode = "move"
            self._analysis_press_norm = self._screen_to_norm(pos)
            self._analysis_orig_rect = self._analysis_rect_norm
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        # Fresh region: drag out a new rectangle.
        px = np.clip(pos.x(), self._view_rect.left(), self._view_rect.right())
        py = np.clip(pos.y(), self._view_rect.top(), self._view_rect.bottom())
        self._analysis_drag_mode = "draw"
        self._analysis_draw_p1 = QPointF(px, py)
        self._analysis_draw_p2 = QPointF(px, py)

    def _start_crop_drag(self, pos: QPointF) -> None:
        if self._view_rect.isEmpty():
            return

        # Rotation handles live outside the crop box, so they cannot collide with the corner and
        # move hit areas. Test them first anyway.
        if self._hit_test_rotation_handle(pos) and self._crop_rect_norm is not None:
            x1, y1, x2, y2 = self._crop_rect_norm
            self._crop_drag_mode = "rotate"
            self._rotate_center = self._norm_to_screen((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            self._rotate_press = pos
            self._rotate_start_fine = self.state.config.geometry.fine_rotation
            self._rotate_current = None
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return

        corners = self._crop_corner_screen_points()
        corner = self._hit_test_crop_corner(pos, corners) if corners else None
        if corner is not None and corners is not None:
            anchor_name = {"tl": "br", "tr": "bl", "br": "tl", "bl": "tr"}[corner]
            self._crop_drag_mode = "corner"
            self._crop_anchor_screen = corners[anchor_name]
            self._crop_orig_rect = self._crop_rect_norm
            self.setCursor(Qt.CursorShape.SizeFDiagCursor if corner in ("tl", "br") else Qt.CursorShape.SizeBDiagCursor)
            return

        edges = self._crop_edge_handle_screen_points()
        edge = self._hit_test_crop_edge(pos, edges) if edges else None
        if edge is not None:
            self._crop_drag_mode = "edge"
            self._crop_edge_which = edge
            self.setCursor(Qt.CursorShape.SizeHorCursor if edge in ("left", "right") else Qt.CursorShape.SizeVerCursor)
            return

        if corners is not None and QPolygonF(list(corners.values())).containsPoint(pos, Qt.FillRule.OddEvenFill):
            self._crop_drag_mode = "move"
            self._crop_press_norm = self._screen_to_norm(pos)
            self._crop_orig_rect = self._crop_rect_norm
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return

        # Clicked outside the existing rect: draw a fresh one, disarmed until slop travel when a
        # rect already exists.
        px = np.clip(pos.x(), self._view_rect.left(), self._view_rect.right())
        py = np.clip(pos.y(), self._view_rect.top(), self._view_rect.bottom())
        self._crop_drag_mode = "draw"
        self._crop_draw_armed = self._crop_rect_norm is None
        self._crop_draw_p1 = QPointF(px, py)
        self._crop_draw_p2 = QPointF(px, py)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        self._record_event_pos(event.position())
        self._track_auto_pan_pointer(event.position())
        if self.state.zones_overlay:
            self._update_zone_hover(event.position())

        # An exclusion drag owns the mouse like the divider does below: it is painting, and a
        # tool or a pan reading the same motion would act on it twice. Sampled at half the
        # brush radius, so the committed disks overlap into a band, and clamped to the frame.
        if self._exclude_drag_pts and event.buttons() & Qt.MouseButton.RightButton:
            self._sync_tool_cursor()
            rect = self._editable_retouch_rect()
            if not rect.isEmpty():
                pos = QPointF(
                    float(np.clip(event.position().x(), rect.left(), rect.right())),
                    float(np.clip(event.position().y(), rect.top(), rect.bottom())),
                )
                spacing = max(6.0, self._brush_screen_radius(self.state.config.retouch.manual_dust_size) * 0.5)
                if (pos - self._exclude_drag_pts[-1]).manhattanLength() >= spacing:
                    self._exclude_drag_pts.append(pos)
                    self._hovered_heal = None
            self.update()
            event.accept()
            return

        # First: a divider drag owns the mouse, and no tool or readout should see it.
        if self._split_dragging:
            rect = self._content_view_rect()
            if not rect.isEmpty():
                self.state.compare_split = float(np.clip((event.position().x() - rect.x()) / rect.width(), 0.0, 1.0))
                gpu = getattr(self.parent(), "gpu_widget", None)
                if gpu is not None and gpu.isVisible():
                    gpu.set_compare_split(self.state.compare_split)
                self.update()
            event.accept()
            return

        coords = self._map_to_image_coords(event.position())
        if coords is not None:
            self.cursor_moved.emit(*coords)
        else:
            self.cursor_left.emit()

        if self._tool_mode == ToolMode.ZONE_PLACE and self._pin_drag_index is not None:
            norm = self._clamped_content_norm(event.position())
            if norm is not None:
                self.zone_pin_moved.emit(self._pin_drag_index, norm[0], norm[1], False)
            event.accept()
            return

        self._sync_tool_cursor()
        parent = self.parent()
        if parent is not None and getattr(parent, "_is_panning", False):
            delta = event.position() - parent._last_mouse_pos
            parent._last_mouse_pos = event.position()
            parent.pan_offset += QPointF(delta.x() / self.width(), delta.y() / self.height())
            parent._sync_transform()
            event.accept()
            return

        # Mask handles are not held inside the frame: a card edge burning a full corner at an
        # angle has its line outside the picture.
        if self._local_drag_vertex is not None and self._local_edit_verts is not None and not self._view_rect.isEmpty():
            pos = event.position()
            if self._local_drag_anchor is not None:
                delta = pos - self._local_drag_anchor
                self._local_drag_anchor = pos
                self._local_edit_verts = [p + delta for p in self._local_edit_verts]
            else:
                self._local_edit_verts[self._local_drag_vertex] = pos
            self.update()
            event.accept()
            return

        if self._shape_draw_p1 is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self._shape_draw_p2 = event.position()
            self.update()
            event.accept()
            return

        # Painting a heal stroke: accumulate the drag path, spaced by half the brush radius so
        # long drags stay a reasonable number of capsule segments, and clamped to the image so
        # the stroke cannot run off into the border.
        if self._tool_mode in _BRUSH_TOOLS and self._heal_drag_pts and event.buttons() & Qt.MouseButton.LeftButton:
            rect = self._editable_retouch_rect()
            if not rect.isEmpty():
                pos = QPointF(
                    float(np.clip(event.position().x(), rect.left(), rect.right())),
                    float(np.clip(event.position().y(), rect.top(), rect.bottom())),
                )
                spacing = max(6.0, self._brush_screen_radius(self.state.config.retouch.manual_dust_size) * 0.5)
                if (pos - self._heal_drag_pts[-1]).manhattanLength() >= spacing:
                    self._heal_drag_pts.append(pos)
            self.update()
            event.accept()
            return

        if self._analysis_drag_mode == "move" and self._analysis_press_norm is not None and self._analysis_orig_rect is not None:
            curr_norm = self._screen_to_norm(event.position())
            dx = curr_norm[0] - self._analysis_press_norm[0]
            dy = curr_norm[1] - self._analysis_press_norm[1]
            new_rect = translate_normalized_rect(self._analysis_orig_rect, dx, dy)
            if any(abs(a - b) > 5e-4 for a, b in zip(new_rect, self._analysis_rect_norm or new_rect)):
                self._analysis_rect_norm = new_rect
                self.analysis_rect_changed.emit(*new_rect, False)
                self.update()
            event.accept()
            return

        if self._analysis_drag_mode == "draw" and self._analysis_draw_p1 is not None:
            mx = np.clip(event.position().x(), self._view_rect.left(), self._view_rect.right())
            my = np.clip(event.position().y(), self._view_rect.top(), self._view_rect.bottom())
            self._analysis_draw_p2 = QPointF(mx, my)
            self.update()
            event.accept()
            return

        if self._crop_drag_mode == "rotate" and self._rotate_center is not None and self._rotate_press is not None:
            fine = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            angle = rotation_drag_angle(
                self._rotate_start_fine,
                (self._rotate_center.x(), self._rotate_center.y()),
                (self._rotate_press.x(), self._rotate_press.y()),
                (event.position().x(), event.position().y()),
                sensitivity=_ROT_FINE_SENSITIVITY if fine else 1.0,
            )
            if self._rotate_current is None or abs(angle - self._rotate_current) > 5e-3:
                self._rotate_current = angle
                self.crop_rotation_changed.emit(angle, False)
                self._sync_crop_rect()
                self._update_with_film()
            event.accept()
            return

        if self._update_tracked_gesture(event.position(), event.modifiers()):
            event.accept()
            return

        self._sync_heal_hover()
        self.update()

    def _selected_mask(self):
        """The selected mask and its screen control points, or None."""
        idx = getattr(self.state, "local_selected_mask", -1)
        masks = self.state.config.local.masks
        if render_path(self.state.config.process) is not RenderPath.PRINT:
            return None
        if 0 <= idx < len(masks) and idx < len(self._local_mask_screen_ctrl):
            pts = self._local_mask_screen_ctrl[idx]
            if len(pts) >= min_points(masks[idx].shape):
                return masks[idx], pts
        return None

    def _before_turn(self, pos: QPointF) -> QPointF:
        """`pos` where the marks of _on_film have it: on the film before the canvas turns it."""
        if self.film is None or self._view_rect.isEmpty():
            return pos
        v = self._view_rect
        x, y = self.film.on_film((pos.x() - v.x()) / v.width(), (pos.y() - v.y()) / v.height())
        return QPointF(v.x() + x * v.width(), v.y() + y * v.height())

    def _try_select_mask_at(self, pos: QPointF) -> bool:
        """Select the mask at `pos`, inside its outline. A card edge has no inside, so
        it hits near its axis. Returns True if a mask is hit."""
        pos = self._before_turn(pos)
        masks = self.state.config.local.masks
        for i, poly_pts in enumerate(self._local_mask_screen_polys):
            if i >= len(masks):
                break
            if masks[i].shape == MaskShape.GRADIENT:
                ctrl = self._local_mask_screen_ctrl[i]
                hit = len(ctrl) >= 2 and _distance_to_polyline(pos, ctrl) <= _CROP_HANDLE_PX
            else:
                hit = len(poly_pts) >= 3 and QPolygonF(poly_pts).containsPoint(pos, Qt.FillRule.OddEvenFill)
            if hit:
                self.local_mask_selected.emit(i)
                return True
        return False

    def _hit_local_vertex(self, pos: QPointF, pts: List[QPointF]) -> Optional[int]:
        for i, p in enumerate(pts):
            dx, dy = pos.x() - p.x(), pos.y() - p.y()
            if dx * dx + dy * dy <= _CROP_HANDLE_PX * _CROP_HANDLE_PX:
                return i
        return None

    def _hit_local_edge_midpoint(self, pos: QPointF, pts: List[QPointF]) -> Optional[int]:
        """Index i of the edge (i, i+1) whose midpoint handle is under `pos`."""
        n = len(pts)
        for i in range(n):
            a, b = pts[i], pts[(i + 1) % n]
            mx, my = (a.x() + b.x()) / 2.0, (a.y() + b.y()) / 2.0
            dx, dy = pos.x() - mx, pos.y() - my
            if dx * dx + dy * dy <= _CROP_HANDLE_PX * _CROP_HANDLE_PX:
                return i
        return None

    def try_delete_local_vertex(self, pos: QPointF) -> bool:
        """Delete the vertex at `pos` from the selected mask. Only a polygon can lose a
        point. Returns True if handled."""
        selected = self._selected_mask()
        if selected is None or selected[0].shape != MaskShape.POLYGON:
            return False
        vi = self._hit_local_vertex(self._before_turn(pos), selected[1])
        if vi is None:
            return False
        self.local_vertex_deleted.emit(getattr(self.state, "local_selected_mask", -1), vi)
        return True

    def _try_start_vertex_edit(self, pos: QPointF) -> bool:
        """Grab a selected-mask vertex, or insert one at an edge midpoint; True if there is one."""
        selected = self._selected_mask()
        if selected is None:
            return False
        mask, pts = selected
        at = self._before_turn(pos)
        vi = self._hit_local_vertex(at, pts)
        if vi is None and mask.shape == MaskShape.POLYGON:
            ei = self._hit_local_edge_midpoint(at, pts)
            if ei is not None:
                pts = list(pts)
                a, b = pts[ei], pts[(ei + 1) % len(pts)]
                pts.insert(ei + 1, QPointF((a.x() + b.x()) / 2.0, (a.y() + b.y()) / 2.0))
                vi = ei + 1
        if vi is None:
            return False
        if self.film is not None:
            return True  # its handles move when the print lands, so this press grabs nothing
        self._local_edit_verts = list(pts)
        self._local_drag_vertex = vi
        # The oval centre moves its axes with it. All other handles move alone.
        self._local_drag_anchor = pos if (mask.shape == MaskShape.OVAL and vi == 0) else None
        self._mute_masks_for_gesture(True)
        self.update()
        return True

    def _handle_lasso_press(self, pos: QPointF) -> None:
        if not self._view_rect.contains(pos):
            return

        if not self._lasso_drawing:
            if self._try_start_vertex_edit(pos) or self._try_select_mask_at(pos):
                return
            self._lasso_drawing = True
            self._lasso_pts = [pos]
            self.update()
            return

        first = self._lasso_pts[0]
        if len(self._lasso_pts) >= 3 and (pos - first).manhattanLength() < _LASSO_SNAP_PX * 2:
            self._finish_lasso()
            return

        self._lasso_pts.append(pos)
        self.update()

    def _finish_lasso(self) -> None:
        pts = self._lasso_pts
        self._lasso_pts = []
        self._lasso_drawing = False
        self._emit_mask(MaskShape.POLYGON, pts)

    def _emit_mask(self, shape: MaskShape, pts: List[QPointF]) -> None:
        """Send the drawn points to the controller. A point off the frame is kept."""
        if len(pts) >= min_points(shape):
            vertices = [self._map_to_image_coords_unbounded(pt) for pt in pts]
            if all(v is not None for v in vertices):
                self.local_mask_created.emit(str(shape), vertices)
        self.update()

    def _handle_shape_press(self, pos: QPointF) -> None:
        """Start the drag of an oval or a card edge. A click on an existing mask
        selects that mask, as the lasso tool does. The drag can start off the frame."""
        if self._content_view_rect().isEmpty():
            return
        if self._try_start_vertex_edit(pos) or self._try_select_mask_at(pos):
            return
        self._shape_draw_p1 = pos
        self._shape_draw_p2 = pos
        self.update()

    def _finish_shape_draw(self, pos: QPointF) -> None:
        p1, self._shape_draw_p1, self._shape_draw_p2 = self._shape_draw_p1, None, None
        if p1 is None:
            return
        p2 = pos
        # A click without movement is an error. Do not make a mask with no size.
        if (p2 - p1).manhattanLength() < 8.0:
            self.update()
            return
        if self._tool_mode == ToolMode.LOCAL_GRADIENT:
            self._emit_mask(MaskShape.GRADIENT, [p1, p2])
        else:
            self._emit_mask(MaskShape.OVAL, self._oval_ctrl_from_drag(p1, p2))

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if self._record_event_pos(event.position()):
            self.sync_retouch_hover()
        if self._pan_owned():
            event.accept()
            return
        if self._tool_mode == ToolMode.LOCAL_DRAW and self._lasso_drawing and not self.state.test_strip:
            self._finish_lasso()
            event.accept()
            return
        if self._tool_mode == ToolMode.SCRATCH_PICK and self._scratch_pts and self._takes_repairs(event.position()):
            self._finish_scratch()
            event.accept()
            return
        # Double-clicking inside the crop box confirms the crop and closes the tool, so the user
        # never leaves the canvas to press the Crop button again.
        if self._tool_mode == ToolMode.CROP_MANUAL:
            corners = self._crop_corner_screen_points()
            if corners is not None and QPolygonF(list(corners.values())).containsPoint(event.position(), Qt.FillRule.OddEvenFill):
                self._end_crop_drag()
                self.crop_confirmed.emit()
                event.accept()
                return
        # Double-clicking inside the analysis region confirms it and closes the tool.
        if self._tool_mode == ToolMode.ANALYSIS_DRAW:
            rect = self._analysis_rect_screen()
            if rect is not None and rect.contains(event.position()):
                self._end_analysis_drag()
                self.analysis_confirmed.emit()
                event.accept()
                return
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._tool_mode == ToolMode.NONE
            and not self.state.test_strip
            and not self._hit_compare_split(event.position())
            and self._view_rect.contains(event.position())
        ):
            self.zoom_toggle_requested.emit(event.position())
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def _finish_draw_if_active(self) -> None:
        if self.state.test_strip and self.state.test_strip_expanded is not None:
            self.paper_strip_kept.emit()
        elif self._tool_mode == ToolMode.SCRATCH_PICK and self._scratch_pts:
            if self._takes_repairs():
                self._finish_scratch()
        elif self._tool_mode == ToolMode.LOCAL_DRAW and self._lasso_drawing and len(self._lasso_pts) >= 3:
            self._finish_lasso()
        elif self._tool_mode == ToolMode.CROP_MANUAL:
            self._end_crop_drag()
            self.crop_confirmed.emit()
        elif self._tool_mode == ToolMode.ANALYSIS_DRAW:
            self._end_analysis_drag()
            self.analysis_confirmed.emit()
        elif self._tool_mode == ToolMode.ZONE_PLACE and self.state.zone_pins:
            self.zone_placement_confirmed.emit()

    def finish_in_progress(self) -> None:
        """What Enter does: close the scratch, lasso, crop or zone pins being drawn, or keep the
        paper shown full frame."""
        self._finish_draw_if_active()

    def has_scratch_points(self) -> bool:
        return bool(self._scratch_pts)

    def confirm_scratch(self) -> None:
        """Commit the in-progress scratch polyline (same as double-click / Enter)."""
        if self._tool_mode == ToolMode.SCRATCH_PICK and self._scratch_pts and self._takes_repairs():
            self._finish_scratch()

    def undo_last_scratch_point(self) -> None:
        """Step back one click-point of the in-progress scratch polyline."""
        if self._tool_mode == ToolMode.SCRATCH_PICK and self._scratch_pts and self._takes_repairs():
            self._scratch_pts.pop()
            if not self._scratch_pts:
                self._sync_heal_hover()
            self.update()

    def handle_retouch_backspace(self) -> None:
        if self._tool_mode == ToolMode.SCRATCH_PICK and self._scratch_pts:
            if self._takes_repairs():
                self.undo_last_scratch_point()
            return
        self.delete_hovered_heal()

    def _text_input_owns_keys(self) -> bool:
        if QApplication.activeModalWidget() is not None:
            return True
        if QApplication.activePopupWidget() is not None and self._menu_pos is None:
            return True
        return is_text_input_focused()

    def retouch_hit_at(self, pos: QPointF) -> Optional[Tuple[str, int]]:
        """Visible placed repair under `pos`, or None when hidden by a view or an active gesture."""
        if self._tool_mode not in RETOUCH_TOOLS or not self._retouch_repairs_visible(pos):
            return None
        if self._heal_drag_pts or self._exclude_drag_pts or self._scratch_pts:
            return None
        if self._tool_mode == ToolMode.CLONE and self.state.clone_picking:
            return None
        if self._pan_owned():
            return None
        return self.heal_hit_test(pos)

    def _current_heal_hover(self) -> Optional[Tuple[str, int]]:
        if self._text_input_owns_keys():
            return None
        pos = self._menu_pos if self._menu_pos is not None else self._mouse_pos
        if pos.x() < 0.0 or pos.y() < 0.0:
            return None
        return self.retouch_hit_at(pos)

    def _line_hover_source_key(self) -> tuple:
        with self.state.metrics_lock:
            uv_grid = self.state.last_metrics.get("uv_grid")
        return (id(self.state.preview_raw), id(uv_grid), self.state.config.retouch.scratch_threshold)

    def _clear_line_hover(self) -> bool:
        self._line_hover_timer.stop()
        self._line_hover_pos = None
        self._line_hover_source = None
        if self._line_hover is not None:
            self._line_hover = None
            return True
        return False

    def _sync_tool_cursor(self) -> None:
        editable = self._editable_retouch_rect()
        drop_heal = bool(self._heal_drag_pts) and (editable.isEmpty() or self._pan_owned() or self._heal_drag_pts[0].x() < editable.left())
        drop_excl = bool(self._exclude_drag_pts) and (
            editable.isEmpty() or self._pan_owned() or self._exclude_drag_pts[0].x() < editable.left()
        )
        if drop_heal or drop_excl:
            if drop_heal:
                self._heal_drag_pts = []
            if drop_excl:
                self._exclude_drag_pts = []
            self.update()
        parent = self.parent()
        if parent is not None and getattr(parent, "_is_panning", False):
            self._clear_line_hover()
            self.unsetCursor()
            return
        if (
            self._split_dragging
            or self._pin_drag_index is not None
            or self._crop_drag_mode is not None
            or self._analysis_drag_mode is not None
        ):
            return
        pos = self._mouse_pos
        in_view = self._in_viewport(pos)
        coords = self._map_to_image_coords(pos) if in_view else None
        if self.state.test_strip:
            if self._clear_line_hover():
                self.update()
            picking = coords is not None and self.state.test_strip_expanded is None
            hover = self._strip_cell_at(*coords) if picking else None
            if hover != self._strip_hover:
                self._strip_hover = hover
                self.update()
            self.setCursor(Qt.CursorShape.PointingHandCursor if hover is not None else Qt.CursorShape.ArrowCursor)
            return
        if self._pan_owned():
            if self._clear_line_hover():
                self.update()
            self.unsetCursor()
            return
        # Placement tools fall back to the arrow wherever the frame cannot take a pick or repair.
        if self._tool_mode == ToolMode.WB_PICK:
            if coords is None:
                self.setCursor(Qt.CursorShape.ArrowCursor)
            else:
                self.unsetCursor()
            return
        if self._tool_mode in (ToolMode.DUST_PICK, ToolMode.SCRATCH_PICK, ToolMode.CLONE):
            if self._retouch_repairs_visible(pos):
                self.unsetCursor()
            else:
                self.setCursor(Qt.CursorShape.ArrowCursor)
            return
        if self._tool_mode == ToolMode.SCRATCH_LINE:
            if self._retouch_repairs_visible(pos):
                self.setCursor(Qt.CursorShape.CrossCursor)
                source_key = self._line_hover_source_key()
                if self._line_hover_pos != pos or self._line_hover_source != source_key:
                    if self._line_hover_source != source_key and self._line_hover is not None:
                        self._line_hover = None
                        self.update()
                    self._line_hover_pos = pos
                    self._line_hover_source = source_key
                    self._line_hover_timer.start(_LINE_HOVER_DEBOUNCE_MS)
            else:
                if self._clear_line_hover():
                    self.update()
                self.setCursor(Qt.CursorShape.ArrowCursor)
            return
        if self._tool_mode == ToolMode.ZONE_PLACE:
            if in_view and self._hit_zone_pin(pos) is not None:
                self.setCursor(Qt.CursorShape.OpenHandCursor)
            else:
                self.unsetCursor()
            return
        if self._tool_mode == ToolMode.CROP_MANUAL:
            if in_view:
                self._update_crop_hover_cursor(pos)
            else:
                self.unsetCursor()
            return
        if in_view and self._compare_split_active() and self._hit_compare_split(pos):
            self.setCursor(Qt.CursorShape.SplitHCursor)
        else:
            self.unsetCursor()

    def _sync_heal_hover(self) -> bool:
        hover = self._current_heal_hover()
        self._heal_hover_key = None
        if hover != self._hovered_heal:
            self._hovered_heal = hover
            return True
        return False

    def sync_retouch_hover(self) -> None:
        """Bring the tool cursor and the hovered repair up to date, and repaint."""
        self._sync_tool_cursor()
        self._sync_heal_hover()
        self._update_with_film()

    def set_menu_pos(self, pos: Optional[QPointF]) -> None:
        self._menu_pos = pos
        if pos is None and self.isVisible():
            global_pos = QCursor.pos()
            if QApplication.widgetAt(global_pos) is self:
                self._record_event_pos(QPointF(self.mapFromGlobal(global_pos)))
            else:
                self._mouse_pos = self._parked_mouse_pos()
        self.sync_retouch_hover()

    def delete_hovered_heal(self) -> bool:
        """Delete the placed repair under the pointer while a retouch tool is active."""
        if self._menu_pos is not None:
            return False
        hit = self._current_heal_hover()
        if hit is None:
            return False
        self.heal_delete_requested.emit(*hit)
        self._sync_heal_hover()
        self.update()
        return True

    def _retouch_hit_reach(self) -> float:
        """Screen reach around a placed repair: the live retouch brush radius, with a minimum slop."""
        if self._tool_mode in (ToolMode.DUST_PICK, ToolMode.SCRATCH_PICK) or (
            self._tool_mode == ToolMode.CLONE and not self.state.clone_picking
        ):
            return max(_RETOUCH_HIT_SLOP_PX, self._brush_screen_radius(self.state.config.retouch.manual_dust_size))
        return _RETOUCH_HIT_SLOP_PX

    def heal_hit_test(self, pos: QPointF) -> Optional[Tuple[str, int]]:
        """Placed heal under `pos`, as ("stroke"|"spot"|"line"|"clone", index), or None.

        Mirrors the geometry `_draw_placed_heals` renders, hit as soon as the active brush circle touches it.
        """
        rect = self._content_view_rect()
        if rect.isEmpty() or not self._in_viewport(pos) or not rect.contains(pos):
            return None
        split_x = self._split_screen_x() if self._compare_split_active() else None
        if split_x is not None and (float(self.state.compare_split) >= 1.0 - 1e-6 or pos.x() < split_x):
            return None
        conf = self.state.config.retouch
        if not (conf.manual_heal_strokes or conf.manual_dust_spots or conf.scratch_lines or conf.clone_strokes):
            return None
        with self.state.metrics_lock:
            uv_grid = self.state.last_metrics.get("uv_grid")
        if uv_grid is None:
            return None

        entries = self._placed_heal_geometry(conf, uv_grid)
        best_pin: Optional[Tuple[str, int]] = None
        best_pin_d = _RETOUCH_PIN_HIT_PX
        for kind, i, pin, _screen_pts, _radius in entries:
            if split_x is not None and pin.x() < split_x:
                continue
            d = math.hypot(pos.x() - pin.x(), pos.y() - pin.y())
            if d <= best_pin_d:
                best_pin = (kind, i)
                best_pin_d = d
        if best_pin is not None:
            return best_pin

        reach = self._retouch_hit_reach()
        best: Optional[Tuple[str, int]] = None
        best_score = (float("inf"), float("inf"))
        for kind, i, _pin, screen_pts, radius in entries:
            score = _visible_capsule_score(pos, screen_pts, radius, split_x)
            if score is not None and score[0] <= reach and score <= best_score:
                best = (kind, i)
                best_score = score
        return best

    def _finish_scratch(self) -> None:
        pts = self._scratch_pts
        self._scratch_pts = []
        # The double-click lands as an extra press at the previous point, so drop near-duplicates.
        deduped: List[QPointF] = []
        for pt in pts:
            if not deduped or (pt - deduped[-1]).manhattanLength() > 2.0:
                deduped.append(pt)
        vertices = []
        for pt in deduped:
            coords = self._map_to_image_coords(pt)
            if coords is None:
                self._sync_heal_hover()
                self.update()
                return
            vertices.append(coords)
        if vertices:
            self.scratch_completed.emit(vertices)
        self._sync_heal_hover()
        self.update()

    def _draws_exclusion_brush(self) -> bool:
        """Armed to exclude on a right-click, the brush is what a click lays down and what a
        pinch sizes, so it is drawn in the band's amber with no tool active to draw it."""
        return self._tool_mode == ToolMode.NONE and self.state.config.retouch.dust_remove and self._right_click_excludes()

    def _right_click_excludes(self) -> bool:
        """Whether a plain right-click excludes instead of opening the menu. The retouch tools
        keep theirs: right-click is how a heal is deleted while one is live."""
        return self.state.right_click_excludes and self._tool_mode not in RETOUCH_TOOLS

    def contextMenuEvent(self, event) -> None:
        # An armed right press may still become an exclusion drag, so the menu waits for the
        # release to decide; a press that was never armed falls through to the canvas.
        if self._exclude_drag_pts:
            event.accept()
            return
        event.ignore()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        moved = self._record_event_pos(event.position())
        if self._exclude_drag_pts and event.button() == Qt.MouseButton.RightButton:
            pts = self._exclude_drag_pts
            self._exclude_drag_pts = []
            if self._takes_repairs():
                vertices = [c for c in (self._map_to_image_coords(p) for p in pts) if c is not None]
                if len(vertices) > 1 or (vertices and self._right_click_excludes()):
                    self.dust_exclusion_painted.emit(vertices)
                elif self.parent() is not None:
                    # The press never moved and a click is not set to exclude, so it was the
                    # right-click it looked like, and the menu contextMenuEvent held back is owed.
                    self.parent().show_canvas_menu(event.position(), event.globalPosition().toPoint())
            self.sync_retouch_hover()
            event.accept()
            return

        if self._split_dragging:
            self._split_dragging = False
            self._sync_tool_cursor()
            self.update()
            event.accept()
            return

        if self._pin_drag_index is not None:
            index, self._pin_drag_index = self._pin_drag_index, None
            norm = self._clamped_content_norm(event.position())
            if norm is not None:
                self.zone_pin_moved.emit(index, norm[0], norm[1], True)
            self._sync_tool_cursor()
            self.update()
            event.accept()
            return

        if self.parent() is not None and getattr(self.parent(), "_is_panning", False):
            self.parent()._is_panning = False
            self.parent().reset_tool_cursor()
            self.sync_retouch_hover()
            event.accept()
            return

        if self._tool_mode in _BRUSH_TOOLS and self._heal_drag_pts and event.button() == Qt.MouseButton.LeftButton:
            pts = self._heal_drag_pts
            self._heal_drag_pts = []
            rect = self._editable_retouch_rect()
            if not rect.isEmpty():
                end = QPointF(
                    float(np.clip(event.position().x(), rect.left(), rect.right())),
                    float(np.clip(event.position().y(), rect.top(), rect.bottom())),
                )
                if (end - pts[-1]).manhattanLength() > 2.0:
                    pts.append(end)
                vertices = [c for c in (self._map_to_image_coords(p) for p in pts) if c is not None]
                if len(vertices) == 1:
                    # Plain click: the classic single-spot heal.
                    self.clicked.emit(*vertices[0])
                elif len(vertices) > 1 and self._tool_mode == ToolMode.CLONE:
                    self.clone_stroke_completed.emit(vertices)
                elif len(vertices) > 1:
                    # Drag: the painted path becomes one multi-point heal stroke.
                    self.scratch_completed.emit(vertices)
            self.sync_retouch_hover()
            event.accept()
            return

        if self._shape_draw_p1 is not None and event.button() == Qt.MouseButton.LeftButton:
            self._finish_shape_draw(event.position())
            event.accept()
            return

        if self._local_drag_vertex is not None:
            verts = self._local_edit_verts or []
            selected = getattr(self.state, "local_selected_mask", -1)
            self._end_local_edit()
            if verts and selected >= 0 and not self._view_rect.isEmpty():
                vp = [self._map_to_image_coords_unbounded(p) for p in verts]
                if all(v is not None for v in vp):
                    self.local_mask_edited.emit(selected, vp)
            self.update()
            event.accept()
            return

        if self._tool_mode == ToolMode.STRAIGHTEN and self._straighten_p1 is not None:
            p1, p2 = self._straighten_p1, self._straighten_p2 or self._straighten_p1
            self._stop_auto_pan()
            self._straighten_p1 = None
            self._straighten_p2 = None
            dx, dy = p2.x() - p1.x(), p2.y() - p1.y()
            # Ignore accidental clicks: a reference line needs some length.
            if math.hypot(dx, dy) >= 8.0:
                self.straighten_completed.emit(straighten_delta_degrees(dx, dy))
            self.update()
            event.accept()
            return

        if self._tool_mode == ToolMode.KEYSTONE_LINES and self._keystone_draw_p1 is not None:
            p1, p2 = self._keystone_draw_p1, self._keystone_draw_p2 or self._keystone_draw_p1
            self._stop_auto_pan()
            self._keystone_draw_p1 = None
            self._keystone_draw_p2 = None
            if math.hypot(p2.x() - p1.x(), p2.y() - p1.y()) >= 8.0:
                edge = self._classify_keystone_edge(p1, p2)
                self._keystone_lines[edge] = (p1, p2)
                with self.state.metrics_lock:
                    uv_grid = self.state.last_metrics.get("uv_grid")
                c1, c2 = self._map_to_image_coords(p1), self._map_to_image_coords(p2)
                if uv_grid is not None and c1 is not None and c2 is not None:
                    r1 = CoordinateMapping.map_click_to_raw(c1[0], c1[1], uv_grid)
                    r2 = CoordinateMapping.map_click_to_raw(c2[0], c2[1], uv_grid)
                    self.keystone_line_marked.emit(edge, r1[0], r1[1], r2[0], r2[1])
            self.update()
            event.accept()
            return

        if self._crop_drag_mode == "rotate":
            if self._rotate_current is not None:
                self.crop_rotation_changed.emit(self._rotate_current, True)
            self._end_crop_drag()
            self._sync_tool_cursor()
            event.accept()
            return

        if self._crop_drag_mode in ("corner", "move", "edge"):
            if self._crop_rect_norm is not None:
                self.crop_rect_changed.emit(*self._crop_rect_norm, True)
            self._end_crop_drag()
            self._sync_tool_cursor()
            event.accept()
            return

        if self._crop_drag_mode == "draw":
            if not self._crop_draw_armed:
                hud = getattr(self.parent(), "hud", None)
                if hud is not None and not self._crop_redraw_hint_shown:
                    self._crop_redraw_hint_shown = True
                    hud.showMessage(tr("Drag outside the box to redraw the crop"), timeout=2500)
                self._end_crop_drag()
                self._sync_tool_cursor()
                self.update()
                event.accept()
                return
            r = self._drawn_crop()
            if r.width() > 5 and r.height() > 5:
                c1 = self._screen_to_norm(r.topLeft())
                c2 = self._screen_to_norm(r.bottomRight())
                rect = (min(c1[0], c2[0]), min(c1[1], c2[1]), max(c1[0], c2[0]), max(c1[1], c2[1]))
                self._crop_rect_norm = rect
                self.crop_rect_changed.emit(*rect, True)
            self._end_crop_drag()
            self._sync_tool_cursor()
            self.update()
            event.accept()
            return

        if self._analysis_drag_mode == "move":
            if self._analysis_rect_norm is not None:
                self.analysis_rect_changed.emit(*self._analysis_rect_norm, True)
            self._end_analysis_drag()
            self._sync_tool_cursor()
            event.accept()
            return

        if self._analysis_drag_mode == "draw":
            r = QRectF(self._analysis_draw_p1, self._analysis_draw_p2 or self._analysis_draw_p1).normalized()
            r = r.intersected(self._view_rect)
            if r.width() > 5 and r.height() > 5:
                c1 = self._screen_to_norm(r.topLeft())
                c2 = self._screen_to_norm(r.bottomRight())
                rect = (min(c1[0], c2[0]), min(c1[1], c2[1]), max(c1[0], c2[0]), max(c1[1], c2[1]))
                self._analysis_rect_norm = rect
                self.analysis_rect_changed.emit(*rect, True)
            self._end_analysis_drag()
            self._sync_tool_cursor()
            self.update()
            event.accept()
            return

        self._sync_tool_cursor()
        self._sync_heal_hover()
        if moved:
            self.update()

    def enterEvent(self, event) -> None:
        self._record_event_pos(event.position())
        self.sync_retouch_hover()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self.cursor_left.emit()
        # Park the cursor outside the view. Every cursor-following overlay (crosshair, brush
        # ring, loupe) reads _mouse_pos in paint, so a stale value leaves them drawn at the last
        # position.
        self._mouse_pos = self._parked_mouse_pos()
        self._strip_hover = None
        self._clear_line_hover()
        self._sync_tool_cursor()
        self._sync_heal_hover()
        self._set_zone_hover(None)
        self.update()
        super().leaveEvent(event)

    def hideEvent(self, event) -> None:
        self._stop_auto_pan()
        super().hideEvent(event)

    def changeEvent(self, event) -> None:
        if event.type() == QEvent.Type.EnabledChange and not self.isEnabled():
            self._stop_auto_pan()
        super().changeEvent(event)

    def focusOutEvent(self, event) -> None:
        self._stop_auto_pan()
        super().focusOutEvent(event)

    def event(self, event) -> bool:
        if event.type() == QEvent.Type.UngrabMouse:
            self._stop_auto_pan()
        return super().event(event)

    def update_overlay(self, filename: str, res: str, colorspace: str, extra: str, edits: int = 0) -> None:
        self.update()
