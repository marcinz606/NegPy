from negpy.kernel.system.i18n import tr
import math
from typing import Any, Callable, Iterator

import negpy_core
import numpy as np
from PyQt6 import sip
from PyQt6.QtCore import QEvent, QPoint, QPointF, QRect, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetricsF,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPaintEngine,
    QPen,
    QPixmap,
    QPolygonF,
    QRegion,
)
from PyQt6.QtWidgets import QWIDGETSIZE_MAX, QApplication, QBoxLayout, QHBoxLayout, QSizePolicy, QVBoxLayout, QWidget

from negpy.desktop.view.styles.color_vision import palette_for
from negpy.desktop.view.styles.templates import with_alpha, wrap_tooltip
from negpy.desktop.view.styles.theme import THEME
from negpy.features.exposure.models import ThinPrint


_CLIP_THRESH = 0.005  # fraction of pixels considered "clipping"


def _draw_plated_text(painter: QPainter, rect: QRect, flags: Qt.AlignmentFlag, text: str) -> None:
    """A chart label on a plate of the chart's own surface, so it reads over a bright trace."""
    box = painter.boundingRect(rect, flags, text).adjusted(-2, 0, 2, 0)
    painter.fillRect(box, with_alpha(THEME.bg_well, 215))
    painter.setPen(with_alpha(THEME.text_secondary, 230))
    painter.drawText(rect, flags, text)


def _draw_edged_text(painter: QPainter, center: QPointF, text: str) -> None:
    """A value inside a trace, edged in the chart's own surface so it hides as little of the trace as it can."""
    metrics = QFontMetricsF(painter.font())
    at = center + QPointF(-metrics.horizontalAdvance(text) / 2, (metrics.ascent() - metrics.descent()) / 2)
    outline = QPainterPath()
    outline.addText(at, painter.font(), text)
    edge = QPen(with_alpha(THEME.bg_well, 215), 4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    painter.strokePath(outline, edge)
    painter.setPen(QColor(THEME.text_secondary))
    painter.drawText(at, text)


def _draw_name(painter: QPainter, chart: QWidget, left: int = 0) -> None:
    """The chart's name in its top-left corner, because its segment over the chart is an icon alone."""
    name = chart.accessibleName()
    if not name:
        return
    font = QFont(chart.font())
    font.setPixelSize(THEME.font_size_small)
    font.setWeight(QFont.Weight.DemiBold)
    painter.setFont(font)
    corner = chart.rect().adjusted(THEME.space_md + left, THEME.space_xs, 0, 0)
    _draw_plated_text(painter, corner, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, name)


ON_PLATE = "on_plate"


def _fill_ground(painter: QPainter, chart: QWidget) -> None:
    """A chart on the canvas plate leaves its ground to the plate, which is translucent."""
    if not chart.property(ON_PLATE):
        painter.fillRect(chart.rect(), QColor(THEME.bg_well))


def _guide_pen() -> QPen:
    """Every chart's grid and guide lines."""
    return QPen(with_alpha(THEME.text_on_accent, 24), 1)


def _draw_hover_ring(painter: QPainter, at: QPointF) -> None:
    """The hovered pixel's mark on a scope: the curve's tracking ring over a dark halo, so it holds over a bright trace."""
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(with_alpha(THEME.canvas_bg_black, 200), 3.5))
    painter.drawEllipse(at, 4.0, 4.0)
    painter.setPen(QPen(with_alpha(THEME.text_on_accent, 220), 1.5))
    painter.drawEllipse(at, 4.0, 4.0)


# The print tones (0..1 encoded) every chart beside the zone strip spans, black at the bottom.
_TONE_MIN, _TONE_MAX = -0.05, 1.05
ZONE_LABELS = ("0", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X")
ZONE_STRIP_WIDTH = 30
# Also the height of a lying zone strip.
STEP_WEDGE_HEIGHT = 26
CURVE_VIEWS = ("negative", "print", "both")
_CLIP_MARK_PITCH = 7


def _tone_y(tone: Any, h: int) -> Any:
    """Where a print tone sits on a chart *h* high."""
    return h - (tone - _TONE_MIN) / (_TONE_MAX - _TONE_MIN) * h


def _tone_x(tone: Any, w: int) -> Any:
    """Where a print tone sits on a chart *w* wide that draws print tones across, black at the left."""
    return (tone - _TONE_MIN) / (_TONE_MAX - _TONE_MIN) * w


def _polygon(xs: np.ndarray, ys: np.ndarray) -> QPolygonF:
    polygon = QPolygonF()
    polygon.fill(QPointF(), len(xs))
    data = polygon.data()
    data.setsize(len(xs) * 16)
    points = np.frombuffer(data, dtype=np.float64).reshape(-1, 2)
    points[:, 0], points[:, 1] = xs, ys
    return polygon


class _ChartPainter(QPainter):
    """Paints a chart, and draws its traces and curves with negpy_core straight into the picture Qt paints on: the
    same pixels, many times faster. Where that is not possible, Qt draws them."""

    _STRIP_PX, _PEN_REACH_PX = 32, 2.0

    def __init__(self, chart: QWidget, region: QRegion) -> None:
        super().__init__(chart)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._bounds = region.boundingRect()
        self._core_draws = False
        self._picture = self._open_picture(region)

    def _open_picture(self, region: QRegion) -> tuple | None:
        engine, place = self.paintEngine(), self.deviceTransform()
        if engine is None or engine.type() != QPaintEngine.Type.Raster or region.rectCount() != 1 or self.hasClipping():
            return None
        if place.isRotating() or min(place.m11(), place.m22()) <= 0:
            return None
        image = sip.cast(engine.paintDevice(), QImage)  # a raster engine paints on nothing else
        if image.depth() != 32:
            return None
        # The pixels of other formats, as on a 10-bit screen, can still be kept.
        self._core_draws = image.format() in (QImage.Format.Format_RGB32, QImage.Format.Format_ARGB32_Premultiplied)
        # As Qt cuts a widget off at a scale such as 1.25: each edge is rounded by itself.
        rect = region.boundingRect()
        (x0, y0), (x1, y1) = (
            (min(max(at.x(), 0), image.width()), min(max(at.y(), 0), image.height()))
            for at in (place.map(rect.topLeft()), place.map(rect.bottomRight() + QPoint(1, 1)))
        )
        bits = sip.voidptr(int(image.constBits()), image.sizeInBytes(), True)
        return (
            np.frombuffer(bits, np.uint32).reshape(image.height(), -1),
            (x0, y0, x1, y1),
            (place.m11(), place.m22()),
            (place.dx(), place.dy()),
        )

    def _target(self, color: QColor, span: tuple[int, int] | None = None) -> tuple[tuple, tuple] | None:
        """negpy_core's arguments before and after the points, or None where Qt has to draw."""
        mode = self.compositionMode()
        if self._picture is None or not self._core_draws or mode not in (_OVER, _PLUS):
            return None
        px, clip, scale, offset = self._picture
        if span is not None:
            left, right = (self.deviceTransform().map(QPoint(x, 0)).x() for x in span)
            x0, y0, x1, y1 = clip
            x0 = min(max(x0, left), x1)  # the span may lie in a part of the chart that is cut off
            clip = x0, y0, max(x0, min(x1, right)), y1
        return (px, clip, scale, offset), (color.rgba64().premultiplied().toArgb32(), mode == _PLUS)

    def pixels(self) -> tuple[tuple, np.ndarray] | None:
        """The chart's pixels as painted so far, after the place that they hold for."""
        if self._picture is None:
            return None
        px, clip, *place = self._picture
        x0, y0, x1, y1 = clip
        return (clip, *place), px[y0:y1, x0:x1]

    def keep(self, kept: tuple | None, draw: Callable[[], None], source: Any, *settings: Any) -> tuple | None:
        """Paint with `draw`, or put back the pixels it left before from the same `source` and `settings`. Returns what
        to pass as `kept` next time. Not for a chart on the plate, since the photo shows through it."""
        painted = self.pixels()
        if painted is None:
            draw()
            return None
        place, pixels = painted
        if kept is not None and kept[0] == (place, settings) and kept[1] is source:
            pixels[:] = kept[2]
            return kept
        draw()
        return (place, settings), source, pixels.copy()

    def fill_under(self, xs: np.ndarray, ys: np.ndarray, floor: float, span: tuple[int, int] | None = None, sideways: bool = False) -> None:
        """Fill a histogram's trace down to `floor` with the brush, only inside the `span` of x when one is given. A
        `sideways` trace runs up the chart, and its floor is an x. A gradient is left to Qt."""
        solid = self.brush().style() == Qt.BrushStyle.SolidPattern
        target = self._target(self.brush().color(), span) if solid else None
        if target and negpy_core.chart_fill(*target[0], *_closed(xs, ys, floor, sideways), *target[1]):
            return
        self.save()
        self.setPen(Qt.PenStyle.NoPen)
        for part in self._strips(ys if sideways else xs, span, sideways):
            self.drawPolygon(_polygon(*_closed(xs[part], ys[part], floor, sideways)))
        self.restore()

    def stroke_line(self, xs: np.ndarray, ys: np.ndarray, spiky: bool = False, sideways: bool = False) -> None:
        """Stroke the line through the points with the pen. A `spiky` one is a histogram's trace."""
        pen = self.pen()
        # Qt has a quicker way of its own for a line this thin, with other pixels.
        thin = pen.widthF() * self.deviceTransform().m11() <= 1.0
        if not thin and len(xs) > 2 and (target := self._target(pen.color())):
            dashes = [] if pen.style() == Qt.PenStyle.SolidLine else [part * pen.widthF() for part in pen.dashPattern()]
            if negpy_core.chart_stroke(*target[0], xs, ys, pen.widthF(), dashes, *target[1]):
                return
        if thin or not spiky:
            self.drawPolyline(_polygon(xs, ys))
            return
        self.save()
        for part in self._strips(ys if sideways else xs, sideways=sideways):
            self.drawPolyline(_polygon(xs[part], ys[part]))
        self.restore()

    def _strips(self, along: np.ndarray, span: tuple[int, int] | None = None, sideways: bool = False) -> Iterator[slice]:
        """The points of each strip of a trace, with the painter clipped to the strip. Qt starts a smooth shape over
        with a larger buffer each time it proves too complex, so a spiky one goes in strips: the same pixels, several
        times faster."""
        x, y, w, h = self._bounds.getRect()
        start, end = (y, y + h) if sideways else (x, x + w)
        if span is not None:
            start, end = max(start, span[0]), min(end, span[1])
        ascending, n = along[0] <= along[-1], len(along)
        order = along if ascending else along[::-1]
        for a0 in range(start, end, self._STRIP_PX):
            a1 = min(a0 + self._STRIP_PX, end)
            first = max(int(np.searchsorted(order, a0 - self._PEN_REACH_PX)) - 1, 0)
            last = min(int(np.searchsorted(order, a1 + self._PEN_REACH_PX)) + 1, n)
            if last - first < 2:
                continue
            self.save()
            self.setClipRect(QRect(x, a0, w, a1 - a0) if sideways else QRect(a0, y, a1 - a0, h))
            yield slice(first, last) if ascending else slice(n - last, n - first)
            self.restore()


_OVER, _PLUS = QPainter.CompositionMode.CompositionMode_SourceOver, QPainter.CompositionMode.CompositionMode_Plus


def _draw_histogram(
    painter: _ChartPainter,
    xs: np.ndarray,
    ys: np.ndarray,
    floor: float,
    color: str,
    alpha_fill: int = 0,
    alpha_line: int = 0,
    sideways: bool = False,
) -> None:
    """A histogram's trace over its fill down to `floor`; an alpha of 0 leaves either one out."""
    if alpha_fill:
        painter.setBrush(with_alpha(color, alpha_fill))
        painter.fill_under(xs, ys, floor, sideways=sideways)
    if alpha_line:
        painter.setPen(QPen(with_alpha(color, alpha_line), 1.0))
        painter.stroke_line(xs, ys, spiky=True, sideways=sideways)


def _closed(xs: np.ndarray, ys: np.ndarray, floor: float, sideways: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """The area between a trace and `floor`."""

    def ends_along(along: np.ndarray) -> np.ndarray:
        return np.concatenate((along[:1], along, along[-1:]))

    def ends_down(values: np.ndarray) -> np.ndarray:
        return np.concatenate(([floor], values, [floor]))

    return (ends_down(xs), ends_along(ys)) if sideways else (ends_along(xs), ends_down(ys))


#: A curve's points are an (n, 2) array from the curve math to the drawing: a drag makes new ones for every frame.
_NO_POINTS = np.empty((0, 2))


def _curve_path(pts: np.ndarray, to_x: Callable[[Any], Any], to_y: Callable[[Any], Any]) -> QPainterPath:
    """The curve through `pts` in the plot's data coordinates, as a path in the widget's."""
    path = QPainterPath()
    path.addPolygon(_polygon(to_x(pts[:, 0]), to_y(pts[:, 1])))
    return path


class PhotometricCurveWidget(QWidget):
    """The Analysis chart: the H&D curve from the negative, whose density histogram stands on the
    bottom edge over the step wedge, to the print, whose histogram stands on the right edge beside
    the zone strip. Hover traces a tone of the negative up to the curve and across to its zone.
    The negative view leaves out the print's histogram; the print view draws only that, across."""

    # The zone the hovered tone prints in, None off the chart.
    zone_traced = pyqtSignal(object)

    # Data coordinate ranges
    _X_MIN, _X_MAX = -0.1, 1.1  # plt_x domain
    _Y_MIN, _Y_MAX = _TONE_MIN, _TONE_MAX  # output domain

    # Share of the height the negative's histogram may take, and of the width the print's may.
    _DENSITY_HIST_FRAC = 0.42
    _PRINT_HIST_FRAC = 0.3

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(40)
        self.setMouseTracking(True)
        self._curve_pts = _NO_POINTS
        # Per-channel (color, points) traces; empty unless Cast Removal diverges the channels.
        self._channel_curves: list[tuple[QColor, np.ndarray]] = []
        self._pivot_pt: tuple[float, float] | None = None
        # Val-domain bins. DENSITY_HIST_RANGE mirrors _X_MIN/_X_MAX, so bin i maps to
        # plt_x = 1 - val_center(i).
        self._density_bins: np.ndarray | None = None
        # The array set_density_histogram last received: the same one again returns early.
        self._density_bins_src: Any = None
        self._backdrop: tuple | None = None  # the pixels _ChartPainter.keep holds
        self._output_counts: np.ndarray | None = None  # (4, 256) [R, G, B, L]
        # Per-channel density traces only while Peek Negative is up: the print's own output
        # histogram already carries color information the rest of the time.
        self._channel_density: bool = False
        # False during Peek Negative: no curve was applied, so the curve, print histogram
        # and zone traces would describe a print that was never made.
        self._show_print: bool = True
        self._view = "both"
        self._log_scale: bool = False
        self._clip_low: dict[int, bool] = {}
        self._clip_high: dict[int, bool] = {}
        self._marker: tuple[int, int, int] | None = None
        # Toe and shoulder tints: Color vision's warm/cool pair.
        self._zone_colors: tuple[str, str] = (THEME.dodge, THEME.burn)
        self._toe_mask = np.empty(0)
        self._shoulder_mask = np.empty(0)
        self._toe_strength: float = 0.0
        self._shoulder_strength: float = 0.0
        # Contrast Mask band: the curve on the mask's remapped input. Every pixel prints
        # between this and the base curve, by how much of its own value survives the blur.
        self._mask_pts = _NO_POINTS
        # Drag feedback: pre-drag curve snapshot + the exposure field being dragged.
        self._active_param: str | None = None
        self._ghost_pts = _NO_POINTS
        self._ghost_pivot: tuple[float, float] | None = None
        # Spot-densitometer tracking dot: hovered pixel's val (None = hidden).
        self._tracking_val: float | None = None
        # The plot x under the pointer (None = off the chart).
        self._probe_x: float | None = None
        # False on a slide: the print curve is not what its tones go through.
        self._traceable = True
        # The plotted curve is the flat log master's, which prints nothing.
        self._flat = False
        # Plot-x ends of the wedge's usable span; the density histogram outside it prints as paper black or white.
        self._usable_x: tuple[float, float] | None = None
        self._density_range = 0.0
        self._clip_colors: tuple[str, str] = palette_for("standard").pair

    def _has_print(self) -> bool:
        """Peek Negative and a flat master have no print."""
        return self._show_print and not self._flat

    def set_view(self, view: str) -> None:
        """One of CURVE_VIEWS."""
        if view != self._view:
            self._set_probe(None)
            self._view = view
            self.update()

    def view(self) -> str:
        """The view drawn: without a print it is the negative's."""
        return self._view if self._has_print() else "negative"

    def set_usable_span(self, span: tuple[int, int] | None, steps: int, step_density: float = 0.0) -> None:
        """The step wedge's usable span (first, last step) and density per step; None clears."""
        self._density_range = step_density * (steps - 1)
        usable = None if span is None or steps < 2 else (span[0] / (steps - 1), span[1] / (steps - 1))
        if usable != self._usable_x:
            self._usable_x = usable
            self.update()

    def set_traceable(self, enabled: bool) -> None:
        """Whether hover may say which zone a tone prints in."""
        self._traceable = bool(enabled)
        if not enabled:
            self._set_probe(None)

    def _set_probe(self, plt_x: float | None) -> None:
        if plt_x != self._probe_x:
            self._probe_x = plt_x
            self.zone_traced.emit(None if plt_x is None else self._zone_at(plt_x))
            self.update()

    def _point_at(self, plt_x: float) -> tuple[float, float]:
        """The base curve's point at plot x."""
        last = len(self._curve_pts) - 1
        idx = round((plt_x - self._X_MIN) / (self._X_MAX - self._X_MIN) * last)
        x, y = self._curve_pts[max(0, min(last, idx))].tolist()
        return x, y

    def _zone_at(self, plt_x: float) -> int:
        from negpy.features.exposure.analysis import zone_of_encoded

        return int(np.floor(float(zone_of_encoded(self._point_at(plt_x)[1])) + 0.5))

    def mouseMoveEvent(self, event) -> None:
        if self._traceable and self._has_print() and self._view != "print" and len(self._curve_pts) and self.width() > 0:
            self._set_probe(self._X_MIN + event.position().x() / self.width() * (self._X_MAX - self._X_MIN))
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        self._set_probe(None)
        super().leaveEvent(event)

    def set_clip_colors(self, shadow: str, highlight: str) -> None:
        """The Clipping Overlay's pair, for the lost tones on the density histogram."""
        if (shadow, highlight) != self._clip_colors:
            self._clip_colors = (shadow, highlight)
            self.update()

    def log_scale(self) -> bool:
        return self._log_scale

    def set_log_scale(self, enabled: bool) -> None:
        """Switch both histograms between linear and logarithmic count scaling."""
        enabled = bool(enabled)
        if enabled == self._log_scale:
            return
        self._log_scale = enabled
        self.update()

    def set_channel_density(self, enabled: bool) -> None:
        """Draw the density histogram as separate R/G/B/L traces instead of one merged
        luma trace; True only while Peek Negative is up."""
        enabled = bool(enabled)
        if enabled == self._channel_density:
            return
        self._channel_density = enabled
        self.update()

    def set_show_print(self, visible: bool) -> None:
        """Hide the curve, print histogram, zone traces and clip marks; density stays."""
        visible = bool(visible)
        if visible == self._show_print:
            return
        self._show_print = visible
        self.update()

    def set_zone_colors(self, warm: str, cool: str) -> None:
        self._zone_colors = (warm, cool)
        self.update()

    def set_marker(self, rgb: tuple | None) -> None:
        """Marks the hovered pixel's R/G/B values (0-255) with vertical lines; None clears."""
        if rgb == self._marker:
            return
        self._marker = rgb
        self.update()

    # ── coordinate helpers ────────────────────────────────────────────────────

    def _wx(self, dx: Any, w: int) -> Any:
        return (dx - self._X_MIN) / (self._X_MAX - self._X_MIN) * w

    def _wy(self, dy: Any, h: int) -> Any:
        return _tone_y(dy, h)

    def _path(self, pts: np.ndarray, w: int, h: int) -> QPainterPath:
        return _curve_path(pts, lambda x: self._wx(x, w), lambda y: self._wy(y, h))

    # ── data update ──────────────────────────────────────────────────────────

    def set_active_param(self, param: str | None) -> None:
        """Snapshot the current curve as a ghost while `param` drags; empty/None clears."""
        param = param or None
        if param == self._active_param:
            return
        self._active_param = param
        if param is None:
            self._ghost_pts = _NO_POINTS
            self._ghost_pivot = None
        else:
            self._ghost_pts = self._curve_pts
            self._ghost_pivot = self._pivot_pt
        self.update()

    def set_tracking_point(self, val: float | None) -> None:
        """Marks the hovered pixel's val on the curve (spot densitometer); None hides."""
        if val == self._tracking_val:
            return
        self._tracking_val = val
        self.update()

    def set_density_histogram(self, bins: Any) -> None:
        """(4, DENSITY_HIST_BINS) [R, G, B, L] negative-density occupancy along the curve's
        exposure axis; None clears."""
        if bins is not None and bins is self._density_bins_src:
            return
        self._density_bins_src = bins
        if bins is not None:
            bins = np.asarray(bins, dtype=float)
            if bins.ndim != 2 or bins.shape[0] != 4 or bins.shape[1] < 2 or float(bins.max()) <= 0.0:
                bins = None
        if bins is None and self._density_bins is None:
            return
        self._density_bins = bins
        self.update()

    def set_output_histogram(self, bins: Any, limits: Any = None) -> None:
        """(4, 256) [R, G, B, L] print-tone counts drawn behind the curve; None clears. `limits`
        are a proof's paper black and white, where the clip marks then read clipping."""
        if bins is not None:
            bins = np.asarray(bins, dtype=float)
            if bins.ndim != 2 or bins.shape[0] != 4:
                bins = None
        if bins is None and self._output_counts is None:
            return
        self._output_counts = bins
        if bins is None:
            self._clip_low = {}
            self._clip_high = {}
        else:
            from negpy.features.exposure.analysis import clip_shares

            low, high = clip_shares(bins, limits)
            self._clip_low = {c: bool(low[c] > _CLIP_THRESH) for c in range(3)}
            self._clip_high = {c: bool(high[c] > _CLIP_THRESH) for c in range(3)}
        self.update()

    def _hist_display(self, row: int) -> np.ndarray | None:
        """Normalized 0..1 plot values for an output-histogram row under the scale mode."""
        if self._output_counts is None:
            return None
        counts = self._output_counts[row]
        vals = np.log1p(counts) if self._log_scale else counts
        max_val = float(np.max(vals))
        if max_val <= 0:
            return None
        return vals / max_val

    def update_curve(
        self,
        params,
        slope: float | None = None,
        pivot: float | None = None,
        slopes: tuple[float, float, float] | None = None,
        pivots: tuple[float, float, float] | None = None,
        curvatures: tuple[float, float, float] | None = None,
        process_mode: str | None = None,
        flat: bool = False,
        mask: tuple[float, float, tuple[float, float, float]] | None = None,
        highlight_hold: float = 0.0,
        shadow_density: float | None = None,
        thin_black: ThinPrint | None = None,
    ) -> None:
        from negpy.features.exposure.logic import (
            _expit,
            compute_pivot,
            grade_to_slope,
            per_channel_midtone_gamma,
            print_curve,
            print_knees,
            print_curve_output,
            split_grade_deltas,
        )
        from negpy.features.exposure.papers import effective_paper_profile

        self._flat = flat
        # process_mode None (e.g. flat-master peek) collapses to the neutral default.
        paper = effective_paper_profile(params.paper_profile, process_mode, params.tone_version, thin_black)
        d_min = paper.d_min if params.paper_dmin else 0.0

        # Slope and pivot come from the render path (session panel). Fall back to the same
        # helpers with no metrics when called without them.
        if slope is None:
            slope = grade_to_slope(params.grade, None, paper.slope_gain)
        if pivot is None:
            pivot = compute_pivot(slope, params.density, d_min=d_min, paper=paper)

        # Grade-coupled knees, from the same helper as the render path, so the plotted curve
        # matches the engine at hard grades. Flat has no print knees.
        split_sh_trims = (params.shadow_grade_trim_red, params.shadow_grade_trim_green, params.shadow_grade_trim_blue)
        split_hi_trims = (params.highlight_grade_trim_red, params.highlight_grade_trim_green, params.highlight_grade_trim_blue)
        sg3, hg3 = split_grade_deltas(params.grade, params.shadow_grade, params.highlight_grade, split_sh_trims, split_hi_trims)

        n = 300
        plt_x = np.linspace(self._X_MIN, self._X_MAX, n)
        x_log_exp = 1.0 - plt_x

        def _curve_points(
            s: float,
            p: float,
            toe_ch: float | None = None,
            sh_ch: float | None = None,
            mg_ch: float | None = None,
            tw_ch: float | None = None,
            sw_ch: float | None = None,
            sg_ch: float | None = None,
            hg_ch: float | None = None,
            curv_ch: float = 0.0,
            x_in: np.ndarray | None = None,
        ) -> np.ndarray:
            xv = x_log_exp if x_in is None else x_in
            if flat:
                # True log master: the code value is linear in the log signal (1 - val) and emitted
                # directly, with no 10^-D and no sRGB. s = gain, p = lift.
                yv = np.clip(p + s * (1.0 - xv), 0.0, 1.0)
                return np.column_stack((plt_x, yv))
            curve = print_curve(
                params,
                s,
                p,
                process_mode,
                toe=toe_ch,
                shoulder=sh_ch,
                toe_stretch=tw_ch,
                shoulder_stretch=sw_ch,
                midtone_gamma=mg_ch,
                highlight_hold=highlight_hold,
                shadow_density=shadow_density,
                shadow_grade_delta=sg_ch,
                highlight_grade_delta=hg_ch,
                curvature=curv_ch,
                thin_black=thin_black,
            )
            return np.column_stack((plt_x, print_curve_output(curve, xv)))

        # Base (white) reference curve, and also the fill, pivot and zone geometry.
        self._curve_pts = _curve_points(slope, pivot)

        # Contrast Mask: (centre, density range, filtration offsets) of its plane. The mask has no single
        # curve; a large flat area prints on the mask's curve, so the band spans the base curve and that one.
        self._mask_pts = _NO_POINTS
        if mask is not None and not flat:
            from negpy.features.exposure.logic import contrast_mask_coeffs

            centre, density_range, offsets = mask
            coeffs = contrast_mask_coeffs(
                params.contrast_mask_strength,
                centre,
                slopes or (slope, slope, slope),
                pivots or (pivot, pivot, pivot),
                offsets,
                density_range,
            )
            if coeffs is not None:
                stops = negpy_core.contrast_mask_stops(np.ascontiguousarray(x_log_exp - centre, dtype=np.float32), coeffs)
                self._mask_pts = _curve_points(slope, pivot, x_in=x_log_exp + stops * np.log10(2.0) / density_range)

        # Per-channel traces when Cast Removal or grade trims diverge the channels, or the knee
        # trims split toe and shoulder. Otherwise one white curve.
        self._channel_curves = []
        if slopes is not None and pivots is not None:
            knee_trims = (
                params.toe_trim_red,
                params.toe_trim_green,
                params.toe_trim_blue,
                params.shoulder_trim_red,
                params.shoulder_trim_green,
                params.shoulder_trim_blue,
            )
            snap_trims = (
                params.midtone_gamma_trim_red,
                params.midtone_gamma_trim_green,
                params.midtone_gamma_trim_blue,
            )
            curvs = (0.0, 0.0, 0.0) if curvatures is None else curvatures
            diverged = (
                (max(slopes) - min(slopes) > 1e-9)
                or (max(pivots) - min(pivots) > 1e-9)
                or (max(curvs) - min(curvs) > 1e-9)
                or any(t != 0.0 for t in knee_trims + snap_trims + split_sh_trims + split_hi_trims)
            )
            if diverged:
                from negpy.features.exposure.papers import effective_paper_profile

                mg3 = per_channel_midtone_gamma(
                    effective_paper_profile(params.paper_profile, process_mode, params.tone_version, thin_black),
                    params.midtone_gamma,
                    snap_trims,
                )
                toe3, sh3, tw3, sw3 = print_knees(slopes[1], params.toe, params.shoulder, knee_trims[:3], knee_trims[3:], paper=paper)
                ch_colors = (QColor(THEME.channel_red_text), QColor(THEME.channel_green_text), QColor(THEME.channel_blue_text))
                self._channel_curves = [
                    (
                        ch_colors[ch],
                        _curve_points(
                            slopes[ch],
                            pivots[ch],
                            toe3[ch],
                            sh3[ch],
                            mg3[ch],
                            tw3[ch],
                            sw3[ch],
                            sg3[ch],
                            hg3[ch],
                            curvs[ch],
                        ),
                    )
                    for ch in range(3)
                ]

        # Zone shading: the toe rolls the shadows (input above the pivot) and the shoulder rolls
        # the highlights (input below it).
        self._toe_mask = _expit((x_log_exp - pivot) * 4.0)
        self._shoulder_mask = _expit((pivot - x_log_exp) * 4.0)
        self._toe_strength = params.toe
        self._shoulder_strength = params.shoulder

        # Pivot in widget x-space: x_log_exp = pivot → plt_x = 1 - pivot
        pivot_plt_x = float(np.clip(1.0 - pivot, self._X_MIN, self._X_MAX))
        idx = round((pivot_plt_x - self._X_MIN) / (self._X_MAX - self._X_MIN) * (n - 1))
        idx = max(0, min(len(self._curve_pts) - 1, idx))
        at_x, at_y = self._curve_pts[idx].tolist()
        self._pivot_pt = (at_x, at_y)

        self.update()

    def curves(self) -> tuple[np.ndarray, list[np.ndarray]]:
        """The plotted base curve and the R, G, B traces (empty unless they diverge)."""
        return self._curve_pts, [pts for _color, pts in self._channel_curves]

    # ── painting ─────────────────────────────────────────────────────────────

    def event(self, event) -> bool:
        if event.type() in (QEvent.Type.Show, QEvent.Type.DynamicPropertyChange, QEvent.Type.DevicePixelRatioChange):
            self._sync_opaque()
        return super().event(event)

    def _sync_opaque(self) -> None:
        """Skip the backgrounds under the chart's own ground. At a fractional scale it may leave part of an edge pixel
        to them."""
        covers = not self.property(ON_PLATE) and self.devicePixelRatioF().is_integer()
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, covers)

    def paintEvent(self, event) -> None:
        painter = _ChartPainter(self, event.region())
        view = self.view()
        if view == "print":
            self._paint_print_view(painter)
            return
        if not len(self._curve_pts):
            _fill_ground(painter, self)
            _draw_name(painter, self)
            return
        w = self.width()
        h = self.height()

        self._draw_backdrop(painter, w, h)

        if self._show_print:
            if view == "both":
                self._draw_output_histogram(painter, w, h)

            # Build the main curve path (reused for fill and line)
            curve_path = self._path(self._curve_pts, w, h)

            fill_path = QPainterPath(curve_path)
            bot = self._wy(self._Y_MIN, h)
            fill_path.lineTo(self._wx(self._curve_pts[-1][0], w), bot)
            fill_path.lineTo(self._wx(self._curve_pts[0][0], w), bot)
            fill_path.closeSubpath()

            # Toe tint is warm (dense silver = shadows), shoulder tint cool (thin silver = highlights).
            warm, cool = QColor(self._zone_colors[0]), QColor(self._zone_colors[1])
            self._draw_zone_shading(painter, fill_path, w, self._toe_mask, self._toe_strength, warm)
            self._draw_zone_shading(painter, fill_path, w, self._shoulder_mask, self._shoulder_strength, cool)

            # Glow the dragged slider's zone at fixed strength, so it reads at zero and negative values
            if self._active_param == "toe":
                self._draw_zone_shading(painter, fill_path, w, self._toe_mask, 0.5, warm)
            elif self._active_param == "shoulder":
                self._draw_zone_shading(painter, fill_path, w, self._shoulder_mask, 0.5, cool)

            # P2: Gradient luminance fill under the curve
            gradient = QLinearGradient(0.0, 0.0, float(w), 0.0)
            gradient.setColorAt(0.0, with_alpha(THEME.canvas_bg_black, 55))
            gradient.setColorAt(1.0, with_alpha(THEME.text_on_accent, 25))
            painter.setBrush(QBrush(gradient))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawPath(fill_path)

            self._draw_mask_band(painter, w, h)

            # Pre-drag ghost curve
            if len(self._ghost_pts):
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(with_alpha(THEME.text_secondary, 90), 1, Qt.PenStyle.DashLine))
                painter.stroke_line(self._wx(self._ghost_pts[:, 0], w), self._wy(self._ghost_pts[:, 1], h))
                if self._ghost_pivot:
                    painter.setBrush(QBrush(with_alpha(THEME.text_secondary, 90)))
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.drawEllipse(QPointF(self._wx(self._ghost_pivot[0], w), self._wy(self._ghost_pivot[1], h)), 2.5, 2.5)

            # Curve line on top; per-channel traces replace the white line when present.
            painter.setBrush(Qt.BrushStyle.NoBrush)
            if self._channel_curves:
                # Added, as on the Parade Overlay: where the channels agree the line is white.
                painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
                for color, pts in self._channel_curves:
                    painter.setPen(QPen(color, 1.5))
                    painter.stroke_line(self._wx(pts[:, 0], w), self._wy(pts[:, 1], h))
                painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
            else:
                painter.setPen(QPen(QColor(THEME.text_on_accent), 1.5))
                painter.stroke_line(self._wx(self._curve_pts[:, 0], w), self._wy(self._curve_pts[:, 1], h))

            # P3: Pivot crosshairs + dot
            if self._pivot_pt:
                wpx = self._wx(self._pivot_pt[0], w)
                wpy = self._wy(self._pivot_pt[1], h)

                # Grade and Density act about the pivot, so brighten its crosshair while dragged.
                cross_alpha = 110 if self._active_param in ("grade", "density") else 45
                painter.setPen(QPen(with_alpha(THEME.text_secondary, cross_alpha), 1, Qt.PenStyle.DotLine))
                painter.drawLine(int(wpx), 0, int(wpx), h)
                painter.drawLine(0, int(wpy), w, int(wpy))

                painter.setBrush(QBrush(QColor(THEME.text_on_accent)))
                painter.setPen(QPen(QColor(THEME.canvas_bg_black), 1))
                painter.drawEllipse(QPointF(wpx, wpy), 3.5, 3.5)

            self._draw_trace(painter, w, h)

            # Hovered-pixel marker lines, across the print histogram
            if self._marker is not None and view == "both":
                left = int(w * (1.0 - self._PRINT_HIST_FRAC))
                for value, color_hex in zip(self._marker, (THEME.channel_red_text, THEME.channel_green_text, THEME.channel_blue_text)):
                    painter.setPen(QPen(with_alpha(color_hex, 220), 1, Qt.PenStyle.DashLine))
                    my = int(self._wy(value / 255, h))
                    painter.drawLine(left, my, w, my)

            self._draw_clip_indicators(painter, w, h)

        self._draw_labels(painter, w, h)

    def _paint_print_view(self, painter: _ChartPainter) -> None:
        """The print's histogram across the plot, over the lying zone strip, with a guide at each zone's edge."""
        from negpy.features.exposure.analysis import encoded_of_zone

        w, h = self.width(), self.height()
        _fill_ground(painter, self)
        painter.setPen(_guide_pen())
        for zone in range(len(ZONE_LABELS) - 1):
            gx = round(_tone_x(encoded_of_zone(zone + 0.5), w))
            painter.drawLine(gx, 0, gx, h)
        self._draw_output_histogram(painter, w, h, across=True)
        if self._marker is not None:
            for value, color_hex in zip(self._marker, (THEME.channel_red_text, THEME.channel_green_text, THEME.channel_blue_text)):
                painter.setPen(QPen(with_alpha(color_hex, 220), 1, Qt.PenStyle.DashLine))
                mx = int(_tone_x(value / 255, w))
                painter.drawLine(mx, 0, mx, h)
        self._draw_clip_indicators(painter, w, h, across=True)
        # The clip marks take the corner.
        _draw_name(painter, self, 3 * _CLIP_MARK_PITCH if any(self._clip_low.values()) else 0)

    def _draw_backdrop(self, painter: _ChartPainter, w: int, h: int) -> None:
        """The ground, the grid and the negative's histogram, which stay as they are while a print control is
        dragged: their pixels are kept for the next paint."""

        def draw() -> None:
            self._draw_backdrop_layers(painter, w, h)

        if self.property(ON_PLATE):
            draw()
            return
        settings = (w, h, self._log_scale, self._channel_density, self._usable_x, self._clip_colors)
        self._backdrop = painter.keep(self._backdrop, draw, self._density_bins, *settings)

    def _draw_backdrop_layers(self, painter: _ChartPainter, w: int, h: int) -> None:
        _fill_ground(painter, self)

        # Grid at 0.25 intervals, including 0 and 1, so the axis padding reads as margin and a
        # curve flat at zero visibly lands on the baseline.
        painter.setPen(_guide_pen())
        for i in range(0, 5):
            gx = int(self._wx(i * 0.25, w))
            gy = int(self._wy(i * 0.25, h))
            painter.drawLine(gx, 0, gx, h)
            painter.drawLine(0, gy, w, gy)

        # Diagonal reference (dashed)
        diagonal_pen = _guide_pen()
        diagonal_pen.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(diagonal_pen)
        painter.drawLine(
            int(self._wx(0.0, w)),
            int(self._wy(0.0, h)),
            int(self._wx(1.0, w)),
            int(self._wy(1.0, h)),
        )

        # Histograms under everything else so the curve/zone tints stay readable.
        self._draw_density_histogram(painter, w, h)

    def _draw_trace(self, painter: QPainter, w: int, h: int) -> None:
        """The hovered tone, or the photo's hovered pixel: up from the negative to the curve, then across to the print."""
        if self._probe_x is not None:
            plt_x = self._probe_x
        elif self._tracking_val is not None:
            plt_x = float(np.clip(1.0 - self._tracking_val, self._X_MIN, self._X_MAX))
        else:
            return
        tx, ty = self._point_at(plt_x)
        at = QPointF(self._wx(tx, w), self._wy(ty, h))
        if self._has_print():
            painter.setPen(QPen(with_alpha(THEME.text_on_accent, 200), 1.2, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(at.x(), h), at)
            if self.view() == "both":
                painter.drawLine(at, QPointF(w, at.y()))
        _draw_hover_ring(painter, at)

    def _draw_labels(self, painter: QPainter, w: int, h: int) -> None:
        """Which edge holds the negative and which the print, and what a hovered tone prints as."""
        font = QFont(self.font())
        font.setPixelSize(THEME.font_size_micro)
        painter.setFont(font)
        # In the margins past the curve's ends, so a label never covers the line.
        left, line = THEME.space_md, 12
        row = QRect(left, 0, w - 2 * left, line)
        _draw_plated_text(painter, row.translated(0, h - line), Qt.AlignmentFlag.AlignLeft, tr("Negative"))
        if self.view() == "both":
            # The clip marks take the corner.
            marks = 3 * _CLIP_MARK_PITCH if any(self._clip_high.values()) else 0
            _draw_plated_text(painter, row.adjusted(0, 0, -marks, 0), Qt.AlignmentFlag.AlignRight, tr("Print"))
        if self._probe_x is not None:
            density = min(max(self._probe_x, 0.0), 1.0) * self._density_range
            text = tr("Negative {density} prints as Zone {zone}", density=f"{density:.2f}", zone=ZONE_LABELS[self._zone_at(self._probe_x)])
            _draw_plated_text(painter, row, Qt.AlignmentFlag.AlignLeft, text)
        else:
            _draw_name(painter, self)

    def _draw_mask_band(self, painter: QPainter, w: int, h: int) -> None:
        """The Contrast Mask's reach: filled between the base curve and the curve a flat
        area prints on, with that far edge dashed because no single tone has to land there.
        """
        if not len(self._mask_pts) or not len(self._curve_pts):
            return
        band = self._path(np.concatenate((self._curve_pts, self._mask_pts[::-1])), w, h)
        band.closeSubpath()

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(with_alpha(THEME.chart_mask, 38)))
        painter.drawPath(band)

        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(with_alpha(THEME.chart_mask, 165), 1, Qt.PenStyle.DashLine))
        painter.stroke_line(self._wx(self._mask_pts[:, 0], w), self._wy(self._mask_pts[:, 1], h))

    def _draw_output_histogram(self, painter: _ChartPainter, w: int, h: int, across: bool = False) -> None:
        """Print tones up the right edge, or `across` the plot, in line with the zone strip: luminance filled gray,
        R, G and B as lines."""
        if self._output_counts is None:
            return
        n = self._output_counts.shape[-1]
        tones = (np.arange(n) + 0.5) / n
        along = _tone_x(tones, w) if across else _tone_y(tones, h)
        floor, scale = (h, 0.9 * h) if across else (w, self._PRINT_HIST_FRAC * w)
        for row, color_hex in enumerate((THEME.channel_red_text, THEME.channel_green_text, THEME.channel_blue_text, THEME.text_secondary)):
            data = self._hist_display(row)
            if data is not None:
                values = floor - data * scale
                xs, ys = (along, values) if across else (values, along)
                alphas = dict(alpha_fill=38) if row == 3 else dict(alpha_line=190)
                _draw_histogram(painter, xs, ys, floor, color_hex, sideways=not across, **alphas)

    def _draw_clip_indicators(self, painter: QPainter, w: int, h: int, across: bool = False) -> None:
        """A triangle per clipped channel at the end of the print's axis: black at the bottom and white at the top,
        or black at the left and white at the right with the axis `across`."""
        size = 5.0
        length = w if across else h
        for ch, color in enumerate((THEME.channel_red, THEME.channel_green, THEME.channel_blue)):
            side = 3.0 + ch * _CLIP_MARK_PITCH if across else w - 3.0 - (3 - ch) * _CLIP_MARK_PITCH + (_CLIP_MARK_PITCH - size)
            for clipped, base, tip in ((self._clip_low, length - 3.0 - size, length - 3.0), (self._clip_high, 3.0 + size, 3.0)):
                if clipped.get(ch):
                    corners = ((side, base), (side + size, base), (side + size / 2, tip))
                    tri = QPainterPath()
                    tri.addPolygon(QPolygonF([QPointF(length - y, x) if across else QPointF(x, y) for x, y in corners]))
                    tri.closeSubpath()
                    painter.fillPath(tri, QBrush(QColor(color)))

    def _draw_density_histogram(self, painter: _ChartPainter, w: int, h: int) -> None:
        """Luma-only merged trace normally; while Peek Negative is up (`_channel_density`),
        R, G, B and luminance traces instead, each normalized to its own peak like the
        output histogram, so a channel that clips (edge-bin spike) or sits off from the
        others (a dominant mask color) reads at a glance."""
        bins = self._density_bins
        if bins is None:
            return
        from negpy.features.exposure.analysis import DENSITY_HIST_RANGE

        lo, hi = DENSITY_HIST_RANGE
        n = bins.shape[-1]
        bot = self._wy(self._Y_MIN, h)
        scale = self._DENSITY_HIST_FRAC * h
        xs = self._wx(1.0 - (lo + (np.arange(n) + 0.5) * (hi - lo) / n), w)

        if self._channel_density:
            specs = (
                (3, THEME.text_secondary, 26, 120),
                (0, THEME.channel_red, 55, 160),
                (1, THEME.channel_green, 55, 160),
                (2, THEME.channel_blue, 55, 160),
            )
        else:
            specs = ((3, THEME.text_secondary, 26, 120),)
        for row, color_hex, alpha_fill, alpha_line in specs:
            counts = np.log1p(bins[row]) if self._log_scale else bins[row]
            peak = float(counts.max())
            if peak <= 0:
                continue
            ys = bot - counts / peak * scale
            _draw_histogram(painter, xs, ys, bot, color_hex, alpha_fill)
            if row == 3 and not self._channel_density:
                self._shade_lost_tones(painter, xs, ys, bot, w)
            _draw_histogram(painter, xs, ys, bot, color_hex, alpha_line=alpha_line)

    def _shade_lost_tones(self, painter: _ChartPainter, xs: np.ndarray, ys: np.ndarray, bot: float, w: int) -> None:
        """Tint the negative outside the wedge's usable span: it prints as paper black (left) or paper white (right)."""
        if self._usable_x is None:
            return
        first, last = self._usable_x
        left, right = int(round(self._wx(first, w))), int(round(self._wx(last, w)))
        for x0, x1, color in ((0, left, self._clip_colors[0]), (right, w, self._clip_colors[1])):
            painter.setBrush(with_alpha(color, 110))
            painter.fill_under(xs, ys, bot, span=(x0, x1))

    def _draw_zone_shading(
        self, painter: QPainter, under_curve: QPainterPath, w: int, mask: np.ndarray, strength: float, color: QColor
    ) -> None:
        """Tint the area under the curve as strongly as `mask` acts at each point."""
        if strength < 0.01 or not len(mask) or not len(self._curve_pts):
            return
        tint = QLinearGradient(0.0, 0.0, float(w), 0.0)
        for px, share in zip(self._curve_pts[::4, 0], mask[::4]):
            shade = QColor(color)
            shade.setAlpha(int(share * strength * 70))
            tint.setColorAt(min(max(self._wx(px, w) / w, 0.0), 1.0), shade)
        painter.fillPath(under_curve, QBrush(tint))


class WaveformWidget(QWidget):
    """Print luma across the frame: x is the image column, y the print tone, brightness the pixel
    count, each cell in its pixels' mean color. Columns that reach paper black or paper white are
    marked on the bottom and top edges. With parade=True it draws R, G and B side by side, each
    channel's own tone across the frame; in the scan domain, each channel's scan density, dense at the
    bottom, with solid marks at the density range the stretch maps onto the curve. The parade's overlay
    draws the three on one plot, added: where they coincide the trace is white. The orange mask keeps
    a scan's channels apart, so the overlay and the cross-panel line need the base-relative view there."""

    _PARADE_GAP = 3
    _SCAN_GUIDES = (1.0, 2.0)

    def __init__(self, parent=None, parade: bool = False):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(40)
        self._parade = parade
        self._counts: np.ndarray | None = None
        self._color: np.ndarray | None = None
        # The arrays set_data last received: the same ones again return early.
        self._counts_src: Any = None
        self._color_src: Any = None
        self._log_scale = False
        self._images: list[QImage] | None = None
        self._marker: tuple[float, ...] | None = None
        self._scan = False
        self._scan_marks: np.ndarray | None = None
        self._scan_caption = ""
        self._full_scale: np.ndarray | None = None
        # A proof's paper (black, white) per channel, encoded; None ticks at the plot's ends.
        self._clip_limits: tuple[np.ndarray, np.ndarray] | None = None
        self._scan_base: np.ndarray | None = None
        self._base_relative = False
        self._overlay = False
        self._clip_colors: tuple[str, str] = palette_for("standard").pair

    def set_clip_colors(self, shadow: str, highlight: str) -> None:
        """The Clipping Overlay's pair, for the bottom and top edge marks."""
        if (shadow, highlight) != self._clip_colors:
            self._clip_colors = (shadow, highlight)
            self.update()

    def set_overlay(self, enabled: bool) -> None:
        """Draw a parade's R, G and B added on one plot instead of side by side."""
        if bool(enabled) != self._overlay:
            self._overlay = bool(enabled)
            self._images = None
            self.update()

    def _aligned(self) -> bool:
        """Whether one height means the same in every channel: always on the print, and on the scan
        only with each channel's base at the top."""
        return not self._scan or self._base_shifts() is not None

    def _split(self) -> bool:
        return self._parade and not (self._overlay and self._aligned())

    def set_scan_domain(self, enabled: bool, marks: Any = None, caption: str = "", full_scale: Any = None, base: Any = None) -> None:
        """Read the counts as scan density (Peek Negative) rather than print tone. ``marks`` is the
        (3, 2) per-channel stretch ends and ``base`` the (3,) clear film base, 0..1 up the panel;
        ``full_scale`` the (3, cols) counts of scan pixels at sensor clip, which set the top ticks.
        A domain change drops the marker."""
        enabled = bool(enabled)
        marks = None if marks is None or not enabled else np.asarray(marks, dtype=float)
        base = None if base is None or not enabled else np.asarray(base, dtype=float).reshape(3)
        if enabled != self._scan:
            self._marker = None
            self._images = None
        old_shifts = self._base_shifts()
        self._scan = enabled
        self._scan_marks = marks
        self._scan_base = base
        new_shifts = self._base_shifts()
        if (old_shifts is None) != (new_shifts is None) or (new_shifts is not None and not np.array_equal(old_shifts, new_shifts)):
            self._images = None
        self._scan_caption = (caption or tr("Scan density")) if enabled else ""
        self._full_scale = None if full_scale is None or not enabled else np.asarray(full_scale, dtype=float)
        self.update()

    def set_base_relative(self, enabled: bool) -> None:
        """Shift each scan channel so its clear film base, else its thin stretch mark, sits at the top."""
        if bool(enabled) != self._base_relative:
            self._base_relative = bool(enabled)
            self._images = None
            self.update()

    def _base_shifts(self) -> np.ndarray | None:
        """Per-channel shift up the panel, in bins, that puts each film base (else thin mark) at the top."""
        if not (self._scan and self._base_relative):
            return None
        if self._scan_base is not None:
            zero = self._scan_base
        elif self._scan_marks is not None:
            zero = self._scan_marks.max(axis=1)
        else:
            return None
        from negpy.features.exposure.analysis import WAVEFORM_BINS

        # The zero's own bin lands in the top bin.
        return (WAVEFORM_BINS - 1 - np.minimum(np.floor(np.clip(zero, 0.0, 1.0) * WAVEFORM_BINS), WAVEFORM_BINS - 1)).astype(int)

    def _shown_panels(self) -> np.ndarray:
        """The counts as drawn: each scan channel moved up by its base shift, with mass pushed past
        an edge kept in that edge bin."""
        panels = self._panels()
        shifts = self._base_shifts()
        if shifts is None:
            return panels
        out = np.zeros_like(panels)
        bins = panels.shape[1]
        for c, k in enumerate(shifts.tolist()):
            k = max(-bins + 1, min(bins - 1, k))
            if k >= 0:
                out[c, k:] = panels[c, : bins - k]
                out[c, -1] += panels[c, bins - k :].sum(axis=0)
            else:
                out[c, : bins + k] = panels[c, -k:]
                out[c, 0] += panels[c, :-k].sum(axis=0)
        return out

    def set_log_scale(self, enabled: bool) -> None:
        if bool(enabled) != self._log_scale:
            self._log_scale = bool(enabled)
            self._images = None
            self.update()

    def set_clip_limits(self, limits: Any) -> None:
        """A proof's paper (black, white) R, G, B (encoded 0..1), where the clip ticks then read; None clears."""
        limits = None if limits is None else (np.asarray(limits[0], dtype=float), np.asarray(limits[1], dtype=float))
        self._clip_limits = limits
        self.update()

    def _paper_clip_columns(self, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Columns with counts at or below paper black / at or above paper white, per panel."""
        from negpy.domain.types import LUMA_COEFFS

        black, white = self._clip_limits
        if not self._parade:
            black, white = np.array([float(black @ LUMA_COEFFS)]), np.array([float(white @ LUMA_COEFFS)])
        bins = raw.shape[1]
        lo = np.clip(np.floor(black * bins), 0, bins - 1).astype(int)
        hi = np.clip(np.floor(white * bins), 0, bins - 1).astype(int)
        bottom = np.stack([raw[p, : lo[p] + 1].sum(axis=0) > 0 for p in range(raw.shape[0])])
        top = np.stack([raw[p, hi[p] :].sum(axis=0) > 0 for p in range(raw.shape[0])])
        return bottom, top

    def set_marker(self, point: tuple[float, ...] | None) -> None:
        """The hovered pixel as (column 0..1 across the frame, print luma 0..1), or (column, R, G, B)
        on a parade, each 0..1 up the panel; None hides."""
        if point != self._marker:
            self._marker = point
            self.update()

    def set_data(self, counts: Any, color: Any = None) -> None:
        """(bins, cols) counts, bin 0 = black, and optional (3, bins, cols) R, G, B sums of
        each cell; on a parade, (3, bins, cols) channel counts. None counts clears."""
        if counts is not None and counts is self._counts_src and color is self._color_src:
            return
        self._counts_src = counts
        self._color_src = color
        if counts is not None:
            counts = np.asarray(counts, dtype=float)
            if counts.ndim != (3 if self._parade else 2) or float(counts.max()) <= 0.0:
                counts = None
        if counts is not None and self._parade:
            color = None
        if color is not None:
            color = np.asarray(color, dtype=float)
            if counts is None or color.shape != (3, *counts.shape):
                color = None
        if counts is None and self._counts is None:
            return
        self._counts = counts
        self._color = color
        self._images = None
        self.update()

    def _panels(self) -> np.ndarray:
        """(panels, bins, cols) counts: one panel, or R, G, B on a parade."""
        assert self._counts is not None
        return self._counts if self._parade else self._counts[None]

    def _trace_images(self) -> list[QImage] | None:
        if self._images is None and self._counts is not None:
            vals = np.log1p(self._shown_panels()) if self._log_scale else self._shown_panels()
            # A flat area piles into a few bins; scaling by their peak would leave every other trace black.
            ref = float(np.percentile(vals[vals > 0], 99))
            levels = np.clip(vals / ref, 0.0, 1.0)
            if self._parade:
                hexes = (THEME.channel_red_text, THEME.channel_green_text, THEME.channel_blue_text)
                tints = [np.broadcast_to(np.array(QColor(c).getRgbF()[:3]), (*levels.shape[1:], 3)) for c in hexes]
            elif self._color is None:
                tints = [np.ones((*levels.shape[1:], 3))]
            else:
                # Each cell's mean color at full brightness; the count sets how bright it draws.
                mean = np.moveaxis(self._color, 0, -1)
                peak = mean.max(axis=-1, keepdims=True)
                tints = [np.divide(mean, peak, out=np.ones_like(mean), where=peak > 0)]
            if self._parade and not self._split():
                # Pure primaries, not the channel tokens: only these add up to white where R, G and B coincide.
                levels = levels.max(axis=0, keepdims=True)
                tints = [np.moveaxis(np.clip(vals / ref, 0.0, 1.0), 0, -1) / np.maximum(levels[0][..., None], 1e-9)]
            self._images = []
            for level, tint in zip(levels, tints):
                # Premultiplied, as on the vectorscope: an empty cell shows the chart background.
                rgba = np.concatenate([tint * level[..., None], level[..., None]], axis=-1)
                rgba = np.ascontiguousarray(np.flipud(rgba * 255.0).astype(np.uint8))
                h, w = level.shape
                self._images.append(QImage(rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888_Premultiplied).copy())
        return self._images

    def _shown_marks(self, tones: np.ndarray) -> np.ndarray:
        """Per-channel axis positions (first axis R, G, B) moved by the base shift, as drawn."""
        shifts = self._base_shifts()
        if shifts is None:
            return tones
        from negpy.features.exposure.analysis import WAVEFORM_BINS

        offset = shifts / WAVEFORM_BINS
        return tones + (offset[:, None] if tones.ndim == 2 else offset)

    def _scan_ranges(self) -> list[float] | None:
        """Each channel's density range between its stretch marks: the film's own range, which a
        scan's exposure moves up or down the axis but does not change."""
        if not self._scan or self._scan_marks is None or self._counts is None:
            return None
        from negpy.features.exposure.analysis import SCAN_DENSITY_RANGE

        lo, hi = SCAN_DENSITY_RANGE
        return [abs(float(top) - float(bottom)) * (hi - lo) for bottom, top in self._scan_marks]

    def _y(self, tone: float, h: int) -> float:
        """The print's tones line up with the zone strip; a scan's densities fill the height."""
        return h - tone * h if self._scan else _tone_y(tone, h)

    def _panel_rects(self, n: int) -> list[QRect]:
        w, h = self.width(), self.height()
        gap = self._PARADE_GAP if n > 1 else 0
        pw = (w - gap * (n - 1)) / n
        return [QRect(int(i * (pw + gap)), 0, int((i + 1) * pw + i * gap) - int(i * (pw + gap)), h) for i in range(n)]

    def paintEvent(self, event) -> None:
        from negpy.features.exposure.analysis import encoded_of_zone, scan_density_axis

        painter = QPainter(self)
        w, h = self.width(), self.height()
        _fill_ground(painter, self)

        images = self._trace_images()
        counts = self._counts
        rects = self._panel_rects(3 if self._split() else 1)
        # The rect each channel's marks and rings sit in: its own panel, or the one shared plot.
        channel_rects = rects if self._split() else rects * 3
        ticks: list[tuple[int, int, int]] = []
        if images is not None and counts is not None:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            # Ticks read the unshifted counts: past the axis at the bottom, at full scale (or paper white) at the top.
            raw = self._panels()
            bottom, top = raw[:, 0] > 0, raw[:, -1] > 0
            if self._clip_limits is not None and not self._scan:
                bottom, top = self._paper_clip_columns(raw)
            if self._scan and self._full_scale is not None and self._full_scale.shape == top.shape:
                top = self._full_scale > 0
            if not self._split() and self._parade:
                bottom, top = bottom.any(axis=0, keepdims=True), top.any(axis=0, keepdims=True)
            for image, rect, low, high in zip(images, rects, bottom, top):
                y_top, y_bottom = round(self._y(1.0, h)), round(self._y(0.0, h))
                painter.drawImage(QRect(rect.x(), y_top, rect.width(), y_bottom - y_top), image)
                cols = low.shape[0]
                for marks, y in ((low, h - 3), (high, 2)):
                    for c in np.flatnonzero(marks).tolist():
                        ticks.append((rect.x() + int(c * rect.width() / cols), rect.x() + int((c + 1) * rect.width() / cols), y))
            if self._split():
                painter.setPen(QPen(QColor(THEME.border_primary), 1))
                for rect in rects[1:]:
                    painter.drawLine(rect.x() - 2, 0, rect.x() - 2, h)

        font = QFont(self.font())
        font.setPixelSize(THEME.font_size_micro)
        painter.setFont(font)
        if self._scan:
            guides = [(float(scan_density_axis(d)), f"{d:.1f}") for d in self._SCAN_GUIDES]
        else:
            # The zone strip beside the chart names these lines.
            guides = [(float(encoded_of_zone(zone)), "") for zone in range(1, len(ZONE_LABELS) - 1)]
        for tone, label in guides:
            y = int(self._y(tone, h))
            painter.setPen(_guide_pen())
            painter.drawLine(0, y, w, y)
            if label:
                _draw_plated_text(
                    painter, QRect(THEME.space_xs, y - 12, 40, 12), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom, label
                )
        ranges = self._scan_ranges()
        if self._split():
            # Channel letters, so the panel order reads without telling the traces apart by hue.
            for i, (rect, letter) in enumerate(zip(rects, "RGB")):
                text = letter if ranges is None else f"{letter} {ranges[i]:.2f}"
                _draw_plated_text(
                    painter,
                    rect.adjusted(0, THEME.space_xs, -THEME.space_xs, 0),
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop,
                    text,
                )
        if self._scan:
            caption = self._scan_caption
            if ranges is not None and not self._split():
                caption += " · " + tr("range") + " " + "  ".join(f"{letter} {r:.2f}" for letter, r in zip("RGB", ranges))
            _draw_plated_text(
                painter, QRect(THEME.space_xs, THEME.space_xs, w, 12), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, caption
            )
            if self._scan_marks is not None and counts is not None:
                hexes = (THEME.channel_red_text, THEME.channel_green_text, THEME.channel_blue_text)
                for rect, ends, hex_ in zip(channel_rects, self._shown_marks(self._scan_marks), hexes):
                    painter.setPen(QPen(with_alpha(THEME.text_primary if self._split() else hex_, 170), 1))
                    for tone in ends:
                        y = int(min(max(h - tone * h, 1.0), h - 2.0))
                        painter.drawLine(rect.x(), y, rect.x() + rect.width() - 1, y)
            if self._scan_base is not None and counts is not None:
                hexes = (THEME.channel_red_text, THEME.channel_green_text, THEME.channel_blue_text)
                for rect, tone, hex_ in zip(channel_rects, self._shown_marks(self._scan_base), hexes):
                    painter.setPen(QPen(with_alpha(THEME.text_primary if self._split() else hex_, 220), 1, Qt.PenStyle.DotLine))
                    y = int(min(max(h - tone * h, 1.0), h - 2.0))
                    painter.drawLine(rect.x(), y, rect.x() + rect.width() - 1, y)
        else:
            _draw_name(painter, self)

        if self._marker is not None and counts is not None:
            x, *tones = self._marker
            if len(tones) == 3 and self._scan:
                tones = list(self._shown_marks(np.asarray(tones, dtype=float)))
            if len(tones) == 3 and self._split() and self._aligned():
                # Green's level across all three panels: a neutral rings on it in each.
                gy = min(max(self._y(tones[1], h), 0.0), h - 1.0)
                painter.setPen(QPen(with_alpha(THEME.text_on_accent, 90), 1, Qt.PenStyle.DashLine))
                painter.drawLine(QPointF(0, gy), QPointF(w, gy))
            for rect, tone in zip(channel_rects if len(tones) == 3 else rects, tones):
                # Kept a ring's width inside the panel, so an edge column's mark is not cut in half.
                mx = min(max(rect.x() + x * rect.width(), rect.x() + 5.0), rect.x() + rect.width() - 5.0)
                my = min(max(self._y(tone, h), 5.0), h - 5.0)
                painter.setPen(QPen(with_alpha(THEME.text_on_accent, 90), 1, Qt.PenStyle.DashLine))
                painter.drawLine(QPointF(mx, 0), QPointF(mx, h))
                _draw_hover_ring(painter, QPointF(mx, my))

        # Over the label plates, so a clipped column under a caption still shows.
        shadow, highlight = self._clip_colors
        for x1, x2, y in ticks:
            painter.setPen(QPen(QColor(highlight if y < h / 2 else shadow), 2))
            painter.drawLine(x1, y, x2, y)


class VectorscopeWidget(QWidget):
    """The print's CIELAB a*b* plane, +a right and +b up; brightness is the pixel count at a hue
    and chroma, on a log scale. Rim ticks mark the working-space primaries and secondaries. The log
    chroma scale opens up the near-neutral center, where a toner or a cast lives."""

    _SIZE = 255  # small enough for negpy_core to draw on one core, so that a busy machine holds up no frame
    # L* and the share of chroma where the photo holds few pixels of a color, and where it holds most.
    _FAINT, _DENSE = (66.0, 1.0), (86.0, 0.9)
    # A toner's few units of chroma show at least this much color; a neutral shows none.
    _SHOWN_CHROMA, _NEUTRAL = 50.0, 3.0
    _RINGS = (5.0, 20.0, 40.0)
    _LABEL_ROOM = 28  # the hue letters sit outside the rim

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(40)
        self._counts: np.ndarray | None = None
        # The array set_data last received: the same one again returns early.
        self._counts_src: Any = None
        self._log_scale = False
        self._image: QImage | None = None
        self._colors: dict[bool, tuple[np.ndarray, np.ndarray]] = {}
        self._ticks: list[tuple[str, float]] = []
        self._backdrop: tuple | None = None  # the pixels _ChartPainter.keep holds
        self._values: tuple[tuple, QPixmap] | None = None  # (what they were drawn for, the ring values)
        self._marker: tuple[float, float] | None = None

    def set_marker(self, ab: tuple[float, float] | None) -> None:
        """The hovered pixel's (a*, b*); None hides."""
        if ab != self._marker:
            self._marker = ab
            self.update()

    def set_log_scale(self, enabled: bool) -> None:
        if bool(enabled) != self._log_scale:
            self._log_scale = bool(enabled)
            self._image = None
            self.update()

    def set_data(self, counts: Any) -> None:
        """(hue, chroma) polar counts; None clears."""
        if counts is not None and counts is self._counts_src:
            return
        self._counts_src = counts
        if counts is not None:
            counts = np.asarray(counts, dtype=float)
            if counts.ndim != 2 or float(counts.max()) <= 0.0:
                counts = None
        if counts is None and self._counts is None:
            return
        self._counts = counts
        self._image = None
        self.update()

    def _trace_colors(self) -> tuple[np.ndarray, np.ndarray]:
        """Each display pixel's own hue as (size, size, 3) uint8 BGR, for a faint and for a dense trace."""
        if self._log_scale not in self._colors:
            from negpy.features.exposure.analysis import scope_chroma
            from negpy.kernel.image.logic import lab_to_rgb_working, working_oetf_encode

            u = (np.arange(self._SIZE) + 0.5) / self._SIZE * 2.0 - 1.0
            x, y = np.meshgrid(u, u[::-1])
            chroma = scope_chroma(np.minimum(np.hypot(x, y), 1.0), self._log_scale)
            shown = np.maximum(chroma, self._SHOWN_CHROMA * np.minimum(chroma / self._NEUTRAL, 1.0))
            hue = np.arctan2(y, x)

            def color(lightness: float, share: float) -> np.ndarray:
                lab = np.stack([np.full_like(x, lightness), share * shown * np.cos(hue), share * shown * np.sin(hue)], axis=-1)
                rgb = lab_to_rgb_working(lab.astype(np.float32))
                # A color past the gamut fades toward its gray, because clipping it would turn its hue.
                gray = lab_to_rgb_working(np.array([[lightness, 0.0, 0.0]], dtype=np.float32))[0]
                off = rgb - gray
                room = np.where(off > 0.0, 1.0 - gray, gray) / np.maximum(np.abs(off), 1e-6)
                rgb = gray + off * np.minimum(room.min(axis=-1, keepdims=True), 1.0)
                encoded = np.asarray(working_oetf_encode(np.clip(rgb, 0.0, 1.0).astype(np.float32)))
                return np.ascontiguousarray((encoded * 255.0 + 0.5).astype(np.uint8)[..., ::-1])

            self._colors[self._log_scale] = color(*self._FAINT), color(*self._DENSE)
        return self._colors[self._log_scale]

    def _trace_image(self) -> QImage | None:
        if self._image is None and self._counts is not None:
            from negpy.features.exposure.analysis import vectorscope_image

            # BGRA bytes are Qt's own 32-bit layout, which it scales without a conversion.
            bgra = vectorscope_image(self._counts, *self._trace_colors(), self._log_scale)
            self._image = QImage(bgra.data, self._SIZE, self._SIZE, self._SIZE * 4, QImage.Format.Format_ARGB32_Premultiplied).copy()
        return self._image

    def _hue_ticks(self) -> list[tuple[str, float]]:
        if not self._ticks:
            from negpy.kernel.image.logic import rgb_to_lab_working

            primaries = (("R", (1, 0, 0)), ("Y", (1, 1, 0)), ("G", (0, 1, 0)), ("C", (0, 1, 1)), ("B", (0, 0, 1)), ("M", (1, 0, 1)))
            lab = rgb_to_lab_working(np.array([rgb for _l, rgb in primaries], dtype=np.float32))
            self._ticks = [(label, float(np.arctan2(lab[i, 2], lab[i, 1]))) for i, (label, _rgb) in enumerate(primaries)]
        return self._ticks

    def _disc(self) -> tuple[QPointF, float]:
        """The scope's center and radius."""
        side = max(8.0, min(self.width(), self.height()) - float(self._LABEL_ROOM))
        return QPointF(self.width() / 2.0, self.height() / 2.0), side / 2.0

    def _ring_radii(self, rim: float) -> list[tuple[float, float]]:
        from negpy.features.exposure.analysis import scope_radius

        return [(chroma, float(scope_radius(chroma, self._log_scale)) * rim) for chroma in self._RINGS]

    def _draw_backdrop_layers(self, painter: QPainter) -> None:
        """What lies under the trace, or outside it."""
        center, rim = self._disc()
        _fill_ground(painter, self)
        painter.setPen(_guide_pen())
        for _chroma, r in self._ring_radii(rim):
            painter.drawEllipse(center, r, r)
        painter.drawEllipse(center, rim, rim)
        painter.drawLine(QPointF(center.x() - 6, center.y()), QPointF(center.x() + 6, center.y()))
        painter.drawLine(QPointF(center.x(), center.y() - 6), QPointF(center.x(), center.y() + 6))
        painter.setPen(QColor(THEME.text_hint))
        for label, angle in self._hue_ticks():
            lx, ly = center.x() + float(np.cos(angle)) * (rim + 8), center.y() - float(np.sin(angle)) * (rim + 8)
            painter.drawText(QRectF(lx - 6, ly - 6, 12, 12), Qt.AlignmentFlag.AlignCenter, label)

    def _ring_values(self, font: QFont) -> QPixmap:
        """The ring values on a clear picture of the chart, drawn again only for another size or scale."""
        ratio = self.devicePixelRatioF()
        key = (self.width(), self.height(), ratio, self._log_scale)
        if self._values is not None and self._values[0] == key:
            return self._values[1]
        layer = QPixmap(math.ceil(self.width() * ratio), math.ceil(self.height() * ratio))
        layer.setDevicePixelRatio(ratio)
        layer.fill(Qt.GlobalColor.transparent)
        painter = QPainter(layer)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setFont(font)
        center, rim = self._disc()
        # Between the green and cyan letters, the hues a photo holds least.
        angles = dict(self._hue_ticks())
        between = (angles["G"] + angles["C"] % (2 * np.pi)) / 2
        cos, sin = float(np.cos(between)), float(np.sin(between))
        last = 0.0
        for chroma, r in self._ring_radii(rim):
            if r - last < 14.0:  # a label's height: a closer ring would stack labels
                continue
            last = r
            _draw_edged_text(painter, QPointF(center.x() + cos * r, center.y() - sin * r), f"{chroma:.0f}")
        painter.end()
        self._values = (key, layer)
        return layer

    def paintEvent(self, event) -> None:
        painter = _ChartPainter(self, event.region())
        font = QFont(self.font())
        font.setPixelSize(THEME.font_size_micro)
        painter.setFont(font)
        if self.property(ON_PLATE):
            self._draw_backdrop_layers(painter)
        else:
            self._backdrop = painter.keep(
                self._backdrop, lambda: self._draw_backdrop_layers(painter), None, self.width(), self.height(), self._log_scale
            )

        center, rim = self._disc()
        image = self._trace_image()
        if image is not None:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawImage(QRectF(center.x() - rim, center.y() - rim, 2 * rim, 2 * rim), image)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        painter.drawPixmap(0, 0, self._ring_values(font))

        painter.setPen(QPen(QColor(THEME.text_hint), 1.5))
        for _label, angle in self._hue_ticks():
            cos, sin = float(np.cos(angle)), float(np.sin(angle))
            painter.drawLine(
                QPointF(center.x() + cos * rim, center.y() - sin * rim), QPointF(center.x() + cos * (rim - 5), center.y() - sin * (rim - 5))
            )
        _draw_name(painter, self)

        if self._marker is not None and self._counts is not None:
            from negpy.features.exposure.analysis import scope_radius

            a, b = self._marker
            r = min(float(scope_radius(float(np.hypot(a, b)), self._log_scale)), 1.0) * rim
            angle = float(np.arctan2(b, a))
            spot = QPointF(center.x() + np.cos(angle) * r, center.y() - np.sin(angle) * r)
            painter.setPen(QPen(with_alpha(THEME.text_on_accent, 90), 1, Qt.PenStyle.DashLine))
            painter.drawLine(center, spot)
            _draw_hover_ring(painter, spot)


class ZoneStripWidget(QWidget):
    """Print-zone occupancy up the right side of a chart (0 to X), or lying under one, opacity
    square-root scaled so a small mass reads. A tone counts in its nearest zone, where the charts draw
    it; the end cells run to the strip's ends, so 0 and X are as easy to hit as the others.
    A cell click asks for that zone and the next photo click places a tone there. A double-click
    toggles the Zone Overlay, so a single click waits out the double-click interval."""

    zone_clicked = pyqtSignal(int)
    zone_double_clicked = pyqtSignal()
    zone_hovered = pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._upright = True
        self._fix_thickness()
        self.setMouseTracking(True)
        self._occ: np.ndarray | None = None
        self._warn: tuple[bool, bool] = (False, False)
        self._clip_colors: tuple[str, str] = palette_for("standard").pair
        self._armed: int | None = None
        self._traced: int | None = None
        self._placement_enabled = True
        self._overlay_hint = ""
        self._pending: int | None = None
        self._hovered: int | None = None
        self._click_timer = QTimer(self)
        self._click_timer.setSingleShot(True)
        self._click_timer.setInterval(QApplication.doubleClickInterval())
        self._click_timer.timeout.connect(self._fire_click)

    def set_upright(self, upright: bool) -> None:
        """Up the side of a chart, 0 at the bottom, or lying under it, 0 at the left."""
        if upright != self._upright:
            self._upright = upright
            self._fix_thickness()
            self.update()

    def _fix_thickness(self) -> None:
        fixed, free = QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding
        self.setMinimumSize(0, 0)
        self.setMaximumSize(QWIDGETSIZE_MAX, QWIDGETSIZE_MAX)
        if self._upright:
            self.setFixedWidth(ZONE_STRIP_WIDTH)
            self.setSizePolicy(fixed, free)
        else:
            self.setFixedHeight(STEP_WEDGE_HEIGHT)
            self.setSizePolicy(free, fixed)

    def _cell_bounds(self) -> list[tuple[int, int]]:
        """(top, bottom) per zone, 0 first; (left, right) on a lying strip."""
        from negpy.features.exposure.analysis import encoded_of_zone

        inner = [encoded_of_zone(i + 0.5) for i in range(len(ZONE_LABELS) - 1)]
        if not self._upright:
            edges = [0, *(round(_tone_x(tone, self.width())) for tone in inner), self.width()]
            return list(zip(edges, edges[1:]))
        h = self.height()
        edges = [h, *(round(_tone_y(tone, h)) for tone in inner), 0]
        return [(top, bottom) for bottom, top in zip(edges, edges[1:])]

    def set_placement_enabled(self, enabled: bool) -> None:
        """Zone placement works on the print curve only; a slide or a Positive frame says so."""
        self._placement_enabled = bool(enabled)
        if not enabled:
            self.unsetCursor()

    def set_overlay_hint(self, markup: str) -> None:
        """The tooltip's second line, the Zone Overlay double-click with its key chip."""
        self._overlay_hint = markup

    def update_data(self, occ: np.ndarray | None, warnings: tuple[bool, bool] = (False, False)) -> None:
        self._occ = occ
        self._warn = warnings
        self.update()

    def set_clip_colors(self, shadow: str, highlight: str) -> None:
        """The Clipping Overlay's pair, for the tint on a clipped end."""
        if (shadow, highlight) != self._clip_colors:
            self._clip_colors = (shadow, highlight)
            self.update()

    def set_armed(self, zone: int | None) -> None:
        """Outline the zone waiting for a canvas click, or clear it."""
        if zone != self._armed:
            self._armed = zone
            self.update()

    def set_traced(self, zone: int | None) -> None:
        """Outline the zone a hovered tone prints in, or clear it."""
        if zone != self._traced:
            self._traced = zone
            self.update()

    def _along(self, event) -> float:
        return event.position().y() if self._upright else event.position().x()

    def _cell_at(self, along: float) -> int:
        """The zone at a height on an upright strip, or at an x on a lying one."""
        cells = enumerate(self._cell_bounds())
        return next((i for i, (start, end) in cells if (along >= start if self._upright else along < end)), len(ZONE_LABELS) - 1)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._occ is not None:
            self._pending = self._cell_at(self._along(event))
            self._click_timer.start()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._click_timer.stop()
            self._pending = None
            self.zone_double_clicked.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def _fire_click(self) -> None:
        if self._pending is not None:
            cell, self._pending = self._pending, None
            self.zone_clicked.emit(cell)

    def _set_hovered(self, cell: int | None) -> None:
        if cell != self._hovered:
            self._hovered = cell
            self.zone_hovered.emit(cell)

    def leaveEvent(self, event) -> None:
        self._set_hovered(None)
        super().leaveEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._occ is not None:
            cell = self._cell_at(self._along(event))
            self._set_hovered(cell)
            text = tr("Zone {value}: {value1:.1f}%", value=ZONE_LABELS[cell], value1=float(self._occ[cell]) * 100)
            if self._placement_enabled:
                text += tr(" · click to place a tone here")
                self.setCursor(Qt.CursorShape.PointingHandCursor)
            else:
                text = tr("<b>Disabled for Slides/Reversal Film</b><br>{text}", text=text)
            if self._overlay_hint:
                text += f"<br>{self._overlay_hint}"
            self.setToolTip(wrap_tooltip(text))
        else:
            self.unsetCursor()
        super().mouseMoveEvent(event)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        if not self.property(ON_PLATE):
            painter.fillRect(self.rect(), QColor(THEME.bg_inset))

        if self._occ is not None:
            n = len(ZONE_LABELS)
            font = QFont(self.font())
            font.setPixelSize(THEME.font_size_micro)
            painter.setFont(font)
            shadow_warn, highlight_warn = self._warn
            base_bg = QColor(THEME.bg_inset)
            for i, (start, end) in enumerate(self._cell_bounds()):
                cell = QRect(0, start, self.width(), end - start) if self._upright else QRect(start, 0, end - start, self.height())
                frac = float(self._occ[i])
                tone = 40 + int(215 * i / (n - 1))
                alpha = int(min(1.0, np.sqrt(frac)) * 235)
                painter.fillRect(cell, QColor(tone, tone, tone, alpha))
                r = (tone * alpha + base_bg.red() * (255 - alpha)) / 255.0
                g = (tone * alpha + base_bg.green() * (255 - alpha)) / 255.0
                b = (tone * alpha + base_bg.blue() * (255 - alpha)) / 255.0
                tint = (
                    self._clip_colors[0] if (shadow_warn and i <= 1) else (self._clip_colors[1] if (highlight_warn and i >= n - 2) else "")
                )
                if tint:
                    tc = QColor(tint)
                    painter.fillRect(cell, with_alpha(tint, 90))
                    r = (tc.red() * 90 + r * 165) / 255.0
                    g = (tc.green() * 90 + g * 165) / 255.0
                    b = (tc.blue() * 90 + b * 165) / 255.0
                armed = i == self._armed
                if armed:
                    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
                    painter.setPen(QPen(QColor(THEME.border_checked_hover), 1))
                    painter.setBrush(with_alpha(THEME.bg_checked_hover, 200))
                    dx, dy = (2.5, 1.5) if self._upright else (1.5, 2.5)
                    painter.drawRoundedRect(QRectF(cell).adjusted(dx, dy, -dx, -dy), THEME.radius_sm, THEME.radius_sm)
                    painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
                    ink = THEME.text_on_accent
                elif alpha == 0 and not tint:
                    ink = THEME.text_secondary
                else:
                    lin = [((c / 255.0) / 12.92 if c / 255.0 <= 0.04045 else ((c / 255.0 + 0.055) / 1.055) ** 2.4) for c in (r, g, b)]
                    luma = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
                    ink = THEME.mark_shadow if luma > 0.179 else THEME.text_on_accent
                if not self._upright or cell.height() > painter.fontMetrics().capHeight():
                    painter.setPen(QPen(QColor(ink)))
                    painter.drawText(cell, Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextDontClip, ZONE_LABELS[i])
                if i == self._traced:
                    painter.setPen(QPen(QColor(THEME.mark_photo), 1))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawRect(cell.adjusted(1, 0, -2, -1) if self._upright else cell.adjusted(0, 1, -1, -2))


class StepWedgeWidget(QWidget):
    """21-step transmission wedge printed through the frame's curve, alternative process and
    toning, paper black left to paper white right. The usable span is bracketed where neighboring
    steps still separate; labels are wedge density in this scan's own D units."""

    # Label every tenth step, so a sidebar-width strip still gets an axis. At sidebar width
    # the 21 patches are far too narrow to label individually.
    _LABEL_EVERY = 10
    _LABEL_MIN_PX = 34.0  # width per label below which they collide

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(STEP_WEDGE_HEIGHT)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)
        self._enc: np.ndarray | None = None
        self._step_d: float = 0.0
        self._colors: list = []
        self._span: tuple[int, int] | None = None

    def update_data(
        self,
        enc: Any,
        step_density: float,
        color_space: str,
        monitor_icc_bytes: Any = None,
        proof: Any = None,
        span: Any = None,
    ) -> None:
        """`enc` is the 21 display-encoded patches, gray (21,) or toned (21, 3). They go through the
        canvas's display transform, soft proof included (it rides the display LUT, not the buffer),
        so wedge and frame agree. `span` is the usable span the marks show, else read off the
        patches' luminance, as the label contrast is."""
        from negpy.desktop.converters import ImageConverter
        from negpy.features.exposure.analysis import wedge_luma, wedge_usable_span

        self._step_d = step_density
        if enc is None:
            self._enc = None
            self._colors = []
        else:
            patches = np.clip(np.asarray(enc, dtype=np.float32), 0.0, 1.0)
            rgb = patches if patches.ndim == 2 else np.repeat(patches[:, None], 3, axis=1)
            self._enc = wedge_luma(patches)
            img = ImageConverter.to_qimage(rgb.reshape(1, -1, 3), color_space, monitor_icc_bytes, proof)
            self._colors = [img.pixelColor(i, 0) for i in range(img.width())]
        if span is None and self._enc is not None:
            span = wedge_usable_span(self._enc)
        self._span = None if span is None else (int(span[0]), int(span[1]))
        self.update()

    def _plot_to_x(self, px: float) -> float:
        """The Curve chart's x axis; the right contents margin is the room its zone strip takes."""
        lo, hi = PhotometricCurveWidget._X_MIN, PhotometricCurveWidget._X_MAX
        return (px - lo) / (hi - lo) * self.contentsRect().width()

    def mouseMoveEvent(self, event) -> None:
        if self._enc is not None and self.width() > 0:
            n = len(self._enc)
            x = event.position().x()
            step = min(range(n), key=lambda i: abs(self._plot_to_x(i / (n - 1)) - x))
            self.setToolTip(tr("Step {step}: density {value:.2f}", step=step, value=step * self._step_d))
        super().mouseMoveEvent(event)

    def _patch_bounds(self) -> list:
        """(x0, x1) per patch. Integer-aligned: fractional edges leave antialiased hairlines
        between adjacent fills, which read as extra steps."""
        n = len(self._enc) if self._enc is not None else 0
        if n < 2:
            return [(0, self.width())] * n
        # Edges halfway between step centers, so the end patches stop half a step past the ends.
        edges = [round(self._plot_to_x((i - 0.5) / (n - 1))) for i in range(n + 1)]
        return list(zip(edges, edges[1:]))

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        # The well shows past the end steps, so the wedge says where the axis ends.
        painter.fillRect(self.rect(), QColor(THEME.bg_well))
        if self._enc is None or self.width() < len(self._enc):
            return

        h = self.height()
        bounds = self._patch_bounds()
        for (x0, x1), color in zip(bounds, self._colors):
            painter.fillRect(x0, 0, x1 - x0, h, color)

        span = self._span
        if span is not None:
            # The hover ring's pens, so a mark holds on black and white steps alike; ticks at the
            # top and bottom edges leave the middle row to the step labels.
            tick = h // 4
            for edge in span:
                x = round(self._plot_to_x(edge / (len(bounds) - 1)))
                for pen in (QPen(with_alpha(THEME.canvas_bg_black, 200), 3), QPen(with_alpha(THEME.text_on_accent, 220), 1)):
                    painter.setPen(pen)
                    painter.drawLine(x, 0, x, tick)
                    painter.drawLine(x, h - tick, x, h)

        labelled = range(0, len(self._enc), self._LABEL_EVERY)
        if self.width() / len(labelled) >= self._LABEL_MIN_PX:
            font = QFont(self.font())
            font.setPixelSize(THEME.font_size_micro)
            painter.setFont(font)
            last = labelled[-1]
            for i in labelled:
                text = f"{i * self._step_d:.2f}"
                x0, x1 = bounds[i]
                # A label is wider than its own patch and drawText clips to the rect it is given, so
                # widen the box past the patch. Labels sit 5 apart and cannot collide. The two end
                # labels align to the strip edge the way an axis does: sliding their box inward instead
                # would centre them over the wrong step.
                box = QRect(x0 - (x1 - x0), 0, 3 * (x1 - x0), h)
                flags = Qt.AlignmentFlag.AlignVCenter
                if i == 0:
                    box.setLeft(bounds[0][0] + 2)
                    flags |= Qt.AlignmentFlag.AlignLeft
                elif i == last:
                    box.setRight(bounds[-1][1] - 3)
                    flags |= Qt.AlignmentFlag.AlignRight
                else:
                    flags |= Qt.AlignmentFlag.AlignHCenter
                # Flip against the patch: a light label vanishes on paper white, a dark one on black.
                painter.setPen(
                    with_alpha(THEME.canvas_bg_black, 220) if float(self._enc[i]) > 0.5 else with_alpha(THEME.text_on_accent, 235)
                )
                painter.drawText(box, flags, text)


class ScopeRow(QWidget):
    """The charts with the zone strip at their right or under them, which moves to the canvas plate as one."""

    def __init__(self, charts: QWidget, strip: ZoneStripWidget, parent=None):
        super().__init__(parent)
        self._strip = strip
        self._under = False
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(1)
        layout.addWidget(charts, 1)
        layout.addWidget(strip)

    def set_strip_under(self, under: bool) -> None:
        """Lay the strip under the charts, for one that draws print tones across."""
        if under != self._under:
            self._under = under
            self._strip.set_upright(not under)
            self.layout().setDirection(QBoxLayout.Direction.TopToBottom if under else QBoxLayout.Direction.LeftToRight)
            self.update()

    def paintEvent(self, event) -> None:
        if not self._strip.isHidden():
            at = self._strip.pos()
            line = QRect(0, at.y() - 1, self.width(), 1) if self._under else QRect(at.x() - 1, 0, 1, self.height())
            QPainter(self).fillRect(line, QColor(THEME.border_well))


class ChartWell(QWidget):
    """Charts stacked in one track: the first stretches, a hairline parts each shown chart from the
    one above, and an edge drawn over them rounds the square charts' corners."""

    def __init__(self, *charts: QWidget, parent=None):
        super().__init__(parent)
        self._charts = charts
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(1)
        for i, chart in enumerate(charts):
            layout.addWidget(chart, 0 if i else 1)
        self._edge = _WellEdge(self)

    def shown(self) -> list[QWidget]:
        return [chart for chart in self._charts if not chart.isHidden()]

    def take_back(self) -> None:
        """Puts the first chart in its place again, after another parent held it."""
        self.layout().insertWidget(0, self._charts[0], 1)
        self._charts[0].show()
        self._edge.raise_()

    def resizeEvent(self, event) -> None:
        self._edge.setGeometry(self.rect())
        super().resizeEvent(event)

    def paintEvent(self, event) -> None:
        QPainter(self).fillRect(self.rect(), QColor(THEME.bg_well))


class _WellEdge(QWidget):
    def __init__(self, well: ChartWell):
        super().__init__(well)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        edge = QPainterPath()
        edge.addRoundedRect(rect, THEME.radius_lg, THEME.radius_lg)
        outside = QPainterPath()
        outside.addRect(QRectF(self.rect()))
        # The well sits on a card: the corners take its color.
        painter.fillPath(outside.subtracted(edge), QColor(THEME.bg_card))
        painter.setPen(QPen(QColor(THEME.border_well), 1))
        for chart in self.parentWidget().shown()[1:]:
            y = chart.y() - 0.5
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
        painter.drawPath(edge)


def _crest(data: list, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """A histogram's outline on a card header, clear of the top edge."""
    return np.arange(len(data)) * (w / max(len(data) - 1, 1)), h - 0.5 - np.asarray(data, dtype=np.float64) * (h - 2.5)


def _draw_crest(painter: _ChartPainter, data: list, w: int, h: int, fill: QBrush, line: QPen) -> None:
    """The area under a card header's histogram, then its outline."""
    xs, ys = _crest(data, w, h)
    painter.setBrush(fill)
    painter.fill_under(xs, ys, h)
    painter.setPen(line)
    painter.stroke_line(xs, ys, spiky=True)


class MiniHistogramWidget(QWidget):
    """The print's luminance histogram on a card header (Tone, Roll Analysis), always on the linear scale."""

    def __init__(self, parent=None, clip_strips: bool = True):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._data_l: list = []
        self._clip_strips = clip_strips
        self._clip_colors: tuple[str, str] = palette_for("standard").pair
        self._clip_low: bool = False
        self._clip_high: bool = False

    def set_clip_colors(self, shadow: str, highlight: str) -> None:
        """The Clipping Overlay's pair, for the strips at the clipped ends."""
        if (shadow, highlight) != self._clip_colors:
            self._clip_colors = (shadow, highlight)
            self.update()

    def update_data(self, buffer: Any, limits: Any = None) -> None:
        """`limits` are a proof's paper (black, white) R, G, B, where the clip strips then read (Proof Scopes)."""
        if buffer is None or not isinstance(buffer, np.ndarray):
            self._data_l = []
            self._clip_low = False
            self._clip_high = False
            self.update()
            return
        if buffer.shape == (4, 256):
            max_val = float(np.max(buffer[3]))
            self._data_l = (buffer[3].astype(float) / max_val).tolist() if max_val > 0 else []
            total = float(buffer[3].sum())
            lo, hi = 0, 255
            if limits is not None:
                from negpy.domain.types import LUMA_COEFFS

                lo, hi = (int(min(max(np.floor(float(np.asarray(v, dtype=float) @ LUMA_COEFFS) * 256), 0), 255)) for v in limits)
            if total > 0:
                self._clip_low = float(buffer[3, : lo + 3].sum()) / total > _CLIP_THRESH
                self._clip_high = float(buffer[3, max(hi - 2, 0) :].sum()) / total > _CLIP_THRESH
            else:
                self._clip_low = False
                self._clip_high = False
        self.update()

    def paintEvent(self, event) -> None:
        if not self._data_l:
            return
        painter = _ChartPainter(self, event.region())
        w, h = self.width(), self.height()
        fade = QLinearGradient(0, 2, 0, h)
        fade.setColorAt(0.0, with_alpha(THEME.text_secondary, 72))
        fade.setColorAt(1.0, with_alpha(THEME.text_secondary, 5))
        _draw_crest(painter, self._data_l, w, h, QBrush(fade), QPen(with_alpha(THEME.text_secondary, 160), 1.2))

        # A short mark at the end that clips, at the foot of the chart.
        if self._clip_strips and self._clip_low:
            painter.fillRect(QRectF(0.5, h - 11, 2.5, 10), with_alpha(self._clip_colors[0], 210))
        if self._clip_strips and self._clip_high:
            painter.fillRect(QRectF(w - 3.0, h - 11, 2.5, 10), with_alpha(self._clip_colors[1], 210))


class MiniRGBHistogramWidget(QWidget):
    """MiniHistogramWidget's per-channel twin on the Filtration header: a color cast reads as the
    channels pulling apart. Fed the same (4, 256) [R, G, B, L] buffer."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._channels: dict[str, list] = {}

    def update_data(self, buffer: Any) -> None:
        if buffer is None or not isinstance(buffer, np.ndarray) or buffer.shape != (4, 256):
            self._channels = {}
            self.update()
            return
        self._channels = {}
        for idx, key in ((0, "r"), (1, "g"), (2, "b")):
            row = buffer[idx].astype(float)
            max_val = float(row.max())
            self._channels[key] = (row / max_val).tolist() if max_val > 0 else []
        self.update()

    def paintEvent(self, event) -> None:
        if not self._channels:
            return
        painter = _ChartPainter(self, event.region())
        colors = {"r": THEME.channel_red_text, "g": THEME.channel_green_text, "b": THEME.channel_blue_text}
        for key, data in self._channels.items():
            if not data:
                continue
            _draw_crest(
                painter,
                data,
                self.width(),
                self.height(),
                QBrush(with_alpha(colors[key], 38)),
                QPen(with_alpha(colors[key], 165), 1.15),
            )


class MiniCurveWidget(QWidget):
    """The print curve on the Paper Response header, in PhotometricCurveWidget's plot domain, over a
    dotted diagonal; with R/G/B traces when the layers diverge."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._base = _NO_POINTS
        self._channels: list[np.ndarray] = []

    def set_curves(self, base: np.ndarray, channels: list[np.ndarray]) -> None:
        self._base = base
        self._channels = channels
        self.update()

    def paintEvent(self, event) -> None:
        if not len(self._base):
            return
        painter = _ChartPainter(self, event.region())
        w, h = self.width(), self.height()
        painter.setPen(QPen(with_alpha(THEME.text_hint, 50), 1.0, Qt.PenStyle.DotLine))
        painter.drawLine(QPointF(0, h - 1.0), QPointF(w, 2.5))
        x0, x1 = PhotometricCurveWidget._X_MIN, PhotometricCurveWidget._X_MAX
        y0, y1 = PhotometricCurveWidget._Y_MIN, PhotometricCurveWidget._Y_MAX
        colors = (THEME.channel_red_text, THEME.channel_green_text, THEME.channel_blue_text)
        traces = [(with_alpha(color, 135), 1.1, pts) for color, pts in zip(colors, self._channels)]
        for color, width, pts in (*traces, (with_alpha(THEME.text_primary, 155), 1.25, self._base)):
            painter.setPen(QPen(color, width))
            painter.stroke_line((pts[:, 0] - x0) / (x1 - x0) * w, h - 1.0 - (pts[:, 1] - y0) / (y1 - y0) * (h - 3.5))
