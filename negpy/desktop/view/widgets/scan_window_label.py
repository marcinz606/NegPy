"""QLabel showing a scan preview with one draggable/resizable window rect (0..1, crop convention).

Rect math lives in ``scan_window_geometry``; scaffolding mirrors ``sidebar/roi_image.py``.
"""

from typing import Optional

from PyQt6.QtCore import QPoint, QRect, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFocusEvent, QKeyEvent, QMouseEvent, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import QApplication, QLabel, QSizePolicy

from negpy.desktop.view.styles.templates import with_alpha, wrap_tooltip
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.scan_window_geometry import (
    MIN_SIZE,
    Rect,
    hit_corner,
    normalize_rect,
    resize_corner,
)
from negpy.features.geometry.logic import translate_normalized_rect
from negpy.kernel.system.i18n import tr

_HANDLE_TOL = 0.03  # corner grab radius, fraction of frame
_HANDLE_PX = 5  # drawn handle half-size, widget px
_KEY_STEP = 0.01  # one arrow key press, fraction of frame
_ARROWS = {Qt.Key.Key_Left: (-1, 0), Qt.Key.Key_Right: (1, 0), Qt.Key.Key_Up: (0, -1), Qt.Key.Key_Down: (0, 1)}
_DIMMED_OPACITY = 0.3


class ScanWindowLabel(QLabel):
    """Preview frame with one draggable/resizable scan-window rectangle. Not editable, it shows
    the rectangle and leaves the mouse to its parent."""

    windowChanged = pyqtSignal(object)  # (x1, y1, x2, y2) in 0..1, or None

    def __init__(self, parent=None, *, editable: bool = True) -> None:
        super().__init__(parent)
        self._editable = editable
        self.setMinimumHeight(220)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if editable:
            self.setCursor(Qt.CursorShape.CrossCursor)
            self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            self.setAccessibleName(tr("Crop"))
            self.setToolTip(
                wrap_tooltip(
                    tr("Crop: drag to set it, move it with the arrow keys, resize it with Shift and the arrow keys, remove it with Delete.")
                )
            )
        else:
            self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._pixmap: Optional[QPixmap] = None
        self._coverage: Optional[tuple[float, float]] = None
        self._rect: Optional[Rect] = None
        self._mode: Optional[str] = None  # "draw" | "move" | "resize"
        self._active_corner: Optional[int] = None
        self._press_frac: Optional[tuple[float, float]] = None
        self._press_pos = QPoint()
        self._rect_at_press: Optional[Rect] = None
        self._dimmed = False
        self._tab_focus = False
        self._offset_indicators: list[tuple[float, str]] = []  # (frac 0..1, "left" | "right")

    # ── public API ────────────────────────────────────────────────────

    def set_frame(self, pixmap: QPixmap, coverage: Optional[tuple[float, float]] = None) -> None:
        """Show a preview. `coverage` is the (start, end) span this pixmap occupies along
        x, in fractions of the frame the widget represents — the *next scan's* raster, so
        fractions read off this widget (crop rects, offset lines) are exactly the window
        fractions the backend applies. `start` may be negative: a raster previewed at a
        lower offset than the slider now reads slides left and clips off the edge."""
        self._pixmap = pixmap
        self._coverage = coverage
        self.update()

    def set_coverage(self, coverage: Optional[tuple[float, float]]) -> None:
        """Re-place the kept pixmap (offset slider moved); no new scan needed."""
        self._coverage = coverage
        self.update()

    def set_window(self, rect: Optional[Rect]) -> None:
        self._rect = tuple(rect) if rect is not None else None  # type: ignore[assignment]
        self.update()

    def scan_rect(self) -> Optional[Rect]:
        """A method named ``window`` hides ``QWidget.window()``, which app-wide event filters call."""
        return self._rect

    def set_offset_indicators(self, indicators: list[tuple[float, str]]) -> None:
        """Live cut lines, each (frac 0..1, edge "left"/"right"): a shaded band
        grows from that edge to a dashed line at frac."""
        self._offset_indicators = [(max(0.0, min(1.0, frac)), edge) for frac, edge in indicators]
        self.update()

    def set_dimmed(self, dimmed: bool) -> None:
        """Darken the picture of a frame that is not in the scan."""
        self._dimmed = dimmed
        self.update()

    def show_same_as(self, other: "ScanWindowLabel") -> None:
        """Show another label's picture and marks. A crop under the pointer stays in hand."""
        self._pixmap, self._coverage = other._pixmap, other._coverage
        self._offset_indicators = list(other._offset_indicators)
        if self._mode is None:
            self._rect = other._rect
        self.update()

    def clear_window(self) -> None:
        self._rect = None
        self.update()
        self.windowChanged.emit(None)

    def has_frame(self) -> bool:
        return self._pixmap is not None and not self._pixmap.isNull()

    # ── geometry ──────────────────────────────────────────────────────

    def _display(self) -> Optional[QRect]:
        """Widget-px rect the full frame is drawn into (letterboxed & centred)."""
        if self._pixmap is None or self._pixmap.isNull():
            return None
        pw, ph = self._pixmap.width(), self._pixmap.height()
        if pw <= 0 or ph <= 0:
            return None
        span = self._coverage_span()
        pw = pw / span  # the frame is wider than the raster when the scan started past 0
        scale = min(self.width() / pw, self.height() / ph)
        dw, dh = int(pw * scale), int(ph * scale)
        return QRect((self.width() - dw) // 2, (self.height() - dh) // 2, dw, dh)

    def _coverage_span(self) -> float:
        if self._coverage is None:
            return 1.0
        start, end = self._coverage
        return max(1e-3, end - start)

    def _content_rect(self, draw_rect: QRect) -> QRect:
        """Sub-rect the pixmap occupies; may overflow draw_rect (painting clips)."""
        if self._coverage is None:
            return draw_rect
        x = draw_rect.left() + int(self._coverage[0] * draw_rect.width())
        return QRect(x, draw_rect.top(), max(1, int(self._coverage_span() * draw_rect.width())), draw_rect.height())

    @staticmethod
    def _to_fraction(p: QPoint, draw_rect: QRect) -> tuple[float, float]:
        fx = min(1.0, max(0.0, (p.x() - draw_rect.x()) / max(1, draw_rect.width())))
        fy = min(1.0, max(0.0, (p.y() - draw_rect.y()) / max(1, draw_rect.height())))
        return fx, fy

    @staticmethod
    def _rect_in_widget(rect: Rect, draw_rect: QRect) -> QRect:
        x1, y1, x2, y2 = rect
        ax = draw_rect.x() + int(x1 * draw_rect.width())
        ay = draw_rect.y() + int(y1 * draw_rect.height())
        bx = draw_rect.x() + int(x2 * draw_rect.width())
        by = draw_rect.y() + int(y2 * draw_rect.height())
        return QRect(QPoint(ax, ay), QPoint(bx, by)).normalized()

    # ── mouse ─────────────────────────────────────────────────────────

    def mousePressEvent(self, ev: QMouseEvent) -> None:
        draw_rect = self._display()
        if draw_rect is None:
            return
        fx, fy = self._to_fraction(ev.pos(), draw_rect)
        self._press_frac = (fx, fy)
        self._press_pos = ev.pos()
        self._rect_at_press = self._rect
        if self._rect is not None:
            corner = hit_corner(self._rect, fx, fy, _HANDLE_TOL)
            if corner is not None:
                self._mode, self._active_corner = "resize", corner
                return
            x1, y1, x2, y2 = self._rect
            if x1 <= fx <= x2 and y1 <= fy <= y2:
                self._mode = "move"
                return
        self._mode = "press"  # a new crop starts once the press moves, so a click changes nothing

    def mouseMoveEvent(self, ev: QMouseEvent) -> None:
        draw_rect = self._display()
        if draw_rect is None or self._mode is None or self._press_frac is None:
            return
        if self._mode == "press":
            if (ev.pos() - self._press_pos).manhattanLength() < QApplication.startDragDistance():
                return
            self._mode = "draw"
        fx, fy = self._to_fraction(ev.pos(), draw_rect)
        if self._mode == "draw":
            px, py = self._press_frac
            self._rect = (px, py, fx, fy)
        elif self._mode == "resize" and self._rect is not None and self._active_corner is not None:
            self._rect = resize_corner(self._rect, self._active_corner, fx, fy)
        elif self._mode == "move" and self._rect_at_press is not None:
            self._rect = translate_normalized_rect(self._rect_at_press, fx - self._press_frac[0], fy - self._press_frac[1])
        self.update()

    def mouseReleaseEvent(self, _ev: QMouseEvent) -> None:
        if self._mode is None:
            return
        if self._rect is not None:
            self._rect = normalize_rect(self._rect)
        changed = self._rect != self._rect_at_press
        self._mode = None
        self._active_corner = None
        self._press_frac = None
        self._rect_at_press = None
        self.update()
        if changed:
            self.windowChanged.emit(self._rect)

    # ── keyboard ──────────────────────────────────────────────────────

    def keyPressEvent(self, ev: QKeyEvent) -> None:
        """Arrow keys move the crop, Shift resizes it from its bottom-right corner, Delete removes it. With no
        crop, Shift starts from the whole frame."""
        if not self._editable or not self.has_frame():
            super().keyPressEvent(ev)
            return
        if ev.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and self._rect is not None:
            self.clear_window()
            return
        arrow = _ARROWS.get(ev.key())
        if arrow is None:
            super().keyPressEvent(ev)
            return
        dx, dy = arrow[0] * _KEY_STEP, arrow[1] * _KEY_STEP
        before = self._rect or (0.0, 0.0, 1.0, 1.0)
        if ev.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            x1, y1, x2, y2 = before
            after = (x1, y1, min(1.0, max(x1 + MIN_SIZE, x2 + dx)), min(1.0, max(y1 + MIN_SIZE, y2 + dy)))
        else:
            after = translate_normalized_rect(before, dx, dy)
        if after != before:
            self._rect = after
            self.update()
            self.windowChanged.emit(after)

    def focusInEvent(self, ev: QFocusEvent) -> None:
        if ev.reason() != Qt.FocusReason.ActiveWindowFocusReason:
            self._tab_focus = ev.reason() in (Qt.FocusReason.TabFocusReason, Qt.FocusReason.BacktabFocusReason)
        super().focusInEvent(ev)
        self.update()

    def focusOutEvent(self, ev: QFocusEvent) -> None:
        super().focusOutEvent(ev)
        self.update()

    # ── paint ─────────────────────────────────────────────────────────

    def paintEvent(self, _ev) -> None:
        painter = QPainter(self)
        draw_rect = self._display()
        if draw_rect is not None and self._pixmap is not None:
            content = self._content_rect(draw_rect)
            if content != draw_rect or self._dimmed:
                painter.fillRect(draw_rect, QColor(THEME.bg_dark))
            painter.save()
            painter.setClipRect(draw_rect)
            # Previews are shown larger than their pixels: interpolate, or pixel noise reads as blocks.
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            painter.setOpacity(_DIMMED_OPACITY if self._dimmed else 1.0)
            painter.drawPixmap(content, self._pixmap)
            painter.restore()
            if self._rect is not None:
                wr = self._rect_in_widget(self._rect, draw_rect)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                for pen in (QPen(with_alpha(THEME.mark_shadow, 160), 4), QPen(QColor(THEME.mark_photo), 2)):
                    painter.setPen(pen)
                    painter.drawRect(wr)
                painter.setBrush(QColor(THEME.mark_photo))
                painter.setPen(QPen(with_alpha(THEME.mark_shadow, 170), 1.5))
                for corner in (wr.topLeft(), wr.topRight(), wr.bottomRight(), wr.bottomLeft()) if self._editable else ():
                    painter.drawRect(QRect(corner.x() - _HANDLE_PX, corner.y() - _HANDLE_PX, 2 * _HANDLE_PX, 2 * _HANDLE_PX))
            for frac, edge in self._offset_indicators:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(with_alpha(THEME.mark_shadow, 110))
                pen = QPen(QColor(THEME.warn_amber), 2)
                pen.setStyle(Qt.PenStyle.DashLine)
                # Keep the line at least 1 px inside the frame: an edge-pinned indicator must stay visible.
                if edge == "left":
                    x = min(draw_rect.right() - 1, max(draw_rect.left() + 1, draw_rect.left() + int(frac * draw_rect.width())))
                    painter.drawRect(QRect(draw_rect.left(), draw_rect.top(), max(0, x - draw_rect.left()), draw_rect.height()))
                else:
                    x = min(draw_rect.right() - 1, max(draw_rect.left() + 1, draw_rect.right() - int(frac * draw_rect.width())))
                    painter.drawRect(QRect(x, draw_rect.top(), max(0, draw_rect.right() - x), draw_rect.height()))
                painter.setPen(pen)
                painter.drawLine(x, draw_rect.top(), x, draw_rect.bottom())
            # Drawn last, so the offset band and a crop cannot hide the frame boundary.
            painter.setPen(QPen(QColor(THEME.mark_photo), 1))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setOpacity(_DIMMED_OPACITY if self._dimmed else 1.0)
            painter.drawRect(draw_rect.adjusted(0, 0, -1, -1))
            painter.setOpacity(1.0)
        else:
            painter.fillRect(self.rect(), QColor(THEME.bg_dark if self._editable else THEME.bg_card))
        if self.hasFocus() and self._tab_focus:
            painter.setPen(QPen(QColor(THEME.border_focus), 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(self.rect().adjusted(1, 1, -1, -1))
        painter.end()
