"""The proof view: the current edit and its alternatives on the canvas, all at one zoom and pan."""

from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFontMetricsF, QImage, QKeyEvent, QMouseEvent, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QApplication, QWidget

from negpy.desktop.converters import ImageConverter
from negpy.desktop.session import AppState
from negpy.desktop.view.styles.templates import bar_inks, with_alpha
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.spinner import SPIN_INTERVAL_MS, SPIN_STEP_DEG, SPINNER_RADIUS, draw_spinner
from negpy.features.exposure.models import ExposureConfig
from negpy.features.proof.logic import Slot, clamp_pan, layout, neighbor, source_window
from negpy.kernel.system.config import APP_CONFIG
from negpy.kernel.system.i18n import tr

if TYPE_CHECKING:
    from negpy.desktop.view.canvas.overlay import CanvasOverlay

_GAP_PX = float(THEME.space_md)
_LABEL_INSET_PX = 8.0
_LABEL_MIN_CELL_PX = 60.0
_DOT_PX = 10.0
_MARK_ARM_PX = 18.0
_MARK_OFFSET_PX = 3.5  # in the gap, so the marks cover no print
_HUES = {
    "R": THEME.channel_red_text,
    "G": THEME.channel_green_text,
    "B": THEME.channel_blue_text,
    "C": THEME.filter_cyan,
    "M": THEME.filter_magenta,
    "Y": THEME.filter_yellow,
}
_ARROWS = {Qt.Key.Key_Left: (-1, 0), Qt.Key.Key_Right: (1, 0), Qt.Key.Key_Up: (0, -1), Qt.Key.Key_Down: (0, 1)}


class ProofView(QWidget):
    """A child of the overlay, so it stacks over the GPU surface as the overlay does. It covers the
    canvas and takes its mouse; zoom and pan here leave the canvas's own as they were."""

    picked = pyqtSignal(int)
    kept = pyqtSignal()  # Enter
    view_changed = pyqtSignal()  # zoomed, opened or closed

    def __init__(self, state: AppState, overlay: "CanvasOverlay") -> None:
        super().__init__(overlay)
        self.state = state
        self._overlay = overlay
        self.zoom = 1.0
        self._pan = (0.0, 0.0)
        self._hover: Optional[int] = None  # the framed cell, under the pointer or moved to by the keys
        self._key_slot: Optional[Slot] = None  # its place while the keys hold it, until the pointer moves
        self._press: Optional[QPointF] = None
        self._drag: Optional[QPointF] = None
        # Per picture: the display transform it was converted under, then the image and its halves.
        self._images: Dict[ExposureConfig, Tuple[tuple, np.ndarray, List[QImage]]] = {}
        self._aspect = 0.0  # of the center, which holds the layout
        self._spin_angle = 0
        self._spin_timer = QTimer(self)
        self._spin_timer.setInterval(SPIN_INTERVAL_MS)
        self._spin_timer.timeout.connect(self._advance_spinner)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.hide()

    def sync(self) -> None:
        """Follow the proof session: open on its first picture, close with it, repaint in between."""
        proof = self.state.proof
        waiting = proof is not None and any(proof.frame(i) is None for i in range(len(proof.cells)))
        if waiting != self._spin_timer.isActive():  # a restart per printed cell would hold the arc still
            self._spin_timer.start() if waiting else self._spin_timer.stop()
        if proof is None:
            if not self.isHidden():
                if self.hasFocus():
                    self._overlay.setFocus()
                self.hide()
                self._images.clear()
                self._press = self._drag = self._hover = self._key_slot = None
                self.view_changed.emit()
            return
        center = proof.frame(0)
        if center is not None:
            self._aspect = center.shape[1] / center.shape[0]
        self._images = {exposure: entry for exposure, entry in self._images.items() if exposure in proof.frames}
        if self.isHidden():
            if not proof.up:
                return
            self._open_on(self._overlay.visible_content())
            self.setGeometry(self._overlay.rect())
            self.show()
            self.raise_()
            # The keys are single letters and arrows, which a focused number box would take as text.
            self.setFocus()
            self.view_changed.emit()
        if self._key_slot is None:
            self._sync_hover(QPointF(self.mapFromGlobal(self.cursor().pos())))
        else:
            self._hover = next((i for i, cell in enumerate(proof.cells) if cell.slot == self._key_slot), None)
        self.update()

    def _open_on(self, seen: QRectF) -> None:
        """Start on the part of the picture the canvas shows, at the canvas's zoom."""
        size = min(seen.width(), seen.height())
        self.zoom = min(max(1.0 / size, 1.0), APP_CONFIG.canvas_zoom_max) if size > 0 else 1.0
        center = seen.center()
        self._pan = clamp_pan(self.zoom, (0.5 - center.x()) * self.zoom, (0.5 - center.y()) * self.zoom)

    def _rects(self) -> List[QRectF]:
        proof = self.state.proof
        if proof is None or not self._aspect:
            return []
        area = QRectF(self.rect()).adjusted(_GAP_PX, _GAP_PX, -_GAP_PX, -_GAP_PX)
        return [QRectF(*r).translated(area.topLeft()) for r in layout(proof.cells, self._aspect, area.width(), area.height(), _GAP_PX)]

    def cell_at(self, pos: QPointF) -> Optional[int]:
        return next((i for i, rect in enumerate(self._rects()) if rect.contains(pos)), None)

    def _pickable(self, index: Optional[int]) -> bool:
        proof = self.state.proof
        if proof is None or index is None or proof.frame(index) is None:
            return False
        return index > 0 or proof.progress is not None

    def move_frame(self, dx: int, dy: int) -> None:
        """An arrow key: frame the next version on that side, from the center when none is framed."""
        proof, rects = self.state.proof, self._rects()
        if proof is None or not rects:
            return
        self._hover = neighbor([(r.x(), r.y(), r.width(), r.height()) for r in rects], self._hover or 0, dx, dy)
        self._key_slot = proof.cells[self._hover].slot
        self.update()

    def pick_framed(self) -> None:
        if self._hover is not None and self._pickable(self._hover):
            self.picked.emit(self._hover)

    def zoom_at(self, zoom: float, anchor: Optional[QPointF] = None) -> None:
        """Zoom every cell about the picture point under `anchor`, or about the cell's center."""
        zoom = min(max(zoom, 1.0), max(APP_CONFIG.canvas_zoom_max, self.zoom))
        rects = self._rects()
        if not rects:
            return
        dx = dy = 0.0
        if anchor is not None:
            rect = rects[self.cell_at(anchor) or 0]
            if rect.contains(anchor):
                dx, dy = (anchor.x() - rect.center().x()) / rect.width(), (anchor.y() - rect.center().y()) / rect.height()
        k = zoom / self.zoom
        self._pan = clamp_pan(zoom, self._pan[0] * k - dx * (k - 1.0), self._pan[1] * k - dy * (k - 1.0))
        self.zoom = zoom
        self.update()
        self.view_changed.emit()

    def fit_scale(self) -> float:
        """Device pixels per source pixel at fit."""
        rects = self._rects()
        proof = self.state.proof
        frame = proof.frame(0) if proof is not None else None
        if not rects or frame is None:
            return 1.0
        source_edge = max(self.state.original_res or (0, 0))
        reduced = min(1.0, APP_CONFIG.preview_render_size / source_edge) if source_edge else 1.0
        return rects[0].width() * self.devicePixelRatioF() / frame.shape[1] * reduced

    def _levels(self, exposure: ExposureConfig, frame: np.ndarray) -> List[QImage]:
        o = self._overlay
        key = (id(frame), o._display_cs, o._monitor_icc_bytes, o._proof)
        held = self._images.get(exposure)
        if held is None or held[0] != key:
            held = (key, frame, [ImageConverter.to_qimage(frame, o._display_cs, o._monitor_icc_bytes, o._proof)])
            self._images[exposure] = held
        return held[2]

    def _draw_picture(self, painter: QPainter, rect: QRectF, levels: List[QImage]) -> None:
        x, y, w, h = source_window(self.zoom, *self._pan)
        needed = rect.width() * self.devicePixelRatioF() / w
        # Bilinear reduction by more than two drops samples and shimmers, so a small cell draws from a half.
        level = 0
        while levels[level].width() >= 2 * needed and levels[level].width() > 1:
            level += 1
            if level == len(levels):
                last = levels[-1]
                levels.append(
                    last.scaled(
                        max(1, last.width() // 2),
                        max(1, last.height() // 2),
                        Qt.AspectRatioMode.IgnoreAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )
        image = levels[level]
        painter.drawImage(rect, image, QRectF(x * image.width(), y * image.height(), w * image.width(), h * image.height()))

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), self._background())
        proof = self.state.proof
        rects = self._rects()
        if proof is None or not rects:
            return
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        for i, (cell, rect) in enumerate(zip(proof.cells, rects)):
            frame = proof.frame(i)
            if frame is not None:
                self._draw_picture(painter, rect, self._levels(cell.exposure, frame))
            else:
                self._draw_waiting(painter, rect)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        self._draw_marks(painter, rects[0])
        # The keys can stop on a version that still prints; the pointer frames only what a click picks.
        if self._hover is not None and (self._pickable(self._hover) or (self._key_slot is not None and self._hover > 0)):
            for color, width in ((with_alpha(THEME.mark_shadow, 140), 3.5), (with_alpha(THEME.mark_photo, 235), 1.5)):
                painter.setPen(QPen(color, width))
                painter.drawRect(rects[self._hover])
        if rects[0].width() >= _LABEL_MIN_CELL_PX:
            self._draw_labels(painter, rects)

    def _draw_marks(self, painter: QPainter, rect: QRectF) -> None:
        """Four corner marks around the center. They are neutral: a colored edge shifts how the eye reads a print's color."""
        box = rect.adjusted(-_MARK_OFFSET_PX, -_MARK_OFFSET_PX, _MARK_OFFSET_PX, _MARK_OFFSET_PX)
        arm = min(_MARK_ARM_PX, box.width() / 4, box.height() / 4)
        path = QPainterPath()
        for corner, dx, dy in ((box.topLeft(), 1, 1), (box.topRight(), -1, 1), (box.bottomRight(), -1, -1), (box.bottomLeft(), 1, -1)):
            path.moveTo(corner + QPointF(dx * arm, 0))
            path.lineTo(corner)
            path.lineTo(corner + QPointF(0, dy * arm))
        for color, width in ((with_alpha(THEME.mark_shadow, 190), 4.0), (QColor(THEME.mark_photo), 2.0)):
            painter.setPen(QPen(color, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.SquareCap, Qt.PenJoinStyle.MiterJoin))
            painter.drawPath(path)

    def _draw_waiting(self, painter: QPainter, rect: QRectF) -> None:
        """A plain tile: any picture here would read as the version its label names."""
        inks = bar_inks(self._background().name())
        painter.fillRect(rect, QColor(inks.track))
        text, line = tr("Printing…"), painter.fontMetrics().height()
        if painter.fontMetrics().horizontalAdvance(text) > rect.width() or 4 * SPINNER_RADIUS + line > rect.height():
            return
        middle = rect.center() - QPointF(0, line)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        draw_spinner(painter, middle, self._spin_angle, QColor(inks.dim))
        painter.setPen(QColor(inks.ink))
        below = QRectF(rect.x(), middle.y() + SPINNER_RADIUS + THEME.space_md, rect.width(), line)
        painter.drawText(below, Qt.AlignmentFlag.AlignCenter, text)

    def _advance_spinner(self) -> None:
        self._spin_angle = (self._spin_angle + SPIN_STEP_DEG) % 360
        proof = self.state.proof
        for i, rect in enumerate(self._rects()):
            if proof is not None and proof.frame(i) is None:
                self.update(rect.toAlignedRect())

    def _background(self) -> QColor:
        return getattr(self._overlay.parent(), "_bg_color", QColor(THEME.canvas_bg_black))

    def _draw_labels(self, painter: QPainter, rects: List[QRectF]) -> None:
        proof = self.state.proof
        if proof is None:
            return
        font = painter.font()
        font.setBold(True)
        font.setPixelSize(THEME.font_size_base)
        painter.setFont(font)
        metrics = QFontMetricsF(font)
        outline = QPen(with_alpha(THEME.mark_shadow, 190), 3.0)
        outline.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        for cell, rect in zip(proof.cells, rects):
            box = rect.adjusted(_LABEL_INSET_PX, _LABEL_INSET_PX, -_LABEL_INSET_PX, -_LABEL_INSET_PX)
            if cell.hue:
                dot = QRectF(box.x(), box.y() + (metrics.height() - _DOT_PX) / 2, _DOT_PX, _DOT_PX)
                painter.setPen(QPen(with_alpha(THEME.mark_shadow, 190), 1.5))
                painter.setBrush(QColor(_HUES[cell.hue]))
                painter.drawEllipse(dot)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                box.setLeft(dot.right() + _DOT_PX / 2)
            text = metrics.elidedText(cell.label, Qt.TextElideMode.ElideRight, box.width())
            path = QPainterPath()
            # The strokes of a variable font overlap, and the default rule cuts the overlaps out.
            path.setFillRule(Qt.FillRule.WindingFill)
            path.addText(box.x(), box.y() + metrics.ascent(), font, text)
            # A full outline, because the print's own border can be as white as the text.
            painter.strokePath(path, outline)
            painter.fillPath(path, QColor(THEME.mark_photo))

    def _sync_hover(self, pos: QPointF) -> None:
        hover = self.cell_at(pos) if self._drag is None else None
        if hover != self._hover:
            self._hover = hover
            self.update()
        if self._drag is not None:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        else:
            self.setCursor(Qt.CursorShape.PointingHandCursor if self._pickable(hover) else Qt.CursorShape.ArrowCursor)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._press = event.position()
        elif event.button() == Qt.MouseButton.MiddleButton:
            self._drag = event.position()
            self._sync_hover(event.position())
        event.accept()

    # The second press of a quick pair is a press like any other: rounds are clicked through fast.
    mouseDoubleClickEvent = mousePressEvent

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        self._key_slot = None
        if self._press is not None and self._drag is None:
            if (pos - self._press).manhattanLength() >= QApplication.startDragDistance():
                self._drag = self._press
        if self._drag is not None:
            rects = self._rects()
            if rects:
                moved = pos - self._drag
                self._pan = clamp_pan(self.zoom, self._pan[0] + moved.x() / rects[0].width(), self._pan[1] + moved.y() / rects[0].height())
                self.update()
            self._drag = pos
        self._sync_hover(pos)
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        pressed, dragged = self._press, self._drag is not None
        self._press = self._drag = None
        if event.button() == Qt.MouseButton.LeftButton and pressed is not None and not dragged:
            index = self.cell_at(event.position())
            if index is not None and index == self.cell_at(pressed) and self._pickable(index):
                self.picked.emit(index)
        self._sync_hover(event.position())
        event.accept()

    def contextMenuEvent(self, event) -> None:
        event.accept()

    def leaveEvent(self, event) -> None:
        self._hover = self._key_slot = None
        self.update()
        super().leaveEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.kept.emit()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Space:
            self.pick_framed()
            event.accept()
            return
        arrow = _ARROWS.get(event.key())
        if arrow is None:
            super().keyPressEvent(event)
            return
        self.move_frame(*arrow)
        event.accept()
