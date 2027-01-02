"""The proof view: the current edit and its alternatives on the canvas, all at one zoom and pan."""

from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

from PyQt6.QtCore import QPointF, QRect, QRectF, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QFontMetricsF, QImage, QKeyEvent, QMouseEvent, QPainter, QPainterPath, QPaintEvent, QPen
from PyQt6.QtWidgets import QApplication, QWidget

from negpy.desktop.proof_session import ProofSession
from negpy.desktop.session import AppState
from negpy.desktop.view.styles.templates import bar_inks, ink_on, with_alpha
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.spinner import SPIN_INTERVAL_MS, SPIN_STEP_DEG, SPINNER_RADIUS, draw_spinner
from negpy.features.exposure.models import ExposureConfig
from negpy.features.exposure.shown_units import shown_change, shown_text
from negpy.features.proof.logic import ProofCell, ProofKind, Slot, clamp_pan, layout, neighbor, source_window
from negpy.kernel.system.config import APP_CONFIG
from negpy.kernel.system.i18n import tr

if TYPE_CHECKING:
    from negpy.desktop.view.canvas.overlay import CanvasOverlay

_GAP_PX = float(THEME.space_md)
_WORDS_MIN_CELL_PX = 60.0
_CAPTION_PX = 24.0
_WORDS_OFFSET_PX = 6.0  # clear of the center marks
_SIDE_OFFSET_PX = 14.0
_DOT_PX = 10.0
_MARK_ARM_PX = 18.0
_MARK_OFFSET_PX = 3.5  # in the gap, so the marks cover no print
_FRAME_PX = 4  # what the frame around a cell reaches past it
_HUES = {
    "R": THEME.channel_red_text,
    "G": THEME.channel_green_text,
    "B": THEME.channel_blue_text,
    "C": THEME.filter_cyan,
    "M": THEME.filter_magenta,
    "Y": THEME.filter_yellow,
}
_Headings = List[Tuple[int, str, str]]  # (a cell of the column or row, name, value)
_ARROWS = {Qt.Key.Key_Left: (-1, 0), Qt.Key.Key_Right: (1, 0), Qt.Key.Key_Up: (0, -1), Qt.Key.Key_Down: (0, 1)}


class ProofView(QWidget):
    """A child of the overlay, so it stacks over the GPU surface as the overlay does. It covers the
    canvas and takes its mouse; zoom and pan here leave the canvas's own as they were."""

    picked = pyqtSignal(int)
    kept = pyqtSignal()  # Enter, or a double-click on a paper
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
        self._twice = False  # the press is the second of a double-click
        self._drag: Optional[QPointF] = None
        # The round on screen, and which of its pictures the last repaint had.
        self._drawn_cells: List[ProofCell] = []
        self._drawn: Dict[ExposureConfig, List[QImage]] = {}
        # The center's size as it first came. It holds the layout: a sharper print is rounded to another shape.
        self._size = QSize()
        self._columns: _Headings = []
        self._rows: _Headings = []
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
                self._drawn_cells, self._drawn = [], {}
                self._press = self._drag = self._hover = self._key_slot = None
                self.view_changed.emit()
            return
        center = proof.frame(0)
        if center is not None and (self._size.isEmpty() or proof.cells[0].exposure not in proof.sharp):
            self._size = center[0].size()
        words, hover = (self._columns, self._rows), self._hover
        self._columns, self._rows = self._headings()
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
        self._repaint_new(proof, words != (self._columns, self._rows) or hover != self._hover)

    def _repaint_new(self, proof: ProofSession, moved: bool) -> None:
        """Repaint the cells whose picture has just come; all of them when anything else changed. A new round and
        a new center move the layout."""
        frames = proof.frames
        new = [i for i, x in enumerate(c.exposure for c in proof.cells) if x in frames and frames[x] is not self._drawn.get(x)]
        rects = self._rects()
        if moved or not rects or proof.cells is not self._drawn_cells or 0 in new:
            self.update()
        else:
            for i in new:
                self.update(self._reach(rects[i]))
        self._drawn_cells, self._drawn = proof.cells, dict(proof.frames)

    @staticmethod
    def _reach(rect: QRectF) -> QRect:
        """A cell with the frame around it, in whole pixels."""
        return rect.toAlignedRect().adjusted(-_FRAME_PX, -_FRAME_PX, _FRAME_PX, _FRAME_PX)

    def _open_on(self, seen: QRectF) -> None:
        """Start on the part of the picture the canvas shows, at the canvas's zoom."""
        size = min(seen.width(), seen.height())
        self.zoom = min(max(1.0 / size, 1.0), APP_CONFIG.canvas_zoom_max) if size > 0 else 1.0
        center = seen.center()
        self._pan = clamp_pan(self.zoom, (0.5 - center.x()) * self.zoom, (0.5 - center.y()) * self.zoom)

    def _headings(self) -> Tuple[_Headings, _Headings]:
        """The columns and the rows. Test Strip gives the middle ones the control and its value now;
        Paper Test Strip names each group at its first row."""
        proof = self.state.proof
        if proof is None:
            return [], []
        if proof.kind is not ProofKind.TONE:
            return [], [(i, cell.group, "") for i, cell in enumerate(proof.cells) if cell.group and not cell.slot[0]]
        shown, center = self._overlay.shown_exposure(), proof.cells[0].exposure
        columns = [(0, tr("ISO-R Grade"), shown_text("grade", shown.grade, ".0f"))]
        rows = [(0, tr("Print Density"), shown_text("density", shown.density, ".2f"))]
        for i, cell in enumerate(proof.cells):
            col, row = cell.slot
            if col and not row:
                columns.append(
                    (
                        i,
                        tr("Softer") if col < 0 else tr("Harder"),
                        f"{shown_change('grade', round(cell.exposure.grade - center.grade, 2)):+g}",
                    )
                )
            elif row and not col:
                rows.append(
                    (
                        i,
                        tr("Lighter") if row < 0 else tr("Darker"),
                        f"{shown_change('density', round(cell.exposure.density - center.density, 2)):+g}",
                    )
                )
        return columns, rows

    def _fonts(self) -> Tuple[QFont, QFont]:
        plain = QFont(self.font())
        plain.setPixelSize(THEME.font_size_base)
        bold = QFont(plain)
        bold.setBold(True)
        return plain, bold

    def _place(self) -> Tuple[List[QRectF], int]:
        """The pictures, and the lines of a column heading: two where one is too wide for its column,
        none where the pictures are too small for any words."""
        proof = self.state.proof
        if proof is None or self._size.isEmpty():
            return [], 0
        area = QRectF(self.rect()).adjusted(_GAP_PX, _GAP_PX, -_GAP_PX, -_GAP_PX)
        plain, bold = (QFontMetricsF(font) for font in self._fonts())
        named = any(cell.label for cell in proof.cells)
        in_one_line = max(
            (bold.horizontalAdvance(f"{name} ") + plain.horizontalAdvance(value) for _, name, value in self._columns), default=0
        )
        for lines in (1, 2, 0):
            head = lines * bold.height() + 2 * _WORDS_OFFSET_PX if lines and self._columns else 0.0
            side = 0.0
            if lines and self._rows:
                side = _SIDE_OFFSET_PX + max(max(bold.horizontalAdvance(n), plain.horizontalAdvance(v)) for _, n, v in self._rows)
            caption = _CAPTION_PX if lines and named else 0.0
            placed = layout(
                proof.cells, self._size.width() / self._size.height(), area.width() - side, area.height() - head, _GAP_PX, caption
            )
            width = placed[0][2] if placed else 0.0
            if not lines or (width >= _WORDS_MIN_CELL_PX and (lines == 2 or in_one_line <= width)):
                break
        # The headings lie in the free space at the left where there is some, so the pictures stay centered.
        left = side - min(side / 2, min((x for x, *_ in placed), default=0.0))
        return [QRectF(*r).translated(area.x() + left, area.y() + head) for r in placed], lines

    def _rects(self) -> List[QRectF]:
        return self._place()[0]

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
        if not rects:
            return 1.0
        source_edge = max(self.state.original_res or (0, 0))
        reduced = min(1.0, APP_CONFIG.preview_render_size / source_edge) if source_edge else 1.0
        return rects[0].width() * self.devicePixelRatioF() / self._size.width() * reduced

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

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.fillRect(event.rect(), self._background())
        proof = self.state.proof
        rects, lines = self._place()
        if proof is None or not rects:
            return
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        for i, rect in enumerate(rects):
            if not event.region().intersects(self._reach(rect)):
                continue
            frame = proof.frame(i)
            if frame is not None:
                self._draw_picture(painter, rect, frame)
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
        if lines:
            self._draw_headings(painter, rects, lines)
            self._draw_captions(painter, rects)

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
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)  # the edges of the next cells stay as they are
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

    @staticmethod
    def _draw_line(painter: QPainter, x: float, y: float, align: float, *words: Tuple[str, QFont]) -> None:
        """One line of words with its left edge (align 0), middle (0.5) or right edge (1) at x."""
        widths = [QFontMetricsF(font).horizontalAdvance(text) for text, font in words]
        x -= sum(widths) * align
        for (text, font), width in zip(words, widths):
            painter.setFont(font)
            painter.drawText(QPointF(x, y + QFontMetricsF(font).ascent()), text)
            x += width

    def _draw_headings(self, painter: QPainter, rects: List[QRectF], lines: int) -> None:
        plain, bold = self._fonts()
        metrics = QFontMetricsF(bold)
        painter.setPen(QColor(ink_on(THEME.text_primary, self._background().name())))
        top = min(r.y() for r in rects) - _WORDS_OFFSET_PX - lines * metrics.height()
        for i, name, value in self._columns:
            x = rects[i].center().x()
            if lines == 1:
                self._draw_line(painter, x, top, 0.5, (f"{name} ", bold), (value, plain))
            else:
                name = metrics.elidedText(name, Qt.TextElideMode.ElideRight, rects[i].width() + _GAP_PX)
                self._draw_line(painter, x, top, 0.5, (name, bold))
                self._draw_line(painter, x, top + metrics.height(), 0.5, (value, plain))
        right = min(r.x() for r in rects) - _SIDE_OFFSET_PX
        for i, name, value in self._rows:
            y = rects[i].center().y() - metrics.height() * (1 if value else 0.5)
            self._draw_line(painter, right, y, 1, (name, bold))
            self._draw_line(painter, right, y + metrics.height(), 1, (value, plain))

    def _draw_captions(self, painter: QPainter, rects: List[QRectF]) -> None:
        proof = self.state.proof
        if proof is None:
            return
        plain, bold = self._fonts()
        ink = QColor(ink_on(THEME.text_primary, self._background().name()))
        for i, (cell, rect) in enumerate(zip(proof.cells, rects)):
            font = plain if i else bold
            metrics = QFontMetricsF(font)
            dot = _DOT_PX * 1.5 if cell.hue else 0.0
            text = metrics.elidedText(cell.label, Qt.TextElideMode.ElideRight, rect.width() - dot)
            x, y = rect.center().x() + dot / 2, rect.bottom() + _WORDS_OFFSET_PX
            if cell.hue:
                left = x - metrics.horizontalAdvance(text) / 2 - dot
                painter.setPen(QPen(with_alpha(THEME.mark_shadow, 190), 1.5))
                painter.setBrush(QColor(_HUES[cell.hue]))
                painter.drawEllipse(QRectF(left, y + (metrics.height() - _DOT_PX) / 2, _DOT_PX, _DOT_PX))
                painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(ink)
            self._draw_line(painter, x, y, 0.5, (text, font))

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
            self._twice = event.type() == QMouseEvent.Type.MouseButtonDblClick
        elif event.button() == Qt.MouseButton.MiddleButton:
            self._drag = event.position()
            self._sync_hover(event.position())
        event.accept()

    # In the other proofs the second press of a quick pair is a press like any other: rounds are clicked through fast.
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
            if index is not None and index == self.cell_at(pressed):
                if self._pickable(index):
                    self.picked.emit(index)
                elif self._twice and index == 0 and self.state.proof.kind is ProofKind.PAPER:
                    self.kept.emit()  # the first click made this paper the center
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
