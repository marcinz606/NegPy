"""The proof view: the current edit and its alternatives on the canvas, all at one zoom and pan."""

from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Set, Tuple

from PyQt6.QtCore import QElapsedTimer, QPointF, QRect, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QWheelEvent,
)
from PyQt6.QtWidgets import QApplication, QScrollBar, QWidget

from negpy.desktop.proof_session import ProofSession
from negpy.desktop.session import AppState
from negpy.desktop.view.canvas.proof_motion import Carry, Spring, between, edge_speed
from negpy.desktop.view.styles.templates import bar_inks, ink_on, with_alpha
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.spinner import SPIN_INTERVAL_MS, SPIN_STEP_DEG, SPINNER_RADIUS, draw_spinner
from negpy.features.exposure.models import ExposureConfig
from negpy.features.exposure.shown_units import shown_change, shown_text
from negpy.features.proof.logic import (
    ProofCell,
    ProofKind,
    Slot,
    clamp_pan,
    in_order,
    layout,
    neighbor,
    paper_order,
    paper_pages,
    put_at,
    source_window,
)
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
_MARKS_PX = 6  # and what the center marks reach
_BAR_PX = 10  # the scroll bar
_GLIDE_MS = 200.0
_CARRY_OPACITY = 0.85
_FIT_ZOOM = 1.01  # up to here a drag has nothing to pan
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


class _Bar(QScrollBar):
    def wheelEvent(self, event) -> None:
        event.ignore()  # the page takes it, as it does beside the bar


class ProofView(QWidget):
    """A child of the overlay, so it stacks over the GPU surface as the overlay does. It covers the
    canvas and takes its mouse; zoom and pan here leave the canvas's own as they were."""

    picked = pyqtSignal(int)
    reordered = pyqtSignal(list)  # the papers in their new order
    kept = pyqtSignal()  # Enter, or a double-click on a paper
    view_changed = pyqtSignal()  # zoomed, opened or closed
    sizes_changed = pyqtSignal(bool, bool)  # whether the pictures of a page can get smaller, and larger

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
        self._pressed: Optional[int] = None  # the cell under the press; a page can scroll before the release
        self._grip: Optional[Carry] = None  # the print a drag from the press takes along
        self._pans = False  # whether a drag from the press moves the photo
        self._drag: Optional[QPointF] = None
        # The round on screen, and which of its pictures the last repaint had.
        self._drawn_cells: List[ProofCell] = []
        self._drawn: Set[ExposureConfig] = set()
        self._aspect = 0.0  # of the center, which holds the layout
        self._columns: _Headings = []
        self._rows: _Headings = []
        self._edge = 0.0  # the long edge of the pictures the user made larger; 0 for the page that fits
        self._size_about: Optional[str] = None  # the paper the last page size kept in place, until any other input
        self._carry: Optional[Carry] = None
        # Where the prints of a new arrangement come from, on the page, and the one that was let go.
        self._from: Dict[str, QRectF] = {}
        self._landing: Optional[str] = None
        self._glided = 0.0
        self._faded = _GLIDE_MS  # how far the group names are, which come back with the groups
        self._spring = Spring()
        self._part_px = 0.0  # what the page has still to scroll, less than a pixel
        self._clock = QElapsedTimer()
        self._frames = QTimer(self)
        self._frames.setTimerType(Qt.TimerType.PreciseTimer)
        self._frames.timeout.connect(self._on_frame)
        self._bar = _Bar(Qt.Orientation.Vertical, self)
        self._bar.setSingleStep(20)
        self._bar.setCursor(Qt.CursorShape.ArrowCursor)
        self._part_step = 0.0  # what Ctrl and the wheel have turned toward the next size
        self._bar.hide()
        self._bar.valueChanged.connect(self._on_scrolled)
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
                self._drawn_cells, self._drawn = [], set()
                self._press = self._drag = self._hover = self._key_slot = None
                self._carry = self._size_about = None
                self._stop_moving()
                self.view_changed.emit()
            return
        # Another order of the same papers glides into place; the one that was let go comes from the pointer.
        was, landing = self._shown_by_paper(self._drawn_cells) if self._is_new_order(proof) else {}, self._carry
        if proof.cells is not self._drawn_cells:
            self._carry = self._grip = self._size_about = None  # they belong to the round before
        center = proof.frame(0)
        if center is not None:
            self._aspect = center[0].width() / center[0].height()
        words, hover = (self._columns, self._rows), self._hover
        self._columns, self._rows = self._headings()
        if self.isHidden():
            if not proof.up:
                return
            self._open_on(self._overlay.visible_content())
            self.setGeometry(self._overlay.rect())
            self._fit_bar()
            self._reveal(0, glide=False)
            self.show()
            self.raise_()
            # The keys are single letters and arrows, which a focused number box would take as text.
            self.setFocus()
            self.view_changed.emit()
        self._fit_bar()
        if was:
            self._glide_from(was, landing.paper if landing else None, fade=not words[1])
        self._sync_hover_here()
        if self._key_slot is not None:
            if was and hover is not None:
                framed = self._drawn_cells[hover].exposure.paper_profile
                self._key_slot = next(cell.slot for cell in proof.cells if cell.exposure.paper_profile == framed)
            self._hover = next((i for i, cell in enumerate(proof.cells) if cell.slot == self._key_slot), None)
            if was and self._hover is not None:
                self._reveal(self._hover)
        self._repaint_new(proof, words != (self._columns, self._rows) or hover != self._hover)

    def _is_new_order(self, proof: ProofSession) -> bool:
        if proof.kind is not ProofKind.PAPER or proof.cells is self._drawn_cells:
            return False
        was, now = ({c.exposure.paper_profile: (c.slot, c.group) for c in cells} for cells in (self._drawn_cells, proof.cells))
        return was.keys() == now.keys() and (was != now or self._carry is not None)

    def _repaint_new(self, proof: ProofSession, moved: bool) -> None:
        """Repaint the cells whose picture has just come; all of them when anything else changed. A new round and
        a new center move the layout."""
        new = [i for i, cell in enumerate(proof.cells) if cell.exposure in proof.frames and cell.exposure not in self._drawn]
        rects = self._shown()
        if moved or not rects or proof.cells is not self._drawn_cells or 0 in new:
            self.update()
        else:
            for i in new:
                self.update(self._reach(rects[i]))
        self._drawn_cells, self._drawn = proof.cells, set(proof.frames)

    @staticmethod
    def _reach(rect: QRectF, past: int = _FRAME_PX) -> QRect:
        """A cell with the frame around it, in whole pixels."""
        return rect.toAlignedRect().adjusted(-past, -past, past, past)

    def _open_on(self, seen: QRectF) -> None:
        """Start on the part of the picture the canvas shows, at the canvas's zoom."""
        size = min(seen.width(), seen.height())
        self.zoom = min(max(1.0 / size, 1.0), APP_CONFIG.canvas_zoom_max) if size > 0 else 1.0
        center = seen.center()
        self._pan = clamp_pan(self.zoom, (0.5 - center.x()) * self.zoom, (0.5 - center.y()) * self.zoom)

    def _cells(self, cells: Optional[Sequence[ProofCell]] = None) -> Sequence[ProofCell]:
        """The versions as the page shows them: a print that is dragged is where a drop would put it."""
        if cells is None:
            cells = self.state.proof.cells if self.state.proof is not None else []
        return in_order(cells, self._carry.order) if self._carry is not None and self._carry.order is not None else cells

    def _headings(self) -> Tuple[_Headings, _Headings]:
        """The columns and the rows. Test Strip gives the middle ones the control and its value now;
        Paper Test Strip names each group at its first row."""
        proof = self.state.proof
        if proof is None:
            return [], []
        if proof.kind is not ProofKind.TONE:
            return [], [(i, cell.group, "") for i, cell in enumerate(self._cells()) if cell.group and not cell.slot[0]]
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

    def _place(self, cells: Optional[Sequence[ProofCell]] = None) -> Tuple[List[QRectF], int]:
        """The pictures, and the lines of a column heading: two where one is too wide for its column,
        none where the pictures are too small for any words."""
        rects, lines, *_ = self._page(cells)
        return [rect.translated(0, -self._bar.value()) for rect in rects], lines

    def _page(self, cells: Optional[Sequence[ProofCell]] = None) -> Tuple[List[QRectF], int, List[float], int]:
        """`_place` from the top of the page, the long edge of the pictures at every page size, and which size it is:
        the one nearest to what the user chose, since the groups and an own order come in different sizes."""
        proof, cells = self.state.proof, self._cells() if cells is None else cells
        if proof is None or not cells or not self._aspect:
            return [], 0, [], 0
        area = QRectF(self.rect()).adjusted(_GAP_PX, _GAP_PX, -_GAP_PX, -_GAP_PX)
        plain, bold = (QFontMetricsF(font) for font in self._fonts())
        named = any(cell.label for cell in cells)
        rows = self._rows if proof.kind is not ProofKind.PAPER or any(cell.group for cell in cells) else []
        in_one_line = max(
            (bold.horizontalAdvance(f"{name} ") + plain.horizontalAdvance(value) for _, name, value in self._columns), default=0
        )
        for lines in (1, 2, 0):
            head = lines * bold.height() + 2 * _WORDS_OFFSET_PX if lines and self._columns else 0.0
            side = 0.0
            if lines and rows:
                side = _SIDE_OFFSET_PX + max(max(bold.horizontalAdvance(n), plain.horizontalAdvance(v)) for _, n, v in rows)
            caption = _CAPTION_PX if lines and named else 0.0
            room = (self._aspect, area.width() - side, area.height() - head, _GAP_PX, caption)
            pages = paper_pages(cells, *room, _BAR_PX) if proof.kind is ProofKind.PAPER else [layout(cells, *room)]
            edges = [max(page[0][2:]) if page else 0.0 for page in pages]
            size = min(range(len(pages)), key=lambda i: abs(edges[i] - self._edge))
            placed = pages[size]
            width = placed[0][2] if placed else 0.0
            if not lines or (width >= _WORDS_MIN_CELL_PX and (lines == 2 or in_one_line <= width)):
                break
        # The headings lie in the free space at the left where there is some, so the pictures stay centered.
        left = side - min(side / 2, min((x for x, *_ in placed), default=0.0))
        return [QRectF(*r).translated(area.x() + left, area.y() + head) for r in placed], lines, edges, size

    def _rects(self) -> List[QRectF]:
        return self._place()[0]

    def _shown(self, cells: Optional[Sequence[ProofCell]] = None) -> List[QRectF]:
        """The pictures as they are drawn now: in place, on their way there, or held by the pointer."""
        arranged, carry = self._cells(cells), self._carry
        rects = self._place(arranged)[0]
        if not self._from and carry is None:
            return rects
        shown = []
        for cell, rect in zip(arranged, rects):
            start = self._from.get(cell.exposure.paper_profile)
            if start is not None:
                rect = between(start.translated(0, -self._bar.value()), rect, self._glided / _GLIDE_MS)
            if carry is not None and cell.exposure.paper_profile == carry.paper:
                rect.moveTo(carry.pos - QPointF(carry.grip.x() * rect.width(), carry.grip.y() * rect.height()))
            shown.append(rect)
        return shown

    def _shown_by_paper(self, cells: Optional[Sequence[ProofCell]] = None) -> Dict[str, QRectF]:
        return {cell.exposure.paper_profile: rect for cell, rect in zip(self._cells(cells), self._shown(cells))}

    def _name_rect(self, rect: QRectF) -> QRectF:
        return QRectF(rect.x(), rect.bottom(), rect.width(), _CAPTION_PX)

    # The page of a Paper Test Strip: its size and its place under the window.

    def _fit_bar(self) -> None:
        """Give the scroll bar the page as it is laid out now, and tell which sizes are left."""
        rects, lines, edges, size = self._page()
        tall = max((rect.bottom() for rect in rects), default=0.0) + _GAP_PX + (_CAPTION_PX if lines else 0.0)
        end = int(tall) - self.height() if size else 0
        self._bar.setGeometry(self.width() - _BAR_PX, 0, _BAR_PX, self.height())
        self._bar.setPageStep(self.height())
        self._bar.setRange(0, max(0, end))
        self._bar.setVisible(end > 0)
        self.sync_ground()
        self.sizes_changed.emit(size > 0, size < len(edges) - 1)

    def sync_ground(self) -> None:
        """The scroll bar in the colors of the canvas background."""
        inks = bar_inks(self._background().name())
        qss = (
            f"QScrollBar:vertical {{ background: {self._background().name()}; }}"
            f"QScrollBar::handle:vertical {{ background: {inks.off}; }}"
            "QScrollBar::add-page, QScrollBar::sub-page { background: none; }"
        )
        if not self._bar.isHidden() and qss != self._bar.styleSheet():
            self._bar.setStyleSheet(qss)

    def enlarge(self, steps: int) -> None:
        """Larger prints and fewer to a row, about the framed print, else the marked one, else what is in the
        middle of the view."""
        proof = self.state.proof
        if proof is None or self.isHidden():
            return
        rects, _lines, edges, now = self._page()
        size = min(max(now + steps, 0), len(edges) - 1)
        if not rects or size == now:
            return
        papers = [cell.exposure.paper_profile for cell in proof.cells]
        keep = self._carry.paper if self._carry is not None else self._size_about
        if keep in papers:
            about = papers.index(keep)
        else:
            about = self._hover if self._hover is not None else self._in_middle()
        was, y = self._shown_by_paper(), self._rects()[about].center().y()
        self._spring.moving = False
        self._edge = edges[size] if size else 0.0
        self._fit_bar()
        self._bar.setValue(round(self._bar.value() + self._rects()[about].center().y() - y))
        self._reveal(about, glide=False)
        self._glide_from(was)
        if self._carry is not None:
            self._carry_to(self._carry.pos)
        self._sync_hover_here()
        self._size_about = papers[about]
        self.view_changed.emit()

    def _in_middle(self) -> int:
        """The marked print while its center is in view, else the one nearest to the middle."""
        rects, view = self._rects(), QRectF(self.rect())
        if view.contains(rects[0].center()):
            return 0
        return min(range(len(rects)), key=lambda i: (rects[i].center() - view.center()).manhattanLength())

    def _reveal(self, index: int, glide: bool = True) -> None:
        """Scroll until a print and its name are in view."""
        rects = self._rects()
        if not self._bar.maximum():
            return
        ahead = self._spring.target - self._bar.value() if self._spring.moving else 0.0
        top, bottom = rects[index].top() - ahead - _GAP_PX, self._name_rect(rects[index]).bottom() - ahead + _GAP_PX
        by = top if top < 0 else max(0.0, bottom - self.height())
        if not by:
            return
        if glide:
            self._scroll_by(by)
        else:
            self._bar.setValue(self._bar.value() + round(by))

    def _scroll_by(self, distance: float) -> None:
        self._spring.push(self._bar.value(), distance, self._bar.maximum())
        self._run_frames()

    def _scroll_now(self, distance: float) -> None:
        self._part_px += distance
        by = int(self._part_px)
        self._part_px -= by
        self._bar.setValue(self._bar.value() + by)

    def take_wheel(self, event: QWheelEvent, notches: float) -> bool:
        """On a Paper Test Strip the wheel scrolls the page, and with Ctrl it changes the size of the pictures,
        more than 0 notches to a larger one. False with Shift and in the other proofs, where it zooms the photo."""
        held = event.modifiers()
        if not self._papers_up() or held & Qt.KeyboardModifier.ShiftModifier:
            return False
        if held & Qt.KeyboardModifier.ControlModifier:
            self._part_step += notches  # a trackpad sends one notch as many small ones
            steps = int(self._part_step)
            self._part_step -= steps
            self.enlarge(steps)
            return True
        delta = event.angleDelta().y()
        distance = -delta / 120 * QApplication.wheelScrollLines() * self._bar.singleStep()
        # A trackpad and a high-resolution wheel already move in small steps; easing those adds lag.
        if event.phase() == Qt.ScrollPhase.NoScrollPhase and not delta % 120:
            page = self._bar.pageStep()
            self._scroll_by(max(-page, min(page, distance)))
        else:
            if self._spring.moving:
                self._bar.setValue(round(self._spring.target))
            self._spring.moving = False
            self._scroll_now(distance)
        return True

    def _on_scrolled(self, value: int) -> None:
        self._size_about = None
        if value != round(self._spring.at):
            self._spring.moving = False  # the user or a new page size moved the bar
        if self._carry is not None:
            self._carry_to(self._carry.pos)
        self._sync_hover_here()
        self.update()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        at = self._bar.value() / max(1, self._bar.maximum())
        self._stop_moving()
        self._fit_bar()
        self._bar.setValue(round(at * self._bar.maximum()))

    # Motion.

    def _run_frames(self) -> None:
        if not self._frames.isActive():
            screen = self.screen()
            self._clock.start()
            self._frames.start(max(1, int(1000 / ((screen.refreshRate() if screen else 0) or 60))))

    def _stop_moving(self) -> None:
        self._frames.stop()
        self._from, self._landing, self._spring.moving = {}, None, False
        self._faded = _GLIDE_MS

    def _on_frame(self) -> None:
        self._advance(self._clock.restart())

    def _advance(self, ms: float) -> None:
        """One frame of what moves: the prints on their way, the wheel's scroll, and the page under a held print."""
        self._faded += ms
        if self._from:
            self._glided += ms
            if self._glided >= _GLIDE_MS:
                self._from, self._landing = {}, None
                self._sync_hover_here()
            self.update()
        if self._spring.moving:
            self._bar.setValue(self._spring.step(ms))
        speed = edge_speed(self._carry.pos.y(), self.height()) if self._carry is not None else 0.0
        if speed:
            self._scroll_now(speed * ms)
        if not self._from and not self._spring.moving and not (speed and self._bar.maximum()):
            self._frames.stop()

    def _glide_from(self, was: Dict[str, QRectF], landing: Optional[str] = None, fade: bool = False) -> None:
        """Move the prints from where they were drawn to where the page has them now, and keep the one that was
        let go in view; group names that were not there before fade in."""
        self._from = {paper: rect.translated(0, self._bar.value()) for paper, rect in was.items()}
        self._landing, self._glided = landing, 0.0
        if fade:
            self._faded = 0.0
        for i, cell in enumerate(self.state.proof.cells if self.state.proof is not None else ()):
            if cell.exposure.paper_profile == landing:
                self._reveal(i)
        self._run_frames()
        self.update()

    def _papers_up(self) -> bool:
        return self.state.proof is not None and self.state.proof.kind is ProofKind.PAPER

    # Another order of the papers.

    def _grip_at(self, pos: QPointF) -> Optional[int]:
        """The print a drag from here takes along, by its picture or its name."""
        if not self._papers_up():
            return None
        over = self.cell_at(pos)
        if over is not None:
            return over
        named = self._shown() if self._place()[1] else []
        return next((i for i, rect in enumerate(named) if self._name_rect(rect).contains(pos)), None)

    def _hold(self, at: QPointF) -> Optional[Carry]:
        index, proof = self._grip_at(at), self.state.proof
        if index is None or proof is None:
            return None
        rect = self._shown()[index]
        grip = QPointF((at.x() - rect.x()) / rect.width(), (at.y() - rect.y()) / rect.height())
        return Carry(proof.cells[index].exposure.paper_profile, grip, at)

    def _order_at(self, pos: QPointF) -> Optional[List[str]]:
        """The order that a drop here gives. None outside the view, and over the print's own place until it has
        left that once."""
        proof, carry = self.state.proof, self._carry
        if proof is None or carry is None or not QRectF(self.rect()).contains(pos):
            return None
        order = paper_order(proof.cells)
        if carry.order is None:
            own = next(r for c, r in zip(proof.cells, self._rects()) if c.exposure.paper_profile == carry.paper)
            if own.united(self._name_rect(own)).adjusted(-_GAP_PX, -_GAP_PX, _GAP_PX, _GAP_PX).contains(pos):
                return None
        run = in_order(proof.cells, order)
        places = {int(cell.slot[0]): rect.center() - pos for cell, rect in zip(run, self._place(run)[0])}
        return put_at(order, carry.paper, min(places, key=lambda i: places[i].x() ** 2 + places[i].y() ** 2))

    def _carry_to(self, pos: QPointF) -> None:
        """Follow the pointer with the held print, and make room for it where a drop would put it."""
        carry, before = self._carry, self._shown_by_paper()
        if carry is None or not before:
            return
        reach = self._reach(before[carry.paper], _MARKS_PX)
        carry.pos = pos
        order = self._order_at(pos)
        if order != carry.order:
            carry.order, named = order, bool(self._rows)
            self._columns, self._rows = self._headings()
            self._fit_bar()
            self._glide_from(before, fade=not named)
        else:
            self.update(reach.united(self._reach(self._shown_by_paper()[carry.paper], _MARKS_PX)))
        if self._bar.maximum() and edge_speed(pos.y(), self.height()):
            self._run_frames()

    def _drop(self) -> None:
        proof, carry = self.state.proof, self._carry
        if proof is not None and carry is not None and carry.order is not None and carry.order != paper_order(proof.cells):
            self.reordered.emit(carry.order)
        self.put_back()

    def put_back(self) -> bool:
        """Let a held print glide back to its place. True when there was one."""
        carry = self._carry
        if carry is None:
            return False
        was, named = self._shown_by_paper(), bool(self._rows)
        self._carry = None
        self._columns, self._rows = self._headings()
        self._fit_bar()
        self._glide_from(was, carry.paper, fade=not named)
        self._sync_hover_here()
        return True

    def _move_framed(self, dx: int, dy: int) -> None:
        """Alt and an arrow key: the framed print goes one place on, or to the row above or below."""
        proof, rects = self.state.proof, self._rects()
        if proof is None or not rects or self._carry is not None:
            return
        index, order = self._hover or 0, paper_order(proof.cells)
        paper = proof.cells[index].exposure.paper_profile
        place = order.index(paper) + dx
        if dy:
            place = order.index(proof.cells[self._beside(index, 0, dy)].exposure.paper_profile)
        if not 0 <= place < len(order) or place == order.index(paper):
            return
        self.reordered.emit(put_at(order, paper, place))
        self._frame_by_key(index)

    def cell_at(self, pos: QPointF) -> Optional[int]:
        """The version drawn here, the upper one while prints pass over each other. None outside the view, where
        a page that scrolls goes on."""
        if not QRectF(self.rect()).contains(pos):
            return None
        here, top = [i for i, rect in enumerate(self._shown()) if rect.contains(pos)], self._top()
        return top if top in here else max(here, default=None)

    def _top(self) -> Optional[int]:
        """The print in the hand, or just let go: it lies over the others."""
        held = self._carry.paper if self._carry is not None else self._landing
        cells = self.state.proof.cells if self.state.proof is not None else []
        return next((i for i, cell in enumerate(cells) if cell.exposure.paper_profile == held), None)

    def _pickable(self, index: Optional[int]) -> bool:
        proof = self.state.proof
        if proof is None or index is None or proof.frame(index) is None:
            return False
        return index > 0 or proof.progress is not None

    def move_frame(self, dx: int, dy: int) -> None:
        """An arrow key: frame the next version on that side, from the center when none is framed."""
        proof, rects = self.state.proof, self._rects()
        if proof is None or not rects or self._carry is not None:
            return
        self._frame_by_key(self._beside(self._hover or 0, dx, dy))

    def _beside(self, index: int, dx: int, dy: int) -> int:
        return neighbor([(r.x(), r.y(), r.width(), r.height()) for r in self._rects()], index, dx, dy)

    def _frame_by_key(self, index: int) -> None:
        self._hover, self._key_slot, self._size_about = index, self.state.proof.cells[index].slot, None
        self._reveal(index)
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
        self.zoom, self._size_about = zoom, None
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
        return rects[0].width() * self.devicePixelRatioF() / frame[0].width() * reduced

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
        (rects, lines), shown = self._place(), self._shown()
        if proof is None or not shown:
            return
        top = self._top()
        # The name of the print on top waits at its place.
        named = [rects[i] if i == top else rect for i, rect in enumerate(shown)]
        if self._carry is not None and top is not None:
            painter.fillRect(rects[top], QColor(bar_inks(self._background().name()).track))
        for i, rect in enumerate(shown):
            if i != top and event.region().intersects(self._reach(rect)):
                self._draw_cell(painter, i, rect)
            if lines:
                self._draw_name(painter, i, named[i])
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        if top != 0:
            self._draw_marks(painter, shown[0])
        # The keys can stop on a version that still prints; the pointer frames only what a click picks.
        if self._hover is not None and (self._pickable(self._hover) or (self._key_slot is not None and self._hover > 0)):
            self._draw_frame(painter, shown[self._hover])
        if lines:
            painter.setOpacity(min(1.0, self._faded / _GLIDE_MS))
            self._draw_headings(painter, named, lines)
        if top is not None:
            painter.setOpacity(_CARRY_OPACITY if self._carry is not None else 1.0)
            self._draw_cell(painter, top, shown[top])
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            if top == 0:
                self._draw_marks(painter, shown[0])
            if self._carry is not None:
                self._draw_frame(painter, shown[top])

    def _draw_cell(self, painter: QPainter, index: int, rect: QRectF) -> None:
        frame = self.state.proof.frame(index) if self.state.proof is not None else None
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        if frame is not None:
            self._draw_picture(painter, rect, frame)
        else:
            self._draw_waiting(painter, rect)

    @staticmethod
    def _draw_frame(painter: QPainter, rect: QRectF) -> None:
        for color, width in ((with_alpha(THEME.mark_shadow, 140), 3.5), (with_alpha(THEME.mark_photo, 235), 1.5)):
            painter.setPen(QPen(color, width))
            painter.drawRect(rect)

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
        painter.setFont(self.font())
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
        for i, rect in enumerate(self._shown()):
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

    def _draw_name(self, painter: QPainter, index: int, rect: QRectF) -> None:
        """The name under a picture."""
        cell = self.state.proof.cells[index]
        font = self._fonts()[0 if index else 1]
        metrics = QFontMetricsF(font)
        dot = _DOT_PX * 1.5 if cell.hue else 0.0
        text = metrics.elidedText(cell.label, Qt.TextElideMode.ElideRight, rect.width() - dot)
        x, y = rect.center().x() + dot / 2, rect.bottom() + _WORDS_OFFSET_PX
        if cell.hue:
            left = x - metrics.horizontalAdvance(text) / 2 - dot
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(QPen(with_alpha(THEME.mark_shadow, 190), 1.5))
            painter.setBrush(QColor(_HUES[cell.hue]))
            painter.drawEllipse(QRectF(left, y + (metrics.height() - _DOT_PX) / 2, _DOT_PX, _DOT_PX))
            painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QColor(ink_on(THEME.text_primary, self._background().name())))
        self._draw_line(painter, x, y, 0.5, (text, font))

    def _sync_hover_here(self) -> None:
        """Frame what is under the resting pointer, unless the keys hold the frame."""
        if self._key_slot is None:
            self._sync_hover(QPointF(self.mapFromGlobal(self.cursor().pos())))

    def _shift_pans(self) -> bool:
        shift = QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier
        return self._papers_up() and self.zoom > _FIT_ZOOM and bool(shift)

    def _sync_hover(self, pos: QPointF) -> None:
        held = self._drag is not None or self._carry is not None
        hover = self.cell_at(pos) if not held else None
        if hover != self._hover:
            self._hover = hover
            self.update()
        if held:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        elif self._shift_pans() or (hover is None and self._grip_at(pos) is not None):
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.setCursor(Qt.CursorShape.PointingHandCursor if self._pickable(hover) else Qt.CursorShape.ArrowCursor)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._carry is not None:
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._press = event.position()
            self._twice = event.type() == QMouseEvent.Type.MouseButtonDblClick
            self._pressed = self.cell_at(event.position())
            self._pans = not self._papers_up() or bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            self._grip = None if self._pans else self._hold(event.position())
        elif event.button() == Qt.MouseButton.MiddleButton:
            self._drag = event.position()
            self._sync_hover(event.position())
        event.accept()

    # In the other proofs the second press of a quick pair is a press like any other: rounds are clicked through fast.
    mouseDoubleClickEvent = mousePressEvent

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        self._key_slot = self._size_about = None
        if self._press is not None and self._drag is None:
            if (pos - self._press).manhattanLength() >= QApplication.startDragDistance():
                if self._pans:
                    self._drag = self._press
                self._carry, self._press = self._grip, None
                self.update()
        if self._carry is not None:
            if event.buttons() & Qt.MouseButton.LeftButton:
                self._carry_to(pos)
            else:
                self.put_back()  # its release went to another window
        elif self._drag is not None:
            rects = self._rects()
            if rects:
                moved = pos - self._drag
                self._pan = clamp_pan(self.zoom, self._pan[0] + moved.x() / rects[0].width(), self._pan[1] + moved.y() / rects[0].height())
                self.update()
            self._drag = pos
        self._sync_hover(pos)
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._carry is not None:
            if event.button() == Qt.MouseButton.LeftButton:
                self._drop()
                self._sync_hover(event.position())
            event.accept()
            return
        pressed, dragged = self._press, self._drag is not None
        self._press = self._drag = self._size_about = None
        if event.button() == Qt.MouseButton.LeftButton and pressed is not None and not dragged:
            index = self.cell_at(event.position())
            if index is not None and index == self._pressed:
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
        (self._move_framed if self._papers_up() and event.modifiers() & Qt.KeyboardModifier.AltModifier else self.move_frame)(*arrow)
        event.accept()
