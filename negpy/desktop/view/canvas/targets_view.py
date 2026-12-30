"""The targets page on the canvas: photos of the open roll, each named by what Auto makes of it."""

import math
from typing import TYPE_CHECKING, Dict, List, NamedTuple, Optional, Tuple

import qtawesome as qta
from PyQt6.QtCore import QEasingCurve, QEvent, QPoint, QPointF, QRect, QRectF, QSizeF, Qt, QVariantAnimation, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QPixmap,
    QResizeEvent,
)
from PyQt6.QtWidgets import QApplication, QPushButton, QWidget

from negpy.desktop.session import AppState
from negpy.desktop.targets_page import SamplePhoto, TargetsPage
from negpy.desktop.view.styles.templates import bar_inks, ink_on, with_alpha
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.carried_photo import Carried, CarriedPhoto
from negpy.kernel.system.i18n import tr

if TYPE_CHECKING:
    from negpy.desktop.view.canvas.overlay import CanvasOverlay

_GAP_PX = float(THEME.space_xl)
_CAPTION_PX = 24.0
_WORDS_OFFSET_PX = 6.0
_NOTE_GAP_PX = float(THEME.space_lg)
_WAITING_SHAPE = QSizeF(3.0, 2.0)  # of a photo with no picture yet
_SQUARE_WORTH = 1.4  # four are two by two, unless one line makes them this much larger
_GLIDE_MS = 180
_STILL_PX = 3.0  # a thumbnail's shape is a little off from its print's, which moves the photos by less
_GAP_LINE_PX = 2.0
_REMOVE_PX = 28


def _fit(shapes: List[QSizeF], width: float, height: float, gap: float, caption: float) -> Tuple[int, List[QSizeF]]:
    """The number of columns that makes the pictures the largest, and their sizes."""
    best: Tuple[int, List[QSizeF]] = (0, [])
    best_area = 0.0
    count = len(shapes)
    # Only the fewest columns that make a number of rows: one more leaves holes and never makes the pictures larger.
    for columns in sorted({math.ceil(count / rows) for rows in range(1, count + 1)}, reverse=True):
        rows = math.ceil(count / columns)
        cell = QSizeF((width - gap * (columns - 1)) / columns, (height - gap * (rows - 1)) / rows - caption)
        if cell.width() < 1.0 or cell.height() < 1.0:
            continue
        sizes = [shape.scaled(cell, Qt.AspectRatioMode.KeepAspectRatio) for shape in shapes]
        area = sum(size.width() * size.height() for size in sizes) * (_SQUARE_WORTH if columns * columns == count else 1.0)
        if area > best_area * 1.001:  # of two that are as good, the one with fewer rows
            best_area, best = area, (columns, sizes)
    return best


def _in_grid(columns: int, sizes: List[QSizeF], width: float, height: float, gap: float, caption: float) -> List[QRectF]:
    if not columns:
        return []
    rows = math.ceil(len(sizes) / columns)
    wide = [max(size.width() for size in sizes[c::columns]) for c in range(columns)]
    tall = [max(size.height() for size in sizes[r * columns : (r + 1) * columns]) for r in range(rows)]
    left = (width - sum(wide) - gap * (columns - 1)) / 2
    top = (height - sum(tall) - (gap + caption) * rows + gap) / 2
    rects = []
    for i, size in enumerate(sizes):
        r, c = divmod(i, columns)
        x = left + sum(wide[:c]) + gap * c + (wide[c] - size.width()) / 2
        bottom = top + sum(tall[: r + 1]) + (gap + caption) * r
        rects.append(QRectF(x, bottom - size.height(), size.width(), size.height()))
    return rects


def photo_rects(shapes: List[QSizeF], width: float, height: float, gap: float, caption: float) -> List[QRectF]:
    """The pictures as large as they get in rows and columns, each row's on one bottom line, with room for a caption
    under each and the whole centered."""
    return _in_grid(*_fit(shapes, width, height, gap, caption), width, height, gap, caption)


def nearest_slot(pos: QPointF, shapes: List[QSizeF], width: float, height: float, gap: float, caption: float) -> int:
    """The place in the layout of these pictures that *pos* is nearest to, whatever their order: a gap that follows
    the pointer changes the order, and must not move the places it is chosen from."""
    columns, sizes = _fit(shapes, width, height, gap, caption)
    largest = QSizeF(max((size.width() for size in sizes), default=0.0), max((size.height() for size in sizes), default=0.0))
    slots = _in_grid(columns, [largest] * len(sizes), width, height, gap, caption)

    def away(i: int) -> float:
        off = slots[i].center() - pos
        return math.hypot(off.x(), off.y())

    return min(range(len(slots)), key=away, default=0)


def _shape(photo: SamplePhoto) -> QSizeF:
    if photo.levels:
        return photo.levels[0].size().toSizeF()
    return _WAITING_SHAPE if photo.shape.isEmpty() else photo.shape


class _Gap(NamedTuple):
    """The room kept for the photo that the pointer holds."""

    at: int  # its place among the photos
    shape: QSizeF


class TargetsView(QWidget):
    """A child of the overlay, as the proof view is. It covers the canvas and takes its mouse. The photos make room
    for one that is dragged over them, from the Film Strip or from its own place."""

    kept = pyqtSignal()  # Enter
    photo_dropped = pyqtSignal(str, int)  # the frame's hash, and the place it goes before
    tip_as_written = True  # file names

    def __init__(self, state: AppState, overlay: "CanvasOverlay") -> None:
        super().__init__(overlay)
        self.state = state
        self._overlay = overlay
        self._page: Optional[TargetsPage] = None
        self._drawn: List[QRectF] = []  # the layout on screen
        self._drawn_keys: List[int] = []
        self._gap: Optional[_Gap] = None
        self._press: Optional[Tuple[int, QPointF]] = None  # a photo's key, and where in the view
        self._lifted: Optional[int] = None  # the key of the photo of the page that the pointer holds
        self._landing: Optional[int] = None  # the key of the last one it let go, which glides over the others
        self.carried = CarriedPhoto(self)
        self.carried.moved.connect(self._carry_own)
        self.carried.dropped.connect(self._let_go_own)
        self.carried.ended.connect(self._own_ended)
        self._glide_from: Dict[int, QRectF] = {}  # each photo's place before the last change, by its key
        self._glide = QVariantAnimation(self)
        self._glide.setDuration(_GLIDE_MS)
        self._glide.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._glide.setStartValue(0.0)
        self._glide.setEndValue(1.0)
        self._glide.valueChanged.connect(lambda _: self.update())
        self._glide.finished.connect(self._place_remove)
        self._hovered = -1
        self.remove_btn = QPushButton(self)
        self.remove_btn.setIcon(qta.icon("ph.x", color=THEME.mark_photo))
        self.remove_btn.setFixedSize(_REMOVE_PX, _REMOVE_PX)
        self.remove_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.remove_btn.setCursor(Qt.CursorShape.ArrowCursor)
        self.remove_btn.setToolTip(tr("Take this photo off the page"))
        self.remove_btn.setAccessibleName(tr("Take this photo off the page"))
        shade, hover = (with_alpha(THEME.mark_shadow, alpha).name(QColor.NameFormat.HexArgb) for alpha in (150, 215))
        self.remove_btn.setStyleSheet(
            f"QPushButton {{ border: none; padding: 0; border-radius: {_REMOVE_PX // 2}px; background: {shade}; }}"
            f"QPushButton:hover {{ background: {hover}; }}"
        )
        self.remove_btn.clicked.connect(self._on_remove)
        self.remove_btn.hide()
        self.setMouseTracking(True)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.hide()

    def sync(self) -> None:
        """Open and close with the page."""
        page = self.state.targets_page
        if page is self._page:
            return
        self.carried.call_off()
        self._page = page
        self._gap = self._press = self._landing = None
        self._glide.stop()
        self._hover(-1)
        if page is None:
            if self.hasFocus():
                self._overlay.setFocus()
            self.hide()
            return
        page.photo_changed.connect(self._on_photo)
        page.arranged.connect(self._on_arranged)
        self.setGeometry(self._overlay.rect())
        self.show()
        self.raise_()
        self.setFocus()  # Enter keeps the targets

    def _area(self) -> Tuple[float, float, float, float]:
        """The room for the photos, as the layout functions take it."""
        return self.width() - 2 * _GAP_PX, self.height() - 2 * _GAP_PX, _GAP_PX, _CAPTION_PX

    def _resting(self) -> List[SamplePhoto]:
        """The photos the pointer does not hold."""
        return [photo for photo in self._page.photos if photo.key != self._lifted] if self._page is not None else []

    def _lay_out(self) -> Tuple[List[QRectF], Optional[QRectF]]:
        """Each photo's place, and the gap's. The gap is also the place of a lifted photo."""
        if self._page is None:
            return [], None
        shapes = [_shape(photo) for photo in self._resting()]
        at = None if self._gap is None else min(self._gap.at, len(shapes))
        if self._gap is not None and at is not None:
            shapes.insert(at, self._gap.shape)
        rects = [rect.translated(_GAP_PX, _GAP_PX) for rect in photo_rects(shapes, *self._area())]
        if at is None or not rects:
            return rects, None
        gap = rects.pop(at)
        lifted = next((i for i, photo in enumerate(self._page.photos) if photo.key == self._lifted), None)
        if lifted is not None:
            rects.insert(lifted, gap)
        return rects, gap

    def _places(self) -> List[QRectF]:
        """Each photo's place."""
        return self._lay_out()[0]

    def _rects(self) -> List[QRectF]:
        """Where each photo is drawn now: on the way to its place after a change."""
        places = self._places()
        if self._page is None or self._glide.state() != QVariantAnimation.State.Running:
            return places
        t, rects = self._glide.currentValue(), []
        for photo, to in zip(self._page.photos, places):
            start = self._glide_from.get(photo.key, to)
            room = QSizeF(start.width() + (to.width() - start.width()) * t, start.height() + (to.height() - start.height()) * t)
            rect = QRectF(QPointF(), to.size().scaled(room, Qt.AspectRatioMode.KeepAspectRatio))  # never out of shape
            rect.moveCenter(start.center() + (to.center() - start.center()) * t)
            rects.append(rect)
        return rects

    def _on_photo(self, i: int) -> None:
        rects = self._rects()
        if self._page is not None and [photo.key for photo in self._page.photos] == self._drawn_keys:
            if any((a.topLeft() - b.topLeft()).manhattanLength() > _STILL_PX for a, b in zip(rects, self._drawn)):
                self._start_glide()  # the print has another shape than its place
                return
        if i >= len(rects) or rects != self._drawn:
            self.update()
        else:
            self.update(self._reach(rects[i]))

    def _on_arranged(self) -> None:
        page = self._page
        assert page is not None
        if self._lifted is None:
            self._gap = None  # a dropped photo is in it now
        elif all(photo.key != self._lifted for photo in page.photos):
            self.carried.call_off()  # the one in hand could not be printed
        self._hover(-1)
        self._start_glide()

    def _start_glide(self, held: Optional[QRectF] = None, landing: Optional[int] = None) -> None:
        """From the places on screen to the new ones. The *landing* photo comes from the pointer, at *held*."""
        assert self._page is not None
        self._glide.stop()
        self._glide_from = dict(zip(self._drawn_keys, self._drawn))
        self._landing = landing
        for photo, place in zip(self._page.photos, self._places()):
            if photo.key == landing and held is not None:
                self._glide_from[photo.key] = held
            elif photo.key not in self._glide_from:
                small = QRectF(QPointF(), place.size() * 0.6)
                small.moveCenter(place.center())
                self._glide_from[photo.key] = small
        self._glide.start()

    # --- the button that takes a photo off ---

    def _photo_at(self, pos: QPointF) -> int:
        return next((i for i, rect in enumerate(self._rects()) if rect.contains(pos)), -1)

    def _hover(self, i: int) -> None:
        self._hovered = i
        can_move = i >= 0 and self._page is not None and len(self._page.photos) > 1
        self.setCursor(Qt.CursorShape.OpenHandCursor if can_move else Qt.CursorShape.ArrowCursor)
        self._place_remove()

    def _place_remove(self) -> None:
        rects, page = self._rects(), self._page
        shown = page is not None and len(page.photos) > 1 and 0 <= self._hovered < len(rects)
        if shown and self._glide.state() != QVariantAnimation.State.Running:
            corner = rects[self._hovered].topRight() + QPointF(-_REMOVE_PX - THEME.space_sm, THEME.space_sm)
            self.remove_btn.move(corner.toPoint())
            self.remove_btn.show()
        else:
            self.remove_btn.hide()

    def _on_remove(self) -> None:
        if self._page is not None and self._hovered >= 0:
            self._page.remove(self._hovered)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._hover(-1)  # another photo may be under the pointer now

    def leaveEvent(self, event: QEvent) -> None:
        self._hover(-1)
        super().leaveEvent(event)

    # --- a photo that the pointer holds ---

    def _slot_at(self, pos: QPointF, shape: QSizeF) -> int:
        shapes = [_shape(photo) for photo in self._resting()]
        return nearest_slot(pos - QPointF(_GAP_PX, _GAP_PX), [*shapes, shape], *self._area())

    def _open_gap(self, gap: Optional[_Gap]) -> None:
        if gap != self._gap:
            self._gap = gap
            self._hover(-1)
            self._start_glide()

    def _on_view(self, pointer: QPoint) -> Optional[QPointF]:
        pos = self.mapFromGlobal(pointer)
        return QPointF(pos) if self._page is not None and self.rect().contains(pos) else None

    def carry(self, photo: Carried, pointer: QPoint) -> None:
        """One from the Film Strip is over this point of the screen: the others make room for it. One that is on the
        page already is lifted from its place, and off the page it is back there."""
        page, pos = self._page, self._on_view(pointer)
        if page is None:
            return
        there = page.index_of(photo.file_hash)
        self._lifted = page.photos[there].key if there >= 0 and pos is not None else None
        if pos is None or (there < 0 and page.full):
            self._open_gap(None)
            return
        shape = photo.shape if there < 0 else _shape(page.photos[there])
        self._open_gap(_Gap(self._slot_at(pos, shape), shape))

    def let_go(self, photo: Carried, pointer: QPoint, held: QRect) -> None:
        """On a full page too, where the controller says why it adds nothing."""
        page, pos = self._page, self._on_view(pointer)
        if page is None or pos is None:
            return
        if self._lifted is not None:
            if self._gap is not None:
                page.shift(page.index_of(photo.file_hash), self._gap.at)
            lifted, self._lifted, self._gap = self._lifted, None, None
            self._start_glide(self._from_screen(held), lifted)
            return
        before = {photo.key for photo in page.photos}
        self.photo_dropped.emit(photo.file_hash, self._slot_at(pos, photo.shape))
        new = next((photo.key for photo in page.photos if photo.key not in before), None)
        if new is not None:
            self._start_glide(self._from_screen(held), new)

    def carry_ended(self) -> None:
        self._lifted = None
        if self._page is not None:
            self._open_gap(None)

    def _from_screen(self, rect: QRect) -> QRectF:
        return QRectF(QRect(self.mapFromGlobal(rect.topLeft()), rect.size()))

    def _lift(self, i: int, pressed: QPointF, pointer: QPoint) -> None:
        assert self._page is not None
        photo, rect, ratio = self._page.photos[i], self._rects()[i], self.devicePixelRatioF()
        picture = QPixmap((rect.size() * ratio).toSize())
        picture.setDevicePixelRatio(ratio)
        painter = QPainter(picture)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self._draw_picture(painter, QRectF(QPointF(), rect.size()), photo.levels)
        painter.end()
        self._lifted = photo.key
        self._open_gap(_Gap(i, _shape(photo)))
        self.carried.lift(Carried(photo.file_hash, _shape(photo)), picture, pressed - rect.topLeft(), pointer)

    def _carry_own(self, photo: Carried, pointer: QPoint) -> None:
        """Off the page its gap stays where it was last."""
        if (pos := self._on_view(pointer)) is not None:
            self._open_gap(_Gap(self._slot_at(pos, photo.shape), photo.shape))

    def _let_go_own(self, photo: Carried, _pointer: QPoint, _held: QRect) -> None:
        if self._page is not None and self._gap is not None:
            self._page.shift(self._page.index_of(photo.file_hash), self._gap.at)

    def _own_ended(self) -> None:
        """It glides from the pointer to its place: the new one, or after Esc the old one."""
        lifted, self._lifted, self._gap = self._lifted, None, None
        if self._page is not None:
            self._start_glide(self._from_screen(self.carried.geometry()), lifted)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        i = self._photo_at(event.position())
        can_move = event.button() == Qt.MouseButton.LeftButton and i >= 0 and self._page is not None and len(self._page.photos) > 1
        self._press = (self._page.photos[i].key, event.position()) if can_move and self._page is not None else None
        event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        event.accept()
        pointer = event.globalPosition().toPoint()
        if self.carried.active:
            self.carried.carry(pointer)
        elif self._press is None:
            self._hover(self._photo_at(event.position()))
        elif (event.position() - self._press[1]).manhattanLength() >= QApplication.startDragDistance():
            (key, pressed), self._press = self._press, None
            photos = self._page.photos if self._page is not None else []
            i = next((i for i, photo in enumerate(photos) if photo.key == key and photo.levels), None)
            if i is not None:
                self._lift(i, pressed, pointer)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._press = None
        if event.button() == Qt.MouseButton.LeftButton:
            self.carried.drop(event.globalPosition().toPoint())
        event.accept()

    @staticmethod
    def _reach(rect: QRectF) -> QRect:
        """A picture with its caption, which can be wider than it."""
        return rect.adjusted(-_GAP_PX / 2, 0, _GAP_PX / 2, _CAPTION_PX).toAlignedRect()

    def _background(self) -> QColor:
        return getattr(self._overlay.parent(), "_bg_color", QColor(THEME.canvas_bg_black))

    def _draw_picture(self, painter: QPainter, rect: QRectF, levels: List[QImage]) -> None:
        # Bilinear reduction by more than two drops samples and shimmers, so a small one draws from its half.
        needed = rect.width() * self.devicePixelRatioF()
        level = next((i for i, image in enumerate(levels) if image.width() < 2 * needed), len(levels) - 1)
        painter.drawImage(rect, levels[level])

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        ground = self._background()
        painter.fillRect(event.rect(), ground)
        page = self._page
        if page is None:
            return
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self._drawn, self._drawn_keys = self._rects(), [photo.key for photo in page.photos]
        name_ink, note_ink = QColor(ink_on(THEME.text_primary, ground.name())), QColor(ink_on(THEME.text_hint, ground.name()))
        note_font = QFont(self.font())
        note_font.setPixelSize(THEME.font_size_base)
        # On a mid-gray canvas only white reads, so the name also stands out by its weight.
        name_font = QFont(note_font)
        name_font.setWeight(QFont.Weight(THEME.weight_semibold))
        name_metrics, note_metrics = QFontMetricsF(name_font), QFontMetricsF(note_font)
        gap = self._lay_out()[1]
        if gap is not None:
            painter.fillRect(gap, QColor(bar_inks(ground.name()).track))
            painter.setPen(QPen(QColor(THEME.border_open), _GAP_LINE_PX))
            painter.drawRect(gap.adjusted(_GAP_LINE_PX / 2, _GAP_LINE_PX / 2, -_GAP_LINE_PX / 2, -_GAP_LINE_PX / 2))
        shown = [(photo, rect) for photo, rect in zip(page.photos, self._drawn) if photo.key != self._lifted]
        for photo, rect in sorted(shown, key=lambda pair: pair[0].key == self._landing):
            if not event.region().intersects(self._reach(rect)):
                continue
            if photo.levels:
                self._draw_picture(painter, rect, photo.levels)
            else:
                painter.fillRect(rect, QColor(bar_inks(ground.name()).track))
            note = tr("No change") if photo.unchanged else ""
            note_width = _NOTE_GAP_PX + note_metrics.horizontalAdvance(note) if note else 0.0
            name = tr(photo.name) if photo.name else photo.file_name
            if note and name_metrics.horizontalAdvance(name) + note_width > rect.width():
                name = ""  # a name cut down to two letters says less than none
            name = name_metrics.elidedText(name, Qt.TextElideMode.ElideMiddle, rect.width())
            name_width = name_metrics.horizontalAdvance(name) if name else -_NOTE_GAP_PX
            width = name_width + note_width
            at = QPointF(rect.center().x() - width / 2, rect.bottom() + _WORDS_OFFSET_PX + name_metrics.ascent())
            painter.setFont(name_font)
            painter.setPen(name_ink)
            painter.drawText(at, name)
            painter.setFont(note_font)
            painter.setPen(note_ink)
            painter.drawText(at + QPointF(name_width + _NOTE_GAP_PX, 0), note)

    def tip_at(self, pos: QPoint) -> Optional[Tuple[str, QRect]]:
        """A photo's tooltip is its file name."""
        if self._page is not None:
            for photo, rect in zip(self._page.photos, self._rects()):
                if rect.contains(QPointF(pos)):
                    return photo.file_name, rect.toAlignedRect()
        return None

    def event(self, event: QEvent) -> bool:
        # The canvas under the page keeps its zoom and its menu to itself, and the mouse handlers its clicks.
        if event.type() in (QEvent.Type.Wheel, QEvent.Type.ContextMenu):
            event.accept()
            return True
        return super().event(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.kept.emit()
            event.accept()
            return
        super().keyPressEvent(event)
