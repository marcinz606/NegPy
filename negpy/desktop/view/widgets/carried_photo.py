"""A photo the pointer holds while it is dragged from one part of the window to another."""

from typing import NamedTuple, Optional

from PyQt6.QtCore import QEvent, QObject, QPoint, QPointF, QRect, QRectF, QSizeF, Qt, pyqtSignal
from PyQt6.QtGui import QPainter, QPaintEvent, QPixmap
from PyQt6.QtWidgets import QApplication, QWidget

# A little see-through, so the place it goes to shows under it.
_OPACITY = 0.9
# Of the picture it was taken from.
_SCALE = 0.6


class Carried(NamedTuple):
    """The frame a carried photo stands for."""

    file_hash: str
    shape: QSizeF  # of its picture, at any size


class CarriedPhoto(QWidget):
    """A window of its own, as a tooltip is: the canvas can be a native window, which would cover a child widget. The
    widget where the drag began keeps the mouse and passes each move on. Esc calls the drag off."""

    moved = pyqtSignal(object, QPoint)  # `Carried`, and the pointer on the screen
    dropped = pyqtSignal(object, QPoint, QRect)  # and the picture on the screen
    ended = pyqtSignal()  # dropped or called off

    def __init__(self, parent: QWidget) -> None:
        super().__init__(
            parent,
            Qt.WindowType.ToolTip
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.NoDropShadowWindowHint
            | Qt.WindowType.WindowTransparentForInput,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self._what: Optional[Carried] = None
        self._picture = QPixmap()
        self._held_at = QPoint()

    @property
    def active(self) -> bool:
        return self._what is not None

    def lift(self, what: Carried, picture: QPixmap, held_at: QPointF, pointer: QPoint) -> None:
        """Take *picture* by its point *held_at*, which stays under the pointer."""
        small = QPixmap(picture.size() * _SCALE)
        small.setDevicePixelRatio(picture.devicePixelRatio())
        small.fill(Qt.GlobalColor.transparent)
        painter = QPainter(small)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawPixmap(QRectF(QPointF(), small.deviceIndependentSize()), picture, QRectF(picture.rect()))
        painter.end()
        self._what, self._picture, self._held_at = what, small, (held_at * _SCALE).toPoint()
        self.resize(small.deviceIndependentSize().toSize())
        QApplication.setOverrideCursor(Qt.CursorShape.ClosedHandCursor)
        app = QApplication.instance()
        assert app is not None
        app.installEventFilter(self)
        self.carry(pointer)
        self.show()
        self.raise_()

    def carry(self, pointer: QPoint) -> None:
        if self._what is not None:
            self.move(pointer - self._held_at)
            self.moved.emit(self._what, pointer)

    def drop(self, pointer: QPoint) -> None:
        what = self._what
        if what is not None:
            self.dropped.emit(what, pointer, self.geometry())
            self.call_off()

    def call_off(self) -> None:
        if self._what is None:
            return
        self._what = None
        QApplication.restoreOverrideCursor()
        app = QApplication.instance()
        if app is not None:
            app.removeEventFilter(self)
        self.hide()
        self.ended.emit()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        kind = event.type()
        # A popup that opened meanwhile takes the release.
        released = kind == QEvent.Type.MouseMove and not event.buttons() & Qt.MouseButton.LeftButton
        if released or kind == QEvent.Type.ApplicationDeactivate:
            self.call_off()
        elif kind in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress) and event.key() == Qt.Key.Key_Escape:
            event.accept()  # or the shortcut under Esc would act too
            if kind == QEvent.Type.KeyPress:
                self.call_off()
            return True
        return False

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setOpacity(_OPACITY)
        painter.drawPixmap(0, 0, self._picture)
