from negpy.kernel.system.i18n import tr
import qtawesome as qta
from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt6.QtGui import QMouseEvent, QRegion
from PyQt6.QtWidgets import QWIDGETSIZE_MAX, QAbstractButton, QApplication, QDockWidget, QHBoxLayout, QLabel, QWidget

from negpy.desktop.view.styles.templates import header_button
from negpy.desktop.view.styles.theme import THEME


class _DockGrip(QWidget):
    """The top edge of a docked panel. It lies over the panel's first row: a drag floats the panel, and a
    click goes to the button below."""

    def __init__(self, dock: "PinnableDockWidget") -> None:
        super().__init__()
        self._dock = dock
        self._pressed: QPoint | None = None
        self.setFixedHeight(THEME.space_lg)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setToolTip(tr("Drag to float this panel"))

    def set_title_bar_room(self, room: int) -> None:
        """Leave the first *room* px to what lies below: a Mac's window buttons."""
        self.setMask(QRegion(room, 0, QWIDGETSIZE_MAX, self.height()))

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._pressed = event.position().toPoint()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        pressed = self._pressed
        if pressed is not None and (event.position().toPoint() - pressed).manhattanLength() > QApplication.startDragDistance():
            self._pressed = None
            self._dock.drag_out(pressed.x(), event)

    def mouseReleaseEvent(self, event) -> None:
        pressed, self._pressed = self._pressed, None
        panel = self._dock.widget()
        if pressed is None or panel is None or event.button() != Qt.MouseButton.LeftButton:
            return
        below = panel.childAt(panel.mapFromGlobal(event.globalPosition().toPoint()))
        if isinstance(below, QAbstractButton):
            below.click()


class PinnableDockWidget(QDockWidget):
    """QDockWidget that shows a pin button in the title bar while floating."""

    def __init__(
        self,
        title: str,
        parent: QWidget | None,
        *,
        pin_tooltip: str,
        on_pin,
    ) -> None:
        super().__init__(title, parent)
        self._pin_tooltip = pin_tooltip
        self._on_pin = on_pin
        self._floating_title: QWidget | None = None
        self._title_label: QLabel | None = None
        self._docked_title = _DockGrip(self)
        self.setTitleBarWidget(self._docked_title)
        self.topLevelChanged.connect(self._on_top_level_changed)

    def set_title_bar_room(self, room: int) -> None:
        self._docked_title.set_title_bar_room(room)

    def setWidget(self, widget: QWidget | None) -> None:
        super().setWidget(widget)
        self._docked_title.raise_()

    def drag_out(self, x: int, move: QMouseEvent) -> None:
        """Float the panel and hold it by its title bar, at *x*. QDockWidget goes on with the drag."""
        size = self.size()
        self.setFloating(True)
        self.resize(size)
        bar = self.titleBarWidget().geometry()
        # Qt resizes a floating panel by its edges, so the pointer has to be clear of them.
        at = QPoint(max(bar.height(), min(x, self.width() - bar.height())), bar.center().y())
        self.move(move.globalPosition().toPoint() - at)
        left, none = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
        # The drag starts at a move this far from the press.
        moved = at + QPoint(0, QApplication.startDragDistance() + 1)
        for kind, spot, button in ((QEvent.Type.MouseButtonPress, at, left), (QEvent.Type.MouseMove, moved, none)):
            QApplication.sendEvent(self, QMouseEvent(kind, QPointF(spot), move.globalPosition(), button, left, move.modifiers()))

    def _on_top_level_changed(self, floating: bool) -> None:
        if floating:
            self._show_pin_title_bar()
        else:
            self.setTitleBarWidget(self._docked_title)

    def _show_pin_title_bar(self) -> None:
        if self._floating_title is None:
            bar = QWidget()
            layout = QHBoxLayout(bar)
            layout.setContentsMargins(THEME.space_lg, THEME.space_sm, THEME.space_sm, THEME.space_sm)
            layout.setSpacing(THEME.space_md)

            label = QLabel(self.windowTitle())
            label.setStyleSheet(f"color: {THEME.text_primary}; font-weight: bold; background: transparent;")

            pin = header_button(qta.icon("ph.push-pin-bold", color=THEME.text_primary), self._pin_tooltip)
            pin.clicked.connect(self._on_pin)

            layout.addWidget(label)
            layout.addStretch()
            layout.addWidget(pin)

            self._floating_title = bar
            self._title_label = label
        elif self._title_label is not None:
            self._title_label.setText(self.windowTitle())

        self.setTitleBarWidget(self._floating_title)
