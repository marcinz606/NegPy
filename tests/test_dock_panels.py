import sys
import unittest
from types import SimpleNamespace

import pytest
from PyQt6.QtCore import QEvent, QPoint, QPointF, QSize, Qt
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMainWindow, QPushButton, QTextEdit, QVBoxLayout, QWidget

from negpy.desktop.view import main_window
from negpy.desktop.view.main_window import MainWindow
from negpy.desktop.view.widgets.pinnable_dock import PinnableDockWidget

if not QApplication.instance():
    _app = QApplication(sys.argv)


class TestPinnableDockWidget(unittest.TestCase):
    def test_floating_title_bar_shows_pin_and_redocks(self):
        host = QMainWindow()
        host.resize(800, 600)
        pinned = {"count": 0}

        def on_pin() -> None:
            pinned["count"] += 1
            dock.setFloating(False)
            host.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)

        dock = PinnableDockWidget("Controls", host, pin_tooltip="Dock controls panel", on_pin=on_pin)
        host.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
        host.show()
        QApplication.processEvents()

        docked = dock.titleBarWidget()
        self.assertIsNotNone(docked)

        dock.setFloating(True)
        QApplication.processEvents()
        self.assertIsNot(dock.titleBarWidget(), docked)
        self.assertTrue(dock.isFloating())

        bar = dock.titleBarWidget()
        self.assertIsNotNone(bar)

        pin = bar.findChild(QPushButton)
        self.assertIsNotNone(pin)
        pin.click()
        QApplication.processEvents()

        self.assertEqual(pinned["count"], 1)
        self.assertFalse(dock.isFloating())
        self.assertIs(dock.titleBarWidget(), docked)

    def test_docked_title_bar_is_a_thin_grip_again_after_floating(self):
        from negpy.desktop.view.styles.theme import THEME

        host = QMainWindow()
        dock = PinnableDockWidget("Session", host, pin_tooltip="Dock session panel", on_pin=lambda: None)
        host.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)
        host.show()
        QApplication.processEvents()

        dock.setFloating(True)
        QApplication.processEvents()
        dock.setFloating(False)
        QApplication.processEvents()

        self.assertEqual(dock.titleBarWidget().height(), THEME.space_lg)


LEFT, RIGHT, NO_BUTTON = Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton, Qt.MouseButton.NoButton


class TestDockGrip:
    """The top edge of a docked panel, over the panel's first row."""

    @pytest.fixture
    def panel(self):
        self.host = QMainWindow()
        self.host.setCentralWidget(QTextEdit())
        self.dock = PinnableDockWidget("Controls", self.host, pin_tooltip="Dock", on_pin=lambda: None)
        content = QWidget()
        content.setMinimumWidth(300)
        self.tab = QPushButton("Tab", content)
        self.tab.setFixedHeight(58)
        self.clicked: list[bool] = []
        self.tab.clicked.connect(self.clicked.append)
        rows = QVBoxLayout(content)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.addWidget(self.tab)
        rows.addWidget(QTextEdit())
        self.dock.setWidget(content)
        self.host.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock)
        self.host.setGeometry(40, 40, 700, 500)
        self.host.show()
        QApplication.processEvents()
        yield self
        if QWidget.mouseGrabber() is not None:  # Qt crashes when a panel goes away during its drag.
            self._send(self.dock, QEvent.Type.MouseButtonRelease, QPoint(), LEFT, NO_BUTTON)
        self.host.deleteLater()
        self.dock.deleteLater()
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def _top_edge(self, x: int = 100) -> tuple[QWidget, QPoint]:
        at = self.dock.mapToGlobal(QPoint(x, 3))
        return self.host.childAt(self.host.mapFromGlobal(at)), at

    @staticmethod
    def _send(target: QWidget, kind: QEvent.Type, at: QPoint, button=NO_BUTTON, held=LEFT) -> None:
        # The widget that has the mouse gets every event, as in a real drag.
        target = QWidget.mouseGrabber() or target
        none = Qt.KeyboardModifier.NoModifier
        QApplication.sendEvent(target, QMouseEvent(kind, QPointF(target.mapFromGlobal(at)), QPointF(at), button, held, none))

    def test_it_takes_no_room_from_the_panel(self, panel):
        assert self.dock.widget().y() == self.tab.y() == 0

    def test_a_click_goes_to_the_button_below(self, panel):
        target, at = self._top_edge()
        assert target is self.dock.titleBarWidget()
        near = at + QPoint(QApplication.startDragDistance() // 2, 0)
        self._send(target, QEvent.Type.MouseButtonPress, at, LEFT)
        self._send(target, QEvent.Type.MouseMove, near)
        self._send(target, QEvent.Type.MouseButtonRelease, near, LEFT, NO_BUTTON)
        assert len(self.clicked) == 1 and not self.dock.isFloating()

    def test_another_mouse_button_does_nothing(self, panel):
        target, at = self._top_edge()
        self._send(target, QEvent.Type.MouseButtonPress, at, RIGHT, RIGHT)
        self._send(target, QEvent.Type.MouseMove, at + QPoint(0, 80), held=RIGHT)
        self._send(target, QEvent.Type.MouseButtonRelease, at + QPoint(0, 80), RIGHT, NO_BUTTON)
        assert not self.clicked and not self.dock.isFloating()

    @pytest.mark.parametrize("x", [2, 100, 297])
    def test_a_drag_floats_the_panel_under_the_pointer(self, panel, x):
        for _again in range(2):  # The second time, Qt remembers a floating size and place.
            size = self.dock.size()
            target, at = self._top_edge(x)
            self._send(target, QEvent.Type.MouseButtonPress, at, LEFT)
            for step in (15, 60, 150):
                self._send(target, QEvent.Type.MouseMove, at + QPoint(-step, step))
                assert self.dock.isFloating()
                assert self.dock.titleBarWidget().geometry().contains(self.dock.mapFromGlobal(at + QPoint(-step, step)))
            # A floating panel has a frame around its narrowest content.
            assert 0 <= self.dock.width() - size.width() <= 2 and self.dock.height() == size.height()
            self._send(target, QEvent.Type.MouseButtonRelease, at + QPoint(-150, 150), LEFT, NO_BUTTON)
            assert QWidget.mouseGrabber() is None and self.dock.isFloating() and not self.clicked
            self.dock.resize(420, 380)
            QTest.qWait(30)
            self.dock.setFloating(False)
            QTest.qWait(300)  # Qt slides the panel into its place.
        target, at = self._top_edge(x)
        self._send(target, QEvent.Type.MouseMove, at + QPoint(0, 80), held=RIGHT)
        assert not self.dock.isFloating()

    def test_it_is_on_top_again_after_docking(self, panel):
        self.dock.setFloating(True)
        self.dock.setFloating(False)
        QApplication.processEvents()
        assert self._top_edge()[0] is self.dock.titleBarWidget()


class TestDockRestoreState(unittest.TestCase):
    """Restoring the startup snapshot returns a dock to its original edge and width,
    the behaviour MainWindow's pin and Reset Panel Layout rely on."""

    def _make_host(self):
        host = QMainWindow()
        host.resize(1200, 800)
        host.setCentralWidget(QTextEdit())

        drawer = PinnableDockWidget("Controls", host, pin_tooltip="Dock", on_pin=lambda: None)
        drawer.setObjectName("controls_dock")
        drawer.setWidget(QTextEdit())
        host.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, drawer)

        session = PinnableDockWidget("Session", host, pin_tooltip="Dock", on_pin=lambda: None)
        session.setObjectName("session_dock")
        session.setWidget(QTextEdit())
        host.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, session)

        default_state = host.saveState()
        host.show()
        QApplication.processEvents()
        return host, drawer, session, default_state

    def test_restore_returns_floating_moved_dock_to_home_edge(self):
        host, drawer, _session, default_state = self._make_host()
        original_width = drawer.width()

        drawer.setFloating(True)
        QApplication.processEvents()
        drawer.move(40, 40)
        QApplication.processEvents()
        self.assertTrue(drawer.isFloating())

        host.restoreState(default_state)
        QApplication.processEvents()

        self.assertFalse(drawer.isFloating())
        self.assertEqual(host.dockWidgetArea(drawer), Qt.DockWidgetArea.RightDockWidgetArea)
        self.assertEqual(drawer.width(), original_width)

    def test_restore_resets_resized_dock_width(self):
        host, drawer, session, default_state = self._make_host()
        default_width = drawer.width()

        host.resizeDocks([drawer], [default_width + 300], Qt.Orientation.Horizontal)
        QApplication.processEvents()
        self.assertNotEqual(drawer.width(), default_width)

        host.restoreState(default_state)
        QApplication.processEvents()

        self.assertEqual(drawer.width(), default_width)
        self.assertEqual(host.dockWidgetArea(session), Qt.DockWidgetArea.LeftDockWidgetArea)


class _Window(QMainWindow):
    """A window with MainWindow's fit of an older panel."""

    eventFilter = MainWindow.eventFilter
    _fit_panel_to_tabs = MainWindow._fit_panel_to_tabs


class TestOlderPanelWidth:
    FULL = 560  # What the tab row needs.

    def _dock(self, host: QMainWindow) -> PinnableDockWidget:
        host.resize(1200, 800)
        host.setCentralWidget(QTextEdit())
        dock = PinnableDockWidget("Controls", host, pin_tooltip="Dock", on_pin=lambda: None)
        dock.setObjectName("controls_dock")
        dock.setWidget(QTextEdit())
        host.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
        return dock

    def _opened(self, saved: int, needs_fit: bool = True, hidden: bool = False) -> _Window:
        last_run = QMainWindow()
        last_dock = self._dock(last_run)
        last_run.show()
        last_run.resizeDocks([last_dock], [saved], Qt.Orientation.Horizontal)
        QTest.qWait(10)

        window = _Window()
        window.drawer = self._dock(window)
        window.right_panel = SimpleNamespace(sizeHint=lambda: QSize(self.FULL, 600))
        window._panel_needs_fit = needs_fit
        window.restoreState(last_run.saveState())
        window.drawer.installEventFilter(window)
        window.drawer.setVisible(not hidden)
        window.show()
        QTest.qWait(10)
        return window

    @pytest.mark.parametrize("saved, needs_fit, opens_at", [(527, True, 560), (420, True, 420), (620, True, 620), (527, False, 527)])
    def test_it_widens_only_a_panel_that_showed_every_tab(self, qapp, saved, needs_fit, opens_at):
        assert self._opened(saved, needs_fit).drawer.width() == opens_at

    def test_it_widens_a_hidden_panel_when_that_shows(self, qapp):
        window = self._opened(527, hidden=True)
        window.drawer.show()
        QTest.qWait(10)
        assert window.drawer.width() == self.FULL

    def test_it_widens_again_when_qt_restores_the_width_late(self, qapp):
        window = self._opened(527)
        window.resizeDocks([window.drawer], [527], Qt.Orientation.Horizontal)
        QTest.qWait(10)
        assert window.drawer.width() == self.FULL

    def test_a_width_set_by_hand_stays(self, qapp, monkeypatch):
        window = self._opened(527)
        with monkeypatch.context() as held:
            held.setattr(main_window.QApplication, "mouseButtons", lambda: Qt.MouseButton.LeftButton)
            window.resizeDocks([window.drawer], [540], Qt.Orientation.Horizontal)
            QTest.qWait(10)
        window.resizeDocks([window.drawer], [541], Qt.Orientation.Horizontal)
        QTest.qWait(10)
        assert window.drawer.width() == 541


if __name__ == "__main__":
    unittest.main()
