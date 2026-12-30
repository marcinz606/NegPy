"""The Mac title bar that lies in the window's top row. The offscreen tests stand in for AppKit; one runs real AppKit windows, never shown."""

import json
import os
import subprocess
import sys
import time
from math import ceil
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QHBoxLayout, QLabel, QMainWindow, QPushButton, QVBoxLayout, QWidget

from negpy.desktop.view import mac_title_bar, main_window
from negpy.desktop.view.main_window import MainWindow
from negpy.desktop.view.mac_title_bar import TitleBarMouse, blend_title_bar, fit_title_bar, mark_unsaved
from negpy.desktop.view.styles.templates import TOP_ROW_HEIGHT
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.overflow_bar import OverflowBar
from negpy.desktop.view.widgets.pinnable_dock import PinnableDockWidget

LEFT = Qt.MouseButton.LeftButton
HEIGHT = 40
TABS_HEIGHT = 58
ROOM = 74


def test_other_platforms_keep_their_title_bar(qapp, monkeypatch):
    monkeypatch.setattr(mac_title_bar, "_send", MagicMock(side_effect=AssertionError("AppKit")))
    window = QMainWindow()
    flags = window.windowFlags()
    blend_title_bar(window)
    assert window.windowFlags() == flags
    window.show()
    assert fit_title_bar(window, TOP_ROW_HEIGHT) == 0
    mark_unsaved(window, True)
    window.close()


def test_a_macos_without_the_two_methods_keeps_the_usual_title_bar(qapp, monkeypatch):
    lib = MagicMock()
    lib.class_getInstanceMethod.return_value = None
    monkeypatch.setattr(mac_title_bar, "_objc", lambda: lib)
    monkeypatch.setattr(mac_title_bar, "QGuiApplication", SimpleNamespace(platformName=lambda: "cocoa"))
    mac_title_bar._set_up.cache_clear()
    try:
        window = QMainWindow()
        blend_title_bar(window)
    finally:
        mac_title_bar._set_up.cache_clear()
    assert not window.windowFlags() & Qt.WindowType.ExpandedClientAreaHint
    lib.class_replaceMethod.assert_not_called()


def test_full_screen_leaves_the_height_to_appkit(monkeypatch):
    mask = {"styleMask": 0, "window": 7}
    monkeypatch.setattr(mac_title_bar, "_send", lambda _receiver, selector, **_types: mask[selector])
    monkeypatch.setattr(mac_title_bar, "_heights", {7: 58.0})
    assert mac_title_bar._height_of(1) == 58.0
    mask["styleMask"] = 1 << 14 | 15
    assert mac_title_bar._height_of(1) is None
    mask.update(styleMask=0, window=8)
    assert mac_title_bar._height_of(1) is None


class _Window(MainWindow):
    """MainWindow's title bar code on a window with only a toolbar, a dock and a tab row."""

    def __init__(self):
        QMainWindow.__init__(self)
        self.toolbar = QWidget()
        self.toolbar.set_title_bar_room = MagicMock()
        self.toolbar.setFixedHeight(TOP_ROW_HEIGHT)
        self.setCentralWidget(self.toolbar)
        tabs = OverflowBar(height=TABS_HEIGHT, inset=10)
        tabs.add_button(QPushButton("Library"), "Library")
        self.right_panel = SimpleNamespace(group_switcher=tabs)
        self.drawer = PinnableDockWidget("Controls", self, pin_tooltip="", on_pin=lambda: None)
        self.drawer.setWidget(tabs)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.drawer)
        self._title_bar_mouse = MagicMock()
        self.tutorial_overlay = QWidget(self)

    def showEvent(self, event):
        QMainWindow.showEvent(self, event)

    def closeEvent(self, event):
        QMainWindow.closeEvent(self, event)

    def seen(self):
        """(room at the start of the toolbar, x of the first tab, the title bar's height, rows that move the window)"""
        tabs = self.right_panel.group_switcher
        height, *rows = self._title_bar_mouse.set_rows.call_args.args
        assert height == main_window.fit_title_bar.call_args.args[1], "the mouse and AppKit know the same height"
        names = {self.toolbar: "toolbar", self.tutorial_overlay: "tour", tabs: "tabs"}
        return self.toolbar.set_title_bar_room.call_args.args[0], tabs.buttons[0].x(), height, [names[row] for row in rows]


AT_TOOLBAR = (ROOM, 10, TOP_ROW_HEIGHT, ["toolbar", "tour"])


@pytest.fixture
def window(qapp, monkeypatch):
    monkeypatch.setattr(main_window, "fit_title_bar", MagicMock(side_effect=lambda win, _height: 0 if win.isFullScreen() else ROOM))
    win = _Window()
    win.show()
    win.windowHandle().installEventFilter(win)
    win._sync_title_bar()
    yield win
    win.close()
    win.deleteLater()
    QApplication.processEvents()


def test_the_toolbar_makes_room_for_the_buttons(window):
    assert window.seen() == AT_TOOLBAR


def test_the_tabs_make_room_when_the_panel_is_docked_at_the_left(window):
    window.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, window.drawer)
    window._sync_title_bar()
    assert window.seen() == (0, ROOM + THEME.space_md, TABS_HEIGHT, ["toolbar", "tour", "tabs"])

    window.drawer.hide()
    window._sync_title_bar()
    assert window.seen() == AT_TOOLBAR

    window.drawer.show()
    window.drawer.setFloating(True)
    window._sync_title_bar()
    assert window.seen() == AT_TOOLBAR


def _until(done):
    end = time.monotonic() + 8.0
    while not done():
        assert time.monotonic() < end
        QTest.qWait(2)


@pytest.mark.parametrize("from_macos", [False, True], ids=["menu", "green button"])
def test_full_screen_needs_no_room_and_does_not_move_the_window(window, from_macos):
    """The green button changes the native window first, and the menu the widget."""
    changed = window.windowHandle() if from_macos else window
    changed.setWindowState(Qt.WindowState.WindowFullScreen)
    _until(lambda: window.seen() == (0, 10, TOP_ROW_HEIGHT, []))
    changed.setWindowState(Qt.WindowState.WindowNoState)
    _until(lambda: window.seen() == AT_TOOLBAR)


def test_the_rows_wait_until_the_window_is_in_full_screen_or_out(window, monkeypatch):
    fits = MagicMock(return_value=ROOM)
    monkeypatch.setattr(main_window, "fit_title_bar", fits)
    for state in (Qt.WindowState.WindowFullScreen, Qt.WindowState.WindowNoState):
        fits.reset_mock()
        window.setWindowState(state)
        fits.assert_not_called()
        _until(lambda: fits.called)


def test_the_room_for_the_buttons_narrows_the_tabs(qapp):
    bar = OverflowBar(height=TOP_ROW_HEIGHT, min_item=40, inset=10)
    for i in range(4):
        bar.add_button(QPushButton(), f"Tab {i}")
    bar.resize(4 * 40 + 20, TOP_ROW_HEIGHT)
    bar.show()
    before = bar.minimumSizeHint().width(), bar.sizeHint().width()
    assert not bar._hidden

    bar.set_title_bar_room(ROOM)
    grown = ROOM + THEME.space_md - 10
    assert (bar.minimumSizeHint().width(), bar.sizeHint().width()) == (before[0] + grown, before[1] + grown)
    assert bar._hidden and bar.overflow_btn.geometry().right() < bar.width() - 9
    assert bar.buttons[0].x() == ROOM + THEME.space_md

    bar.set_title_bar_room(0)
    assert not bar._hidden and bar.buttons[0].x() == 10

    panel = QWidget()
    QHBoxLayout(panel).addWidget(bar)
    narrowest = panel.minimumSizeHint().width()
    bar.set_title_bar_room(ROOM)
    assert panel.minimumSizeHint().width() == narrowest + grown


@pytest.fixture
def rows(qapp, monkeypatch):
    """A window with a header and a tab row, whose window handle only counts the moves."""
    win = QWidget()
    column = QVBoxLayout(win)
    header, tabs = QWidget(), QWidget()
    for row in (header, tabs):
        line = QHBoxLayout(row)
        row.label, row.button = QLabel("a name"), QPushButton("press")
        line.addWidget(row.label, 1)
        line.addWidget(row.button)
        column.addWidget(row)
    win.resize(400, 200)
    win.show()
    handle = MagicMock()
    handle.startSystemMove.return_value = True
    monkeypatch.setattr(win, "windowHandle", lambda: handle)
    header.setMinimumHeight(2 * HEIGHT)
    mouse = TitleBarMouse(win, (header, tabs))
    mouse._release_button, mouse._double_click = MagicMock(), MagicMock()
    mouse.set_rows(HEIGHT, header)
    yield SimpleNamespace(header=header, tabs=tabs, mouse=mouse, moves=handle.startSystemMove)
    win.close()
    win.deleteLater()
    QApplication.processEvents()


def _double_click(widget, button=LEFT):
    QTest.mouseDClick(widget, button, pos=QPoint(widget.width() // 2, 5))
    # Qt's test tool leaves the button down.
    QTest.mouseRelease(widget, button)


def _drag(widget, distance, button=LEFT, y=5):
    start = QPoint(widget.width() // 2, y)
    QTest.mousePress(widget, button, pos=start)
    QTest.mouseMove(widget, start + QPoint(distance, 0))
    QTest.mouseMove(widget, start + QPoint(2 * distance, 0))
    QTest.mouseRelease(widget, button, pos=start + QPoint(2 * distance, 0))
    QApplication.processEvents()


def test_a_drag_on_the_empty_header_moves_the_window_once(rows):
    _drag(rows.header.label, 10)
    rows.moves.assert_called_once_with()
    rows.mouse._release_button.assert_called_once_with()


def test_a_row_below_the_title_bar_does_nothing(rows):
    _drag(rows.header, 10, y=HEIGHT)
    rows.moves.assert_not_called()
    _drag(rows.header, 10, y=HEIGHT - 1)
    rows.moves.assert_called_once_with()


def test_a_shake_of_the_hand_is_not_a_drag(rows):
    _drag(rows.header.label, 1)
    rows.moves.assert_not_called()
    rows.mouse._release_button.assert_not_called()
    _drag(rows.header.label, 2)
    rows.moves.assert_called_once_with()


def test_a_move_with_the_button_up_moves_no_window(rows):
    header = rows.header
    header.setMouseTracking(True)
    for kind, x, held in ((QEvent.Type.MouseButtonPress, 50, LEFT), (QEvent.Type.MouseMove, 90, Qt.MouseButton.NoButton)):
        spot = QPointF(x, 5)
        QApplication.sendEvent(header, QMouseEvent(kind, spot, header.mapToGlobal(spot), LEFT, held, Qt.KeyboardModifier.NoModifier))
    rows.moves.assert_not_called()


def test_only_an_accepted_move_needs_the_mouse_up(rows):
    rows.moves.return_value = False
    _drag(rows.header.label, 10)
    rows.moves.assert_called_once_with()
    rows.mouse._release_button.assert_not_called()


def test_a_button_keeps_its_own_clicks_and_drags(rows):
    clicked = MagicMock()
    rows.header.button.clicked.connect(clicked)
    _drag(rows.header.button, 5)
    _double_click(rows.header.button)
    rows.moves.assert_not_called()
    rows.mouse._double_click.assert_not_called()
    assert clicked.called


def test_other_buttons_of_the_mouse_and_other_rows_do_nothing(rows):
    _drag(rows.header.label, 10, Qt.MouseButton.RightButton)
    _double_click(rows.header.label, Qt.MouseButton.RightButton)
    _drag(rows.tabs.label, 10)
    _double_click(rows.tabs.label)
    rows.moves.assert_not_called()
    rows.mouse._double_click.assert_not_called()

    rows.mouse.set_rows(HEIGHT, rows.header, rows.tabs)
    _drag(rows.tabs.label, 10)
    rows.moves.assert_called_once_with()


def test_a_double_click_on_the_empty_header_goes_to_the_system_setting(rows):
    _double_click(rows.header.label)
    rows.mouse._double_click.assert_called_once_with()
    rows.moves.assert_not_called()


def test_the_hand_can_still_move_in_the_second_click(rows):
    header = rows.header
    for kind, x in ((QEvent.Type.MouseButtonPress, 50), (QEvent.Type.MouseButtonDblClick, 50), (QEvent.Type.MouseMove, 80)):
        spot = QPointF(x, 5)
        QApplication.sendEvent(header, QMouseEvent(kind, spot, header.mapToGlobal(spot), LEFT, LEFT, Qt.KeyboardModifier.NoModifier))
    rows.mouse._double_click.assert_called_once_with()
    rows.moves.assert_not_called()


_APPKIT = r"""
import ctypes, json, os, sys
from PyQt6.QtCore import QEvent, QObject, Qt
from PyQt6.QtWidgets import QApplication, QDialog, QMainWindow, QVBoxLayout, QWidget
from negpy.desktop.view import mac_title_bar as bar
from negpy.desktop.view.mac_window import _objc, _send

app = QApplication(["x"])
height, other = (int(value) for value in os.environ["ROWS"].split())
pointer, ulong, out = ctypes.c_void_p, ctypes.c_ulong, {}


def hidden(widget):
    widget.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    widget.resize(900, 600)
    widget.show()
    app.processEvents()
    return _send(int(widget.winId()), "window")


def buttons(native):
    height, places = _send(native, "frame", restype=bar._Rect).height, []
    for index in range(3):
        button = _send(native, "standardWindowButton:", index, argtypes=(ulong,))
        bounds = _send(button, "bounds", restype=bar._Rect)
        box = _send(button, "convertRect:toView:", bounds, None, restype=bar._Rect, argtypes=(bar._Rect, pointer))
        places.append([box.x, box.x + box.width, height - box.y - box.height / 2])
    return places


def title():
    button = _send(native, "standardWindowButton:", 2, argtypes=(ulong,))
    views = _send(_send(_send(button, "superview"), "superview"), "subviews")
    line = [
        _send(view, "isHidden", restype=ctypes.c_bool)
        for view in (_send(views, "objectAtIndex:", i, argtypes=(ulong,)) for i in range(_send(views, "count", restype=ulong)))
        if b"Decoration" in _objc().object_getClassName(view)
    ]
    clear = _send(native, "titlebarAppearsTransparent", restype=ctypes.c_bool)
    return [_send(native, "titleVisibility", restype=ctypes.c_long) == 0, not clear, line == [False]]


usual = buttons(hidden(QDialog()))
window = QMainWindow()
bar.blend_title_bar(window)
header = QWidget()
window.setCentralWidget(header)
# A group that was a window for a moment, half below the window's bottom edge.
group, control = QWidget(), QWidget()
QVBoxLayout(group).setContentsMargins(0, 0, 0, 0)
group.layout().addWidget(control)
hidden(group)
group.setParent(header)
group.setGeometry(0, 560, 200, 80)
group.show()
bar.ignore_safe_area(window)
native = hidden(window)
out["a group at the bottom edge"] = control.height()
out["room"] = bar.fit_title_bar(window, height)
out["buttons"], out["title"] = buttons(native), title()
out["header"] = [header.y(), header.height() == window.height()]
bar.fit_title_bar(window, other)
out["buttons in the other row"] = [place[2] for place in buttons(native)]
bar.fit_title_bar(window, height)
window.setWindowTitle("Another name")
# Qt does not resize a window that is not on screen.
_send(native, "setContentSize:", bar._Point(1000, 700), restype=None, argtypes=(bar._Point,))
app.processEvents()
out["after a new title and size"] = [_send(native, "frame", restype=bar._Rect).height, buttons(native) == out["buttons"]]
out["a dialog keeps its title bar"] = buttons(hidden(QDialog(window))) == usual
bar.mark_unsaved(window, True)
out["unsaved"] = _send(native, "isDocumentEdited", restype=ctypes.c_bool)

QMainWindow.isFullScreen = lambda self: True
out["room in full screen"], out["title in full screen"] = bar.fit_title_bar(window, height), title()
center = _send(_objc().objc_getClass(b"NSNotificationCenter"), "defaultCenter")
name = b"NSWindowWillExitFullScreenNotification"
name = _send(_objc().objc_getClass(b"NSString"), "stringWithUTF8String:", name, argtypes=(ctypes.c_char_p,))
_send(center, "postNotificationName:object:", name, native, restype=None, argtypes=(pointer, pointer))
out["title on the way out"] = title()
del QMainWindow.isFullScreen
show_title, laid_out = bar._show_title, []
bar._show_title = lambda *a: laid_out.append(show_title(*a))
out["back"] = [bar.fit_title_bar(window, height) == out["room"], buttons(native) == out["buttons"], title()]
bar.fit_title_bar(window, height)
bar._show_title = show_title
out["laid out again once"] = len(laid_out)
QMainWindow.isFullScreen = lambda self: True
out["full screen again"] = [bar.fit_title_bar(window, height), title()]
del QMainWindow.isFullScreen
bar.fit_title_bar(window, height)


def click(kind, clicks):
    types = (ulong, bar._Point, ulong, ctypes.c_double, ctypes.c_long, pointer, ctypes.c_long, ctypes.c_long, ctypes.c_float)
    make = "mouseEventWithType:location:modifierFlags:timestamp:windowNumber:context:eventNumber:clickCount:pressure:"
    values = (kind, bar._Point(300, 670), 0, 0.0, _send(native, "windowNumber", restype=ctypes.c_long), None, 0, clicks, 1.0)
    return _send(_objc().objc_getClass(b"NSEvent"), make, *values, argtypes=types)


class Releases(QObject):
    count = 0

    def eventFilter(self, obj, event):
        self.count += obj is header and event.type() == QEvent.Type.MouseButtonRelease
        return False


releases = Releases()
app.installEventFilter(releases)
mouse = bar.TitleBarMouse(window, (header,))
_send(int(window.winId()), "mouseDown:", click(1, 1), restype=None, argtypes=(pointer,))
app.processEvents()
held = QApplication.mouseButtons() == Qt.MouseButton.LeftButton
mouse._release_button()
app.processEvents()
out["the button after a move"] = [held, QApplication.mouseButtons() == Qt.MouseButton.NoButton, releases.count]

before = _send(native, "frame", restype=bar._Rect).height
send = bar._send
bar._send = lambda receiver, selector, *a, **k: click(1, 2) if selector == "currentEvent" else send(receiver, selector, *a, **k)
mouse._double_click()
app.processEvents()
out["a double-click zooms"] = _send(native, "frame", restype=bar._Rect).height != before
bar._send = send

QMainWindow.isFullScreen = lambda self: True
second = QMainWindow()
bar.blend_title_bar(second)
native = hidden(second)
bar.fit_title_bar(second, height)
_send(center, "postNotificationName:object:", name, native, restype=None, argtypes=(pointer, pointer))
out["a window that starts in full screen"] = title()
print("OUT" + json.dumps(out))
sys.stdout.flush()
os._exit(0)
"""


@pytest.mark.skipif(sys.platform != "darwin", reason="AppKit")
@pytest.mark.parametrize(
    ("scale", "heights", "centers", "on_double_click"),
    [(1.0, (TOP_ROW_HEIGHT, TABS_HEIGHT), (24.0, 29.0), "Maximize"), (1.25, (TABS_HEIGHT, TOP_ROW_HEIGHT), (36.0, 30.0), "None")],
)
def test_appkit_lays_the_title_bar_out_in_the_top_row(scale, heights, centers, on_double_click):
    env = {**os.environ, "QT_QPA_PLATFORM": "cocoa", "QT_MAC_DISABLE_FOREGROUND_APPLICATION_TRANSFORM": "1"}
    env.update(QT_SCALE_FACTOR=str(scale), ROWS="{} {}".format(*heights))
    # AppKit reads its settings from the arguments of the process. The first keeps it from asking about an earlier crash.
    settings = ["-ApplePersistenceIgnoreState", "YES", "-AppleActionOnDoubleClick", on_double_click]
    ran = subprocess.run([sys.executable, "-c", _APPKIT, *settings], env=env, capture_output=True, text=True, timeout=60)
    lines = [line for line in ran.stdout.splitlines() if line.startswith("OUT")]
    assert lines, ran.stderr
    out = json.loads(lines[0][3:])

    places = out.pop("buttons")
    assert [place[2] for place in places] == [centers[0]] * 3
    assert out.pop("buttons in the other row") == [centers[1]] * 3
    assert out.pop("room") == ceil(places[-1][1] / scale)
    title, whole = [False, False, False], [True, True, True]
    assert out == {
        "title": title,
        "header": [0, True],
        "a group at the bottom edge": 80,
        "after a new title and size": [700.0, True],
        "a dialog keeps its title bar": True,
        "unsaved": True,
        "room in full screen": 0,
        "title in full screen": whole,
        "title on the way out": title,
        "back": [True, True, title],
        "laid out again once": 1,
        "full screen again": [0, whole],
        "the button after a move": [True, True, 1],
        "a double-click zooms": on_double_click == "Maximize",
        "a window that starts in full screen": title,
    }
