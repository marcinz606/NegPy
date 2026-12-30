"""The main window's title bar on a Mac. It is as tall as the window's top row and draws nothing, so that row
is the title bar and the window's three buttons lie on it. On Windows and Linux every call does nothing."""

import ctypes
from functools import cache
from math import ceil
from typing import Iterable

from PyQt6.QtCore import QEvent, QObject, QPointF, Qt, QTimer
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtWidgets import QWidget

from negpy.desktop.view.mac_window import _objc, _send

_BLENDED = Qt.WindowType.ExpandedClientAreaHint | Qt.WindowType.NoTitleBarBackgroundHint

_POINTER = ctypes.c_void_p
_FULL_SCREEN = 1 << 14  # NSWindowStyleMaskFullScreen
_ZOOM_BUTTON = 2  # NSWindowZoomButton
_LEFT_MOUSE_UP = 2  # NSEventTypeLeftMouseUp
_TITLE_VISIBLE, _TITLE_HIDDEN = 0, 1

# How far the pointer goes with the button down before the window follows it. A double-click may shake less.
_DRAG_START = 3


class _Point(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]


class _Rect(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double), ("width", ctypes.c_double), ("height", ctypes.c_double)]


# NSWindow: the height of its title bar, in points
_heights: dict[int, float] = {}
# The windows whose title bar AppKit has laid out for that height, or for full screen
_laid_out: set[int] = set()
# AppKit calls these for as long as the app runs, so they must never be collected.
_methods: list = []


def _height_of(frame: int) -> float | None:
    """The height NegPy set for the window of *frame*. None leaves the choice to AppKit, as in full screen."""
    window = _send(frame, "window") if _heights else None
    height = _heights.get(window or 0)
    if height is None or _send(window, "styleMask", restype=ctypes.c_ulong) & _FULL_SCREEN:
        return None
    return height


@cache
def _set_up() -> bool:
    """Have AppKit ask _height_of for each title bar's height, and put the three buttons in its middle.
    False where this macOS lacks one of the two methods; the window then keeps the usual title bar."""
    lib = _objc()
    if lib is None:
        return False
    for function in (lib.class_getInstanceMethod, lib.class_getMethodImplementation, lib.class_replaceMethod):
        function.restype = _POINTER
    lib.class_getInstanceMethod.argtypes = lib.class_getMethodImplementation.argtypes = [_POINTER, _POINTER]
    lib.class_replaceMethod.argtypes = [_POINTER, _POINTER, _POINTER, ctypes.c_char_p]
    lib.method_getTypeEncoding.restype = ctypes.c_char_p
    lib.method_getTypeEncoding.argtypes = [_POINTER]

    frame_class = lib.objc_getClass(b"NSThemeFrame")
    wanted = (
        (b"_titlebarHeight", ctypes.c_double, lambda height: height),
        (b"_shouldCenterTrafficLights", ctypes.c_bool, lambda _height: True),
    )
    found = []
    for name, result, answer in wanted:
        selector = lib.sel_registerName(name)
        method = lib.class_getInstanceMethod(frame_class, selector) if frame_class else None
        if not method:
            return False
        found.append((selector, lib.method_getTypeEncoding(method), result, answer))
    for selector, encoding, result, answer in found:
        kind = ctypes.CFUNCTYPE(result, _POINTER, _POINTER)
        original = kind(lib.class_getMethodImplementation(frame_class, selector))

        def ask(frame, command, original=original, answer=answer):
            height = _height_of(frame)
            return original(frame, command) if height is None else answer(height)

        replacement = kind(ask)
        _methods.extend((original, replacement))
        lib.class_replaceMethod(frame_class, selector, ctypes.cast(replacement, _POINTER), encoding)
    return True


def blend_title_bar(window: QWidget) -> None:
    """Let the content of *window* fill its title bar. Call it before Qt makes the native window."""
    if QGuiApplication.platformName() != "cocoa" or not _set_up():
        return
    window.setWindowFlags(window.windowFlags() | _BLENDED)
    # Qt would start the content below the title bar.
    window.setAttribute(Qt.WidgetAttribute.WA_ContentsMarginsRespectsSafeArea, False)


def has_blended_title_bar(window: QWidget) -> bool:
    return bool(window.windowFlags() & Qt.WindowType.ExpandedClientAreaHint)


def ignore_safe_area(window: QWidget) -> None:
    """Call it when the content of *window* is there. Qt also keeps the layout of a widget clear of the title bar
    when that widget was shown before it got its parent. Below the window's bottom edge it then has no height left."""
    if not has_blended_title_bar(window):
        return
    for widget in window.findChildren(QWidget):
        if widget.testAttribute(Qt.WidgetAttribute.WA_ContentsMarginsRespectsSafeArea):
            widget.setAttribute(Qt.WidgetAttribute.WA_ContentsMarginsRespectsSafeArea, False)


def fit_title_bar(window: QWidget, height: int) -> int:
    """Make the title bar of *window* as tall as *height*. Returns the width its three buttons take at the
    left; 0 in full screen, where macOS slides its usual title bar in over the top row."""
    handle = window.windowHandle()
    if handle is None or not has_blended_title_bar(window):
        return 0
    native = _send(int(window.winId()), "window")
    if not native:
        return 0
    # NegPy's own interface scale is in Qt's pixel ratio, but not in the screen's.
    scale = window.devicePixelRatioF() / _send(native, "backingScaleFactor", restype=ctypes.c_double)
    blended = not window.isFullScreen()
    visibility = _TITLE_HIDDEN if blended else _TITLE_VISIBLE
    # Qt sets the background again from this at each end of full screen.
    handle.setFlag(Qt.WindowType.NoTitleBarBackgroundHint, blended)
    if (
        native not in _laid_out
        or _heights.get(native) != height * scale
        or _send(native, "titleVisibility", restype=ctypes.c_long) != visibility
    ):
        if native not in _heights:
            _watch_full_screen(native)
        _heights.clear()
        _heights[native] = height * scale
        _show_title(native, not blended)
        _laid_out.add(native)
    button = _send(native, "standardWindowButton:", _ZOOM_BUTTON, argtypes=(ctypes.c_ulong,)) if blended else None
    if not button:
        return 0
    frame = _send(button, "frame", restype=_Rect)
    return ceil((frame.x + frame.width) / scale)


def _show_title(native: int, shown: bool) -> None:
    """Show or hide the title and the light line AppKit draws along the top edge of a dark window."""
    # A change is what makes AppKit lay the title bar out again.
    for visibility in (_TITLE_HIDDEN, _TITLE_VISIBLE) if shown else (_TITLE_VISIBLE, _TITLE_HIDDEN):
        _send(native, "setTitleVisibility:", visibility, restype=None, argtypes=(ctypes.c_long,))
    lib = _objc()
    button = _send(native, "standardWindowButton:", _ZOOM_BUTTON, argtypes=(ctypes.c_ulong,))
    if lib is None or not button:
        return
    lib.object_getClassName.restype = ctypes.c_char_p
    lib.object_getClassName.argtypes = [_POINTER]
    views = _send(_send(_send(button, "superview"), "superview"), "subviews")
    for index in range(_send(views, "count", restype=ctypes.c_ulong) if views else 0):
        view = _send(views, "objectAtIndex:", index, argtypes=(ctypes.c_ulong,))
        if b"TitlebarDecorationView" in lib.object_getClassName(view):
            _send(view, "setHidden:", not shown, restype=None, argtypes=(ctypes.c_bool,))


@ctypes.CFUNCTYPE(None, _POINTER, _POINTER, _POINTER)
def _leaves_full_screen(_frame, _command, notification) -> None:
    """Qt reports the change once the animation is over; without this the usual title bar covers the top row until then."""
    native = _send(notification, "object")
    if native in _heights:
        _laid_out.clear()  # The window still counts as in full screen, so its bar has the usual height until fit_title_bar.
        _send(native, "setTitlebarAppearsTransparent:", True, restype=None, argtypes=(ctypes.c_bool,))
        _show_title(native, False)


def _watch_full_screen(native: int) -> None:
    lib = _objc()
    assert lib is not None
    frame = _send(_send(native, "contentView"), "superview")
    selector = lib.sel_registerName(b"negpyLeavesFullScreen:")
    lib.class_addMethod.argtypes = [_POINTER, _POINTER, _POINTER, ctypes.c_char_p]
    lib.class_addMethod(lib.objc_getClass(b"NSThemeFrame"), selector, ctypes.cast(_leaves_full_screen, _POINTER), b"v@:@")
    name = _send(
        lib.objc_getClass(b"NSString"),
        "stringWithUTF8String:",
        b"NSWindowWillExitFullScreenNotification",
        argtypes=(ctypes.c_char_p,),
    )
    center = _send(lib.objc_getClass(b"NSNotificationCenter"), "defaultCenter")
    _send(center, "addObserver:selector:name:object:", frame, selector, name, native, restype=None, argtypes=(_POINTER,) * 4)


def mark_unsaved(window: QWidget, unsaved: bool) -> None:
    """The dot in the close button. It stands in for the one in the title, which a blended title bar hides."""
    if window.windowHandle() is not None and has_blended_title_bar(window):
        native = _send(int(window.winId()), "window")
        if native:
            _send(native, "setDocumentEdited:", unsaved, restype=None, argtypes=(ctypes.c_bool,))


class TitleBarMouse(QObject):
    """On the empty parts of the rows in the title bar, a drag moves the window, and a double-click does
    what System Settings has for a title bar."""

    def __init__(self, window: QWidget, rows: Iterable[QWidget]) -> None:
        super().__init__(window)
        self._window = window
        self._height = 0
        self._rows: tuple[QWidget, ...] = ()
        self._pressed: QPointF | None = None
        for row in rows:
            row.installEventFilter(self)

    def set_rows(self, height: int, *rows: QWidget) -> None:
        """The rows that lie in the title bar now, and its height. A row can reach further down."""
        self._height, self._rows = height, rows

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        kind = event.type()
        if kind == QEvent.Type.MouseMove:
            if self._pressed is None or not event.buttons() & Qt.MouseButton.LeftButton:
                return False
            if (event.globalPosition() - self._pressed).manhattanLength() >= _DRAG_START:
                self._pressed = None
                self._move_window()
            return True
        if kind not in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease, QEvent.Type.MouseButtonDblClick):
            return False
        self._pressed = None
        if kind == QEvent.Type.MouseButtonRelease or event.button() != Qt.MouseButton.LeftButton:
            return False
        if obj not in self._rows or event.position().y() >= self._height:
            return False
        if kind == QEvent.Type.MouseButtonPress:
            self._pressed = event.globalPosition()
        else:
            self._double_click()
        return True

    def _move_window(self) -> None:
        handle = self._window.windowHandle()
        if handle is not None and handle.startSystemMove():
            QTimer.singleShot(0, self._release_button)

    def _release_button(self) -> None:
        """macOS keeps the mouse up that ends the drag, and Qt would count the button as down until the next click."""
        lib = _objc()
        view = int(self._window.winId())
        native = _send(view, "window")
        if lib is None or not native:
            return
        event = _send(
            lib.objc_getClass(b"NSEvent"),
            "mouseEventWithType:location:modifierFlags:timestamp:windowNumber:context:eventNumber:clickCount:pressure:",
            _LEFT_MOUSE_UP,
            _send(native, "mouseLocationOutsideOfEventStream", restype=_Point),
            0,
            0.0,
            _send(native, "windowNumber", restype=ctypes.c_long),
            None,
            0,
            1,
            0.0,
            argtypes=(
                ctypes.c_ulong,
                _Point,
                ctypes.c_ulong,
                ctypes.c_double,
                ctypes.c_long,
                _POINTER,
                ctypes.c_long,
                ctypes.c_long,
                ctypes.c_float,
            ),
        )
        _send(view, "mouseUp:", event, restype=None, argtypes=(_POINTER,))

    def _double_click(self) -> None:
        lib = _objc()
        native = _send(int(self._window.winId()), "window")
        if lib is None or not native:
            return
        frame = _send(_send(native, "contentView"), "superview")
        own = "_handlePossibleDoubleClickForEvent:"
        knows = _send(frame, "respondsToSelector:", lib.sel_registerName(own.encode()), restype=ctypes.c_bool, argtypes=(_POINTER,))
        if knows:
            click = _send(_send(lib.objc_getClass(b"NSApplication"), "sharedApplication"), "currentEvent")
            _send(frame, own, click, restype=ctypes.c_bool, argtypes=(_POINTER,))
        else:
            _send(native, "performZoom:", None, restype=None, argtypes=(_POINTER,))
