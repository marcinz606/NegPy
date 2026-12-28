"""What NegPy asks of AppKit directly: the window background, and no menu items of its own.

The background takes the theme's base color. At a fractional device pixel ratio a partial
repaint leaves device pixels unpainted, and they show the NSWindow background as hairlines."""

import ctypes
import ctypes.util
import platform
import sys
from functools import cache
from typing import Optional

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QGuiApplication
from PyQt6.QtWidgets import QWidget

from negpy.desktop.view.styles.theme import THEME

# The native window id the background was set for; Qt makes a new one when it recreates the window.
_PAINTED_FOR = "_negpy_ns_background"

# The settings that keep AppKit's own items out: a second Enter Full Screen in View, and three items
# for writing text in Edit.
_AUTOMATIC_MENU_ITEMS = {
    "NSFullScreenMenuItemEverywhere": False,
    "NSAutoFillSystemInsertMenuEnabled": False,
    "NSDisabledDictationMenuItem": True,
    "NSDisabledCharacterPaletteMenuItem": True,
}


# AppKit calls it for as long as the app runs, so it must never be collected.
_answer_no = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(lambda *_args: False)

# NSEventModifierFlagFunction, the Globe key
_FUNCTION_KEY = 1 << 23


@cache
def _objc() -> Optional[ctypes.CDLL]:
    path = ctypes.util.find_library("objc")
    if not path:
        return None
    lib = ctypes.cdll.LoadLibrary(path)
    lib.objc_getClass.restype = ctypes.c_void_p
    lib.sel_registerName.restype = ctypes.c_void_p
    return lib


@cache
def _msg_send(restype, *argtypes):
    """objc_msgSend typed for one signature, which arm64 needs to pass doubles in the float registers."""
    lib = _objc()
    assert lib is not None
    # On Intel, a struct too large for two registers comes back through a second entry point.
    large = restype is not None and issubclass(restype, ctypes.Structure) and ctypes.sizeof(restype) > 16
    send = lib.objc_msgSend_stret if large and platform.machine() == "x86_64" else lib.objc_msgSend
    address = ctypes.cast(send, ctypes.c_void_p).value
    return ctypes.CFUNCTYPE(restype, ctypes.c_void_p, ctypes.c_void_p, *argtypes)(address)


def _send(receiver: int, selector: str, *args, restype=ctypes.c_void_p, argtypes=()):
    lib = _objc()
    assert lib is not None
    return _msg_send(restype, *argtypes)(receiver, lib.sel_registerName(selector.encode()), *args)


@cache
def _dark_aqua_appearance() -> int:
    lib = _objc()
    if lib is None:
        return 0
    name = _send(
        lib.objc_getClass(b"NSString"),
        "stringWithUTF8String:",
        b"NSAppearanceNameDarkAqua",
        argtypes=(ctypes.c_char_p,),
    )
    if not name:
        return 0
    appearance = _send(lib.objc_getClass(b"NSAppearance"), "appearanceNamed:", name, argtypes=(ctypes.c_void_p,))
    if appearance:
        _send(appearance, "retain")
        ns_app = _send(lib.objc_getClass(b"NSApplication"), "sharedApplication")
        if ns_app:
            _send(ns_app, "setAppearance:", appearance, restype=None, argtypes=(ctypes.c_void_p,))
    return int(appearance or 0)


def paint_window_background(widget: QWidget) -> None:
    """Give a top-level widget's NSWindow DarkAqua appearance and the theme's base color.
    A translucent window keeps the clear background Qt gives it."""
    if (
        sys.platform != "darwin"
        or QGuiApplication.platformName() != "cocoa"
        or not widget.isWindow()
        or widget.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    ):
        return
    lib = _objc()
    if lib is None:
        return
    native = int(widget.winId())
    if widget.property(_PAINTED_FOR) == native:
        return
    window = _send(native, "window")
    if not window:
        return
    appearance = _dark_aqua_appearance()
    if appearance:
        _send(window, "setAppearance:", appearance, restype=None, argtypes=(ctypes.c_void_p,))
    color = QColor(THEME.bg_dark)
    ns_color = _send(
        lib.objc_getClass(b"NSColor"),
        "colorWithSRGBRed:green:blue:alpha:",
        color.redF(),
        color.greenF(),
        color.blueF(),
        1.0,
        argtypes=(ctypes.c_double,) * 4,
    )
    _send(window, "setBackgroundColor:", ns_color, restype=None, argtypes=(ctypes.c_void_p,))
    widget.setProperty(_PAINTED_FOR, native)


def disable_automatic_menu_items() -> None:
    """Stop AppKit from adding ``_AUTOMATIC_MENU_ITEMS`` to the menu bar. The settings last for this
    process only and are not written to the user's defaults."""
    lib = _objc()
    if sys.platform != "darwin" or lib is None:
        return
    pointer = ctypes.c_void_p
    defaults = _send(lib.objc_getClass(b"NSUserDefaults"), "standardUserDefaults")
    for name, value in _AUTOMATIC_MENU_ITEMS.items():
        key = _send(lib.objc_getClass(b"NSString"), "stringWithUTF8String:", name.encode(), argtypes=(ctypes.c_char_p,))
        number = _send(lib.objc_getClass(b"NSNumber"), "numberWithBool:", value, argtypes=(ctypes.c_bool,))
        setting = _send(lib.objc_getClass(b"NSDictionary"), "dictionaryWithObject:forKey:", number, key, argtypes=(pointer, pointer))
        _send(defaults, "registerDefaults:", setting, restype=None, argtypes=(pointer,))


def keep_menu_keys_as_bound() -> None:
    """Show each menu key as NegPy binds it. On a German keyboard AppKit turns ⌘[ into ⌘Ö, which runs nothing."""
    lib = _objc()
    if QGuiApplication.platformName() != "cocoa" or lib is None:
        return
    delegate = _send(_send(lib.objc_getClass(b"NSApplication"), "sharedApplication"), "delegate")
    if not delegate:
        return
    lib.object_getClass.restype = ctypes.c_void_p
    lib.object_getClass.argtypes = [ctypes.c_void_p]
    lib.class_addMethod.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p]
    selector = lib.sel_registerName(b"applicationShouldAutomaticallyLocalizeKeyEquivalents:")
    lib.class_addMethod(lib.object_getClass(delegate), selector, ctypes.cast(_answer_no, ctypes.c_void_p), b"B@:@")


def add_globe_full_screen_key() -> None:
    """Keep Globe+F, which came with AppKit's own Enter Full Screen. A Qt shortcut has no Globe key, so
    a hidden item in AppKit's window menu holds it."""
    lib = _objc()
    if QGuiApplication.platformName() != "cocoa" or lib is None:
        return
    pointer = ctypes.c_void_p
    menu = _send(_send(lib.objc_getClass(b"NSApplication"), "sharedApplication"), "windowsMenu")
    if not menu:
        return
    string = lib.objc_getClass(b"NSString")
    title, key = (_send(string, "stringWithUTF8String:", text, argtypes=(ctypes.c_char_p,)) for text in (b"Enter Full Screen", b"f"))
    item = _send(
        _send(lib.objc_getClass(b"NSMenuItem"), "alloc"),
        "initWithTitle:action:keyEquivalent:",
        title,
        lib.sel_registerName(b"toggleFullScreen:"),
        key,
        argtypes=(pointer, pointer, pointer),
    )
    _send(item, "setKeyEquivalentModifierMask:", _FUNCTION_KEY, restype=None, argtypes=(ctypes.c_ulong,))
    _send(item, "setHidden:", True, restype=None, argtypes=(ctypes.c_bool,))
    _send(item, "setAllowsKeyEquivalentWhenHidden:", True, restype=None, argtypes=(ctypes.c_bool,))
    _send(menu, "addItem:", item, restype=None, argtypes=(pointer,))
    _send(item, "release", restype=None)
