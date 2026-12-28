from unittest.mock import patch

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QWidget

import negpy.desktop.view.mac_window as mac_window


def test_paint_window_background_skips_offscreen_non_window_and_translucent(qapp):
    child_parent = QWidget()
    child = QWidget(child_parent)
    translucent = QWidget()
    translucent.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

    with patch.object(mac_window, "_objc") as objc_mock:
        mac_window.paint_window_background(child)
        mac_window.paint_window_background(translucent)
        with patch.object(mac_window, "sys") as sys_mock, patch.object(mac_window, "QGuiApplication") as gui_mock:
            sys_mock.platform = "darwin"
            gui_mock.platformName.return_value = "offscreen"
            top = QWidget()
            mac_window.paint_window_background(top)
        objc_mock.assert_not_called()


def test_paint_window_background_sets_retained_dark_aqua_and_is_idempotent_per_winid(qapp):
    mac_window._dark_aqua_appearance.cache_clear()
    calls: list[tuple[int, str]] = []

    class FakeObjC:
        def objc_getClass(self, name: bytes) -> int:
            return {b"NSString": 10, b"NSAppearance": 20, b"NSApplication": 30, b"NSColor": 40}[name]

    def fake_send(receiver: int, selector: str, *args, **kwargs):
        calls.append((receiver, selector))
        return {
            "stringWithUTF8String:": 101,
            "appearanceNamed:": 202,
            "retain": 202,
            "sharedApplication": 303,
            "window": 404,
            "colorWithSRGBRed:green:blue:alpha:": 505,
        }.get(selector, 0)

    top = QWidget()
    try:
        with (
            patch.object(mac_window, "sys") as sys_mock,
            patch.object(mac_window, "QGuiApplication") as gui_mock,
            patch.object(mac_window, "_objc", return_value=FakeObjC()),
            patch.object(mac_window, "_send", side_effect=fake_send),
            patch.object(top, "winId", return_value=999),
        ):
            sys_mock.platform = "darwin"
            gui_mock.platformName.return_value = "cocoa"
            mac_window.paint_window_background(top)
            first_count = len(calls)
            mac_window.paint_window_background(top)

        assert len(calls) == first_count, "same winId should not repaint"
        assert (202, "retain") in calls
        assert (303, "setAppearance:") in calls
        assert (404, "setAppearance:") in calls
        assert (404, "setBackgroundColor:") in calls
    finally:
        mac_window._dark_aqua_appearance.cache_clear()
