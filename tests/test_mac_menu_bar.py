"""The macOS menu bar: built on darwin only, dispatching through the shortcut manager.

The window stub carries exactly the surface MacMenuBar reaches for, so a rename in
MainWindow shows up here rather than at runtime on someone's Mac.
"""

import ctypes
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction, QKeySequence
from PyQt6.QtWidgets import QDialog, QMainWindow, QMenu, QWidget

from negpy.desktop.session import AppState
from negpy.desktop.view.mac_menu_bar import MacMenuBar, install_mac_menus
from negpy.desktop.view.shortcut_registry import REGISTRY, default_bindings, set_current_bindings
from negpy.desktop.view.window_menu import MENU_KEYS
from negpy.kernel.system.version import ISSUES_PAGE


class _FakeShortcuts:
    """Returns a handler only for real registry ids, so a typo in a menu item's action id
    raises while the bar is built."""

    def __init__(self):
        self.ran: list[str] = []

    def action_for(self, action_id: str):
        if action_id not in REGISTRY:
            return None
        return lambda: self.ran.append(action_id)

    def open_editor(self, parent=None) -> None:
        self.ran.append("open_editor")


class _State(SimpleNamespace):
    targets_page = None
    can_undo, can_redo = AppState.can_undo, AppState.can_redo


@pytest.fixture
def window(qapp):
    win = QMainWindow()
    win.setWindowTitle("NegPy")
    win.shortcut_manager = _FakeShortcuts()
    win.show_tutorial = MagicMock()
    # A frame is open with nothing to undo, redo or paste.
    win.state = _State(
        current_file_path="/roll/a.tif",
        uploaded_files=[{"path": "/roll/a.tif"}],
        selected_file_idx=0,
        selected_indices=[],
        undo_index=0,
        max_history_index=0,
        clipboard=None,
        compare_mode=False,
        hq_preview=False,
    )
    win.controller = MagicMock()
    win.controller.session.selection_is_open_frame.return_value = True
    win.controller.session.asset_model.rowCount.return_value = 1
    win.file_browser = MagicMock()
    win.light_table_active = MagicMock(return_value=False)
    win.film_strip_expanded = MagicMock(return_value=True)
    win.reference_pane = QWidget()
    win.drawer = QWidget()

    set_current_bindings(default_bindings())
    yield win
    win.close()
    win.deleteLater()


@pytest.fixture
def bar(window):
    return MacMenuBar(window)


def _items(menu: QMenu) -> list[QAction]:
    return [a for a in menu.actions() if not a.isSeparator()]


def _by_text(bar: MacMenuBar, text: str) -> QAction:
    for menu in (bar.file_menu, bar.edit_menu, bar.view_menu, bar.help_menu):
        for action in _items(menu):
            if action.text() == text:
                return action
    raise AssertionError(f"no menu item {text!r}")


def test_not_installed_off_macos(window):
    with patch("negpy.desktop.view.mac_menu_bar.sys.platform", "win32"):
        assert install_mac_menus(window) is None


def test_menus_are_in_apple_order(window):
    # Linux can have a libobjc too, one without the functions that turn AppKit's items off.
    with (
        patch("negpy.desktop.view.mac_menu_bar.sys.platform", "darwin"),
        patch("negpy.desktop.view.mac_menu_bar.disable_automatic_menu_items"),
    ):
        bar = install_mac_menus(window)

    assert [action.menu().title() for action in bar.actions()] == ["NegPy", "File", "Edit", "View", "Window", "Help"]


def test_bar_has_no_parent(bar, window):
    # A bar owned by the main window is only synced while that window is active, so the menus
    # dropped out of the bar whenever the live view or a floating panel took focus.
    assert bar.parent() is None
    assert window.findChild(MacMenuBar) is None


def test_every_item_dispatches_through_the_shortcut_manager(bar, window):
    # Ids are validated while the bar is built (a fake handler is only returned for real
    # registry ids), so reaching here at all proves every id exists.
    assert {action_id for _, action_id in bar._keyed} <= set(REGISTRY)

    _by_text(bar, "Keyboard Shortcuts…").trigger()
    assert window.shortcut_manager.ran == ["show_shortcuts"]


def test_non_registry_items_run_their_own_slot(bar, window):
    _by_text(bar, "Take the Tour").trigger()
    window.show_tutorial.assert_called_once()

    _by_text(bar, "Customize Shortcuts…").trigger()
    assert "open_editor" in window.shortcut_manager.ran


def test_only_command_combinations_become_key_equivalents(bar):
    # AppKit fires a menu key equivalent before Qt sees the event, so a bare "?" would trip
    # while typing into the search box and an Option combination would eat its character.
    assert _by_text(bar, "Keyboard Shortcuts…").shortcut().isEmpty()  # bound to "?"
    assert _by_text(bar, "Analysis Panel Guide…").shortcut().isEmpty()  # unbound
    assert bar.window_menu.act_minimize.shortcut() == QKeySequence(MENU_KEYS["minimize"])


def test_menu_keys_do_not_collide_with_the_registry(bar):
    # A native menu key equivalent outranks a QShortcut without firing activatedAmbiguously,
    # so a collision would kill a binding silently.
    reserved = list(MENU_KEYS.values())
    assert len({QKeySequence(k).toString() for k in reserved}) == len(reserved)

    taken = {QKeySequence(k) for k in reserved}
    clashes = [
        action_id
        for action_id, entry in REGISTRY.items()
        for key in ({entry.default_key, *(entry.platform_keys or ())} - {""})
        if QKeySequence(key) in taken
    ]
    assert clashes == []


def test_a_rebind_reaches_the_menu(bar):
    set_current_bindings({**default_bindings(), "show_shortcuts": "Ctrl+Shift+K", "show_analysis_help": "F8"})
    bar.sync_shortcuts()

    assert _by_text(bar, "Keyboard Shortcuts…").shortcut() == QKeySequence("Ctrl+Shift+K")
    # Rebound to a key the menu must not claim, so the item gives its key equivalent up.
    assert _by_text(bar, "Analysis Panel Guide…").shortcut().isEmpty()


def test_report_an_issue_opens_the_tracker(bar):
    opened = []
    with patch("negpy.desktop.view.mac_menu_bar.QDesktopServices.openUrl", side_effect=lambda url: opened.append(url.toString())):
        _by_text(bar, "Report an Issue…").trigger()

    assert opened == [ISSUES_PAGE]


def test_nothing_is_merged_into_the_application_menu(bar):
    # Qt's macOS heuristic moves "about"/"settings"/"quit"-looking items into the app menu.
    menus = [bar.file_menu, bar.edit_menu, bar.view_menu, bar.window_menu, bar.help_menu]
    roles = {a.menuRole() for menu in menus for a in _items(menu)}

    assert roles == {QAction.MenuRole.NoRole}


def _layout(menu: QMenu) -> list[str]:
    """Every item with its key, and "-" for a separator."""
    return ["-" if a.isSeparator() else " ".join(filter(None, (a.text(), a.shortcut().toString()))) for a in menu.actions()]


def test_file_edit_and_view_hold_their_items_and_keys(bar):
    redo = default_bindings()["redo"]
    bar.file_menu.aboutToShow.emit()
    assert _layout(bar.file_menu) == [
        "Add Files…",
        "Add Folder…",
        "Import Folder as a Roll…",
        "-",
        "Export Ctrl+E",
        "Contact Sheet…",
        "-",
        "Show in Finder",
        "Move to Trash…",
    ]
    assert _layout(bar.edit_menu) == [
        "Undo Ctrl+Z",
        f"Redo {redo}",
        "-",
        "Copy Settings Ctrl+C",
        "Copy Settings + Bounds Ctrl+Shift+C",
        "Paste Settings… Ctrl+V",
        "-",
        "Reset Settings",
        "-",
        "Find Frame or Roll Ctrl+F",
    ]
    assert _layout(bar.help_menu)[:3] == ["Find Control or Action… Ctrl+K", "-", "Take the Tour"]
    # The keys of Fit to Window, Zoom, Light Table and Reference View have no ⌘, so none shows.
    assert _layout(bar.view_menu) == [
        "Fit to Window",
        "Zoom 100%",
        "Zoom 200%",
        "-",
        "Before / After",
        "Light Table",
        "Reference View",
        "HQ Preview",
        "-",
        "Film Strip Ctrl+[",
        "Controls Ctrl+]",
        "-",
        f"Enter Full Screen {QKeySequence(MENU_KEYS['full_screen']).toString()}",
    ]


@pytest.fixture
def front(window, monkeypatch):
    """Puts a window in front, or None for a macOS file panel or another app."""

    def put(widget):
        monkeypatch.setattr("negpy.desktop.view.mac_menu_bar.QApplication.activeWindow", lambda: widget)

    return put


def test_each_item_runs_its_action(bar, window, front):
    front(window)
    window.state.undo_index, window.state.max_history_index, window.state.clipboard = 1, 2, object()
    ids = {
        "Import Folder as a Roll…": "import_roll",
        "Export": "export",
        "Contact Sheet…": "contact_sheet",
        "Show in Finder": "show_in_folder",
        "Move to Trash…": "move_to_trash",
        "Undo": "undo",
        "Redo": "redo",
        "Copy Settings": "copy",
        "Copy Settings + Bounds": "copy_with_bounds",
        "Paste Settings…": "paste",
        "Find Frame or Roll": "focus_search",
        "Find Control or Action…": "command_palette",
        "Fit to Window": "fit_view",
        "Zoom 100%": "zoom_100",
        "Zoom 200%": "zoom_200",
        "Light Table": "toggle_light_table",
        "Reference View": "toggle_reference",
        "HQ Preview": "toggle_hq",
        "Film Strip": "toggle_film_strip",
        "Controls": "toggle_right_panel",
    }
    for text in ids:
        _by_text(bar, text).trigger()
    assert window.shortcut_manager.ran == list(ids.values())

    _by_text(bar, "Add Files…").trigger()
    window.file_browser.prompt_add_files.assert_called_once_with()
    _by_text(bar, "Add Folder…").trigger()
    window.file_browser.prompt_add_folder.assert_called_once_with()
    _by_text(bar, "Before / After").trigger()
    window.controller.toggle_compare.assert_called_once_with()
    _by_text(bar, "Reset Settings").trigger()
    window.controller.session.reset_settings.assert_called_once_with()


def test_main_window_items_are_gray_while_another_window_is_in_front(bar, window, front):
    items = [a for menu in (bar.file_menu, bar.edit_menu, bar.view_menu) for a in _items(menu) if a is not bar.act_full_screen]
    window.state.undo_index, window.state.max_history_index, window.state.clipboard = 1, 2, object()
    front(window)
    bar.file_menu.aboutToShow.emit()
    assert all(a.isEnabled() for a in items)

    other = QDialog(window)
    for widget in (other, None):
        front(widget)
        bar.file_menu.aboutToShow.emit()
        assert not any(a.isEnabled() for a in items)
        _by_text(bar, "Undo").trigger()
    assert window.shortcut_manager.ran == []

    # A floating panel belongs to the main window, and a QShortcut works from it too.
    # Its parent is often a part of that window.
    sidebar = QWidget(window)
    panel = QWidget(sidebar, Qt.WindowType.Tool)
    front(panel)
    bar.file_menu.aboutToShow.emit()
    assert all(a.isEnabled() for a in items)


def test_the_items_follow_the_real_focus(bar, window, qapp):
    def is_on() -> bool:
        bar.file_menu.aboutToShow.emit()
        return _enabled(bar, "Export") == [True]

    window.show()
    window.activateWindow()
    qapp.processEvents()
    assert qapp.activeWindow() is window and is_on()

    dialog = QDialog(window)
    dialog.show()
    dialog.activateWindow()
    qapp.processEvents()
    assert qapp.activeWindow() is dialog and not is_on()

    dialog.close()
    window.activateWindow()
    qapp.processEvents()
    assert is_on()


def _enabled(bar, *texts) -> list[bool]:
    return [_by_text(bar, text).isEnabled() for text in texts]


def test_an_opening_menu_grays_what_has_nothing_to_do(bar, window, front):
    front(window)
    state = window.state
    bar.edit_menu.aboutToShow.emit()
    assert _enabled(bar, "Undo", "Redo", "Copy Settings", "Paste Settings…") == [False, False, True, False]

    # Closed again, every item is back on: other apps can run an item without opening its menu.
    bar.edit_menu.aboutToHide.emit()
    assert _enabled(bar, "Undo", "Redo", "Paste Settings…") == [True] * 3

    state.undo_index, state.max_history_index, state.clipboard = 1, 1, object()
    bar.edit_menu.aboutToShow.emit()
    assert _enabled(bar, "Undo", "Redo", "Paste Settings…") == [True, False, True]

    state.undo_index = 0
    bar.edit_menu.aboutToShow.emit()
    assert _enabled(bar, "Undo", "Redo") == [False, True]


def test_items_that_need_a_frame_are_gray_without_one(bar, window, front):
    front(window)
    on_frame = ["Export", "Show in Finder", "Move to Trash…", "Copy Settings", "Copy Settings + Bounds", "Reset Settings"]
    on_canvas = ["Fit to Window", "Zoom 100%", "Zoom 200%", "Before / After"]
    on_roll = ["Contact Sheet…", "Light Table"]
    always = [
        "Add Files…",
        "Add Folder…",
        "Import Folder as a Roll…",
        "Find Frame or Roll",
        "Find Control or Action…",
        "HQ Preview",
        "Film Strip",
        "Controls",
    ]
    window.state.clipboard = object()

    bar.file_menu.aboutToShow.emit()
    assert all(_enabled(bar, *on_frame, *on_canvas, *on_roll, *always, "Paste Settings…"))

    # The Light Table takes the canvas away; the frame is still open.
    window.light_table_active.return_value = True
    bar.view_menu.aboutToShow.emit()
    assert not any(_enabled(bar, *on_canvas)) and all(_enabled(bar, *on_frame, *on_roll, *always, "Reference View"))

    window.light_table_active.return_value = False
    window.state.current_file_path, window.state.selected_file_idx = None, -1
    bar.view_menu.aboutToShow.emit()
    assert not any(_enabled(bar, *on_frame, *on_canvas, "Paste Settings…", "Reference View"))
    assert all(_enabled(bar, *on_roll, *always))

    # An open pane can always be closed.
    window.reference_pane.show()
    bar.view_menu.aboutToShow.emit()
    assert _enabled(bar, "Reference View") == [True]

    window.state.uploaded_files = []
    window.controller.session.asset_model.rowCount.return_value = 0
    bar.view_menu.aboutToShow.emit()
    assert not any(_enabled(bar, *on_roll)) and all(_enabled(bar, *always))


def test_a_search_that_hides_the_open_frame_grays_what_acts_on_a_selection(bar, window, front):
    front(window)
    window.state.selected_file_idx = -1
    on_selection = ["Show in Finder", "Move to Trash…", "Reset Settings"]
    bar.file_menu.aboutToShow.emit()
    assert not any(_enabled(bar, *on_selection)) and all(_enabled(bar, "Export", "Copy Settings", "Contact Sheet…", "Light Table"))

    # A frame the search found is selected, and the hidden one is still open. Neither reset works then.
    window.state.selected_indices = [0]
    window.controller.session.selection_is_open_frame.return_value = False
    bar.file_menu.aboutToShow.emit()
    assert _enabled(bar, "Show in Finder", "Move to Trash…", "Reset 1 Frame…") == [False, True, False]

    window.controller.session.asset_model.rowCount.return_value = 0
    bar.file_menu.aboutToShow.emit()
    assert _enabled(bar, "Contact Sheet…", "Light Table") == [False, False]


def test_a_selected_frame_can_be_copied_with_none_open(bar, window, front):
    front(window)
    # Frames from a hot folder load without opening, and a Light Table click only selects one.
    window.state.current_file_path, window.state.selected_file_idx, window.state.selected_indices = None, -1, [0]
    window.controller.session.selection_is_open_frame.return_value = False
    bar.edit_menu.aboutToShow.emit()
    assert _enabled(bar, "Copy Settings", "Copy Settings + Bounds", "Reset 1 Frame…") == [True, True, False]


def test_undo_and_redo_are_gray_with_no_frame_open(bar, window, front):
    front(window)
    # Unload All keeps the counters.
    window.state.undo_index, window.state.max_history_index, window.state.current_file_path = 1, 2, None
    bar.edit_menu.aboutToShow.emit()
    assert _enabled(bar, "Undo", "Redo") == [False, False]


def test_reset_acts_on_the_selection_like_the_right_click_menu(bar, window, front):
    front(window)
    session = window.controller.session
    session.selection_is_open_frame.return_value = False
    window.state.uploaded_files, window.state.selected_indices = [{"path": f"/roll/{i}.tif"} for i in range(4)], [3]
    bar.edit_menu.aboutToShow.emit()
    assert _enabled(bar, "Show in Finder") == [False]
    window.controller.selection_is_hidden.return_value = True
    with patch("negpy.desktop.view.mac_menu_bar._reset_selected") as reset_selected:
        _by_text(bar, "Reset 1 Frame…").trigger()
    reset_selected.assert_not_called()
    window.controller.selection_is_hidden.return_value = False
    with patch("negpy.desktop.view.mac_menu_bar._reset_selected") as reset_selected:
        _by_text(bar, "Reset 1 Frame…").trigger()
    reset_selected.assert_called_once_with(window, window.controller)
    window.state.selected_indices = [0, 1, 3]
    bar.edit_menu.aboutToShow.emit()
    assert _enabled(bar, "Reset 3 Frames…") == [True]
    session.reset_settings.assert_not_called()

    session.selection_is_open_frame.return_value = True
    bar.edit_menu.aboutToShow.emit()
    _by_text(bar, "Reset Settings").trigger()
    session.reset_settings.assert_called_once_with()


def test_views_that_are_on_get_a_checkmark(bar, window, front):
    front(window)
    views = ["Before / After", "Light Table", "Reference View", "HQ Preview", "Film Strip", "Controls"]

    def checked() -> list[str]:
        bar.view_menu.aboutToShow.emit()
        return [text for text in views if _by_text(bar, text).isChecked()]

    assert checked() == ["Film Strip"]
    window.state.compare_mode = window.state.hq_preview = True
    window.light_table_active.return_value = True
    window.film_strip_expanded.return_value = False
    window.reference_pane.show()
    window.drawer.show()
    assert checked() == ["Before / After", "Light Table", "Reference View", "HQ Preview", "Controls"]

    # A click flips a checkable item by itself; an action that did nothing must not leave it so.
    _by_text(bar, "HQ Preview").trigger()
    assert "HQ Preview" in checked()


def _keys(bar) -> set[str]:
    """Every key the menus hold now, except those of the Window menu."""
    menus = (bar.file_menu, bar.edit_menu, bar.view_menu, bar.help_menu)
    return {a.shortcut().toString() for menu in menus for a in _items(menu)} - {""}


def test_items_have_their_keys_only_while_a_menu_is_open(bar, window, front):
    # With a key, AppKit runs the item late: ⌘C, the arrow key and ⌘V pressed in one go lose their order.
    front(window)
    full_screen = QKeySequence(MENU_KEYS["full_screen"]).toString()
    assert _keys(bar) == {full_screen}
    for menu in (bar.file_menu, bar.edit_menu, bar.view_menu, bar.help_menu):
        menu.aboutToShow.emit()
        assert {"Ctrl+Z", "Ctrl+C", "Ctrl+K", full_screen} < _keys(bar)
        menu.aboutToHide.emit()
        assert _keys(bar) == {full_screen}


@pytest.mark.parametrize("opens_first", [True, False])
def test_moving_along_the_bar_keeps_the_open_menu_as_it_is(bar, window, front, opens_first):
    front(window)
    bar.file_menu.aboutToShow.emit()
    steps = [bar.edit_menu.aboutToShow, bar.file_menu.aboutToHide]
    for step in steps if opens_first else reversed(steps):
        step.emit()
    assert _enabled(bar, "Undo", "Copy Settings") == [False, True] and "Ctrl+C" in _keys(bar)


def test_the_picked_item_runs_after_its_menu_closed(bar, window, front):
    front(window)
    bar.edit_menu.aboutToShow.emit()
    bar.edit_menu.aboutToHide.emit()
    _by_text(bar, "Copy Settings").trigger()
    assert window.shortcut_manager.ran == ["copy"]


def test_before_after_never_takes_a_key(bar):
    # Held, its key shows the comparison until release, which a menu item cannot tell.
    set_current_bindings({**default_bindings(), "toggle_compare": "Ctrl+B", "toggle_hq": "Ctrl+J"})
    bar.view_menu.aboutToShow.emit()
    assert _by_text(bar, "Before / After").shortcut().isEmpty()
    assert _by_text(bar, "HQ Preview").shortcut() == QKeySequence("Ctrl+J")


def test_full_screen_is_in_view_and_nowhere_else(bar):
    texts = [a.text() for menu in (bar.file_menu, bar.edit_menu, bar.view_menu, bar.window_menu, bar.help_menu) for a in _items(menu)]
    assert [t for t in texts if "Full Screen" in t] == ["Enter Full Screen"]
    assert bar.act_full_screen in bar.view_menu.actions()


def test_full_screen_names_what_it_does(bar, window):
    window.show()
    window.showFullScreen()
    bar.view_menu.aboutToShow.emit()
    assert window.isFullScreen() and bar.act_full_screen.text() == "Exit Full Screen"

    window.showNormal()
    bar.view_menu.aboutToShow.emit()
    assert not window.isFullScreen() and bar.act_full_screen.text() == "Enter Full Screen"


def test_full_screen_toggles_main_window_and_preserves_maximized_state(bar, window, front):
    window.show()
    window.showMaximized()
    # Even when a floating utility window has focus, ⌃⌘F toggles the main window.
    panel = QWidget()
    panel.setWindowTitle("Controls")
    panel.show()
    front(panel)
    try:
        bar.act_full_screen.trigger()
        assert window.isFullScreen()
        assert not panel.isFullScreen()

        bar.act_full_screen.trigger()
        assert not window.isFullScreen()
        assert window.isMaximized()
    finally:
        panel.close()


def test_full_screen_waits_for_a_modal_dialog(bar, window, front, monkeypatch, qapp):
    window.show()
    modal = QWidget()
    monkeypatch.setattr("negpy.desktop.view.mac_menu_bar.QApplication.activeModalWidget", lambda: modal)
    front(modal)

    # Its key can arrive with the menu closed, when the item is on.
    assert bar.act_full_screen.isEnabled()
    bar.act_full_screen.trigger()
    assert not window.isFullScreen()

    bar.view_menu.aboutToShow.emit()
    assert not bar.act_full_screen.isEnabled()
    # Closed again, the key must not stay off: this item has no QShortcut behind it.
    bar.view_menu.aboutToHide.emit()
    qapp.processEvents()
    assert bar.act_full_screen.isEnabled()


def test_full_screen_is_gray_while_the_window_is_minimized(bar, window, front):
    window.show()
    window.showMinimized()
    front(None)
    bar.act_full_screen.trigger()
    assert not window.isFullScreen()
    bar.view_menu.aboutToShow.emit()
    assert not bar.act_full_screen.isEnabled()


def test_appkit_is_set_up_around_the_bar(window):
    # AppKit reads its settings once, when it first gets the menus. Its window menu comes with the bar.
    calls = MagicMock()
    names = ("disable_automatic_menu_items", "keep_menu_keys_as_bound", "MacMenuBar", "add_globe_full_screen_key")
    with (
        patch("negpy.desktop.view.mac_menu_bar.sys.platform", "darwin"),
        patch.multiple("negpy.desktop.view.mac_menu_bar", **{name: getattr(calls, name) for name in names}),
    ):
        install_mac_menus(window)
    assert [call[0] for call in calls.mock_calls] == list(names)


@pytest.mark.skipif(sys.platform != "darwin", reason="AppKit")
@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("NSFullScreenMenuItemEverywhere", False),
        ("NSAutoFillSystemInsertMenuEnabled", False),
        ("NSDisabledDictationMenuItem", True),
        ("NSDisabledCharacterPaletteMenuItem", True),
    ],
)
def test_the_menu_settings_reach_appkit(name, expected):
    from negpy.desktop.view.mac_window import _objc, _send, disable_automatic_menu_items

    disable_automatic_menu_items()
    lib = _objc()
    assert lib is not None
    key = _send(lib.objc_getClass(b"NSString"), "stringWithUTF8String:", name.encode(), argtypes=(ctypes.c_char_p,))
    defaults = _send(lib.objc_getClass(b"NSUserDefaults"), "standardUserDefaults")
    value = _send(defaults, "objectForKey:", key, argtypes=(ctypes.c_void_p,))
    assert value and _send(value, "boolValue", restype=ctypes.c_bool) is expected
