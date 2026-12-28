"""Esc while typing: it leaves the box before it closes a view or cancels a tool."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QCompleter,
    QDoubleSpinBox,
    QLineEdit,
    QMainWindow,
    QPlainTextEdit,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from conftest import FakeRepo
from negpy.desktop.session import ToolMode
from negpy.desktop.view.keyboard_shortcuts import ShortcutManager, _context_cancel
from negpy.desktop.view.sidebar.library_tree import LibraryTree
from negpy.desktop.view.widgets.saved_line_edit import SavedLineEdit


@pytest.fixture
def window(qapp):
    win = QMainWindow()
    win.setCentralWidget(QWidget())
    layout = QVBoxLayout(win.centralWidget())
    overlay, light_table = QWidget(), QWidget()
    overlay.cancel_in_progress = lambda: False
    layout.addWidget(overlay)
    layout.addWidget(light_table)
    win.light_table_active = lambda: False
    win.file_browser = SimpleNamespace(search_input=QLineEdit(), light_table_view=light_table)
    win.right_panel = SimpleNamespace(library_tree=SimpleNamespace(filter_input=QLineEdit()))
    win.leave_search = MagicMock()
    win.set_light_table = MagicMock()
    win.canvas = SimpleNamespace(overlay=overlay)
    state = MagicMock(active_tool=ToolMode.CROP_MANUAL)
    for view in (
        "test_strip test_strip_pending pick_better pick_better_pending negative_peek average_peek embedded_peek flatfield_peek flat_peek"
        " export_size_view compare_mode compare_hold grain_focuser zone_pins zones_overlay"
    ).split():
        setattr(state, view, False)
    state.zone_arm_target = None
    win.controller = MagicMock(state=state)
    manager = ShortcutManager.__new__(ShortcutManager)
    manager.window, manager.key_hold = win, MagicMock()
    escape = manager._build_held_actions()["cancel_tool"]
    QShortcut(QKeySequence("Esc"), win).activated.connect(lambda: escape(Qt.Key.Key_Escape))
    yield win
    win.close()
    win.deleteLater()


def _type_in(window: QMainWindow, box: QWidget, text: str) -> None:
    window.centralWidget().layout().addWidget(box)
    window.show()
    window.activateWindow()
    QApplication.processEvents()
    box.setFocus()
    # QTest aborts the whole run when it is given no widget.
    assert QApplication.focusWidget() is not None
    QTest.keyClicks(QApplication.focusWidget(), text)


def _press_escape(window: QMainWindow) -> None:
    QTest.keyClick(QApplication.focusWidget() or window, Qt.Key.Key_Escape)


def _editable_combo() -> QComboBox:
    combo = QComboBox()
    combo.setEditable(True)
    return combo


@pytest.mark.parametrize("make", [QLineEdit, QTextEdit, QPlainTextEdit, _editable_combo])
def test_the_first_escape_only_leaves_a_text_box(window, make):
    box = make()
    _type_in(window, box, "portra")
    _press_escape(window)
    assert QApplication.focusWidget() is window.canvas.overlay
    window.controller.revert_active_tool.assert_not_called()
    text = {QComboBox: "currentText", QLineEdit: "text"}.get(type(box), "toPlainText")
    assert getattr(box, text)() == "portra"

    _press_escape(window)
    window.controller.revert_active_tool.assert_called_once_with()


def test_escape_ends_the_film_strip_search(window):
    _type_in(window, window.file_browser.search_input, "zzz")
    _press_escape(window)
    assert QApplication.focusWidget() is window.canvas.overlay
    window.leave_search.assert_called_once_with()
    window.controller.revert_active_tool.assert_not_called()


def test_escape_closes_the_roll_filter_then_cancels_the_tool(window):
    controller = MagicMock()
    controller.session.repo = FakeRepo()
    controller.removed_frame_count.return_value = 0
    tree = window.right_panel.library_tree = LibraryTree(controller)
    window.centralWidget().layout().addWidget(tree)
    tree.tree.show()
    tree.filter_btn.setEnabled(True)
    tree.filter_btn.setChecked(True)
    _type_in(window, tree.filter_input, "zzz")
    _press_escape(window)
    assert QApplication.focusWidget() is window.canvas.overlay
    assert tree.filter_input.isHidden() and tree.filter_input.text() == ""
    window.controller.revert_active_tool.assert_not_called()

    _press_escape(window)
    window.controller.revert_active_tool.assert_called_once_with()


def test_escape_clears_any_other_filter_box(window):
    box = QLineEdit()
    box.setClearButtonEnabled(True)
    _type_in(window, box, "zzz")
    _press_escape(window)
    assert QApplication.focusWidget() is window.canvas.overlay and box.text() == ""
    window.leave_search.assert_not_called()
    window.controller.revert_active_tool.assert_not_called()


def test_escape_in_a_number_box_cancels_the_tool_too(window):
    # A slider keeps the focus after Enter, so a second Esc would be needed to cancel a crop.
    box = QDoubleSpinBox()
    order: list = []
    box.editingFinished.connect(lambda: order.append(box.value()))
    window.controller.revert_active_tool.side_effect = lambda: order.append("cancel")
    _type_in(window, box, "")
    box.selectAll()
    QTest.keyClicks(box, "3")
    order.clear()
    _press_escape(window)
    # The typed number commits first, so the canceled tool takes it back.
    assert order == [3.0, "cancel"]
    assert QApplication.focusWidget() is window.canvas.overlay


def test_escape_with_a_list_focused_cancels_the_tool(window):
    box = QComboBox()
    box.addItems(["a", "b"])
    box.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    _type_in(window, box, "")
    _press_escape(window)
    assert QApplication.focusWidget() is box
    window.controller.revert_active_tool.assert_called_once_with()


def test_escape_in_the_light_table_hands_the_keys_to_the_grid(window):
    window.light_table_active = lambda: True
    _type_in(window, window.file_browser.search_input, "zzz")
    _press_escape(window)
    assert QApplication.focusWidget() is window.file_browser.light_table_view
    window.set_light_table.assert_not_called()


def test_escape_closes_an_open_list_of_suggestions_first(window):
    box = QLineEdit()
    box.setCompleter(QCompleter(["portra", "provia"]))
    _type_in(window, box, "p")
    popup = box.completer().popup()
    assert popup.isVisible()
    QTest.keyClick(popup.windowHandle(), Qt.Key.Key_Escape)
    assert not popup.isVisible()
    assert box.text() == "p" and window.focusWidget() is box
    window.controller.revert_active_tool.assert_not_called()


def test_escape_leaves_a_box_that_saves_without_saving(window):
    box = SavedLineEdit("Kyoto")
    saved: list = []
    box.editingFinished.connect(lambda: saved.append(box.text()))
    box.typing_canceled.connect(lambda: box.setText("Kyoto"))
    _type_in(window, box, "48.85, 2")
    _press_escape(window)
    assert QApplication.focusWidget() is window.canvas.overlay
    assert box.text() == "Kyoto" and saved == []
    window.controller.revert_active_tool.assert_not_called()

    # Leaving it any other way still saves.
    box.setFocus()
    QTest.keyClicks(box, "!")
    window.canvas.overlay.setFocus()
    assert saved == ["Kyoto!"]


def test_the_same_action_from_a_menu_leaves_the_text_alone(window):
    """Find Control or Action… gives the focus back to the box before it runs the action."""
    box = window.file_browser.search_input
    _type_in(window, box, "zzz")
    _context_cancel(window.controller, window)
    assert QApplication.focusWidget() is box and box.text() == "zzz"
    window.controller.revert_active_tool.assert_called_once_with()
