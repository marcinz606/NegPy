"""Where the toolbar, the canvas, the info line and the Film Strip lie in the real window."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from conftest import FakeRepo, shut_window
from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDockWidget, QWidget

from negpy.desktop.controller import AppController
from negpy.desktop.session import DesktopSessionManager, ToolMode
from negpy.desktop.view import mac_title_bar, main_window
from negpy.desktop.view.canvas import widget
from negpy.desktop.view.mac_title_bar import TitleBarMouse
from negpy.desktop.view.main_window import _STRIP_DEFAULT_SPLIT, MainWindow, _strip_sizes
from negpy.desktop.view.shortcut_registry import display_key
from negpy.desktop.view.styles.templates import BAR_BUTTON_HEIGHT, INFO_LINE_HEIGHT, TOP_ROW_HEIGHT
from negpy.desktop.view.widgets import tutorial_overlay
from negpy.desktop.view.widgets.edge_arrow import EDGE_WIDTH
from negpy.infrastructure.storage.repository import StorageRepository


@pytest.fixture(scope="module")
def window(qapp, tmp_path_factory):
    folder = tmp_path_factory.mktemp("window")
    repo = StorageRepository(str(folder / "edits.db"), str(folder / "settings.db"))
    repo.initialize()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(MainWindow, "_maybe_restore_session", lambda self: None)
        mp.setattr(widget, "GPUDevice", SimpleNamespace(get=lambda: SimpleNamespace(is_available=False)))
        controller = AppController(DesktopSessionManager(repo))
        blended = []
        mp.setattr(main_window, "blend_title_bar", lambda win: blended.append((win, win.testAttribute(Qt.WidgetAttribute.WA_Resized))))
        with patch.object(mac_title_bar, "has_blended_title_bar", return_value=True):
            window = MainWindow(controller)
        assert blended == [(window, False)], "the place of a window depends on its title bar"
        assert tutorial_overlay.has_blended_title_bar is mac_title_bar.has_blended_title_bar, "the stand-in stays in the tour"
        window.resize(1500, 900)
        window.show()
        window.canvas.hud.clear_message(window.canvas.hud.message.text())
        window.canvas.hud.update_info("frame.dng · 6000 × 4000 px", "Grade 2")
        QApplication.processEvents()
        yield window
    shut_window(window, controller)


@pytest.fixture
def win(window):
    yield window
    window.close_reference()
    window.reset_panel_layout()
    QApplication.processEvents()


def _span(win, part) -> tuple[int, int]:
    top = part.mapTo(win, QPoint(0, 0)).y()
    return top, top + part.height()


def test_the_toolbar_is_above_the_photo_and_the_info_line_below_it(win):
    bar, canvas, info, strip = (_span(win, w) for w in (win.toolbar, win.canvas, win.canvas.hud, win.file_browser))
    assert bar[0] == win.centralWidget().mapTo(win, QPoint(0, 0)).y()
    assert bar[1] == canvas[0]
    assert canvas[1] == info[0]
    assert info[1] - info[0] == INFO_LINE_HEIGHT
    assert info[1] <= strip[0]


def test_a_closed_film_strip_gives_the_photo_all_of_its_height(win):
    opened = win.canvas.height()
    win.set_film_strip_expanded(False)
    QApplication.processEvents()
    assert _span(win, win.canvas.hud)[1] == _span(win, win.centralWidget())[1] - EDGE_WIDTH

    win.set_film_strip_expanded(True)
    QApplication.processEvents()
    assert win.canvas.height() == opened


def test_an_open_reference_leaves_the_toolbar_its_width(win):
    width = win.toolbar.width()
    win.reference_pane.show()
    win.central_splitter.setSizes([500, 500])
    QApplication.processEvents()
    assert win.canvas.width() < width
    assert win.toolbar.width() == width == win.centralWidget().width()


def test_a_strip_height_saved_with_the_toolbar_in_it_loses_that_part():
    assert _strip_sizes(FakeRepo(film_strip_splitter_sizes=[776, 300])) == [776, 248]
    assert _strip_sizes(FakeRepo(film_strip_splitter_sizes=[776, 300], film_strip_sizes=[800, 200])) == [800, 200]
    assert _strip_sizes(FakeRepo()) == list(_STRIP_DEFAULT_SPLIT)
    assert _strip_sizes(FakeRepo(film_strip_splitter_sizes="broken")) == list(_STRIP_DEFAULT_SPLIT)


def test_a_row_that_takes_the_place_of_another_does_not_resize_the_canvas(win):
    heights = []
    resized = win.canvas.resizeEvent
    win.canvas.resizeEvent = lambda event: (heights.append(event.size().height()), resized(event))
    try:
        for tool in (ToolMode.STRAIGHTEN, ToolMode.CROP_MANUAL, ToolMode.NONE):
            win.controller.set_active_tool(tool)
        for mode in ("roll", "photo"):
            win.toolbar.set_mode(mode)
        QApplication.processEvents()
    finally:
        del win.canvas.resizeEvent
    assert heights == []


@pytest.mark.parametrize("info", [("frame.dng · 6000 × 4000 px", "Grade 2"), ("", "")], ids=["info", "off"])
def test_an_export_does_not_resize_the_canvas(win, info):
    hud = win.canvas.hud
    shown = hud._info
    hud.update_info(*info)
    QApplication.processEvents()
    heights = []
    resized = win.canvas.resizeEvent
    win.canvas.resizeEvent = lambda event: heights.append(event.size().height()) or resized(event)
    try:
        for step in (
            lambda: win._on_batch_started("Exporting", True),
            lambda: win._on_batch_progress(1, 1, "frame.dng"),
            win._on_batch_finished,
            lambda: win._on_export_finished(3.21, [], "/scans/" + "2026-12 Marbella Portra 400 roll 03/" * 6),
            hud._expire_message,
        ):
            step()
            QApplication.processEvents()
    finally:
        del win.canvas.resizeEvent
        hud.update_info(*shown)
    assert heights == []


@pytest.mark.parametrize("row", ["_view_row", "_tool_row", "_proof_row", "_zone_row", "_average_row", "_light_table_row", "_roll_row"])
def test_every_row_fits_the_height_of_the_bar(win, row):
    assert getattr(win.toolbar, row).sizeHint().height() <= BAR_BUTTON_HEIGHT


def test_the_analysis_preference_moves_the_card_at_once(win):
    panel = win.right_panel
    panel.show_tab_by_key("basic")
    try:
        for below in (True, False):
            win.controller.session.set_analysis_below(below)
            QApplication.processEvents()
            assert (_span(win, panel.analysis_section)[0] > _span(win, panel.group_stack)[0]) is below
    finally:
        win.controller.session.set_analysis_below(False)


def _click(arrow) -> None:
    QTest.mouseClick(arrow, Qt.MouseButton.LeftButton)
    QApplication.processEvents()


def _left(win, part) -> int:
    return part.mapTo(win, QPoint(0, 0)).x()


def test_the_strip_arrow_closes_the_strip_and_stays_to_open_it_again(win):
    arrow, item = win.strip_arrow, win.toolbar.film_strip_action
    assert _span(win, arrow)[1] <= _span(win, win.file_browser)[0]
    for expanded in (False, True):
        _click(arrow)
        assert win.film_strip_expanded() is expanded is item.isChecked()
        assert arrow.isVisible() and _span(win, arrow)[1] <= win.height()
        assert arrow._to == ("down" if expanded else "up")


def test_the_panel_arrow_hides_the_panel_and_stays_to_show_it_again(win):
    arrow, item = win.panel_arrow, win.toolbar.controls_action
    for shown in (False, True):
        _click(arrow)
        assert win.drawer.isVisible() is shown is item.isChecked()
        assert arrow.isVisible() and _left(win, arrow) + EDGE_WIDTH == _left(win, win.centralWidget()) + win.centralWidget().width()
        assert arrow._to == ("right" if shown else "left")


def test_the_panel_arrow_follows_the_panel_to_the_left_side(win):
    win.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, win.drawer)
    QApplication.processEvents()
    assert _left(win, win.panel_arrow) == _left(win, win.centralWidget())
    assert win.panel_arrow._to == "left"
    _click(win.panel_arrow)
    assert win.panel_arrow._to == "right"


def test_the_panel_arrow_docks_a_floating_panel(win):
    win.drawer.setFloating(True)
    QApplication.processEvents()
    assert win.panel_arrow._to == "left" and win.toolbar.controls_action.isChecked()
    _click(win.panel_arrow)
    assert not win.drawer.isFloating() and win.drawer.isVisible()
    assert win.panel_arrow._to == "right" and win.toolbar.controls_action.isChecked()


def test_the_menu_items_run_the_same_toggles(win):
    win.toolbar.film_strip_action.trigger()
    win.toolbar.controls_action.trigger()
    assert not win.film_strip_expanded() and win.drawer.isHidden()


def test_a_closed_strip_cannot_be_dragged_open(win):
    _click(win.strip_arrow)
    handle = win.strip_splitter.handle(1)
    assert handle.cursor().shape() == Qt.CursorShape.ArrowCursor
    QTest.mousePress(handle, Qt.MouseButton.LeftButton, pos=QPoint(20, 4))
    QTest.mouseMove(handle, QPoint(20, -150))
    QTest.mouseRelease(handle, Qt.MouseButton.LeftButton, pos=QPoint(20, -150))
    assert win.strip_splitter.sizes()[1] == 0


def test_a_rebind_reaches_the_arrows(win):
    old = win.shortcut_manager.bindings
    rebound = display_key("Ctrl+Alt+7")
    try:
        win.shortcut_manager.apply_bindings({**old, "toggle_film_strip": "Ctrl+Alt+7"})
        assert rebound in win.strip_arrow.toolTip()
    finally:
        win.shortcut_manager.apply_bindings(old)
    assert rebound not in win.strip_arrow.toolTip()


def test_the_frame_count_returns_when_a_filter_that_hid_the_open_frame_goes_off(win):
    session = win.controller.session
    files, state = session.state.uploaded_files, session.state
    before = state.selected_file_idx, list(state.selected_indices), state.current_file_path, state.current_file_hash
    files[:] = [{"name": f"{n}.raw", "path": f"/tmp/{n}.raw", "hash": n, "keeper": n == "b"} for n in "abc"]
    state.selected_file_idx, state.selected_indices, state.current_file_path, state.current_file_hash = 0, [0], "/tmp/a.raw", "a"
    session.asset_model.refresh()

    def count() -> str:
        return win.canvas.hud.lbl_left.text().split(" · ")[0]

    try:
        assert count() == "1 / 3"
        session.asset_model.set_sheet_filter("keepers")
        state.selected_file_idx, state.selected_indices = -1, []
        win.file_browser._apply_sheet_filter("all", save=False)
        assert count() == "1 / 3"
    finally:
        files.clear()
        state.selected_file_idx, state.selected_indices, state.current_file_path, state.current_file_hash = before
        session.asset_model.refresh()


def test_the_info_line_of_the_light_table_names_the_selected_frame(win):
    session, hud = win.controller.session, win.canvas.hud
    state = session.state
    state.uploaded_files = [{"name": f"{i}.tif", "path": f"/r/{i}.tif", "hash": f"h{i}"} for i in range(3)]
    session.asset_model.refresh()
    state.selected_file_idx, state.selected_indices, state.current_file_path = 2, [2], "/r/2.tif"
    try:
        win.set_light_table(True)
        assert "2.tif" in hud._info[0]
        session.update_selection([0])
        assert "0.tif" in hud._info[0] and "1 / 3" in hud._info[0]
        session.update_selection([0, 1])
        assert hud._info[0] == "2 frames"
        win.set_light_table(False)
        assert "2.tif" in hud._info[0]
    finally:
        win.set_light_table(False)
        state.uploaded_files, state.selected_file_idx, state.selected_indices, state.current_file_path = [], -1, [], None
        session.asset_model.refresh()


def test_an_opened_frame_turns_the_panel_to_the_last_frame_page_unless_it_is_hidden(win):
    panel = win.right_panel
    panel.show_tab_by_key("geometry")
    for shown, group in ((True, "frame"), (False, "export")):
        win.drawer.setVisible(shown)
        panel.show_tab_by_key("export")
        win.file_browser.frame_opened.emit()
        assert panel.active_group_key() == group and win.drawer.isVisible() is shown
    assert panel._tab_keys[panel._active_index] == "geometry"


def test_no_panel_keeps_clear_of_a_macs_title_bar_by_itself(win):
    respects = Qt.WidgetAttribute.WA_ContentsMarginsRespectsSafeArea
    # A dock gets it each time it floats, and its layout does not read it.
    parts = [part for part in win.findChildren(QWidget) if not isinstance(part, QDockWidget)]
    assert [part for part in parts if part.testAttribute(respects)] == []


def test_the_empty_part_of_the_roll_row_moves_a_macs_window(win):
    toolbar, size = win.toolbar, win.size()
    left, none = Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
    try:
        toolbar.set_mode("roll")
        win.resize(1800, 900)
        QTest.qWait(1)
        win._title_bar_mouse.set_rows(TOP_ROW_HEIGHT, toolbar)
        spot = win.file_browser.search_input.mapTo(toolbar, QPoint(-20, BAR_BUTTON_HEIGHT // 2))
        part = toolbar.childAt(spot)
        with patch.object(TitleBarMouse, "_move_window") as move:
            for kind, x in ((QEvent.Type.MouseButtonPress, 0), (QEvent.Type.MouseMove, 30)):
                at = QPointF(part.mapFrom(toolbar, spot) + QPoint(x, 0))
                QApplication.sendEvent(part, QMouseEvent(kind, at, QPointF(part.mapToGlobal(at.toPoint())), left, left, none))
        assert move.call_count == 1
    finally:
        win._sync_title_bar()
        toolbar.set_mode("photo")
        win.resize(size)


def test_the_leftmost_row_stays_clear_of_a_macs_buttons(win, monkeypatch):
    tabs, toolbar = win.right_panel.group_switcher, win.toolbar
    toolbar.set_mode("photo")
    size = win.size()
    win.resize(1200, 900)
    first_tab = tabs.buttons[0].x()

    def starts():
        QTest.qWait(1)
        return toolbar.layout().contentsMargins().left() > 74, tabs.buttons[0].x() > 74

    def shown():
        return [item for item, control in toolbar._row_widgets.items() if control.isVisibleTo(toolbar)]

    def at_top_edge(x):
        return win.childAt(win.drawer.mapTo(win, QPoint(x, 2)))

    def double_click_on(row, height):
        """On the last line of a title bar of that height, and on the line below it."""
        left = Qt.MouseButton.LeftButton
        for y, answers in ((height - 1, 1), (height, 0)):
            spot = QPointF(200, y)
            with patch.object(TitleBarMouse, "_double_click") as double_click:
                press = QMouseEvent(QEvent.Type.MouseButtonDblClick, spot, spot, left, left, Qt.KeyboardModifier.NoModifier)
                QApplication.sendEvent(row, press)
            assert double_click.call_count == answers

    grip = win.drawer.titleBarWidget()
    assert starts() == (False, False) and at_top_edge(1) is at_top_edge(300) is grip
    win.toggle_controls_dock()
    win.hide()
    monkeypatch.setattr(main_window, "fit_title_bar", lambda *_args: 74)
    try:
        win.show()
        assert starts() == (True, False)
        win.toggle_controls_dock()
        assert starts() == (True, False)
        with patch.object(win, "_sync_title_bar") as sync:
            for state in (Qt.WindowState.WindowMaximized, Qt.WindowState.WindowNoState):
                seen = sync.call_count
                win.setWindowState(state)
                for _ in range(250):
                    if sync.call_count == seen:
                        QTest.qWait(20)
                assert sync.call_count > seen, "the title bar follows the window's state"
        win.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, win.drawer)
        assert starts() == (False, True)
        assert at_top_edge(73) is tabs and at_top_edge(74) is at_top_edge(300) is grip
        assert toolbar._view_row.layout().contentsMargins().left() > 0, "the toolbar moves the window here too"
        assert tabs.height() > toolbar.height() == TOP_ROW_HEIGHT
        for row in (tabs, win.tutorial_overlay):
            double_click_on(row, tabs.height())
        narrow = shown()
        win.toggle_controls_dock()
        assert starts() == (True, False)
        wide = shown()
        toolbar._relayout()
        assert len(wide) > len(narrow) and shown() == wide, "the toolbar has the panel's width to use"
        for row in (toolbar, win.tutorial_overlay):
            double_click_on(row, TOP_ROW_HEIGHT)
        win.toggle_controls_dock()
        win.drawer.setFloating(True)
        assert starts() == (True, False)
    finally:
        win.dock_controls_panel()
        monkeypatch.undo()
        win._sync_title_bar()
        win.resize(size)
    assert starts() == (False, False) and tabs.buttons[0].x() == first_tab and at_top_edge(1) is grip
    assert toolbar._view_row.layout().contentsMargins().left() == 0


def test_the_close_button_follows_the_unsaved_changes(win, monkeypatch):
    for dirty in (True, False):
        monkeypatch.setattr(win.state, "is_dirty", dirty)
        with patch.object(main_window, "mark_unsaved") as mark_unsaved:
            win.controller.session.state_changed.emit()
        mark_unsaved.assert_called_with(win, dirty)
