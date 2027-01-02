"""Where the toolbar, the canvas, the info line and the Film Strip lie in the real window."""

from types import SimpleNamespace

import numpy as np
import pytest
from conftest import FakeRepo, shut_window
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from negpy.desktop.controller import AppController
from negpy.desktop.session import DesktopSessionManager, ToolMode
from negpy.desktop.view.canvas import widget
from negpy.desktop.view.main_window import _STRIP_DEFAULT_SPLIT, MainWindow, _strip_sizes
from negpy.desktop.view.shortcut_registry import display_key
from negpy.desktop.view.styles.templates import BAR_BUTTON_HEIGHT, INFO_LINE_HEIGHT
from negpy.desktop.view.widgets.edge_arrow import EDGE_WIDTH
from negpy.domain.models import WorkspaceConfig
from negpy.features.process.logic import FilmReading
from negpy.features.process.models import ProcessMode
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
        window = MainWindow(controller)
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


def test_a_film_reading_says_what_it_set_with_undo_beside_it(win):
    controller, state, session, hud = win.controller, win.state, win.controller.session, win.canvas.hud
    try:
        hud.clear_message(hud.message.text())
        state.uploaded_files = [{"name": "a.tif", "path": "/scans/a.tif", "hash": "a"}]
        state.selected_file_idx, state.selected_indices = 0, [0]
        state.current_file_path, state.current_file_hash = "/scans/a.tif", "a"
        session.asset_model.refresh()
        controller._store_film(FilmReading(ProcessMode.E6, False, True))
        assert state.config.process.process_mode == ProcessMode.E6
        assert hud.message.text() == "This looks like slide film. Film Mode was set to Slide."
        assert hud.message.isVisible() and hud.undo_button.isVisible()
        hud.undo_button.click()
        assert state.config.process.process_mode == ProcessMode.C41 and not hud.undo_button.isVisible()
    finally:
        state.config, state.max_history_index, state.undo_index = WorkspaceConfig(), 0, 0
        state.uploaded_files, state.selected_file_idx, state.selected_indices = [], -1, []
        state.current_file_path = state.current_file_hash = None
        session.asset_model.refresh()
        hud.withdraw_undo()
        hud.clear_message(hud.message.text())


def test_the_sharp_view_looks_at_a_comparison_after_the_canvas_has_it(win, monkeypatch):
    seen = []
    monkeypatch.setattr(win.canvas, "refresh_compare", lambda: seen.append("canvas"))
    monkeypatch.setattr(win.controller.sharp_viewer, "refresh", lambda: seen.append("sharp view"))
    win.controller.compare_hold_changed.emit(False)
    win.controller.compare_changed.emit(False)
    assert seen == ["canvas", "sharp view"] * 2


@pytest.mark.parametrize("busy", (False, True))
def test_a_print_that_is_there_keeps_the_zoom_in_its_limits(win, monkeypatch, busy):
    """While a newer one is on its way, the size of the scan can be that of the next photo."""
    calls = []
    monkeypatch.setattr(win.canvas, "limit_zoom", lambda: calls.append(1))
    monkeypatch.setattr(win.controller, "is_rendering_or_loading", lambda: busy)
    monkeypatch.setattr(win.state, "uploaded_files", [{"name": "a.dng", "path": "/a.dng", "hash": "a"}])
    monkeypatch.setitem(win.state.last_metrics, "base_positive", np.zeros((4, 6, 3), dtype=np.float32))
    win.controller.image_updated.emit()
    assert calls == ([] if busy else [1])
