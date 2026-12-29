"""Where the toolbar, the canvas, the info line and the Film Strip lie in the real window."""

from types import SimpleNamespace

import pytest
from conftest import FakeRepo, shut_window
from PyQt6.QtCore import QPoint
from PyQt6.QtWidgets import QApplication

from negpy.desktop.controller import AppController
from negpy.desktop.session import DesktopSessionManager, ToolMode
from negpy.desktop.view.canvas import widget
from negpy.desktop.view.main_window import _STRIP_DEFAULT_SPLIT, MainWindow, _strip_sizes
from negpy.desktop.view.styles.templates import BAR_BUTTON_HEIGHT, INFO_LINE_HEIGHT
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
    window.set_film_strip_expanded(True)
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
    assert _span(win, win.canvas.hud)[1] == _span(win, win.centralWidget())[1]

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
