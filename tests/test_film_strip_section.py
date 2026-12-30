from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QSplitter, QVBoxLayout, QWidget

from negpy.desktop.view import main_window
from negpy.desktop.view.main_window import MainWindow


@pytest.fixture
def win(qapp):
    splitter = QSplitter(Qt.Orientation.Vertical)
    pane = QWidget()
    strip = QWidget()
    strip.light_table_view = QWidget()
    QVBoxLayout(pane).addWidget(strip)
    toolbar = MagicMock()
    toolbar.isAncestorOf.return_value = False
    splitter.addWidget(QWidget())
    splitter.addWidget(pane)
    splitter.resize(400, 800)
    splitter.show()
    splitter.setSizes([500, 300])
    qapp.processEvents()
    win = SimpleNamespace(
        file_browser=strip,
        strip_pane=pane,
        strip_splitter=splitter,
        toolbar=toolbar,
        canvas=MagicMock(),
        _strip_open_height=300,
        _strip_opened_for_search=False,
        light_table_active=lambda: False,
        panel_edge=QWidget(),
        strip_arrow=MagicMock(),
        panel_arrow=MagicMock(),
        controller=MagicMock(),
        state=SimpleNamespace(canvas_bg_index=0),
    )
    for name in ("film_strip_expanded", "set_film_strip_expanded", "_apply_strip_constraints"):
        setattr(win, name, getattr(MainWindow, name).__get__(win))
    yield win
    splitter.hide()


def test_a_collapsed_strip_leaves_its_edge_and_the_canvas_takes_the_rest(win, qapp):
    before = win.strip_splitter.sizes()
    handle = win.strip_splitter.handleWidth()

    MainWindow.toggle_film_strip(win)
    qapp.processEvents()
    assert win.strip_splitter.handleWidth() == handle
    win.strip_arrow.point.assert_called_with("up")
    assert win.strip_splitter.sizes()[1] == 0
    assert win.file_browser.isHidden()
    win.controller.session.repo.save_global_setting.assert_called_with("section_expanded_frames", False)

    MainWindow.toggle_film_strip(win)
    qapp.processEvents()
    assert win.strip_splitter.sizes()[1] == before[1]
    win.strip_arrow.point.assert_called_with("down")
    assert not win.file_browser.isHidden()


def test_everything_around_the_photo_takes_the_canvas_background(win):
    from negpy.desktop.view.canvas.toolbar import CANVAS_COLORS

    win.file_browser.set_ground = MagicMock()
    MainWindow._sync_canvas_ground(win)

    ground = CANVAS_COLORS[0][0]
    assert f"background: {ground}" in win.strip_splitter.styleSheet()
    assert f"background: {ground}" in win.panel_edge.styleSheet()
    for part in (win.canvas.hud, win.file_browser, win.toolbar, win.strip_arrow, win.panel_arrow):
        part.set_ground.assert_called_once_with(ground)


def test_only_an_open_strip_saves_its_height(win):
    win.set_film_strip_expanded(False)
    save = win.controller.session.repo.save_global_setting
    save.reset_mock()
    MainWindow._on_strip_splitter_moved(win)
    save.assert_not_called()

    win.set_film_strip_expanded(True)
    save.reset_mock()
    MainWindow._on_strip_splitter_moved(win)
    save.assert_called_once_with("film_strip_sizes", win.strip_splitter.sizes())


def test_the_filter_key_opens_the_roll_row_and_the_strip(win):
    win.file_browser.focus_search = MagicMock()
    win.set_film_strip_expanded(False)

    MainWindow.focus_search(win)

    win.toolbar.set_mode.assert_called_once_with("roll", for_search=True)
    assert win.film_strip_expanded()
    win.file_browser.focus_search.assert_called_once()


@pytest.mark.parametrize("group, has_rolls, opens_rolls", [("library", True, True), ("library", False, False), ("roll", True, False)])
def test_the_filter_key_opens_the_roll_filter_on_the_library_tab(win, group, has_rolls, opens_rolls):
    win.file_browser.focus_search = MagicMock()
    win.drawer = SimpleNamespace(isVisible=lambda: True)
    tree = SimpleNamespace(focus_filter_bar=MagicMock(return_value=has_rolls))
    win.right_panel = SimpleNamespace(active_group_key=lambda: group, library_tree=tree)

    MainWindow.focus_search(win)

    assert tree.focus_filter_bar.called is (group == "library")
    assert win.file_browser.focus_search.called is not opens_rolls


@pytest.mark.parametrize("on_table", [True, False])
def test_the_filter_key_searches_frames_from_the_light_table(win, monkeypatch, on_table):
    win.file_browser.focus_search = MagicMock()
    win.drawer = SimpleNamespace(isVisible=lambda: True)
    tree = SimpleNamespace(focus_filter_bar=MagicMock(return_value=True))
    win.right_panel = SimpleNamespace(active_group_key=lambda: "library", library_tree=tree)
    focused = win.file_browser.light_table_view if on_table else QWidget()
    monkeypatch.setattr(main_window.QApplication, "focusWidget", lambda: focused)

    MainWindow.focus_search(win)

    assert win.file_browser.focus_search.called is on_table
    assert tree.focus_filter_bar.called is not on_table


@pytest.mark.parametrize("was_open", [True, False])
def test_leaving_the_search_puts_the_strip_back(win, was_open):
    win.set_film_strip_expanded(was_open)
    win.file_browser.focus_search = win.file_browser.clear_search = MagicMock()
    MainWindow.focus_search(win)
    # A second press finds the strip open already, and must not forget who opened it.
    MainWindow.focus_search(win)

    MainWindow.leave_search(win)

    assert win.film_strip_expanded() is was_open
    win.toolbar.leave_search_mode.assert_called_once_with()
    assert win.file_browser.clear_search.call_count == 3


def test_leaving_the_search_keeps_a_strip_opened_by_hand(win):
    win.set_film_strip_expanded(False)
    win.file_browser.focus_search = win.file_browser.clear_search = MagicMock()
    MainWindow.focus_search(win)
    MainWindow.toggle_film_strip(win)
    MainWindow.toggle_film_strip(win)

    MainWindow.leave_search(win)

    assert win.film_strip_expanded()


def test_a_search_in_the_light_table_saves_nothing_about_the_strip(win):
    win.set_film_strip_expanded(False, persist=False)
    win.light_table_active = lambda: True
    win.file_browser.focus_search = win.file_browser.clear_search = MagicMock()
    save = win.controller.session.repo.save_global_setting
    save.reset_mock()

    MainWindow.focus_search(win)
    assert win.film_strip_expanded()
    MainWindow.leave_search(win)

    assert not win.film_strip_expanded()
    save.assert_not_called()


@pytest.mark.parametrize("found", [0, 3])
def test_leaving_the_search_keeps_the_strip_that_holds_library_results(win, found):
    win.set_film_strip_expanded(False)
    win.file_browser.focus_search = win.file_browser.clear_search = MagicMock()
    MainWindow.focus_search(win)
    MainWindow._keep_search_open(win, found)

    MainWindow.leave_search(win)

    assert win.film_strip_expanded() is bool(found)
    assert win.toolbar.keep_search_mode.called is bool(found)
