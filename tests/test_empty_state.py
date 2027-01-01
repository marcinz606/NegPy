"""Canvas empty state."""

from unittest.mock import MagicMock

import pytest
from PyQt6.QtWidgets import QApplication, QWidget

from negpy.desktop.view.main_window import _EmptyStateOverlay


@pytest.fixture
def host(qapp):
    """A stand-in for the canvas: the overlay must track whatever it is parented to."""
    w = QWidget()
    w.resize(600, 400)
    w.show()
    QApplication.processEvents()
    return w


@pytest.fixture
def overlay(host):
    ov = _EmptyStateOverlay(host)
    ov.show()
    QApplication.processEvents()
    return ov


# --- empty state ----------------------------------------------------------


def test_prompt_is_a_button_not_a_label(overlay):
    assert overlay.load_btn.text().strip() == "Load Scans…"
    assert overlay.load_btn.isEnabled()


def test_load_menu_offers_every_import_route(overlay, monkeypatch):
    captured: list[str] = []

    class _Menu:
        def __init__(self, *_a, **_k):
            pass

        def addAction(self, text):
            captured.append(text)
            return MagicMock()

        def exec(self, *_a, **_k):
            return None

    monkeypatch.setattr("negpy.desktop.view.main_window.QMenu", _Menu)
    overlay._show_load_menu()
    assert captured == ["Import Folder as a Roll…", "Add Files…", "Scan New Roll…", "Scan…"]


def test_tour_button_emits_its_signal(overlay):
    seen: list[int] = []
    overlay.tour_requested.connect(lambda: seen.append(1))
    overlay.tour_btn.click()
    assert seen == [1]


def test_overlay_follows_the_canvas_when_it_resizes(overlay, host):
    """Regression: hiding a dock resizes the canvas but not the window, so the
    overlay stayed at its old width and drifted off-centre from the floating
    toolbar (which the canvas lays out itself)."""
    host.resize(1000, 400)
    QApplication.processEvents()
    assert overlay.size() == host.size()

    host.resize(480, 720)
    QApplication.processEvents()
    assert overlay.size() == host.size()


def test_overlay_stays_centred_on_its_parent(overlay, host):
    host.resize(1200, 500)
    QApplication.processEvents()
    assert overlay.geometry().center().x() == host.rect().center().x()


def test_scan_opens_the_scan_tab_through_the_saved_panel_toggle():
    from negpy.desktop.view.main_window import MainWindow

    win = MagicMock()
    win.drawer.isVisible.return_value = False
    MainWindow._show_scan_tab(win)
    win.toggle_controls_dock.assert_called_once_with()
    win.right_panel.show_tab_by_key.assert_called_once_with("scan")


def test_overlay_comes_back_above_layers_raised_while_it_was_hidden(overlay, host):
    """The canvas raises its own layers on each render; the empty state must take the clicks again."""
    overlay.hide()
    layer = QWidget(host)
    layer.setGeometry(host.rect())
    layer.show()
    layer.raise_()

    overlay.show()
    QApplication.processEvents()

    centre = overlay.load_btn.mapTo(host, overlay.load_btn.rect().center())
    assert host.childAt(centre) is overlay.load_btn
