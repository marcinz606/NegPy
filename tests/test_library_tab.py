from types import SimpleNamespace
from unittest.mock import MagicMock

from negpy.desktop.view.main_window import MainWindow


def _window(*, has_rolls: bool) -> SimpleNamespace:
    win = SimpleNamespace(
        controller=MagicMock(),
        right_panel=MagicMock(),
        show_albums=MagicMock(),
    )
    win.controller.has_rolls.return_value = has_rolls
    return win


def test_show_library_opens_the_album_page():
    win = _window(has_rolls=True)

    MainWindow.show_library(win)

    win.show_albums.assert_called_once_with()
    win.right_panel.library_tree.prompt_import_folder.assert_not_called()


def test_an_empty_library_offers_an_import_unless_asked_not_to():
    win = _window(has_rolls=False)

    MainWindow.show_library(win)
    MainWindow.show_library(win, ask_if_unset=False)

    win.right_panel.library_tree.prompt_import_folder.assert_called_once_with()
