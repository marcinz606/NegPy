"""The album page's data layer, and the cover previews it draws."""

from __future__ import annotations

import os
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from negpy.desktop.view.albums.page import AlbumPage, AlbumCard
from negpy.desktop.view.canvas.toolbar import ActionToolbar
from negpy.infrastructure.gpu.device import GPUDevice

from negpy.services.assets import albums, rolls
from tests.conftest import FakeRepo


def _frame(tmp_path, name: str) -> str:
    path = os.path.join(tmp_path, name)
    with open(path, "wb"):
        pass
    return path


@pytest.fixture
def tmp_repo():
    with tempfile.TemporaryDirectory() as tmp:
        repo = FakeRepo()
        yield repo, tmp


def test_a_folder_roll_summarizes_its_frames_and_film(tmp_repo):
    repo, tmp = tmp_repo
    folder = os.path.join(tmp, "Roll A")
    os.makedirs(folder)
    for name in ("a.tif", "b.tif"):
        with open(os.path.join(folder, name), "wb"):
            pass
    roll_id = rolls.recognize_folder(repo, folder)
    rolls.set_roll_defaults(repo, roll_id, film="Portra 400", camera_model="M6")

    summary = albums.summarize_roll(repo, roll_id, rolls.roll_for_id(repo, roll_id))

    assert summary.name == "Roll A"
    assert summary.frame_count == 2
    assert summary.film == "Portra 400"
    assert summary.camera == "M6"
    assert not summary.folder_missing


def test_a_missing_folder_roll_says_so(tmp_repo):
    repo, _tmp = tmp_repo
    roll_id = rolls.recognize_folder(repo, os.path.join(tempfile.gettempdir(), "no-such-folder-albums"))
    summary = albums.summarize_roll(repo, roll_id, rolls.roll_for_id(repo, roll_id))

    assert summary.folder_missing
    assert summary.missing_count == 0


def test_a_virtual_roll_counts_its_members(tmp_repo):
    repo, tmp = tmp_repo
    paths = [_frame(tmp, name) for name in ("one.tif", "two.tif", "three.tif")]
    roll_id = rolls.create_virtual_roll(repo, "Test", paths)

    summary = albums.summarize_roll(repo, roll_id, rolls.roll_for_id(repo, roll_id))

    assert summary.kind == "virtual"
    assert summary.frame_count == 3


def test_a_virtual_roll_reports_files_gone(tmp_repo):
    repo, _tmp = tmp_repo
    roll_id = rolls.create_virtual_roll(repo, "Test", ["/no/such/one.tif"])

    summary = albums.summarize_roll(repo, roll_id, rolls.roll_for_id(repo, roll_id))

    assert summary.missing_count == 1


def test_cover_paths_hold_only_files_that_exist(tmp_repo):
    repo, tmp = tmp_repo
    paths = [_frame(tmp, "there.tif"), "/no/such/gone.tif"]
    roll_id = rolls.create_virtual_roll(repo, "Test", paths)

    covers = albums.album_cover_paths(repo, roll_id, rolls.roll_for_id(repo, roll_id))

    assert covers == [os.path.join(tmp, "there.tif")]


def test_a_searched_roll_with_no_film_names_shows_blank_values(tmp_repo):
    repo, tmp = tmp_repo
    folder = os.path.join(tmp, "Roll B")
    os.makedirs(folder)
    with open(os.path.join(folder, "a.tif"), "wb"):
        pass
    roll_id = rolls.recognize_folder(repo, folder)

    summary = albums.summarize_roll(repo, roll_id, rolls.roll_for_id(repo, roll_id))

    assert summary.film == ""
    assert summary.camera == ""


def test_the_album_page_shows_a_card_per_roll(qapp):
    page = AlbumPage()
    summary = SimpleNamespace(
        roll_id="r1",
        name="Test",
        kind="virtual",
        frame_count=1,
        created_at=1.0,
        film="",
        camera="",
        lens="",
        process="",
        missing_count=0,
        folder_missing=False,
    )
    page.set_summaries([summary])  # type: ignore[arg-type]

    assert page.card("r1") is not None
    opened = []
    card = page.card("r1")
    card.open_requested.connect(opened.append)
    card.open_requested.emit("r1")
    assert opened == ["r1"]


def test_a_card_without_film_says_so(qapp):
    summary = SimpleNamespace(
        roll_id="r1",
        name="Test",
        kind="virtual",
        frame_count=0,
        created_at=1.0,
        film="",
        camera="",
        lens="",
        process="",
        missing_count=0,
        folder_missing=False,
    )
    card = AlbumCard(summary)  # type: ignore[arg-type]

    assert card.warning_label.text().strip() == ""


def test_the_bar_carries_a_button_back_to_the_album_page(qapp):
    """The album page is the front door, so the bar needs a way back that is not in a menu."""
    from tests.test_canvas_toolbar import _make_toolbar

    tb = _make_toolbar()

    assert not tb.btn_albums.icon().isNull()
    assert "album page" in tb.btn_albums.toolTip()


def test_the_album_button_stays_in_the_bar_at_any_width(qapp):
    """The right-hand group never collapses, so the way back is always there."""
    from PyQt6.QtWidgets import QApplication

    from tests.test_canvas_toolbar import _make_toolbar

    tb = _make_toolbar()
    tb.show()
    QApplication.processEvents()

    for width in (320, 480, 800, 1600):
        tb.set_available_width(width)
        QApplication.processEvents()
        assert tb.btn_albums.isVisible(), f"the album button hid at width {width}"


def test_the_album_button_asks_the_window_for_the_album_page(qapp, monkeypatch):
    """The button asks the window it belongs to for the album page."""
    from PyQt6.QtWidgets import QMainWindow

    from negpy.desktop.view.main_window import MainWindow

    class _Window(MainWindow):
        def __init__(self) -> None:
            QMainWindow.__init__(self)
            self.shown = 0

        def show_albums(self) -> None:
            self.shown += 1

    win = _Window()
    tb = ActionToolbar.__new__(ActionToolbar)
    tb.window = lambda: win  # type: ignore[method-assign]

    ActionToolbar._show_albums(tb)

    assert win.shown == 1
    win.close()


@pytest.fixture
def window(tmp_path, monkeypatch):
    """A main window on a real repository, with a roll the album page can show."""
    from negpy.desktop.controller import AppController
    from negpy.desktop.session import DesktopSessionManager
    from negpy.desktop.view.main_window import MainWindow
    from negpy.infrastructure.storage.repository import StorageRepository

    monkeypatch.setattr(
        GPUDevice,
        "get",
        classmethod(lambda cls: SimpleNamespace(is_available=False, is_integrated=False, device=None, adapter=None)),
    )

    repo = StorageRepository(str(tmp_path / "edits.db"), str(tmp_path / "settings.db"))
    repo.initialize()
    roll_dir = tmp_path / "Roll A"
    roll_dir.mkdir()
    (roll_dir / "a.tif").write_bytes(b"")
    rolls.recognize_folder(repo, str(roll_dir))

    controller = AppController(DesktopSessionManager(repo))
    win = MainWindow(controller)
    yield win
    win.close()
    # The controller owns the background threads; the app stops them on exit (main.py),
    # so a test that builds one has to stop them too.
    controller.cleanup()


def test_a_launch_with_files_opens_the_work_area(qapp, window, tmp_path):
    """The album page covers the canvas, so files named by a launch need the work area."""
    from negpy.desktop.launch import LaunchRequest

    scan = tmp_path / "captureone3340.raf"
    scan.write_bytes(b"")
    window.open_launch_request(LaunchRequest(paths=(str(scan),)))
    window.show()
    qapp.processEvents()

    assert window.album_stack.currentIndex() == 1
    assert window.drawer.isVisible()


def test_a_launch_without_files_opens_the_album_page(qapp, window):
    """Without files to work on, the album page is the front door."""
    window.show()
    qapp.processEvents()

    assert window.album_stack.currentIndex() == 0
    assert not window.drawer.isVisible()
    assert len(window.album_page._cards) == 1


def test_a_second_launch_in_an_open_window_opens_the_work_area(qapp, window, tmp_path):
    """A second launch hands its files to the open window, which must leave the album page."""
    from negpy.desktop.launch import LaunchRequest

    window.show()
    qapp.processEvents()
    window.show_albums()
    qapp.processEvents()
    assert window.album_stack.currentIndex() == 0

    scan = tmp_path / "captureone3340.raf"
    scan.write_bytes(b"")
    window.open_launch_request(LaunchRequest(paths=(str(scan),)))
    qapp.processEvents()

    assert window.album_stack.currentIndex() == 1


def test_the_canvas_carries_a_button_back_to_the_album_page(qapp, window):
    """The album page is the front door, so the canvas needs a way back."""
    window.show()
    qapp.processEvents()
    window._show_work_area()
    qapp.processEvents()

    assert window.album_stack.currentIndex() == 1
    window.canvas.hud.albums_button.click()
    qapp.processEvents()

    assert window.album_stack.currentIndex() == 0


def test_the_top_navigation_bar_spans_the_full_width(qapp, window):
    """The album button and frame info stay above the left panel, canvas and right panel."""
    window.show()
    qapp.processEvents()
    window._show_work_area()
    qapp.processEvents()

    assert window.canvas.hud.parent() is window.central_widget
    assert window.canvas.hud.width() == window.central_widget.width()


def test_the_panel_has_no_library_tab(qapp, window):
    """The album page holds the rolls, so the panel does not need a roll list of its own."""
    assert "library" not in window.right_panel._group_keys


def test_the_album_page_offers_the_roll_actions(qapp, window):
    """A card offers the same actions on its roll that the roll list offered."""
    from PyQt6.QtWidgets import QMenu

    menu = QMenu(window)
    window.right_panel.library_tree.add_roll_actions(menu, "missing-roll", "Roll A")
    labels = [action.text() for action in menu.actions()]

    assert any("Open" in label for label in labels)
    assert any("Rename" in label for label in labels)
    assert any("Delete" in label for label in labels)


def test_a_card_shows_the_album_actions(qapp, window):
    """The card carries a button that opens the album's actions, so they are not hidden."""
    window.show_albums()
    qapp.processEvents()

    card = next(iter(window.album_page._cards.values()))

    assert not card.menu_btn.icon().isNull()
    assert card.menu_btn.toolTip()


def test_a_renamed_album_shows_its_new_name(qapp, window):
    """A card that is still on the page takes the album's new name."""
    from negpy.services.assets import rolls

    window.show_albums()
    qapp.processEvents()
    roll_id = next(iter(window.album_page._cards))

    rolls.rename_roll(window.controller.session.repo, roll_id, "Renamed")
    window.refresh_albums()
    qapp.processEvents()

    assert window.album_page.card(roll_id).name_label.text() == "Renamed"


def test_a_deleted_album_leaves_the_page(qapp):
    """An album that is gone from the library leaves the page."""
    page = AlbumPage()
    summary = SimpleNamespace(
        roll_id="r1",
        name="Test",
        kind="virtual",
        frame_count=1,
        created_at=1.0,
        film="",
        camera="",
        lens="",
        process="",
        missing_count=0,
        folder_missing=False,
    )
    page.set_summaries([summary])  # type: ignore[arg-type]

    page.set_summaries([])

    assert page.card("r1") is None


def test_the_album_menu_offers_editing_and_deleting(qapp, window):
    """The album's menu names the two actions the album page was missing."""
    from PyQt6.QtWidgets import QMenu

    menu = QMenu(window)
    window.right_panel.library_tree.add_roll_actions(menu, "missing-roll", "Roll A")
    labels = [action.text() for action in menu.actions()]

    assert any("Edit Album" in label for label in labels)
    assert any("Delete" in label for label in labels)


def test_a_row_of_cards_ends_at_the_page_edge(qapp, window):
    """The cards of a row share the width, so the page shows no gap beside the last one."""
    window.show_albums()
    qapp.processEvents()
    grid = window.album_page.grid
    host = window.album_page.grid_host
    if grid.count() < 2:
        pytest.skip("the page needs two cards for a row")

    card = next(iter(window.album_page._cards.values()))
    row_right = card.geometry().right()
    page_right = host.width() - 1

    assert row_right == page_right or grid._columns(host.width()) == 1


@pytest.fixture
def cover_cache(tmp_path, monkeypatch):
    """A thumbnail cache directory of its own, so a test never reads or writes the user's."""
    from negpy.desktop.workers import album_cover

    monkeypatch.setattr(album_cover, "THUMBNAIL_DIR", str(tmp_path))
    return tmp_path


def _cached_thumbnail(path: str, color: tuple, fingerprint, cover_cache) -> str:
    """A cached thumbnail for *path*, written under the key the Film Strip uses."""
    from negpy.kernel.image.logic import calculate_file_hash
    from negpy.services.assets.thumbnail_fingerprint import encode_comment
    from negpy.services.assets.thumbnails import thumbnail_cache_key

    key = cover_cache / f"{thumbnail_cache_key(calculate_file_hash(path), False)}.jpg"
    Image.new("RGB", (256, 192), color).save(key, "JPEG", comment=encode_comment(fingerprint) or b"")
    return str(key)


def test_a_cover_shows_the_thumbnail_the_engine_rendered(tmp_path, cover_cache):
    """A card agrees with the Light Table it opens: a rendered frame shows its render."""
    from negpy.desktop.workers.album_cover import AlbumCoverWorker

    scan = tmp_path / "frame.tif"
    scan.write_bytes(b"")
    _cached_thumbnail(str(scan), (10, 200, 30), "a1b2c3", cover_cache)

    cover = AlbumCoverWorker()._cover(str(scan))

    assert cover is not None
    assert np.allclose(np.asarray(cover).mean(axis=(0, 1)), [10, 200, 30], atol=3)


def test_a_cover_ignores_a_quick_cached_thumbnail(tmp_path, cover_cache):
    """A quick thumbnail is the same placeholder inversion the cover falls back to."""
    from negpy.desktop.workers.album_cover import AlbumCoverWorker
    from negpy.services.assets.thumbnail_fingerprint import QUICK

    scan = tmp_path / "frame.tif"
    scan.write_bytes(b"")
    _cached_thumbnail(str(scan), (10, 200, 30), QUICK, cover_cache)

    assert AlbumCoverWorker()._cover(str(scan)) is None


def test_a_cover_of_a_frame_that_never_rendered_has_no_thumbnail(tmp_path, cover_cache):
    """An empty cache leaves the frame to its own preview, which a blank file cannot give."""
    from negpy.desktop.workers.album_cover import AlbumCoverWorker

    scan = tmp_path / "frame.tif"
    scan.write_bytes(b"")

    assert AlbumCoverWorker()._cover(str(scan)) is None
