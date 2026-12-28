from types import SimpleNamespace

import pytest

from PyQt6.QtCore import Qt

from negpy.desktop.view.styles.templates import BAR_BUTTON_HEIGHT, TOOLBAR_BUTTON_HEIGHT, BAR_TRACK_BUTTON_HEIGHT
from negpy.desktop.session import AssetListModel
from negpy.desktop.view.sidebar.files import FileBrowser

from conftest import FakeController as _Controller, FakeRepo as _Repo


@pytest.fixture
def panel(qapp):
    controller = _Controller(_Repo())
    controller.session.asset_model = AssetListModel(controller.state)
    browser = FileBrowser(controller)
    browser.resize(300, 700)
    browser.show()
    browser.library_tree.resize(300, 400)
    browser.library_tree.show()
    qapp.processEvents()
    return SimpleNamespace(file_browser=browser, library_tree=browser.library_tree)


def test_each_section_toolbar_has_its_own_sort(panel):
    """The Film Strip's Sort orders the frames, the Library's the roll list. The strip's sits
    in the canvas bar, inside a track as tall as the bar's other boxes."""
    browser = panel.file_browser
    tree = panel.library_tree

    assert browser.roll_row.isAncestorOf(browser.sort_btn)
    assert tree.isAncestorOf(tree.sort_btn)
    assert browser.sort_btn is not tree.sort_btn
    assert (browser.sort_btn.height(), tree.sort_btn.height()) == (BAR_TRACK_BUTTON_HEIGHT, TOOLBAR_BUTTON_HEIGHT)
    assert browser.search_input.height() == BAR_BUTTON_HEIGHT


def test_the_roll_row_buttons_are_icons_and_a_filter_on_takes_the_chip(panel):
    browser = panel.file_browser
    buttons = (browser.sort_btn, browser.sheet_btn, browser.roll_settings_btn, browser.apply_btn)
    assert all(btn.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonIconOnly and not btn.text() for btn in buttons)

    browser._apply_sheet_filter("keepers", save=False)
    assert browser.sheet_btn.property("filtering") is True
    browser._apply_sheet_filter("all", save=False)
    assert browser.sheet_btn.property("filtering") is False


def test_roll_settings_sits_before_apply_and_opens_its_dialog(panel, monkeypatch):
    browser = panel.file_browser
    layout = browser.roll_row.layout()
    opened = []
    monkeypatch.setattr(browser, "_build_roll_settings_dialog", lambda: opened.append(True) or None)

    browser.roll_settings_btn.click()

    assert layout.indexOf(browser.roll_settings_btn) + 1 == layout.indexOf(browser.apply_btn)
    assert opened == [True]


def test_the_roll_menu_holds_the_actions_out_of_view(panel):
    browser = panel.file_browser
    labels = [action.text() for action in browser.roll_menu_btn.menu().actions() if not action.isSeparator()]
    assert [label.split("\t")[0] for label in labels] == [
        "Add Files…",
        "Add Folder…",
        "Save to Folder Roll",
        "Save as Virtual Roll…",
        "Update Thumbnails",
        "Hot Folder",
        "Unload…",
        "Unload All…",
        "Reset Frames to Defaults…",
        "Restore Removed Frames…",
        "Film Strip Guide…",
    ]


def test_the_hot_folder_button_names_the_folder_it_watches(panel):
    browser = panel.file_browser
    files = browser.session.state.uploaded_files
    files[:] = [{"name": "a.tif", "path": "/scans/500T/a.tif", "hash": "h1"}, {"name": "b.tif", "path": "/scans/HP5/b.tif", "hash": "h2"}]
    browser.hot_folder_action.setChecked(True)
    assert "/scans/HP5" in browser.hot_folder_btn.toolTip(), "the newest frame's folder, the one the poll walks"
    files.clear()
    browser._update_tally()
    assert "Hot Folder is on and waits for a frame to load." in browser.hot_folder_btn.toolTip()
    assert browser.hot_folder_action.isEnabled(), "a Hot Folder that is on can always turn off"
    browser.hot_folder_action.setChecked(False)
    assert not browser.hot_folder_action.isEnabled()
    assert browser.hot_folder_action.toolTip().startswith("Load a frame first")
    files.append({"name": "a.tif", "path": "/scans/500T/a.tif", "hash": "h1"})
    browser._update_tally()
    assert browser.hot_folder_action.isEnabled()


def test_the_hot_folder_shows_in_the_row_while_it_is_on(panel):
    browser = panel.file_browser
    assert browser.hot_folder_btn.isHidden()

    browser.hot_folder_action.setChecked(True)
    assert not browser.hot_folder_btn.isHidden() and browser.scan_timer.isActive()

    browser.hot_folder_btn.click()
    assert not browser.hot_folder_action.isChecked()
    assert browser.hot_folder_btn.isHidden() and not browser.scan_timer.isActive()


@pytest.mark.parametrize("restored", [True, False])
def test_the_hot_folder_comes_back_only_with_a_restored_session(qapp, restored):
    """Hot Folder belongs to the saved session: a restore turns it back on, a fresh start forgets it."""
    repo = _Repo()
    controller = _Controller(repo)
    controller.session.asset_model = AssetListModel(controller.state)
    FileBrowser(controller).hot_folder_action.setChecked(True)

    controller = _Controller(repo)
    controller.session.asset_model = AssetListModel(controller.state)
    browser = FileBrowser(controller)
    browser.restore_hot_folder(restored)

    assert browser.hot_folder_action.isChecked() is restored
    assert browser.scan_timer.isActive() is restored
    assert repo.get_global_setting("session_hot_folder") is restored


def test_update_thumbnails_refreshes_the_whole_roll(panel):
    panel.file_browser.update_thumbnails_action.trigger()
    panel.file_browser.controller.request_thumbnail_refresh.assert_called_once_with("roll")


def test_update_thumbnails_cancels_instead_while_running(panel):
    panel.file_browser.controller.thumbnail_refresh_running = True

    panel.file_browser.update_thumbnails_action.trigger()

    panel.file_browser.controller.cancel_thumbnail_refresh.assert_called_once_with()
    panel.file_browser.controller.request_thumbnail_refresh.assert_not_called()


def test_update_thumbnails_reflects_the_running_state(panel):
    browser = panel.file_browser
    idle = browser.update_thumbnails_action.text()

    browser._on_thumbnail_refresh_state_changed(True)
    assert browser.update_thumbnails_action.text() == "Cancel Thumbnail Update"

    browser._on_thumbnail_refresh_state_changed(False)
    assert browser.update_thumbnails_action.text() == idle


def test_a_narrow_row_shows_the_save_button_as_its_icon_alone(panel, qapp):
    browser = panel.file_browser
    btn = browser.save_roll_btn
    row = browser.roll_row
    browser._show_save_roll(True)
    row.resize(1400, 40)
    row.show()
    qapp.processEvents()
    assert btn.isVisible() and btn.text()

    row.resize(400, 40)
    qapp.processEvents()
    assert btn.isVisible() and not btn.text()
    assert btn.toolTip()

    row.resize(1400, 40)
    qapp.processEvents()
    assert btn.isVisible() and btn.text()


def test_the_save_button_keeps_its_label_while_the_filter_box_keeps_a_usable_width(panel, qapp):
    browser = panel.file_browser
    row = browser.roll_row
    browser._show_save_roll(True)
    row.show()
    for width in range(1400, 280, -4):
        row.resize(width, 40)
        qapp.processEvents()
        if browser.search_input.width() <= 180:
            break
    assert 170 < browser.search_input.width() <= 180
    assert browser.save_roll_btn.text()


def test_the_filter_box_stops_growing_and_stays_beside_the_sort_button(panel, qapp):
    browser = panel.file_browser
    row, box = browser.roll_row, browser.search_input
    row.show()
    beside = set()
    for width in (900, 1400, 2400):
        row.resize(width, 40)
        qapp.processEvents()
        beside.add(browser.sort_btn.x() - box.geometry().right())
        assert box.width() == 320
    assert len(beside) == 1


def test_a_long_save_label_comes_back_beside_a_filter_box_of_full_length(panel, qapp):
    browser = panel.file_browser
    browser._show_save_roll(True)
    browser._save_label = "As long as this label is in some languages, or longer"
    browser._name_save_roll_button()
    row = browser.roll_row
    row.show()
    for width, named in ((400, False), (1600, True)):
        row.resize(width, 40)
        for _ in range(3):
            qapp.processEvents()
        assert bool(browser.save_roll_btn.text()) == named


def _title(browser, name="Portra 400", tally="36 frames"):
    browser.roll_name_label.setText(name)
    browser.tally_label.setText(tally)
    browser.roll_title.setVisible(True)
    return browser.roll_name_label, browser.tally_label


def _in_line(browser) -> bool:
    name, tally = browser.roll_name_label.geometry(), browser.tally_label.geometry()
    assert tally.top() >= name.bottom() or tally.left() > name.right()
    return tally.left() > name.right()


def test_the_rolls_name_and_tally_share_a_line_where_the_row_has_room(panel, qapp):
    browser = panel.file_browser
    row = browser.roll_row
    labels = _title(browser)
    row.show()
    seen, changes = [], []
    for width in [*range(1100, 500, -1), *range(500, 1100, 1)]:
        row.resize(width, 40)
        qapp.processEvents()
        if not seen or seen[-1] != _in_line(browser):
            seen.append(_in_line(browser))
            changes.append(width)
        if seen[-1]:
            assert browser.search_input.width() == 320, "one line takes nothing from the filter box"
            assert browser.search_input.x() - browser.roll_title.geometry().right() >= 40, "a place to move the window by"
            assert all(label.width() >= label.sizeHint().width() for label in labels)
    assert seen == [True, False, True]
    assert changes[2] > changes[1] + 10, "a width at the edge must not flicker"


def test_the_title_goes_back_to_two_lines_when_its_text_grows(panel, qapp):
    browser = panel.file_browser
    row = browser.roll_row
    _title(browser)
    row.resize(900, 40)
    row.show()
    qapp.processEvents()
    assert _in_line(browser)
    _title(browser, tally="36 frames · " * 16)
    for _ in range(3):
        qapp.processEvents()
    assert not _in_line(browser)
    assert browser.roll_title.width() == 280

    row.resize(5000, 40)
    qapp.processEvents()
    assert _in_line(browser) and not browser.tally_label.is_elided()


def test_a_title_that_grew_in_the_hidden_row_fits_when_the_row_shows(panel, qapp):
    browser = panel.file_browser
    row = browser.roll_row
    _title(browser)
    row.resize(900, 40)
    row.show()
    qapp.processEvents()
    row.hide()
    _title(browser, tally="36 frames · " * 16)
    qapp.processEvents()
    row.show()
    for _ in range(3):
        qapp.processEvents()
    assert not _in_line(browser)


def test_the_name_and_the_tally_in_one_line_share_a_baseline(panel, qapp):
    browser = panel.file_browser
    browser.set_ground("#000000")
    labels = _title(browser)
    assert labels[0].sizeHint().height() > labels[1].sizeHint().height()
    browser.roll_row.resize(1400, 40)
    browser.roll_row.show()
    qapp.processEvents()
    assert _in_line(browser)

    def baseline(label):
        rect, metrics = label.contentsRect(), label.fontMetrics()
        return label.y() + rect.y() + (rect.height() - metrics.height()) / 2 + metrics.ascent()

    name, tally = map(baseline, labels)
    assert abs(name - tally) <= 0.5


def test_frames_loaded_into_a_narrow_row_show_the_save_button(panel, qapp):
    """The button is shown and reaches its icon-only width outside the filter box's resize, so
    the row never ends with the button hidden or still at its label's width."""
    browser = panel.file_browser
    btn = browser.save_roll_btn
    row = browser.roll_row
    row.resize(400, 40)
    row.show()
    qapp.processEvents()

    browser._show_save_roll(True)
    qapp.processEvents()
    assert btn.isVisible() and not btn.text()

    row.resize(1400, 40)
    qapp.processEvents()
    assert btn.isVisible() and btn.text()


def test_a_label_change_while_icon_only_measures_the_new_label(panel, qapp):
    """The room check uses the width of the label the button would show, not an earlier one."""
    browser = panel.file_browser
    row = browser.roll_row
    browser._show_save_roll(True)
    row.resize(1400, 40)
    row.show()
    qapp.processEvents()
    widths = {}
    for to_folder in (False, True):
        browser._label_save_roll_button(to_folder)
        widths[to_folder] = browser.save_roll_btn.sizeHint().width()
    assert widths[False] != widths[True]

    row.resize(400, 40)
    qapp.processEvents()
    for to_folder in (False, True, False):
        browser._label_save_roll_button(to_folder)
        assert not browser.save_roll_btn.text()
        assert browser._save_named_width == widths[to_folder]


def test_a_narrow_row_drops_the_frames_name_after_the_save_label(panel, qapp):
    browser = panel.file_browser
    row = browser.roll_row
    browser._show_save_roll(True)
    row.show()
    seen = []
    for width in [*range(1000, 280, -10), *range(280, 1000, 10)]:
        row.resize(width, 40)
        for _ in range(3):
            qapp.processEvents()
        names = bool(browser.save_roll_btn.text()), browser.roll_menu_btn.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonTextOnly
        if not seen or seen[-1] != names:
            seen.append(names)
    assert seen == [(True, True), (False, True), (False, False), (False, True), (True, True)]
