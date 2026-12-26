"""The Film Strip must say when a filter, not a load failure, emptied it.

The tally counts the session and the strip shows the model, so a filter that hides
every frame reads as a blank panel under a full count unless both are told about it.
"""

import pytest
from PyQt6.QtCore import QItemSelectionModel

from negpy.desktop.session import AssetListModel
from negpy.desktop.view.sidebar.files import FileBrowser
from negpy.services.assets.rolls import create_virtual_roll, recognize_folder

from conftest import FakeController as _Controller, FakeRepo as _Repo


def _files(n, keepers=(), rejected=()):
    return [
        {
            "name": f"_DSC{1000 + i}.NEF",
            "path": f"/tmp/_DSC{1000 + i}.NEF",
            "hash": f"hash{i}",
            "keeper": i in keepers,
            "excluded": i in rejected,
        }
        for i in range(n)
    ]


def _browser(qapp, repo=None, files=None):
    controller = _Controller(repo if repo is not None else _Repo())
    controller.state.uploaded_files = files if files is not None else _files(36)
    controller.session.asset_model = AssetListModel(controller.state)
    panel = FileBrowser(controller)
    panel.resize(300, 700)
    panel.show()
    qapp.processEvents()
    return panel


@pytest.fixture
def browser(qapp):
    return _browser(qapp)


def test_the_tally_counts_every_frame_when_nothing_is_filtered(browser):
    assert browser.tally_label.text() == "36 frames"
    assert browser.list_view.isVisible()
    assert not browser.empty_label.isVisible()


def test_the_tally_counts_what_a_filter_leaves_and_the_button_shows_it_is_on(qapp):
    """A persisted Keepers filter over a roll with no keepers must not read as a full count over a blank strip."""
    browser = _browser(qapp, repo=_Repo(sheet_filter="keepers"))
    assert browser.session.asset_model.rowCount() == 0
    assert browser.tally_label.text() == "0 of 36 frames"
    assert browser.sheet_btn.property("filtering") is True


def test_an_unknown_saved_filter_and_sort_fall_back_to_all_and_name(qapp):
    browser = _browser(qapp, repo=_Repo(sheet_filter="rejected", file_sort_order="size"))
    assert browser.session.asset_model.sheet_filter == "all"
    assert browser.act_sheet_all.isChecked()
    assert browser.session.asset_model.effective_sort_order == "name"
    assert browser.act_sort_name.isChecked()


def test_the_strip_gives_way_to_a_message_when_a_filter_hides_everything(qapp):
    browser = _browser(qapp, repo=_Repo(sheet_filter="keepers"))
    assert browser.empty_label.isVisible()
    assert not browser.list_view.isVisible()
    assert "No frames match the Keepers filter" in browser.empty_label.text()


def test_the_auto_orient_filter_is_named_and_lasts_one_session(qapp):
    """Its frames are few and soon turned, so the next start must not open on an empty strip."""
    files = _files(4)
    files[1]["upright"], files[2]["upright"] = 0, None
    browser = _browser(qapp, repo=_Repo(sheet_filter="unrejected"), files=files)

    browser.act_sheet_unsure.trigger()
    assert browser.session.asset_model.visible_actual_indices() == {2}
    assert browser.act_sheet_unsure.isChecked() and browser.sheet_btn.property("filtering") is True
    assert browser.session.repo.get_global_setting("sheet_filter") == "unrejected"

    files[2]["upright"] = 1
    browser.session.asset_model.refresh()
    browser.sync_ui()
    assert "No frames match the Auto Orient Not Sure filter" in browser.empty_label.text()


def test_clearing_from_the_empty_state_brings_every_frame_back(qapp):
    browser = _browser(qapp, repo=_Repo(sheet_filter="keepers"))
    browser._clear_frame_filters()
    qapp.processEvents()
    assert browser.session.asset_model.rowCount() == 36
    assert browser.tally_label.text() == "36 frames"
    assert browser.list_view.isVisible()
    assert not browser.empty_label.isVisible()


@pytest.mark.parametrize("search", ["zzz", "DSC1007"])
def test_clearing_a_search_selects_the_open_frame_again(browser, search):
    """Hidden by a search, the open frame lost its place in the strip, so the arrow keys had nowhere to start."""
    state = browser.controller.state
    state.selected_file_idx, state.selected_indices, state.current_file_hash = 3, [3], "hash3"
    browser.session.update_selection = lambda indices: setattr(state, "selected_indices", indices)
    browser.search_input.setText(search)
    browser._apply_filter()
    assert state.selected_file_idx == -1 and browser.session.asset_model.rowCount() < 36

    browser.clear_search()

    assert browser.search_input.text() == "" and browser.session.asset_model.rowCount() == 36
    assert not browser.filter_timer.isActive()
    assert (state.selected_file_idx, state.selected_indices) == (3, [3])


def test_clearing_a_search_by_meaning_drops_the_text_filter_from_before(browser):
    browser.controller.embed_search_query = lambda _text: None
    browser.search_input.setText("DSC1007")
    browser._apply_filter()
    browser.semantic_action.setChecked(True)
    assert browser.session.asset_model.rowCount() == 1

    browser.clear_search()

    assert browser.session.asset_model.rowCount() == 36


def test_clearing_a_search_keeps_the_place_a_shift_click_starts_from(browser):
    state, view = browser.controller.state, browser.list_view
    state.selected_file_idx, state.selected_indices, state.current_file_hash = 14, [14, 16], "hash14"
    browser.session.asset_model.set_filter("DSC101", False)
    browser.sync_ui()
    view.selectionModel().setCurrentIndex(view.model().index(6, 0), QItemSelectionModel.SelectionFlag.NoUpdate)
    browser.clear_search()
    assert view.currentIndex().row() == 16


def test_clearing_a_search_selects_nothing_when_no_frame_is_open(browser):
    state = browser.controller.state
    browser.search_input.setText("zzz")
    browser._apply_filter()
    browser.clear_search()
    assert (state.selected_file_idx, state.selected_indices) == (-1, [])


def test_a_filter_that_still_shows_frames_reports_the_shortfall(qapp):
    browser = _browser(qapp, repo=_Repo(sheet_filter="keepers"), files=_files(36, keepers=(0, 1, 2)))
    assert browser.session.asset_model.rowCount() == 3
    assert browser.tally_label.text() == "3 of 36 frames · 3 keepers"
    assert browser.list_view.isVisible()
    assert not browser.empty_label.isVisible()


def test_the_empty_strip_names_the_search_filter_too(browser):
    browser.search_input.setText("nothing-matches-this")
    browser._apply_filter()
    assert browser.session.asset_model.rowCount() == 0
    assert browser.tally_label.text() == "0 of 36 frames"
    assert "No frames match the search filter" in browser.empty_label.text()


def test_the_empty_strip_names_both_filters_together(qapp):
    browser = _browser(qapp, repo=_Repo(sheet_filter="keepers"))
    browser.search_input.setText("nothing-matches-this")
    browser._apply_filter()
    assert browser.tally_label.text() == "0 of 36 frames"
    assert "search and Keepers filter" in browser.empty_label.text()


def test_the_row_leads_with_the_active_rolls_name(qapp):
    repo = _Repo()
    roll_id = create_virtual_roll(repo, "Portra 400", [])
    browser = _browser(qapp, repo=repo)
    browser.controller.state.active_roll_id = roll_id

    browser._update_tally()

    assert browser.roll_name_label.text() == "Portra 400"
    assert browser.tally_label.text() == "36 frames"
    assert browser.save_roll_btn.isHidden()


def test_frames_that_are_not_one_roll_lead_with_collection_and_say_what_that_costs(qapp):
    """The name slot holds the roll's name, so a batch that is not one roll would show
    nothing there and look exactly like a roll -- while an edit in it reaches the roll each
    frame came from. Named, plus a tooltip for the consequence and the save button beside it."""
    browser = _browser(qapp)
    browser.controller.state.active_roll_id = None

    browser._update_tally()

    assert browser.roll_name_label.text() == "No roll"
    assert "also shows in the roll the frame came from" in browser.roll_title.toolTip()
    assert not browser.save_roll_btn.isHidden()


def test_the_active_rolls_name_leaves_no_collection_tooltip(qapp):
    repo = _Repo()
    roll_id = create_virtual_roll(repo, "Portra 400", [])
    browser = _browser(qapp, repo=repo)
    browser.controller.state.active_roll_id = roll_id

    browser._update_tally()

    assert browser.roll_title.toolTip() == ""


def test_a_folder_roll_shows_its_last_name_part_with_the_full_name_on_hover(qapp):
    repo = _Repo()
    roll_id = recognize_folder(repo, "/scans/Negatives/2026/Roll001", name="Negatives/2026/Roll001")
    browser = _browser(qapp, repo=repo)
    browser.controller.state.active_roll_id = roll_id

    browser._update_tally()

    assert browser.roll_name_label.text() == "Roll001"
    assert browser.roll_title.toolTip() == "Negatives/2026/Roll001"


def test_a_virtual_roll_name_with_a_slash_shows_whole(qapp):
    repo = _Repo()
    roll_id = create_virtual_roll(repo, "Portra 400/pushed", [])
    browser = _browser(qapp, repo=repo)
    browser.controller.state.active_roll_id = roll_id

    browser._update_tally()

    assert browser.roll_name_label.text() == "Portra 400/pushed"
    assert browser.roll_title.toolTip() == ""


def test_an_empty_session_shows_neither_tally_nor_message(qapp):
    """No frames loaded is not a filtered strip: the panel stays quiet."""
    browser = _browser(qapp, files=[])
    assert not browser.roll_title.isVisible()
    assert not browser.empty_label.isVisible()
    assert browser.list_view.isVisible()


def test_a_long_tally_does_not_hold_the_panel_wide(qapp):
    browser = _browser(qapp, files=_files(36, keepers=(1, 2), rejected=(3,)))
    label = browser.tally_label
    assert label.minimumSizeHint().width() == 0
    label.setFixedWidth(40)
    assert label.is_elided()
    assert label.text() == "36 frames · 2 keepers · 1 rejected"


def test_a_thumbnail_refresh_leads_the_tally_and_leaves_with_it(browser):
    browser._on_thumbnail_refresh_progress("Thumbnails 3/36 · ~1 min left")
    assert browser.tally_label.text() == "Thumbnails 3/36 · ~1 min left · 36 frames"
    browser._on_thumbnail_refresh_progress("")
    assert browser.tally_label.text() == "36 frames"
