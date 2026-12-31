import gc
import threading
import weakref
from unittest.mock import MagicMock

import pytest
from PyQt6 import sip
from PyQt6.QtCore import QMimeData, QPoint, QPointF, Qt, QThreadPool, QUrl
from PyQt6.QtGui import QDragEnterEvent, QDragMoveEvent, QDropEvent, QIcon
from PyQt6.QtWidgets import QApplication, QFileDialog, QHBoxLayout, QInputDialog, QMainWindow, QMessageBox, QWidget

from negpy.desktop.view.sidebar.library_tree import (
    _DETAIL_ROLE,
    _DONE_ROLE,
    _FOLDER_ROLE,
    _MISSING_ROLE,
    _PATH_ROLE,
    _PHOTOS_ROLE,
    LibraryTree,
)
from negpy.desktop.view.styles.theme import THEME
from negpy.infrastructure.storage.repository import StorageRepository
from negpy.services.assets.rolls import (
    ROLLS_KEY,
    create_virtual_roll,
    delete_roll,
    recognize_folder,
    roll_for_id,
    saved_rolls,
    set_rolls_done,
)


@pytest.fixture
def tree_dirs(tmp_path):
    """scans/ with two roll folders, one still un-imported."""
    (tmp_path / "scans" / "roll_a").mkdir(parents=True)
    (tmp_path / "scans" / "roll_b").mkdir(parents=True)
    (tmp_path / "scans" / "roll_a" / "a1.NEF").write_bytes(b"1")
    (tmp_path / "scans" / "roll_a" / "a2.NEF").write_bytes(b"2")
    (tmp_path / "scans" / "roll_b" / "b1.NEF").write_bytes(b"3")
    return tmp_path / "scans"


def _make(tmp_path) -> LibraryTree:
    repo = StorageRepository(str(tmp_path / "edits.db"), str(tmp_path / "settings.db"))
    repo.initialize()
    controller = MagicMock()
    controller.session.repo = repo
    controller.removed_frame_count.return_value = 0
    controller.save_choice.return_value = ("hidden", "")
    controller.delete_rolls.side_effect = lambda roll_ids: [delete_roll(repo, roll_id) for roll_id in roll_ids]
    return LibraryTree(controller)


@pytest.fixture
def widget(qapp, tmp_path):
    return _make(tmp_path)


def _names(widget) -> list[str]:
    return [widget.tree.topLevelItem(i).text(0) for i in range(widget.tree.topLevelItemCount())]


# --- listing --------------------------------------------------------------


def _count(item) -> str:
    """The photo count that leads a roll row's line."""
    return item.data(0, _DETAIL_ROLE).split(" · ")[0]


def test_empty_library_shows_the_hint(widget):
    assert widget.tree.topLevelItemCount() == 0
    assert widget.empty_label.isVisibleTo(widget)


def test_folder_and_virtual_rolls_appear_together_sorted_by_name(widget, tree_dirs):
    recognize_folder(widget.repo, str(tree_dirs / "roll_b"), name="Zebra")
    create_virtual_roll(widget.repo, "apple", [])
    widget.reload()

    assert _names(widget) == ["apple", "Zebra"]
    assert not widget.empty_label.isVisibleTo(widget)


def test_a_wheel_line_is_one_roll(widget):
    for i in range(40):
        create_virtual_roll(widget.repo, f"Roll {i}", [])
    widget.reload()
    widget.resize(400, 500)
    widget.show()
    QApplication.processEvents()
    bar = widget.tree.verticalScrollBar()
    assert bar.maximum() > 0
    assert bar.singleStep() == widget.tree.visualItemRect(widget.tree.topLevelItem(0)).height()


def _icon_names(widget, monkeypatch) -> list:
    names = []
    monkeypatch.setattr(
        "negpy.desktop.view.sidebar.library_tree.qta.icon",
        lambda name, color=None: names.append(name) or QIcon(),
    )
    widget.reload()
    return names


def test_a_folder_roll_has_no_icon_and_shows_its_live_count(widget, tree_dirs, monkeypatch):
    recognize_folder(widget.repo, str(tree_dirs / "roll_a"))

    assert _icon_names(widget, monkeypatch) == []
    assert _count(widget.tree.topLevelItem(0)) == "2 photos"


def _triplet_roll(widget, tree_dirs) -> str:
    """roll_c holds two captured triplets; the first is remembered as assembled."""
    folder = tree_dirs / "roll_c"
    folder.mkdir()
    for frame in ("f1", "f2"):
        for channel in "RGB":
            (folder / f"{frame}_{channel}.NEF").write_bytes(b"x")
    red, green, blue = (str(folder / f"f1_{c}.NEF") for c in "RGB")
    widget.repo.save_global_setting("triplets_by_path", {red: [green, blue, True, ["", "", ""]]})
    return recognize_folder(widget.repo, str(folder), name="roll_c")


def test_an_assembled_triplet_counts_as_one_photo(widget, tree_dirs):
    _triplet_roll(widget, tree_dirs)
    widget.controller.rgb_scan_mode_for_roll.return_value = True
    widget.reload()

    assert _count(widget.tree.topLevelItem(0)) == "4 photos"


def test_a_roll_out_of_trichrome_mode_counts_every_file(widget, tree_dirs):
    _triplet_roll(widget, tree_dirs)
    widget.controller.rgb_scan_mode_for_roll.return_value = False
    widget.reload()

    assert _count(widget.tree.topLevelItem(0)) == "6 photos"


def test_a_stitch_counts_as_one_photo(widget, tree_dirs):
    folder = tree_dirs / "roll_a"
    widget.repo.save_global_setting("composites_by_path", {str(folder / "a1.NEF"): {"kind": "stitch", "paths": [str(folder / "a2.NEF")]}})
    widget.controller.rgb_scan_mode_for_roll.return_value = False
    recognize_folder(widget.repo, str(folder), name="roll_a")
    widget.reload()

    assert _count(widget.tree.topLevelItem(0)) == "1 photo"


def test_the_open_roll_recounts_when_its_files_change(widget, tree_dirs):
    roll_id = recognize_folder(widget.repo, str(tree_dirs / "roll_a"), name="roll_a")
    widget.controller.rgb_scan_mode_for_roll.return_value = False
    widget.controller.state.active_roll_id = roll_id
    widget.reload()
    (tree_dirs / "roll_a" / "a3.NEF").write_bytes(b"3")

    widget.refresh_active_count()

    assert _count(widget.tree.topLevelItem(0)) == "3 photos"


def test_a_virtual_roll_shows_a_search_icon_and_its_member_count(widget, monkeypatch):
    """Roll kind reads off the icon's shape: colour carries other meanings already."""
    create_virtual_roll(widget.repo, "Portra", ["/a.nef", "/b.nef"])

    assert _icon_names(widget, monkeypatch) == ["np.list-search"]
    assert _count(widget.tree.topLevelItem(0)) == "2 photos"


def test_selection_survives_a_reload(widget, tree_dirs):
    recognize_folder(widget.repo, str(tree_dirs / "roll_a"))
    recognize_folder(widget.repo, str(tree_dirs / "roll_b"))
    widget.reload()
    widget.tree.setCurrentItem(widget.tree.topLevelItem(1))

    widget.reload()

    assert widget.tree.currentItem().text(0) == "roll_b"


def test_a_collapsed_folder_stays_collapsed_in_the_next_session(qapp, tmp_path, tree_dirs):
    widget = _make(tmp_path)
    recognize_folder(widget.repo, str(tree_dirs / "roll_a"), name="scans/roll_a")
    recognize_folder(widget.repo, str(tree_dirs / "roll_b"), name="scans/roll_b")
    widget.reload()
    folder = widget.tree.topLevelItem(0)
    assert folder.data(0, _FOLDER_ROLE) == [str(tree_dirs)]
    assert folder.isExpanded()

    folder.setExpanded(False)
    folder = _make(tmp_path).tree.topLevelItem(0)
    assert not folder.isExpanded()

    folder.setExpanded(True)
    assert _make(tmp_path).tree.topLevelItem(0).isExpanded()


def test_a_reload_opens_the_folder_of_the_selected_roll_without_saving_it(widget, tmp_path, tree_dirs):
    recognize_folder(widget.repo, str(tree_dirs / "roll_a"), name="scans/roll_a")
    recognize_folder(widget.repo, str(tree_dirs / "roll_b"), name="scans/roll_b")
    widget.show()
    widget.reload()
    folder = widget.tree.topLevelItem(0)
    widget.tree.setCurrentItem(folder.child(0))
    folder.setExpanded(False)

    widget.reload()

    assert widget.tree.topLevelItem(0).isExpanded()
    assert widget.tree.currentItem().text(0) == "roll_a"
    assert widget.repo.get_global_setting("library_collapsed_folders") == ["scans"]
    assert not _make(tmp_path).tree.topLevelItem(0).isExpanded()


def test_the_open_roll_shows_inside_collapsed_folders_without_saving_them(widget, tmp_path):
    day = tmp_path / "2026" / "2026-10" / "2026-10-18"
    (day / "Roll01").mkdir(parents=True)
    (day / "Roll02").mkdir()
    roll_id = recognize_folder(widget.repo, str(day / "Roll01"), name="2026/2026-10/2026-10-18/Roll01")
    recognize_folder(widget.repo, str(day / "Roll02"), name="2026/2026-10/2026-10-18/Roll02")
    widget.repo.save_global_setting("library_collapsed_folders", ["2026/2026-10"])
    widget = _make(tmp_path)
    widget.show()
    month = widget.tree.topLevelItem(0)
    assert not month.isExpanded()

    widget.controller.state.active_roll_id = roll_id
    widget.sync_ui()

    assert month.isExpanded() and month.child(0).isExpanded()
    assert widget.repo.get_global_setting("library_collapsed_folders") == ["2026/2026-10"]
    assert not _make(tmp_path).tree.topLevelItem(0).isExpanded()


def test_a_folder_shared_by_two_disk_trees_stays_collapsed_after_a_sort_change(widget, tmp_path):
    for parent in ("a", "b"):
        (tmp_path / parent / "scans" / f"roll_{parent}").mkdir(parents=True)
    recognize_folder(widget.repo, str(tmp_path / "a" / "scans" / "roll_a"), name="scans/roll_a")
    recognize_folder(widget.repo, str(tmp_path / "b" / "scans" / "roll_b"), name="scans/roll_b")
    widget.reload()
    widget.tree.topLevelItem(0).setExpanded(False)

    widget.set_sort("name", descending=True)

    assert not widget.tree.topLevelItem(0).isExpanded()


def test_a_deleted_folder_is_forgotten(widget, tree_dirs):
    ids = [recognize_folder(widget.repo, str(tree_dirs / name), name=f"scans/{name}") for name in ("roll_a", "roll_b")]
    widget.reload()
    widget.tree.topLevelItem(0).setExpanded(False)

    for roll_id in ids:
        delete_roll(widget.repo, roll_id)
    widget.reload()

    assert widget.repo.get_global_setting("library_collapsed_folders") == []


@pytest.mark.parametrize("saved", ["scans", 5, None, ["scans", 5]])
def test_a_bad_saved_value_still_builds_the_tree(qapp, tmp_path, tree_dirs, saved):
    repo = StorageRepository(str(tmp_path / "edits.db"), str(tmp_path / "settings.db"))
    repo.initialize()
    repo.save_global_setting("library_collapsed_folders", saved)
    recognize_folder(repo, str(tree_dirs / "roll_a"), name="scans/roll_a")
    recognize_folder(repo, str(tree_dirs / "roll_b"), name="scans/roll_b")

    folder = _make(tmp_path).tree.topLevelItem(0)

    assert folder.isExpanded() == (not isinstance(saved, list))


def test_a_roll_row_says_what_the_roll_is(widget):
    from negpy.desktop.view.sidebar.library_tree import _MODE_ROLE
    from negpy.services.assets import rolls

    roll_id = create_virtual_roll(widget.repo, "portra", [])
    rolls.set_roll_defaults(widget.repo, roll_id, process_mode="B&W Negative")
    widget.reload()

    item = widget.tree.topLevelItem(0)
    parts = item.data(0, _DETAIL_ROLE).split(" · ")
    assert parts[:2] == ["0 photos", "B&W"] and len(parts) == 3, "count, film mode, import date"
    assert item.data(0, _MODE_ROLE) == ("B&W", THEME.mode_bw)


def test_the_filter_box_hides_the_rolls_it_rules_out(widget, tree_dirs):
    recognize_folder(widget.repo, str(tree_dirs / "roll_a"), name="20260901/kentmere_400_1")
    create_virtual_roll(widget.repo, "portra", [])
    widget.reload()

    widget.filter_input.setText("PORTRA")

    folder, portra = widget.tree.topLevelItem(0), widget.tree.topLevelItem(1)
    assert folder.isHidden() and not portra.isHidden()
    assert widget.tally_label.text() == "1 of 2 rolls"
    widget.filter_input.clear()
    assert not folder.isHidden() and widget.tally_label.text().startswith("2 rolls")


def test_a_folder_roll_row_counts_its_removed_frames_and_the_filter_finds_them(widget, tree_dirs):
    a = recognize_folder(widget.repo, str(tree_dirs / "roll_a"), name="A")
    recognize_folder(widget.repo, str(tree_dirs / "roll_b"), name="B")
    widget.controller.removed_frame_count.side_effect = lambda roll_id: 3 if roll_id == a else 0
    widget.reload()

    rows = {widget.tree.topLevelItem(i).text(0): widget.tree.topLevelItem(i) for i in range(2)}
    assert rows["A"].data(0, _DETAIL_ROLE).split(" · ")[1] == "3 removed"
    assert "removed" not in rows["B"].data(0, _DETAIL_ROLE)
    widget.filter_input.setText("removed")
    assert not rows["A"].isHidden() and rows["B"].isHidden()


@pytest.mark.parametrize(("kind", "removed"), [("folder", 2), ("folder", 0), ("virtual", 0)])
def test_a_folder_roll_offers_restore_removed_frames(widget, tree_dirs, monkeypatch, kind, removed):
    roll_id = recognize_folder(widget.repo, str(tree_dirs / "roll_a")) if kind == "folder" else create_virtual_roll(widget.repo, "V", [])
    widget.controller.removed_frame_count.return_value = removed
    widget.reload()
    item = widget.tree.topLevelItem(0)
    monkeypatch.setattr(widget.tree, "itemAt", lambda pos: item)
    actions = _menu_with_distinct_actions(monkeypatch)

    widget._show_context_menu(QPoint(0, 0))

    restore = [label for label in actions if label.startswith("Restore Removed Frames…")]
    if not removed:
        assert restore == []
        return
    with monkeypatch.context() as m:
        m.setattr("negpy.desktop.view.sidebar.library_tree.restore_removed_frames", lambda w, c, r: r == roll_id)
        reload = MagicMock()
        m.setattr(widget, "reload", reload)
        actions[restore[0]].triggered.connect.call_args.args[0]()
    reload.assert_called_once()


@pytest.mark.parametrize(
    "choice", [("ready", ""), ("blocked", "“500T” is already a folder roll, so open it from the Library."), ("hidden", "")]
)
def test_a_virtual_roll_offers_save_to_folder_roll(widget, monkeypatch, choice):
    roll_id = create_virtual_roll(widget.repo, "Picks", [])
    widget.controller.save_choice.return_value = choice
    widget.reload()
    item = widget.tree.topLevelItem(0)
    monkeypatch.setattr(widget.tree, "itemAt", lambda pos: item)
    actions = _menu_with_distinct_actions(monkeypatch)

    widget._show_context_menu(QPoint(0, 0))

    found = [label for label in actions if label.startswith("Save to Folder Roll")]
    if choice[0] == "hidden":
        assert found == []
        return
    assert found == ["Save to Folder Roll"], "no shortcut label: the shortcut acts on the open roll"
    action = actions[found[0]]
    action.setEnabled.assert_called_once_with(choice[0] == "ready")
    if choice[1]:
        action.setToolTip.assert_called_once_with(choice[1])
    widget.controller.save_to_folder_roll.return_value = roll_id
    reload = MagicMock()
    monkeypatch.setattr(widget, "reload", reload)
    action.triggered.connect.call_args.args[0]()
    widget.controller.save_to_folder_roll.assert_called_once_with(roll_id)
    reload.assert_called_once()


# --- sorting ----------------------------------------------------------------


def test_rolls_follow_name_sort(widget):
    create_virtual_roll(widget.repo, "apple", [])
    create_virtual_roll(widget.repo, "Zebra", [])
    widget.reload()
    assert _names(widget) == ["apple", "Zebra"]

    widget.set_sort("name", True)

    assert _names(widget) == ["Zebra", "apple"]


def test_rolls_follow_date_sort_by_created_at(widget, monkeypatch):
    import negpy.services.assets.rolls as rolls_module

    times = iter([100.0, 200.0])
    monkeypatch.setattr(rolls_module.time, "time", lambda: next(times))
    create_virtual_roll(widget.repo, "older", [])
    create_virtual_roll(widget.repo, "newer", [])

    widget.set_sort("date", False)

    assert _names(widget) == ["older", "newer"]


def test_its_own_sort_button_orders_and_saves_the_roll_list(widget):
    create_virtual_roll(widget.repo, "apple", [])
    create_virtual_roll(widget.repo, "Zebra", [])
    widget.reload()

    widget.sort_btn.descending_action.trigger()

    assert _names(widget) == ["Zebra", "apple"]
    assert widget.repo.get_global_setting("library_sort_descending") is True
    assert widget.sort_btn.order_action("name").isChecked()
    assert widget.sort_btn.text() == "Name"


def test_the_roll_list_starts_from_the_film_strips_sort_until_it_has_its_own(qapp, tmp_path):
    """It used to follow the Film Strip; Scene reads as Name, since rolls have no scenes."""
    repo = StorageRepository(str(tmp_path / "edits.db"), str(tmp_path / "settings.db"))
    repo.initialize()
    repo.save_global_setting("file_sort_order", "scene")
    repo.save_global_setting("file_sort_descending", True)
    controller = MagicMock()
    controller.session.repo = repo

    tree = LibraryTree(controller)

    assert (tree._sort_order, tree._sort_descending) == ("name", True)
    repo.save_global_setting("library_sort_order", "date")
    repo.save_global_setting("library_sort_descending", False)
    assert LibraryTree(controller)._saved_sort() == ("date", False)


# --- opening ------------------------------------------------------------------


def test_double_click_opens_the_roll(widget):
    roll_id = create_virtual_roll(widget.repo, "Portra", ["/a.nef"])
    widget.reload()

    widget._on_double_clicked(widget.tree.topLevelItem(0), 0)

    widget.controller.open_roll.assert_called_once_with(roll_id)


def test_enter_opens_the_selected_roll(widget):
    roll_id = create_virtual_roll(widget.repo, "Portra", ["/a.nef"])
    widget.reload()
    widget.tree.setCurrentItem(widget.tree.topLevelItem(0))

    widget.open_selection()

    widget.controller.open_roll.assert_called_once_with(roll_id)


def test_enter_with_nothing_selected_opens_nothing(widget):
    widget.open_selection()

    widget.controller.open_roll.assert_not_called()


# --- rename / delete ------------------------------------------------------------


def test_renaming_a_roll(widget, monkeypatch):
    roll_id = create_virtual_roll(widget.repo, "Portra", [])
    _FakeRenameDialog._outcome = ("Portra 400", False)
    monkeypatch.setattr("negpy.desktop.view.sidebar.library_tree.RenameRollDialog", _FakeRenameDialog)

    widget._rename_roll(roll_id, "Portra")

    assert roll_for_id(widget.repo, roll_id)["name"] == "Portra 400"
    assert widget.tree.topLevelItem(0).text(0) == "Portra 400"


def test_renaming_to_an_invalid_name_is_rejected(widget, monkeypatch):
    roll_id = create_virtual_roll(widget.repo, "Portra", [])
    _FakeRenameDialog._outcome = ("bad/name", False)
    monkeypatch.setattr("negpy.desktop.view.sidebar.library_tree.RenameRollDialog", _FakeRenameDialog)
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: None))

    widget._rename_roll(roll_id, "Portra")

    assert roll_for_id(widget.repo, roll_id)["name"] == "Portra"


def test_deleting_a_roll(widget, monkeypatch):
    roll_id = create_virtual_roll(widget.repo, "Portra", [])
    monkeypatch.setattr("negpy.desktop.view.sidebar.library_tree.confirm_delete_named", lambda *a, **k: True)

    widget._delete_roll(roll_id, "Portra")

    assert roll_for_id(widget.repo, roll_id) is None
    assert widget.tree.topLevelItemCount() == 0


def test_right_clicking_a_multi_selection_offers_a_bulk_delete(widget, monkeypatch):
    create_virtual_roll(widget.repo, "apple", [])
    create_virtual_roll(widget.repo, "banana", [])
    widget.reload()
    item = widget.tree.topLevelItem(0)
    widget.tree.topLevelItem(0).setSelected(True)
    widget.tree.topLevelItem(1).setSelected(True)
    monkeypatch.setattr(widget.tree, "itemAt", lambda pos: item)
    menu = MagicMock()
    monkeypatch.setattr("negpy.desktop.view.sidebar.library_tree.QMenu", lambda *a, **k: menu)

    widget._show_context_menu(QPoint(0, 0))

    labels = [call.args[0] for call in menu.addAction.call_args_list]
    assert any("Delete 2 Rolls" in label for label in labels)
    assert "Open" not in labels
    assert "Rename…" not in labels


def test_right_clicking_outside_a_multi_selection_still_targets_just_that_row(widget, monkeypatch):
    create_virtual_roll(widget.repo, "apple", [])
    create_virtual_roll(widget.repo, "banana", [])
    widget.reload()
    widget.tree.topLevelItem(0).setSelected(True)
    other = widget.tree.topLevelItem(1)
    monkeypatch.setattr(widget.tree, "itemAt", lambda pos: other)
    menu = MagicMock()
    monkeypatch.setattr("negpy.desktop.view.sidebar.library_tree.QMenu", lambda *a, **k: menu)

    widget._show_context_menu(QPoint(0, 0))

    labels = [call.args[0] for call in menu.addAction.call_args_list]
    assert "Open" in labels
    assert "Delete…" in labels


def _menu_with_distinct_actions(monkeypatch):
    """A QMenu stub whose addAction(label) returns its own mock per label, so each
    action's setEnabled/triggered calls can be checked independently."""
    menu = MagicMock()
    actions: dict[str, MagicMock] = {}

    def add_action(label, *a, **k):
        actions.setdefault(label, MagicMock())
        return actions[label]

    menu.addAction.side_effect = add_action
    monkeypatch.setattr("negpy.desktop.view.sidebar.library_tree.QMenu", lambda *a, **k: menu)
    return actions


def test_right_click_on_the_loaded_roll_offers_analyze_and_reset(widget, monkeypatch):
    roll_id = create_virtual_roll(widget.repo, "Portra", [])
    widget.controller.state.active_roll_id = roll_id
    widget.reload()
    item = widget.tree.topLevelItem(0)
    monkeypatch.setattr(widget.tree, "itemAt", lambda pos: item)
    actions = _menu_with_distinct_actions(monkeypatch)

    widget._show_context_menu(QPoint(0, 0))

    assert "Roll Analysis" in actions and any(label.startswith("Reset Roll…") for label in actions)
    assert not any(label.startswith("Import") for label in actions)


@pytest.mark.parametrize("open_roll", [True, False])
def test_only_the_open_roll_offers_unload_all(widget, monkeypatch, open_roll):
    roll_id = create_virtual_roll(widget.repo, "Portra", [])
    widget.controller.state.active_roll_id = roll_id if open_roll else "some-other-roll"
    widget.reload()
    item = widget.tree.topLevelItem(0)
    monkeypatch.setattr(widget.tree, "itemAt", lambda pos: item)
    actions = _menu_with_distinct_actions(monkeypatch)

    widget._show_context_menu(QPoint(0, 0))

    assert [label.split("\t")[0] for label in actions if label.startswith(("Unload All", "Close Roll"))] == (
        ["Unload All…"] if open_roll else []
    )


def test_right_click_on_a_different_roll_leaves_out_what_needs_it_open(widget, monkeypatch):
    create_virtual_roll(widget.repo, "Portra", [])
    widget.controller.state.active_roll_id = "some-other-roll"
    widget.reload()
    item = widget.tree.topLevelItem(0)
    monkeypatch.setattr(widget.tree, "itemAt", lambda pos: item)
    actions = _menu_with_distinct_actions(monkeypatch)

    widget._show_context_menu(QPoint(0, 0))

    assert list(actions) == ["Open", "Mark as Done", "Rename…", "Delete…"]


def test_analyze_action_reaches_the_controller(widget, monkeypatch):
    roll_id = create_virtual_roll(widget.repo, "Portra", [])
    widget.controller.state.active_roll_id = roll_id
    widget.reload()
    item = widget.tree.topLevelItem(0)
    monkeypatch.setattr(widget.tree, "itemAt", lambda pos: item)
    actions = _menu_with_distinct_actions(monkeypatch)

    widget._show_context_menu(QPoint(0, 0))

    actions["Roll Analysis"].triggered.connect.assert_called_once_with(widget.controller.request_batch_normalization)


def test_rename_roll_dialog_checkbox_defaults_off(qapp):
    from negpy.desktop.view.widgets.rename_roll_dialog import RenameRollDialog

    dlg = RenameRollDialog("roll_a")
    assert dlg.rename_folder() is False
    assert dlg.name() == "roll_a"


def test_rename_roll_dialog_name_is_trimmed(qapp):
    from negpy.desktop.view.widgets.rename_roll_dialog import RenameRollDialog

    dlg = RenameRollDialog("roll_a")
    dlg.name_edit.setText("  new name  ")
    assert dlg.name() == "new name"


def test_deleting_a_multi_selection_removes_every_selected_roll(widget, monkeypatch):
    id_a = create_virtual_roll(widget.repo, "apple", [])
    id_b = create_virtual_roll(widget.repo, "banana", [])
    monkeypatch.setattr("negpy.desktop.view.sidebar.library_tree.confirm_delete_several", lambda *a, **k: True)

    widget._delete_rolls([(id_a, "apple"), (id_b, "banana")])

    assert roll_for_id(widget.repo, id_a) is None
    assert roll_for_id(widget.repo, id_b) is None
    assert widget.tree.topLevelItemCount() == 0


def test_deleting_a_folder_roll_only_forgets_the_record(widget, tree_dirs, monkeypatch):
    roll_id = recognize_folder(widget.repo, str(tree_dirs / "roll_a"))
    monkeypatch.setattr("negpy.desktop.view.sidebar.library_tree.confirm_delete_named", lambda *a, **k: True)

    widget._delete_roll(roll_id, "roll_a")

    assert roll_for_id(widget.repo, roll_id) is None
    assert (tree_dirs / "roll_a" / "a1.NEF").exists()


class _FakeRenameDialog:
    """Stands in for RenameRollDialog: exec() reports the outcome an earlier call to
    accept_as()/cancelled() set up, without opening a real modal dialog."""

    _outcome = None  # ("name", rename_folder) or None for rejected, set per test

    def __init__(self, *_a, **_k):
        pass

    def exec(self):
        from PyQt6.QtWidgets import QDialog

        return QDialog.DialogCode.Accepted if self._outcome is not None else QDialog.DialogCode.Rejected

    def name(self):
        return self._outcome[0]

    def rename_folder(self):
        return self._outcome[1]


def test_renaming_a_folder_roll_shows_the_rename_dialog_not_the_plain_one(widget, tree_dirs, monkeypatch):
    roll_id = recognize_folder(widget.repo, str(tree_dirs / "roll_a"))
    _FakeRenameDialog._outcome = ("roll_a_renamed", True)
    monkeypatch.setattr("negpy.desktop.view.sidebar.library_tree.RenameRollDialog", _FakeRenameDialog)
    widget.controller.request_rename_roll.return_value = True

    widget._rename_roll(roll_id, "roll_a")

    widget.controller.request_rename_roll.assert_called_once_with(roll_id, "roll_a_renamed", True)


def test_renaming_a_folder_roll_without_the_checkbox_never_touches_disk(widget, tree_dirs, monkeypatch):
    roll_id = recognize_folder(widget.repo, str(tree_dirs / "roll_a"))
    _FakeRenameDialog._outcome = ("roll_a_renamed", False)
    monkeypatch.setattr("negpy.desktop.view.sidebar.library_tree.RenameRollDialog", _FakeRenameDialog)

    widget._rename_roll(roll_id, "roll_a")

    widget.controller.request_rename_roll.assert_not_called()
    assert roll_for_id(widget.repo, roll_id)["name"] == "roll_a_renamed"
    assert roll_for_id(widget.repo, roll_id)["folder_path"] == str(tree_dirs / "roll_a")
    assert (tree_dirs / "roll_a").exists()  # nothing on disk moved


def test_renaming_a_folder_roll_cancelled_calls_nothing(widget, tree_dirs, monkeypatch):
    roll_id = recognize_folder(widget.repo, str(tree_dirs / "roll_a"))
    _FakeRenameDialog._outcome = None
    monkeypatch.setattr("negpy.desktop.view.sidebar.library_tree.RenameRollDialog", _FakeRenameDialog)

    widget._rename_roll(roll_id, "roll_a")

    widget.controller.request_rename_roll.assert_not_called()


def test_renaming_a_folder_roll_disk_failure_warns_and_does_not_reload(widget, tree_dirs, monkeypatch):
    roll_id = recognize_folder(widget.repo, str(tree_dirs / "roll_a"))
    _FakeRenameDialog._outcome = ("roll_b", True)  # already taken, per tree_dirs
    monkeypatch.setattr("negpy.desktop.view.sidebar.library_tree.RenameRollDialog", _FakeRenameDialog)
    widget.controller.request_rename_roll.return_value = False
    warned = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: warned.append(a)))
    reloaded = []
    monkeypatch.setattr(widget, "reload", lambda: reloaded.append(True))

    widget._rename_roll(roll_id, "roll_a")

    assert len(warned) == 1
    assert reloaded == []


def test_renaming_a_virtual_roll_uses_the_same_dialog_without_the_folder_row(widget, monkeypatch):
    """One action, one dialog: only the disk-rename row differs by roll kind."""
    roll_id = create_virtual_roll(widget.repo, "Portra", [])
    _FakeRenameDialog._outcome = ("Portra 400", False)
    built = []

    class _Recording(_FakeRenameDialog):
        def __init__(self, *_a, **kwargs):
            built.append(kwargs.get("folder_backed"))

    monkeypatch.setattr("negpy.desktop.view.sidebar.library_tree.RenameRollDialog", _Recording)

    widget._rename_roll(roll_id, "Portra")

    assert built == [False]
    assert roll_for_id(widget.repo, roll_id)["name"] == "Portra 400"


def test_renaming_a_virtual_roll_never_renames_a_folder(widget, monkeypatch):
    roll_id = create_virtual_roll(widget.repo, "Portra", [])
    _FakeRenameDialog._outcome = ("Portra 400", False)
    monkeypatch.setattr("negpy.desktop.view.sidebar.library_tree.RenameRollDialog", _FakeRenameDialog)

    widget._rename_roll(roll_id, "Portra")

    widget.controller.request_rename_roll.assert_not_called()


def test_the_rename_dialog_hides_the_disk_row_for_a_virtual_roll(qapp):
    from negpy.desktop.view.widgets.rename_roll_dialog import RenameRollDialog

    dlg = RenameRollDialog("Portra", folder_backed=False)

    assert dlg.rename_folder_check.isHidden()
    dlg.rename_folder_check.setChecked(True)
    assert dlg.rename_folder() is False


# --- importing ------------------------------------------------------------------


def test_import_folder_recognizes_and_opens_it(widget, tree_dirs, monkeypatch):
    path = str(tree_dirs / "roll_a")
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: path))
    widget.repo.save_global_setting("library_autoload_folders", True)  # skip the confirm prompt

    imported = widget.prompt_import_folder()

    assert imported is True
    widget.controller.open_library_folder.assert_called_once_with(path)


def test_import_folder_reports_a_newly_recognized_folder(widget, tree_dirs, monkeypatch):
    path = str(tree_dirs / "roll_a")
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: path))
    widget.repo.save_global_setting("library_autoload_folders", True)
    created = []
    widget.folder_roll_created.connect(created.append)

    widget.prompt_import_folder()

    assert created == [path]


def test_import_folder_says_nothing_for_an_already_recognized_folder(widget, tree_dirs, monkeypatch):
    path = str(tree_dirs / "roll_a")
    recognize_folder(widget.repo, path)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: path))
    widget.repo.save_global_setting("library_autoload_folders", True)
    created = []
    widget.folder_roll_created.connect(created.append)

    widget.prompt_import_folder()

    assert created == []


def test_import_folder_with_no_images_reports_status_without_opening(widget, tree_dirs, monkeypatch):
    empty = tree_dirs / "empty"
    empty.mkdir()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(empty)))
    widget.controller.import_subfolders_as_rolls.return_value = []

    imported = widget.prompt_import_folder()

    assert imported is False
    widget.controller.open_library_folder.assert_not_called()
    widget.controller.set_status.assert_called_once()


def test_cancelling_the_folder_picker_imports_nothing(widget, monkeypatch):
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: ""))

    assert widget.prompt_import_folder() is False
    widget.controller.open_library_folder.assert_not_called()


def test_import_subfolders_delegates_to_the_controller(widget, tree_dirs, monkeypatch):
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(tree_dirs)))
    widget.controller.import_subfolders_as_rolls.return_value = ["id1", "id2"]

    imported = widget.prompt_import_subfolders()

    assert imported is True
    widget.controller.import_subfolders_as_rolls.assert_called_once_with(str(tree_dirs))
    widget.controller.set_status.assert_called_once()


def test_import_subfolders_with_none_found_reports_status(widget, tree_dirs, monkeypatch):
    empty = tree_dirs / "empty"
    empty.mkdir()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(empty)))
    widget.controller.import_subfolders_as_rolls.return_value = []

    imported = widget.prompt_import_subfolders()

    assert imported is False
    widget.controller.set_status.assert_called_once()


def test_refresh_discovers_new_rolls_then_rereads_counts(widget, tree_dirs):
    widget.controller.rediscover_rolls.side_effect = lambda: (recognize_folder(widget.repo, str(tree_dirs / "roll_a")) and 1, 0)
    changed = []
    widget.rolls_changed.connect(lambda: changed.append(True))

    widget.refresh()

    assert _names(widget) == ["roll_a"]
    assert changed == [True]
    widget.controller.set_status.assert_called_once()


def test_refresh_without_new_rolls_stays_quiet(widget):
    widget.controller.rediscover_rolls.return_value = (0, 0)

    widget.refresh()

    widget.controller.set_status.assert_not_called()


def test_a_roll_whose_folder_is_gone_is_marked_missing(widget, tmp_path):
    recognize_folder(widget.repo, str(tmp_path / "gone"))
    widget.reload()

    item = widget.tree.topLevelItem(0)
    assert item.data(0, _DETAIL_ROLE) == "folder missing" and item.data(0, _MISSING_ROLE)


def _check_folders(widget) -> None:
    """Run a disk check to the end, including the one a reload queued."""
    widget.check_folders()
    while True:
        QThreadPool.globalInstance().waitForDone()
        QApplication.processEvents()
        if not widget._checking:
            return


def test_a_folder_renamed_while_running_is_marked_missing_in_place(widget, tree_dirs):
    recognize_folder(widget.repo, str(tree_dirs / "roll_a"))
    widget.reload()
    item = widget.tree.topLevelItem(0)
    assert not item.data(0, _MISSING_ROLE)

    (tree_dirs / "roll_a").rename(tree_dirs / "roll_a_renamed")
    _check_folders(widget)

    assert widget.tree.topLevelItem(0) is item
    assert item.data(0, _MISSING_ROLE) and item.data(0, _DETAIL_ROLE) == "folder missing"
    assert "Folder not found" in item.toolTip(0)

    (tree_dirs / "roll_a_renamed").rename(tree_dirs / "roll_a")
    _check_folders(widget)

    assert not item.data(0, _MISSING_ROLE) and _count(item) == "2 photos"
    assert "Folder roll" in item.toolTip(0) and not item.toolTip(1)


class _StubCheck:
    """Stands in for _DiskCheck: the test delivers the result by hand."""

    def __init__(self, paths):
        self.paths = paths
        self.signals = MagicMock()


def _start_stub_check(widget, monkeypatch) -> _StubCheck:
    _check_folders(widget)
    stubs = []
    monkeypatch.setattr("negpy.desktop.view.sidebar.library_tree._DiskCheck", lambda paths: stubs.append(_StubCheck(paths)) or stubs[-1])
    monkeypatch.setattr("negpy.desktop.view.sidebar.library_tree.QThreadPool.globalInstance", lambda: MagicMock())
    widget.check_folders()
    return stubs[-1]


def test_a_late_result_for_an_old_path_is_ignored(widget, tree_dirs, monkeypatch):
    recognize_folder(widget.repo, str(tree_dirs / "roll_a"))
    widget.reload()
    stub = _start_stub_check(widget, monkeypatch)
    roll_id, old_path = next(iter(stub.paths.items()))
    item = widget.tree.topLevelItem(0)
    item.setData(0, _PATH_ROLE, str(tree_dirs / "roll_b"))

    widget._apply_folder_check({roll_id: (old_path, True)})

    assert not item.data(0, _MISSING_ROLE)


def test_a_result_resets_the_check_flag_and_keeps_the_runnable(widget, tree_dirs, monkeypatch):
    recognize_folder(widget.repo, str(tree_dirs / "roll_a"))
    widget.reload()
    stub = _start_stub_check(widget, monkeypatch)
    assert widget._checking

    widget._apply_folder_check({})

    assert not widget._checking and widget._disk_check is stub


def test_a_check_outlives_a_tree_that_goes_away_before_it_runs(qapp, tmp_path, tree_dirs, monkeypatch):
    pool, gate, ran = QThreadPool(), threading.Event(), []
    pool.setMaxThreadCount(1)
    monkeypatch.setattr("negpy.desktop.view.sidebar.library_tree.QThreadPool.globalInstance", lambda: pool)
    monkeypatch.setattr("negpy.desktop.view.sidebar.library_tree._disk_state", lambda path: ran.append(path) or False)
    tree = _make(tmp_path)
    recognize_folder(tree.repo, str(tree_dirs / "roll_a"))
    pool.start(gate.wait)
    try:
        tree.reload()
        assert not sip.ispyowned(tree._disk_check)
        gone = weakref.ref(tree)
        del tree
        gc.collect()
        assert gone() is None and not ran
    finally:
        gate.set()
        pool.waitForDone()

    assert ran == [str(tree_dirs / "roll_a")]


def test_reload_during_a_check_is_harmless(widget, tree_dirs, monkeypatch):
    recognize_folder(widget.repo, str(tree_dirs / "roll_a"))
    widget.reload()
    stub = _start_stub_check(widget, monkeypatch)
    roll_id, path = next(iter(stub.paths.items()))
    (tree_dirs / "roll_a").rename(tree_dirs / "moved")
    widget.reload()

    widget._apply_folder_check({roll_id: (path, True)})

    assert widget.tree.topLevelItem(0).data(0, _MISSING_ROLE)


def test_a_result_for_a_deleted_roll_is_ignored(widget, tree_dirs, monkeypatch):
    recognize_folder(widget.repo, str(tree_dirs / "roll_a"))
    widget.reload()
    stub = _start_stub_check(widget, monkeypatch)
    roll_id, path = next(iter(stub.paths.items()))
    delete_roll(widget.repo, roll_id)
    widget.reload()

    widget._apply_folder_check({roll_id: (path, True)})

    assert widget.tree.topLevelItemCount() == 0


def test_a_changed_row_follows_the_filter(widget, tree_dirs):
    recognize_folder(widget.repo, str(tree_dirs / "roll_a"))
    widget.reload()
    widget.filter_input.setText("folder missing")
    item = widget.tree.topLevelItem(0)
    assert item.isHidden()

    (tree_dirs / "roll_a").rename(tree_dirs / "moved")
    _check_folders(widget)

    assert not item.isHidden()


def test_activating_the_app_checks_folders(widget, tree_dirs, monkeypatch):
    calls = []
    monkeypatch.setattr(widget, "check_folders", lambda: calls.append(1))
    widget.show()
    assert len(calls) == 1
    widget._on_app_state_changed(Qt.ApplicationState.ApplicationActive)
    widget._on_app_state_changed(Qt.ApplicationState.ApplicationInactive)

    assert len(calls) == 2


def test_importing_a_folder_without_images_imports_its_subfolders(widget, tree_dirs, monkeypatch):
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(tree_dirs)))
    widget.controller.import_subfolders_as_rolls.return_value = ["id1", "id2"]

    imported = widget.prompt_import_folder()

    assert imported is True
    widget.controller.import_subfolders_as_rolls.assert_called_once_with(str(tree_dirs))
    widget.controller.open_library_folder.assert_not_called()


# --- Index Library ----------------------------------------------------------


def test_index_button_hidden_by_default(widget):
    widget.controller.state.semantic_search_enabled = False
    widget.sync_ui()
    assert not widget.index_action.isVisible()


def test_sync_ui_shows_the_button_once_the_model_is_ready(widget, monkeypatch):
    widget.controller.state.semantic_search_enabled = True
    monkeypatch.setattr("negpy.services.assets.semantic_model.clip_model_ready", lambda: True)

    widget.sync_ui()

    assert widget.index_action.isVisible()
    assert widget.index_action.isEnabled()


def test_sync_ui_disables_the_button_before_the_model_is_downloaded(widget, monkeypatch):
    widget.controller.state.semantic_search_enabled = True
    monkeypatch.setattr("negpy.services.assets.semantic_model.clip_model_ready", lambda: False)

    widget.sync_ui()

    assert widget.index_action.isVisible()
    assert not widget.index_action.isEnabled()


def test_clicking_index_calls_the_controller(widget):
    widget.controller.state.semantic_search_enabled = True
    widget.index_action.setEnabled(True)
    widget.index_action.trigger()
    widget.controller.index_library.assert_called_once()


def test_nested_rolls_sit_under_their_folder_row(widget, tree_dirs):
    recognize_folder(widget.repo, str(tree_dirs / "roll_a"), name="20260901/kentmere_400_1")
    recognize_folder(widget.repo, str(tree_dirs / "roll_b"), name="20260901/kentmere_400_2")
    create_virtual_roll(widget.repo, "portra", [])
    widget.reload()

    assert _names(widget) == ["20260901", "portra"]
    folder = widget.tree.topLevelItem(0)
    assert [folder.child(i).text(0) for i in range(folder.childCount())] == ["kentmere_400_1", "kentmere_400_2"]
    assert folder.data(0, _DETAIL_ROLE) == "2 rolls"
    assert folder.isExpanded()


def test_a_folder_row_opens_nothing(widget, tree_dirs):
    recognize_folder(widget.repo, str(tree_dirs / "roll_a"), name="20260901/kentmere_400_1")
    recognize_folder(widget.repo, str(tree_dirs / "roll_b"), name="20260901/kentmere_400_2")
    widget.reload()

    widget._on_double_clicked(widget.tree.topLevelItem(0), 0)

    widget.controller.open_roll.assert_not_called()


def test_a_collapsed_folder_row_stays_collapsed_across_reload(widget, tree_dirs):
    recognize_folder(widget.repo, str(tree_dirs / "roll_a"), name="scans/roll_a")
    widget.reload()
    widget.tree.topLevelItem(0).setExpanded(False)

    widget.reload()

    assert not widget.tree.topLevelItem(0).isExpanded()


def test_a_nested_roll_can_be_selected_after_reload(widget, tree_dirs):
    roll_id = recognize_folder(widget.repo, str(tree_dirs / "roll_a"), name="20260901/kentmere_400_1")
    widget.reload()
    widget._select_roll(roll_id)

    widget.reload()

    assert widget._selected_roll_id() == roll_id


def test_rename_starts_from_the_folder_name_not_the_path(widget, tree_dirs, monkeypatch):
    roll_id = recognize_folder(widget.repo, str(tree_dirs / "roll_a"), name="20260901/kentmere_400_1")
    seen = []

    class _Dialog:
        def __init__(self, current, *_a, **_k):
            seen.append(current)

        def exec(self):
            return 0

    monkeypatch.setattr("negpy.desktop.view.sidebar.library_tree.RenameRollDialog", _Dialog)
    widget._rename_roll(roll_id, "20260901/kentmere_400_1")

    assert seen == ["kentmere_400_1"]


def test_rename_keeps_the_roll_under_its_folder_row(widget, tree_dirs, monkeypatch):
    roll_id = recognize_folder(widget.repo, str(tree_dirs / "roll_a"), name="20260901/kentmere_400_1")

    class _Dialog:
        def __init__(self, *_a, **_k):
            pass

        def exec(self):
            return 1

        def name(self):
            return "kentmere_best"

        def rename_folder(self):
            return False

    monkeypatch.setattr("negpy.desktop.view.sidebar.library_tree.RenameRollDialog", _Dialog)
    widget._rename_roll(roll_id, "20260901/kentmere_400_1")

    assert roll_for_id(widget.repo, roll_id)["name"] == "20260901/kentmere_best"


def test_discovery_filters_popup_saves_one_filter_per_line(widget, monkeypatch):
    seen = []

    def _ask(_parent, _title, _label, text):
        seen.append(text)
        return "export\nraw_*\n", True

    monkeypatch.setattr(QInputDialog, "getMultiLineText", staticmethod(_ask))
    widget.controller.rediscover_rolls.return_value = (0, 2)

    assert widget.edit_discovery_filters() is True
    assert seen == ["export"]
    assert widget.repo.get_global_setting("roll_discovery_filters") == ["export", "raw_*"]
    widget.controller.rediscover_rolls.assert_called_once()


def test_cancelling_the_discovery_filters_popup_keeps_them(widget, monkeypatch):
    monkeypatch.setattr(QInputDialog, "getMultiLineText", staticmethod(lambda *a: ("", False)))

    assert widget.edit_discovery_filters() is False
    assert widget.repo.get_global_setting("roll_discovery_filters") is None


def test_deleting_a_folder_row_forgets_every_roll_under_it(widget, tree_dirs, monkeypatch):
    recognize_folder(widget.repo, str(tree_dirs / "roll_a"), name="scans/roll_a")
    recognize_folder(widget.repo, str(tree_dirs / "roll_b"), name="scans/roll_b")
    create_virtual_roll(widget.repo, "portra", [])
    widget.reload()
    folder = widget.tree.topLevelItem(_names(widget).index("scans"))
    assert folder.data(0, _FOLDER_ROLE) == [str(tree_dirs)]
    monkeypatch.setattr("negpy.desktop.view.sidebar.library_tree.confirm_delete_named", lambda *a, **k: True)

    widget._delete_folder(folder)

    assert _names(widget) == ["portra"]


def test_a_folder_row_shared_by_two_folders_deletes_the_rolls_of_both(widget, tmp_path, monkeypatch):
    for parent in ("a", "b"):
        (tmp_path / parent / "scans" / f"roll_{parent}").mkdir(parents=True)
    recognize_folder(widget.repo, str(tmp_path / "a" / "scans" / "roll_a"), name="scans/roll_a")
    recognize_folder(widget.repo, str(tmp_path / "b" / "scans" / "roll_b"), name="scans/roll_b")
    create_virtual_roll(widget.repo, "portra", [])
    widget.reload()
    folder = widget.tree.topLevelItem(_names(widget).index("scans"))
    paths = sorted(folder.data(0, _FOLDER_ROLE))
    assert paths == [str(tmp_path / "a" / "scans"), str(tmp_path / "b" / "scans")]
    assert folder.toolTip(0).split("\n") == folder.data(0, _FOLDER_ROLE)
    monkeypatch.setattr("negpy.desktop.view.sidebar.library_tree.confirm_delete_named", lambda *a, **k: True)

    widget._delete_folder(folder)

    assert _names(widget) == ["portra"]


def test_deleting_a_folder_row_keeps_the_rolls_the_filter_hides(widget, tmp_path, monkeypatch):
    for name in ("2023-01", "2024-01"):
        (tmp_path / "scans" / name).mkdir(parents=True)
        recognize_folder(widget.repo, str(tmp_path / "scans" / name), name=f"scans/{name}")
    widget.repo.save_global_setting("roll_import_sources", [str(tmp_path / "scans")])
    widget.reload()
    widget.filter_input.setText("2024")
    widget._apply_filter()
    folder = widget.tree.topLevelItem(0)
    monkeypatch.setattr("negpy.desktop.view.sidebar.library_tree.confirm_delete_named", lambda *a, **k: True)

    widget._delete_folder(folder)

    assert [entry["name"] for entry in saved_rolls(widget.repo).values()] == ["scans/2023-01"]
    assert widget.repo.get_global_setting("roll_import_sources") == [str(tmp_path / "scans")]


def test_a_parent_roll_sits_first_in_its_folder_row_and_goes_with_it(widget, tmp_path, monkeypatch):
    (tmp_path / "y" / "a" / "roll").mkdir(parents=True)
    recognize_folder(widget.repo, str(tmp_path / "y" / "a" / "roll"), name="a/roll")
    recognize_folder(widget.repo, str(tmp_path / "y" / "a"))
    widget.reload()
    assert _names(widget) == ["a"]
    folder = widget.tree.topLevelItem(0)
    assert [folder.child(i).text(0) for i in range(folder.childCount())] == ["a", "roll"]
    assert folder.data(0, _DETAIL_ROLE) == "2 rolls"
    monkeypatch.setattr("negpy.desktop.view.sidebar.library_tree.confirm_delete_named", lambda *a, **k: True)

    widget._delete_folder(folder)

    assert _names(widget) == []


def test_a_folder_row_takes_its_parent_rolls_place_in_the_sort(widget, tmp_path):
    for folder in ("a", "a-b", "a/roll"):
        (tmp_path / "y" / folder).mkdir(parents=True, exist_ok=True)
        recognize_folder(widget.repo, str(tmp_path / "y" / folder), name=f"y/{folder}")
    widget.reload()

    assert _names(widget) == ["a", "a-b"]
    assert widget.tree.topLevelItem(0).childCount() == 2


def test_a_folder_row_its_roll_left_is_dropped(widget, tmp_path):
    (tmp_path / "y" / "a" / "B" / "c").mkdir(parents=True)
    recognize_folder(widget.repo, str(tmp_path / "y" / "a" / "B"), name="Trip/B")
    recognize_folder(widget.repo, str(tmp_path / "y" / "a" / "B" / "c"), name="y/a/B/c")
    widget.reload()

    assert _names(widget) == ["y"]


def test_a_parent_roll_renamed_by_label_stays_in_its_folder_row(widget, tmp_path):
    (tmp_path / "y" / "a" / "roll").mkdir(parents=True)
    recognize_folder(widget.repo, str(tmp_path / "y" / "a" / "roll"), name="y/a/roll")
    recognize_folder(widget.repo, str(tmp_path / "y" / "a"), name="y/July misc")
    widget.reload()

    assert _names(widget) == ["a"]
    a = widget.tree.topLevelItem(0)
    assert [a.child(i).text(0) for i in range(a.childCount())] == ["July misc", "roll"]


def test_deleting_a_folder_row_names_its_parent_roll(widget, tmp_path, monkeypatch):
    (tmp_path / "y" / "a" / "roll").mkdir(parents=True)
    (tmp_path / "y" / "b" / "roll").mkdir(parents=True)
    recognize_folder(widget.repo, str(tmp_path / "y" / "a" / "roll"), name="y/a/roll")
    recognize_folder(widget.repo, str(tmp_path / "y" / "a"), name="y/July misc")
    recognize_folder(widget.repo, str(tmp_path / "y" / "b" / "roll"), name="y/b/roll")
    recognize_folder(widget.repo, str(tmp_path / "y" / "b" / "roll2"), name="y/b/roll2")
    said: list = []
    monkeypatch.setattr("negpy.desktop.view.sidebar.library_tree.confirm_delete_named", lambda *a, **k: said.append(k["informative"]))
    widget.reload()

    widget._delete_folder(widget.tree.topLevelItem(0))
    widget._delete_folder(widget.tree.topLevelItem(1))

    assert said[0].endswith("This also deletes the roll “y/July misc”.")
    assert "This also deletes" not in said[1]


def test_delete_says_what_the_roll_loses_by_kind(widget, tmp_path, monkeypatch):
    (tmp_path / "scans" / "roll_a").mkdir(parents=True)
    folder_id = recognize_folder(widget.repo, str(tmp_path / "scans" / "roll_a"), name="scans/roll_a")
    recognize_folder(widget.repo, str(tmp_path / "scans" / "roll_b"), name="scans/roll_b")
    set_id = create_virtual_roll(widget.repo, "Picks", [])
    said: list = []
    monkeypatch.setattr("negpy.desktop.view.sidebar.library_tree.confirm_delete_named", lambda *a, **k: said.append(k["informative"]))
    monkeypatch.setattr("negpy.desktop.view.sidebar.library_tree.confirm_delete_several", lambda *a, **k: said.append(k["informative"]))
    widget.reload()

    widget._delete_roll(folder_id, "roll_a")
    widget._delete_roll(set_id, "Picks")
    widget._delete_folder(
        next(widget.tree.topLevelItem(i) for i in range(widget.tree.topLevelItemCount()) if widget.tree.topLevelItem(i).childCount())
    )
    widget._delete_rolls([(folder_id, "roll_a")])
    widget._delete_rolls([(folder_id, "roll_a"), (set_id, "Picks")])

    shared = "The files and their shared edits stay."
    assert all(text.startswith(shared) and "film base" in text and "edits made only in" in text for text in said)
    assert "Refresh will not add it again." in said[0] and "list of frames" in said[1] and "Refresh" not in said[1]
    assert "Refresh will not add these rolls again." in said[2]
    assert "The folder roll's settings" in said[0] and "The virtual roll's list of frames" in said[1]
    assert "virtual roll loses" not in said[3] and said[4].endswith("A virtual roll loses its list of frames too.")


def test_import_folder_declined_at_the_confirm_opens_nothing(widget, tree_dirs, monkeypatch):
    monkeypatch.setattr("negpy.desktop.view.sidebar.library_tree.confirm_load_roll", lambda *a, **k: False)

    assert widget.import_folder(str(tree_dirs / "roll_a")) is False
    widget.controller.open_library_folder.assert_not_called()


def test_one_dropped_folder_imports_like_the_menu(widget, tree_dirs, monkeypatch):
    calls = []
    monkeypatch.setattr(widget, "import_folder", lambda path: calls.append(path) or True)

    assert widget.import_dropped([str(tree_dirs / "roll_a")]) is True
    assert calls == [str(tree_dirs / "roll_a")]


def test_several_dropped_roll_folders_become_rolls_and_none_opens(widget, tree_dirs):
    widget.controller.recognize_library_folder.side_effect = lambda folder: folder
    changed = []
    widget.rolls_changed.connect(lambda: changed.append(True))
    folders = [str(tree_dirs / "roll_b"), str(tree_dirs / "roll_a")]

    assert widget.import_dropped(folders) is True
    assert [c.args[0] for c in widget.controller.recognize_library_folder.call_args_list] == sorted(folders)
    widget.controller.import_subfolders_as_rolls.assert_not_called()
    widget.controller.open_library_folder.assert_not_called()
    assert changed == [True]


def test_several_dropped_folders_without_images_report_status(widget, tmp_path):
    (tmp_path / "empty_a").mkdir()
    (tmp_path / "empty_b").mkdir()
    widget.controller.import_subfolders_as_rolls.return_value = []

    assert widget.import_dropped([str(tmp_path / "empty_a"), str(tmp_path / "empty_b")]) is False
    widget.controller.set_status.assert_called_once()


def _real_imports(widget):
    from negpy.services.assets import rolls

    widget.controller.import_subfolders_as_rolls.side_effect = lambda parent: rolls.import_subfolders_as_rolls(widget.repo, parent)
    widget.controller.recognize_library_folder.side_effect = lambda folder: recognize_folder(widget.repo, folder)


@pytest.mark.parametrize("child_first", [False, True])
def test_a_parent_dropped_with_its_subfolder_counts_each_roll_once(widget, tree_dirs, child_first):
    _real_imports(widget)
    folders = [str(tree_dirs), str(tree_dirs / "roll_a")]

    assert widget.import_dropped(folders[::-1] if child_first else folders) is True
    assert sorted(entry["name"] for entry in saved_rolls(widget.repo).values()) == ["scans/roll_a", "scans/roll_b"]
    assert "2 rolls" in widget.controller.set_status.call_args.args[0]


def test_roll_folders_dropped_together_keep_their_import_source_names(widget, tree_dirs):
    from negpy.services.assets import rolls

    _real_imports(widget)
    rolls.import_subfolders_as_rolls(widget.repo, str(tree_dirs))
    for roll_id in list(saved_rolls(widget.repo)):
        rolls.delete_roll(widget.repo, roll_id)

    widget.import_dropped([str(tree_dirs / "roll_a"), str(tree_dirs / "roll_b")])

    assert sorted(entry["name"] for entry in saved_rolls(widget.repo).values()) == ["scans/roll_a", "scans/roll_b"]
    assert rolls.import_sources(widget.repo) == [str(tree_dirs)]


def test_a_dropped_folder_url_loses_its_trailing_slash(tree_dirs):
    mime = QMimeData()
    mime.setUrls([QUrl(QUrl.fromLocalFile(str(tree_dirs / "roll_a")).toString() + "/")])

    assert LibraryTree._dropped_folders(mime) == [str(tree_dirs / "roll_a")]


class _DropHost(QMainWindow):
    """Accepts every drag, like MainWindow, and records the drops that reach it."""

    def __init__(self, library):
        super().__init__()
        self.setAcceptDrops(True)
        self.drops = []
        central = QWidget()
        row = QHBoxLayout(central)
        self.filler = QWidget()
        self.filler.setMinimumSize(150, 300)
        row.addWidget(self.filler)
        row.addWidget(library)
        self.setCentralWidget(central)
        self.resize(600, 400)

    def dragEnterEvent(self, event):  # noqa: N802
        event.acceptProposedAction()

    def dragMoveEvent(self, event):  # noqa: N802
        event.acceptProposedAction()

    def dropEvent(self, event):  # noqa: N802
        self.drops.append([url.toLocalFile() for url in event.mimeData().urls()])
        event.acceptProposedAction()


def _drop(host, target, urls) -> None:
    """Drag *urls* onto *target* through the window, so Qt picks the widget as a real drag does."""
    mime = QMimeData()
    mime.setUrls(urls)
    pos = target.mapTo(host, target.rect().center())
    args = (Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    handle = host.windowHandle()
    QApplication.sendEvent(handle, QDragEnterEvent(pos, *args))
    QApplication.sendEvent(handle, QDragMoveEvent(pos, *args))
    QApplication.sendEvent(handle, QDropEvent(QPointF(pos), *args))
    QApplication.processEvents()


@pytest.fixture
def drop_host(widget, monkeypatch):
    dropped = []
    monkeypatch.setattr(widget, "import_dropped", lambda folders: dropped.append(folders) or True)
    host = _DropHost(widget)
    host.show()
    QApplication.processEvents()
    yield host, dropped
    host.close()


def test_a_folder_dropped_on_the_empty_library_is_imported(widget, tree_dirs, drop_host):
    host, dropped = drop_host
    assert widget.empty_label.isVisible()

    _drop(host, widget.empty_label, [QUrl.fromLocalFile(str(tree_dirs / "roll_a"))])

    assert dropped == [[str(tree_dirs / "roll_a")]]
    assert host.drops == []


def test_a_folder_dropped_on_the_roll_list_is_imported(widget, tree_dirs, drop_host):
    host, dropped = drop_host
    recognize_folder(widget.repo, str(tree_dirs / "roll_b"))
    widget.reload()
    QApplication.processEvents()
    assert widget.tree.isVisible()

    _drop(host, widget.tree.viewport(), [QUrl.fromLocalFile(str(tree_dirs / "roll_a"))])

    assert dropped == [[str(tree_dirs / "roll_a")]]
    assert host.drops == []


@pytest.mark.parametrize("kind", ["file", "folder_and_file", "remote"])
def test_anything_but_local_folders_goes_on_to_the_window(widget, tree_dirs, drop_host, kind):
    host, dropped = drop_host
    scan = QUrl.fromLocalFile(str(tree_dirs / "roll_a" / "a1.NEF"))
    urls = {
        "file": [scan],
        "folder_and_file": [QUrl.fromLocalFile(str(tree_dirs / "roll_b")), scan],
        "remote": [QUrl("https://example.com/roll_a")],
    }[kind]

    _drop(host, widget.empty_label, urls)

    assert dropped == []
    assert len(host.drops) == 1


def test_a_drop_outside_the_library_stays_with_the_window(widget, tree_dirs, drop_host):
    host, dropped = drop_host

    _drop(host, host.filler, [QUrl.fromLocalFile(str(tree_dirs / "roll_a"))])

    assert dropped == []
    drop = [[QUrl.fromLocalFile(p) for p in row] for row in host.drops]
    assert drop == [[QUrl.fromLocalFile(str(tree_dirs / "roll_a"))]]


def test_a_dropped_parent_folder_makes_each_roll_folder_a_roll(widget, tree_dirs):
    from negpy.services.assets import rolls

    widget.controller.import_subfolders_as_rolls.side_effect = lambda parent: rolls.import_subfolders_as_rolls(widget.repo, parent)
    host = _DropHost(widget)
    host.show()
    QApplication.processEvents()
    try:
        _drop(host, widget.empty_label, [QUrl.fromLocalFile(str(tree_dirs))])
    finally:
        host.close()

    assert sorted(entry["name"] for entry in saved_rolls(widget.repo).values()) == ["scans/roll_a", "scans/roll_b"]
    assert sorted(item.text(0) for item in widget._roll_items()) == ["roll_a", "roll_b"]
    assert widget.empty_label.isHidden()
    widget.controller.open_library_folder.assert_not_called()
    widget.controller.set_status.assert_called_once()
    assert host.drops == []


def test_a_virtual_roll_with_some_frames_gone_counts_them_and_one_with_all_gone_is_missing(widget, tree_dirs):
    roll_a = tree_dirs / "roll_a"
    create_virtual_roll(widget.repo, "picks", [str(roll_a / "a1.NEF"), str(tree_dirs / "roll_b" / "b1.NEF")])
    widget.reload()
    _check_folders(widget)
    item = widget.tree.topLevelItem(0)
    assert not item.data(0, _MISSING_ROLE) and _count(item) == "2 photos"

    roll_a.rename(tree_dirs / "moved")
    _check_folders(widget)

    assert not item.data(0, _MISSING_ROLE)
    assert item.data(0, _DETAIL_ROLE).startswith("2 photos · 1 missing")
    assert "not on disk" in item.toolTip(0)

    (tree_dirs / "roll_b").rename(tree_dirs / "moved_b")
    _check_folders(widget)

    assert item.data(0, _MISSING_ROLE) and item.data(0, _DETAIL_ROLE) == "files missing"


def test_a_virtual_roll_is_not_looked_up_on_disk_while_the_tree_builds(widget, tree_dirs, monkeypatch):
    create_virtual_roll(widget.repo, "picks", [str(tree_dirs / "gone" / "x.NEF")])
    looked = []
    monkeypatch.setattr("negpy.desktop.view.sidebar.library_tree._DiskCheck", lambda paths: looked.append(paths) or MagicMock())
    monkeypatch.setattr("negpy.desktop.view.sidebar.library_tree.QThreadPool.globalInstance", lambda: MagicMock())
    real_exists = __import__("os").path.exists
    monkeypatch.setattr("os.path.exists", lambda p: (_ for _ in ()).throw(AssertionError(p)) if "gone" in str(p) else real_exists(p))

    widget.reload()

    assert looked and not widget.tree.topLevelItem(0).data(0, _MISSING_ROLE)


def test_locate_repoints_a_virtual_rolls_gone_folder(widget, tree_dirs, monkeypatch):
    roll_a = tree_dirs / "roll_a"
    roll_id = create_virtual_roll(widget.repo, "picks", [str(roll_a / "a1.NEF")])
    moved = tree_dirs / "moved"
    roll_a.rename(moved)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(moved)))

    widget.locate_folder(roll_id)

    widget.controller.relink_member_folders.assert_called_once_with(roll_id, [(str(roll_a), str(moved))])


def test_locate_refuses_a_folder_without_the_virtual_rolls_frames(widget, tree_dirs, monkeypatch):
    roll_a = tree_dirs / "roll_a"
    roll_id = create_virtual_roll(widget.repo, "picks", [str(roll_a / "a1.NEF")])
    roll_a.rename(tree_dirs / "moved")
    picks = iter([str(tree_dirs / "roll_b"), ""])
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: next(picks)))
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: warnings.append(a)))

    widget.locate_folder(roll_id)

    assert warnings
    widget.controller.relink_member_folders.assert_not_called()


def test_locate_takes_a_virtual_rolls_folders_in_any_order(widget, tree_dirs, monkeypatch):
    roll_a, roll_b = tree_dirs / "roll_a", tree_dirs / "roll_b"
    roll_id = create_virtual_roll(widget.repo, "picks", [str(roll_a / "a1.NEF"), str(roll_b / "b1.NEF")])
    roll_a.rename(tree_dirs / "moved_a")
    roll_b.rename(tree_dirs / "moved_b")
    picks = iter([str(tree_dirs / "moved_b"), str(tree_dirs / "moved_a")])
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: next(picks)))

    widget.locate_folder(roll_id)

    widget.controller.relink_member_folders.assert_called_once_with(
        roll_id, [(str(roll_b), str(tree_dirs / "moved_b")), (str(roll_a), str(tree_dirs / "moved_a"))]
    )


def _menu_texts(widget, monkeypatch, item) -> list[str]:
    shown = []
    monkeypatch.setattr(
        "negpy.desktop.view.sidebar.library_tree.QMenu.exec", lambda menu, *a: shown.extend(a.text() for a in menu.actions())
    )
    widget.tree.setCurrentItem(item)
    widget._show_context_menu(widget.tree.visualItemRect(item).center())
    return shown


def test_a_virtual_roll_with_gone_files_offers_remove_missing_frames(widget, tree_dirs, monkeypatch):
    create_virtual_roll(widget.repo, "picks", [str(tree_dirs / "gone" / "x.NEF"), str(tree_dirs / "roll_b" / "b1.NEF")])
    (tree_dirs / "roll_b" / "deleted.NEF").write_bytes(b"x")
    widget.reload()
    _check_folders(widget)
    shown = _menu_texts(widget, monkeypatch, widget.tree.topLevelItem(0))
    assert "Remove Missing Frames…" in shown and "Locate Folder…" in shown


def test_a_deleted_file_in_a_present_folder_offers_only_remove_missing_frames(widget, tree_dirs, monkeypatch):
    create_virtual_roll(widget.repo, "picks", [str(tree_dirs / "roll_b" / "deleted.NEF"), str(tree_dirs / "roll_b" / "b1.NEF")])
    widget.reload()
    _check_folders(widget)
    item = widget.tree.topLevelItem(0)
    shown = _menu_texts(widget, monkeypatch, item)
    assert "Remove Missing Frames…" in shown and "Locate Folder…" not in shown
    assert item.data(0, _DETAIL_ROLE).startswith("2 photos · 1 missing")


def test_locate_refuses_a_folder_that_fits_two_missing_folders(widget, tree_dirs, monkeypatch):
    names = ["Image (1).NEF", "Image (2).NEF"]
    roll_id = create_virtual_roll(widget.repo, "picks", [str(tree_dirs / f / n) for f in ("Z_roll", "B_roll") for n in names])
    other = tree_dirs / "other"
    other.mkdir()
    for n in names:
        (other / n).write_bytes(b"x")
    picks = iter([str(other), ""])
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: next(picks)))
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: warnings.append(a[2])))

    widget.locate_folder(roll_id)

    assert warnings and "more than one" in warnings[0]
    widget.controller.relink_member_folders.assert_not_called()


def test_locate_finds_a_gone_subfolder_under_the_located_folder(widget, tree_dirs, monkeypatch):
    old = tree_dirs / "S" / "2024"
    roll_id = create_virtual_roll(widget.repo, "picks", [str(old / "a.NEF"), str(old / "rejects" / "r.NEF")])
    new = tree_dirs / "A" / "2024"
    (new / "rejects").mkdir(parents=True)
    (new / "a.NEF").write_bytes(b"x")
    (new / "rejects" / "r.NEF").write_bytes(b"x")
    picks = iter([str(new)])
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: next(picks)))

    widget.locate_folder(roll_id)

    widget.controller.relink_member_folders.assert_called_once_with(
        roll_id, [(str(old), str(new)), (str(old / "rejects"), str(new / "rejects"))]
    )


def test_locating_one_folder_relinks_the_sibling_folders_that_moved_with_it(widget, tree_dirs, monkeypatch):
    names = ("roll_x", "roll_y", "roll_z")
    roll_id = create_virtual_roll(widget.repo, "picks", [str(tree_dirs / "old" / n / f"{n}.NEF") for n in names])
    for n in names:
        (tree_dirs / "new" / n).mkdir(parents=True)
        (tree_dirs / "new" / n / f"{n}.NEF").write_bytes(b"x")
    picks = iter([str(tree_dirs / "new" / "roll_y")])
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: next(picks)))

    widget.locate_folder(roll_id)

    (called_id, moves), _ = widget.controller.relink_member_folders.call_args
    assert called_id == roll_id
    assert sorted(moves) == [(str(tree_dirs / "old" / n), str(tree_dirs / "new" / n)) for n in names]


def test_deleting_a_folder_row_forgets_the_rolls_a_discovery_filter_hides(widget, tmp_path, monkeypatch):
    from negpy.services.assets.rolls import all_rolls_sorted, import_sources, import_subfolders_as_rolls, prune_filtered_rolls
    from negpy.services.assets.rolls import set_discovery_filters

    for name in ("roll_a", "roll_c", "scratch/roll_b"):
        (tmp_path / "scans" / name).mkdir(parents=True)
        (tmp_path / "scans" / name / "1.tif").write_bytes(b"x")
    import_subfolders_as_rolls(widget.repo, str(tmp_path / "scans"))
    set_discovery_filters(widget.repo, ["scratch"])
    prune_filtered_rolls(widget.repo)
    widget.reload()
    assert [e["name"] for _rid, e in all_rolls_sorted(widget.repo)] == ["scans/roll_a", "scans/roll_c"]
    monkeypatch.setattr("negpy.desktop.view.sidebar.library_tree.confirm_delete_named", lambda *a, **k: True)

    widget._delete_folder(widget.tree.topLevelItem(0))

    assert saved_rolls(widget.repo) == {}
    assert import_sources(widget.repo) == []


def test_deleting_a_folder_row_does_not_name_a_parent_roll_the_filter_hides(widget, tmp_path, monkeypatch):
    (tmp_path / "y" / "a" / "roll").mkdir(parents=True)
    recognize_folder(widget.repo, str(tmp_path / "y" / "a" / "roll"), name="y/a/roll")
    recognize_folder(widget.repo, str(tmp_path / "y" / "a"), name="y/July misc")
    said: list = []
    monkeypatch.setattr("negpy.desktop.view.sidebar.library_tree.confirm_delete_named", lambda *a, **k: said.append(k["informative"]))
    widget.reload()
    widget.filter_input.setText("roll")

    widget._delete_folder(widget.tree.topLevelItem(0).child(0))

    assert "This also deletes" not in said[0]


def test_a_parent_roll_goes_into_the_row_its_name_starts(widget, tmp_path):
    for folder in ("P", "P/y", "P/z"):
        (tmp_path / folder).mkdir(parents=True, exist_ok=True)
    recognize_folder(widget.repo, str(tmp_path / "P" / "y"), name="x/y")
    recognize_folder(widget.repo, str(tmp_path / "P" / "z"), name="src/P/z")
    recognize_folder(widget.repo, str(tmp_path / "P"), name="src/P")
    widget.reload()

    rows = {widget.tree.topLevelItem(i).text(0): widget.tree.topLevelItem(i) for i in range(widget.tree.topLevelItemCount())}
    p = rows["src"].child(0)
    assert [p.child(i).text(0) for i in range(p.childCount())] == ["P", "z"]
    assert "x / y" in rows


def test_a_roll_saved_with_a_trailing_slash_is_not_a_parent_roll(widget, tmp_path, monkeypatch):
    (tmp_path / "Negatives" / "a").mkdir(parents=True)
    recognize_folder(widget.repo, str(tmp_path / "Negatives"))
    trailing = recognize_folder(widget.repo, str(tmp_path / "Negatives" / "a"), name="Negatives/a")
    store = widget.repo.get_global_setting(ROLLS_KEY)
    store[trailing] = {**store[trailing], "folder_path": f"{tmp_path / 'Negatives' / 'a'}/"}
    widget.repo.save_global_setting(ROLLS_KEY, store)
    said: list = []
    monkeypatch.setattr("negpy.desktop.view.sidebar.library_tree.confirm_delete_named", lambda *a, **k: said.append(k["informative"]))
    widget.reload()

    widget._delete_folder(widget.tree.topLevelItem(0))

    assert said[0].endswith("This also deletes the roll “Negatives”.")


def test_the_filter_key_focuses_the_filter_and_escape_clears_it(widget, tree_dirs):
    def visible_names() -> list[str]:
        return [
            widget.tree.topLevelItem(i).text(0)
            for i in range(widget.tree.topLevelItemCount())
            if not widget.tree.topLevelItem(i).isHidden()
        ]

    assert not widget.filter_input.isEnabled()
    assert widget.focus_filter_bar() is False

    recognize_folder(widget.repo, str(tree_dirs / "roll_a"), name="Portra 400")
    recognize_folder(widget.repo, str(tree_dirs / "roll_b"), name="HP5 Plus")
    widget.reload()
    widget.show()

    assert widget.filter_input.isEnabled()
    assert widget.focus_filter_bar() is True

    widget.filter_input.setText("portra")
    assert visible_names() == ["Portra 400"]
    # Repeated Cmd+F selects the text instead of wiping it.
    assert widget.focus_filter_bar() is True
    assert widget.filter_input.text() == "portra"
    assert widget.filter_input.selectedText() == "portra"

    widget.close_filter_bar()
    assert widget.filter_input.text() == ""
    assert visible_names() == ["HP5 Plus", "Portra 400"]


def test_the_filter_key_types_into_a_tree_in_a_floating_panel(widget, tree_dirs, qapp):
    recognize_folder(widget.repo, str(tree_dirs / "roll_a"), name="Portra 400")
    widget.reload()
    widget.show()
    photo = QWidget()
    photo.show()
    photo.activateWindow()
    qapp.processEvents()
    assert QApplication.activeWindow() is photo

    widget.focus_filter_bar()
    qapp.processEvents()
    assert QApplication.activeWindow() is widget and widget.filter_input.hasFocus()


def test_the_filter_clears_with_the_last_roll(widget, tree_dirs):
    roll_id = recognize_folder(widget.repo, str(tree_dirs / "roll_a"), name="Portra 400")
    widget.reload()
    widget.focus_filter_bar()
    widget.filter_input.setText("portra")

    delete_roll(widget.repo, roll_id)
    widget.reload()
    assert widget.filter_input.text() == ""
    assert not widget.filter_input.isEnabled()


# --- grouping ---------------------------------------------------------------


def _import_named(widget, tree_dirs, *names) -> list[str]:
    """Rolls of these names, each with a folder on disk."""
    for name in names:
        (tree_dirs / name).mkdir(parents=True, exist_ok=True)
    return [recognize_folder(widget.repo, str(tree_dirs / name), name=name) for name in names]


def test_the_one_folder_around_every_roll_has_no_row(widget, tree_dirs):
    _import_named(widget, tree_dirs, "scans/20260901/01", "scans/20260901/02", "scans/roll_c")
    create_virtual_roll(widget.repo, "picks", [])
    widget.reload()

    assert _names(widget) == ["20260901", "picks", "roll_c"]


def test_a_lone_folder_of_rolls_keeps_its_row(widget, tree_dirs):
    """Its name is the only date the rolls "01" and "02" have."""
    _import_named(widget, tree_dirs, "20260901/01", "20260901/02")
    widget.reload()

    assert _names(widget) == ["20260901"]


def test_a_folder_with_one_roll_is_one_row_that_still_opens_and_renames_the_roll(widget, tree_dirs, monkeypatch):
    first, _other = _import_named(widget, tree_dirs, "20260901/01", "roll_b")
    widget.reload()

    item = widget.tree.topLevelItem(0)
    assert item.text(0) == "20260901 / 01"
    widget._on_double_clicked(item, 0)
    widget.controller.open_roll.assert_called_once_with(first)
    monkeypatch.setattr(widget.tree, "itemAt", lambda pos: item)
    renamed = MagicMock()
    monkeypatch.setattr(widget, "_rename_roll", renamed)
    actions = _menu_with_distinct_actions(monkeypatch)
    widget._show_context_menu(QPoint(0, 0))
    actions["Rename…"].triggered.connect.call_args.args[0]()
    renamed.assert_called_once_with(first, "20260901/01")


def test_the_filter_reads_folder_names_and_a_folder_row_counts_its_matches(widget, tree_dirs):
    _import_named(widget, tree_dirs, "trip/portra_1", "trip/hp5", "trip/portra_2", "other")
    widget.reload()
    trip = widget.tree.topLevelItem(1)
    assert trip.data(0, _DETAIL_ROLE) == "3 rolls"

    widget.filter_input.setText("portra")
    assert trip.data(0, _DETAIL_ROLE) == "2 of 3 rolls"
    widget.filter_input.setText("trip")
    assert not any(trip.child(i).isHidden() for i in range(3)) and widget.tree.topLevelItem(0).isHidden()
    widget.filter_input.clear()
    assert trip.data(0, _DETAIL_ROLE) == "3 rolls"


def test_a_press_on_the_dots_of_a_row_under_a_gap_opens_its_menu(widget, tree_dirs, qapp):
    from PyQt6.QtTest import QTest

    from negpy.desktop.view.sidebar.library_tree import _GROUP_GAP, _ROW
    from negpy.desktop.view.widgets.flat_rows import more_rect

    _import_named(widget, tree_dirs, "a/1", "a/2", "b")
    widget.reload()
    widget.resize(500, 700)
    widget.show()
    qapp.processEvents()
    asked: list = []
    widget.tree.menu_requested.disconnect()
    widget.tree.menu_requested.connect(asked.append)

    rect = widget.tree.visualItemRect(widget.tree.topLevelItem(1))
    assert rect.height() == _ROW + _GROUP_GAP
    dots = more_rect(rect.adjusted(0, _GROUP_GAP, 0, 0))
    QTest.mousePress(widget.tree.viewport(), Qt.MouseButton.LeftButton, pos=dots.bottomLeft())
    assert asked == [dots.bottomLeft()] and not widget.tree.selectedItems()


def test_a_filter_opens_a_folded_folder_and_folds_it_again_without_saving(widget, tree_dirs):
    _import_named(widget, tree_dirs, "trip/portra", "trip/hp5", "other")
    widget.reload()
    trip = widget.tree.topLevelItem(1)
    trip.setExpanded(False)

    widget.filter_input.setText("portra")
    assert trip.isExpanded()
    widget.filter_input.clear()
    assert not trip.isExpanded()
    assert widget.repo.get_global_setting("library_collapsed_folders") == ["trip"]


# --- details card -----------------------------------------------------------


def test_the_details_card_follows_the_selection_and_falls_back_to_the_open_roll(widget, tree_dirs):
    open_id, other_id = _import_named(widget, tree_dirs, "a", "b")
    widget.reload()
    details = widget.details
    assert not details.open_btn.isEnabled() and not details.menu_btn.isEnabled()

    widget.controller.state.active_roll_id = open_id
    widget.reload()
    assert details.name_label.text() == "a"
    assert details.open_btn.isHidden() and not details.open_label.isHidden()

    widget.tree.setCurrentItem(widget.tree.topLevelItem(1))
    assert details.name_label.text() == "b" and details.open_label.isHidden()
    details.open_btn.click()
    widget.controller.open_roll.assert_called_once_with(other_id)


def test_the_details_card_sits_above_the_search_row_and_the_list(widget, tree_dirs, qapp):
    _import_named(widget, tree_dirs, "a", "b")
    widget.reload()
    widget.resize(500, 700)
    widget.show()
    qapp.processEvents()

    tops = [w.mapTo(widget, QPoint(0, 0)).y() for w in (widget.details_card, widget.filter_input, widget.tree)]
    assert tops == sorted(tops) and len(set(tops)) == 3


def test_the_details_card_of_a_missing_roll_locates_its_folder(widget, tmp_path, monkeypatch):
    roll_id = recognize_folder(widget.repo, str(tmp_path / "gone"), name="gone")
    widget.reload()
    widget.tree.setCurrentItem(widget.tree.topLevelItem(0))
    locate = MagicMock()
    monkeypatch.setattr(widget, "locate_folder", locate)

    assert widget.details.open_btn.text() == "Locate Folder…"
    widget.details.open_btn.click()

    locate.assert_called_once_with(roll_id)
    widget.controller.open_roll.assert_not_called()


def test_a_long_roll_hands_the_card_only_a_few_photos(widget):
    create_virtual_roll(widget.repo, "long", [f"/r/{i:03}.nef" for i in range(300)])
    widget.reload()

    photos = widget.tree.topLevelItem(0).data(0, _PHOTOS_ROLE)

    assert photos == [f"/r/{i:03}.nef" for i in (0, 50, 100, 150, 200, 250)]


# --- the done mark --------------------------------------------------------


def _open_menu(widget, monkeypatch, item) -> dict:
    monkeypatch.setattr(widget.tree, "itemAt", lambda pos: item)
    actions = _menu_with_distinct_actions(monkeypatch)
    widget._show_context_menu(QPoint(0, 0))
    return actions


def _trigger(action) -> None:
    action.triggered.connect.call_args.args[0]()


def _three_rolls(widget, *done: str) -> dict[str, str]:
    ids = {name: create_virtual_roll(widget.repo, name, []) for name in ("apple", "banana", "cherry")}
    set_rolls_done(widget.repo, [ids[name] for name in done], True)
    widget.reload()
    return ids


def _shown(widget) -> list[str]:
    return [item.text(0) for item in widget._roll_items() if not item.isHidden()]


def test_the_menu_marks_a_roll_done_and_clears_it(widget, monkeypatch):
    ids = _three_rolls(widget)
    item = widget.tree.topLevelItem(0)

    _trigger(_open_menu(widget, monkeypatch, item)["Mark as Done"])

    assert roll_for_id(widget.repo, ids["apple"])["done"]
    assert item.data(0, _DONE_ROLE) and "done" in item.data(0, _DETAIL_ROLE).split(" · ")
    assert item.data(0, Qt.ItemDataRole.AccessibleDescriptionRole) == "done"
    assert widget.controller.set_status.call_args.args[0] == "Marked “apple” as done"

    _trigger(_open_menu(widget, monkeypatch, item)["Mark as Not Done"])

    assert "done" not in roll_for_id(widget.repo, ids["apple"])
    assert not item.data(0, _DONE_ROLE) and item.data(0, Qt.ItemDataRole.AccessibleDescriptionRole) is None


def test_a_mixed_selection_is_marked_done_and_a_done_one_is_cleared(widget, monkeypatch):
    ids = _three_rolls(widget, "apple")
    for i in range(2):
        widget.tree.topLevelItem(i).setSelected(True)
    item = widget.tree.topLevelItem(0)

    _trigger(_open_menu(widget, monkeypatch, item)["Mark 2 Rolls as Done"])
    assert [bool(roll_for_id(widget.repo, i).get("done")) for i in ids.values()] == [True, True, False]

    _trigger(_open_menu(widget, monkeypatch, item)["Mark 2 Rolls as Not Done"])
    assert not any(roll_for_id(widget.repo, i).get("done") for i in ids.values())


def test_hide_done_rolls_keeps_the_open_roll_and_the_link_shows_them_again(widget, tmp_path):
    ids = _three_rolls(widget, "apple", "banana")
    widget.controller.state.active_roll_id = ids["banana"]

    widget.hide_done_action.setChecked(True)

    assert _shown(widget) == ["banana", "cherry"]
    assert widget.tally_label.text().startswith("2 of 3 rolls · <a")
    widget.controller.state.active_roll_id = ids["cherry"]
    widget.sync_ui()
    assert _shown(widget) == ["cherry"]
    assert _shown(_make(tmp_path)) == ["cherry"], "the choice is saved"

    widget.tally_label.linkActivated.emit("#done")

    assert not widget.hide_done_action.isChecked() and len(_shown(widget)) == 3
    assert widget.tally_label.text().startswith("3 rolls")


def test_a_typed_filter_finds_a_hidden_done_roll(widget):
    _three_rolls(widget, "apple")
    widget.hide_done_action.setChecked(True)
    widget.filter_input.setText("app")
    assert _shown(widget) == ["apple"]
    widget.filter_input.setText("done")
    assert _shown(widget) == ["apple"]
    widget.filter_input.clear()
    assert _shown(widget) == ["banana", "cherry"]


def test_a_roll_marked_out_of_view_leaves_the_bulk_menu(widget, monkeypatch):
    ids = _three_rolls(widget)
    widget.hide_done_action.setChecked(True)
    for i in range(3):
        widget.tree.topLevelItem(i).setSelected(True)
    widget._set_done([ids["apple"]], True)

    assert "Delete 2 Rolls…" in _open_menu(widget, monkeypatch, widget.tree.topLevelItem(1))


def test_the_shortcut_toggles_the_open_roll(widget):
    ids = _three_rolls(widget)
    widget.controller.state.active_roll_id = None
    widget.toggle_open_roll_done()
    widget.controller.state.active_roll_id = ids["apple"]
    widget.toggle_open_roll_done()
    assert [bool(roll_for_id(widget.repo, i).get("done")) for i in ids.values()] == [True, False, False]
    widget.toggle_open_roll_done()
    assert "done" not in roll_for_id(widget.repo, ids["apple"])


def test_a_done_roll_with_a_missing_folder_is_still_found_as_done(widget, tmp_path):
    roll_id = recognize_folder(widget.repo, str(tmp_path / "gone"))
    set_rolls_done(widget.repo, [roll_id], True)
    widget.reload()

    item = widget.tree.topLevelItem(0)
    assert item.data(0, _DONE_ROLE) and item.data(0, _DETAIL_ROLE) == "folder missing · done"
