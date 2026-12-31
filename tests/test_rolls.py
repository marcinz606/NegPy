"""A Roll is a navigation layer over a folder or a hand-built set of paths; it does not
scope or duplicate the edits themselves, with one exception: roll-wide defaults for a
handful of film, rig and scanning facts (see TestRollDefaults below)."""

import os
from dataclasses import replace
from unittest.mock import MagicMock

import pytest

from negpy.domain.models import ProcessConfig, WorkspaceConfig
from negpy.features.process.models import ProcessMode
from negpy.infrastructure.storage.repository import StorageRepository
from negpy.services.assets.rolls import (
    add_to_scene,
    baseline_label,
    create_scene,
    delete_scene,
    next_scene_name,
    remove_from_scenes,
    rename_scene,
    roll_scenes,
    scene_by_hash,
    scene_normalization,
    set_scene_normalization,
    ROLLS_KEY,
    add_members,
    all_rolls_sorted,
    create_virtual_roll,
    delete_roll,
    fork_edit,
    folder_roll_id_for_path,
    frame_override_cards,
    forget_import_sources,
    discovery_filters,
    import_sources,
    matches_discovery_filter,
    prune_filtered_rolls,
    set_discovery_filters,
    import_subfolders_as_rolls,
    is_forked,
    recognize_folder,
    next_roll_name,
    outside_folder,
    roll_folder_name,
    rename_folder_roll_disk,
    rename_roll,
    resolve_roll_baseline,
    resolve_roll_config,
    roll_defaults,
    roll_edit_hash,
    roll_for_id,
    roll_normalization,
    rolls_containing_path,
    saved_rolls,
    set_frame_override,
    set_roll_defaults,
    set_roll_normalization,
    frame_is_outlier,
    unfork_edit,
    unforked_hash,
    virtual_rolls,
)


def _repo() -> MagicMock:
    """A repository whose global settings live in a dict, so a write is readable back."""
    repo = MagicMock(spec=StorageRepository)
    store: dict = {}
    repo.get_global_setting.side_effect = lambda key, default=None: store.get(key, default)
    repo.save_global_setting.side_effect = lambda key, value: store.__setitem__(key, value)
    repo.settings = store
    return repo


def test_recognize_folder_names_it_from_the_path():
    repo = _repo()
    roll_id = recognize_folder(repo, "/scans/2024-10-portra")
    entry = roll_for_id(repo, roll_id)
    assert entry["kind"] == "folder"
    assert entry["folder_path"] == "/scans/2024-10-portra"
    assert entry["name"] == "2024-10-portra"
    assert entry["extra_paths"] == []


def test_recognize_folder_under_an_import_source_nests_like_an_import(tmp_path):
    repo = _repo()
    (tmp_path / "scans" / "old").mkdir(parents=True)
    (tmp_path / "scans" / "old" / "a.tif").write_bytes(b"")
    import_subfolders_as_rolls(repo, str(tmp_path / "scans"))
    roll_id = recognize_folder(repo, str(tmp_path / "scans" / "2026" / "new"))
    assert roll_for_id(repo, roll_id)["name"] == "scans/2026/new"
    assert roll_for_id(repo, recognize_folder(repo, "/elsewhere/roll"))["name"] == "roll"


def test_recognize_folder_nests_under_an_import_source_on_windows(monkeypatch):
    import ntpath
    from types import SimpleNamespace

    from negpy.services.assets import rolls

    monkeypatch.setattr(rolls, "os", SimpleNamespace(path=ntpath, sep="\\"))
    repo = _repo()
    repo.save_global_setting(rolls.IMPORT_SOURCES_KEY, ["D:\\Photos\\Scans"])
    roll_id = recognize_folder(repo, "d:/photos/scans/2026\\New")
    assert roll_for_id(repo, roll_id)["name"] == "Scans/2026/New"
    assert roll_for_id(repo, recognize_folder(repo, "E:\\Photos\\Scans\\x"))["name"] == "x"


def test_recognize_folder_is_idempotent():
    repo = _repo()
    first = recognize_folder(repo, "/scans/roll_a")
    second = recognize_folder(repo, "/scans/roll_a")
    assert first == second
    assert len(saved_rolls(repo)) == 1


def test_folder_roll_id_for_path_finds_a_recognized_folder():
    repo = _repo()
    assert folder_roll_id_for_path(repo, "/scans/roll_a") is None
    roll_id = recognize_folder(repo, "/scans/roll_a")
    assert folder_roll_id_for_path(repo, "/scans/roll_a") == roll_id


def test_create_virtual_roll_stores_the_exact_member_list():
    repo = _repo()
    roll_id = create_virtual_roll(repo, "Portra", ["/a.nef", "/b.nef"])
    entry = roll_for_id(repo, roll_id)
    assert entry["kind"] == "virtual"
    assert entry["name"] == "Portra"
    assert entry["member_paths"] == ["/a.nef", "/b.nef"]


def test_a_folder_roll_gains_no_file_from_another_folder():
    repo = _repo()
    roll_id = recognize_folder(repo, "/scans/roll_a")
    assert add_members(repo, roll_id, ["/scans/roll_a/1.tif", "/scans/roll_a/sub/2.tif", "/elsewhere/c.nef"]) == []
    entry = roll_for_id(repo, roll_id)
    assert entry["extra_paths"] == []
    assert "member_paths" not in entry


def test_folder_scope_finds_the_one_folder_and_the_files_it_lacks(tmp_path):
    from negpy.services.assets.rolls import folder_scope

    folder = tmp_path / "500T"
    (folder / "sub").mkdir(parents=True)
    for name in ("a1.tif", "a2.tif", "a3.tif", "a3_IR.tif"):
        (folder / name).write_bytes(b"1")
    (folder / "sub" / "s.tif").write_bytes(b"1")
    a1, a2 = str(folder / "a1.tif"), str(folder / "a2.tif")

    found, missing = folder_scope([a1, a2])
    assert os.path.normcase(found) == os.path.normcase(str(folder))
    assert [os.path.basename(p) for p in missing] == ["a3.tif"], "an IR sidecar and a subfolder are not the folder's files"
    assert folder_scope([a1, str(folder / "sub" / "s.tif")]) == (None, [])
    assert folder_scope([]) == (None, [])


def test_create_folder_roll_names_it_after_its_folder_and_leaves_out_the_rest(tmp_path):
    from negpy.services.assets.rolls import DISMISSED_FOLDERS_KEY, create_folder_roll

    repo = _repo()
    folder = str(tmp_path / "500T")
    repo.save_global_setting(DISMISSED_FOLDERS_KEY, [folder])
    roll_id = create_folder_roll(repo, folder, [folder + "/a3.tif"])
    entry = roll_for_id(repo, roll_id)
    assert (entry["kind"], entry["name"], entry["excluded_paths"]) == ("folder", "500T", [folder + "/a3.tif"])
    assert repo.get_global_setting(DISMISSED_FOLDERS_KEY) == []


def test_convert_to_folder_roll_keeps_the_id_and_every_record_keyed_by_it(tmp_path):
    from negpy.services.assets.rolls import DISMISSED_FOLDERS_KEY, convert_to_folder_roll, create_scene

    repo = _repo()
    folder = str(tmp_path / "500T")
    roll_id = create_virtual_roll(repo, "Picks", [folder + "/a1.tif"])
    set_roll_defaults(repo, roll_id, film_stock_id="portra400")
    set_frame_override(repo, roll_id, "h1", "film", True)
    scene = create_scene(repo, roll_id, "Beach", ["h1"])
    repo.save_global_setting(DISMISSED_FOLDERS_KEY, [folder])
    before = roll_for_id(repo, roll_id)

    assert convert_to_folder_roll(repo, roll_id, folder, [folder + "/a2.tif"]) == "500T"

    entry = roll_for_id(repo, roll_id)
    assert (entry["kind"], entry["name"], entry["folder_path"]) == ("folder", "500T", folder)
    assert entry["excluded_paths"] == [folder + "/a2.tif"] and "member_paths" not in entry
    for key in ("defaults", "frame_overrides", "scenes", "created_at"):
        assert entry[key] == before[key]
    assert scene in entry["scenes"]
    assert folder_roll_id_for_path(repo, folder) == roll_id
    assert repo.get_global_setting(DISMISSED_FOLDERS_KEY) == []
    assert convert_to_folder_roll(repo, roll_id, folder, []) == "", "a folder roll is not converted again"


def test_outside_folder_names_the_files_a_folder_roll_cannot_hold():
    repo = _repo()
    roll_id = recognize_folder(repo, "/scans/roll_a")
    paths = ["/scans/roll_a/1.tif", "/scans/roll_a/sub/2.tif", "/elsewhere/c.nef"]
    assert outside_folder(repo, roll_id, paths) == ["/scans/roll_a/sub/2.tif", "/elsewhere/c.nef"]
    assert outside_folder(repo, create_virtual_roll(repo, "Picks", []), paths) == []


@pytest.mark.parametrize(
    ("text", "name"), [("", "Roll001"), ("  Summer 2026  ", "Summer 2026"), ("..", None), ("a/b", None), ("a\\b", None), ("a\0b", None)]
)
def test_roll_folder_name(text, name):
    assert roll_folder_name(text) == name


def test_add_members_extends_a_virtual_rolls_member_paths():
    repo = _repo()
    roll_id = create_virtual_roll(repo, "Portra", ["/a.nef"])
    add_members(repo, roll_id, ["/b.nef"])
    assert roll_for_id(repo, roll_id)["member_paths"] == ["/a.nef", "/b.nef"]


def test_add_members_does_not_duplicate():
    repo = _repo()
    roll_id = create_virtual_roll(repo, "Portra", ["/a.nef"])
    add_members(repo, roll_id, ["/a.nef"])
    assert roll_for_id(repo, roll_id)["member_paths"] == ["/a.nef"]


def test_add_members_on_unknown_roll_is_a_noop():
    repo = _repo()
    add_members(repo, "not-a-real-id", ["/a.nef"])
    assert saved_rolls(repo) == {}


def test_rename_and_delete_roll():
    repo = _repo()
    roll_id = create_virtual_roll(repo, "Portra", [])
    rename_roll(repo, roll_id, "Portra 400")
    assert roll_for_id(repo, roll_id)["name"] == "Portra 400"

    delete_roll(repo, roll_id)
    assert roll_for_id(repo, roll_id) is None
    assert saved_rolls(repo) == {}


def test_rename_folder_roll_disk_renames_and_updates_folder_path(tmp_path):
    repo = _repo()
    old = tmp_path / "roll_a"
    old.mkdir()
    (old / "frame001.tif").write_bytes(b"x")
    roll_id = recognize_folder(repo, str(old))

    new_path = rename_folder_roll_disk(repo, roll_id, "roll_b")

    assert new_path == str(tmp_path / "roll_b")
    assert not old.exists()
    assert (tmp_path / "roll_b" / "frame001.tif").exists()
    assert roll_for_id(repo, roll_id)["folder_path"] == new_path


def test_rename_folder_roll_disk_refuses_a_sibling_collision(tmp_path):
    repo = _repo()
    old = tmp_path / "roll_a"
    old.mkdir()
    (tmp_path / "roll_b").mkdir()
    roll_id = recognize_folder(repo, str(old))

    assert rename_folder_roll_disk(repo, roll_id, "roll_b") is None
    assert old.exists()
    assert roll_for_id(repo, roll_id)["folder_path"] == str(old)


def test_rename_folder_roll_disk_same_name_is_a_noop_success(tmp_path):
    repo = _repo()
    old = tmp_path / "roll_a"
    old.mkdir()
    roll_id = recognize_folder(repo, str(old))

    assert rename_folder_roll_disk(repo, roll_id, "roll_a") == str(old)
    assert old.exists()


def test_rename_folder_roll_disk_on_a_virtual_roll_is_a_noop(tmp_path):
    repo = _repo()
    roll_id = create_virtual_roll(repo, "Portra", [])
    assert rename_folder_roll_disk(repo, roll_id, "anything") is None


def test_rename_folder_roll_disk_missing_folder_is_a_noop(tmp_path):
    repo = _repo()
    roll_id = recognize_folder(repo, str(tmp_path / "gone"))
    assert rename_folder_roll_disk(repo, roll_id, "roll_b") is None


def test_virtual_rolls_lists_only_virtual_ones_sorted_by_name():
    repo = _repo()
    recognize_folder(repo, "/scans/roll_a")
    create_virtual_roll(repo, "Zebra", [])
    create_virtual_roll(repo, "apple", [])

    names = [entry["name"] for _id, entry in virtual_rolls(repo)]
    assert names == ["apple", "Zebra"]


def test_all_rolls_sorted_lists_every_kind_by_name():
    repo = _repo()
    recognize_folder(repo, "/scans/roll_a", name="Zebra")
    create_virtual_roll(repo, "apple", [])

    names = [entry["name"] for _id, entry in all_rolls_sorted(repo)]
    assert names == ["apple", "Zebra"]


def _roll_dir(path, *images):
    path.mkdir(parents=True, exist_ok=True)
    for name in images or ("f1.tif",):
        (path / name).write_bytes(b"x")
    return path


def test_import_subfolders_as_rolls_finds_nested_roll_folders(tmp_path):
    tmp_path = tmp_path / "scans"
    _roll_dir(tmp_path / "2024" / "roll_a")
    _roll_dir(tmp_path / "2024" / "summer" / "roll_b")
    _roll_dir(tmp_path / ".hidden")
    (tmp_path / "empty").mkdir()
    repo = _repo()

    roll_ids = import_subfolders_as_rolls(repo, str(tmp_path))

    names = sorted(roll_for_id(repo, rid)["name"] for rid in roll_ids)
    assert names == ["scans/2024/roll_a", "scans/2024/summer/roll_b"]
    # A folder with no images of its own is not a roll.
    assert folder_roll_id_for_path(repo, str(tmp_path / "2024")) is None


def test_import_subfolders_as_rolls_walks_into_a_roll_folder_but_not_its_export(tmp_path):
    _roll_dir(tmp_path / "roll_a")
    _roll_dir(tmp_path / "roll_a" / "TIFF", "f1.tif")
    _roll_dir(tmp_path / "roll_a" / "export", "f1_export.tif")
    repo = _repo()

    import_subfolders_as_rolls(repo, str(tmp_path))

    assert folder_roll_id_for_path(repo, str(tmp_path / "roll_a")) is not None
    assert roll_for_id(repo, folder_roll_id_for_path(repo, str(tmp_path / "roll_a" / "TIFF")))["name"] == f"{tmp_path.name}/roll_a/TIFF"
    assert folder_roll_id_for_path(repo, str(tmp_path / "roll_a" / "export")) is None


def test_import_subfolders_as_rolls_names_each_roll_by_its_path_from_the_picked_folder(tmp_path):
    day = tmp_path / "20260901"
    _roll_dir(day / "kentmere_400_1")
    _roll_dir(day / "kentmere_400_2")
    repo = _repo()

    roll_ids = import_subfolders_as_rolls(repo, str(day))

    names = sorted(roll_for_id(repo, rid)["name"] for rid in roll_ids)
    assert names == ["20260901/kentmere_400_1", "20260901/kentmere_400_2"]


def test_import_subfolders_as_rolls_names_a_picked_roll_folder_by_its_own_name(tmp_path):
    roll = _roll_dir(tmp_path / "kentmere_400_1")
    repo = _repo()

    [roll_id] = import_subfolders_as_rolls(repo, str(roll))

    assert roll_for_id(repo, roll_id)["name"] == "kentmere_400_1"


def test_import_subfolders_as_rolls_is_idempotent_per_subfolder(tmp_path):
    _roll_dir(tmp_path / "roll_a")
    repo = _repo()

    first = import_subfolders_as_rolls(repo, str(tmp_path))
    second = import_subfolders_as_rolls(repo, str(tmp_path))

    assert first == second
    assert len(saved_rolls(repo)) == 1


def test_import_subfolders_as_rolls_remembers_the_parent_as_a_source(tmp_path):
    _roll_dir(tmp_path / "roll_a")
    repo = _repo()

    import_subfolders_as_rolls(repo, str(tmp_path))
    import_subfolders_as_rolls(repo, str(tmp_path))

    assert import_sources(repo) == [str(tmp_path)]


def test_import_subfolders_as_rolls_can_skip_a_deleted_folder_roll(tmp_path):
    roll_a = _roll_dir(tmp_path / "roll_a")
    _roll_dir(tmp_path / "roll_b")
    repo = _repo()
    import_subfolders_as_rolls(repo, str(tmp_path))
    delete_roll(repo, folder_roll_id_for_path(repo, str(roll_a)))

    import_subfolders_as_rolls(repo, str(tmp_path), skip_dismissed=True)
    assert folder_roll_id_for_path(repo, str(roll_a)) is None
    assert len(saved_rolls(repo)) == 1

    import_subfolders_as_rolls(repo, str(tmp_path))
    assert folder_roll_id_for_path(repo, str(roll_a)) is not None


def test_recognizing_a_deleted_folder_by_hand_lets_discovery_find_it_again(tmp_path):
    roll_a = _roll_dir(tmp_path / "roll_a")
    repo = _repo()
    import_subfolders_as_rolls(repo, str(tmp_path))
    delete_roll(repo, folder_roll_id_for_path(repo, str(roll_a)))
    roll_id = recognize_folder(repo, str(roll_a))

    assert import_subfolders_as_rolls(repo, str(tmp_path), skip_dismissed=True) == [roll_id]


def test_import_subfolders_as_rolls_on_a_missing_parent_returns_nothing():
    repo = _repo()
    assert import_subfolders_as_rolls(repo, "/does/not/exist") == []
    assert import_sources(repo) == []


def test_roll_edit_hash_suffixes_the_roll_id():
    assert roll_edit_hash("abc123", "r1") == "abc123#roll:r1"


def test_roll_edit_hash_preserves_a_half_frame_suffix():
    """A half-frame asset's own suffix (``#1``/``#2``) survives, so each half forks to
    its own identity rather than collapsing together."""
    assert roll_edit_hash("abc123#1", "r1") == "abc123#1#roll:r1"


def test_unforked_hash_strips_only_the_roll_suffix():
    assert unforked_hash("abc123#roll:r1") == "abc123"
    assert unforked_hash("abc123#1#roll:r1") == "abc123#1"
    assert unforked_hash("abc123#1") == "abc123#1"
    assert unforked_hash("abc123") == "abc123"


def test_fork_edit_seeds_the_forked_hash_and_marks_it_forked():
    repo = _repo()
    roll_id = create_virtual_roll(repo, "Portra", ["/a.nef"])
    config = object()

    forked = fork_edit(repo, roll_id, "abc123", "/a.nef", config)

    assert forked == "abc123#roll:" + roll_id
    repo.save_file_settings.assert_called_once_with(forked, config, file_path="/a.nef")
    assert is_forked(repo, roll_id, "abc123")


def test_fork_edit_on_an_unknown_roll_is_a_noop():
    repo = _repo()
    forked = fork_edit(repo, "not-a-real-id", "abc123", "/a.nef", object())
    assert forked == "abc123"
    repo.save_file_settings.assert_not_called()


def test_is_forked_is_false_before_forking():
    repo = _repo()
    roll_id = create_virtual_roll(repo, "Portra", ["/a.nef"])
    assert not is_forked(repo, roll_id, "abc123")


def test_unfork_edit_reverses_fork_edit():
    repo = _repo()
    roll_id = create_virtual_roll(repo, "Portra", ["/a.nef"])
    forked = fork_edit(repo, roll_id, "abc123", "/a.nef", object())

    unfork_edit(repo, roll_id, "abc123")

    assert not is_forked(repo, roll_id, "abc123")
    repo.delete_file_settings.assert_called_once_with(forked)


def test_rolls_containing_path_finds_a_file_directly_in_a_folder_roll(tmp_path):
    repo = _repo()
    folder = tmp_path / "roll_a"
    folder.mkdir()
    roll_id = recognize_folder(repo, str(folder))
    assert rolls_containing_path(repo, str(folder / "frame001.tif")) == [roll_id]


def test_rolls_containing_path_leaves_out_a_subfolders_file(tmp_path):
    """The walk of a folder roll never opens a subfolder, so its files are not members."""
    repo = _repo()
    folder = tmp_path / "roll_a"
    (folder / "picks").mkdir(parents=True)
    parent = recognize_folder(repo, str(folder))
    assert rolls_containing_path(repo, str(folder / "picks" / "p1.tif")) == []
    picks = recognize_folder(repo, str(folder / "picks"))
    assert rolls_containing_path(repo, str(folder / "picks" / "p1.tif")) == [picks]
    assert rolls_containing_path(repo, str(folder / "a1.tif")) == [parent]


def test_rolls_containing_path_ignores_an_old_extra_path():
    """A folder roll holds only its folder's files, whatever an older version stored in extra_paths."""
    repo = _repo()
    roll_id = recognize_folder(repo, "/scans/roll_a")
    store = dict(saved_rolls(repo))
    store[roll_id] = {**store[roll_id], "extra_paths": ["/elsewhere/c.nef"]}
    repo.save_global_setting(ROLLS_KEY, store)
    assert rolls_containing_path(repo, "/elsewhere/c.nef") == []


def test_rolls_containing_path_finds_a_virtual_rolls_member():
    repo = _repo()
    roll_id = create_virtual_roll(repo, "Portra", ["/a.nef"])
    assert rolls_containing_path(repo, "/a.nef") == [roll_id]


def test_rolls_containing_path_lists_every_matching_roll(tmp_path):
    repo = _repo()
    folder = tmp_path / "roll_a"
    folder.mkdir()
    frame = folder / "frame001.tif"
    folder_roll = recognize_folder(repo, str(folder))
    virtual_roll = create_virtual_roll(repo, "Picks", [str(frame)])
    assert sorted(rolls_containing_path(repo, str(frame))) == sorted([folder_roll, virtual_roll])


def test_rolls_containing_path_is_empty_for_an_unshared_path():
    repo = _repo()
    create_virtual_roll(repo, "Portra", ["/a.nef"])
    assert rolls_containing_path(repo, "/unrelated.nef") == []


class TestRollDefaults:
    """Film, rig and scanning facts a roll shares across every member frame, unless a
    frame has locked the owning card to its own value."""

    def test_a_field_with_no_roll_default_leaves_the_frame_alone(self):
        repo = _repo()
        roll_id = create_virtual_roll(repo, "Portra", [])
        config = WorkspaceConfig(process=ProcessConfig(linear_raw=True))

        resolved = resolve_roll_config(repo, roll_id, "h1", config)

        assert resolved is config

    def test_a_roll_default_overrides_the_frames_own_value(self):
        repo = _repo()
        roll_id = create_virtual_roll(repo, "Portra", [])
        set_roll_defaults(repo, roll_id, highlight_reconstruction=2)

        resolved = resolve_roll_config(repo, roll_id, "h1", WorkspaceConfig(process=ProcessConfig(highlight_reconstruction=0)))

        assert resolved.process.highlight_reconstruction == 2

    def test_a_slide_roll_default_carries_the_slide_cast_removal_default(self):
        from negpy.features.process.models import ProcessMode, cast_removal_for_mode

        repo = _repo()
        roll_id = create_virtual_roll(repo, "Velvia", [])
        set_roll_defaults(repo, roll_id, process_mode=ProcessMode.E6, positive_source=True)
        frame = WorkspaceConfig()

        resolved = resolve_roll_config(repo, roll_id, "h1", frame)

        assert resolved.process.process_mode == ProcessMode.E6
        assert resolved.process.positive_source is True
        assert resolved.exposure.cast_removal_strength == cast_removal_for_mode(ProcessMode.E6, frame.exposure.cast_removal_strength)
        assert resolved.exposure.auto_exposure is False

    def test_no_roll_id_leaves_the_frame_alone(self):
        repo = _repo()
        assert resolve_roll_config(repo, None, "h1", WorkspaceConfig()) == WorkspaceConfig()

    def test_locking_a_card_keeps_that_frames_own_value(self):
        repo = _repo()
        roll_id = create_virtual_roll(repo, "Portra", [])
        set_roll_defaults(repo, roll_id, highlight_reconstruction=2, hue_trim=4.0)
        set_frame_override(repo, roll_id, "h1", "demosaic", locked=True)

        resolved = resolve_roll_config(repo, roll_id, "h1", WorkspaceConfig(process=ProcessConfig(highlight_reconstruction=0)))

        # demosaic (Raw Decode) is locked, so highlight_reconstruction keeps the frame's own value...
        assert resolved.process.highlight_reconstruction == 0
        # ...but sensor (a different card) is not locked, so it still takes the roll default.
        assert resolved.process.hue_trim == 4.0

    def test_locking_does_not_affect_a_different_frame_in_the_same_roll(self):
        repo = _repo()
        roll_id = create_virtual_roll(repo, "Portra", [])
        set_roll_defaults(repo, roll_id, highlight_reconstruction=2)
        set_frame_override(repo, roll_id, "h1", "sensor", locked=True)

        resolved = resolve_roll_config(repo, roll_id, "h2", WorkspaceConfig(process=ProcessConfig(highlight_reconstruction=0)))

        assert resolved.process.highlight_reconstruction == 2

    def test_unlocking_a_card_reverts_to_the_roll_default(self):
        repo = _repo()
        roll_id = create_virtual_roll(repo, "Portra", [])
        set_roll_defaults(repo, roll_id, highlight_reconstruction=2)
        set_frame_override(repo, roll_id, "h1", "sensor", locked=True)
        set_frame_override(repo, roll_id, "h1", "sensor", locked=False)

        resolved = resolve_roll_config(repo, roll_id, "h1", WorkspaceConfig(process=ProcessConfig(highlight_reconstruction=0)))

        assert resolved.process.highlight_reconstruction == 2
        assert frame_override_cards(repo, roll_id, "h1") == set()

    def test_frame_override_cards_is_empty_for_an_unknown_roll(self):
        repo = _repo()
        assert frame_override_cards(repo, "not-a-real-id", "h1") == set()

    def test_set_roll_defaults_on_unknown_roll_is_a_noop(self):
        repo = _repo()
        set_roll_defaults(repo, "not-a-real-id", linear_raw=True)
        assert saved_rolls(repo) == {}

    def test_roll_defaults_reads_back_what_was_set(self):
        repo = _repo()
        roll_id = create_virtual_roll(repo, "Portra", [])
        set_roll_defaults(repo, roll_id, linear_raw=True)
        set_roll_defaults(repo, roll_id, hue_trim=2.5)

        assert roll_defaults(repo, roll_id) == {"linear_raw": True, "hue_trim": 2.5}

    def test_process_mode_follows_the_roll_unless_the_film_card_is_locked(self):
        """process_mode is a roll default on the "film" card, like everything else --
        locking a different card leaves it following the roll."""
        repo = _repo()
        roll_id = create_virtual_roll(repo, "Portra", [])
        set_roll_defaults(repo, roll_id, process_mode=ProcessMode.BW)
        set_frame_override(repo, roll_id, "h1", "sensor", locked=True)
        set_frame_override(repo, roll_id, "h1", "demosaic", locked=True)
        set_frame_override(repo, roll_id, "h1", "process", locked=True)

        resolved = resolve_roll_config(repo, roll_id, "h1", WorkspaceConfig(process=ProcessConfig(process_mode=ProcessMode.C41)))

        assert resolved.process.process_mode == ProcessMode.BW

    def test_process_mode_can_be_locked_away_on_the_film_card(self):
        repo = _repo()
        roll_id = create_virtual_roll(repo, "Portra", [])
        set_roll_defaults(repo, roll_id, process_mode=ProcessMode.BW)
        set_frame_override(repo, roll_id, "h1", "film", locked=True)

        resolved = resolve_roll_config(repo, roll_id, "h1", WorkspaceConfig(process=ProcessConfig(process_mode=ProcessMode.C41)))

        assert resolved.process.process_mode == ProcessMode.C41

    def test_positive_source_follows_the_roll_unless_the_film_card_is_locked(self):
        """Positive is a roll default on the same "film" card as process_mode."""
        repo = _repo()
        roll_id = create_virtual_roll(repo, "Portra", [])
        set_roll_defaults(repo, roll_id, positive_source=True)
        set_frame_override(repo, roll_id, "h1", "sensor", locked=True)
        set_frame_override(repo, roll_id, "h1", "demosaic", locked=True)
        set_frame_override(repo, roll_id, "h1", "process", locked=True)

        resolved = resolve_roll_config(
            repo, roll_id, "h1", WorkspaceConfig(process=ProcessConfig(process_mode=ProcessMode.E6, positive_source=False))
        )

        assert resolved.process.positive_source is True

    def test_a_geometry_field_follows_the_roll_unless_its_card_is_locked(self):
        """Roll defaults span config sections: Lens Correction lives on GeometryConfig."""
        repo = _repo()
        roll_id = create_virtual_roll(repo, "Portra", [])
        set_roll_defaults(repo, roll_id, distortion_k1=0.02)

        assert resolve_roll_config(repo, roll_id, "h1", WorkspaceConfig()).geometry.distortion_k1 == 0.02
        set_frame_override(repo, roll_id, "h1", "lens", locked=True)
        assert resolve_roll_config(repo, roll_id, "h1", WorkspaceConfig()).geometry.distortion_k1 == 0.0

    def test_flat_field_follows_the_roll_unless_its_card_is_locked(self):
        repo = _repo()
        roll_id = create_virtual_roll(repo, "Portra", [])
        set_roll_defaults(repo, roll_id, apply=True, profile_id="rig-1")

        assert resolve_roll_config(repo, roll_id, "h1", WorkspaceConfig()).flatfield.profile_id == "rig-1"

        set_frame_override(repo, roll_id, "h1", "flatfield", locked=True)
        assert resolve_roll_config(repo, roll_id, "h1", WorkspaceConfig()).flatfield.profile_id == ""

    def test_the_fade_survivals_follow_the_roll_on_their_own_card(self):
        """The survivals are their own "fade" card, so a frame can keep its own Estimate
        while it still takes the roll's crosstalk, and the other way round."""
        repo = _repo()
        roll_id = create_virtual_roll(repo, "Velvia", [])
        set_roll_defaults(repo, roll_id, fade_ratio_g=0.5, fade_ratio_r=0.5, crosstalk_strength=0.4)
        frame = WorkspaceConfig(process=ProcessConfig(fade_ratio_g=0.8))

        resolved = resolve_roll_config(repo, roll_id, "h1", frame).process
        assert resolved.fade_ratio_g == 0.5 and resolved.fade_ratio_r == 0.5

        set_frame_override(repo, roll_id, "h1", "fade", locked=True)
        own = resolve_roll_config(repo, roll_id, "h1", frame).process
        assert own.fade_ratio_g == 0.8 and own.fade_ratio_r == 1.0 and own.crosstalk_strength == 0.4

    def test_positive_source_can_be_locked_away_on_the_film_card(self):
        repo = _repo()
        roll_id = create_virtual_roll(repo, "Portra", [])
        set_roll_defaults(repo, roll_id, positive_source=True)
        set_frame_override(repo, roll_id, "h1", "film", locked=True)

        resolved = resolve_roll_config(
            repo, roll_id, "h1", WorkspaceConfig(process=ProcessConfig(process_mode=ProcessMode.E6, positive_source=False))
        )

        assert resolved.process.positive_source is False


class TestRollNormalization:
    """A roll's own Roll Analysis baseline: written only by Roll Analysis itself, read
    by any frame's Use Luma/Color Average axes -- unlike ROLL_DEFAULT_FIELDS, this has no
    lock/override of its own."""

    def test_unanalyzed_roll_has_no_baseline(self):
        repo = _repo()
        roll_id = create_virtual_roll(repo, "Portra", [])
        assert roll_normalization(repo, roll_id) is None

    def test_reads_back_what_was_set(self):
        repo = _repo()
        roll_id = create_virtual_roll(repo, "Portra", [])
        set_roll_normalization(repo, roll_id, (0.1, 0.1, 0.1), (0.9, 0.9, 0.9), (0.01, 0.0, -0.01))

        data = roll_normalization(repo, roll_id)

        assert data == {
            "floors": (0.1, 0.1, 0.1),
            "ceils": (0.9, 0.9, 0.9),
            "cast": (0.01, 0.0, -0.01),
            "axis": None,
            "outliers": (),
            "frames": None,
            "inputs": None,
        }

    def test_records_the_measured_frames(self):
        repo = _repo()
        roll_id = create_virtual_roll(repo, "Portra", [])
        set_roll_normalization(repo, roll_id, (0.1,) * 3, (0.9,) * 3, frames=("h1", "h2"))

        assert roll_normalization(repo, roll_id)["frames"] == ("h1", "h2")

    def test_an_outlier_riding_the_roll_baseline_reads_as_one(self):
        repo = _repo()
        roll_id = create_virtual_roll(repo, "Portra", [])
        set_roll_normalization(repo, roll_id, (0.1,) * 3, (0.9,) * 3, outliers=("h1",))
        process = ProcessConfig(baseline_source=f"roll:{roll_id}")

        assert frame_is_outlier(repo, process, "h1")
        assert frame_is_outlier(repo, process, "h1#roll:x")
        assert not frame_is_outlier(repo, process, "h2")
        assert not frame_is_outlier(repo, ProcessConfig(baseline_source="frame:a.tif"), "h1")

    def test_a_scene_frame_reads_its_scene_unless_it_chose_the_roll(self):
        from negpy.services.assets.rolls import average_scope, frame_saved_baseline

        repo = _repo()
        roll_id = create_virtual_roll(repo, "Portra", [])
        sid = create_scene(repo, roll_id, "Woods", ["h1"])
        set_roll_normalization(repo, roll_id, (0.1,) * 3, (0.9,) * 3)
        set_scene_normalization(repo, roll_id, sid, (0.2,) * 3, (0.8,) * 3)

        assert frame_saved_baseline(repo, roll_id, "h1")[1] == f"scene:{sid}"
        assert frame_saved_baseline(repo, roll_id, "h1", "roll")[1] == f"roll:{roll_id}"
        assert average_scope(ProcessConfig(baseline_source=f"roll:{roll_id}")) == "roll"
        assert average_scope(ProcessConfig(baseline_source=f"scene:{sid}")) is None

    def test_defaults_cast_to_zero(self):
        repo = _repo()
        roll_id = create_virtual_roll(repo, "Portra", [])
        set_roll_normalization(repo, roll_id, (0.1, 0.1, 0.1), (0.9, 0.9, 0.9))

        assert roll_normalization(repo, roll_id)["cast"] == (0.0, 0.0, 0.0)

    def test_overwrites_a_previous_baseline(self):
        repo = _repo()
        roll_id = create_virtual_roll(repo, "Portra", [])
        set_roll_normalization(repo, roll_id, (0.1, 0.1, 0.1), (0.9, 0.9, 0.9))
        set_roll_normalization(repo, roll_id, (0.2, 0.2, 0.2), (0.8, 0.8, 0.8))

        assert roll_normalization(repo, roll_id)["floors"] == (0.2, 0.2, 0.2)

    def test_set_on_unknown_roll_is_a_noop(self):
        repo = _repo()
        set_roll_normalization(repo, "not-a-real-id", (0.1, 0.1, 0.1), (0.9, 0.9, 0.9))
        assert saved_rolls(repo) == {}

    def test_normalization_is_isolated_per_roll(self):
        repo = _repo()
        roll_a = create_virtual_roll(repo, "Portra", [])
        roll_b = create_virtual_roll(repo, "Tri-X", [])
        set_roll_normalization(repo, roll_a, (0.1, 0.1, 0.1), (0.9, 0.9, 0.9))

        assert roll_normalization(repo, roll_a) is not None
        assert roll_normalization(repo, roll_b) is None


class TestScenes:
    def _roll(self):
        repo = _repo()
        return repo, create_virtual_roll(repo, "Portra", [])

    def test_create_lists_scene_with_members_and_no_baseline(self):
        repo, roll_id = self._roll()
        sid = create_scene(repo, roll_id, "Beach", ["a", "b", "a"])

        assert roll_scenes(repo, roll_id) == [(sid, {"name": "Beach", "member_hashes": ["a", "b"], "normalization": None})]
        assert scene_normalization(repo, roll_id, sid) is None

    def test_frame_is_in_one_scene_only(self):
        repo, roll_id = self._roll()
        first = create_scene(repo, roll_id, "Beach", ["a", "b"])
        second = create_scene(repo, roll_id, "Night", ["b", "c"])

        assert scene_by_hash(repo, roll_id) == {"a": (1, first, "Beach"), "b": (2, second, "Night"), "c": (2, second, "Night")}

    def test_emptied_scene_is_dropped(self):
        repo, roll_id = self._roll()
        create_scene(repo, roll_id, "Beach", ["a"])
        night = create_scene(repo, roll_id, "Night", ["a", "b"])

        assert [sid for sid, _e in roll_scenes(repo, roll_id)] == [night]

    def test_add_moves_frame_and_keeps_ordinals(self):
        repo, roll_id = self._roll()
        beach = create_scene(repo, roll_id, "Beach", ["a", "b"])
        night = create_scene(repo, roll_id, "Night", ["c"])
        add_to_scene(repo, roll_id, beach, ["c"])
        add_to_scene(repo, roll_id, beach, ["b"])

        assert [sid for sid, _e in roll_scenes(repo, roll_id)] == [beach]
        assert scene_by_hash(repo, roll_id)["c"] == (1, beach, "Beach")
        assert night not in dict(roll_scenes(repo, roll_id))

    def test_add_to_later_scene_keeps_earlier_ordinal(self):
        repo, roll_id = self._roll()
        beach = create_scene(repo, roll_id, "Beach", ["a", "b"])
        night = create_scene(repo, roll_id, "Night", ["c"])
        add_to_scene(repo, roll_id, night, ["b"])

        assert scene_by_hash(repo, roll_id) == {"a": (1, beach, "Beach"), "c": (2, night, "Night"), "b": (2, night, "Night")}

    def test_remove_rename_dissolve(self):
        repo, roll_id = self._roll()
        sid = create_scene(repo, roll_id, "Beach", ["a", "b"])
        remove_from_scenes(repo, roll_id, ["a"])
        rename_scene(repo, roll_id, sid, "Shore")
        assert scene_by_hash(repo, roll_id) == {"b": (1, sid, "Shore")}

        delete_scene(repo, roll_id, sid)
        assert roll_scenes(repo, roll_id) == []

    def test_normalization_round_trip(self):
        repo, roll_id = self._roll()
        sid = create_scene(repo, roll_id, "Beach", ["a"])
        axis = ((-1.0, -1.1, -1.2), (-0.4, -0.5, -0.6), None, 0.8)
        set_scene_normalization(repo, roll_id, sid, (0.1, 0.2, 0.3), (0.7, 0.8, 0.9), outliers=("a",), axis=axis)

        assert scene_normalization(repo, roll_id, sid) == {
            "floors": (0.1, 0.2, 0.3),
            "ceils": (0.7, 0.8, 0.9),
            "axis": axis,
            "outliers": ("a",),
            "frames": None,
            "inputs": None,
        }
        assert roll_normalization(repo, roll_id) is None
        set_scene_normalization(repo, roll_id, sid, (0.1, 0.2, 0.3), (0.7, 0.8, 0.9), frames=("a",))
        assert scene_normalization(repo, roll_id, sid)["frames"] == ("a",)

    def test_roll_record_keeps_its_outliers_and_an_old_record_has_none(self):
        repo, roll_id = self._roll()
        set_roll_normalization(repo, roll_id, (0.1, 0.1, 0.1), (0.9, 0.9, 0.9), outliers=("a", "b"))
        assert roll_normalization(repo, roll_id)["outliers"] == ("a", "b")

        store = saved_rolls(repo)
        del store[roll_id]["normalization"]["outliers"]
        repo.save_global_setting("rolls_by_id", store)
        assert roll_normalization(repo, roll_id)["outliers"] == ()

    def test_unknown_roll_is_a_noop(self):
        repo = _repo()
        assert create_scene(repo, "nope", "Beach", ["a"]) is None
        assert roll_scenes(repo, None) == []
        assert scene_by_hash(repo, None) == {}
        assert saved_rolls(repo) == {}

    def test_next_scene_name_skips_taken(self):
        repo, roll_id = self._roll()
        assert next_scene_name(repo, roll_id) == "Scene 1"
        create_scene(repo, roll_id, "Scene 2", ["a"])
        assert next_scene_name(repo, roll_id) == "Scene 3"


class TestResolveRollBaseline:
    def _riding(self, **process):
        cfg = WorkspaceConfig()
        return replace(cfg, process=replace(cfg.process, use_luma_average=True, use_color_average=True, **process))

    def test_frame_without_a_baseline_takes_the_rolls(self):
        repo = _repo()
        roll_id = create_virtual_roll(repo, "Portra", [])
        set_roll_normalization(repo, roll_id, (0.1, 0.1, 0.1), (0.9, 0.9, 0.9))

        out = resolve_roll_baseline(repo, roll_id, "h1", self._riding())

        assert out.process.locked_floors == (0.1, 0.1, 0.1)
        assert out.process.locked_ceils == (0.9, 0.9, 0.9)

    def test_scene_member_takes_the_scenes(self):
        repo = _repo()
        roll_id = create_virtual_roll(repo, "Portra", [])
        set_roll_normalization(repo, roll_id, (0.1, 0.1, 0.1), (0.9, 0.9, 0.9))
        sid = create_scene(repo, roll_id, "Beach", ["h1"])
        set_scene_normalization(repo, roll_id, sid, (0.2, 0.2, 0.2), (0.8, 0.8, 0.8))

        assert resolve_roll_baseline(repo, roll_id, "h1", self._riding()).process.locked_floors == (0.2, 0.2, 0.2)

    def test_existing_baseline_off_axes_and_locked_frames_are_left_alone(self):
        repo = _repo()
        roll_id = create_virtual_roll(repo, "Portra", [])
        set_roll_normalization(repo, roll_id, (0.1, 0.1, 0.1), (0.9, 0.9, 0.9))
        own = self._riding(locked_floors=(0.3, 0.3, 0.3), locked_ceils=(0.7, 0.7, 0.7))
        off = WorkspaceConfig()
        locked = self._riding(lock_bounds=True)

        for cfg in (own, off, locked):
            assert resolve_roll_baseline(repo, roll_id, "h1", cfg) is cfg

    def test_unanalyzed_roll_leaves_the_frame_alone(self):
        repo = _repo()
        roll_id = create_virtual_roll(repo, "Portra", [])
        cfg = self._riding()
        assert resolve_roll_baseline(repo, roll_id, "h1", cfg) is cfg


class TestBaselineLabel:
    def _process(self, source, roll_name=None):
        return replace(ProcessConfig(), baseline_source=source, roll_name=roll_name)

    def test_names_roll_scene_and_frame_live(self):
        repo = _repo()
        roll_id = create_virtual_roll(repo, "Portra", [])
        sid = create_scene(repo, roll_id, "Beach", ["h1"])
        rename_scene(repo, roll_id, sid, "Shore")

        assert baseline_label(repo, self._process(f"roll:{roll_id}")) == "Roll “Portra”"
        assert baseline_label(repo, self._process(f"scene:{sid}")) == "Scene “Shore”"
        assert baseline_label(repo, self._process("frame:f003.tif")) == "Frame “f003.tif”"

    def test_legacy_and_deleted_sources(self):
        repo = _repo()
        assert baseline_label(repo, self._process("", roll_name="Tri-X")) == "Roll “Tri-X”"
        assert baseline_label(repo, self._process("")) == "a saved baseline"
        assert baseline_label(repo, self._process("roll:gone")) == "a deleted roll"
        assert baseline_label(repo, self._process("scene:gone")) == "a deleted scene"

    def test_filled_baseline_records_its_source(self):
        repo = _repo()
        roll_id = create_virtual_roll(repo, "Portra", [])
        set_roll_normalization(repo, roll_id, (0.1, 0.1, 0.1), (0.9, 0.9, 0.9))
        sid = create_scene(repo, roll_id, "Beach", ["h1"])
        set_scene_normalization(repo, roll_id, sid, (0.2, 0.2, 0.2), (0.8, 0.8, 0.8))
        cfg = WorkspaceConfig()
        cfg = replace(cfg, process=replace(cfg.process, use_luma_average=True))

        assert resolve_roll_baseline(repo, roll_id, "h1", cfg).process.baseline_source == f"scene:{sid}"
        assert resolve_roll_baseline(repo, roll_id, "h2", cfg).process.baseline_source == f"roll:{roll_id}"


def test_add_members_writes_many_paths_once():
    repo = _repo()
    roll_id = create_virtual_roll(repo, "Portra", ["/a.nef"])
    writes = []
    real = repo.save_global_setting
    repo.save_global_setting = lambda k, v: writes.append(k) or real(k, v)
    add_members(repo, roll_id, ["/b.nef", "/a.nef", "/c.nef", "/b.nef"])
    assert roll_for_id(repo, roll_id)["member_paths"] == ["/a.nef", "/b.nef", "/c.nef"]
    assert len(writes) == 1


def test_same_value_reads_a_stored_list_as_the_tuple_it_was():
    """The store is JSON: a tuple comes back as a list, nested ones too."""
    from negpy.services.assets.rolls import config_value, same_value

    matrix = ((1.0, 0.1), (0.0, 1.0))
    assert same_value(matrix, [[1.0, 0.1], [0.0, 1.0]])
    assert same_value((0.1, 0.9), [0.1, 0.9])
    assert not same_value((0.1, 0.9), [0.1, 0.8])
    assert same_value("C41", "C41")
    assert config_value([[1.0, 0.1], [0.0, 1.0]]) == matrix


def test_folder_roll_lookup_matches_windows_spellings_of_one_folder(monkeypatch):
    """A folder dialog on Windows gives "C:/Scans/Roll", a walk gives "C:\\scans\\roll"."""
    import ntpath
    from types import SimpleNamespace

    monkeypatch.setattr("negpy.services.assets.rolls.os", SimpleNamespace(path=ntpath, sep="\\"))
    repo = _repo()
    roll_id = recognize_folder(repo, "C:/Scans/Roll")

    assert folder_roll_id_for_path(repo, "C:\\scans\\roll") == roll_id
    assert recognize_folder(repo, "C:\\Scans\\Roll\\") == roll_id
    assert len(saved_rolls(repo)) == 1


def test_discovery_filters_default_to_export_and_can_be_replaced():
    repo = _repo()
    assert discovery_filters(repo) == ["export"]

    set_discovery_filters(repo, ["  raw_* ", "", "tmp"])

    assert discovery_filters(repo) == ["raw_*", "tmp"]


def test_discovery_filter_matches_a_phrase_anywhere_or_a_wildcard_on_the_whole_name():
    assert matches_discovery_filter("Exports_TIFF", ["export"])
    assert matches_discovery_filter("raw_scans", ["raw_*"])
    assert not matches_discovery_filter("my_raw_scans", ["raw_*"])
    assert not matches_discovery_filter("roll01", ["export", "raw_*"])


def test_import_subfolders_as_rolls_skips_filtered_folders_and_their_subfolders(tmp_path):
    _roll_dir(tmp_path / "roll_a")
    _roll_dir(tmp_path / "Export")
    _roll_dir(tmp_path / "Export" / "nested_roll")
    repo = _repo()

    import_subfolders_as_rolls(repo, str(tmp_path))

    assert [e["folder_path"] for e in saved_rolls(repo).values()] == [str(tmp_path / "roll_a")]


def test_a_filter_never_skips_the_picked_folder(tmp_path):
    picked = _roll_dir(tmp_path / "export_best")
    repo = _repo()

    assert import_subfolders_as_rolls(repo, str(picked)) != []


def test_prune_filtered_rolls_hides_rolls_a_new_filter_catches_and_a_rescan_restores_them(tmp_path):
    _roll_dir(tmp_path / "roll_a")
    _roll_dir(tmp_path / "scratch" / "roll_b")
    repo = _repo()
    import_subfolders_as_rolls(repo, str(tmp_path))
    assert len(all_rolls_sorted(repo)) == 2

    set_discovery_filters(repo, ["scratch"])
    assert prune_filtered_rolls(repo) == 1
    assert prune_filtered_rolls(repo) == 0
    assert [e["folder_path"] for _rid, e in all_rolls_sorted(repo)] == [str(tmp_path / "roll_a")]

    set_discovery_filters(repo, [])
    import_subfolders_as_rolls(repo, str(tmp_path), skip_dismissed=True)
    assert len(all_rolls_sorted(repo)) == 2


def test_a_filtered_roll_comes_back_with_its_settings_and_forks(tmp_path):
    folder = _roll_dir(tmp_path / "scratch" / "roll_b")
    repo = _repo()
    import_subfolders_as_rolls(repo, str(tmp_path))
    roll_id = folder_roll_id_for_path(repo, str(folder))
    set_roll_defaults(repo, roll_id, film_stock_id="hp5")
    set_frame_override(repo, roll_id, "h1", "film", True)
    fork_edit(repo, roll_id, "h1", str(folder / "a.tif"), MagicMock())

    set_discovery_filters(repo, ["scratch"])
    prune_filtered_rolls(repo)
    assert all_rolls_sorted(repo) == []
    set_discovery_filters(repo, [])
    assert import_subfolders_as_rolls(repo, str(tmp_path), skip_dismissed=True) == [roll_id]

    assert roll_defaults(repo, roll_id) == {"film_stock_id": "hp5"}
    assert frame_override_cards(repo, roll_id, "h1") == {"film"}
    assert is_forked(repo, roll_id, "h1")
    assert "filtered" not in roll_for_id(repo, roll_id)


def test_delete_roll_returns_the_edit_hashes_of_its_forks():
    repo = _repo()
    roll_id = create_virtual_roll(repo, "Picks", [])
    fork_edit(repo, roll_id, "h1#1", "/a/1.tif", MagicMock())

    assert delete_roll(repo, roll_id) == [roll_edit_hash("h1#1", roll_id)]
    assert delete_roll(repo, roll_id) == []


def test_prune_filtered_rolls_leaves_rolls_outside_import_sources(tmp_path):
    repo = _repo()
    recognize_folder(repo, str(_roll_dir(tmp_path / "export_by_hand")))

    assert prune_filtered_rolls(repo) == 0


def test_forget_import_sources_keeps_a_source_a_remaining_roll_sits_under(tmp_path):
    for source in ("a/day", "b/day", "c/day"):
        _roll_dir(tmp_path / source / "roll")
    repo = _repo()
    for source in ("a/day", "b/day", "c/day"):
        import_subfolders_as_rolls(repo, str(tmp_path / source))

    for roll_id, entry in saved_rolls(repo).items():
        if not entry["folder_path"].startswith(str(tmp_path / "c")):
            delete_roll(repo, roll_id)

    forget_import_sources(repo, [str(tmp_path / "a"), str(tmp_path / "b" / "day"), str(tmp_path / "c")])

    assert import_sources(repo) == [os.path.normpath(str(tmp_path / "c" / "day"))]


@pytest.mark.parametrize(
    ("name", "following"),
    [
        ("Roll001", "Roll002"),
        ("Roll099", "Roll100"),
        ("portra400_1", "portra400_2"),
        ("hp5-9", "hp5-10"),
        ("Roll 7", "Roll 8"),
        ("12", "13"),
        ("portra400", "portra400_2"),
        ("hp5", "hp5_2"),
        ("Summer", "Summer_2"),
    ],
)
def test_next_roll_name_steps_a_counter_and_suffixes_any_other_name(name, following):
    assert next_roll_name(name, lambda _: False) == following


def test_next_roll_name_skips_taken_names():
    assert next_roll_name("Roll001", {"Roll002", "Roll003"}.__contains__) == "Roll004"
    assert next_roll_name("portra", {"portra_2"}.__contains__) == "portra_3"


def test_a_baseline_from_an_older_analysis_is_stale_for_the_frames_that_ride_it(monkeypatch):
    from negpy.services.assets import rolls

    repo = _repo()
    roll_id = create_virtual_roll(repo, "Portra", [])
    sid = create_scene(repo, roll_id, "Beach", ["a"])
    rolls.set_roll_normalization(repo, roll_id, (0.1, 0.1, 0.1), (0.9, 0.9, 0.9))
    set_scene_normalization(repo, roll_id, sid, (0.1, 0.1, 0.1), (0.9, 0.9, 0.9))
    sources = (f"roll:{roll_id}", f"scene:{sid}", "frame:f003.tif", "")

    assert not any(rolls.frame_baseline_stale(repo, ProcessConfig(baseline_source=s)) for s in sources)

    monkeypatch.setattr(rolls, "BOUNDS_VERSION", rolls.BOUNDS_VERSION + 1)
    assert [rolls.frame_baseline_stale(repo, ProcessConfig(baseline_source=s)) for s in sources] == [True, True, False, False]


def test_copy_roll_settings_takes_the_roll_level_parts_and_the_named_locks():
    from negpy.services.assets.rolls import add_frame_seed, copy_roll_settings, set_frame_override, set_roll_defaults

    repo = _repo()
    source = recognize_folder(repo, "/scans/portra")
    target = create_virtual_roll(repo, "Picks", ["/scans/portra/1.tif"])
    set_roll_defaults(repo, source, film_stock_id="portra400")
    add_frame_seed(repo, source, cast_removal_strength=0.5)
    set_frame_override(repo, source, "h1", "film", True)
    set_frame_override(repo, source, "h2", "film", True)

    copy_roll_settings(repo, source, target, {"h1"})
    set_roll_defaults(repo, source, film_stock_id="hp5")

    entry = roll_for_id(repo, target)
    assert entry["defaults"] == {"film_stock_id": "portra400"}
    assert entry["frame_seed"] == {"cast_removal_strength": 0.5}
    assert entry["frame_overrides"] == {"h1": ["film"]}
    assert entry["member_paths"] == ["/scans/portra/1.tif"]
    copy_roll_settings(repo, "not-a-roll", target, {"h1"})
    assert roll_for_id(repo, target) == entry


def test_home_roll_lookup_answers_as_home_roll(tmp_path):
    from negpy.services.assets.rolls import home_roll, home_roll_lookup

    repo = _repo()
    folder = tmp_path / "roll_a"
    folder.mkdir()
    folder_id = recognize_folder(repo, str(folder))
    create_virtual_roll(repo, "Picks", [str(folder / "1.tif"), "/elsewhere/2.tif"])
    lookup = home_roll_lookup(repo)
    for path in (str(folder / "1.tif"), "/elsewhere/2.tif", "/nowhere/3.tif", str(folder / "sub" / "4.tif")):
        assert lookup(path) == home_roll(repo, path), path
    assert lookup(str(folder)) == folder_id


def test_a_camera_raw_fade_white_stays_on_its_frame():
    """A RAW's white moves with each frame's exposure, so its push keeps the roll's scanner white and stores only the survivals."""
    repo = _repo()
    roll_id = create_virtual_roll(repo, "R", ["/a.tif"])
    scanner = dict(fade_white_r=-0.1, fade_white_g=-0.2, fade_white_b=-0.3, fade_white_space="")
    set_roll_defaults(repo, roll_id, fade_ratio_g=2.0, **scanner)
    assert roll_defaults(repo, roll_id) == dict(fade_ratio_g=2.0, **scanner)
    raw = dict(fade_white_r=-0.4, fade_white_g=-0.5, fade_white_b=-0.6, fade_white_space="abc123")
    set_roll_defaults(repo, roll_id, fade_ratio_g=1.5, **raw)
    assert roll_defaults(repo, roll_id) == dict(fade_ratio_g=1.5, **scanner)
    frame = WorkspaceConfig(process=ProcessConfig(fade_white_r=-0.7, fade_white_g=-0.8, fade_white_b=-0.9, fade_white_space="abc123"))
    resolved = resolve_roll_config(repo, roll_id, "h1", frame).process
    assert (resolved.fade_ratio_g, resolved.fade_white_r, resolved.fade_white_space) == (1.5, -0.7, "abc123")


def test_a_stored_camera_raw_roll_white_is_not_read():
    repo = _repo()
    roll_id = create_virtual_roll(repo, "R", ["/a.nef"])
    store = repo.get_global_setting(ROLLS_KEY)
    store[roll_id]["defaults"] = dict(fade_ratio_r=0.5, fade_white_r=-0.4, fade_white_g=-0.5, fade_white_b=-0.6, fade_white_space="abc123")
    repo.save_global_setting(ROLLS_KEY, store)
    assert roll_defaults(repo, roll_id) == dict(fade_ratio_r=0.5, fade_red_trim=1.0)


def test_a_measured_camera_raw_frame_keeps_its_white_over_a_scanner_roll_white():
    """A roll's scanner white (space "") reaches a frame with none of its own, never a RAW frame's own reading."""
    repo = _repo()
    roll_id = create_virtual_roll(repo, "R", ["/a.tif", "/b.nef"])
    set_roll_defaults(repo, roll_id, fade_ratio_g=0.8, fade_white_r=-0.1, fade_white_g=-0.2, fade_white_b=-0.3, fade_white_space="")
    raw = WorkspaceConfig(process=ProcessConfig(fade_white_r=-0.7, fade_white_g=-0.8, fade_white_b=-0.9, fade_white_space="abc123"))
    resolved = resolve_roll_config(repo, roll_id, "h1", raw).process
    assert (resolved.fade_ratio_g, resolved.fade_white_r, resolved.fade_white_space) == (0.8, -0.7, "abc123")
    unmeasured = resolve_roll_config(repo, roll_id, "h2", WorkspaceConfig()).process
    assert (unmeasured.fade_white_r, unmeasured.fade_white_space) == (-0.1, "")


def test_a_lock_keeps_its_first_baseline_until_it_unlocks():
    from negpy.services.assets.rolls import frame_baseline, set_frame_override

    repo = _repo()
    roll_id = create_virtual_roll(repo, "Portra", [])
    set_frame_override(repo, roll_id, "h1", "demosaic", True, baseline={"linear_raw": True})
    set_frame_override(repo, roll_id, "h1", "demosaic", True, baseline={"linear_raw": False})
    assert frame_baseline(repo, roll_id, "h1", "demosaic") == {"linear_raw": True}

    set_frame_override(repo, roll_id, "h1", "demosaic", False)
    assert frame_baseline(repo, roll_id, "h1", "demosaic") == {}
    assert roll_for_id(repo, roll_id)["frame_baselines"] == {}


def test_a_baseline_follows_its_lock_through_a_replacement_a_copy_and_a_removal():
    from negpy.services.assets.rolls import adopt_replacement, copy_roll_settings, frame_baseline, remove_members, set_frame_override

    repo = _repo()
    source = create_virtual_roll(repo, "Portra", ["/scans/1.tif"])
    target = create_virtual_roll(repo, "Picks", [])
    set_frame_override(repo, source, "h1", "demosaic", True, baseline={"linear_raw": True})

    adopt_replacement(repo, "h1", "h2", "/scans/1.tif", "/scans/1-merged.tif", [], False)
    copy_roll_settings(repo, source, target, {"h2"})
    assert frame_baseline(repo, source, "h2", "demosaic") == {"linear_raw": True}
    assert frame_baseline(repo, target, "h2", "demosaic") == {"linear_raw": True}

    remove_members(repo, source, ["/scans/1-merged.tif"], ["h1", "h2"])
    assert roll_for_id(repo, source)["frame_baselines"] == {}


def test_a_roll_red_with_no_trim_reads_as_no_trim():
    from negpy.services.assets.rolls import roll_defaults

    repo = _repo()
    roll_id = create_virtual_roll(repo, "Slides", ["/s/a.tif"])
    set_roll_defaults(repo, roll_id, fade_ratio_r=0.6, fade_auto_red=True)
    assert roll_defaults(repo, roll_id)["fade_red_trim"] == 1.0
    set_roll_defaults(repo, roll_id, fade_red_trim=0.8)
    assert roll_defaults(repo, roll_id)["fade_red_trim"] == 0.8
    other = create_virtual_roll(repo, "Negatives", ["/n/a.tif"])
    set_roll_defaults(repo, other, film_stock_id="portra400")
    assert "fade_red_trim" not in roll_defaults(repo, other)


def test_the_done_mark_is_a_judgement_on_the_roll_not_a_setting(tmp_path):
    from negpy.services.assets.rolls import convert_to_folder_roll, copy_roll_settings, reset_roll_settings, set_rolls_done

    repo = _repo()
    folder = str(tmp_path / "500T")
    a, b, c = (create_virtual_roll(repo, name, [folder + "/a1.tif"]) for name in "abc")
    set_roll_defaults(repo, a, film_stock_id="portra400")

    set_rolls_done(repo, [a, b, "not-a-roll"], True)
    assert [bool(roll_for_id(repo, i).get("done")) for i in (a, b, c)] == [True, True, False]

    reset_roll_settings(repo, a)
    convert_to_folder_roll(repo, a, folder, [])
    copy_roll_settings(repo, a, c, set())
    assert roll_for_id(repo, a)["done"] and "done" not in roll_for_id(repo, c)

    set_rolls_done(repo, [a, b], False)
    assert not any("done" in roll_for_id(repo, i) for i in (a, b))
