"""Folder roll names: the outermost import source whose walk reaches a folder names its roll."""

import os
from unittest.mock import MagicMock

from negpy.infrastructure.storage.repository import StorageRepository
from negpy.services.assets import rolls
from negpy.services.assets.migrations.roll_names import migrate_roll_names
from negpy.services.assets.rolls import (
    COLLAPSED_FOLDERS_KEY,
    FILTERED,
    IMPORT_SOURCES_KEY,
    folder_roll_id_for_path,
    import_subfolders_as_rolls,
    prune_filtered_rolls,
    recognize_folder,
    rename_auto_named_rolls,
    roll_for_id,
    saved_rolls,
)


def _repo() -> MagicMock:
    repo = MagicMock(spec=StorageRepository)
    store: dict = {}
    repo.get_global_setting.side_effect = lambda key, default=None: store.get(key, default)
    repo.save_global_setting.side_effect = lambda key, value: store.__setitem__(key, value)
    repo.settings = store
    return repo


def _roll_dir(path):
    path.mkdir(parents=True, exist_ok=True)
    (path / "f1.tif").write_bytes(b"x")
    return path


def _name(repo, path) -> str:
    return roll_for_id(repo, folder_roll_id_for_path(repo, str(path)))["name"]


def _library(tmp_path):
    """Negatives/ holds images itself, like the roll of loose frames above a year tree."""
    neg = _roll_dir(tmp_path / "Negatives")
    _roll_dir(neg / "2026" / "2026-08" / "Roll001")
    _roll_dir(neg / "2026" / "2026-11" / "2026-11-04" / "Emily01")
    return neg


def test_a_nested_source_names_new_rolls_from_the_outer_one(tmp_path):
    neg = _library(tmp_path)
    repo = _repo()
    import_subfolders_as_rolls(repo, str(neg / "2026"))
    import_subfolders_as_rolls(repo, str(neg / "2026" / "2026-11"))

    scanned = recognize_folder(repo, str(neg / "2026" / "2026-11" / "2026-11-29" / "Roll001"))
    _roll_dir(neg / "2026" / "2026-11" / "2026-11-29" / "Roll002")
    import_subfolders_as_rolls(repo, str(neg / "2026" / "2026-11"))

    assert roll_for_id(repo, scanned)["name"] == "2026/2026-11/2026-11-29/Roll001"
    assert _name(repo, neg / "2026" / "2026-11" / "2026-11-29" / "Roll002") == "2026/2026-11/2026-11-29/Roll002"
    assert _name(repo, neg / "2026" / "2026-11" / "2026-11-04" / "Emily01") == "2026/2026-11/2026-11-04/Emily01"


def test_refresh_names_the_same_in_any_source_order(tmp_path):
    neg = _library(tmp_path)
    names = []
    for order in ([neg / "2026", neg / "2026" / "2026-11"], [neg / "2026" / "2026-11", neg / "2026"]):
        repo = _repo()
        repo.save_global_setting(IMPORT_SOURCES_KEY, [str(p) for p in order])
        for source in order:
            import_subfolders_as_rolls(repo, str(source))
        names.append(sorted(entry["name"] for entry in saved_rolls(repo).values()))
    assert names[0] == names[1] == ["2026/2026-08/Roll001", "2026/2026-11/2026-11-04/Emily01"]


def test_a_source_that_is_a_roll_names_the_folders_below_it(tmp_path):
    neg = _library(tmp_path)
    repo = _repo()

    import_subfolders_as_rolls(repo, str(neg))

    assert sorted(entry["name"] for entry in saved_rolls(repo).values()) == [
        "Negatives",
        "Negatives/2026/2026-08/Roll001",
        "Negatives/2026/2026-11/2026-11-04/Emily01",
    ]


def test_a_filtered_folder_takes_its_name_from_the_source_inside_it(tmp_path):
    _roll_dir(tmp_path / "scans" / "export" / "keep" / "Roll001")
    repo = _repo()
    import_subfolders_as_rolls(repo, str(tmp_path / "scans"))
    import_subfolders_as_rolls(repo, str(tmp_path / "scans" / "export" / "keep"))

    assert _name(repo, tmp_path / "scans" / "export" / "keep" / "Roll001") == "keep/Roll001"
    assert prune_filtered_rolls(repo) == 0


def test_an_outer_import_renames_the_inner_rolls_and_keeps_a_typed_name(tmp_path):
    neg = _library(tmp_path)
    repo = _repo()
    import_subfolders_as_rolls(repo, str(neg / "2026" / "2026-11"))
    typed = recognize_folder(repo, str(neg / "2026" / "2026-08" / "Roll001"), name="August keepers")
    repo.save_global_setting(COLLAPSED_FOLDERS_KEY, ["2026-11/2026-11-04"])

    import_subfolders_as_rolls(repo, str(neg / "2026"))

    assert _name(repo, neg / "2026" / "2026-11" / "2026-11-04" / "Emily01") == "2026/2026-11/2026-11-04/Emily01"
    assert roll_for_id(repo, typed)["name"] == "August keepers"
    assert "2026/2026-11/2026-11-04" in repo.settings[COLLAPSED_FOLDERS_KEY]


def test_a_disk_rename_carries_the_child_rolls_names(tmp_path):
    neg = _library(tmp_path)
    repo = _repo()
    import_subfolders_as_rolls(repo, str(neg / "2026"))
    repo.save_global_setting(COLLAPSED_FOLDERS_KEY, ["2026/2026-11"])
    old, new = str(neg / "2026" / "2026-11"), str(neg / "2026" / "November")
    os.rename(old, new)
    rolls.rehome_paths(repo, lambda p: new + p[len(old) :] if p.startswith(old + os.sep) or p == old else p)

    assert rename_auto_named_rolls(repo, moved=(old, new)) == 1

    assert _name(repo, neg / "2026" / "November" / "2026-11-04" / "Emily01") == "2026/November/2026-11-04/Emily01"
    assert "2026/November" in repo.settings[COLLAPSED_FOLDERS_KEY]


def test_prune_hides_only_a_roll_no_source_reaches(tmp_path):
    repo = _repo()
    _roll_dir(tmp_path / "scans" / "Roll001")
    import_subfolders_as_rolls(repo, str(tmp_path / "scans"))
    gone = recognize_folder(repo, str(tmp_path / "scans" / "export" / "Roll002"))
    dotted = recognize_folder(repo, str(tmp_path / "scans" / ".cache" / "Roll003"))

    assert prune_filtered_rolls(repo) == 1

    assert saved_rolls(repo)[gone].get(FILTERED)
    assert not saved_rolls(repo)[dotted].get(FILTERED)


def test_the_migration_renames_once_and_keeps_typed_and_taken_names(tmp_path):
    neg = _library(tmp_path)
    repo = _repo()
    repo.save_global_setting(IMPORT_SOURCES_KEY, [str(neg / "2026"), str(neg / "2026" / "2026-11")])
    emily = recognize_folder(repo, str(neg / "2026" / "2026-11" / "2026-11-04" / "Emily01"), name="2026-11/2026-11-04/Emily01")
    hidden = recognize_folder(repo, str(neg / "2026" / "2026-11" / "2026-11-04" / "Emily02"), name="2026-11/2026-11-04/Emily02")
    store = repo.settings[rolls.ROLLS_KEY]
    store[hidden] = {**store[hidden], FILTERED: True}
    typed = recognize_folder(repo, str(neg / "2026" / "2026-11" / "Roll9"), name="best of november")
    blocked = recognize_folder(repo, str(neg / "2026" / "2026-11" / "Roll8"), name="2026-11/Roll8")
    recognize_folder(repo, str(tmp_path / "elsewhere"), name="2026/2026-11/Roll8")
    repo.save_global_setting(COLLAPSED_FOLDERS_KEY, ["2026-11/2026-11-04", "Gone"])

    migrate_roll_names(repo)

    assert roll_for_id(repo, emily)["name"] == "2026/2026-11/2026-11-04/Emily01"
    assert roll_for_id(repo, hidden)["name"] == "2026/2026-11/2026-11-04/Emily02"
    assert roll_for_id(repo, typed)["name"] == "best of november"
    assert roll_for_id(repo, blocked)["name"] == "2026-11/Roll8"
    assert set(repo.settings[COLLAPSED_FOLDERS_KEY]) == {"2026-11/2026-11-04", "Gone", "2026/2026-11/2026-11-04"}

    rolls.rename_roll(repo, emily, "2026-11/2026-11-04/Emily01")
    migrate_roll_names(repo)
    assert roll_for_id(repo, emily)["name"] == "2026-11/2026-11-04/Emily01"


def _rename_on_disk(repo, old, new):
    os.rename(old, new)
    rolls.rehome_paths(repo, lambda p: new + p[len(old) :] if p == old or p.startswith(old + os.sep) else p)
    return rename_auto_named_rolls(repo, moved=(old, new))


def test_renaming_a_source_folder_keeps_its_children_under_it(tmp_path):
    _roll_dir(tmp_path / "scans" / "A" / "r1")
    _roll_dir(tmp_path / "scans" / "A")
    repo = _repo()
    import_subfolders_as_rolls(repo, str(tmp_path / "scans" / "A"))

    _rename_on_disk(repo, str(tmp_path / "scans" / "A"), str(tmp_path / "scans" / "E"))

    assert _name(repo, tmp_path / "scans" / "E" / "r1") == "E/r1"
    assert rolls.import_sources(repo) == [str(tmp_path / "scans" / "E")]


def test_a_disk_rename_leaves_rolls_outside_the_folder_alone(tmp_path):
    neg = _library(tmp_path)
    repo = _repo()
    import_subfolders_as_rolls(repo, str(neg / "2026"))
    stale = recognize_folder(repo, str(tmp_path / "other" / "x"), name="x")
    repo.save_global_setting(IMPORT_SOURCES_KEY, [*rolls.import_sources(repo), str(tmp_path / "other")])

    _rename_on_disk(repo, str(neg / "2026" / "2026-08"), str(neg / "2026" / "August"))

    assert roll_for_id(repo, stale)["name"] == "x"


def test_a_name_another_roll_gives_up_in_the_same_pass_is_free(tmp_path):
    s, u = tmp_path / "s", tmp_path / "u"
    repo = _repo()
    repo.save_global_setting(IMPORT_SOURCES_KEY, [str(s / "P" / "Q"), str(s / "P"), str(u / "P"), str(u)])
    first = recognize_folder(repo, str(s / "P" / "Q" / "r"), name="Q/r")
    second = recognize_folder(repo, str(u / "P" / "Q" / "r"), name="P/Q/r")

    assert rename_auto_named_rolls(repo) == 2

    assert roll_for_id(repo, first)["name"] == "P/Q/r"
    assert roll_for_id(repo, second)["name"] == "u/P/Q/r"


def test_locate_folder_renames_the_child_rolls(tmp_path):
    from negpy.services.assets.rehome import relink_folder_roll

    _roll_dir(tmp_path / "scans" / "A" / "r1")
    _roll_dir(tmp_path / "scans" / "A")
    repo = _repo()
    repo.rehome_path_prefix = lambda old, new: None
    import_subfolders_as_rolls(repo, str(tmp_path / "scans"))
    parent = folder_roll_id_for_path(repo, str(tmp_path / "scans" / "A"))
    os.rename(tmp_path / "scans" / "A", tmp_path / "scans" / "B")

    relink_folder_roll(repo, parent, str(tmp_path / "scans" / "B"))

    assert roll_for_id(repo, parent)["name"] == "scans/B"
    assert _name(repo, tmp_path / "scans" / "B" / "r1") == "scans/B/r1"


def test_a_roll_never_takes_a_name_whose_holder_cannot_move(tmp_path):
    repo = _repo()
    repo.save_global_setting(IMPORT_SOURCES_KEY, [str(tmp_path / "src"), str(tmp_path / "x" / "src"), str(tmp_path / "x")])
    first = recognize_folder(repo, str(tmp_path / "src" / "a"), name="a")
    second = recognize_folder(repo, str(tmp_path / "x" / "src" / "a"), name="src/a")
    recognize_folder(repo, str(tmp_path / "elsewhere"), name="x/src/a")

    assert rename_auto_named_rolls(repo) == 0

    assert roll_for_id(repo, first)["name"] == "a"
    assert roll_for_id(repo, second)["name"] == "src/a"


def test_a_source_moved_onto_another_source_is_kept_once(tmp_path):
    repo = _repo()
    old, new = str(tmp_path / "gone"), str(tmp_path / "scans")
    repo.save_global_setting(IMPORT_SOURCES_KEY, [old, new])

    rolls.rehome_paths(repo, lambda p: new if p == old else p)

    assert rolls.import_sources(repo) == [new]


def test_a_renamed_roll_moves_with_its_prefix_and_keeps_its_typed_part(tmp_path):
    neg = _library(tmp_path)
    repo = _repo()
    import_subfolders_as_rolls(repo, str(neg / "2026" / "2026-11"))
    wedding = folder_roll_id_for_path(repo, str(neg / "2026" / "2026-11" / "2026-11-04" / "Emily01"))
    rolls.rename_roll(repo, wedding, "2026-11/2026-11-04/Wedding")

    import_subfolders_as_rolls(repo, str(neg / "2026"))

    assert roll_for_id(repo, wedding)["name"] == "2026/2026-11/2026-11-04/Wedding"


def test_a_disk_rename_moves_a_renamed_child_rolls_prefix(tmp_path):
    neg = _library(tmp_path)
    repo = _repo()
    import_subfolders_as_rolls(repo, str(neg / "2026"))
    wedding = folder_roll_id_for_path(repo, str(neg / "2026" / "2026-11" / "2026-11-04" / "Emily01"))
    rolls.rename_roll(repo, wedding, "2026/2026-11/2026-11-04/Wedding")

    _rename_on_disk(repo, str(neg / "2026" / "2026-11"), str(neg / "2026" / "November"))

    assert roll_for_id(repo, wedding)["name"] == "2026/November/2026-11-04/Wedding"


def test_refresh_skips_the_folders_negpy_exports_into(tmp_path):
    scans = tmp_path / "scans"
    for folder in ("R1", "R1/TIFF", "R1/web", "R1/web/small", "R1/TIFF scans", "R1/print"):
        _roll_dir(scans / folder)
    repo = _repo()
    repo.save_global_setting("last_export_config", {"output_mode": "subfolder_of_source", "output_subfolder": "TIFF"})
    repo.save_global_setting(
        "export_presets",
        [
            {"name": "Web", "output_mode": "subfolder_of_source", "output_subfolder": "web/small"},
            {"name": "Print", "output_mode": "same_as_source", "output_subfolder": "print"},
        ],
    )

    import_subfolders_as_rolls(repo, str(scans))

    assert sorted(entry["name"] for entry in saved_rolls(repo).values()) == ["scans/R1", "scans/R1/TIFF scans", "scans/R1/print"]


def test_an_untouched_carried_export_setting_skips_the_default_subfolder(tmp_path):
    repo = _repo()
    repo.save_global_setting("last_export_config", {"export_fmt": "JPEG"})

    assert rolls.export_folder_names(repo) == frozenset({"export"})


def test_prune_hides_a_roll_made_from_an_export_folder(tmp_path):
    repo = _repo()
    _roll_dir(tmp_path / "scans" / "R1")
    import_subfolders_as_rolls(repo, str(tmp_path / "scans"))
    exported = recognize_folder(repo, str(tmp_path / "scans" / "R1" / "TIFF"))
    repo.save_global_setting("last_export_config", {"output_mode": "subfolder_of_source", "output_subfolder": "TIFF"})

    assert prune_filtered_rolls(repo) == 1

    assert saved_rolls(repo)[exported].get(FILTERED)
