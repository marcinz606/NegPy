"""`{{ roll }}` falls back to the Library roll name: the open roll, else the file's home roll."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from negpy.desktop.controller import AppController
from negpy.desktop.workers.export import ExportTask, resolve_export_naming
from negpy.domain.models import ExportConfig, WorkspaceConfig, preset_from_export_config
from negpy.features.metadata.models import MetadataConfig
from negpy.infrastructure.storage.repository import StorageRepository
from negpy.services.assets.rolls import create_virtual_roll, export_roll_name, recognize_folder, rename_roll, roll_leaf_name
from negpy.services.export.templating import render_export_filename


def _repo() -> MagicMock:
    repo = MagicMock(spec=StorageRepository)
    store: dict = {}
    repo.get_global_setting.side_effect = lambda key, default=None: store.get(key, default)
    repo.save_global_setting.side_effect = lambda key, value: store.__setitem__(key, value)
    return repo


def test_a_file_in_no_roll_has_no_roll_name():
    assert export_roll_name(_repo(), None, "/scans/loose/a.tif") == ""


def test_the_files_folder_roll_names_it():
    repo = _repo()
    recognize_folder(repo, "/scans/Roberto-Roll1")
    assert export_roll_name(repo, None, "/scans/Roberto-Roll1/a.tif") == "Roberto-Roll1"


def test_the_folder_roll_wins_over_a_virtual_roll_with_no_roll_open():
    repo = _repo()
    create_virtual_roll(repo, "Best of", ["/scans/R1/a.tif"])
    recognize_folder(repo, "/scans/R1")
    assert export_roll_name(repo, None, "/scans/R1/a.tif") == "R1"


def test_the_open_roll_wins():
    repo = _repo()
    recognize_folder(repo, "/scans/R1")
    best = create_virtual_roll(repo, "Best of", ["/scans/R1/a.tif"])
    assert export_roll_name(repo, best, "/scans/R1/a.tif") == "Best of"


def test_a_subfolder_roll_gives_the_name_the_library_shows():
    repo = _repo()
    recognize_folder(repo, "/scans/2026-11/Roll1", name="Negatives/2026-11/Roll1")
    assert export_roll_name(repo, None, "/scans/2026-11/Roll1/a.tif") == "Roll1"


def test_a_virtual_roll_keeps_its_whole_name():
    assert roll_leaf_name({"kind": "virtual", "name": "Trip/Best"}) == "Trip/Best"


def test_a_renamed_roll_gives_its_new_name():
    repo = _repo()
    roll_id = recognize_folder(repo, "/scans/R1")
    rename_roll(repo, roll_id, "Summer")
    assert export_roll_name(repo, None, "/scans/R1/a.tif") == "Summer"


def test_the_library_roll_fills_an_empty_roll():
    conf = ExportConfig(filename_pattern="{{ roll }}_{{ original_name }}")
    assert render_export_filename("/scans/R1/DSC0123.ARW", conf, library_roll="R1") == "R1_DSC0123"


def test_metadata_roll_and_the_stem_shape_win_over_the_library_roll():
    conf = ExportConfig(filename_pattern="{{ roll }}")
    meta = MetadataConfig(capture_roll="Typed")
    assert render_export_filename("/s/a.tif", conf, metadata=meta, library_roll="Lib") == "Typed"
    assert render_export_filename("/s/Cam1_Frame003.tif", conf, library_roll="Lib") == "Cam1"


def test_the_library_roll_drops_path_unsafe_characters():
    conf = ExportConfig(filename_pattern="{{ roll }}_{{ original_name }}")
    assert render_export_filename("/s/a.tif", conf, library_roll="Trip/Best") == "TripBest_a"


def test_an_export_task_carries_the_roll_into_its_file_name(tmp_path):
    repo = _repo()
    folder = tmp_path / "Roberto-Roll1"
    folder.mkdir()
    recognize_folder(repo, str(folder))
    path = str(folder / "20261202_001.tif")
    controller = SimpleNamespace(session=SimpleNamespace(repo=repo), state=SimpleNamespace(active_roll_id=None))
    roll = AppController._export_roll_name(controller, {"path": path})  # ty: ignore[invalid-argument-type]

    export = ExportConfig(filename_pattern="{{ roll }}_{{ original_name }}", export_path=str(tmp_path))
    task = ExportTask(
        file_info={"path": path, "name": "20261202_001.tif", "hash": "h"},
        params=WorkspaceConfig(),
        export_settings=preset_from_export_config(export),
        library_roll=roll,
    )
    assert resolve_export_naming(task)[1] == "Roberto_Roll1_20261202_001"
