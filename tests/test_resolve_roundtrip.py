"""Resolve AI round-trip: handoff, folder exchange, controller export and completion glue."""

import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from negpy.desktop.controller import AppController
from negpy.domain.models import (
    ExportFormat,
    ExportPresetOutputMode,
    ExportResolutionMode,
    WorkspaceConfig,
)
from negpy.services.assets import resolve_bridge, resolve_roundtrip
from negpy.services.assets.resolve_bridge import ResolveImport
from negpy.services.assets.resolve_roundtrip import (
    receive_denoised,
    roundtrip_dir,
    roundtrip_input_path,
)


def test_receive_denoised_copies_into_a_unique_roundtrip_file(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(resolve_roundtrip, "get_default_user_dir", lambda: str(tmp_path))
    source = tmp_path / "scan.cr2"
    source.write_bytes(b"raw")
    selected = tmp_path / "from_resolve.tif"
    selected.write_bytes(b"denoised")

    first = Path(receive_denoised(str(selected), "abcdef1234567890", str(source)))
    second = Path(receive_denoised(str(selected), "abcdef1234567890", str(source)))

    assert first.read_bytes() == b"denoised"
    assert first.name == "scan_denoised.tiff"
    assert second.name == "scan_denoised_2.tiff"
    assert first.parent == Path(roundtrip_dir("abcdef1234567890"))
    assert first.parent.parent.name == "Resolve Roundtrip"


def test_receive_denoised_refuses_the_negpy_input_and_non_tiff(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(resolve_roundtrip, "get_default_user_dir", lambda: str(tmp_path))
    source = tmp_path / "scan.cr2"
    source.write_bytes(b"raw")
    input_path = Path(roundtrip_input_path("abcdef1234567890", str(source)))
    input_path.parent.mkdir(parents=True)
    input_path.write_bytes(b"negpy render")

    with pytest.raises(ValueError, match="not the NegPy input"):
        receive_denoised(str(input_path), "abcdef1234567890", str(source))

    not_tiff = tmp_path / "from_resolve.jpg"
    not_tiff.write_bytes(b"jpeg")
    with pytest.raises(ValueError, match="TIFF"):
        receive_denoised(str(not_tiff), "abcdef1234567890", str(source))


def _fake_resolve_for_import():
    project = MagicMock()
    project.GetName.return_value = "Current Project"
    project.GetTimelineCount.return_value = 0
    manager = MagicMock()
    manager.GetCurrentProject.return_value = project
    resolve = MagicMock()
    resolve.GetProjectManager.return_value = manager
    media_pool = project.GetMediaPool.return_value
    root = media_pool.GetRootFolder.return_value
    root.GetSubFolderList.return_value = []
    folder = MagicMock()
    media_pool.AddSubFolder.return_value = folder
    media_pool.SetCurrentFolder.return_value = True
    clip = MagicMock()
    media_pool.ImportMedia.return_value = [clip]
    timeline = MagicMock()
    media_pool.CreateEmptyTimeline.return_value = timeline
    return resolve, project, media_pool, clip, timeline


def test_import_still_adds_a_timeline_and_opens_the_color_page(monkeypatch, tmp_path) -> None:
    still = tmp_path / "scan_negpy.tiff"
    still.write_bytes(b"tiff")
    resolve, project, media_pool, clip, timeline = _fake_resolve_for_import()
    monkeypatch.setattr(resolve_bridge, "resolve_connection", lambda: resolve)
    monkeypatch.setattr(resolve_bridge, "_activate_resolve", lambda: None)

    result = resolve_bridge.import_still(str(still), "scan")

    assert result.ok is True
    assert result.project == "Current Project"
    assert result.timeline == "NegPy - scan"
    media_pool.SetCurrentFolder.assert_called()
    media_pool.ImportMedia.assert_called_once_with([str(still)])
    media_pool.CreateEmptyTimeline.assert_called_once_with("NegPy - scan")
    media_pool.AppendToTimeline.assert_called_once_with([clip])
    project.SetCurrentTimeline.assert_called_once_with(timeline)
    resolve.OpenPage.assert_called_once_with("color")


def test_import_still_without_a_connection_reports_why(monkeypatch, tmp_path) -> None:
    still = tmp_path / "scan_negpy.tiff"
    still.write_bytes(b"tiff")
    monkeypatch.setattr(resolve_bridge, "resolve_connection", lambda: None)

    result = resolve_bridge.import_still(str(still), "scan")

    assert result.ok is False
    assert "not running" in result.detail


class _RoundtripStub:
    def __init__(self, source: Path, folder: Path):
        self.state = SimpleNamespace(
            current_file_path=str(source),
            current_file_hash="abcdef1234567890",
            uploaded_files=[{"name": source.name, "path": str(source), "hash": "abcdef1234567890"}],
            bake_on_export=False,
            flat_output=False,
            config=WorkspaceConfig(),
            gpu_enabled=True,
            last_metrics={},
            metrics_lock=threading.Lock(),
            source_exif={},
            workspace_color_space="ProPhoto RGB",
            icc_output_path=None,
        )
        self.tasks = []
        self.folder = folder

    def _batch_busy(self, owner: str) -> bool:
        return False

    def _bake_auto_density_grade_for_export(self, files) -> None:
        pass

    def _diptych_task(self, file_info):
        return file_info, None

    def _run_export_tasks(self, tasks) -> None:
        self.tasks = tasks

    def effective_input_icc(self):
        return None


def test_controller_builds_a_full_resolution_tiff_handoff(monkeypatch, tmp_path) -> None:
    source = tmp_path / "scan.cr2"
    source.write_bytes(b"raw")
    folder = tmp_path / "handoff"
    stub = _RoundtripStub(source, folder)
    monkeypatch.setattr("negpy.desktop.controller.ensure_roundtrip_dir", lambda _hash: str(folder))

    AppController.request_resolve_roundtrip(stub)

    assert len(stub.tasks) == 1
    task = stub.tasks[0]
    settings = task.export_settings
    assert settings.export_fmt == ExportFormat.TIFF
    assert settings.export_bit_depth == 16
    assert settings.export_resolution_mode == ExportResolutionMode.ORIGINAL
    assert settings.paper_aspect_ratio == "Original"
    assert settings.output_mode == ExportPresetOutputMode.ABSOLUTE
    assert settings.output_path == str(folder)
    assert settings.filename_pattern == "{{ original_name }}_negpy"
    assert settings.overwrite is True
    assert stub._resolve_roundtrip_pending == (str(folder / "scan_negpy.tiff"), "scan")


class _FinishStub:
    def __init__(self):
        self.status = []

    def set_status(self, message: str, timeout: int = 0, kind: str = "info") -> None:
        self.status.append((message, timeout, kind))


def test_finish_roundtrip_reports_the_resolve_timeline(monkeypatch, tmp_path) -> None:
    tiff = tmp_path / "scan_negpy.tiff"
    tiff.write_bytes(b"tiff")
    monkeypatch.setattr(
        "negpy.desktop.controller.import_still",
        lambda path, stem: ResolveImport(True, project="Current Project", timeline="NegPy - scan"),
    )
    stub = _FinishStub()

    AppController._finish_resolve_roundtrip(stub, str(tiff), "scan")

    assert len(stub.status) == 1
    assert "Current Project / NegPy - scan" in stub.status[0][0]


def test_finish_roundtrip_reports_import_failure(monkeypatch, tmp_path) -> None:
    tiff = tmp_path / "scan_negpy.tiff"
    tiff.write_bytes(b"tiff")
    monkeypatch.setattr(
        "negpy.desktop.controller.import_still",
        lambda path, stem: ResolveImport(False, detail="scripting disabled"),
    )
    warning = MagicMock()
    monkeypatch.setattr("negpy.desktop.controller.QMessageBox.warning", warning)

    AppController._finish_resolve_roundtrip(_FinishStub(), str(tiff), "scan")

    warning.assert_called_once()
    assert "scripting disabled" in warning.call_args.args[2]


class _ExportFinishedStub:
    def __init__(self, pending):
        self._export_start_time = time.time()
        self._active_batch = "export"
        self._export_errors = []
        self._export_folder = ""
        self._resolve_roundtrip_pending = pending
        self._launch_quit_pending = None
        self._contact_sheet_folder = ""
        self.export_finished = MagicMock()
        self._finish_resolve_roundtrip = MagicMock()
        self._end_batch = MagicMock()
        self._update_thumbnail_from_state = MagicMock()


def test_export_finish_starts_the_resolve_handoff(monkeypatch) -> None:
    stub = _ExportFinishedStub(("handoff.tiff", "scan"))
    calls = []
    monkeypatch.setattr(
        "negpy.desktop.controller.QTimer.singleShot",
        lambda _delay, callback: calls.append(callback),
    )

    AppController._on_export_finished(stub)

    assert len(calls) == 1
    calls[0]()
    stub._finish_resolve_roundtrip.assert_called_once_with("handoff.tiff", "scan")
    assert stub._resolve_roundtrip_pending is None
