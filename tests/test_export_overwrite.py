import os
import tempfile
import threading
import unittest
from types import SimpleNamespace

import numpy as np

from negpy.desktop.workers.export import (
    ExportTask,
    find_export_conflicts,
    resolve_export_dir,
    resolve_export_naming,
    resolve_export_target_path,
)
from negpy.domain.models import ExportFormat, ExportPreset, ExportPresetOutputMode, WorkspaceConfig


def _task(src_path, *, out_mode, out_path="", subfolder="", fmt=ExportFormat.JPEG, overwrite=True):
    preset = ExportPreset(
        name="t",
        export_fmt=fmt,
        output_mode=out_mode,
        output_path=out_path,
        output_subfolder=subfolder,
        overwrite=overwrite,
    )
    return ExportTask(
        file_info={"name": os.path.basename(src_path), "path": src_path, "hash": "h"},
        params=WorkspaceConfig(),
        export_settings=preset,
    )


class TestExportPathResolution(unittest.TestCase):
    def test_dir_same_as_source(self):
        t = _task(os.path.join("photos", "roll", "IMG_1.RAF"), out_mode=ExportPresetOutputMode.SAME_AS_SOURCE)
        self.assertEqual(resolve_export_dir(t), os.path.join("photos", "roll"))

    def test_dir_subfolder_of_source(self):
        t = _task(os.path.join("photos", "roll", "IMG_1.RAF"), out_mode=ExportPresetOutputMode.SUBFOLDER_OF_SOURCE, subfolder="JPEG")
        self.assertEqual(resolve_export_dir(t), os.path.join("photos", "roll", "JPEG"))

    def test_dir_absolute(self):
        t = _task(os.path.join("photos", "roll", "IMG_1.RAF"), out_mode=ExportPresetOutputMode.ABSOLUTE, out_path="out")
        self.assertEqual(resolve_export_dir(t), "out")

    def test_dir_absolute_placeholder_falls_back_to_source(self):
        """A blank path or the "export" placeholder names no folder: never resolve it against the working directory."""
        for placeholder in ("", "  ", "export", "/export", "Export"):
            t = _task(
                os.path.join("photos", "roll", "IMG_1.RAF"),
                out_mode=ExportPresetOutputMode.ABSOLUTE,
                out_path=placeholder,
            )
            self.assertEqual(resolve_export_dir(t), os.path.join("photos", "roll"))

    def test_dir_subfolder_of_source_follows_each_files_own_folder(self):
        """A virtual roll's frames from three folders export into three subfolders."""
        dirs = [
            resolve_export_dir(
                _task(os.path.join("photos", roll, "IMG_1.RAF"), out_mode=ExportPresetOutputMode.SUBFOLDER_OF_SOURCE, subfolder="export")
            )
            for roll in ("a", "b", "c")
        ]
        self.assertEqual(dirs, [os.path.join("photos", roll, "export") for roll in ("a", "b", "c")])

    def test_naming_uses_format_ext_and_original_name(self):
        t = _task(os.path.join("d", "IMG_1.RAF"), out_mode=ExportPresetOutputMode.ABSOLUTE, out_path="out", fmt=ExportFormat.TIFF)
        out_dir, filename, ext = resolve_export_naming(t)
        self.assertEqual((out_dir, filename, ext), ("out", "IMG_1", "tiff"))
        self.assertEqual(resolve_export_target_path(t), os.path.join("out", "IMG_1.tiff"))


class TestFindExportConflicts(unittest.TestCase):
    def test_detects_only_existing_targets(self):
        with tempfile.TemporaryDirectory() as d:
            t1 = _task(os.path.join(d, "A.RAF"), out_mode=ExportPresetOutputMode.ABSOLUTE, out_path=d)
            t2 = _task(os.path.join(d, "B.RAF"), out_mode=ExportPresetOutputMode.ABSOLUTE, out_path=d)
            # Pre-create only t1's target on disk.
            with open(resolve_export_target_path(t1), "wb"):
                pass
            self.assertEqual(find_export_conflicts([t1, t2]), [resolve_export_target_path(t1)])

    def test_no_conflicts_when_none_exist(self):
        with tempfile.TemporaryDirectory() as d:
            t = _task(os.path.join(d, "A.RAF"), out_mode=ExportPresetOutputMode.ABSOLUTE, out_path=d)
            self.assertEqual(find_export_conflicts([t]), [])


def test_a_slash_in_the_filename_pattern_writes_into_a_new_folder(tmp_path, monkeypatch):
    import negpy.desktop.workers.export as export

    worker = export.ExportWorker.__new__(export.ExportWorker)
    worker._processor = SimpleNamespace(encode_export=lambda *a, **k: (b"jpeg bytes", ""))
    worker._written = set()
    worker._names_lock = threading.Lock()
    monkeypatch.setattr(export, "_export_resolution", lambda task: None)
    monkeypatch.setattr(export, "resolve_export_naming", lambda task: (str(tmp_path), "Roll1/frame", "jpg"))
    monkeypatch.setattr(export, "_export_target_is_a_source", lambda path, task: False)
    monkeypatch.setattr(export, "sync_export_filesystem_dates", lambda *a: None)
    task = SimpleNamespace(
        metadata_config=None,
        export_settings=SimpleNamespace(overwrite=True),
        working_color_space="",
        file_info={"path": "", "name": "frame"},
    )

    assert worker._encode_and_write(task, np.zeros((2, 2, 3), np.float32), "sRGB", None) is None

    assert [p.name for p in (tmp_path / "Roll1").iterdir()] == ["frame.jpg"]


if __name__ == "__main__":
    unittest.main()
