from __future__ import annotations

import os.path

import pytest

from negpy.infrastructure.filesystem.watcher import FolderWatchService
from negpy.infrastructure.loaders.constants import camera_ir_path, is_ir_sidecar_path


def _touch(tmp_path, *names: str) -> None:
    for name in names:
        (tmp_path / name).write_bytes(b"")


@pytest.mark.parametrize(
    "name,hidden",
    [
        ("frame1.tif", False),
        ("frame1_IR.tif", True),
        ("frame1_IR_VALID.tif", True),
        ("frame1_ir.tiff", True),
        ("frame1_IR.jpg", False),
        ("lonely_IR.tif", False),
        ("_IR.tif", False),
    ],
)
def test_ir_sidecar_predicate(tmp_path, name: str, hidden: bool) -> None:
    _touch(tmp_path, "frame1.tif", "frame1_IR.tif", "frame1_IR_VALID.tif", "frame1_ir.tiff", "frame1_IR.jpg", "lonely_IR.tif", "_IR.tif")
    assert is_ir_sidecar_path(str(tmp_path / name)) is hidden


def test_main_file_case_mismatch_still_hides_sidecar(tmp_path) -> None:
    _touch(tmp_path, "Frame2.TIF", "frame2_ir.tif")
    assert is_ir_sidecar_path(str(tmp_path / "frame2_ir.tif")) is True


def test_watcher_skips_ir_sidecars(tmp_path) -> None:
    _touch(tmp_path, "frame1.tif", "frame1_IR.tif", "frame1_IR_VALID.tif", "orphan_IR.tif")

    found = FolderWatchService.scan_for_new_files(str(tmp_path), set())

    assert sorted(os.path.basename(p) for p in found) == ["frame1.tif", "orphan_IR.tif"]


@pytest.mark.parametrize(
    "name,hidden",
    [
        ("Frame001.ARW", False),
        ("Frame001_IR.ARW", True),
        ("Frame002_R.ARW", False),
        ("Frame002_IR.ARW", True),
        ("Frame003_IR.ARW", False),  # its frame is gone
        ("Frame004_IR.ARW", False),  # only green and blue are left
        ("Frame005_IR.ARW", False),  # a JPEG is not the frame it was shot with
        ("_IR.ARW", False),
    ],
)
def test_camera_ir_raw_hides_only_beside_its_frame(tmp_path, name: str, hidden: bool) -> None:
    _touch(tmp_path, "Frame001.ARW", "Frame001_IR.ARW", "Frame002_R.ARW", "Frame002_G.ARW", "Frame002_B.ARW", "Frame002_IR.ARW")
    _touch(tmp_path, "Frame003_IR.ARW", "Frame004_G.ARW", "Frame004_B.ARW", "Frame004_IR.ARW", "Frame005.JPG", "Frame005_IR.ARW")
    assert is_ir_sidecar_path(str(tmp_path / name)) is hidden


def test_camera_ir_raw_pairs_with_the_frame_or_the_red_exposure(tmp_path) -> None:
    _touch(tmp_path, "a.ARW", "a_IR.ARW", "b_R.ARW", "b_G.ARW", "b_IR.ARW", "c.tif", "c_IR.tif", "d.ARW")

    def ir_of(name: str):
        found = camera_ir_path(str(tmp_path / name))
        return found and os.path.basename(found)

    assert ir_of("a.ARW") == "a_IR.ARW"
    assert ir_of("b_R.ARW") == "b_IR.ARW"
    assert ir_of("b_G.ARW") is None
    assert ir_of("a_IR.ARW") is None
    assert ir_of("c.tif") is None
    assert ir_of("d.ARW") is None
