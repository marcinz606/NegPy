"""A camera scan's infrared RAW, from the file beside its frame to the repaired picture."""

import os
import shutil
from dataclasses import replace

import numpy as np
import pytest

from negpy.domain.models import TiffCompression, WorkspaceConfig
from negpy.features.retouch.models import RetouchConfig
from negpy.features.rgbscan.models import RgbScanConfig
from negpy.infrastructure.capture.base import CAPTURE_ORDER, Channel
from negpy.infrastructure.capture.gphoto import GphotoCamera
from negpy.infrastructure.capture.scanlight import Scanlight
from negpy.infrastructure.simulated.gphoto import SimGphoto
from negpy.services.capture.service import CaptureService
from negpy.services.export.linear_output import _decode_linear
from negpy.services.rendering.camera_ir import camera_ir_token, load_camera_ir, warp_camera_ir
from negpy.services.rendering.image_processor import ImageProcessor
from negpy.services.rendering.preview_manager import PreviewManager


_LEVELS = {"R": 120, "G": 30, "B": 14, "IR": 40}


@pytest.fixture(scope="module")
def shots(tmp_path_factory):
    """One simulated frame: its red, green, blue and infrared RAWs by letter."""
    folder = tmp_path_factory.mktemp("shots")
    patch = pytest.MonkeyPatch()
    patch.setenv("NEGPY_SIMULATE_HARDWARE", "1")
    sim = SimGphoto()
    sim.props["iso"].value, sim.props["shutterspeed"].value = "100", "1/2"
    cam = GphotoCamera(gp_module=sim, jpeg_path=str(folder / "live.jpg"), settings_path=str(folder / "live.json"))
    cam.open()
    light = Scanlight()
    try:
        service = CaptureService(light, cam, sleep=lambda _s: None)
        for channel in (*CAPTURE_ORDER, Channel.IR):
            service.capture_channel(
                roll_name="roll", frame_number=1, output_folder=str(folder), channel=channel, level=_LEVELS[channel.letter]
            )
    finally:
        light.close()
        cam.close()
        patch.undo()
    return {c: str(folder / f"roll_Frame001_{c}.DNG") for c in ("R", "G", "B", "IR")}


@pytest.fixture
def frame(shots, tmp_path):
    """(red path, its RgbScanConfig) of a triplet copied into its own folder, infrared included."""
    paths = {c: str(tmp_path / f"f_{c}.DNG") for c in shots}
    for c, src in shots.items():
        shutil.copy(src, paths[c])
    return paths["R"], RgbScanConfig(enabled=True, green_path=paths["G"], blue_path=paths["B"])


def _specks(ir: np.ndarray) -> np.ndarray:
    inner = ir[ir.shape[0] // 5 : -ir.shape[0] // 5, ir.shape[1] // 5 : -ir.shape[1] // 5]
    return inner < 0.5 * np.median(inner)


def test_a_triplet_preview_carries_its_infrared_plane(frame) -> None:
    red, rgbscan = frame
    out, _dims, meta = PreviewManager().load_linear_preview_rgb(red, rgbscan, "Adobe RGB")
    ir = meta["ir_preview"]
    assert ir is not None and ir.shape == out.shape[:2]
    # Clean film is bright whatever the infrared shutter was, and the dust is dark.
    assert np.median(ir) > 0.8
    assert 0 < _specks(ir).mean() < 0.05


def test_a_one_exposure_frame_carries_it_too(shots, tmp_path) -> None:
    main = str(tmp_path / "one.DNG")
    shutil.copy(shots["G"], main)
    shutil.copy(shots["IR"], str(tmp_path / "one_IR.DNG"))
    out, _dims, meta = PreviewManager().load_linear_preview(main, "Adobe RGB")
    assert meta["ir_preview"].shape == out.shape[:2]


def test_a_retaken_infrared_shot_is_not_served_from_the_cache(frame) -> None:
    red, rgbscan = frame
    ir_path = red.replace("_R.", "_IR.")
    manager = PreviewManager()

    def load():
        return manager.load_linear_preview_rgb(red, rgbscan, "Adobe RGB", file_hash="h")[2]["ir_preview"]

    first = load()
    assert load() is first
    before = camera_ir_token(red)
    os.utime(ir_path, ns=(1, 1))
    assert camera_ir_token(red) != before
    assert load() is not first
    os.remove(ir_path)
    assert camera_ir_token(red) == ""
    assert load() is None


def test_export_decode_reads_infrared_only_for_ir_removal(frame) -> None:
    red, rgbscan = frame
    config = replace(WorkspaceConfig(), rgbscan=rgbscan)
    processor = ImageProcessor()
    f32, ir, _cs = processor._load_source_f32(red, config)
    assert ir is None
    config = replace(config, retouch=replace(RetouchConfig(), ir_dust_remove=True))
    f32, ir, _cs = processor._load_source_f32(red, config)
    assert ir.shape == f32.shape[:2]


def test_ir_removal_repairs_the_dust_of_a_camera_scan(frame) -> None:
    red, rgbscan = frame
    img, _dims, meta = PreviewManager().load_linear_preview_rgb(red, rgbscan, "Adobe RGB")
    config = replace(WorkspaceConfig(), rgbscan=rgbscan, retouch=replace(RetouchConfig(), ir_dust_remove=True))
    img, ir = np.asarray(img), meta["ir_preview"]
    fixed, mask, degenerate, _routed = ImageProcessor()._ir_bake(img, ir, config, "h")
    assert not degenerate and mask is not None
    h, w = ir.shape
    window = slice(h // 5, -h // 5), slice(w // 5, -w // 5)
    dust = _specks(ir)
    assert np.median(fixed[window][dust]) > 1.5 * np.median(img[window][dust])


def test_linear_output_returns_the_infrared_plane(frame) -> None:
    red, rgbscan = frame
    rgb, ir, _wb, _meta = _decode_linear(red, rgbscan=rgbscan)
    assert ir is not None and ir.shape == rgb.shape[:2]


def test_a_black_or_unreadable_infrared_shot_is_ignored(shots, tmp_path, monkeypatch) -> None:
    import negpy.services.rendering.camera_ir as camera_ir

    main = str(tmp_path / "x.DNG")
    shutil.copy(shots["G"], main)
    (tmp_path / "x_IR.DNG").write_bytes(b"not a raw")
    visible = np.ones((40, 60, 3), np.float32)
    assert load_camera_ir(main, visible) is None
    monkeypatch.setattr(camera_ir, "_decode", lambda _p: np.full((40, 60), 0.001, np.float32))
    assert load_camera_ir(main, visible) is None
    monkeypatch.setattr(camera_ir, "_decode", lambda _p: np.full((60, 40), 0.5, np.float32))
    assert load_camera_ir(main, visible) is None  # another shape than its frame
    monkeypatch.setattr(camera_ir, "_decode", lambda _p: np.full((40, 60), 0.1, np.float32))
    assert load_camera_ir(main, visible) == pytest.approx(0.9)


def test_a_channel_with_its_own_infrared_keeps_it(frame, monkeypatch) -> None:
    red, rgbscan = frame
    manager, own = PreviewManager(), np.full((4, 6), 0.7, np.float32)
    channel = np.full((4, 6, 3), 0.5, np.float32)
    monkeypatch.setattr(manager, "load_linear_preview", lambda *a, **k: (channel, (4, 6), {"ir_preview": own}))
    assert manager.load_linear_preview_rgb(red, rgbscan, "Adobe RGB")[2]["ir_preview"] is own


def test_infrared_that_lands_during_the_decode_is_read_on_the_next_open(shots, tmp_path, monkeypatch) -> None:
    import negpy.services.rendering.preview_manager as preview_manager

    main, ir_path = str(tmp_path / "one.DNG"), str(tmp_path / "one_IR.DNG")
    shutil.copy(shots["G"], main)
    load = preview_manager.load_camera_ir

    def _lands_late(*args):
        plane = load(*args)
        shutil.copy(shots["IR"], ir_path)
        return plane

    manager = PreviewManager()
    with monkeypatch.context() as patch:
        patch.setattr(preview_manager, "load_camera_ir", _lands_late)
        assert manager.load_linear_preview(main, "Adobe RGB", file_hash="h")[2]["ir_preview"] is None
    assert manager.load_linear_preview(main, "Adobe RGB", file_hash="h")[2]["ir_preview"] is not None


@pytest.mark.parametrize("ca", [False, True])
def test_the_infrared_warp_matches_the_green_channel_of_its_frame(ca) -> None:
    from negpy.features.lens.logic import apply_lens
    from negpy.features.lens.models import LensCorrections, LensMetadata
    from negpy.infrastructure.loaders.lens_metadata import SonyWarp

    # Red reads farther out than green, so with CA it alone sets the fill scale.
    warp = SonyWarp((0, 40, 160, 420, 800, 1300), (0, 900, 1800, 2700, 3600, 4500), (0, -50, -120, -180, -300, -420))
    lens, corrections = LensMetadata(warps=(warp,)), LensCorrections(distortion=True, ca=ca)
    plane = np.random.default_rng(1).random((120, 180), np.float32)
    rgb = np.repeat(plane[..., None], 3, axis=2)
    out = warp_camera_ir(plane, {"lens_correction": lens, "orientation": 1}, corrections)
    assert np.array_equal(out, np.clip(apply_lens(rgb, lens, 1, corrections)[..., 1], 0.0, 1.0))
    assert not np.array_equal(out, plane)


def test_a_merged_triplet_keeps_its_infrared(frame) -> None:
    from negpy.desktop.workers.frame_merge import FrameMergeTask, FrameMergeWorker

    red, rgbscan = frame
    out = red.replace("_R.DNG", "_RGB.tif")
    done = []
    worker = FrameMergeWorker()
    worker.finished.connect(lambda results, aborted: done.extend(results))
    worker.run(
        [
            FrameMergeTask(
                asset={"path": red},
                params=replace(WorkspaceConfig(), rgbscan=rgbscan),
                out_path=out,
                compression=TiffCompression.ZIP,
                kind="rgb",
            )
        ]
    )
    assert [r.error for r in done] == [""]
    _out, _dims, meta = PreviewManager().load_linear_preview(out, "Adobe RGB")
    assert meta["ir_preview"] is not None and 0 < _specks(meta["ir_preview"]).mean() < 0.05
