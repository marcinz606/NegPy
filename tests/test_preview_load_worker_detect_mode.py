"""
Guards PreviewLoadWorker._detect after the use_camera_wb rename.

The worker previously read task.linear_raw and passed linear_raw=True to
load_linear_preview; both were renamed to use_camera_wb during the #210 merge.
A wrong reference here is a silent runtime crash (not a merge conflict), so these
tests pin the wiring:
  - camera-WB preview (use_camera_wb=True): the answer the load measured before its white
    balance, which hides the C41 orange mask, or else a lean no-WB decode (decode_for_detection).
  - no-WB preview (use_camera_wb=False): classify the buffer we already have.
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from test_ahd_parity import write_cfa_dng
from xtrans_cfa import XTRANS_CFA, write_xtrans_dng

from negpy.features.hdr.models import HdrConfig
from negpy.features.rgbscan.models import RgbScanConfig
from negpy.features.stitch.models import StitchConfig
from negpy.features.process.logic import FilmReading
from negpy.features.process.models import ProcessMode


def _task(use_camera_wb: bool):
    from negpy.desktop.workers.render import PreviewLoadTask

    return PreviewLoadTask(
        file_path="/fake/path.dng",
        workspace_color_space="Adobe RGB",
        use_camera_wb=use_camera_wb,
        detect_mode=True,
    )


def test_detect_mode_camera_wb_redecodes_no_wb(qapp):
    from negpy.desktop.workers.render import PreviewLoadWorker

    service = MagicMock()
    rescan = np.zeros((4, 4, 3), dtype=np.float32)
    service.decode_for_detection.return_value = rescan
    worker = PreviewLoadWorker(service)

    camera_wb_buf = np.ones((4, 4, 3), dtype=np.float32)
    with patch("negpy.features.process.logic.detect_process_and_source", return_value=FilmReading(ProcessMode.C41, True)) as dpm:
        result = worker._detect(_task(use_camera_wb=True), camera_wb_buf)

    assert result == (ProcessMode.C41, None)
    # Camera WB hides the C41 mask → a lean no-WB decode is run for detection.
    service.decode_for_detection.assert_called_once_with("/fake/path.dng")
    service.load_linear_preview.assert_not_called()
    # Classified the freshly re-decoded no-WB buffer, not the camera-WB one.
    assert dpm.call_args[0][0] is rescan


def test_detect_mode_no_wb_uses_existing_buffer(qapp):
    from negpy.desktop.workers.render import PreviewLoadWorker

    service = MagicMock()
    worker = PreviewLoadWorker(service)

    no_wb_buf = np.ones((4, 4, 3), dtype=np.float32)
    with patch("negpy.features.process.logic.detect_process_and_source", return_value=FilmReading(ProcessMode.BW, False)) as dpm:
        result = worker._detect(_task(use_camera_wb=False), no_wb_buf)

    assert result == (ProcessMode.BW, None)
    service.load_linear_preview.assert_not_called()
    assert dpm.call_args[0][0] is no_wb_buf


def test_rgb_import_with_detection_disabled_never_calls_classifier(qapp):
    from negpy.desktop.workers.render import PreviewLoadTask, PreviewLoadWorker

    service = MagicMock()
    raw = np.ones((4, 4, 3), dtype=np.float32)
    service.load_linear_preview_rgb.return_value = (raw, (4, 4), {})
    worker = PreviewLoadWorker(service)
    finished = []
    worker.finished.connect(lambda *args: finished.append(args))
    task = PreviewLoadTask(
        file_path="r.ARW",
        rgbscan=RgbScanConfig(enabled=True, green_path="g.ARW", blue_path="b.ARW"),
        workspace_color_space="Adobe RGB",
        use_camera_wb=False,
        detect_mode=False,
    )

    with patch("negpy.features.process.logic.detect_process_and_source") as dpm:
        worker.process(task)

    dpm.assert_not_called()
    assert finished[0][5] == ""
    assert finished[0][9] is None


def test_automatic_import_returns_classifier_result_from_public_process(qapp):
    from negpy.desktop.workers.render import PreviewLoadTask, PreviewLoadWorker

    service = MagicMock()
    raw = np.ones((4, 4, 3), dtype=np.float32)
    service.load_linear_preview.return_value = (raw, (4, 4), {})
    worker = PreviewLoadWorker(service)
    finished = []
    worker.finished.connect(lambda *args: finished.append(args))
    task = PreviewLoadTask(
        file_path="auto.ARW",
        workspace_color_space="Adobe RGB",
        use_camera_wb=False,
        use_splash=False,
        detect_mode=True,
    )

    with patch("negpy.features.process.logic.detect_process_and_source", return_value=FilmReading(ProcessMode.E6, True)) as dpm:
        worker.process(task)

    dpm.assert_called_once_with(raw)
    assert finished[0][5] == ProcessMode.E6
    assert finished[0][9] is None


def test_a_source_only_task_returns_the_fact_and_no_mode(qapp):
    from negpy.desktop.workers.render import PreviewLoadTask, PreviewLoadWorker

    worker = PreviewLoadWorker(MagicMock())
    task = PreviewLoadTask(file_path="a.ARW", workspace_color_space="Adobe RGB", use_camera_wb=False, detect_source=True)

    with patch("negpy.features.process.logic.detect_process_and_source", return_value=FilmReading(ProcessMode.BW, True)):
        assert worker._detect(task, np.ones((4, 4, 3), dtype=np.float32)) == ("", FilmReading(ProcessMode.BW, True))


@pytest.mark.parametrize("camera_wb, measured", [(False, False), (True, True), (True, False)])
def test_a_slide_check_never_reads_the_file_twice(qapp, camera_wb, measured):
    from negpy.desktop.workers.render import PreviewLoadTask, PreviewLoadWorker

    service, slide = MagicMock(), FilmReading(ProcessMode.E6, True, True)
    worker = PreviewLoadWorker(service)
    task = PreviewLoadTask(file_path="a.ARW", workspace_color_space="Adobe RGB", use_camera_wb=camera_wb, detect_film=True)
    with patch("negpy.features.process.logic.detect_process_and_source", return_value=slide):
        got = worker._detect(task, np.ones((4, 4, 3), dtype=np.float32), slide if measured else None)
    assert got == ("", None if camera_wb and not measured else slide)
    service.decode_for_detection.assert_not_called()


@pytest.mark.parametrize(
    "loader, merge",
    [
        ("load_linear_preview_rgb", {"rgbscan": RgbScanConfig(enabled=True, green_path="g.ARW", blue_path="b.ARW")}),
        ("load_linear_preview_stitch", {"stitch": StitchConfig(stitch_enabled=True, stitch_paths=("b.ARW",))}),
        ("load_linear_preview_hdr", {"hdr": HdrConfig(hdr_enabled=True, hdr_paths=("b.ARW",))}),
    ],
)
def test_a_merged_photo_brings_its_reading_too(qapp, loader, merge):
    from negpy.desktop.workers.render import PreviewLoadTask, PreviewLoadWorker

    service, slide = MagicMock(), FilmReading(ProcessMode.E6, True, True)
    getattr(service, loader).return_value = (np.ones((4, 4, 3), dtype=np.float32), (4, 4), {})
    worker, finished = PreviewLoadWorker(service), []
    worker.finished.connect(lambda *args: finished.append(args))
    task = PreviewLoadTask(file_path="a.ARW", workspace_color_space="Adobe RGB", use_camera_wb=False, detect_film=True, **merge)
    with patch("negpy.features.process.logic.detect_process_and_source", return_value=slide):
        worker.process(task)
    assert finished[0][9] == slide._replace(sure="rgbscan" not in merge), "a triplet's own exposures set its balance"


def test_vram_capped_emits_when_metadata_flags_it(qapp):
    """A capped HQ load (see preview_manager._load_from_open_raw) fires vram_capped
    alongside finished, so the controller can surface a status message instead of
    the load silently coming back smaller than requested."""
    from negpy.desktop.workers.render import PreviewLoadTask, PreviewLoadWorker

    service = MagicMock()
    raw = np.ones((4, 4, 3), dtype=np.float32)
    service.load_linear_preview.return_value = (raw, (4, 4), {"vram_capped_long_edge": 6144})
    worker = PreviewLoadWorker(service)
    capped = []
    worker.vram_capped.connect(lambda *args: capped.append(args))
    task = PreviewLoadTask(
        file_path="big.tif",
        workspace_color_space="Adobe RGB",
        use_camera_wb=False,
        use_splash=False,
        full_resolution=True,
        detect_mode=False,
    )

    worker.process(task)

    assert capped == [("big.tif", 6144)]


def test_vram_capped_does_not_emit_when_uncapped(qapp):
    from negpy.desktop.workers.render import PreviewLoadTask, PreviewLoadWorker

    service = MagicMock()
    raw = np.ones((4, 4, 3), dtype=np.float32)
    service.load_linear_preview.return_value = (raw, (4, 4), {})
    worker = PreviewLoadWorker(service)
    capped = []
    worker.vram_capped.connect(lambda *args: capped.append(args))
    task = PreviewLoadTask(
        file_path="small.tif",
        workspace_color_space="Adobe RGB",
        use_camera_wb=False,
        use_splash=False,
        full_resolution=True,
        detect_mode=False,
    )

    worker.process(task)

    assert capped == []


def test_new_preview_generation_skips_older_queued_work(qapp):
    from negpy.desktop.workers.render import PreviewLoadTask, PreviewLoadWorker

    service = MagicMock()
    worker = PreviewLoadWorker(service)
    old = PreviewLoadTask(
        file_path="old.dng",
        workspace_color_space="Adobe RGB",
        use_camera_wb=False,
        generation=1,
        use_splash=False,
    )
    worker._state.expect_generation(2)

    worker.process(old)

    service.load_linear_preview.assert_not_called()


def test_obsolete_preview_failure_is_not_reported(qapp):
    from negpy.desktop.workers.render import PreviewLoadTask, PreviewLoadWorker

    service = MagicMock()
    worker = PreviewLoadWorker(service)
    task = PreviewLoadTask(
        file_path="old.dng",
        workspace_color_space="Adobe RGB",
        use_camera_wb=False,
        generation=1,
        use_splash=False,
    )
    errors = []
    failures = []
    worker.error.connect(errors.append)
    worker.load_failed.connect(lambda *args: failures.append(args))

    def fail_after_navigation(*_args, **_kwargs):
        worker._state.expect_generation(2)
        raise RuntimeError("obsolete failure")

    service.load_linear_preview.side_effect = fail_after_navigation
    worker._state.expect_generation(1)
    worker.process(task)

    assert errors == []
    assert failures == []


def test_the_decode_orientation_rides_out_with_the_loaded_preview(qapp):
    from negpy.desktop.workers.render import PreviewLoadTask, PreviewLoadWorker

    service = MagicMock()
    service.load_linear_preview.return_value = (np.ones((4, 4, 3), dtype=np.float32), (4, 4), {"orientation": 6})
    worker = PreviewLoadWorker(service)
    finished = []
    worker.finished.connect(lambda *args: finished.append(args))

    worker.process(PreviewLoadTask(file_path="turned.ARW", workspace_color_space="Adobe RGB", use_camera_wb=False, use_splash=False))

    assert finished[0][6][4] == 6


def _film_raw(path, film: str, sensor: str, black: tuple = (256,)) -> None:
    """A raw of masked color film, of B&W film or of a slide, with a white balance that hides the mask."""
    rng = np.random.default_rng(3)
    h, w = 1200, 1800
    scene = rng.uniform(0.2, 1.0, size=(h // 60, w // 60, 1 if film == "bw" else 3)).repeat(60, 0).repeat(60, 1)
    if film == "slide":
        light = scene[..., :1]
        rgb = 10 ** (2.75 * (light - 1.0)) * (1.0 - 0.9 * (1.0 - scene) * (1.0 - light))  # its whites are neutral
    else:
        rgb = scene * ((0.5, 0.5, 0.5) if film == "bw" else (0.9, 0.45, 0.2))
    cfa = XTRANS_CFA if sensor == "xtrans" else np.array([[0, 1], [1, 2]])
    colors = np.tile(cfa, (h // len(cfa), w // len(cfa)))
    mosaic = (256 + 15000 * np.take_along_axis(rgb, colors[..., None], 2)[..., 0]).astype(np.uint16)
    if sensor == "xtrans":
        write_xtrans_dng(path, mosaic, neutral=(0.9, 0.45, 0.2))
    else:
        write_cfa_dng(path, mosaic, (0, 1, 1, 2), black=black, neutral=(0.9, 0.45, 0.2))


def _load(manager, path, **settings):
    from negpy.desktop.workers.render import PreviewLoadTask, PreviewLoadWorker

    worker, finished = PreviewLoadWorker(manager), []
    worker.finished.connect(lambda *args: finished.append(args))
    task = PreviewLoadTask(
        **{
            "file_path": str(path),
            "workspace_color_space": "Adobe RGB",
            "use_camera_wb": True,
            "file_hash": "h",
            "detect_mode": True,
            "detect_source": True,
            **settings,
        }
    )
    worker.process(task)
    film = finished[0][9]
    assert finished[0][5] == film.mode
    return film


@pytest.mark.parametrize("sensor", ["bayer", "xtrans"])
@pytest.mark.parametrize("film", ["c41", "bw", "slide"])
@pytest.mark.parametrize("settings", [{}, {"use_splash": False}, {"full_resolution": True}, {"demosaic": "AHD"}, {"highlight_mode": 2}])
def test_a_camera_wb_load_detects_the_film_without_a_second_read(tmp_path, qapp, sensor, film, settings):
    from negpy.features.process.logic import detect_process_and_source
    from negpy.services.rendering.preview_manager import PreviewManager

    path = tmp_path / "f.dng"
    _film_raw(path, film, sensor)
    want = detect_process_and_source(PreviewManager().decode_for_detection(str(path)))
    read = {"bw": (ProcessMode.BW, False), "c41": (ProcessMode.C41, True, True), "slide": (ProcessMode.E6, True, True)}
    assert want == FilmReading(*read[film])
    manager = PreviewManager()
    with patch.object(manager, "decode_for_detection") as second_read:
        assert _load(manager, path, **settings) == want
        assert _load(manager, path, **settings) == want  # from the preview cache
    second_read.assert_not_called()


def test_a_raw_only_libraw_can_decode_is_read_again(tmp_path, qapp):
    from negpy.services.rendering.preview_manager import PreviewManager

    path = tmp_path / "f.dng"
    _film_raw(path, "c41", "bayer", black=(200, 260, 310, 290))
    manager = PreviewManager()
    with patch.object(manager, "decode_for_detection", wraps=manager.decode_for_detection) as second_read:
        assert _load(manager, path) == FilmReading(ProcessMode.C41, True, True)
    second_read.assert_called_once_with(str(path))


def test_a_failed_measurement_leaves_the_load_and_the_second_read(tmp_path, qapp):
    from negpy.services.rendering import preview_manager as pm

    path = tmp_path / "f.dng"
    _film_raw(path, "bw", "bayer")
    manager = pm.PreviewManager()
    with (
        patch.object(pm, "fast_neutral_samples", side_effect=ValueError),
        patch.object(manager, "decode_for_detection", wraps=manager.decode_for_detection) as second_read,
    ):
        assert _load(manager, path) == FilmReading(ProcessMode.BW, False)
    second_read.assert_called_once_with(str(path))


@pytest.mark.parametrize("balance, measured", [((True, False), True), ((False, False), False), ((False, True), False)])
def test_only_a_camera_wb_load_measures_the_film(tmp_path, balance, measured):
    """Another load is classified from its own pixels, which carry no camera white balance unless it is baked in."""
    from negpy.services.rendering.preview_manager import PreviewManager

    path = tmp_path / "f.dng"
    _film_raw(path, "c41", "bayer")
    _, _, meta = PreviewManager().load_linear_preview(str(path), "Adobe RGB", balance[0], bake_camera_wb=balance[1])
    assert meta["film"] == (FilmReading(ProcessMode.C41, True, True) if measured else None)


def test_the_film_is_measured_to_the_white_level_of_the_camera(tmp_path):
    from negpy.services.rendering import preview_manager as pm

    path = tmp_path / "f.dng"
    _film_raw(path, "c41", "bayer")
    with (
        patch.object(pm, "_user_sat", return_value=9000),
        patch.object(pm, "fast_neutral_samples", wraps=pm.fast_neutral_samples) as samples,
    ):
        pm.PreviewManager().load_linear_preview(str(path), "Adobe RGB", True)
    assert samples.call_args.args[-1] == 9000
