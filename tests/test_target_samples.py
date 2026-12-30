"""The photos of the targets page: which frames it picks, and how they print again as a target moves."""

from dataclasses import replace
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import tifffile
from PyQt6.QtGui import QIcon, QImage, QPixmap

from negpy.desktop.target_samples import BRIGHT, DARK, FLAT, NORMAL, FrameTone, frame_tone, pick_samples
from negpy.desktop.workers import target_samples
from negpy.desktop.workers.target_samples import SampleFrame, SampleSetup, TargetSamples
from negpy.domain.models import WorkspaceConfig
from negpy.features.exposure.models import DEFAULT_TARGETS, apply_targets
from negpy.features.geometry.logic import autocrop_detection_key
from negpy.features.geometry.models import with_auto_crop
from negpy.features.process.logic import effective_linear_raw
from negpy.infrastructure.gpu.device import GPUDevice
from negpy.kernel.system.override import PREVIEW_SIZE_DEFAULT

AUTO_OFF = replace(WorkspaceConfig(), exposure=replace(WorkspaceConfig().exposure, auto_exposure=False, auto_normalize_contrast=False))


@pytest.fixture(autouse=True)
def _factory_targets():
    yield
    apply_targets(dict(DEFAULT_TARGETS))


# --- the pick ---


def test_a_roll_gives_a_bright_a_normal_a_flat_and_a_dark_frame():
    tones = [FrameTone(m, r) for m, r in ((0.5, 0.6), (0.9, 0.5), (0.45, 0.2), (0.1, 0.5), (0.6, 0.7))]
    assert pick_samples(tones) == [(BRIGHT, 1), (NORMAL, 0), (FLAT, 2), (DARK, 3)]


def test_a_blank_frame_is_never_a_sample():
    tones = [FrameTone(0.99, 0.01), FrameTone(0.5, 0.6), FrameTone(0.7, 0.5), FrameTone(0.01, 0.0)]
    assert {i for _, i in pick_samples(tones)} == {1, 2}


def test_one_odd_frame_does_not_stand_for_a_long_roll():
    tones = [FrameTone(0.3 + 0.01 * i, 0.5) for i in range(36)] + [FrameTone(1.0, 0.5)]
    assert dict(pick_samples(tones))[BRIGHT] != 36


@pytest.mark.parametrize("count", range(6))
def test_a_short_roll_shows_each_frame_once(count):
    picked = [i for _, i in pick_samples([FrameTone(0.1 * i, 0.5) for i in range(count)])]
    assert len(picked) == len(set(picked)) == min(count, 4)


def test_a_roll_of_blank_frames_still_shows_them():
    assert len(pick_samples([FrameTone(0.5, 0.0)] * 5)) == 4


def test_the_tone_of_a_frame():
    ramp = np.repeat(np.linspace(0, 255, 256).astype(np.uint8)[None, :, None], 3, axis=2)
    tone = frame_tone(np.repeat(ramp, 16, axis=0))
    assert tone.middle == pytest.approx(0.5, abs=0.02)
    assert tone.range == pytest.approx(0.4, abs=0.02)  # of the middle half


def test_the_bare_light_around_an_uncropped_scan_does_not_count():
    scan = np.full((80, 120, 3), 255, np.uint8)
    scan[10:70, 20:100] = 60
    assert frame_tone(scan) == pytest.approx((60 / 255, 0.0), abs=0.01)


# --- the controller's part ---


def _roll(monkeypatch, assets, configs=None, joined=()):
    from negpy.desktop import controller as module

    icons = {}
    for i, asset in enumerate(assets):
        image = QImage(60, 40, QImage.Format.Format_RGB888)
        image.fill(0)
        for x in range(60):
            for y in range(40):
                shade = min(255, 20 * i + 2 * x)
                image.setPixel(x, y, 0xFF000000 | shade * 0x010101)
        icons[asset["hash"]] = QIcon(QPixmap.fromImage(image))
    monkeypatch.setattr(module, "asset_thumbnail_key", lambda asset: asset["hash"])
    controller = SimpleNamespace(
        state=SimpleNamespace(
            uploaded_files=assets,
            thumbnails=icons,
            rendered_thumbnails=set(),
            workspace_color_space="Adobe RGB",
            gpu_enabled=False,
            current_file_hash="h1",
        ),
        diptych_pair=lambda asset: ("a", "b") if asset["hash"] in joined else None,
        _config_for_batch_asset=lambda asset: (configs or {}).get(asset["hash"], WorkspaceConfig()),
        preview_service=MagicMock(),
        effective_input_icc=lambda: None,
    )
    controller.asset_store = SimpleNamespace(get_thumbnail_fingerprint=lambda key: None)
    controller.thumbnail_is_stale = lambda asset: True
    controller._auto_crop_found = module.AppController._auto_crop_found
    for name in ("_sample_prints", "_sample_frame", "_print_shape", "_neighbor_crop", "_thumbnail_picture"):
        setattr(controller, name, MethodType(getattr(module.AppController, name), controller))
    return controller


def _picked(controller) -> set:
    from negpy.desktop.controller import AppController

    samples = AppController.target_samples(controller)
    return set() if samples is None else {frame.info["hash"] for frame in samples.frames}


def _assets(count):
    return [{"hash": f"h{i}", "name": f"{i}.tif", "path": f"/{i}.tif"} for i in range(count)]


def test_rejected_and_joined_frames_are_no_samples(qapp, monkeypatch):
    assets = _assets(7)
    assets[0]["excluded"] = True
    picked = _picked(_roll(monkeypatch, assets, joined=("h6", "h3")))
    assert len(picked) == 4
    assert not picked & {"h0", "h3", "h6"}


def test_frames_with_auto_on_come_first(qapp, monkeypatch):
    configs = {f"h{i}": AUTO_OFF for i in (0, 2, 6)}
    assert _picked(_roll(monkeypatch, _assets(7), configs)) == {"h1", "h3", "h4", "h5"}


@pytest.mark.parametrize("left_out", ("without Auto", "joined"))
def test_four_first_picks_that_are_left_out_make_way_for_the_rest(qapp, monkeypatch, left_out):
    first = _picked(_roll(monkeypatch, _assets(8)))
    assert len(first) == 4
    configs, joined = ({h: AUTO_OFF for h in first}, ()) if left_out == "without Auto" else (None, first)
    assert _picked(_roll(monkeypatch, _assets(8), configs, joined)) == {f"h{i}" for i in range(8)} - first


def test_a_roll_without_auto_still_shows_its_frames(qapp, monkeypatch):
    assert len(_picked(_roll(monkeypatch, _assets(5), {f"h{i}": AUTO_OFF for i in range(5)}))) == 4


def test_before_the_first_thumbnail_the_open_frame_stands_for_the_roll(qapp, monkeypatch):
    controller = _roll(monkeypatch, _assets(3))
    controller.state.thumbnails = {}
    assert _picked(controller) == {"h1"}
    controller.state.current_file_hash = None
    assert _picked(controller) == set()


def _cropped(rect=None, rotation=0, **fields):
    """Auto Crop is on, and has found *rect*."""
    config = with_auto_crop(WorkspaceConfig(), True)
    geometry = replace(config.geometry, rotation=rotation, **fields)
    if rect is not None:
        geometry = replace(geometry, crop_rect=rect, crop_detect_key=autocrop_detection_key(geometry))
    return replace(config, geometry=geometry)


SQUARE = (0.2, 0.05, 0.8, 0.95)
BY_HAND = replace(WorkspaceConfig(), geometry=replace(WorkspaceConfig().geometry, crop_rect=(0.0, 0.0, 0.5, 1.0)))


@pytest.mark.parametrize(
    ("config", "stored", "stale", "shows", "shape"),
    [
        (WorkspaceConfig(), "quick", True, True, (60, 40)),  # no crop
        (_cropped(), "quick", True, False, (36, 36)),  # the nearest one's crop, not the one made by hand
        (_cropped(rotation=2), "quick", True, False, (36, 36)),
        (_cropped(rotation=1), "quick", True, False, (60, 40)),  # no other stands this way
        (_cropped(autocrop_mode="film"), "quick", True, False, (36, 36)),
        (_cropped((0.0, 0.0, 0.5, 1.0)), "quick", True, False, (30, 40)),  # cropped after its thumbnail
        (_cropped((0.0, 0.0, 0.5, 1.0)), None, False, False, (30, 40)),  # the open one, before its first render
        (_cropped((0.0, 0.0, 0.5, 1.0)), "on canvas", False, True, (60, 40)),  # and after it
        (BY_HAND, "quick", True, False, (30, 40)),
        (_cropped(SQUARE), "drawn", False, True, (60, 40)),
        (_cropped(), "drawn", False, True, (60, 40)),  # Auto Crop finds nothing here, or drew it
        (WorkspaceConfig(), "drawn", True, False, (60, 40)),  # edited since, perhaps its crop
    ],
)
def test_a_thumbnail_with_another_crop_stays_off_the_page(qapp, monkeypatch, config, stored, stale, shows, shape):
    from negpy.desktop import controller as module

    far = _cropped((0.0, 0.0, 0.1, 1.0))
    configs = {"h0": far, "h1": far, "h2": BY_HAND, "h3": config, "h4": _cropped(SQUARE)}
    controller = _roll(monkeypatch, _assets(6), configs)
    if stored == "on canvas":
        controller.state.rendered_thumbnails.add("h3")
    monkeypatch.setattr(module, "thumbnail_is_quick", lambda mark: mark in ("quick", "on canvas"))
    controller.asset_store.get_thumbnail_fingerprint = lambda key: stored
    controller.thumbnail_is_stale = lambda asset: stale
    asset = controller.state.uploaded_files[3]
    frame = controller._sample_frame("", asset, controller._thumbnail_picture(asset)[0])
    assert frame.config is config and frame.stand_in.isNull() is not shows
    assert (frame.shape.width(), frame.shape.height()) == pytest.approx(shape)
    assert module.AppController.print_shape(controller, asset) == frame.shape


# --- the prints ---


def _negative(path, low, high):
    """A ramp whose density range makes Auto Grade act."""
    ramp = np.geomspace(low, high, 300)[None, :, None] * np.array([0.9, 0.6, 0.4])
    tifffile.imwrite(path, (np.repeat(ramp, 200, axis=0) * 65535).astype(np.uint16), photometric="rgb")


@pytest.fixture
def frames(tmp_path):
    made = []
    for name, low, high in ((BRIGHT, 0.01, 0.6), (DARK, 0.1, 0.5)):
        path = tmp_path / f"{len(made)}.tif"
        _negative(path, low, high)
        made.append(
            SampleFrame(
                name,
                {"path": str(path), "name": path.name, "hash": path.name},
                WorkspaceConfig(),
                QImage(6, 4, QImage.Format.Format_RGB888),
            )
        )
    return made


DISPLAY = ("Adobe RGB", None, None)


def _setup(gpu):
    from negpy.services.rendering.preview_manager import PreviewManager

    return SampleSetup(PreviewManager(), PreviewManager(), "Adobe RGB", False, gpu)


@pytest.fixture(params=[False, True], ids=["cpu", "gpu"])
def samples(qapp, frames, request):
    if request.param and not GPUDevice.get().is_available:
        pytest.skip("no GPU")
    made = TargetSamples(frames, _setup(request.param))
    yield made
    made.stop(wait=True)


def _wait(qapp, done, seconds=20):
    import time

    end = time.monotonic() + seconds
    while not done():
        assert time.monotonic() < end, "nothing came"
        qapp.processEvents()
        time.sleep(0.002)


class _Shown(dict):
    """What the page would show: each frame's last picture and the request it is for."""

    def __init__(self, qapp, samples):
        super().__init__()
        self._qapp, self._samples = qapp, samples
        samples.printed.connect(lambda i, request, levels: self.update({i: (request, levels)}))

    def after(self, auto=True, display=DISPLAY):
        """The pictures once every frame has printed for a new request."""
        count = len(self._samples.frames)
        request = self._samples.request(auto, display)
        _wait(self._qapp, lambda: [self.get(i, (0,))[0] for i in range(count)] == [request] * count)
        return [self[i][1][0] for i in range(count)]


def _middle(picture):
    return picture.pixelColor(picture.width() // 2, picture.height() // 2)


def test_every_frame_prints_at_the_newest_targets(qapp, samples):
    shown = _Shown(qapp, samples)
    before = shown.after()
    assert max(before[0].width(), before[0].height()) <= target_samples.SAMPLE_PX
    apply_targets(dict(DEFAULT_TARGETS, anchor_target_density=1.1))
    assert all(_middle(new).lightness() < _middle(old).lightness() for new, old in zip(shown.after(), before))
    apply_targets(dict(DEFAULT_TARGETS))
    assert shown.after() == before  # pixel for pixel, or "No change" would not mean it


def test_targets_that_change_during_a_print_reach_the_next_one(frames, monkeypatch):
    """The engine must not take the picture it has for one with the new targets."""
    if not GPUDevice.get().is_available:
        pytest.skip("no GPU")
    from negpy.services.rendering.gpu_engine import GPUEngine

    worker, upload, darker = target_samples._SampleWorker(frames[:1], _setup(True)), GPUEngine._upload_unified_uniforms, []

    def picture():
        worker.want(True, DISPLAY)
        worker.run()
        return worker.take(0)[1][0]

    def upload_then_move(engine, *args, **kwargs):
        upload(engine, *args, **kwargs)
        if darker:
            apply_targets(dict(DEFAULT_TARGETS, anchor_target_density=darker.pop()))

    monkeypatch.setattr(GPUEngine, "_upload_unified_uniforms", upload_then_move)
    try:
        bright = picture()
        darker.append(1.1)
        assert picture() == bright and not darker  # made with the targets it started with
        assert _middle(picture()).lightness() < _middle(bright).lightness()
    finally:
        worker.close()


def test_a_half_has_as_many_pixels_as_on_the_canvas(tmp_path, monkeypatch):
    """Cut out of the scan's small preview it would have half of them, and other readings."""
    from negpy.services.rendering.preview_manager import PreviewManager

    path = tmp_path / "scan.tif"
    tifffile.imwrite(path, np.full((300, 600, 3), 20000, np.uint16), photometric="rgb")
    monkeypatch.setattr(target_samples.APP_CONFIG, "preview_render_size", 300)
    info = {"path": str(path), "name": "scan.tif", "hash": "scan#2", "half": 2, "split_x": 0.5, "split_axis": "x"}
    frame = SampleFrame("", info, WorkspaceConfig(), QImage())
    source = target_samples._SampleWorker([frame], _setup(False))._source(frame)
    canvas = PreviewManager().load_linear_preview(str(path), "Adobe RGB", half_slice=(2, 0.5, None, 0.0, "x"))[0]
    assert source.pixels.shape == canvas.shape == (300, 300, 3)


def test_a_half_that_is_loaded_already_is_not_read_again(tmp_path):
    path = tmp_path / "scan.tif"
    tifffile.imwrite(path, np.full((300, 600, 3), 20000, np.uint16), photometric="rgb")
    info = {"path": str(path), "name": "scan.tif", "hash": "scan#2", "half": 2, "split_x": 0.5, "split_axis": "x"}
    setup, config = _setup(False), WorkspaceConfig()
    setup.live_preview_service.load_linear_preview(
        str(path),
        "Adobe RGB",
        use_camera_wb=not effective_linear_raw(config.process),
        file_hash="scan#2",
        demosaic=config.process.demosaic_preview,
        half_slice=(2, 0.5, None, 0.0, "x"),
    )
    frame = SampleFrame("", info, config, QImage())
    with patch("negpy.desktop.workers.render._decode_asset_preview_with_meta", side_effect=AssertionError("read again")):
        assert target_samples._SampleWorker([frame], setup)._source(frame).pixels.shape == (300, 300, 3)


@pytest.mark.parametrize("cleaned", (False, True))
@pytest.mark.parametrize("input_icc", (False, True))
def test_a_print_is_made_from_all_that_the_canvas_uses(frames, monkeypatch, cleaned, input_icc):
    from negpy.desktop.workers import render
    from negpy.features.process.capture_color import wb_only_cam_xyz

    cam_xyz = np.arange(9.0).reshape(3, 3) + np.eye(3)
    meta = {
        "cam_xyz": cam_xyz,
        "camera_wb": (2.0, 1.0, 1.5),
        "ir_preview": "infrared",
        "detect_preview": "dust",
        "orientation": 6,
        "ice_status": "cleaned" if cleaned else None,
    }
    monkeypatch.setattr(render, "_decode_asset_preview_with_meta", lambda *_, **__: ("pixels", meta))
    monkeypatch.setattr(render, "gain_slices_for_asset", lambda info: f"slices of {info['name']}")
    worker = target_samples._SampleWorker(frames, _setup(False)._replace(icc_input=input_icc))
    worker._processor = MagicMock()
    source = worker._source(frames[0])
    asked = worker._processor.proof_source.call_args.kwargs
    assert asked["ir_buffer"] == (None if cleaned else "infrared")  # a cleaned scan's marks are gone already
    assert (asked["detect_buffer"], asked["gain_slices"], asked["source_orientation"]) == ("dust", "slices of 0.tif", 6)
    assert source.extra["camera_wb"] == (2.0, 1.0, 1.5)
    np.testing.assert_array_equal(source.extra["cam_xyz"], wb_only_cam_xyz(cam_xyz) if input_icc else cam_xyz)


def test_new_colors_and_the_end_free_the_gpu_memory(frames, monkeypatch):
    worker, readers = _bare_worker(frames), []
    worker._processor = printer = MagicMock()
    monkeypatch.setattr(target_samples, "get_display_lut", lambda *display: display)
    monkeypatch.setattr(target_samples, "DisplayReader", lambda *_: readers.append(MagicMock()) or readers[-1])
    assert worker._reader_for(DISPLAY) is worker._reader_for(DISPLAY) is readers[0]
    assert worker._reader_for(("P3", None, None)) is readers[1]
    assert readers[0].close.called and not readers[1].close.called
    worker.close()
    assert readers[1].close.called and printer.destroy_all.called


def test_a_picture_that_was_taken_lets_the_next_one_come(qapp, frames):
    """The window can be busy while the worker has nothing left that it may print."""
    samples, kicks = TargetSamples(frames, _setup(False)), []
    samples._kick.connect(lambda: kicks.append(1))
    with patch.object(samples._worker, "take", return_value=(1, [])):
        samples._on_ready(0)
    assert kicks == [1]
    samples.stop()


def test_a_print_has_the_size_of_the_canvas(monkeypatch):
    """The meters read it, so with another size the grade would differ."""
    assert target_samples._print_px() == PREVIEW_SIZE_DEFAULT
    monkeypatch.setattr(target_samples.APP_CONFIG, "preview_render_size", 1024)
    assert target_samples._print_px() == 1024


def test_a_target_a_frame_does_not_use_leaves_its_print_pixel_for_pixel(qapp, samples):
    """Shadow Hold lifts only a contrasty frame, and "No change" is said of the other."""
    _negative(samples.frames[0].info["path"], 0.002, 0.8)
    shown = _Shown(qapp, samples)
    before = shown.after()
    apply_targets(dict(DEFAULT_TARGETS, shadow_hold_strength=1.0))
    assert [new == old for new, old in zip(shown.after(), before)] == [False, True]


def test_without_auto_the_targets_do_not_matter(qapp, samples):
    shown = _Shown(qapp, samples)
    before = shown.after(auto=False)
    apply_targets(dict(DEFAULT_TARGETS, anchor_target_density=1.1, auto_grade_target=1.2))
    assert shown.after(auto=False) == before


def test_a_new_monitor_profile_prints_in_its_colors(qapp, samples):
    from negpy.infrastructure.display.color_spaces import ColorSpaceRegistry

    shown = _Shown(qapp, samples)
    before = shown.after()
    with open(ColorSpaceRegistry.get_icc_path("ProPhoto RGB"), "rb") as profile:
        other = ("Adobe RGB", profile.read(), None)
    assert all(new != old for new, old in zip(shown.after(display=other), before))
    assert shown.after() == before


def test_a_gpu_that_gives_up_leaves_the_prints_to_the_cpu(qapp, frames, monkeypatch):
    if not GPUDevice.get().is_available:
        pytest.skip("no GPU")
    from negpy.services.rendering.display_reader import DisplayReader

    def lost(self, *args):
        raise RuntimeError("device lost")

    made = TargetSamples(frames, _setup(True))
    try:
        shown = _Shown(qapp, made)
        shown.after()
        monkeypatch.setattr(DisplayReader, "start", lost)
        apply_targets(dict(DEFAULT_TARGETS, anchor_target_density=1.1))
        darker = shown.after()
        apply_targets(dict(DEFAULT_TARGETS))
        assert all(_middle(new).lightness() > _middle(old).lightness() for new, old in zip(shown.after(), darker))
    finally:
        made.stop(wait=True)


def _bare_worker(frames):
    """A worker that runs on this thread, with each frame read."""
    worker = target_samples._SampleWorker(frames, _setup(False))
    worker._sources = {i: MagicMock() for i in range(len(frames))}
    worker._unread = []
    return worker


def _stand_in(worker, then):
    """Prints that take no time and are taken right away; *then* runs after each. Returns (frame, request) of each."""
    order = []

    def print_one(i, asked):
        worker._printed_for[i] = asked.request
        order.append((i, asked.request))
        then(order)

    worker._print = print_one
    return order


def test_a_drag_moves_every_photo_and_skips_old_requests(frames):
    """A change after each print: no photo may wait for the drag to end."""
    worker = _bare_worker(frames * 2)
    order = _stand_in(worker, lambda order: len(order) < 12 and worker.want(True, DISPLAY))
    worker.want(True, DISPLAY)
    worker.run()
    assert [i for i, _ in order[:12]] == [0, 1, 2, 3] * 3
    assert [request for _, request in order[:12]] == list(range(1, 13))
    assert {i for i, request in order if request == 12} == {0, 1, 2, 3}


def test_a_busy_window_gets_no_queue_of_prints(qapp, frames):
    """A frame prints again only once the window took its last print."""
    worker = _bare_worker(frames)
    ready = []
    worker.ready.connect(ready.append)
    order = []

    def print_one(i, asked):
        worker._printed_for[i] = asked.request
        worker._under_way.add(i)
        order.append((i, asked.request))
        worker._deliver(i, asked.request, [])

    worker._print = print_one
    for _ in range(3):
        worker.want(True, DISPLAY)
        worker.run()
    assert order == [(0, 1), (1, 1)] and ready == [0, 1]
    assert worker.take(1) == (1, [])
    worker.run()
    assert order[2:] == [(1, 3)]


def test_each_frame_prints_with_its_own_readings(frames):
    """The engine keeps one frame's readings, and another frame's would make it measure again at every step."""
    worker = _bare_worker(frames)
    printer = worker._processor = MagicMock()
    printer.run_pipeline.return_value = (np.zeros((4, 6, 3), np.float32), {})
    printer.held_readings.side_effect = ["bright", "dark", "bright 2", "dark 2"]
    order = target_samples._Order(1, True, DISPLAY)
    for i in (0, 1, 0, 1):
        worker._print(i, order)
    assert [call.args[0] for call in printer.hold_readings.call_args_list] == ["bright", "dark"]


def test_the_frames_without_a_picture_are_read_first(frames):
    empty = frames[1]._replace(stand_in=QImage())
    worker = target_samples._SampleWorker([frames[0], empty, frames[0], empty], _setup(False))
    read = []
    worker._read = read.append
    worker.run()
    assert read == [1, 3, 0, 2]


def test_an_added_frame_is_read_next_and_printed_for_the_last_request(frames):
    worker = _bare_worker(frames)
    order = _stand_in(worker, lambda order: None)
    read = []

    def read_one(i):
        read.append(i)
        worker._sources[i] = MagicMock()

    worker._read = read_one
    worker._unread = [1]
    del worker._sources[1]
    request = [worker.want(True, DISPLAY) for _ in range(3)][-1]
    worker.add(7, frames[0])
    worker.run()
    assert read == [7, 1]
    assert order == [(0, request), (7, request), (1, request)]


def test_a_dropped_frame_prints_no_more_and_leaves_nothing_behind(qapp, frames):
    worker = _bare_worker(frames)
    printer = worker._processor = MagicMock()
    printer.run_pipeline.return_value = (np.zeros((4, 6, 3), np.float32), {})
    ready = []
    worker.ready.connect(ready.append)
    worker.want(True, DISPLAY)
    worker.run()
    assert ready == [0, 1]
    worker.drop(0)  # its print has not been taken yet
    assert worker.take(0) is None and worker.take(1) is not None
    worker.want(True, DISPLAY)
    worker.run()
    assert ready == [0, 1, 1]
    for kept in (worker._sources, worker._readings, worker._printed_for, worker._done, worker._under_way):
        assert 0 not in kept and 1 in kept


def test_a_resting_frame_waits_with_what_was_read(frames):
    worker = _bare_worker(frames)
    order = _stand_in(worker, lambda order: None)
    source = worker._sources[0]
    worker.want(True, DISPLAY)
    worker.run()
    worker.rest(0, True)
    last = worker.want(True, DISPLAY)
    worker.run()
    assert order == [(0, 1), (1, 1), (1, last)] and worker._sources[0] is source
    worker.rest(0, False)
    worker.run()
    assert order[3:] == [(0, last)]


def test_a_frame_that_rests_before_its_read_is_read_when_it_wakes(frames):
    worker = _bare_worker(frames)
    worker._unread, worker._sources, read = [0, 1], {}, []
    worker._read = read.append
    worker.rest(0, True)
    worker.run()
    assert read == [1]
    worker.rest(0, False)
    worker.run()
    assert read == [1, 0]
    worker.rest(0, True)
    worker.drop(0)
    worker.run()
    assert not worker._resting


def test_the_last_frame_before_its_read_can_go(frames):
    worker = _bare_worker(frames)
    worker._unread, worker._sources = [0, 1], {}
    worker._read = lambda i: pytest.fail(f"read {i}")
    for i in (0, 1):
        worker.drop(i)
    worker.run()
    assert not worker._unread


def test_a_frame_added_to_a_running_page_prints_like_one_that_was_there(qapp, samples, frames):
    shown = _Shown(qapp, samples)
    first, second = shown.after()
    i = samples.add(frames[0]._replace(name=""))
    _wait(qapp, lambda: i in shown)
    assert i == 2 and shown[i][1][0] == first and shown[i][0] == shown[1][0]
    samples.drop(0)
    apply_targets(dict(DEFAULT_TARGETS, anchor_target_density=1.1))
    old, request = shown[0], samples.request(True, DISPLAY)
    _wait(qapp, lambda: shown[1][0] == shown[i][0] == request)
    assert shown[0] is old
    assert _middle(shown[i][1][0]).lightness() < _middle(first).lightness()
    samples.rest(i)
    samples.wake(i)
    apply_targets(DEFAULT_TARGETS)
    samples.rest(i)
    request = samples.request(True, DISPLAY)
    _wait(qapp, lambda: shown[1][0] == request)
    assert shown[i][0] < request
    samples.wake(i)
    _wait(qapp, lambda: shown[i][0] == request)
    assert shown[i][1][0] == first


def test_a_stop_ends_a_run_before_the_next_print(frames):
    worker = _bare_worker(frames)
    order = _stand_in(worker, lambda order: worker.stop())
    worker.want(True, DISPLAY)
    worker.run()
    assert [i for i, _ in order] == [0]


def test_a_frame_that_cannot_be_read_is_reported_and_the_rest_print(qapp, samples, frames):
    frames[0].info["path"] = "/nowhere.tif"
    failed, shown = [], []
    samples.failed.connect(failed.append)
    samples.printed.connect(lambda i, request, levels: shown.append(i))
    samples.request(True, DISPLAY)
    _wait(qapp, lambda: failed and shown)
    assert (failed, shown) == ([0], [1])


def test_quitting_waits_for_the_thread(qapp, samples):
    samples.request(True, DISPLAY)
    assert samples in target_samples._RUNNING
    target_samples.end_all_samples()
    assert not samples._thread.isRunning()
    assert samples not in target_samples._RUNNING
