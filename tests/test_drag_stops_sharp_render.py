"""A drag that starts, or a proof that opens, while the sharp HQ picture renders does not wait for that picture."""

import re
from dataclasses import replace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from negpy.desktop.controller import AppController
from negpy.desktop.session import AppState, DesktopSessionManager, ToolMode
from negpy.desktop.workers.render import ProofTask, RenderTask, RenderWorker
from negpy.domain.models import WorkspaceConfig
from negpy.features.exposure.normalization import LogNegativeBounds
from negpy.features.geometry.logic import autocrop_detection_key
from negpy.features.process.models import ProcessMode
from negpy.infrastructure.gpu.device import GPUDevice
from negpy.services.rendering.gpu_engine import GPUEngine, RenderStopped
from negpy.services.rendering.image_processor import ImageProcessor, MeterBox

_CONFIG = replace(WorkspaceConfig(), process=replace(WorkspaceConfig().process, process_mode=ProcessMode.C41))
_MEASURED = replace(_CONFIG, process=replace(_CONFIG.process, local_floors=(-1.4, -1.6, -1.9), local_ceils=(-0.4, -0.5, -0.8)))
_gpu = pytest.mark.skipif(not GPUDevice.get().is_available, reason="GPU not available")


def _photo() -> np.ndarray:
    y, x = np.mgrid[0:1100, 0:1300].astype(np.float32)
    return np.stack([0.2 + 0.3 * x / 1300, 0.15 + 0.3 * y / 1100, 0.1 + 0.1 * np.sin(x / 40) * np.cos(y / 30) ** 2], -1).astype(np.float32)


@pytest.fixture
def engine():
    engine = GPUEngine()
    yield engine
    engine.destroy_all()


def _tiled(engine: GPUEngine, config: WorkspaceConfig, **stop) -> np.ndarray:
    """As the HQ preview renders it: small tiles, and the picture stays on the GPU."""
    return engine._process_tiled(_photo(), config, 1.0, memory_bounded=True, to_texture=True, **stop)[0].read_rgb()


@_gpu
def test_a_render_after_a_stopped_one_is_a_fresh_render(engine):
    fresh = GPUEngine()
    darker = replace(_CONFIG, exposure=replace(_CONFIG.exposure, density=1.4))
    want = _tiled(fresh, darker)
    fresh.destroy_all()
    # The questions, and the passes over the photo: the reference, then the tiles.
    order, one_pass = [], engine.process_to_texture
    with patch.object(engine, "process_to_texture", lambda *a, **k: (order.append("P"), one_pass(*a, **k))[1]):
        np.testing.assert_array_equal(_tiled(engine, darker, stop=lambda: order.append("?")), want)
    assert re.fullmatch(r"\?P\?{3,}P(\?P)+\?", "".join(order)), "it asks before each pass, at the meters between them, and at the end"
    asks = order.count("?")
    for place in (1, 2, 4, asks - 2, asks):
        answers = iter([False] * (place - 1) + [True])
        with pytest.raises(RenderStopped):
            _tiled(engine, _CONFIG, stop=lambda: next(answers, False))
        np.testing.assert_array_equal(_tiled(engine, darker), want)


@_gpu
def test_a_stopped_render_is_not_printed_again_on_the_cpu():
    processor = ImageProcessor()
    try:
        with patch.object(processor.engine_gpu, "requires_tiling", return_value=True), patch.object(processor, "engine_cpu") as cpu:
            with pytest.raises(RenderStopped):
                processor.run_pipeline(_photo(), _CONFIG, "photo", render_size_ref=1300.0, stop=lambda: True)
        cpu.process.assert_not_called()
    finally:
        processor.destroy_all()


def test_the_worker_stops_only_the_unwanted_render():
    worker = RenderWorker()
    worker._processor = MagicMock()
    frame = np.zeros((4, 4, 3), np.float32)

    def run_pipeline(*_args, stop, **_kwargs):
        worker.unwanted = 7  # while it runs
        if stop():
            raise RenderStopped
        return frame, {}

    worker._processor.run_pipeline.side_effect = run_pipeline
    said = []
    worker.finished.connect(lambda *_: said.append("finished"))
    worker.stopped.connect(lambda task: said.append(f"stopped {task.number}"))
    worker.error.connect(said.append)
    for number in (7, 8):
        worker.process(RenderTask(buffer=frame, config=_CONFIG, source_hash="photo", preview_size=4.0, number=number))
    assert said == ["stopped 7", "finished"]


@pytest.fixture
def controller():
    session = MagicMock(spec=DesktopSessionManager)
    session.state, session.repo = AppState(), MagicMock()
    with patch("negpy.desktop.controller.RenderWorker") as worker, patch("negpy.desktop.controller.PreviewManager"):
        worker.return_value = MagicMock(unwanted=None)
        ctl = AppController(session)
    ctl.state.preview_raw = np.zeros((40, 60, 3), np.float32)
    ctl.state.preview_proxy = np.zeros((20, 30, 3), np.float32)
    ctl.state.current_file_hash = "photo"
    ctl.state.config = _MEASURED
    ctl.state.auto_meters["photo"] = {"taken_under": ctl._readings_key("photo", _MEASURED)}
    ctl.sent = []
    ctl.render_requested.connect(ctl.sent.append)
    yield ctl
    for name in ("render", "export", "thumb", "norm", "discovery", "preview_load", "prefetch_load", "scan"):
        thread = getattr(ctl, f"{name}_thread")
        if thread is not None and thread.isRunning():
            thread.quit()
            thread.wait()


def test_a_stop_with_nothing_to_follow_leaves_the_controller_idle(controller):
    controller.render_worker.stopped.connect.assert_called_once_with(controller._on_render_stopped)
    controller.request_render()
    controller.state.current_file_hash = "another photo"
    controller._busy_toast = True
    with patch.object(AppController, "_continue_background_work") as go_on:
        controller._on_render_stopped(controller.sent[0])
    assert len(controller.sent) == 1 and not controller._is_rendering and not controller._busy_toast
    go_on.assert_called_once()


def test_a_drag_stops_the_sharp_render_and_goes_next(controller):
    controller.request_render()
    controller.request_render(readback_metrics=False)
    assert controller.render_worker.unwanted == controller.sent[0].number
    controller._on_render_stopped(controller.sent[0])
    assert [task.interactive for task in controller.sent] == [False, True]
    assert controller._is_rendering and controller._pending_render_task is None


def _lands(controller, task):
    identity = (task.source_hash, task.config)
    controller._on_render_finished(
        None, {"source_hash": task.source_hash, "memo_key": task.memo_key, "interactive": task.interactive, "render_identity": identity}
    )


@pytest.mark.parametrize("held", [None, "tilt", "rotation"])
def test_a_drag_back_to_where_it_began_brings_the_sharp_picture_back(controller, held):
    """It commits nothing, so its release renders nothing. The handles of a warp ask for the settled frame themselves."""
    began = controller.state.config
    moved = replace(began, exposure=replace(began.exposure, density=1.4))
    controller.request_render()
    controller.state.config = moved
    controller.request_render(readback_metrics=False)
    controller._on_render_stopped(controller.sent[0])
    controller.state.config = replace(moved, exposure=began.exposure)
    controller.request_render(readback_metrics=False)
    _lands(controller, controller.sent[1])
    assert [task.interactive for task in controller.sent] == [False, True, True], "the hand is still on its way back"

    controller._warping, controller.hand_geometry = held == "tilt", began.geometry if held == "rotation" else None
    _lands(controller, controller.sent[2])
    assert [task.interactive for task in controller.sent[3:]] == ([] if held else [False])
    if not held:
        assert controller.sent[3].config == began
        _lands(controller, controller.sent[3])
        assert len(controller.sent) == 4


def _reads(controller, config, **found):
    """The sharp render of *config* lands, with the bounds it measured or had."""
    controller.state.config = config
    controller.request_render()
    task = controller.sent[-1]
    metrics = {"source_hash": "photo", "memo_key": task.memo_key, "render_identity": ("photo", config), "base_positive": None, **found}
    controller._on_render_finished(None, metrics)
    controller._on_metrics_updated(metrics)


def _edit(section, **changes):
    return replace(_MEASURED, **{section: replace(getattr(_MEASURED, section), **changes)})


_CLEARED = {"local_floors": (0.0, 0.0, 0.0), "local_ceils": (0.0, 0.0, 0.0)}
_ROLL = {"use_luma_average": True, "use_color_average": True, "locked_floors": (-1.5, -1.5, -1.5), "locked_ceils": (-0.5, -0.5, -0.5)}
_REGION = (0.1, 0.1, 0.7, 0.7)


@pytest.mark.parametrize(
    ("edit", "stops"),
    [
        (_edit("exposure", density=1.3), True),
        (_edit("exposure", wb_magenta=0.1), True),
        (_edit("lab", sharpen=0.8, sharpen_auto_masking=True), True),
        (_edit("retouch", dust_remove=True), True),
        (_edit("process", white_point_offset=0.1), True),
        (_edit("process", **_CLEARED), False),
        (_edit("process", analysis_rect=_REGION), False),
        (_edit("process", lock_bounds=True, analysis_rect=_REGION), False),
        (_edit("process", **_ROLL), False),
        (_edit("exposure", auto_exposure=not _MEASURED.exposure.auto_exposure), False),
        (_edit("exposure", auto_normalize_contrast=not _MEASURED.exposure.auto_normalize_contrast), False),
        (_edit("process", lock_bounds=True, linear_raw=True), False),
        (_edit("geometry", crop_rect=(0.1, 0.1, 0.9, 0.9)), False),
        (_edit("geometry", crop_from_auto=True), False),
        (_edit("geometry", fine_rotation=2.0), False),
    ],
)
def test_only_a_render_with_the_readings_already_stored_is_stopped(controller, edit, stops):
    """The auto sliders turn their numbers into settings through these readings, also during the drag."""
    _reads(controller, _MEASURED)
    controller.state.config = edit
    controller.request_render()
    controller.request_render(readback_metrics=False)
    assert (controller.render_worker.unwanted == controller.sent[-1].number) is stops


@pytest.mark.parametrize(
    ("before", "found"),
    [
        (
            _edit("process", **_CLEARED),
            {"log_bounds_base": LogNegativeBounds(_MEASURED.process.local_floors, _MEASURED.process.local_ceils)},
        ),
        (
            _edit("process", **_CLEARED, process_mode=ProcessMode.E6),
            {"log_bounds_base": LogNegativeBounds((0.0, 0.0, 0.0), (-2.4, -2.4, -2.4))},
        ),
        (_edit("process", **_CLEARED, **_ROLL), {}),
        (_edit("process", **_CLEARED, use_luma_average=True, use_color_average=True), {}),
        (_edit("process", **_CLEARED, lock_bounds=True), {}),
        (
            _MEASURED,
            {
                "meter_resolved": MeterBox((0.1, 0.2, 0.9, 0.8), "found", autocrop_detection_key(_MEASURED.geometry)),
                "log_bounds_base": LogNegativeBounds((-1.2, -1.3, -1.4), (-0.3, -0.3, -0.4)),
            },
        ),
    ],
    ids=["negative", "slide", "roll average", "averages without a baseline", "locked before it was measured", "film in a holder"],
)
def test_what_a_render_measured_counts_for_the_next_one(controller, before, found):
    controller.session.update_config.side_effect = lambda config, **_kwargs: setattr(controller.state, "config", config)
    controller.state.auto_meters.clear()
    controller.state.config = before
    controller.request_render()
    controller.request_render(readback_metrics=False)
    assert controller.render_worker.unwanted is None, "the first print of the session"

    controller._pending_render_task, controller._is_rendering = None, False
    _reads(controller, before, **found)
    controller.request_render()
    controller.request_render(readback_metrics=False)
    assert controller.render_worker.unwanted == controller.sent[-1].number


def test_the_first_hq_render_is_not_stopped(controller):
    """The normal preview read a smaller copy of the photo."""
    controller.state.hq_preview = False
    _reads(controller, _MEASURED)
    controller.state.hq_preview = True
    controller.request_render()
    controller.request_render(readback_metrics=False)
    assert controller.render_worker.unwanted is None


@pytest.mark.parametrize("auto", [True, False])
def test_a_masking_drag_waits_for_what_auto_masking_reads(controller, auto):
    """It reads the finished print, so any edit may move it."""
    edit = _edit("lab", sharpen=0.8, sharpen_auto_masking=auto)
    controller.state.config = edit
    controller.request_render()
    controller.state.config = replace(edit, lab=replace(edit.lab, sharpen_masking=edit.lab.sharpen_masking + 0.1))
    controller.request_render(readback_metrics=False)
    assert (controller.render_worker.unwanted is None) is auto


def test_a_print_whose_readings_were_not_kept_does_not_count(controller):
    """The hand took a warp slider again before it landed."""
    region = _edit("process", lock_bounds=True, analysis_rect=_REGION)
    metrics = {"source_hash": "photo", "memo_key": "key", "render_identity": ("photo", region), "dropped": True}
    controller._on_metrics_updated(metrics)
    assert controller.state.auto_meters["photo"]["taken_under"] == controller._readings_key("photo", _MEASURED)


def test_a_warp_drag_stops_any_sharp_render(controller):
    """Its frames hold the readings they have, and its release renders the photo again."""
    controller.state.auto_meters.clear()
    controller.request_render()
    controller.begin_warp_drag()
    controller.request_render(readback_metrics=False)
    assert controller.render_worker.unwanted == controller.sent[0].number


@pytest.mark.parametrize("over", ["average peek", "zone preview"])
def test_the_sharp_picture_does_not_come_back_over_another_print(controller, over):
    controller.request_render()
    controller._on_render_stopped(controller.sent[0])
    controller._is_rendering, controller._unlanded = False, ("photo", _MEASURED)
    controller.state.average_peek, controller._zone_preview_shown = over == "average peek", over == "zone preview"
    controller._dispatch_pending_render()
    assert len(controller.sent) == 2


def test_a_drag_in_the_crop_tool_leaves_the_print_that_still_renders(controller):
    """No other print comes while the tool is open, and its crop and readings are taken from this one."""
    controller.request_render()
    controller.state.active_tool = ToolMode.CROP_MANUAL
    controller.request_render(readback_metrics=False)
    assert controller.render_worker.unwanted is None


@pytest.mark.parametrize(
    ("running", "queued"),
    [
        pytest.param({}, {}, id="a step has no soft picture to show meanwhile"),
        pytest.param({"readback_metrics": False}, {"readback_metrics": False}, id="a drag's own picture is wanted"),
        pytest.param(
            {"readback_metrics": False, "config_override": _CONFIG, "compare_capture": True},
            {"readback_metrics": False},
            id="nothing makes a baseline again",
        ),
        pytest.param({}, {"readback_metrics": False, "config_override": _CONFIG}, id="no sharp picture follows a preview"),
    ],
)
def test_other_renders_wait_their_turn(controller, running, queued):
    controller.request_render(**running)
    controller.request_render(**queued)
    assert controller.render_worker.unwanted is None
    assert len(controller.sent) == 1 and controller._pending_render_task is not None


@_gpu
def test_the_versions_of_a_proof_are_the_same_after_a_stopped_render():
    """A proof prints on the engine that the stopped render leaves behind."""
    photo, darker = _photo(), replace(_CONFIG.exposure, density=1.4)

    def versions(asks: int) -> list:
        worker, pictures, asked = RenderWorker(), [], iter(range(asks))
        worker.proof_frame.connect(lambda _request, _exposure, frame: pictures.append(frame[0]))
        try:
            with patch("negpy.services.rendering.gpu_engine.TILING_THRESHOLD_PX", 1_000_000):
                worker.unwanted = MagicMock(__eq__=lambda *_: next(asked, None) is None)
                worker.process(RenderTask(photo, _CONFIG, "photo", 1300.0, canvas_on_gpu=True))
                worker.build_proof(ProofTask(photo, _CONFIG, "photo", 400.0, (_CONFIG.exposure, darker), 0))
        finally:
            worker.destroy_all()
        return pictures

    whole = versions(10**6)
    assert len(whole) == 2 and whole[0] != whole[1]
    for asks in (0, 1, 3, 6):
        assert versions(asks) == whole
