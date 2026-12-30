"""Once an HQ photo is up, one unseen drag frame does the work its first drag would wait for."""

from dataclasses import fields, replace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from negpy.desktop.controller import AppController
from negpy.desktop.session import AppState, DesktopSessionManager
from negpy.desktop.workers.render import RenderTask, RenderWorker
from negpy.domain.models import WorkspaceConfig
from negpy.features.process.models import ProcessMode
from negpy.infrastructure.gpu.device import GPUDevice
from negpy.infrastructure.gpu.resources import GPUTexture
from negpy.services.rendering import base_read, gpu_engine
from negpy.services.rendering.image_processor import ImageProcessor

_CONFIG = replace(WorkspaceConfig(), process=replace(WorkspaceConfig().process, process_mode=ProcessMode.C41))


def _with(part: str, **values) -> WorkspaceConfig:
    return replace(_CONFIG, **{part: replace(getattr(_CONFIG, part), **values)})


@pytest.fixture
def controller():
    session = MagicMock(spec=DesktopSessionManager)
    session.state, session.repo = AppState(), MagicMock()
    with patch("negpy.desktop.controller.RenderWorker"), patch("negpy.desktop.controller.PreviewManager"):
        ctl = AppController(session)
    st = ctl.state
    st.config, st.current_file_hash, st.original_res = _CONFIG, "photo", (60, 40)
    st.gpu_enabled, st.gpu_viewport_failed = True, False
    st.preview_raw, st.preview_proxy = np.zeros((40, 60, 3), np.float32), np.zeros((20, 30, 3), np.float32)
    st.preview_ir, st.preview_ir_proxy = np.ones((40, 60), np.float32), np.ones((20, 30), np.float32)
    st.preview_detect, st.preview_detect_proxy = np.ones((40, 60), np.float32), np.ones((20, 30), np.float32)
    st.last_metrics["base_positive"] = MagicMock(spec=GPUTexture, pooled=False)  # a drag must not print into it
    ctl.sent = []
    ctl.render_requested.connect(ctl.sent.append)
    yield ctl
    for name in ("render", "export", "thumb", "norm", "discovery", "preview_load", "prefetch_load", "scan"):
        thread = getattr(ctl, f"{name}_thread")
        if thread is not None and thread.isRunning():
            thread.quit()
            thread.wait()


def _photo_is_up(controller) -> list[RenderTask]:
    """The sharp picture landed, and nothing else runs. Returns what goes to the render thread now."""
    controller._is_rendering = False
    controller.sent.clear()
    controller._prepare_neighbor_prefetch(controller._prefetch_gen)
    return controller.sent


def test_the_rehearsal_is_the_frame_a_drag_sends(controller):
    controller.request_render()
    (rehearsal,) = list(_photo_is_up(controller))
    assert not controller._is_rendering, "a real render does not queue behind it here"
    controller.sent.clear()
    controller.request_render(readback_metrics=False)
    (drag,) = controller.sent
    assert rehearsal.rehearsal and not drag.rehearsal
    different = [
        f.name
        for f in fields(RenderTask)
        if (a := getattr(rehearsal, f.name)) is not (b := getattr(drag, f.name)) and (isinstance(a, np.ndarray) or a != b)
    ]
    assert different == ["rehearsal"]
    assert drag.buffer is controller.state.preview_proxy
    assert drag.displayed_output is controller.state.last_metrics["base_positive"]


def test_a_photo_is_rehearsed_once_with_the_edit_as_it_stands(controller):
    controller.request_render()
    controller.state.config = _with("exposure", density=0.7)  # the first render stores its levels in the edit
    (rehearsal,) = list(_photo_is_up(controller))
    assert rehearsal.config is controller.state.config
    assert _photo_is_up(controller) == []


def test_a_drag_that_came_first_needs_no_rehearsal(controller):
    controller.request_render()
    controller.request_render(readback_metrics=False)
    assert _photo_is_up(controller) == []


def test_another_photo_is_not_rehearsed_with_this_one(controller):
    controller.request_render()
    controller.state.preview_proxy = np.zeros((20, 30, 3), np.float32)
    assert _photo_is_up(controller) == []


_STROKE = ([[0.5, 0.5]], 4.0, 0.0, 0.0)


@pytest.mark.parametrize(
    ("state", "config"),
    [
        pytest.param({"preview_proxy": None}, _CONFIG, id="a drag prints the same buffer"),
        pytest.param({"gpu_enabled": False}, _CONFIG, id="CPU rendering"),
        pytest.param({"gpu_viewport_failed": True}, _CONFIG, id="the canvas is not on the GPU"),
        pytest.param({"compare_mode": True}, _CONFIG, id="comparison"),
        pytest.param({"compare_hold": True}, _CONFIG, id="held comparison"),
        pytest.param({"flat_peek": True}, _CONFIG, id="Flat Scan shows another render"),
        pytest.param({}, _with("retouch", dust_remove=True), id="Dust Removal"),
        pytest.param({}, _with("retouch", ir_dust_remove=True), id="IR Removal"),
        pytest.param({}, _with("retouch", manual_heal_strokes=[_STROKE]), id="heals"),
        pytest.param({}, _with("retouch", clone_strokes=[(*_STROKE, 0.1)]), id="clones"),
    ],
)
def test_no_rehearsal_where_it_does_not_pay(controller, state, config):
    for name, value in state.items():
        setattr(controller.state, name, value)
    controller.state.config = config
    controller.request_render()
    assert _photo_is_up(controller) == []


def _run(worker: RenderWorker, **task) -> list:
    said: list = []
    worker.finished.connect(lambda *_: said.append("finished"))
    worker.metrics_updated.connect(lambda *_: said.append("metrics"))
    worker.error.connect(said.append)
    worker.process(RenderTask(buffer=np.zeros((4, 4, 3), np.float32), config=_CONFIG, source_hash="photo", preview_size=4.0, **task))
    return said


def test_nobody_hears_of_a_rehearsal():
    worker = RenderWorker()
    worker._processor = MagicMock()
    worker._processor.run_pipeline.return_value = (np.zeros((4, 4, 3), np.float32), {})
    assert _run(worker, rehearsal=True) == []
    worker._processor.run_pipeline.side_effect = RuntimeError("lost")
    assert _run(worker, rehearsal=True) == []
    assert _run(worker)[-1] == "lost"


@pytest.mark.skipif(not GPUDevice.get().is_available, reason="GPU not available")
def test_the_first_drag_after_a_rehearsal_measures_nothing_and_looks_the_same(monkeypatch):
    y, x = np.mgrid[0:220, 0:330].astype(np.float32)
    photo = np.stack([0.2 + 0.3 * x / 330, 0.15 + 0.3 * y / 220, 0.1 + 0.1 * np.sin(x / 9) * np.cos(y / 7) ** 2], -1).astype(np.float32)
    proxy = photo[::2, ::2].copy()
    warmer = _with("exposure", wb_cyan=0.2)
    measured: list[str] = []
    for module, name in ((base_read, "measure_base_log"), (gpu_engine, "prefilter_log_grid")):
        real = getattr(module, name)
        monkeypatch.setattr(module, name, lambda *a, _real=real, _name=name, **k: measured.append(_name) or _real(*a, **k))

    def session(rehearse: bool) -> tuple[list, list[str]]:
        base_read.clear()
        processor = ImageProcessor()
        try:
            drag = {"render_size_ref": 165.0, "interactive_scopes": frozenset({"vectorscope"})}
            sharp, _ = processor.run_pipeline(photo, _CONFIG, "photo", render_size_ref=330.0)
            shown = sharp.readback().copy()
            if rehearse:
                processor.run_pipeline(proxy, _CONFIG, "photo", displayed_output=sharp, **drag)
                np.testing.assert_array_equal(sharp.readback(), shown, "the photo on the canvas changed")
            measured.clear()
            moved, metrics = processor.run_pipeline(proxy, warmer, "photo", displayed_output=sharp, **drag)
            during = list(measured)
            settled, _ = processor.run_pipeline(photo, warmer, "photo", render_size_ref=330.0)
            return [moved.readback().copy(), metrics["vectorscope"].copy(), settled.readback().copy()], during
        finally:
            processor.destroy_all()

    plain, cold = session(rehearse=False)
    rehearsed, warm = session(rehearse=True)
    assert cold == ["prefilter_log_grid"], "the film base is read once for both sizes"
    assert warm == []
    for a, b in zip(plain, rehearsed):
        np.testing.assert_array_equal(a, b)
