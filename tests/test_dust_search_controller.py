"""Find Dust: one search per frame, off the render thread, and a new render when it ends."""

import gc
from dataclasses import replace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from negpy.desktop.controller import AppController
from negpy.desktop.session import AppState, DesktopSessionManager
from negpy.features.retouch.models import RetouchConfig
from negpy.services.assets import dust_model


@pytest.fixture
def controller(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(dust_model.APP_CONFIG, "cache_dir", str(tmp_path))
    session = MagicMock(spec=DesktopSessionManager)
    session.state = AppState()
    session.repo = MagicMock()
    with patch("negpy.desktop.controller.RenderWorker"), patch("negpy.desktop.controller.PreviewManager"):
        c = AppController(session)
    # The worker never runs: a test stands in for its signals.
    c.dust_search_requested.disconnect(c.dust_search_worker.run)
    c.dust_search_thread = MagicMock()
    c.dust_search_thread.isRunning.return_value = True
    c.state.preview_raw = np.empty((8, 8, 3), dtype=np.float32)
    c.state.config = replace(c.state.config, retouch=RetouchConfig(dust_remove=True, dust_detector="ai"))
    _open(c, "a")
    c.sent = []
    c.dust_search_requested.connect(c.sent.append)
    c.renders = []
    c.render_requested.connect(c.renders.append)
    yield c
    for name in ("render", "export", "thumb", "norm", "discovery", "preview_load", "prefetch_load", "scan"):
        thread = getattr(c, f"{name}_thread")
        if thread.isRunning():
            thread.quit()
            thread.wait()
    del c
    gc.collect()


def _open(c, file_hash: str) -> None:
    c.state.current_file_hash = file_hash
    c.state.current_file_path = f"/scans/{file_hash}.tif"


def _finish(c, task) -> None:
    dust_model.store_map(task.key, (np.zeros((4, 4), np.uint8),) * 2)
    c._on_dust_search_finished(task)


def test_a_render_starts_no_search(controller):
    controller.request_render()

    assert controller.sent == [] and controller.dust_search_percent() is None


def test_find_dust_searches_the_open_frame_once(controller):
    controller.find_dust()
    controller.find_dust()

    (task,) = controller.sent
    assert task.file_path == "/scans/a.tif"
    assert controller.dust_search_percent() == 0
    controller._on_dust_search_progress(task, 60)
    assert controller.dust_search_percent() == 60


def test_the_open_frame_renders_again_when_its_search_ends(controller):
    controller.find_dust()
    before = controller._render_memo_key()

    _finish(controller, controller.sent[0])

    assert controller.dust_search_percent() is None and controller.dust_searched()
    assert len(controller.renders) == 1
    assert controller._render_memo_key() != before, "pixels from before the search are not painted back"


def test_a_search_goes_on_when_another_frame_opens(controller):
    controller.find_dust()
    _open(controller, "b")
    assert controller.dust_search_percent() is None

    _finish(controller, controller.sent[0])

    assert controller.renders == [], "the open frame is another one"
    _open(controller, "a")
    assert controller.dust_searched()


def test_cancel_stops_the_search_and_a_late_signal_changes_nothing(controller):
    controller.find_dust()
    first = controller.sent[0]
    controller.cancel_find_dust()
    assert first.stop.is_set() and controller.dust_search_percent() is None

    controller.find_dust()
    controller._on_dust_search_progress(first, 90)

    assert len(controller.sent) == 2
    assert controller.dust_search_percent() == 0


def test_a_failed_search_can_start_again(controller):
    controller.set_status = MagicMock()
    controller.find_dust()

    controller._on_dust_search_failed(controller.sent[0], "no memory")

    assert "no memory" in controller.set_status.call_args.args[0]
    assert controller.dust_search_percent() is None


def test_the_standard_detector_leaves_the_render_identity_alone(controller):
    controller.state.config = replace(controller.state.config, retouch=RetouchConfig(dust_remove=True))
    before = controller._render_memo_key()

    dust_model.store_map(controller._dust_key(), (np.zeros((4, 4), np.uint8),) * 2)

    assert controller._render_memo_key() == before


@pytest.mark.parametrize("end", ["_on_export_finished", "_on_export_batch_cancelled"])
def test_an_export_that_searched_the_open_frame_renders_it_again(controller, end):
    getattr(controller, end)()
    assert controller.renders == [], "the export found nothing new"

    dust_model.store_map(controller._dust_key(), (np.zeros((4, 4), np.uint8),) * 2)
    getattr(controller, end)()
    assert len(controller.renders) == 1

    controller._is_rendering = False
    controller.state.last_metrics["ai_dust_marks"] = 0
    getattr(controller, end)()
    assert len(controller.renders) == 1, "the frame already shows its search"
