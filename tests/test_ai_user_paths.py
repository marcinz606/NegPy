"""The AI answer through the paths a user actually walks.

The controller's own tests drive the answer's state directly. These drive the
real session, the real repository and the real edit paths, so the behavior
shown is what the user gets: open a frame, turn on the recognition, make an
edit, and look at the panel.
"""

import gc
from dataclasses import replace
from unittest.mock import MagicMock, patch

from negpy.desktop.controller import AppController
from negpy.desktop.session import DesktopSessionManager, ToolMode
from negpy.infrastructure.storage.repository import StorageRepository
import numpy as np

from negpy.services.ai.analysis import FrameAnalysis
from negpy.services.ai.subject import DetectedObject
from negpy.services.assets import rolls


def _controller(tmp_path) -> AppController:
    """A controller on a real repository, with one frame in a real roll."""
    repo = StorageRepository(str(tmp_path / "edits.db"), str(tmp_path / "settings.db"))
    repo.initialize()
    session = DesktopSessionManager(repo)
    roll = rolls.create_virtual_roll(repo, "Roll", ["/r/h1.tif", "/r/h2.tif"])
    session.state.active_roll_id = roll
    session.state.uploaded_files = [
        {"name": "h1.tif", "path": "/r/h1.tif", "hash": "h1"},
        {"name": "h2.tif", "path": "/r/h2.tif", "hash": "h2"},
    ]
    session.state.current_file_hash = "h1"
    session.asset_model = MagicMock()
    with (
        patch("negpy.desktop.controller.RenderWorker") as render_worker,
        patch("negpy.desktop.controller.PreviewManager") as preview_manager,
    ):
        render_worker.return_value = MagicMock()
        preview_manager.return_value = MagicMock()
        preview_manager.return_value.load_linear_preview.return_value = (None, (0, 0), {})
        return AppController(session)


def _stop(controller: AppController) -> None:
    controller.roll_ai_worker.cancel()
    controller.ai_worker.cancel()
    for name in ("render", "export", "thumb", "norm", "discovery", "preview_load", "prefetch_load", "scan", "ai", "roll_ai"):
        thread = getattr(controller, f"{name}_thread", None)
        if thread is not None and thread.isRunning():
            thread.quit()
            thread.wait()
    del controller
    gc.collect()


def _answered(controller: AppController) -> FrameAnalysis:
    """The frame on the canvas with an answer, as the roll-wide run leaves it."""
    answer = FrameAnalysis(
        objects=[
            DetectedObject(
                class_name="person",
                confidence=0.9,
                bounds=(10, 10, 40, 60),
                outer=np.zeros((4, 2)),
                holes=[],
                coverage=0.2,
                frame_size=(100, 100),
            )
        ],
        subject=[
            DetectedObject(
                class_name="person",
                confidence=0.9,
                bounds=(10, 10, 40, 60),
                outer=np.zeros((4, 2)),
                holes=[],
                coverage=0.2,
                frame_size=(100, 100),
            )
        ],
    )
    controller.set_frame_ai_recognition(True)
    controller.state.ai_analyses["h1"] = (controller._ai_picture_identity(controller.state.config), answer)
    controller.state.ai_analysis = answer
    controller._ai_analysis_shape = controller._ai_picture_shape(controller.state.config)
    return answer


def test_the_recognition_survives_a_metering_switch(tmp_path) -> None:
    """The user turns on the recognition and then picks a metering region.

    The recognition is about what is in the picture. Picking a region says
    where to measure it, so the answer the panel shows stays.
    """
    controller = _controller(tmp_path)
    try:
        answer = _answered(controller)
        controller.set_roll_default("process", persist=True, readback_metrics=True, ai_metering_region=True)
        controller._on_render_finished(None, {})

        assert controller.state.ai_analysis is answer, "the metering switch took the answer with it"
    finally:
        _stop(controller)


def test_the_recognition_survives_a_tonal_change(tmp_path) -> None:
    """The user turns on the recognition and then moves the print density.

    A tonal change moves no pixel, so the subject and the faces are where the
    analysis found them.
    """
    controller = _controller(tmp_path)
    try:
        answer = _answered(controller)
        controller.apply_config(
            replace(controller.state.config, exposure=replace(controller.state.config.exposure, density=1.2)), persist=True
        )
        controller._on_render_finished(None, {})

        assert controller.state.ai_analysis is answer, "the tonal change took the answer with it"
    finally:
        _stop(controller)


def test_the_recognition_survives_a_drawn_region(tmp_path) -> None:
    """The user turns on the recognition and then draws a region.

    The region says where to measure, so the answer stays.
    """
    controller = _controller(tmp_path)
    try:
        answer = _answered(controller)
        controller.set_active_tool(ToolMode.ANALYSIS_DRAW)
        controller.handle_analysis_rect_changed(0.1, 0.1, 0.8, 0.8, persist=True)
        controller._on_render_finished(None, {})

        assert controller.state.ai_analysis is answer, "the drawn region took the answer with it"
    finally:
        _stop(controller)


def test_the_recognition_comes_back_after_a_round_trip(tmp_path) -> None:
    """The user switches to black and white and back.

    The picture the recognition read is the picture it comes back to, so the
    answer is there again.
    """
    from negpy.features.process.models import ProcessMode

    controller = _controller(tmp_path)
    try:
        answer = _answered(controller)
        controller.set_process_mode(str(ProcessMode.BW))
        controller._on_render_finished(None, {})
        controller.set_process_mode(str(ProcessMode.C41))
        controller._on_render_finished(None, {})

        assert controller.state.ai_analysis is answer, "the answer did not come back"
    finally:
        _stop(controller)


def test_the_panel_keeps_showing_the_recognition(tmp_path) -> None:
    """The panel is what the user reads.

    The switch stays on and the answer stays on screen, so the panel shows
    what it found.
    """
    from negpy.desktop.view.sidebar.ai import AiSidebar

    controller = _controller(tmp_path)
    try:
        sidebar = AiSidebar(controller)
        _answered(controller)
        controller.set_roll_default("process", persist=True, readback_metrics=True, ai_metering_region=True)
        controller._on_render_finished(None, {})
        sidebar.sync_ui()

        assert sidebar.recognize_action.isChecked(), "the switch went off on its own"
        assert sidebar.subject_label.text(), "the panel shows no subject although the answer is there"
    finally:
        _stop(controller)
