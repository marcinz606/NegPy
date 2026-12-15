"""What the AI answer may outlive, and what may not.

An answer is read from one picture and drawn on another. The controller keeps the
answer in two places: the canvas holds the one being drawn, and the cache holds
the one each frame was read from. A picture change must take both with it, and
must not leave an answer of the old picture over the new one.

These tests name the behavior the panel depends on. A failure here is a real
defect, not a missing feature: the user sees an answer that belongs to another
picture, or no answer at all where one is due.
"""

import gc
import sys
from dataclasses import replace
from unittest.mock import MagicMock, patch

from PyQt6.QtWidgets import QApplication

from negpy.desktop.controller import AppController
from negpy.desktop.session import AppState, DesktopSessionManager

if not QApplication.instance():
    _app = QApplication(sys.argv)


def _controller() -> AppController:
    """A controller with no GPU behind it."""
    session = MagicMock(spec=DesktopSessionManager)
    session.state = AppState()
    session.repo = MagicMock()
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


def _answered(controller: AppController, file_hash: str = "frame-a") -> MagicMock:
    """A frame with an answer, both on the canvas and in the cache."""
    controller.state.ai_recognition_enabled = True
    controller.state.current_file_hash = file_hash
    answer = MagicMock()
    controller.state.ai_analyses[file_hash] = (controller._ai_picture_identity(controller.state.config), answer)
    controller.state.ai_analysis = answer
    controller._ai_analysis_shape = controller._ai_picture_shape(controller.state.config)
    return answer


def test_a_metering_switch_keeps_the_answer() -> None:
    """The metering switches choose which pixels the meters read.

    They do not change the picture, so the answer read from it still belongs to
    it: the subject and the faces are where they were.
    """
    controller = _controller()
    try:
        answer = _answered(controller)
        controller.state.config = replace(
            controller.state.config, process=replace(controller.state.config.process, ai_metering_region=True)
        )

        controller._recognize_frame_if_asked({})

        assert controller.state.ai_analysis is answer, "the metering switch took the answer with it"
    finally:
        _stop(controller)


def test_the_measured_bounds_keep_the_answer() -> None:
    """The bounds are a measurement of the picture, not a change to it."""
    controller = _controller()
    try:
        answer = _answered(controller)
        proc = replace(controller.state.config.process, local_floors=(0.1, 0.2, 0.3), local_ceils=(0.4, 0.5, 0.6))
        controller.state.config = replace(controller.state.config, process=proc)

        controller._recognize_frame_if_asked({})

        assert controller.state.ai_analysis is answer, "the bounds took the answer with it"
    finally:
        _stop(controller)


def test_an_export_setting_keeps_the_answer() -> None:
    """Export settings never reach the canvas, so they cannot change the picture."""
    controller = _controller()
    try:
        answer = _answered(controller)
        controller.state.config = replace(controller.state.config, export=replace(controller.state.config.export, jpeg_quality=42))

        controller._recognize_frame_if_asked({})

        assert controller.state.ai_analysis is answer, "an export setting took the answer with it"
    finally:
        _stop(controller)


def test_a_metadata_field_keeps_the_answer() -> None:
    """Metadata is written beside the picture, not into it."""
    controller = _controller()
    try:
        answer = _answered(controller)
        controller.state.config = replace(controller.state.config, metadata=replace(controller.state.config.metadata, film="Some Film"))

        controller._recognize_frame_if_asked({})

        assert controller.state.ai_analysis is answer, "a metadata field took the answer with it"
    finally:
        _stop(controller)


def test_an_answer_that_lands_after_a_metering_switch_is_not_drawn_over_the_new_picture() -> None:
    """The running recognition read the picture as it was.

    A metering switch does not move a pixel, so the answer still belongs to the
    picture and may be drawn. The case that must not happen is a picture change
    that leaves an answer of the old picture over the new one.
    """
    controller = _controller()
    try:
        controller.state.ai_recognition_enabled = True
        controller.state.current_file_hash = "frame-a"
        controller._ai_analysis_hash = "frame-a"
        controller._ai_analysis_identity = controller._ai_picture_identity(controller.state.config)
        controller._ai_analysis_shape = controller._ai_picture_shape(controller.state.config)
        result = MagicMock()
        controller.state.config = replace(
            controller.state.config, process=replace(controller.state.config.process, ai_metering_region=True)
        )

        controller._on_ai_analysis_finished(result)

        assert controller.state.ai_analysis is result, "the answer of the same picture must still be drawn"
    finally:
        _stop(controller)


def test_a_changed_picture_leaves_no_answer_over_it() -> None:
    """The answer belongs to the picture it was read from.

    When the picture changes, the canvas must hold no answer of the old picture.
    The cache keeps the answer under the identity it was read from, so a later
    read of the frame finds no answer of the changed picture and draws nothing.
    """
    controller = _controller()
    try:
        _answered(controller)
        controller.state.config = replace(controller.state.config, lab=replace(controller.state.config.lab, sharpen=2.0))

        controller._recognize_frame_if_asked({})

        assert controller.state.ai_analysis is None, "an answer of the old picture is still on the canvas"
    finally:
        _stop(controller)


def test_a_changed_picture_is_recognized_again() -> None:
    """The frame asked for recognition, so it gets one without the user asking again.

    The frame sits in the queue of frames to recognize, so a run picks it up.
    The edit itself must start that run: the user made the edit and waits for
    the answer, not for a later frame change.
    """
    controller = _controller()
    try:
        _answered(controller)
        controller.state.config = replace(controller.state.config, lab=replace(controller.state.config.lab, sharpen=2.0))

        with patch.object(controller, "_dispatch_roll_recognition") as dispatch:
            controller.apply_config(controller.state.config, persist=True)
            controller._recognize_frame_if_asked({})
        dispatch.assert_called_once(), "the changed picture is never recognized again"
    finally:
        _stop(controller)


def test_an_answer_that_lands_after_a_picture_change_is_not_drawn_over_the_new_picture() -> None:
    """The recognition that was running read the picture as it was.

    When it lands, the picture has moved on, so its answer belongs to the old
    picture and must not be drawn over the new one. The answer is kept for the
    frame it was read from, so a later read of that frame can use it.
    """
    controller = _controller()
    try:
        controller.state.ai_recognition_enabled = True
        controller.state.current_file_hash = "frame-a"
        controller._ai_analysis_hash = "frame-a"
        controller._ai_analysis_identity = controller._ai_picture_identity(controller.state.config)
        controller._ai_analysis_shape = controller._ai_picture_shape(controller.state.config)
        result = MagicMock()
        # The picture changes while the recognition runs.
        controller.state.config = replace(controller.state.config, lab=replace(controller.state.config.lab, sharpen=2.0))

        controller._on_ai_analysis_finished(result)

        assert controller.state.ai_analysis is None, "an answer of the old picture is drawn over the new one"
    finally:
        _stop(controller)


def test_a_recognition_that_reads_a_changed_picture_is_run_again() -> None:
    """The running recognition read the picture as it was.

    The new picture is recognized after it, never instead of it, so the answer
    on the canvas belongs to the picture the user looks at.
    """
    controller = _controller()
    try:
        controller.state.ai_recognition_enabled = True
        controller.state.current_file_hash = "frame-a"
        controller.state.ai_analysis_running = True
        controller._ai_analysis_hash = "frame-a"
        controller._ai_analysis_identity = controller._ai_picture_identity(controller.state.config)
        controller._ai_analysis_shape = controller._ai_picture_shape(controller.state.config)
        # The picture changes while the recognition runs.
        controller.state.config = replace(controller.state.config, lab=replace(controller.state.config.lab, sharpen=2.0))

        with patch.object(controller, "analyze_frame") as analyze:
            controller._recognize_frame_if_asked({})
            analyze.assert_not_called(), "the running recognition is not cut short"

            controller._on_ai_analysis_finished(MagicMock())
            analyze.assert_called_once(), "the changed picture is never recognized again"
    finally:
        _stop(controller)
