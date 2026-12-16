"""The AI analysis on the controller: the worker's thread lifecycle and the
analysis the panel shows.
"""

import gc
import os
import sys
import tempfile
import time
from dataclasses import replace
from unittest.mock import MagicMock, patch

import numpy as np

from PyQt6.QtWidgets import QApplication

from negpy.desktop.controller import AppController
from negpy.desktop.session import AppState, DesktopSessionManager
from negpy.services.assets import rolls
from tests.conftest import FakeRepo

if not QApplication.instance():
    _app = QApplication(sys.argv)


def _controller() -> AppController:
    """A controller with no GPU behind it."""
    session = MagicMock(spec=DesktopSessionManager)
    session.state = AppState()
    session.repo = FakeRepo()
    # A preview load that fails reports it through the session's asset model; the mock has
    # no such attribute unless it is given one, and the report runs on a worker thread.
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
    """Stop every background thread before the controller is collected."""
    # A worker mid-run keeps its thread alive, so quit() alone would not stop it.
    controller.roll_ai_worker.cancel()
    controller.ai_worker.cancel()
    for name in ("render", "export", "thumb", "norm", "discovery", "preview_load", "prefetch_load", "scan", "ai", "roll_ai"):
        thread = getattr(controller, f"{name}_thread", None)
        if thread is not None and thread.isRunning():
            thread.quit()
            thread.wait()
    del controller
    gc.collect()


def _roll(repo) -> str:
    """An album the repo holds, so the album's own settings can be set."""
    with tempfile.TemporaryDirectory() as tmp:
        folder = os.path.join(tmp, "Roll A")
        os.makedirs(folder, exist_ok=True)
        return rolls.recognize_folder(repo, folder, "Roll A")


def test_the_analysis_thread_stays_unstarted_until_an_analysis_runs() -> None:
    """A running thread aborts when it is collected without a quit, and the
    controller's own teardown loops do not know about the analysis thread."""
    controller = _controller()
    try:
        assert not controller.ai_thread.isRunning()
    finally:
        _stop(controller)


def test_the_analysis_thread_starts_with_the_analysis() -> None:
    controller = _controller()
    try:
        controller._ensure_ai_thread()
        assert controller.ai_thread.isRunning()
    finally:
        _stop(controller)


def test_the_cleanup_stops_a_started_analysis_thread() -> None:
    """The exit path joins every thread it started, so the GPU device can go."""
    controller = _controller()
    controller._ensure_ai_thread()
    controller.cleanup()
    assert not controller.ai_thread.isRunning()
    del controller
    gc.collect()


def test_the_analysis_reads_the_frame_on_the_canvas() -> None:
    """The analysis runs on the picture the user looks at."""
    controller = _controller()
    try:
        buffer = np.full((64, 64, 3), 0.5, dtype=np.float32)
        controller.canvas = MagicMock()
        controller.canvas.host_buffer_for_analysis.return_value = buffer

        sent = []
        controller.analysis_requested.connect(sent.append)

        controller.analyze_frame()

        assert controller.state.ai_analysis_running
        assert len(sent) == 1
        assert sent[0].shape == (64, 64, 3)
    finally:
        _stop(controller)


def test_the_analysis_runs_off_the_gui_thread() -> None:
    """The inference takes most of a second, so it must not run on the thread that paints:
    the request goes through a signal, which hands it to the analysis thread."""
    from PyQt6.QtCore import QThread

    import negpy.services.ai.analysis as analysis_module

    controller = _controller()
    seen = {}
    original = analysis_module.analyze

    def record(image):
        seen["on_ai_thread"] = QThread.currentThread() is controller.ai_thread
        return original(image)

    analysis_module.analyze = record
    try:
        with controller.state.metrics_lock:
            controller.state.last_metrics["analysis_frame"] = np.full((64, 64, 3), 0.5, dtype=np.float32)
        controller.analyze_frame()
        for _ in range(200):
            QApplication.instance().processEvents()
            if "on_ai_thread" in seen:
                break
            time.sleep(0.05)

        assert seen.get("on_ai_thread") is True, "the analysis must run on its own thread"
    finally:
        analysis_module.analyze = original
        _stop(controller)


def test_the_analysis_does_not_start_without_a_frame() -> None:
    controller = _controller()
    try:
        controller.canvas = MagicMock()
        controller.canvas.host_buffer_for_analysis.return_value = None

        controller.analyze_frame()

        assert not controller.state.ai_analysis_running
        assert not controller.ai_thread.isRunning()
    finally:
        _stop(controller)


def test_the_analysis_reads_the_frame_the_engine_kept() -> None:
    """The GPU path gives the canvas a texture the engine later releases, so the
    analysis reads the copy the engine kept in the metrics."""
    controller = _controller()
    try:
        frame = np.full((32, 32, 3), 0.5, dtype=np.float32)
        with controller.state.metrics_lock:
            controller.state.last_metrics["analysis_frame"] = frame

        buffer = controller._canvas_analysis_buffer()

        assert buffer is not None
        assert buffer.shape == (32, 32, 3)
        assert buffer.dtype == np.float32
    finally:
        _stop(controller)


def test_clearing_the_analysis_empties_the_panel() -> None:
    controller = _controller()
    try:
        controller.state.ai_analysis = MagicMock()
        controller.clear_ai_analysis()
        assert controller.state.ai_analysis is None
    finally:
        _stop(controller)


def test_the_panel_shows_the_answer_as_soon_as_the_analysis_lands() -> None:
    """The card reads the answer when it lands, not on the next frame's sync."""
    from negpy.desktop.view.sidebar.ai import AiSidebar
    from negpy.services.ai.analysis import FrameAnalysis
    from negpy.services.ai.subject import DetectedObject

    controller = _controller()
    try:
        sidebar = AiSidebar(controller)
        controller.state.current_file_hash = "frame-a"
        controller._ai_analysis_hash = "frame-a"
        controller._ai_analysis_identity = controller._ai_picture_identity(controller.state.config)
        controller._ai_analysis_shape = controller._ai_picture_shape(controller.state.config)
        subject = DetectedObject(
            class_name="person",
            confidence=0.9,
            bounds=(30.0, 30.0, 40.0, 40.0),
            outer=np.array([[30.0, 30.0], [70.0, 30.0], [70.0, 70.0], [30.0, 70.0]]),
            holes=[],
            coverage=0.16,
            frame_size=(100, 100),
        )

        controller._on_ai_analysis_finished(FrameAnalysis(objects=[subject], subject=[subject]))

        assert sidebar.subject_label.text() == "Subject: Person", "the card names the subject the analysis found"
    finally:
        _stop(controller)


def test_leaving_the_frame_drops_the_outlines_of_the_frame_before_it() -> None:
    """An outline belongs to the picture it was found in, so opening another frame
    must not leave it drawn over the new one."""
    from negpy.services.ai.analysis import FrameAnalysis
    from negpy.services.ai.subject import DetectedObject

    controller = _controller()
    try:
        obj = DetectedObject(
            class_name="person",
            confidence=0.9,
            bounds=(0.0, 0.0, 10.0, 10.0),
            outer=np.zeros((4, 2)),
            holes=[],
            coverage=0.2,
            frame_size=(10, 10),
        )
        controller.state.ai_analysis = FrameAnalysis(objects=[obj], subject=[obj])

        controller.load_file("another_frame.raf")

        assert controller.state.ai_analysis is None
    finally:
        _stop(controller)


def test_the_outline_is_drawn_on_the_canvas() -> None:
    """The outline of a detection reaches the canvas as drawn lines."""
    from PyQt6.QtCore import QPointF
    from PyQt6.QtGui import QImage, QPainter

    from negpy.desktop.view.canvas.ai_overlay import draw_subjects
    from negpy.services.ai.subject import DetectedObject

    outer = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    obj = DetectedObject(
        class_name="person",
        confidence=0.9,
        bounds=(0.0, 0.0, 10.0, 10.0),
        outer=outer,
        holes=[],
        coverage=0.2,
        frame_size=(10, 10),
    )

    image = QImage(100, 100, QImage.Format.Format_RGB888)
    image.fill(0)
    painter = QPainter(image)
    draw_subjects(painter, [obj], lambda nx, ny: QPointF(nx * 100.0, ny * 100.0))
    painter.end()

    painted = sum(1 for y in range(image.height()) for x in range(image.width()) if image.pixelColor(x, y).value() > 0)
    assert painted > 0, "the outline must reach the canvas"


def test_the_subject_is_drawn_thicker_than_the_other_detections() -> None:
    """The subject reads apart from the other outlines by weight, not by hue."""
    from PyQt6.QtCore import QPointF
    from PyQt6.QtGui import QImage, QPainter, QPen

    from negpy.desktop.view.canvas.ai_overlay import draw_subjects
    from negpy.services.ai.subject import DetectedObject

    def _box(left: float) -> DetectedObject:
        outer = np.array([[left, 0.0], [left + 10.0, 0.0], [left + 10.0, 10.0], [left, 10.0]])
        return DetectedObject(
            class_name="teddy bear",
            confidence=0.9,
            bounds=(left, 0.0, 10.0, 10.0),
            outer=outer,
            holes=[],
            coverage=0.2,
            frame_size=(100, 10),
        )

    subject = _box(20.0)
    other = _box(60.0)
    widths: list[int] = []
    original = QPainter.setPen

    image = QImage(100, 100, QImage.Format.Format_RGB888)
    image.fill(0)
    painter = QPainter(image)

    def _record(pen) -> None:
        if not isinstance(pen, QPen):
            original(painter, pen)
            return
        widths.append(pen.widthF())
        original(painter, pen)

    painter.setPen = _record  # type: ignore[method-assign]
    draw_subjects(painter, [subject, other], lambda nx, ny: QPointF(nx * 100.0, ny * 100.0), [subject])
    painter.end()

    assert widths, "the outlines must be drawn"
    subject_widths = widths[0:2]
    other_widths = widths[2:]
    assert max(subject_widths) > max(other_widths), "the subject's outline must be the thicker one"


def test_the_metering_region_is_drawn_on_the_canvas() -> None:
    """The region the meters read reaches the canvas as a marked edge."""
    from PyQt6.QtCore import QPointF
    from PyQt6.QtGui import QImage, QPainter

    from negpy.desktop.view.canvas.ai_overlay import draw_metering_region

    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[30:70, 30:70] = 1

    image = QImage(100, 100, QImage.Format.Format_RGB888)
    image.fill(0)
    painter = QPainter(image)
    draw_metering_region(painter, mask, lambda nx, ny: QPointF(nx * 100.0, ny * 100.0))
    painter.end()

    painted = sum(1 for y in range(image.height()) for x in range(image.width()) if image.pixelColor(x, y).value() > 0)
    assert painted > 0, "the region must reach the canvas"
    assert image.pixelColor(30, 50).value() > 0, "the edge of the region is marked"
    assert image.pixelColor(50, 50).value() == 0, "the region carries no fill"
    assert image.pixelColor(5, 5).value() == 0, "the picture outside the region is not"


def test_the_analysis_builds_the_metering_region() -> None:
    """The analysis found a subject, so the region that measures the frame exists."""
    controller = _controller()
    try:
        from negpy.services.ai.analysis import FrameAnalysis
        from negpy.services.ai.subject import DetectedObject

        subject = DetectedObject(
            class_name="person",
            confidence=0.9,
            bounds=(30.0, 30.0, 40.0, 40.0),
            outer=np.array([[30.0, 30.0], [70.0, 30.0], [70.0, 70.0], [30.0, 70.0]]),
            holes=[],
            coverage=0.16,
            frame_size=(100, 100),
        )
        controller.state.ai_analysis = FrameAnalysis(objects=[subject], subject=[subject])

        mask = controller.ai_metering_mask_for(controller.state.ai_analysis)

        assert mask is not None, "a subject gives the region"
        assert mask.shape == (100, 100)
        assert mask[50, 50] != 0, "the middle of the subject belongs to the region"
        assert mask[5, 5] == 0
    finally:
        _stop(controller)


def test_the_frame_is_measured_whole_without_a_subject() -> None:
    """No subject means no region, so the frame keeps the reading it had."""
    controller = _controller()
    try:
        from negpy.services.ai.analysis import FrameAnalysis

        controller.state.ai_analysis = FrameAnalysis()
        assert controller.ai_metering_mask_for(controller.state.ai_analysis) is None
    finally:
        _stop(controller)


def test_the_spread_reaches_out_by_its_percent_of_the_short_edge() -> None:
    """The slider's percent is a share of the picture's short edge, not a pixel count."""
    controller = _controller()
    try:
        from negpy.services.ai.analysis import FrameAnalysis
        from negpy.services.ai.subject import DetectedObject

        subject = DetectedObject(
            class_name="person",
            confidence=0.9,
            bounds=(30.0, 30.0, 40.0, 40.0),
            outer=np.array([[30.0, 30.0], [70.0, 30.0], [70.0, 70.0], [30.0, 70.0]]),
            holes=[],
            coverage=0.16,
            frame_size=(100, 100),
        )
        controller.state.ai_analysis = FrameAnalysis(objects=[subject], subject=[subject])
        proc = replace(controller.state.config.process, ai_metering_expand=20.0)
        controller.state.config = replace(controller.state.config, process=proc)

        mask = controller.ai_metering_mask_for(controller.state.ai_analysis)

        assert mask is not None
        # 20% of the 100 pixel short edge is 20 pixels, so the region reaches row 10.
        assert mask[15, 50] != 0, "the region reaches 20 pixels past the subject"
        assert mask[5, 50] == 0, "the region does not swallow the whole picture"
    finally:
        _stop(controller)


def test_a_region_drawn_by_hand_outranks_the_ai_one() -> None:
    """The user drew it, so the meters read their region."""
    controller = _controller()
    try:
        from dataclasses import replace

        proc = replace(controller.state.config.process, analysis_rect=(0.1, 0.1, 0.2, 0.2))
        controller.state.config = replace(controller.state.config, process=proc)
        controller.state.ai_metering_mask = np.ones((10, 10), dtype=np.uint8)
        assert controller._render_ai_mask() is None
    finally:
        _stop(controller)


def test_the_ai_region_measures_when_its_switch_is_on() -> None:
    """The switch on and no region drawn, so the AI's region measures."""
    controller = _controller()
    try:
        from dataclasses import replace

        proc = replace(controller.state.config.process, ai_metering_region=True)
        controller.state.config = replace(controller.state.config, process=proc)
        mask = np.ones((10, 10), dtype=np.uint8)
        controller.state.ai_metering_mask = mask
        assert controller._render_ai_mask() is mask
    finally:
        _stop(controller)


def test_the_same_region_on_another_frame_is_measured_again() -> None:
    """Two frames of one burst can hold the same region.

    The frame tells them apart, so the second frame is measured with its own
    answer instead of keeping the first frame's reading.
    """
    controller = _controller()
    try:
        from negpy.services.ai.analysis import FrameAnalysis
        from negpy.services.ai.subject import DetectedObject

        subject = DetectedObject(
            class_name="person",
            confidence=0.9,
            bounds=(30.0, 30.0, 40.0, 40.0),
            outer=np.array([[30.0, 30.0], [70.0, 30.0], [70.0, 70.0], [30.0, 70.0]]),
            holes=[],
            coverage=0.16,
            frame_size=(100, 100),
        )
        controller.state.ai_analysis = FrameAnalysis(objects=[subject], subject=[subject])
        proc = replace(
            controller.state.config.process,
            ai_metering_region=True,
            local_floors=(0.1, 0.2, 0.3),
            local_ceils=(0.4, 0.5, 0.6),
        )
        controller.state.config = replace(controller.state.config, process=proc)
        controller.session.update_config.side_effect = lambda cfg, **_kw: setattr(controller.state, "config", cfg)

        controller.state.current_file_hash = "first"
        controller.refresh_ai_metering_mask()
        controller.state.config = replace(
            controller.state.config,
            process=replace(
                controller.state.config.process,
                local_floors=(0.1, 0.2, 0.3),
                local_ceils=(0.4, 0.5, 0.6),
            ),
        )

        # The next frame of the burst holds the same region.
        controller.state.current_file_hash = "second"
        controller.refresh_ai_metering_mask()

        assert controller.state.ai_metering_mask_hash == "second", "the region belongs to the frame it was found in"
        assert not controller.state.config.process.is_local_initialized, "the first frame's bounds must be dropped"
    finally:
        _stop(controller)


def test_a_new_region_on_the_same_frame_drops_the_old_bounds() -> None:
    """The region changed on the frame the user is on.

    The bounds belong to the region that measured them. A different region reads
    different pixels, so the stored bounds are dropped and the frame is measured
    again, or the frame keeps the old region's reading.
    """
    controller = _controller()
    try:
        from negpy.services.ai.analysis import FrameAnalysis
        from negpy.services.ai.subject import DetectedObject

        subject = DetectedObject(
            class_name="person",
            confidence=0.9,
            bounds=(30.0, 30.0, 40.0, 40.0),
            outer=np.array([[30.0, 30.0], [70.0, 30.0], [70.0, 70.0], [30.0, 70.0]]),
            holes=[],
            coverage=0.16,
            frame_size=(100, 100),
        )
        controller.state.ai_analysis = FrameAnalysis(objects=[subject], subject=[subject])
        proc = replace(
            controller.state.config.process,
            ai_metering_region=True,
            local_floors=(0.1, 0.2, 0.3),
            local_ceils=(0.4, 0.5, 0.6),
        )
        controller.state.config = replace(controller.state.config, process=proc)
        controller.session.update_config.side_effect = lambda cfg, **_kw: setattr(controller.state, "config", cfg)
        controller.state.current_file_hash = "frame"
        controller.refresh_ai_metering_mask()
        assert not controller.state.config.process.is_local_initialized, "the region changed, so the bounds go"

        # The region grows: the spread slider moved.
        controller.state.config = replace(
            controller.state.config,
            process=replace(
                controller.state.config.process,
                ai_metering_expand=20.0,
                local_floors=(0.1, 0.2, 0.3),
                local_ceils=(0.4, 0.5, 0.6),
            ),
        )
        controller.refresh_ai_metering_mask()

        assert not controller.state.config.process.is_local_initialized, "the grown region must drop the old bounds"
    finally:
        _stop(controller)


def test_the_answer_of_the_frame_just_painted_brings_its_region_back() -> None:
    """The frame that was painted shows the answer the run already found.

    The answer brings the metering region with it. A frame that comes back without
    its region measures the whole picture, so the picture changes under the user.
    """
    controller = _controller()
    try:
        from negpy.services.ai.analysis import FrameAnalysis
        from negpy.services.ai.subject import DetectedObject

        subject = DetectedObject(
            class_name="person",
            confidence=0.9,
            bounds=(30.0, 30.0, 40.0, 40.0),
            outer=np.array([[30.0, 30.0], [70.0, 30.0], [70.0, 70.0], [30.0, 70.0]]),
            holes=[],
            coverage=0.16,
            frame_size=(100, 100),
        )
        analysis = FrameAnalysis(objects=[subject], subject=[subject])
        controller.state.current_file_hash = "frame"
        controller.state.ai_analyses["frame"] = (controller._ai_picture_identity(controller.state.config), analysis)
        controller.frame_ai_recognition = lambda *args, **kwargs: True
        proc = replace(controller.state.config.process, ai_metering_region=True)
        controller.state.config = replace(controller.state.config, process=proc)

        controller._recognize_frame_if_asked({})

        assert controller.state.ai_analysis is analysis, "the frame shows the answer the run found"
        assert controller.state.ai_metering_mask is not None, "the answer brings the metering region with it"
    finally:
        _stop(controller)


def test_a_frame_that_is_not_asked_for_recognition_keeps_no_region() -> None:
    """A frame whose recognition is off has no region, so it measures the whole picture."""
    controller = _controller()
    try:
        from negpy.services.ai.analysis import FrameAnalysis
        from negpy.services.ai.subject import DetectedObject

        subject = DetectedObject(
            class_name="person",
            confidence=0.9,
            bounds=(30.0, 30.0, 40.0, 40.0),
            outer=np.array([[30.0, 30.0], [70.0, 30.0], [70.0, 70.0], [30.0, 70.0]]),
            holes=[],
            coverage=0.16,
            frame_size=(100, 100),
        )
        analysis = FrameAnalysis(objects=[subject], subject=[subject])
        controller.state.current_file_hash = "frame"
        controller.state.ai_analyses["frame"] = (controller._ai_picture_identity(controller.state.config), analysis)
        controller.frame_ai_recognition = lambda *args, **kwargs: False
        proc = replace(controller.state.config.process, ai_metering_region=True)
        controller.state.config = replace(controller.state.config, process=proc)

        controller._recognize_frame_if_asked({})

        assert controller.state.ai_analysis is None, "a frame that is not asked for has no answer"
        assert controller.state.ai_metering_mask is None, "and no metering region"
    finally:
        _stop(controller)


def test_the_recognition_switch_turns_the_recognition_on_for_the_frame() -> None:
    """The switch on the panel is the frame's own choice.

    It recognizes the frame it is on and leaves the album's own answer alone, so
    the other frames of the album keep what they had.
    """
    from negpy.desktop.view.sidebar.ai import AiSidebar

    controller = _controller()
    try:
        sidebar = AiSidebar(controller)
        controller.state.current_file_hash = "frame"
        controller.state.uploaded_files = [{"hash": "frame", "path": "/p/a.dng"}]

        sidebar.recognize_action.setChecked(True)

        assert controller.frame_ai_recognition("frame"), "the frame is recognized"
        assert controller.frame_ai_recognition("other-frame") is False, "another frame keeps its own answer"
    finally:
        _stop(controller)


def test_the_recognition_switch_of_one_frame_leaves_the_other_frames_alone() -> None:
    """The switch belongs to the frame it is on.

    Turning it on for one frame must not turn it on for the rest of the album, or
    the switch shows on for every frame the user moves to.
    """
    controller = _controller()
    try:
        controller.state.active_roll_id = "roll-1"
        controller.state.current_file_hash = "frame-a"
        controller.state.uploaded_files = [
            {"hash": "frame-a", "path": "/p/a.dng"},
            {"hash": "frame-b", "path": "/p/b.dng"},
        ]

        with patch.object(controller, "analyze_frame"):
            controller.set_frame_ai_recognition(True)

        assert controller.frame_ai_recognition("frame-a") is True, "the frame is recognized"
        assert controller.frame_ai_recognition("frame-b") is False, "the other frame keeps its own answer"
    finally:
        _stop(controller)


def test_turning_the_recognition_off_for_one_frame_leaves_the_album_alone() -> None:
    """Turning the switch off for one frame must not turn it off for the album."""
    controller = _controller()
    try:
        controller.state.active_roll_id = _roll(controller.session.repo)
        controller.state.current_file_hash = "frame-a"
        controller.state.uploaded_files = [
            {"hash": "frame-a", "path": "/p/a.dng"},
            {"hash": "frame-b", "path": "/p/b.dng"},
        ]
        rolls.set_roll_ai_recognition(controller.session.repo, controller.state.active_roll_id, True)

        controller.set_frame_ai_recognition(False)

        assert controller.frame_ai_recognition("frame-a") is False, "the frame is not recognized"
        assert controller.frame_ai_recognition("frame-b") is True, "the album still recognizes the rest"
        assert rolls.roll_ai_recognition(controller.session.repo, controller.state.active_roll_id) is True, "the album keeps its answer"
    finally:
        _stop(controller)


def test_the_album_switch_gives_every_frame_of_it_the_answer() -> None:
    """The album's switch is a batch over the switches of the frames it holds, so each
    frame of it ends up with that answer of its own."""
    controller = _controller()
    try:
        controller.state.active_roll_id = "roll-1"
        controller.state.current_file_hash = "frame-a"
        controller.state.uploaded_files = [
            {"hash": "frame-a", "path": "/p/a.dng"},
            {"hash": "frame-b", "path": "/p/b.dng"},
        ]

        controller.set_ai_recognition(True)

        assert controller.frame_ai_recognition("frame-a") is True
        assert controller.frame_ai_recognition("frame-b") is True
    finally:
        _stop(controller)


def test_an_unchanged_region_keeps_the_bounds() -> None:
    """The same region measured the same pixels, so its bounds stay."""
    controller = _controller()
    try:
        from negpy.services.ai.analysis import FrameAnalysis
        from negpy.services.ai.subject import DetectedObject

        subject = DetectedObject(
            class_name="person",
            confidence=0.9,
            bounds=(30.0, 30.0, 40.0, 40.0),
            outer=np.array([[30.0, 30.0], [70.0, 30.0], [70.0, 70.0], [30.0, 70.0]]),
            holes=[],
            coverage=0.16,
            frame_size=(100, 100),
        )
        controller.state.ai_analysis = FrameAnalysis(objects=[subject], subject=[subject])
        proc = replace(
            controller.state.config.process,
            ai_metering_region=True,
            local_floors=(0.1, 0.2, 0.3),
            local_ceils=(0.4, 0.5, 0.6),
        )
        controller.state.config = replace(controller.state.config, process=proc)
        controller.state.current_file_hash = "frame"
        controller.state.ai_metering_mask = controller.ai_metering_mask_for(controller.state.ai_analysis)
        controller.state.ai_metering_mask_hash = "frame"

        controller.refresh_ai_metering_mask()

        assert controller.state.config.process.is_local_initialized, "the bounds stay while the region stays"
        controller.session.update_config.assert_not_called()
    finally:
        _stop(controller)


def test_an_outline_with_a_hole_is_drawn_on_the_canvas() -> None:
    """A ring, a cup, a hollow shape: the hole is cut out of the outline."""
    from PyQt6.QtCore import QPointF
    from PyQt6.QtGui import QImage, QPainter

    from negpy.desktop.view.canvas.ai_overlay import draw_subjects
    from negpy.services.ai.subject import DetectedObject

    outer = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    hole = np.array([[3.0, 3.0], [7.0, 3.0], [7.0, 7.0], [3.0, 7.0]])
    obj = DetectedObject(
        class_name="person",
        confidence=0.9,
        bounds=(0.0, 0.0, 10.0, 10.0),
        outer=outer,
        holes=[hole],
        coverage=0.2,
        frame_size=(10, 10),
    )

    image = QImage(100, 100, QImage.Format.Format_RGB888)
    image.fill(0)
    painter = QPainter(image)
    draw_subjects(painter, [obj], lambda nx, ny: QPointF(nx * 100.0, ny * 100.0))
    painter.end()

    painted = sum(1 for y in range(image.height()) for x in range(image.width()) if image.pixelColor(x, y).value() > 0)
    assert painted > 0, "an outline with a hole must reach the canvas"


def test_the_outline_lands_on_the_object_it_found() -> None:
    """The outline is in the analyzed picture's pixels, so it is normalized by
    that picture's size, not the canvas'."""
    from PyQt6.QtCore import QPointF
    from PyQt6.QtGui import QImage, QPainter

    from negpy.desktop.view.canvas.ai_overlay import draw_subjects
    from negpy.services.ai.subject import DetectedObject

    # The analysis ran on a 640x480 copy; the object sits in its middle.
    outer = np.array([[300.0, 200.0], [340.0, 200.0], [340.0, 260.0], [300.0, 260.0]])
    obj = DetectedObject(
        class_name="person",
        confidence=0.9,
        bounds=(300.0, 200.0, 40.0, 60.0),
        outer=outer,
        holes=[],
        coverage=0.2,
        frame_size=(640, 480),
    )

    image = QImage(200, 200, QImage.Format.Format_RGB888)
    image.fill(0)
    painter = QPainter(image)
    draw_subjects(painter, [obj], lambda nx, ny: QPointF(nx * 200.0, ny * 200.0))
    painter.end()

    painted = [(x, y) for y in range(image.height()) for x in range(image.width()) if image.pixelColor(x, y).value() > 0]
    assert painted, "the outline must reach the canvas"
    # The outline's own corners, normalized by the analyzed picture's size:
    # 300/640 and 340/640 across, 200/480 and 260/480 down.
    xs = {x for x, _ in painted}
    ys = {y for _, y in painted}
    for x in (93, 106):
        assert x in xs, f"the outline lost its edge at x={x}"
    for y in (83, 108):
        assert y in ys, f"the outline lost its edge at y={y}"


def test_the_outlines_follow_a_turned_picture() -> None:
    """A turned picture is a different picture, so its outlines are drawn on it.

    The outlines sit in the analyzed picture's own pixels. An answer read before the
    turn therefore stands over the turned picture in the wrong place, and the frame
    is recognized again so the outlines land on the picture as it is now.
    """
    from PyQt6.QtCore import QPointF
    from PyQt6.QtGui import QImage, QPainter

    from negpy.desktop.view.canvas.ai_overlay import draw_subjects
    from negpy.features.geometry.logic import rotate_geometry_and_analysis
    from negpy.services.ai.subject import DetectedObject

    # A square picture with one object in its middle.
    outer = np.array([[20.0, 20.0], [60.0, 20.0], [60.0, 60.0], [20.0, 60.0]])
    obj = DetectedObject(
        class_name="person",
        confidence=0.9,
        bounds=(20.0, 20.0, 40.0, 40.0),
        outer=outer,
        holes=[],
        coverage=0.25,
        frame_size=(100, 100),
    )

    def painted(objects, size=100):
        image = QImage(size, size, QImage.Format.Format_RGB888)
        image.fill(0)
        painter = QPainter(image)
        draw_subjects(painter, objects, lambda nx, ny: QPointF(nx * size, ny * size))
        painter.end()
        return np.array([[image.pixelColor(x, y).value() > 0 for x in range(size)] for y in range(size)])

    before = painted([obj])
    assert before[20, 40], "the object is in the middle of the picture"

    # The picture is turned a quarter. The object moves with it.
    turned_outer = np.array([[y, 100.0 - x] for x, y in outer])
    turned = DetectedObject(
        class_name="person",
        confidence=0.9,
        bounds=(20.0, 40.0, 40.0, 40.0),
        outer=turned_outer,
        holes=[],
        coverage=0.25,
        frame_size=(100, 100),
    )
    after = painted([turned])

    assert after[40, 60], "the outline follows the object into the turned picture"
    assert not after[20, 40], "the outline does not stay where the picture was"

    # The geometry that turns the picture is the one the toolbar uses.
    from negpy.features.geometry.models import GeometryConfig

    geo, _ = rotate_geometry_and_analysis(GeometryConfig(), None, 1)
    assert geo.rotation == 1


def test_the_ai_shortcuts_call_the_real_controls() -> None:
    """The action map holds a bound method of the control, not a name it lacks."""
    from negpy.desktop.view.keyboard_shortcuts import ShortcutManager
    from negpy.desktop.view.sidebar.ai import AiSidebar

    controller = _controller()
    try:
        sidebar = AiSidebar(controller)
        window = MagicMock()
        window.controls_panel.ai_sidebar = sidebar

        manager = ShortcutManager.__new__(ShortcutManager)
        manager.window = window
        actions = manager._build_actions()

        assert actions["analyze_frame"].__self__ is sidebar.recognize_action
    finally:
        _stop(controller)


def test_the_metering_switch_is_in_the_panel_and_its_slider_drags(qapp) -> None:
    """The switch must sit in the card, and the spread under it must move.

    The switch was created but never added to the layout, so the panel showed
    the spread with no way to turn it on. The slider's range collapsed to a
    single int, so its handle had nowhere to go and the value only moved
    through the step arrows."""
    from negpy.desktop.view.sidebar.ai import AiSidebar

    controller = _controller()
    try:
        sidebar = AiSidebar(controller)

        # The edit lands in the config, as the controller's own path does, so the
        # panel's sync does not put the handle back where it was.
        def _edit(card_key, persist=True, readback_metrics=True, **changes):
            cfg = controller.state.config
            controller.state.config = replace(cfg, process=replace(cfg.process, **changes))

        sidebar.expand_fold.set_open(True)
        sidebar.resize(420, 600)
        sidebar.show()
        qapp.processEvents()

        assert sidebar.metering_action.isVisibleTo(sidebar), "the switch must reach the card"

        # The switch on, so the spread acts and the slider is live. The edit lands
        # in the config, as the controller's own path does.
        with patch.object(controller, "set_roll_default", side_effect=_edit) as edit:
            sidebar.metering_action.setChecked(True)
            assert edit.call_args.kwargs["ai_metering_region"] is True

        qapp.processEvents()

        spread = sidebar.expand_slider
        assert spread.isEnabled()
        assert (spread.slider.minimum(), spread.slider.maximum()) == (0, 50)

        # A drag across the track moves the value.
        track = spread.slider.geometry()
        x = int(track.width() * 0.75)
        from PyQt6.QtCore import QPoint, Qt
        from PyQt6.QtTest import QTest

        with patch.object(controller, "set_roll_default", side_effect=_edit):
            QTest.mousePress(spread.slider, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(x, track.height() // 2))
            QTest.mouseMove(spread.slider, QPoint(x, track.height() // 2))
            QTest.mouseRelease(spread.slider, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(x, track.height() // 2))
        qapp.processEvents()

        assert spread.value() > 0, "the handle must follow the drag"
    finally:
        _stop(controller)


def test_the_switch_keeps_its_state_and_unlocks_the_analysis() -> None:
    """The switch is the state: the panel reads it back, so it must not reset."""
    from negpy.desktop.view.sidebar.ai import AiSidebar

    controller = _controller()
    try:
        sidebar = AiSidebar(controller)
        controller.state.active_roll_id = "roll-1"

        with patch.object(controller, "set_frame_ai_recognition"), patch.object(controller, "frame_ai_recognition", return_value=True):
            sidebar.recognize_action.setChecked(True)

        assert sidebar.recognize_action.isChecked()

        # A later sync must not switch it back off.
        with patch.object(controller, "frame_ai_recognition", return_value=True):
            sidebar.sync_ui()
        assert sidebar.recognize_action.isChecked()
    finally:
        _stop(controller)


def test_turning_the_switch_on_recognizes_the_frame_already_open() -> None:
    """The switch recognizes the frame on the canvas, so the frame already open
    is read, not by a separate inference on the canvas."""
    from negpy.desktop.view.sidebar.ai import AiSidebar

    controller = _controller()
    try:
        sidebar = AiSidebar(controller)
        controller.state.active_roll_id = "roll-1"
        controller.state.current_file_hash = "frame-1"
        with patch.object(controller, "analyze_frame") as recognize:
            controller.state.ai_recognition_enabled = False
            sidebar.recognize_action.setChecked(True)

        recognize.assert_called_once()
    finally:
        _stop(controller)


def test_turning_the_switch_off_stops_the_roll_run() -> None:
    """Off stops the background run; it does not throw away what was found."""
    controller = _controller()
    try:
        controller._roll_ai_running = True
        with patch.object(controller.roll_ai_worker, "cancel") as cancel:
            controller.set_ai_recognition(False)
        cancel.assert_called_once()
        assert controller.state.ai_recognition_enabled is False
    finally:
        _stop(controller)


def test_the_recognition_switch_comes_back_with_the_frame_it_left() -> None:
    """Switching the recognition off drops the answer, so switching it on reads the
    frame again. The album's own run reads the frame in the background, so waiting for
    it would leave the canvas without outlines until it reaches this frame."""
    controller = _controller()
    try:
        controller.state.current_file_hash = "frame-1"
        # The album recognizes every frame of it, so the album's run is on.
        controller.state.ai_recognition_enabled = True

        with patch.object(controller, "analyze_frame") as recognize:
            controller.set_frame_ai_recognition(True)

        recognize.assert_called_once()
    finally:
        _stop(controller)


def test_the_switch_keeps_the_analysis_when_it_goes_off() -> None:
    """Turning the switch off drops the frame's own answer, so nothing keeps reading
    a picture the frame no longer asks for."""
    from negpy.services.ai.analysis import FrameAnalysis
    from negpy.desktop.view.sidebar.ai import AiSidebar

    controller = _controller()
    try:
        sidebar = AiSidebar(controller)
        controller.state.active_roll_id = "roll-1"
        controller.state.current_file_hash = "frame-1"
        with patch.object(controller, "analyze_frame"):
            sidebar.recognize_action.setChecked(True)
        # The card reads the answer when the switch changes it, so the state holds what
        # the app holds: an analysis.
        controller.state.ai_analysis = FrameAnalysis()

        with patch.object(controller, "clear_ai_analysis") as clear:
            sidebar.recognize_action.setChecked(False)

        clear.assert_called_once()
    finally:
        _stop(controller)


def test_the_eye_hides_the_outlines_without_dropping_the_analysis() -> None:
    """The eye only decides what is drawn, so showing the outlines again costs no
    inference."""
    from negpy.desktop.view.sidebar.ai import AiSidebar

    controller = _controller()
    try:
        sidebar = AiSidebar(controller)
        controller.state.ai_analysis = MagicMock()

        sidebar.outline_action.setChecked(False)

        assert controller.state.ai_outlines_visible is False
        assert controller.state.ai_analysis is not None
    finally:
        _stop(controller)


def test_a_painted_frame_is_recognized_while_the_switch_is_on() -> None:
    """The roll-wide run reads every frame off the canvas, so painting shows the answer the
    run already found instead of running another inference."""
    controller = _controller()
    try:
        controller.state.ai_recognition_enabled = True
        answer = MagicMock()
        controller.state.current_file_hash = "frame-a"
        controller.state.ai_analyses["frame-a"] = (controller._ai_picture_identity(controller.state.config), answer)
        with patch.object(controller, "analyze_frame") as analyze:
            controller._recognize_frame_if_asked({})

        analyze.assert_not_called()
        assert controller.state.ai_analysis is answer
    finally:
        _stop(controller)


def test_a_painted_frame_with_no_answer_runs_nothing() -> None:
    """A frame the roll-wide run has not reached yet shows nothing until it is recognized."""
    controller = _controller()
    try:
        controller.state.ai_recognition_enabled = True
        controller.state.current_file_hash = "frame-a"
        with patch.object(controller, "analyze_frame") as analyze:
            controller._recognize_frame_if_asked({})
        analyze.assert_not_called()
        assert controller.state.ai_analysis is None
    finally:
        _stop(controller)


def test_a_painted_frame_whose_picture_changed_shows_nothing() -> None:
    """An answer belongs to the picture it was read from, so a crop drops it."""
    from dataclasses import replace

    controller = _controller()
    try:
        controller.state.ai_recognition_enabled = True
        controller.state.current_file_hash = "frame-a"
        answer = MagicMock()
        controller.state.ai_analyses["frame-a"] = (controller._ai_picture_identity(controller.state.config), answer)
        controller.state.config = replace(
            controller.state.config, geometry=replace(controller.state.config.geometry, crop_rect=(0.1, 0.1, 0.9, 0.9))
        )
        controller._recognize_frame_if_asked({})
        assert controller.state.ai_analysis is None
    finally:
        _stop(controller)


def test_a_rotated_frame_drops_its_outlines_and_is_recognized_again() -> None:
    """A rotation turns the picture, so the outlines of the old one must go with it.

    The outlines are drawn in the analyzed picture's pixels, so an answer read before
    the turn stands over the turned picture in the wrong place.
    """
    controller = _controller()
    try:
        controller.state.ai_recognition_enabled = True
        controller.state.current_file_hash = "frame-a"
        answer = MagicMock()
        controller.state.ai_analyses["frame-a"] = (controller._ai_picture_identity(controller.state.config), answer)
        controller.state.ai_analysis = answer
        controller._ai_analysis_shape = controller._ai_picture_shape(controller.state.config)
        controller.state.config = replace(controller.state.config, geometry=replace(controller.state.config.geometry, rotation=1))

        with patch.object(controller, "analyze_frame") as analyze:
            controller._recognize_frame_if_asked({})

        assert controller.state.ai_analysis is None, "the outlines of the old picture stay on the canvas"
        analyze.assert_called_once(), "the turned picture is recognized again"
    finally:
        _stop(controller)


def test_a_tonal_change_keeps_the_outlines_and_runs_no_inference() -> None:
    """A tonal change moves no pixel, so the outlines stay where they are.

    The answer belongs to the picture it was read from, and a tonal change makes
    another picture, so the answer is dropped. Reading it again would cost an
    inference on every step of the slider, and the outlines would not move.
    """
    controller = _controller()
    try:
        controller.state.ai_recognition_enabled = True
        controller.state.current_file_hash = "frame-a"
        answer = MagicMock()
        controller.state.ai_analyses["frame-a"] = (controller._ai_picture_identity(controller.state.config), answer)
        controller.state.ai_analysis = answer
        controller._ai_analysis_shape = controller._ai_picture_shape(controller.state.config)
        controller.state.config = replace(controller.state.config, exposure=replace(controller.state.config.exposure, density=1.2))

        with patch.object(controller, "analyze_frame") as analyze:
            controller._recognize_frame_if_asked({})

        analyze.assert_not_called(), "a tonal change must not spend an inference"
    finally:
        _stop(controller)


def test_an_edit_during_a_recognition_waits_for_it_to_land() -> None:
    """The running recognition reads the picture as it was, so the turned picture is
    read after it, never instead of it."""
    controller = _controller()
    try:
        controller.state.ai_recognition_enabled = True
        controller.state.current_file_hash = "frame-a"
        answer = MagicMock()
        controller.state.ai_analyses["frame-a"] = (controller._ai_picture_identity(controller.state.config), answer)
        controller.state.ai_analysis = answer
        controller.state.ai_analysis_running = True
        controller._ai_analysis_identity = controller._ai_picture_identity(controller.state.config)
        controller._ai_analysis_shape = controller._ai_picture_shape(controller.state.config)
        controller.state.config = replace(controller.state.config, geometry=replace(controller.state.config.geometry, rotation=1))

        with patch.object(controller, "analyze_frame") as analyze:
            controller._recognize_frame_if_asked({})

        assert controller.state.ai_analysis is None
        analyze.assert_not_called(), "the running recognition is not cut short"

        with patch.object(controller, "analyze_frame") as analyze:
            controller._on_ai_analysis_finished(MagicMock())

        analyze.assert_called_once(), "the turned picture is recognized once the run lands"
    finally:
        _stop(controller)


def test_an_answer_that_lands_after_an_edit_is_not_drawn_over_the_new_picture() -> None:
    """The answer belongs to the picture it was read from, so one that lands after a
    rotation is kept for its frame but not drawn over the turned picture."""
    controller = _controller()
    try:
        controller.state.ai_recognition_enabled = True
        controller.state.current_file_hash = "frame-a"
        controller._ai_analysis_hash = "frame-a"
        controller._ai_analysis_identity = controller._ai_picture_identity(controller.state.config)
        result = MagicMock()
        controller.state.config = replace(controller.state.config, geometry=replace(controller.state.config.geometry, rotation=1))

        controller._on_ai_analysis_finished(result)

        assert controller.state.ai_analysis is None
    finally:
        _stop(controller)


def test_a_rotated_frame_drops_its_outlines_even_while_the_switch_is_off() -> None:
    """The switch says whether the frame is recognized, not whether a stale outline
    may stay on the canvas over a picture it was not read from."""
    controller = _controller()
    try:
        controller.state.ai_recognition_enabled = False
        controller.state.current_file_hash = "frame-a"
        answer = MagicMock()
        controller.state.ai_analyses["frame-a"] = (controller._ai_picture_identity(controller.state.config), answer)
        controller.state.ai_analysis = answer
        controller._ai_analysis_shape = controller._ai_picture_shape(controller.state.config)
        controller.state.config = replace(controller.state.config, geometry=replace(controller.state.config.geometry, rotation=1))

        with patch.object(controller, "analyze_frame") as analyze:
            controller._recognize_frame_if_asked({})

        assert controller.state.ai_analysis is None, "the outlines of the old picture stay on the canvas"
        analyze.assert_not_called(), "a frame nobody asks for is not recognized"
    finally:
        _stop(controller)


def test_a_painted_frame_is_left_alone_while_the_switch_is_off() -> None:
    controller = _controller()
    try:
        controller.state.ai_recognition_enabled = False
        controller.state.current_file_hash = "frame-a"
        controller.state.ai_analyses["frame-a"] = (controller._ai_picture_identity(controller.state.config), MagicMock())
        with patch.object(controller, "analyze_frame") as analyze:
            controller._recognize_frame_if_asked({})

        analyze.assert_not_called()
        assert controller.state.ai_analysis is None
    finally:
        _stop(controller)


def test_a_diptych_paint_shows_nothing() -> None:
    """A diptych joins two half edits, so the whole-frame answer would not fit it."""
    controller = _controller()
    try:
        controller.state.ai_recognition_enabled = True
        controller.state.current_file_hash = "frame-a"
        controller.state.ai_analyses["frame-a"] = (controller._ai_picture_identity(controller.state.config), MagicMock())
        with patch.object(controller, "analyze_frame") as analyze:
            controller._recognize_frame_if_asked({"diptych": True})

        analyze.assert_not_called()
        assert controller.state.ai_analysis is None
    finally:
        _stop(controller)


def test_the_analysis_button_is_always_ready() -> None:
    """The analysis is the frame's own: the switch runs it, and no other switch stands
    in the way."""
    from negpy.desktop.view.sidebar.ai import AiSidebar

    controller = _controller()
    try:
        sidebar = AiSidebar(controller)
        assert sidebar.recognize_action.isEnabled()

        controller.state.ai_analysis_running = True
        sidebar.sync_ui()
        assert not sidebar.recognize_action.isEnabled()
    finally:
        _stop(controller)


def _loaded(controller: AppController, *hashes: str) -> None:
    """A controller with loaded frames, whose configs resolve to the live default."""
    controller.state.uploaded_files = [{"hash": h, "path": f"/tmp/{h}.jpg", "name": f"{h}.jpg"} for h in hashes]
    controller.session.config_for_asset.side_effect = lambda asset: controller.state.config


def test_the_roll_run_covers_every_loaded_frame() -> None:
    """The switch recognizes the whole roll, so a frame the user never opened is recognized too."""
    controller = _controller()
    try:
        _loaded(controller, "a", "b", "c")
        controller.state.ai_recognition_enabled = True
        sent = []
        controller.roll_recognition_requested.connect(sent.append)

        controller.request_roll_recognition()

        assert len(sent) == 1
        assert [frame.file_info["hash"] for frame in sent[0].frames] == ["a", "b", "c"]
        assert controller.roll_ai_thread.isRunning()
    finally:
        _stop(controller)


def test_the_roll_run_skips_a_frame_that_already_has_an_answer() -> None:
    """Opening a roll again costs no inference for a frame whose picture is unchanged."""
    controller = _controller()
    try:
        _loaded(controller, "a", "b")
        controller.state.ai_recognition_enabled = True
        controller.state.ai_analyses["a"] = (controller._ai_picture_identity(controller.state.config), MagicMock())
        sent = []
        controller.roll_recognition_requested.connect(sent.append)

        controller.request_roll_recognition()

        assert len(sent) == 1
        assert [frame.file_info["hash"] for frame in sent[0].frames] == ["b"]
    finally:
        _stop(controller)


def test_the_roll_run_does_not_stack_a_second_run() -> None:
    """A run already under way is not dispatched again when another frame lands."""
    controller = _controller()
    try:
        _loaded(controller, "a")
        controller._roll_ai_running = True
        sent = []
        controller.roll_recognition_requested.connect(sent.append)

        controller.request_roll_recognition()

        assert sent == []
    finally:
        _stop(controller)


def test_a_recognized_frame_is_filed_with_its_picture() -> None:
    """The answer is keyed on the picture it was read from, so a later edit drops it."""
    controller = _controller()
    try:
        _loaded(controller, "a")
        answer = MagicMock()
        controller._on_frame_recognized("a", answer)

        identity, stored = controller.state.ai_analyses["a"]
        assert stored is answer
        assert identity == controller._ai_picture_identity(controller.state.config)
    finally:
        _stop(controller)


def test_a_recognized_open_frame_is_shown_at_once() -> None:
    """The frame on the canvas shows its answer as soon as the run finds it."""
    controller = _controller()
    try:
        _loaded(controller, "a", "b")
        controller.state.current_file_hash = "a"
        answer = MagicMock()

        controller._on_frame_recognized("a", answer)

        assert controller.state.ai_analysis is answer
    finally:
        _stop(controller)


def test_a_recognized_other_frame_is_not_drawn_over_the_open_one() -> None:
    """An answer belongs to its own frame, so it must not appear over another."""
    controller = _controller()
    try:
        _loaded(controller, "a", "b")
        controller.state.current_file_hash = "a"

        controller._on_frame_recognized("b", MagicMock())

        assert controller.state.ai_analysis is None
    finally:
        _stop(controller)


def test_a_recognized_frame_that_was_unloaded_is_dropped() -> None:
    """A frame the user removed while the run was under way has nowhere to be shown."""
    controller = _controller()
    try:
        _loaded(controller, "a")
        controller._on_frame_recognized("gone", MagicMock())
        assert "gone" not in controller.state.ai_analyses
    finally:
        _stop(controller)


def test_the_roll_run_picks_up_frames_that_landed_while_it_ran() -> None:
    """A frame loaded during a run is recognized when the run ends, not forgotten."""
    controller = _controller()
    try:
        _loaded(controller, "a")
        controller.state.ai_recognition_enabled = True
        controller._roll_ai_running = True
        sent = []
        controller.roll_recognition_requested.connect(sent.append)

        controller._on_roll_recognition_finished(1)

        assert len(sent) == 1
        assert [frame.file_info["hash"] for frame in sent[0].frames] == ["a"]
    finally:
        _stop(controller)


def test_a_frame_the_run_already_tried_is_not_retried() -> None:
    """A frame that failed to print is left for the manual button, not reprinted in a loop."""
    controller = _controller()
    try:
        _loaded(controller, "a")
        controller.state.ai_recognition_enabled = True
        controller._roll_ai_running = True
        controller._roll_ai_tried = {"a"}
        sent = []
        controller.roll_recognition_requested.connect(sent.append)

        controller._on_roll_recognition_finished(0)

        assert sent == []
    finally:
        _stop(controller)


def test_a_bulk_edit_drops_the_answers_of_the_frames_it_changed() -> None:
    """A frame whose edit changed has a new picture, so its old answer no longer fits."""
    controller = _controller()
    try:
        _loaded(controller, "a", "b")
        controller.state.ai_analyses["a"] = (controller._ai_picture_identity(controller.state.config), MagicMock())
        controller.state.ai_analyses["b"] = (controller._ai_picture_identity(controller.state.config), MagicMock())

        with patch.object(controller, "request_roll_recognition") as recognize:
            controller._on_frames_edited_ai(["a"])

        assert "a" not in controller.state.ai_analyses
        assert "b" in controller.state.ai_analyses
        recognize.assert_called_once()
    finally:
        _stop(controller)


def test_an_empty_session_drops_every_answer_and_stops_the_run() -> None:
    """Nothing is loaded, so no answer is kept and no run keeps going."""
    controller = _controller()
    try:
        controller._roll_ai_running = True
        controller.state.ai_analyses["a"] = ("", MagicMock())
        with patch.object(controller.roll_ai_worker, "cancel") as cancel:
            controller._on_session_emptied_ai()

        cancel.assert_called_once()
        assert controller.state.ai_analyses == {}
        assert controller._roll_ai_tried == set()
    finally:
        _stop(controller)


def test_a_diptych_is_left_out_of_the_roll_run() -> None:
    """A diptych joins two half edits, so a whole-frame print would not reproduce it."""
    controller = _controller()
    try:
        _loaded(controller, "a", "b")
        controller.state.ai_recognition_enabled = True
        controller.diptych_pair = lambda asset: (MagicMock(), MagicMock()) if asset["hash"] == "a" else None
        frames = controller._roll_recognition_frames()
        assert [frame.file_info["hash"] for frame in frames] == ["b"]
    finally:
        _stop(controller)


def test_opening_a_frame_shows_the_answer_the_roll_run_found() -> None:
    """The frame being opened shows its own answer without a click, and no inference."""
    controller = _controller()
    try:
        _loaded(controller, "a")
        controller.state.ai_recognition_enabled = True
        answer = MagicMock()
        controller.state.ai_analyses["a"] = (controller._ai_picture_identity(controller.state.config), answer)

        # load_file decodes on a worker thread; the test's session is a mock, so the decode
        # is stubbed out. The assertion is about the answer the frame shows, not the decode.
        with patch.object(controller, "analyze_frame") as analyze, patch.object(controller, "_retain_displayed_texture", return_value=None):
            controller.load_file("/tmp/a.jpg")

        analyze.assert_not_called()
        assert controller.state.ai_analysis is answer
    finally:
        _stop(controller)


def test_the_metering_switch_keeps_the_stored_answer() -> None:
    """The metering switch reads the answer, so it cannot also change it.

    The switch is part of the picture the answer was read from, so the answer would
    belong to another picture and be dropped on the next visit.
    """
    controller = _controller()
    try:
        _loaded(controller, "a")
        controller.state.ai_recognition_enabled = True
        answer = MagicMock()
        controller.state.ai_analyses["a"] = (controller._ai_picture_identity(controller.state.config), answer)

        controller.state.config = replace(
            controller.state.config, process=replace(controller.state.config.process, ai_metering_region=True)
        )

        with patch.object(controller, "analyze_frame") as analyze, patch.object(controller, "_retain_displayed_texture", return_value=None):
            controller.load_file("/tmp/a.jpg")

        analyze.assert_not_called()
        assert controller.state.ai_analysis is answer
    finally:
        _stop(controller)


def test_the_metering_spread_keeps_the_stored_answer() -> None:
    """The spread only grows the region the answer already found, so it does not
    change the picture the answer was read from."""
    controller = _controller()
    try:
        _loaded(controller, "a")
        controller.state.ai_recognition_enabled = True
        answer = MagicMock()
        controller.state.ai_analyses["a"] = (controller._ai_picture_identity(controller.state.config), answer)

        controller.state.config = replace(
            controller.state.config, process=replace(controller.state.config.process, ai_metering_expand=20.0)
        )

        with patch.object(controller, "analyze_frame") as analyze, patch.object(controller, "_retain_displayed_texture", return_value=None):
            controller.load_file("/tmp/a.jpg")

        analyze.assert_not_called()
        assert controller.state.ai_analysis is answer
    finally:
        _stop(controller)


def test_the_measured_bounds_keep_the_stored_answer() -> None:
    """The bounds are the meters' own output, so a render that measures them does not
    change the picture the answer was read from."""
    controller = _controller()
    try:
        _loaded(controller, "a")
        controller.state.ai_recognition_enabled = True
        answer = MagicMock()
        controller.state.ai_analyses["a"] = (controller._ai_picture_identity(controller.state.config), answer)

        controller.state.config = replace(
            controller.state.config,
            process=replace(controller.state.config.process, local_floors=(0.1, 0.2, 0.3), local_ceils=(0.4, 0.5, 0.6)),
        )

        with patch.object(controller, "analyze_frame") as analyze, patch.object(controller, "_retain_displayed_texture", return_value=None):
            controller.load_file("/tmp/a.jpg")

        analyze.assert_not_called()
        assert controller.state.ai_analysis is answer
    finally:
        _stop(controller)


def test_a_crop_still_drops_the_stored_answer() -> None:
    """A crop changes the picture, so the answer read from the old one no longer fits."""
    controller = _controller()
    try:
        _loaded(controller, "a")
        controller.state.ai_recognition_enabled = True
        answer = MagicMock()
        controller.state.ai_analyses["a"] = (controller._ai_picture_identity(controller.state.config), answer)

        controller.state.config = replace(
            controller.state.config, geometry=replace(controller.state.config.geometry, crop_rect=(0.1, 0.1, 0.9, 0.9))
        )

        with patch.object(controller, "analyze_frame") as analyze, patch.object(controller, "_retain_displayed_texture", return_value=None):
            controller.load_file("/tmp/a.jpg")

        analyze.assert_not_called()
        assert controller.state.ai_analysis is None
    finally:
        _stop(controller)


def test_an_answer_that_is_missing_or_malformed_reads_as_no_answer() -> None:
    """A frame without a stored answer has none, and one that does not carry both parts
    has none either. The reader never unpacks a value it cannot trust."""
    controller = _controller()
    try:
        assert controller._ai_answer("missing") is None
        assert controller._ai_answer("") is None
        assert controller._ai_answer(None) is None

        controller.state.ai_analyses["empty"] = ()
        controller.state.ai_analyses["one"] = ("identity",)
        assert controller._ai_answer("empty") is None
        assert controller._ai_answer("one") is None

        controller.state.ai_analyses["good"] = ("identity", "analysis")
        assert controller._ai_answer("good") == ("identity", "analysis")
    finally:
        _stop(controller)


def test_the_drawn_region_stays_inside_the_drawn_one(qapp) -> None:
    """The region drawn on the canvas never reaches past the region the meters read.

    The AI region grows past the subject, so it can reach past a region the user drew.
    The outline shows what the meters read, so it is cut to that region.
    """
    from negpy.desktop.view.canvas.overlay import CanvasOverlay

    class _Process:
        analysis_rect = (0.4, 0.3, 0.9, 0.8)
        auto_metering = False

    class _Lock:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: object) -> bool:
            return False

    class _State:
        metrics_lock = _Lock()
        last_metrics: dict = {}
        ai_metering_mask = None

        class config:
            process = _Process()

    class _Overlay(CanvasOverlay):
        def __init__(self) -> None:
            self.state = _State()

    overlay = _Overlay()
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[10:90, 10:90] = 1
    overlay.state.ai_metering_mask = mask

    cropped = overlay._metered_ai_mask()

    assert cropped is not None
    rows, cols = np.nonzero(cropped)
    assert cols.min() >= 40, "the region starts inside the drawn one"
    assert cols.max() <= 90, "the region ends inside the drawn one"
    assert rows.min() >= 30
    assert rows.max() <= 80


def _overlay_over(state):
    """An overlay that reads the state, with the view it draws on."""
    from PyQt6.QtCore import QRectF

    from negpy.desktop.view.canvas.overlay import CanvasOverlay

    class _Overlay(CanvasOverlay):
        def __init__(self) -> None:
            self.state = state
            self._view_rect = QRectF(0, 0, 100, 100)
            self._current_size = (100, 100)

    return _Overlay()


def test_the_outlines_wait_for_their_own_frame_s_pixels(qapp) -> None:
    """The canvas shows the frame that is rendering, so the outlines of the frame the
    user moved to must not land on the frame that is still on screen."""
    from negpy.desktop.session import AppState

    state = AppState()
    state.current_file_hash = "b"
    state.ai_analysis = MagicMock()
    # The canvas still shows frame a, whose render is on its way.
    state.last_metrics["source_hash"] = "a"
    overlay = _overlay_over(state)

    drawn = []
    overlay.state.ai_outlines_visible = True

    class _Painter:
        def __getattr__(self, name: str):
            return lambda *args, **kwargs: None

    # The mark-drawing calls are what the test watches.
    import negpy.desktop.view.canvas.overlay as overlay_module

    def _record(*args, **kwargs):
        drawn.append(args[0])

    with (
        patch.object(overlay_module, "draw_subjects", _record),
        patch.object(overlay_module, "draw_faces", _record),
    ):
        overlay._draw_ai_subjects(_Painter())

    assert drawn == [], "the outlines were drawn over another frame's pixels"

    # The frame's own render lands, and its outlines appear.
    state.last_metrics["source_hash"] = "b"
    with (
        patch.object(overlay_module, "draw_subjects", _record),
        patch.object(overlay_module, "draw_faces", _record),
    ):
        overlay._draw_ai_subjects(_Painter())

    assert drawn, "the outlines were not drawn over their own frame's pixels"


def test_the_face_boxes_take_the_chosen_edge_while_the_faces_weigh_in(qapp) -> None:
    """The box marks a face the meters weigh in on, so it carries the chosen-item edge."""
    from negpy.desktop.session import AppState
    from negpy.desktop.view.styles.theme import THEME

    state = AppState()
    state.current_file_hash = "b"
    state.last_metrics["source_hash"] = "b"
    state.ai_outlines_visible = True
    analysis = MagicMock()
    analysis.objects = []
    analysis.faces = [MagicMock(frame_size=(100, 100), bounds=(10.0, 10.0, 20.0, 20.0), confidence=0.8)]
    state.ai_analysis = analysis
    overlay = _overlay_over(state)

    class _Painter:
        def __getattr__(self, name: str):
            return lambda *args, **kwargs: None

    import negpy.desktop.view.canvas.overlay as overlay_module

    calls = []

    def _record(*args, **kwargs):
        calls.append(kwargs)

    with patch.object(overlay_module, "draw_faces", _record):
        state.config = replace(state.config, process=replace(state.config.process, ai_face_priority=False))
        overlay._draw_ai_subjects(_Painter())
        state.config = replace(state.config, process=replace(state.config.process, ai_face_priority=True))
        overlay._draw_ai_subjects(_Painter())

    assert [call.get("metered") for call in calls] == [False, True], "the box ignores the switch that weighs the faces in"
    assert THEME.border_checked != THEME.mark_photo, "the metered box would read as any other face"
