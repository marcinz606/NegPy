"""The AI analysis on the controller: the worker's thread lifecycle and the
analysis the panel shows.
"""

import gc
import sys
import time
from unittest.mock import MagicMock, patch

import numpy as np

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

        assert actions["toggle_ai_recognition"].__self__ is sidebar.enabled_action
        assert actions["analyze_frame"].__self__ is sidebar.analyze_action
    finally:
        _stop(controller)


def test_the_switch_keeps_its_state_and_unlocks_the_analysis() -> None:
    """The switch is the state: the panel reads it back, so it must not reset."""
    from negpy.desktop.view.sidebar.ai import AiSidebar

    controller = _controller()
    try:
        sidebar = AiSidebar(controller)

        sidebar.enabled_action.setChecked(True)

        assert controller.state.ai_recognition_enabled is True

        # A later sync must not switch it back off.
        sidebar.sync_ui()
        assert sidebar.enabled_action.isChecked()
        assert controller.state.ai_recognition_enabled is True

        sidebar.enabled_action.setChecked(False)
        assert controller.state.ai_recognition_enabled is False
    finally:
        _stop(controller)


def test_turning_the_switch_on_recognizes_the_frame_already_open() -> None:
    """The switch recognizes every loaded frame in the background, so the one already open
    is covered by the same run, not by a separate inference on the canvas."""
    from negpy.desktop.view.sidebar.ai import AiSidebar

    controller = _controller()
    try:
        sidebar = AiSidebar(controller)
        with patch.object(controller, "request_roll_recognition") as recognize:
            sidebar.enabled_action.setChecked(True)

        recognize.assert_called_once()
        assert controller.state.ai_recognition_enabled is True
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


def test_the_switch_keeps_the_analysis_when_it_goes_off() -> None:
    """Turning the switch off stops the next frame from being recognized. It does not
    throw away what was found: the eye decides whether that is drawn."""
    from negpy.desktop.view.sidebar.ai import AiSidebar

    controller = _controller()
    try:
        sidebar = AiSidebar(controller)
        with patch.object(controller, "analyze_frame"):
            sidebar.enabled_action.setChecked(True)
        controller.state.ai_analysis = MagicMock()

        sidebar.enabled_action.setChecked(False)

        assert controller.state.ai_analysis is not None
        assert controller.state.ai_recognition_enabled is False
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
    """The analysis is manual: one click runs it, and no switch stands in the way."""
    from negpy.desktop.view.sidebar.ai import AiSidebar

    controller = _controller()
    try:
        sidebar = AiSidebar(controller)
        assert sidebar.analyze_action.isEnabled()

        controller.state.ai_analysis_running = True
        sidebar.sync_ui()
        assert not sidebar.analyze_action.isEnabled()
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
