"""The AI analysis on the controller: the worker's thread lifecycle and the
analysis the panel shows.
"""

import gc
import sys
import time
from dataclasses import replace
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
