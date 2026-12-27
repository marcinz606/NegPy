from PyQt6.QtCore import QEvent, QPointF, QRectF, Qt
from PyQt6.QtGui import QMouseEvent

from negpy.desktop.session import AppState, ToolMode
from negpy.desktop.view.canvas.overlay import CanvasOverlay
from negpy.services.view.coordinate_mapping import CoordinateMapping


def _mouse_event(kind: QEvent.Type, pos: QPointF, buttons=Qt.MouseButton.LeftButton) -> QMouseEvent:
    return QMouseEvent(kind, pos, Qt.MouseButton.LeftButton, buttons, Qt.KeyboardModifier.NoModifier)


def _overlay_with_view() -> CanvasOverlay:
    overlay = CanvasOverlay(AppState())
    overlay._view_rect = QRectF(0, 0, 100, 100)
    return overlay


def test_enter_finishes_scratch_polyline() -> None:
    overlay = _overlay_with_view()
    overlay.set_tool_mode(ToolMode.SCRATCH_PICK)
    overlay._scratch_pts = [QPointF(10, 10), QPointF(40, 40)]

    emitted = []
    overlay.scratch_completed.connect(emitted.append)
    overlay._finish_draw_if_active()

    assert len(emitted) == 1
    assert len(emitted[0]) == 2
    assert overlay._scratch_pts == []


def test_enter_finishes_lasso_polygon() -> None:
    overlay = _overlay_with_view()
    overlay.set_tool_mode(ToolMode.LOCAL_DRAW)
    overlay._lasso_drawing = True
    overlay._lasso_pts = [QPointF(10, 10), QPointF(40, 10), QPointF(25, 40)]

    emitted = []
    overlay.local_mask_created.connect(lambda _shape, pts: emitted.append(pts))
    overlay._finish_draw_if_active()

    assert len(emitted) == 1
    assert len(emitted[0]) == 3
    assert overlay._lasso_drawing is False


def test_enter_ignores_incomplete_lasso() -> None:
    overlay = _overlay_with_view()
    overlay.set_tool_mode(ToolMode.LOCAL_DRAW)
    overlay._lasso_drawing = True
    overlay._lasso_pts = [QPointF(10, 10), QPointF(40, 10)]

    emitted = []
    overlay.local_mask_created.connect(lambda _shape, pts: emitted.append(pts))
    overlay._finish_draw_if_active()

    # Two points can't close a polygon — keep drawing instead of wiping them.
    assert emitted == []
    assert overlay._lasso_drawing is True
    assert len(overlay._lasso_pts) == 2


def test_inflight_points_track_view_rect_change() -> None:
    # Zoom/pan while drawing must keep placed points pinned to the image, not the screen.
    overlay = _overlay_with_view()  # old rect (0,0,100,100)
    overlay._lasso_pts = [QPointF(25, 25), QPointF(75, 50)]
    overlay._scratch_pts = [QPointF(50, 50)]
    old = QRectF(0, 0, 100, 100)
    overlay._view_rect = QRectF(50, 50, 200, 200)  # new zoomed/panned rect
    overlay._remap_inflight_points(old, overlay._view_rect)
    # (25,25) sits at viewport-norm (0.25,0.25) -> 50 + 0.25*200 = 100
    assert overlay._lasso_pts[0] == QPointF(100, 100)
    assert overlay._lasso_pts[1] == QPointF(200, 150)
    assert overlay._scratch_pts[0] == QPointF(150, 150)


def test_enter_noop_without_active_draw() -> None:
    overlay = _overlay_with_view()
    overlay.set_tool_mode(ToolMode.DUST_PICK)

    emitted = []
    overlay.scratch_completed.connect(emitted.append)
    overlay.local_mask_created.connect(lambda _shape, pts: emitted.append(pts))
    overlay._finish_draw_if_active()

    assert emitted == []


def test_enter_confirms_crop() -> None:
    overlay = _overlay_with_view()
    overlay.set_tool_mode(ToolMode.CROP_MANUAL)

    confirmed = []
    overlay.crop_confirmed.connect(lambda: confirmed.append(True))
    overlay._finish_draw_if_active()

    assert confirmed == [True]


def test_enter_confirms_the_analysis_region() -> None:
    overlay = _overlay_with_view()
    overlay.set_tool_mode(ToolMode.ANALYSIS_DRAW)

    confirmed = []
    overlay.analysis_confirmed.connect(lambda: confirmed.append(True))
    overlay._finish_draw_if_active()

    assert confirmed == [True]


def test_esc_ends_a_held_crop_drag_and_lets_the_tool_revert() -> None:
    overlay = _overlay_with_view()
    overlay.set_tool_mode(ToolMode.CROP_MANUAL)
    overlay._crop_drag_mode = "move"

    assert overlay.cancel_in_progress() is False
    assert overlay._crop_drag_mode is None


def _overlay_with_parent() -> CanvasOverlay:
    """Overlay whose move/release paths (which consult parent()._is_panning) work."""
    from PyQt6.QtWidgets import QWidget

    parent = QWidget()
    parent._is_panning = False
    overlay = CanvasOverlay(AppState(), parent)
    overlay._view_rect = QRectF(0, 0, 100, 100)
    overlay._test_parent = parent  # keep the parent alive for the overlay's lifetime
    return overlay


def test_heal_click_places_single_spot() -> None:
    overlay = _overlay_with_parent()
    overlay.set_tool_mode(ToolMode.DUST_PICK)

    clicks: list = []
    strokes: list = []
    overlay.clicked.connect(lambda x, y: clicks.append((x, y)))
    overlay.scratch_completed.connect(strokes.append)

    overlay.mousePressEvent(_mouse_event(QEvent.Type.MouseButtonPress, QPointF(30, 30)))
    overlay.mouseReleaseEvent(_mouse_event(QEvent.Type.MouseButtonRelease, QPointF(30, 30), Qt.MouseButton.NoButton))

    assert strokes == []
    assert len(clicks) == 1
    assert abs(clicks[0][0] - 0.3) < 1e-6 and abs(clicks[0][1] - 0.3) < 1e-6


def test_heal_drag_paints_continuous_stroke() -> None:
    overlay = _overlay_with_parent()
    overlay.set_tool_mode(ToolMode.DUST_PICK)

    clicks: list = []
    strokes: list = []
    overlay.clicked.connect(lambda x, y: clicks.append((x, y)))
    overlay.scratch_completed.connect(strokes.append)

    overlay.mousePressEvent(_mouse_event(QEvent.Type.MouseButtonPress, QPointF(10, 10)))
    for p in (QPointF(30, 30), QPointF(60, 60)):
        overlay.mouseMoveEvent(_mouse_event(QEvent.Type.MouseMove, p))
    overlay.mouseReleaseEvent(_mouse_event(QEvent.Type.MouseButtonRelease, QPointF(90, 90), Qt.MouseButton.NoButton))

    assert clicks == []
    assert len(strokes) == 1
    assert len(strokes[0]) >= 3  # press + drag samples + release point
    assert overlay._heal_drag_pts == []


def test_heal_drag_outside_image_is_ignored() -> None:
    overlay = _overlay_with_parent()
    overlay.set_tool_mode(ToolMode.DUST_PICK)

    clicks: list = []
    overlay.clicked.connect(lambda x, y: clicks.append((x, y)))
    overlay.mousePressEvent(_mouse_event(QEvent.Type.MouseButtonPress, QPointF(150, 150)))
    overlay.mouseReleaseEvent(_mouse_event(QEvent.Type.MouseButtonRelease, QPointF(150, 150), Qt.MouseButton.NoButton))

    assert clicks == []
    assert overlay._heal_drag_pts == []


def test_esc_ladder_first_clears_points_then_nothing() -> None:
    overlay = _overlay_with_view()
    overlay.set_tool_mode(ToolMode.SCRATCH_PICK)
    overlay._scratch_pts = [QPointF(10, 10), QPointF(40, 40)]

    assert overlay.cancel_in_progress() is True
    assert overlay._scratch_pts == []
    # Second rung: nothing left in progress — caller exits the tool instead.
    assert overlay.cancel_in_progress() is False


def test_esc_ladder_clears_straighten_line() -> None:
    overlay = _overlay_with_view()
    overlay.set_tool_mode(ToolMode.STRAIGHTEN)
    overlay._straighten_p1 = QPointF(10, 10)
    overlay._straighten_p2 = QPointF(90, 12)

    assert overlay.cancel_in_progress() is True
    assert overlay._straighten_p1 is None


def test_keystone_lines_classify_by_direction_and_position() -> None:
    overlay = _overlay_with_view()

    assert overlay._classify_keystone_edge(QPointF(10, 20), QPointF(10, 80)) == "left"
    assert overlay._classify_keystone_edge(QPointF(90, 20), QPointF(90, 80)) == "right"
    assert overlay._classify_keystone_edge(QPointF(20, 10), QPointF(80, 10)) == "top"
    assert overlay._classify_keystone_edge(QPointF(20, 90), QPointF(80, 90)) == "bottom"


def test_keystone_line_drag_emits_raw_points_and_keeps_tool_active() -> None:
    overlay = _overlay_with_parent()
    overlay.set_tool_mode(ToolMode.KEYSTONE_LINES)
    overlay.state.last_metrics["uv_grid"] = CoordinateMapping.create_uv_grid(100, 100, 0, 0.0)
    emitted = []
    overlay.keystone_line_marked.connect(lambda *args: emitted.append(args))

    overlay.mousePressEvent(_mouse_event(QEvent.Type.MouseButtonPress, QPointF(10, 10)))
    overlay.mouseMoveEvent(_mouse_event(QEvent.Type.MouseMove, QPointF(10, 90)))
    overlay.mouseReleaseEvent(_mouse_event(QEvent.Type.MouseButtonRelease, QPointF(10, 90), Qt.MouseButton.NoButton))

    assert len(emitted) == 1
    edge, nx1, ny1, nx2, ny2 = emitted[0]
    assert edge == "left"
    assert all(abs(actual - expected) < 0.02 for actual, expected in zip((nx1, ny1, nx2, ny2), (0.1, 0.1, 0.1, 0.9)))
    assert overlay._tool_mode == ToolMode.KEYSTONE_LINES
    assert "left" in overlay._keystone_lines


def test_keystone_line_cancel_preserves_marks_until_tool_exit() -> None:
    overlay = _overlay_with_view()
    overlay.set_tool_mode(ToolMode.KEYSTONE_LINES)
    overlay._keystone_lines["left"] = (QPointF(10, 20), QPointF(10, 80))
    overlay._keystone_draw_p1 = QPointF(20, 20)
    overlay._keystone_draw_p2 = QPointF(40, 40)

    assert overlay.cancel_in_progress() is True
    assert overlay._keystone_draw_p1 is None
    assert "left" in overlay._keystone_lines

    overlay.set_tool_mode(ToolMode.NONE)
    assert overlay._keystone_lines == {}


def test_clear_keystone_lines_preserves_active_tool() -> None:
    overlay = _overlay_with_view()
    overlay.set_tool_mode(ToolMode.KEYSTONE_LINES)
    overlay._keystone_lines["left"] = (QPointF(10, 20), QPointF(10, 80))

    overlay.clear_keystone_lines()

    assert overlay._keystone_lines == {}
    assert overlay._tool_mode == ToolMode.KEYSTONE_LINES


def test_keystone_lines_remap_when_view_rect_changes() -> None:
    overlay = _overlay_with_view()
    overlay._keystone_lines["left"] = (QPointF(25, 25), QPointF(25, 75))
    old = QRectF(0, 0, 100, 100)
    overlay._view_rect = QRectF(50, 50, 200, 200)

    overlay._remap_inflight_points(old, overlay._view_rect)

    assert overlay._keystone_lines["left"] == (QPointF(100, 100), QPointF(100, 200))


def test_context_cancel_two_stage() -> None:
    from unittest.mock import MagicMock

    from negpy.desktop.view.keyboard_shortcuts import _context_cancel

    controller, window = MagicMock(), MagicMock()
    window.light_table_active.return_value = False
    controller.state.test_strip = False
    controller.state.test_strip_pending = False
    controller.state.pick_better = False
    controller.state.pick_better_pending = False
    controller.state.negative_peek = False
    controller.state.average_peek = False
    controller.state.embedded_peek = False
    controller.state.flatfield_peek = False
    controller.state.export_size_view = False
    controller.state.flat_peek = False
    controller.state.compare_mode = False
    controller.state.grain_focuser = False
    controller.state.zone_arm_target = None
    controller.state.zone_pins = []
    window.canvas.overlay.cancel_in_progress.return_value = True
    _context_cancel(controller, window)
    controller.revert_active_tool.assert_not_called()

    window.canvas.overlay.cancel_in_progress.return_value = False
    _context_cancel(controller, window)
    controller.revert_active_tool.assert_called_once()


def test_context_cancel_dismisses_a_test_strip_before_any_tool() -> None:
    from unittest.mock import MagicMock

    from negpy.desktop.view.keyboard_shortcuts import _context_cancel

    controller, window = MagicMock(), MagicMock()
    window.light_table_active.return_value = False
    controller.state.test_strip_pending = False
    controller.state.negative_peek = False
    controller.state.average_peek = False
    controller.state.embedded_peek = False
    controller.state.flatfield_peek = False
    controller.state.export_size_view = False
    controller.state.flat_peek = False
    controller.state.compare_mode = False
    controller.state.grain_focuser = False
    controller.state.test_strip_expanded = None
    window.canvas.overlay.cancel_in_progress.return_value = True

    controller.state.test_strip = True
    _context_cancel(controller, window)
    controller.toggle_test_strip.assert_called_once_with(force=False)
    # The strip owns the canvas while up, so nothing below it sees the key.
    window.canvas.overlay.cancel_in_progress.assert_not_called()
    controller.revert_active_tool.assert_not_called()

    # A strip still printing is dismissable too.
    controller.reset_mock()
    controller.state.test_strip = False
    controller.state.test_strip_pending = True
    _context_cancel(controller, window)
    controller.toggle_test_strip.assert_called_once_with(force=False)


def test_context_cancel_closes_the_grain_focuser_before_any_tool() -> None:
    from unittest.mock import MagicMock

    from negpy.desktop.view.keyboard_shortcuts import _context_cancel

    controller, window = MagicMock(), MagicMock()
    window.light_table_active.return_value = False
    controller.state.test_strip = False
    controller.state.test_strip_pending = False
    controller.state.pick_better = False
    controller.state.pick_better_pending = False
    controller.state.negative_peek = False
    controller.state.average_peek = False
    controller.state.embedded_peek = False
    controller.state.flatfield_peek = False
    controller.state.export_size_view = False
    controller.state.flat_peek = False
    controller.state.compare_mode = False
    controller.state.grain_focuser = True
    window.canvas.overlay.cancel_in_progress.return_value = True

    _context_cancel(controller, window)
    controller.toggle_grain_focuser.assert_called_once_with(force=False)
    window.canvas.overlay.cancel_in_progress.assert_not_called()
    controller.revert_active_tool.assert_not_called()


def _crop_overlay(rect=(0.2, 0.2, 0.8, 0.8)) -> CanvasOverlay:
    overlay = _overlay_with_parent()
    overlay.set_tool_mode(ToolMode.CROP_MANUAL)
    overlay._crop_rect_norm = rect
    return overlay


def test_stray_click_outside_crop_keeps_rect() -> None:
    overlay = _crop_overlay()
    emitted: list = []
    overlay.crop_rect_changed.connect(lambda *a: emitted.append(a))

    overlay.mousePressEvent(_mouse_event(QEvent.Type.MouseButtonPress, QPointF(5, 5)))
    overlay.mouseMoveEvent(_mouse_event(QEvent.Type.MouseMove, QPointF(10, 8)))  # < slop
    overlay.mouseReleaseEvent(_mouse_event(QEvent.Type.MouseButtonRelease, QPointF(10, 8), Qt.MouseButton.NoButton))

    assert emitted == []
    assert overlay._crop_rect_norm == (0.2, 0.2, 0.8, 0.8)
    assert overlay._crop_drag_mode is None


def test_drag_outside_crop_redraws_past_slop() -> None:
    overlay = _crop_overlay()
    emitted: list = []
    overlay.crop_rect_changed.connect(lambda *a: emitted.append(a))

    overlay.mousePressEvent(_mouse_event(QEvent.Type.MouseButtonPress, QPointF(5, 5)))
    overlay.mouseMoveEvent(_mouse_event(QEvent.Type.MouseMove, QPointF(60, 60)))
    overlay.mouseReleaseEvent(_mouse_event(QEvent.Type.MouseButtonRelease, QPointF(60, 60), Qt.MouseButton.NoButton))

    assert len(emitted) == 1
    x1, y1, x2, y2, _final = emitted[0]
    assert abs(x1 - 0.05) < 0.02 and abs(x2 - 0.6) < 0.02


def test_fresh_crop_draw_keeps_immediate_feel() -> None:
    overlay = _crop_overlay(rect=None)
    overlay._crop_rect_norm = None
    emitted: list = []
    overlay.crop_rect_changed.connect(lambda *a: emitted.append(a))

    overlay.mousePressEvent(_mouse_event(QEvent.Type.MouseButtonPress, QPointF(10, 10)))
    assert overlay._crop_draw_armed is True
    overlay.mouseMoveEvent(_mouse_event(QEvent.Type.MouseMove, QPointF(20, 20)))
    overlay.mouseReleaseEvent(_mouse_event(QEvent.Type.MouseButtonRelease, QPointF(20, 20), Qt.MouseButton.NoButton))

    assert len(emitted) == 1


def test_context_cancel_leaves_a_view_that_owns_the_canvas_before_any_tool() -> None:
    """A peek and the split are views the user is inside, so Esc is how you get out: the
    toggle that opened one sits in a toolbar the user has to go back and find."""
    from unittest.mock import MagicMock

    from negpy.desktop.view.keyboard_shortcuts import _context_cancel

    def _fixture():
        controller, window = MagicMock(), MagicMock()
        window.light_table_active.return_value = False
        controller.state.test_strip = False
        controller.state.test_strip_pending = False
        controller.state.test_strip_expanded = None
        controller.state.pick_better = False
        controller.state.pick_better_pending = False
        controller.state.negative_peek = False
        controller.state.average_peek = False
        controller.state.embedded_peek = False
        controller.state.flatfield_peek = False
        controller.state.export_size_view = False
        controller.state.flat_peek = False
        controller.state.compare_mode = False
        controller.state.grain_focuser = False
        window.canvas.overlay.cancel_in_progress.return_value = True
        return controller, window

    controller, window = _fixture()
    controller.state.negative_peek = True
    _context_cancel(controller, window)
    controller.toggle_negative_peek.assert_called_once_with(force=False)
    window.canvas.overlay.cancel_in_progress.assert_not_called()
    controller.revert_active_tool.assert_not_called()

    controller, window = _fixture()
    controller.state.embedded_peek = True
    controller.state.flatfield_peek = False
    controller.state.export_size_view = False
    _context_cancel(controller, window)
    controller.toggle_embedded_peek.assert_called_once_with(force=False)
    controller.revert_active_tool.assert_not_called()

    controller, window = _fixture()
    controller.state.flat_peek = True
    _context_cancel(controller, window)
    controller.toggle_flat_peek.assert_called_once_with(force=False)
    controller.revert_active_tool.assert_not_called()

    controller, window = _fixture()
    controller.state.compare_mode = True
    _context_cancel(controller, window)
    controller.toggle_compare.assert_called_once_with()
    controller.revert_active_tool.assert_not_called()

    # The strip still outranks them: it is the one that replaces the frame entirely.
    controller, window = _fixture()
    controller.state.test_strip = True
    controller.state.negative_peek = True
    _context_cancel(controller, window)
    controller.toggle_test_strip.assert_called_once_with(force=False)
    controller.toggle_negative_peek.assert_not_called()


def test_a_region_drag_on_a_slide_commits_the_analysis_rect() -> None:
    from dataclasses import replace

    from negpy.features.process.models import ProcessMode

    overlay = _overlay_with_parent()
    cfg = overlay.state.config
    overlay.state.config = replace(cfg, process=replace(cfg.process, process_mode=ProcessMode.E6))
    overlay.set_tool_mode(ToolMode.ANALYSIS_DRAW)

    rects: list = []
    overlay.analysis_rect_changed.connect(lambda *args: rects.append(args))
    overlay.mousePressEvent(_mouse_event(QEvent.Type.MouseButtonPress, QPointF(20, 30)))
    overlay.mouseMoveEvent(_mouse_event(QEvent.Type.MouseMove, QPointF(60, 70)))
    overlay.mouseReleaseEvent(_mouse_event(QEvent.Type.MouseButtonRelease, QPointF(60, 70), Qt.MouseButton.NoButton))

    x1, y1, x2, y2, persist = rects[-1]
    assert persist
    assert all(abs(a - b) < 1e-6 for a, b in zip((x1, y1, x2, y2), (0.2, 0.3, 0.6, 0.7)))
    assert overlay._analysis_rect_screen() is not None
