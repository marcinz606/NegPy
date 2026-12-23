from dataclasses import replace
from unittest.mock import MagicMock, patch

import numpy as np
from PyQt6.QtCore import QEvent, QPointF, QRectF, Qt
from PyQt6.QtGui import QEnterEvent, QImage, QKeyEvent, QMouseEvent, QPainter
from PyQt6.QtWidgets import QApplication, QDockWidget, QDoubleSpinBox, QLineEdit, QMainWindow, QSlider, QVBoxLayout, QWidget

from negpy.desktop.session import RETOUCH_TOOLS, AppState, ToolMode
from negpy.desktop.view.canvas.overlay import CanvasOverlay
from negpy.desktop.view.canvas.widget import ImageCanvas
from negpy.desktop.view.keyboard_shortcuts import RetouchDeleteKeyFilter
from negpy.desktop.view.sidebar.files import FileBrowser


def _uv_grid(h: int = 60, w: int = 80) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.stack([xx / (w - 1), yy / (h - 1)], -1)


def _move_event(pos: QPointF) -> QMouseEvent:
    return QMouseEvent(
        QEvent.Type.MouseMove,
        pos,
        Qt.MouseButton.NoButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )


def _overlay(**retouch_fields) -> CanvasOverlay:
    parent = QWidget()
    parent._is_panning = False  # type: ignore[attr-defined]
    parent._space_pan_held = False  # type: ignore[attr-defined]
    state = AppState()
    state.config = replace(state.config, retouch=replace(state.config.retouch, **retouch_fields))
    state.last_metrics["uv_grid"] = _uv_grid()
    overlay = CanvasOverlay(state, parent)
    overlay.resize(100, 100)
    overlay._view_rect = QRectF(0, 0, 100, 100)
    overlay._test_parent = parent  # type: ignore[attr-defined]
    return overlay


def _paint(overlay: CanvasOverlay) -> QImage:
    img = QImage(100, 100, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(0)
    painter = QPainter(img)
    overlay._draw_placed_heals(painter)
    painter.end()
    return img


def _paint_ui(overlay: CanvasOverlay) -> QImage:
    img = QImage(100, 100, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(0)
    painter = QPainter(img)
    overlay._draw_ui(painter)
    painter.end()
    return img


def test_hover_highlights_repair_clears_on_leave_and_restores_on_enter() -> None:
    stroke = ([[0.3, 0.3], [0.5, 0.3], [0.7, 0.3]], 12.0, 0.0, 0.0)
    overlay = _overlay(manual_heal_strokes=[stroke])
    overlay.set_tool_mode(ToolMode.DUST_PICK)

    at_rest = _paint(overlay)
    assert overlay._hovered_heal is None

    overlay.mouseMoveEvent(_move_event(QPointF(50.0, 30.0)))
    assert overlay._hovered_heal == ("stroke", 0)
    hovered = _paint(overlay)
    assert hovered != at_rest

    overlay.leaveEvent(QEvent(QEvent.Type.Leave))
    assert overlay._hovered_heal is None
    assert _paint(overlay) == at_rest

    enter = QEnterEvent(QPointF(50.0, 30.0), QPointF(50.0, 30.0), QPointF(50.0, 30.0))
    overlay.enterEvent(enter)
    assert overlay._hovered_heal == ("stroke", 0)


def test_menu_pin_preserves_hover_across_leave_event() -> None:
    spot = ([[0.4, 0.4]], 10.0, 0.0, 0.0)
    overlay = _overlay(manual_heal_strokes=[spot])
    overlay.set_tool_mode(ToolMode.DUST_PICK)

    overlay.set_menu_pos(QPointF(40.0, 40.0))
    overlay.leaveEvent(QEvent(QEvent.Type.Leave))
    assert overlay._hovered_heal == ("stroke", 0)
    assert overlay.delete_hovered_heal() is False

    overlay.set_menu_pos(None)
    assert overlay._hovered_heal is None


def test_uv_flip_with_unchanged_retouch_config_refreshes_hover_target() -> None:
    left = ([[0.25, 0.5]], 10.0, 0.0, 0.0)
    right = ([[0.75, 0.5]], 10.0, 0.0, 0.0)
    overlay = _overlay(manual_heal_strokes=[left, right])
    overlay.set_tool_mode(ToolMode.DUST_PICK)

    overlay.mouseMoveEvent(_move_event(QPointF(25.0, 50.0)))
    assert overlay._hovered_heal == ("stroke", 0)
    _paint(overlay)

    # Flip uv_grid horizontally without changing RetouchConfig or _view_rect.
    overlay.state.last_metrics["uv_grid"] = np.ascontiguousarray(_uv_grid()[:, ::-1])
    _paint(overlay)
    assert overlay._hovered_heal == ("stroke", 1)


def test_curved_catmull_rom_stroke_hits_rendered_arc_not_raw_chord() -> None:
    # Control points form a cap whose middle span bows well below y=50 under Catmull-Rom.
    curved = ([[0.0, 0.0], [0.3, 0.5], [0.7, 0.5], [1.0, 0.0]], 4.0, 0.0, 0.0)
    overlay = _overlay(manual_heal_strokes=[curved])
    overlay.resize(300, 300)
    overlay._view_rect = QRectF(0, 0, 300, 300)
    overlay.set_tool_mode(ToolMode.DUST_PICK)

    entries = overlay._placed_heal_geometry(overlay.state.config.retouch, overlay.state.last_metrics["uv_grid"])
    pts = entries[0][3]
    apex_y = max(p.y() for p in pts)
    assert apex_y > 165.0
    sample = next(p for p in pts if 110.0 <= p.x() <= 130.0)
    assert overlay.heal_hit_test(sample) == ("stroke", 0)
    assert overlay.heal_hit_test(QPointF(sample.x(), 140.0)) is None


def test_spots_and_strokes_share_uniform_pin_at_rest_and_reveal_capsule_on_hover() -> None:
    spot = ([[0.5, 0.5]], 24.0, 0.0, 0.0)
    stroke = ([[0.1, 0.5], [0.5, 0.5], [0.9, 0.5]], 12.0, 0.0, 0.0)
    clone = ([[0.5, 0.5]], 24.0, 0.1, 0.1, 1.0, 0.5, True)
    spot_overlay = _overlay(manual_heal_strokes=[spot])
    stroke_overlay = _overlay(manual_heal_strokes=[stroke])
    clone_overlay = _overlay(clone_strokes=[clone])
    for ov in (spot_overlay, stroke_overlay, clone_overlay):
        ov.state.last_metrics["uv_grid"] = _uv_grid(61, 81)
        ov.set_tool_mode(ToolMode.DUST_PICK)

    spot_rest = _paint(spot_overlay)
    stroke_rest = _paint(stroke_overlay)
    clone_rest = _paint(clone_overlay)
    assert spot_rest == stroke_rest
    assert clone_rest != spot_rest
    assert stroke_rest.pixel(15, 50) == 0
    assert stroke_rest.pixel(50, 50) != 0
    # Standalone -45° nib has no surrounding circle on the orthogonal (-6, -6) diagonal.
    assert stroke_rest.pixel(44, 44) == 0
    assert clone_rest.pixel(44, 44) == 0

    stroke_overlay.mouseMoveEvent(_move_event(QPointF(15.0, 50.0)))
    assert stroke_overlay._hovered_heal == ("stroke", 0)
    stroke_hovered = _paint(stroke_overlay)
    assert stroke_hovered.pixel(15, 50) != 0

    # Resting pins hide while painting a stroke.
    stroke_overlay._heal_drag_pts = [QPointF(10.0, 10.0), QPointF(30.0, 10.0)]
    assert _paint(stroke_overlay).pixel(50, 50) == 0


def test_pin_hit_radius_prioritizes_small_spot_over_wide_overlapping_stroke() -> None:
    wide = ([[0.1, 0.5], [0.9, 0.5]], 64.0, 0.0, 0.0)
    tiny_spot = ([[0.3, 0.52]], 2.0, 0.0, 0.0)
    overlay = _overlay(manual_heal_strokes=[wide, tiny_spot])
    overlay.set_tool_mode(ToolMode.DUST_PICK)

    assert overlay.heal_hit_test(QPointF(30.0, 52.0)) == ("stroke", 1)
    assert overlay.heal_hit_test(QPointF(75.0, 50.0)) == ("stroke", 0)


def test_repairs_hide_and_refuse_delete_under_peeks_strips_and_compare_before() -> None:
    left = ([[0.25, 0.5]], 10.0, 0.0, 0.0)
    right = ([[0.75, 0.5]], 10.0, 0.0, 0.0)
    overlay = _overlay(manual_heal_strokes=[left, right])
    overlay.set_tool_mode(ToolMode.DUST_PICK)
    overlay.mouseMoveEvent(_move_event(QPointF(25.0, 50.0)))
    assert overlay._hovered_heal == ("stroke", 0)

    for flag in ("test_strip", "compare_hold", "negative_peek", "flat_peek", "flatfield_peek", "embedded_peek"):
        setattr(overlay.state, flag, True)
        assert overlay.retouch_hit_at(QPointF(25.0, 50.0)) is None
        assert overlay.delete_hovered_heal() is False
        setattr(overlay.state, flag, False)

    # Compare split: left half (x < 50) is BEFORE, right half (x >= 50) is AFTER.
    overlay.state.compare_mode = True
    overlay.state.compare_split = 0.5
    overlay.state.compare_before = np.zeros((10, 10, 3), dtype=np.float32)
    assert overlay.retouch_hit_at(QPointF(25.0, 50.0)) is None
    assert overlay.delete_hovered_heal() is False

    overlay.mouseMoveEvent(_move_event(QPointF(75.0, 50.0)))
    assert overlay._hovered_heal == ("stroke", 1)
    overlay.state.compare_mode = False

    # IR dust overlay draws underneath placed heals so hover highlight remains visible.
    overlay.state.dust_overlay_mode = "ir"
    overlay.state.preview_ir = np.full((20, 20), 0.5, dtype=np.float32)
    overlay.mouseMoveEvent(_move_event(QPointF(25.0, 50.0)))
    with_heals = _paint_ui(overlay)
    overlay.state.config = replace(overlay.state.config, retouch=replace(overlay.state.config.retouch, manual_heal_strokes=[]))
    ir_only = _paint_ui(overlay)
    assert with_heals != ir_only


def test_hit_test_and_paint_clip_to_content_rect_inside_print_border() -> None:
    edge_spot = ([[0.02, 0.5]], 24.0, 0.0, 0.0)
    overlay = _overlay(manual_heal_strokes=[edge_spot])
    overlay._content_rect = (20, 20, 60, 60)
    overlay._current_size = (100, 100)
    overlay.set_tool_mode(ToolMode.DUST_PICK)

    # Border area outside _content_view_rect() neither hits nor receives painted bleed.
    assert overlay.heal_hit_test(QPointF(18.0, 50.0)) is None
    painted = _paint(overlay)
    assert painted.pixel(15, 50) == 0


def test_space_pan_suppresses_hover_and_delete() -> None:
    spot = ([[0.5, 0.5]], 10.0, 0.0, 0.0)
    overlay = _overlay(manual_heal_strokes=[spot])
    overlay.set_tool_mode(ToolMode.DUST_PICK)
    overlay.mouseMoveEvent(_move_event(QPointF(50.0, 50.0)))
    assert overlay._hovered_heal == ("stroke", 0)

    overlay._test_parent._space_pan_held = True  # type: ignore[attr-defined]
    overlay.sync_retouch_hover()
    assert overlay._hovered_heal is None
    assert overlay.delete_hovered_heal() is False


def test_delete_and_backspace_remove_hovered_repairs_in_stack_order() -> None:
    first = ([[0.4, 0.4]], 10.0, 0.0, 0.0)
    second = ([[0.4, 0.4]], 10.0, 0.0, 0.0)
    overlay = _overlay(manual_heal_strokes=[first, second])
    overlay.set_tool_mode(ToolMode.DUST_PICK)

    deleted: list[tuple[str, int]] = []

    def _apply_delete(kind: str, index: int) -> None:
        deleted.append((kind, index))
        strokes = list(overlay.state.config.retouch.manual_heal_strokes)
        strokes.pop(index)
        overlay.state.config = replace(
            overlay.state.config,
            retouch=replace(overlay.state.config.retouch, manual_heal_strokes=strokes),
        )

    overlay.heal_delete_requested.connect(_apply_delete)
    overlay.mouseMoveEvent(_move_event(QPointF(40.0, 40.0)))
    assert overlay._hovered_heal == ("stroke", 1)

    assert overlay.delete_hovered_heal() is True
    assert deleted == [("stroke", 1)]
    assert overlay._hovered_heal == ("stroke", 0)

    overlay.handle_retouch_backspace()
    assert deleted == [("stroke", 1), ("stroke", 0)]
    assert overlay._hovered_heal is None
    assert overlay.delete_hovered_heal() is False


def test_backspace_undoes_scratch_point_and_suppresses_menu_hit_while_drawing() -> None:
    spot = ([[0.3, 0.3]], 10.0, 0.0, 0.0)
    overlay = _overlay(manual_heal_strokes=[spot])
    overlay.set_tool_mode(ToolMode.SCRATCH_PICK)
    deleted: list[tuple[str, int]] = []
    overlay.heal_delete_requested.connect(lambda k, i: deleted.append((k, i)))

    overlay.mouseMoveEvent(_move_event(QPointF(30.0, 30.0)))
    assert overlay._hovered_heal == ("stroke", 0)

    overlay._scratch_pts = [QPointF(10.0, 10.0), QPointF(30.0, 30.0)]
    assert overlay.retouch_hit_at(QPointF(30.0, 30.0)) is None
    overlay.handle_retouch_backspace()
    assert len(overlay._scratch_pts) == 1
    assert deleted == []

    overlay.handle_retouch_backspace()
    assert overlay._scratch_pts == []
    assert deleted == []
    assert overlay._hovered_heal == ("stroke", 0)

    overlay.handle_retouch_backspace()
    assert deleted == [("stroke", 0)]


def test_key_filter_routes_from_floating_dock_blocks_autorepeat_and_respects_inputs(qapp) -> None:
    win = QMainWindow()
    state = AppState()
    spot1 = ([[0.4, 0.4]], 10.0, 0.0, 0.0)
    spot2 = ([[0.4, 0.4]], 10.0, 0.0, 0.0)
    state.config = replace(state.config, retouch=replace(state.config.retouch, manual_heal_strokes=[spot1, spot2]))
    state.last_metrics["uv_grid"] = _uv_grid()
    state.active_tool = ToolMode.DUST_PICK
    win.state = state  # type: ignore[attr-defined]

    central = QWidget(win)
    layout = QVBoxLayout(central)
    canvas = ImageCanvas(state, central)
    canvas.resize(100, 100)
    canvas.overlay.resize(100, 100)
    canvas.overlay._view_rect = QRectF(0, 0, 100, 100)
    canvas.overlay.set_tool_mode(ToolMode.DUST_PICK)
    slider = QSlider(Qt.Orientation.Horizontal, central)
    line_edit = QLineEdit(central)
    spin = QDoubleSpinBox(central)
    for w in (canvas, slider, line_edit, spin):
        layout.addWidget(w)
    win.setCentralWidget(central)
    win.canvas = canvas  # type: ignore[attr-defined]

    dock = QDockWidget("Controls", win)
    dock.setFloating(True)
    win.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
    win.show()
    dock.show()
    qapp.processEvents()
    canvas.overlay._current_size = (100, 100)
    canvas.overlay.resize(100, 100)
    canvas.overlay._view_rect = QRectF(0, 0, 100, 100)

    deleted: list[tuple[str, int]] = []
    canvas.overlay.heal_delete_requested.connect(lambda k, i: deleted.append((k, i)))
    key_filter = RetouchDeleteKeyFilter(win)
    try:
        with patch.object(QApplication, "activeWindow", return_value=dock), patch.object(QApplication, "focusWidget", return_value=slider):
            # Moving over the canvas does not steal focus from slider, and floating dock still routes Delete.
            canvas.overlay.mouseMoveEvent(_move_event(QPointF(40.0, 40.0)))
            assert canvas.overlay._hovered_heal == ("stroke", 1)

            override = QKeyEvent(QEvent.Type.ShortcutOverride, Qt.Key.Key_Delete, Qt.KeyboardModifier.NoModifier)
            assert key_filter.eventFilter(slider, override) is True
            assert override.isAccepted()

            # Auto-repeat press is swallowed without firing delete.
            repeat = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Delete, Qt.KeyboardModifier.NoModifier, "", True, 1)
            assert key_filter.eventFilter(slider, repeat) is True
            assert deleted == []

            press = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Delete, Qt.KeyboardModifier.NoModifier, "", False, 1)
            assert key_filter.eventFilter(slider, press) is True
            assert deleted == [("stroke", 1)]

        # Focused text and spin inputs keep Delete/Backspace and suppress hover highlight.
        for editor in (line_edit, spin):
            with (
                patch.object(QApplication, "activeWindow", return_value=win),
                patch.object(QApplication, "focusWidget", return_value=editor),
            ):
                canvas.overlay.sync_retouch_hover()
                assert canvas.overlay._hovered_heal is None
                press = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Backspace, Qt.KeyboardModifier.NoModifier)
                assert key_filter.eventFilter(editor, press) is False
    finally:
        key_filter.uninstall()
        dock.close()
        win.close()


def test_hover_delete_works_across_lines_and_clones_only_in_retouch_tools() -> None:
    clone = ([[0.2, 0.2], [0.3, 0.2]], 10.0, 0.1, 0.1, 1.0, 0.5, True)
    line = (0.1, 0.7, 0.9, 0.7, 8.0)
    overlay = _overlay(clone_strokes=[clone], scratch_lines=[line])
    deleted: list[tuple[str, int]] = []
    overlay.heal_delete_requested.connect(lambda k, i: deleted.append((k, i)))

    overlay.set_tool_mode(ToolMode.NONE)
    overlay.mouseMoveEvent(_move_event(QPointF(25.0, 20.0)))
    assert overlay._hovered_heal is None
    assert overlay.delete_hovered_heal() is False

    overlay.set_tool_mode(ToolMode.CLONE)
    overlay.mouseMoveEvent(_move_event(QPointF(25.0, 20.0)))
    assert overlay._hovered_heal == ("clone", 0)
    assert overlay.delete_hovered_heal() is True
    assert deleted == [("clone", 0)]

    overlay.set_tool_mode(ToolMode.SCRATCH_LINE)
    overlay.mouseMoveEvent(_move_event(QPointF(50.0, 70.0)))
    assert overlay._hovered_heal == ("line", 0)
    assert overlay.delete_hovered_heal() is True
    assert deleted == [("clone", 0), ("line", 0)]


def test_canvas_forwards_hover_delete_and_line_menu_to_controller(qapp) -> None:
    state = AppState()
    state.selected_file_idx = 0
    state.last_metrics["uv_grid"] = _uv_grid()
    canvas = ImageCanvas(state)
    controller = MagicMock()
    canvas.set_controller(controller)

    canvas.overlay.heal_delete_requested.emit("stroke", 2)
    controller.delete_heal.assert_called_once_with("stroke", 2)

    canvas.overlay.heal_delete_requested.emit("clone", 1)
    controller.delete_clone.assert_called_once_with(1)

    state.active_tool = ToolMode.SCRATCH_LINE
    called: list = []
    canvas._exec_retouch_menu = lambda pos, gp: called.append((pos, gp))  # type: ignore[method-assign]
    canvas.show_canvas_menu(QPointF(10.0, 10.0), QPointF(10.0, 10.0).toPoint())
    assert len(called) == 1

    # Test strip suppresses the canvas right-click menu.
    state.test_strip = True
    canvas.show_canvas_menu(QPointF(10.0, 10.0), QPointF(10.0, 10.0).toPoint())
    assert len(called) == 1


def test_film_strip_delete_key_never_unloads_frame_during_retouch() -> None:
    dummy = MagicMock(spec=FileBrowser)
    dummy.session = MagicMock()
    state = AppState()
    state.uploaded_files = [{"path": "frame01.tif"}]
    state.selected_file_idx = 0
    dummy.session.state = state

    for mode in RETOUCH_TOOLS:
        state.active_tool = mode
        FileBrowser._on_delete_key(dummy)
        dummy._on_remove_from_menu.assert_not_called()

    state.active_tool = ToolMode.NONE
    FileBrowser._on_delete_key(dummy)
    dummy._on_remove_from_menu.assert_called_once()


def test_hover_recovers_after_full_split_sweep_and_popup_close() -> None:
    right = ([[0.75, 0.5]], 10.0, 0.0, 0.0)
    overlay = _overlay(manual_heal_strokes=[right])
    overlay.set_tool_mode(ToolMode.DUST_PICK)
    overlay.mouseMoveEvent(_move_event(QPointF(75.0, 50.0)))

    overlay.state.compare_mode = True
    overlay.state.compare_before = np.zeros((10, 10, 3), dtype=np.float32)
    overlay.state.compare_split = 0.5
    _paint(overlay)
    assert overlay._hovered_heal == ("stroke", 0)

    overlay.state.compare_split = 1.0
    _paint(overlay)
    assert overlay._hovered_heal is None

    overlay.state.compare_split = 0.5
    _paint(overlay)
    assert overlay._hovered_heal == ("stroke", 0)

    popup = QWidget()
    with patch.object(QApplication, "activePopupWidget", return_value=popup):
        _paint(overlay)
        assert overlay._hovered_heal is None
    _paint(overlay)
    assert overlay._hovered_heal == ("stroke", 0)


def test_ir_overlay_draws_under_crop_tool_and_peeks_block_exclusion_drag() -> None:
    overlay = _overlay(dust_remove=True)
    overlay.state.dust_overlay_mode = "ir"
    overlay.state.preview_ir = np.full((20, 20), 0.5, dtype=np.float32)
    overlay.set_tool_mode(ToolMode.NONE)
    ir_only = _paint_ui(overlay)

    overlay.set_tool_mode(ToolMode.CROP_MANUAL)
    overlay._crop_rect_norm = (0.2, 0.2, 0.8, 0.8)
    with_crop = _paint_ui(overlay)
    assert with_crop != ir_only

    overlay.set_tool_mode(ToolMode.DUST_PICK)
    overlay.state.negative_peek = True
    right_press = QMouseEvent(
        QEvent.Type.MouseButtonPress,
        QPointF(50.0, 50.0),
        Qt.MouseButton.RightButton,
        Qt.MouseButton.RightButton,
        Qt.KeyboardModifier.NoModifier,
    )
    overlay.mousePressEvent(right_press)
    assert overlay._exclude_drag_pts == []


def test_key_filter_uninstalls_cleanly_when_overlay_is_deleted_without_close_event(qapp) -> None:
    from PyQt6 import sip

    win = QMainWindow()
    state = AppState()
    win.state = state  # type: ignore[attr-defined]
    canvas = ImageCanvas(state, win)
    win.setCentralWidget(canvas)
    win.canvas = canvas  # type: ignore[attr-defined]
    key_filter = RetouchDeleteKeyFilter(win)

    sip.delete(canvas)
    # Must not raise RuntimeError on deleted C++ overlay.
    key_filter._on_focus_changed(None, None)
    press = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Delete, Qt.KeyboardModifier.NoModifier)
    assert key_filter.eventFilter(win, press) is False
    sip.delete(win)


def test_brush_circle_contact_triggers_highlight_and_prefers_contained_repair() -> None:
    spot = ([[0.5, 0.5]], 20.0, 0.0, 0.0)
    overlay = _overlay(manual_heal_strokes=[spot], manual_dust_size=12)
    overlay.resize(1600, 1600)
    overlay._view_rect = QRectF(0, 0, 1600, 1600)
    overlay.set_tool_mode(ToolMode.DUST_PICK)

    _kind, _i, center, _pts, repaired_r = overlay._placed_heal_geometry(
        overlay.state.config.retouch, overlay.state.last_metrics["uv_grid"]
    )[0]
    small_brush_r = overlay._brush_screen_radius(12)
    large_brush_r = overlay._brush_screen_radius(36)
    assert repaired_r == 10.0
    assert small_brush_r == 6.0
    assert large_brush_r == 18.0

    # At d = 25 (gap = 15 > small_brush_r = 6): outside brush circle contact.
    overlay.mouseMoveEvent(_move_event(QPointF(center.x() + 25.0, center.y())))
    assert overlay._hovered_heal is None

    # Growing brush size to 36 (large_brush_r = 18 >= gap = 15) lights up on repaint without moving mouse.
    overlay.state.config = replace(
        overlay.state.config,
        retouch=replace(overlay.state.config.retouch, manual_dust_size=36),
    )
    _paint(overlay)
    assert overlay._hovered_heal == ("stroke", 0)

    # Just outside repaired_r (10) + large_brush_r (18) = 28 px clears again; just inside hits.
    overlay.mouseMoveEvent(_move_event(QPointF(center.x() + 28.5, center.y())))
    assert overlay._hovered_heal is None
    overlay.mouseMoveEvent(_move_event(QPointF(center.x() + 27.5, center.y())))
    assert overlay._hovered_heal == ("stroke", 0)

    # When cursor center sits inside a wide stroke while the brush rim grazes a nearby spot,
    # the repair directly under the cursor center wins over the grazed neighbor.
    wide = ([[0.2, 0.5], [0.5, 0.5]], 40.0, 0.0, 0.0)  # radius = 20 px
    nearby = ([[0.52, 0.5]], 4.0, 0.0, 0.0)  # radius = 2 px
    overlay.state.config = replace(
        overlay.state.config,
        retouch=replace(overlay.state.config.retouch, manual_heal_strokes=[wide, nearby], manual_dust_size=40),
    )
    entries = overlay._placed_heal_geometry(overlay.state.config.retouch, overlay.state.last_metrics["uv_grid"])
    wide_end = entries[0][3][-1]
    nearby_pin = entries[1][2]
    probe = QPointF((wide_end.x() + nearby_pin.x()) * 0.5, wide_end.y())
    assert overlay.heal_hit_test(probe) == ("stroke", 0)


def test_retouch_cursor_falls_back_to_arrow_and_stops_line_trace_where_repairs_hide(qapp) -> None:
    state = AppState()
    state.last_metrics["uv_grid"] = _uv_grid()
    canvas = ImageCanvas(state)
    canvas.resize(100, 100)
    overlay = canvas.overlay
    overlay.resize(100, 100)
    overlay._current_size = (100, 100)
    overlay._view_rect = QRectF(0, 0, 100, 100)

    for mode in (ToolMode.DUST_PICK, ToolMode.CLONE):
        canvas.set_tool_mode(mode)
        overlay.mouseMoveEvent(_move_event(QPointF(75.0, 50.0)))
        assert overlay.cursor().shape() == Qt.CursorShape.BlankCursor

        # Compare split BEFORE half (x < 50) shows ArrowCursor; AFTER half restores BlankCursor.
        state.compare_mode = True
        state.compare_split = 0.5
        state.compare_before = np.zeros((10, 10, 3), dtype=np.float32)
        overlay.mouseMoveEvent(_move_event(QPointF(25.0, 50.0)))
        assert overlay.cursor().shape() == Qt.CursorShape.ArrowCursor
        overlay.mouseMoveEvent(_move_event(QPointF(75.0, 50.0)))
        assert overlay.cursor().shape() == Qt.CursorShape.BlankCursor

        # Stationary split sweep onto BEFORE also drops BlankCursor without waiting for mouse move.
        state.compare_split = 1.0
        overlay.refresh_compare()
        assert overlay.cursor().shape() == Qt.CursorShape.ArrowCursor
        state.compare_mode = False
        overlay.refresh_compare()
        assert overlay.cursor().shape() == Qt.CursorShape.BlankCursor

        # Compare hold and peeks fall back to ArrowCursor and restore BlankCursor on exit.
        state.compare_hold = True
        overlay.on_compare_hold_changed()
        assert overlay.cursor().shape() == Qt.CursorShape.ArrowCursor
        state.compare_hold = False
        overlay.on_compare_hold_changed()
        assert overlay.cursor().shape() == Qt.CursorShape.BlankCursor

        for flag in ("negative_peek", "flat_peek", "flatfield_peek", "embedded_peek"):
            setattr(state, flag, True)
            overlay.sync_retouch_hover()
            assert overlay.cursor().shape() == Qt.CursorShape.ArrowCursor
            setattr(state, flag, False)
            overlay.sync_retouch_hover()
            assert overlay.cursor().shape() == Qt.CursorShape.BlankCursor

        # Test strip keeps its patch-picker cursor over cells and ArrowCursor when expanded.
        state.test_strip = True
        state.test_strip_mosaic = np.zeros((80, 80, 3), dtype=np.float32)
        overlay.on_test_strip_changed()
        assert overlay.cursor().shape() == Qt.CursorShape.PointingHandCursor
        state.test_strip_expanded = 0
        overlay.mouseMoveEvent(_move_event(QPointF(50.0, 50.0)))
        assert overlay.cursor().shape() == Qt.CursorShape.ArrowCursor
        state.test_strip_expanded = None
        state.test_strip = False
        overlay.on_test_strip_changed()
        assert overlay.cursor().shape() == Qt.CursorShape.BlankCursor

    # SCRATCH_LINE skips CrossCursor and stops/clears line-hover tracing wherever repairs hide.
    canvas.set_tool_mode(ToolMode.SCRATCH_LINE)
    overlay.mouseMoveEvent(_move_event(QPointF(75.0, 50.0)))
    assert overlay.cursor().shape() == Qt.CursorShape.CrossCursor
    assert overlay._line_hover_timer.isActive()
    overlay._line_hover = (0.1, 0.5, 0.9, 0.5, 4.0)

    state.compare_mode = True
    state.compare_split = 0.5
    state.compare_before = np.zeros((10, 10, 3), dtype=np.float32)
    overlay.mouseMoveEvent(_move_event(QPointF(25.0, 50.0)))
    assert overlay.cursor().shape() == Qt.CursorShape.ArrowCursor
    assert not overlay._line_hover_timer.isActive()
    assert overlay._line_hover_pos is None
    assert overlay._line_hover is None
    state.compare_mode = False
    overlay.refresh_compare()


def test_hovered_nib_ferrule_uses_warn_amber_not_edited_dot_token() -> None:
    import inspect
    from PyQt6.QtGui import QColor
    from negpy.desktop.view.styles.theme import THEME

    spot = ([[0.5, 0.5]], 12.0, 0.0, 0.0)
    overlay = _overlay(manual_heal_strokes=[spot])
    assert "mark_edited" not in inspect.getsource(overlay._draw_retouch_pin_badge)

    img = QImage(40, 40, QImage.Format.Format_ARGB32)
    img.fill(0)
    painter = QPainter(img)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
    overlay._draw_retouch_pin_badge(painter, QPointF(20.0, 20.0), is_clone=False, hovered=True)
    painter.end()

    amber = QColor(THEME.warn_amber).rgb()
    pixels = {img.pixel(x, y) for x in range(img.width()) for y in range(img.height())}
    assert amber in pixels


def test_stationary_zoom_pan_resize_and_crop_preview_keep_cursor_and_reticle_in_parity(qapp) -> None:
    state = AppState()
    state.original_res = (60, 80)
    state.config = replace(state.config, retouch=replace(state.config.retouch, manual_dust_size=120))
    state.last_metrics["uv_grid"] = _uv_grid()
    canvas = ImageCanvas(state)
    canvas.fit_margin = 0.0
    canvas.overlay.fit_margin = 0.0
    canvas.resize(100, 100)
    overlay = canvas.overlay
    overlay.resize(100, 100)
    overlay._current_size = (100, 50)
    overlay._recalc_view_rect()  # y in [25, 75] at zoom 1.0

    for mode, picking in ((ToolMode.DUST_PICK, False), (ToolMode.CLONE, False), (ToolMode.CLONE, True)):
        state.clone_picking = picking
        state.active_tool = mode
        canvas.set_tool_mode(mode)

        # Zoomed to 2.0, y=15 is inside _view_rect ([0, 100]): BlankCursor + painted reticle.
        overlay.set_transform(2.0, 0.0, 0.0)
        overlay.mouseMoveEvent(_move_event(QPointF(50.0, 15.0)))
        assert overlay.cursor().shape() == Qt.CursorShape.BlankCursor
        assert _paint_ui(overlay).pixel(50, 15) != 0

        # Stationary zoom-out to 1.0 shrinks _view_rect to y in [25, 75]: y=15 is now in margin -> ArrowCursor, blank paint.
        overlay.set_transform(1.0, 0.0, 0.0)
        assert overlay.cursor().shape() == Qt.CursorShape.ArrowCursor
        assert _paint_ui(overlay).pixel(50, 15) == 0

        # Stationary zoom-in back to 2.0 restores BlankCursor + painted reticle.
        overlay.set_transform(2.0, 0.0, 0.0)
        assert overlay.cursor().shape() == Qt.CursorShape.BlankCursor
        assert _paint_ui(overlay).pixel(50, 15) != 0

        # crop_preview_full hides retouch reticle and falls back to ArrowCursor.
        state.last_metrics["crop_preview_full"] = True
        overlay.sync_retouch_hover()
        assert overlay.cursor().shape() == Qt.CursorShape.ArrowCursor
        assert _paint_ui(overlay).pixel(50, 15) == 0
        state.last_metrics["crop_preview_full"] = False
        overlay.sync_retouch_hover()
        assert overlay.cursor().shape() == Qt.CursorShape.BlankCursor

    # SCRATCH_PICK swaps between custom pen-nib BitmapCursor and ArrowCursor on stationary zoom.
    state.active_tool = ToolMode.SCRATCH_PICK
    canvas.set_tool_mode(ToolMode.SCRATCH_PICK)
    overlay.set_transform(2.0, 0.0, 0.0)
    overlay.mouseMoveEvent(_move_event(QPointF(50.0, 15.0)))
    assert overlay.cursor().shape() == Qt.CursorShape.BitmapCursor
    overlay.set_transform(1.0, 0.0, 0.0)
    assert overlay.cursor().shape() == Qt.CursorShape.ArrowCursor

    # SCRATCH_LINE drops CrossCursor on stationary zoom-out, refuses _trace_line_hover on BEFORE, and re-arms on peek exit.
    h, w = 120, 360
    raw = np.full((h, w, 3), 0.45, dtype=np.float32)
    raw[h // 2 : h // 2 + 2, :] = 0.65
    state.preview_raw = raw
    state.active_tool = ToolMode.SCRATCH_LINE
    canvas.set_tool_mode(ToolMode.SCRATCH_LINE)
    overlay.set_transform(2.0, 0.0, 0.0)
    overlay.mouseMoveEvent(_move_event(QPointF(60.0, 50.0)))
    assert overlay.cursor().shape() == Qt.CursorShape.CrossCursor
    assert overlay._line_hover_timer.isActive()

    # Panning compare split or shifting view onto BEFORE blocks pending _trace_line_hover.
    state.compare_mode = True
    state.compare_split = 0.8
    state.compare_before = np.zeros((10, 10, 3), dtype=np.float32)
    overlay._trace_line_hover()
    assert overlay._line_hover is None
    overlay.refresh_compare()
    assert overlay.cursor().shape() == Qt.CursorShape.ArrowCursor
    assert not overlay._line_hover_timer.isActive()

    # Exiting compare split with a stationary pointer re-arms CrossCursor and _line_hover_timer.
    state.compare_mode = False
    overlay.refresh_compare()
    assert overlay.cursor().shape() == Qt.CursorShape.CrossCursor
    assert overlay._line_hover_timer.isActive()


def test_space_pan_middle_pan_and_empty_state_never_leak_blank_cursor_or_paint_strokes(qapp) -> None:
    from negpy.desktop.view.main_window import _EmptyStateOverlay

    state = AppState()
    state.last_metrics["uv_grid"] = _uv_grid()
    canvas = ImageCanvas(state)
    canvas.fit_margin = 0.0
    canvas.overlay.fit_margin = 0.0
    canvas.resize(100, 100)
    overlay = canvas.overlay
    overlay.resize(100, 100)
    overlay._current_size = (100, 100)
    overlay._view_rect = QRectF(0, 0, 100, 100)

    state.active_tool = ToolMode.DUST_PICK
    canvas.set_tool_mode(ToolMode.DUST_PICK)

    # _EmptyStateOverlay above ImageCanvas never inherits BlankCursor.
    empty = _EmptyStateOverlay(canvas)
    assert empty.cursor().shape() == Qt.CursorShape.ArrowCursor
    assert empty.load_btn.cursor().shape() == Qt.CursorShape.ArrowCursor
    empty.hide()

    # 1. Hold Space while pointer is outside ImageCanvas (underMouse() is False), then enter CanvasOverlay.
    canvas.underMouse = lambda: False  # type: ignore[method-assign]
    canvas.set_space_pan_held(True)
    enter = QEnterEvent(QPointF(25.0, 50.0), QPointF(25.0, 50.0), QPointF(25.0, 50.0))
    overlay.enterEvent(enter)
    assert overlay.cursor().shape() == Qt.CursorShape.ClosedHandCursor
    # Brush ring does not paint underneath ClosedHandCursor.
    assert _paint_ui(overlay).pixel(25, 50) == 0

    # 2. Space + left-click at fit zoom (zoom_level == 1.0) does not place a heal spot/stroke.
    clicked: list = []
    overlay.clicked.connect(lambda x, y: clicked.append((x, y)))
    press = QMouseEvent(
        QEvent.Type.MouseButtonPress,
        QPointF(50.0, 50.0),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    release = QMouseEvent(
        QEvent.Type.MouseButtonRelease,
        QPointF(50.0, 50.0),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    overlay.mousePressEvent(press)
    overlay.mouseReleaseEvent(release)
    assert clicked == []
    assert overlay._heal_drag_pts == []

    # 3. Multi-stroke Space + left-drag pan while zoomed > 1.0: releasing button with Space still held keeps ClosedHandCursor.
    canvas.set_zoom(2.0)
    state.negative_peek = True
    overlay.sync_retouch_hover()
    assert overlay.cursor().shape() == Qt.CursorShape.ClosedHandCursor
    overlay.mousePressEvent(press)
    assert canvas._is_panning
    overlay.mouseReleaseEvent(release)
    assert not canvas._is_panning
    assert overlay.cursor().shape() == Qt.CursorShape.ClosedHandCursor

    # 4. Releasing Space mid-drag while left button remains held keeps ClosedHandCursor until button release.
    overlay.mousePressEvent(press)
    assert canvas._is_panning
    canvas.set_space_pan_held(False)
    assert overlay.cursor().shape() == Qt.CursorShape.ClosedHandCursor
    overlay.mouseReleaseEvent(release)
    assert overlay.cursor().shape() == Qt.CursorShape.ArrowCursor  # negative_peek is still True
    state.negative_peek = False
    overlay.sync_retouch_hover()
    assert overlay.cursor().shape() == Qt.CursorShape.BlankCursor

    # 5. Middle-button pan start in SCRATCH_LINE drops overlay CrossCursor immediately and stops _line_hover_timer.
    state.active_tool = ToolMode.SCRATCH_LINE
    canvas.set_tool_mode(ToolMode.SCRATCH_LINE)
    overlay.mouseMoveEvent(_move_event(QPointF(50.0, 50.0)))
    assert overlay.cursor().shape() == Qt.CursorShape.CrossCursor
    assert overlay._line_hover_timer.isActive()
    mid_press = QMouseEvent(
        QEvent.Type.MouseButtonPress,
        QPointF(50.0, 50.0),
        Qt.MouseButton.MiddleButton,
        Qt.MouseButton.MiddleButton,
        Qt.KeyboardModifier.NoModifier,
    )
    mid_release = QMouseEvent(
        QEvent.Type.MouseButtonRelease,
        QPointF(50.0, 50.0),
        Qt.MouseButton.MiddleButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    overlay.mousePressEvent(mid_press)
    assert overlay.cursor().shape() == Qt.CursorShape.ClosedHandCursor
    assert not overlay._line_hover_timer.isActive()
    overlay.mouseReleaseEvent(mid_release)
    assert overlay.cursor().shape() == Qt.CursorShape.CrossCursor


def test_mid_gesture_drags_and_scratch_polyline_respect_compare_split_and_peeks() -> None:
    overlay = _overlay(dust_remove=True, manual_dust_size=12)
    overlay._current_size = (100, 100)
    overlay.set_tool_mode(ToolMode.DUST_PICK)
    overlay.state.compare_mode = True
    overlay.state.compare_split = 0.5
    overlay.state.compare_before = np.zeros((10, 10, 3), dtype=np.float32)

    strokes: list = []
    exclusions: list = []
    overlay.scratch_completed.connect(strokes.append)
    overlay.dust_exclusion_painted.connect(exclusions.append)

    # Heal left-drag from AFTER (x=75) across divider onto BEFORE (x=15) clamps at split (nx >= 0.5).
    overlay.mousePressEvent(
        QMouseEvent(
            QEvent.Type.MouseButtonPress,
            QPointF(75.0, 50.0),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )
    overlay.mouseMoveEvent(
        QMouseEvent(
            QEvent.Type.MouseMove, QPointF(15.0, 50.0), Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
        )
    )
    overlay.mouseReleaseEvent(
        QMouseEvent(
            QEvent.Type.MouseButtonRelease,
            QPointF(15.0, 50.0),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )
    assert len(strokes) == 1
    assert all(nx >= 0.5 - 1e-6 for nx, _ny in strokes[0])

    # Activating a peek mid-drag cancels both heal drag and right-drag exclusion without committing on release.
    overlay.mousePressEvent(
        QMouseEvent(
            QEvent.Type.MouseButtonPress,
            QPointF(75.0, 50.0),
            Qt.MouseButton.RightButton,
            Qt.MouseButton.RightButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )
    overlay.mouseMoveEvent(
        QMouseEvent(
            QEvent.Type.MouseMove, QPointF(90.0, 50.0), Qt.MouseButton.NoButton, Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier
        )
    )
    assert len(overlay._exclude_drag_pts) == 2
    overlay.state.negative_peek = True
    overlay.sync_retouch_hover()
    assert overlay._exclude_drag_pts == []
    assert _paint_ui(overlay).pixel(80, 50) == 0
    overlay.mouseReleaseEvent(
        QMouseEvent(
            QEvent.Type.MouseButtonRelease,
            QPointF(90.0, 50.0),
            Qt.MouseButton.RightButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )
    assert exclusions == []
    overlay.state.negative_peek = False

    # SCRATCH_PICK does not rubber-band onto BEFORE and ignores Enter/Backspace/double-click while hidden.
    strokes.clear()
    overlay.set_tool_mode(ToolMode.SCRATCH_PICK)
    overlay._scratch_pts = [QPointF(70.0, 50.0), QPointF(85.0, 50.0)]
    overlay.mouseMoveEvent(_move_event(QPointF(20.0, 50.0)))
    assert overlay._preview_curve_path(overlay._scratch_pts).boundingRect().left() >= 69.0

    overlay.state.compare_hold = True
    overlay.on_compare_hold_changed()
    overlay.finish_in_progress()
    overlay.handle_retouch_backspace()
    assert len(overlay._scratch_pts) == 2
    assert strokes == []
    overlay.state.compare_hold = False
    overlay.on_compare_hold_changed()
    overlay.finish_in_progress()
    assert len(strokes) == 1


def test_right_panel_group_switch_suspends_and_restores_retouch_tool(qapp) -> None:
    from PyQt6.QtWidgets import QPushButton
    from negpy.desktop.view.keyboard_shortcuts import _toggle_tool_button
    from negpy.desktop.view.sidebar.right_panel import RightPanel

    panel = MagicMock()
    state = AppState(active_tool=ToolMode.DUST_PICK)
    panel.controller.session.state = state
    panel._group_keys = ["library", "roll", "frame", "export"]
    panel._group_buttons = [MagicMock() for _ in panel._group_keys]
    panel._defer_tool_sync = False
    panel._scan_group_index = -1
    panel._active_group = 2
    panel._active_index = 4
    panel._section_tab_index = {"retouch_section": 4, "local_section": 2}
    panel._suspended_tool = None
    panel._sync_suspended_tool = lambda: RightPanel._sync_suspended_tool(panel)
    panel._tool_tab_shows = lambda tool: RightPanel._tool_tab_shows(panel, tool)
    panel._on_light_table = lambda: False
    panel.controller.cancel_active_tool.side_effect = lambda: setattr(state, "active_tool", ToolMode.NONE)
    panel.controller.set_active_tool.side_effect = lambda m: setattr(state, "active_tool", m)

    # Leaving Frame -> Library suspends DUST_PICK and clears active_tool to NONE.
    RightPanel._switch_group(panel, 0)
    assert state.active_tool == ToolMode.NONE
    assert panel._suspended_tool == ToolMode.DUST_PICK

    # Returning Library -> Frame (still on Finish sub-tab) restores DUST_PICK.
    RightPanel._switch_group(panel, 2)
    assert state.active_tool == ToolMode.DUST_PICK
    assert panel._suspended_tool is None

    # Pressing a suspended retouch tool's shortcut from another tab does not double-toggle it back off.
    btn = QPushButton("Heal")
    btn.setCheckable(True)
    win = MagicMock()
    win.right_panel.show_tab_by_key.side_effect = lambda _k: btn.setChecked(True)
    _toggle_tool_button(win, "finish", btn)
    assert btn.isChecked()

    # Whole-frame diptych does not auto-restore a suspended retouch tool or fire a warning on tab click.
    panel._suspended_tool = ToolMode.DUST_PICK
    state.active_tool = ToolMode.NONE
    panel.controller.active_diptych.return_value = ({"path": "dip.raw"}, (state.config, state.config))
    RightPanel._sync_suspended_tool(panel)
    assert state.active_tool == ToolMode.NONE
    assert panel._suspended_tool is None


def test_zoomed_in_parked_cursor_and_buffer_swap_never_draw_ghost_reticles_or_stale_line_hover(qapp) -> None:
    state = AppState()
    state.original_res = (60, 80)
    state.config = replace(state.config, retouch=replace(state.config.retouch, manual_dust_size=400, dust_remove=True))
    state.last_metrics["uv_grid"] = _uv_grid()
    canvas = ImageCanvas(state)
    canvas.fit_margin = 0.0
    canvas.overlay.fit_margin = 0.0
    canvas.resize(100, 100)
    overlay = canvas.overlay
    overlay.resize(100, 100)
    overlay._current_size = (100, 100)
    overlay.set_transform(2.5, 0.0, 0.0)  # _view_rect is (-75, -75, 250, 250), containing (-1, -1)

    # Leaving the canvas while zoomed in parks _mouse_pos outside _view_rect: no ghost brush at top-left (0, 0)
    # and no SCRATCH_LINE timer arming while the pointer is off-canvas.
    state.active_tool = ToolMode.DUST_PICK
    canvas.set_tool_mode(ToolMode.DUST_PICK)
    overlay.mouseMoveEvent(_move_event(QPointF(10.0, 10.0)))
    assert _paint_ui(overlay).pixel(2, 2) != 0
    overlay.leaveEvent(QEvent(QEvent.Type.Leave))
    assert not overlay._view_rect.contains(overlay._mouse_pos)
    assert _paint_ui(overlay).pixel(2, 2) == 0

    state.active_tool = ToolMode.SCRATCH_LINE
    canvas.set_tool_mode(ToolMode.SCRATCH_LINE)
    assert not overlay._line_hover_timer.isActive()
    assert overlay._line_hover_pos is None

    # Off-widget positive coordinates during a zoomed-in drag/release cannot hover-hit or delete clipped repairs.
    clipped_spot = ([[0.95, 0.5]], 20.0, 0.0, 0.0)
    state.config = replace(state.config, retouch=replace(state.config.retouch, manual_heal_strokes=[clipped_spot]))
    state.active_tool = ToolMode.DUST_PICK
    canvas.set_tool_mode(ToolMode.DUST_PICK)
    entries = overlay._placed_heal_geometry(state.config.retouch, state.last_metrics["uv_grid"])
    off_pin = entries[0][2]
    assert off_pin.x() > 100.0
    overlay.mouseMoveEvent(_move_event(off_pin))
    assert overlay._hovered_heal is None
    assert overlay.delete_hovered_heal() is False

    # Right-button press while Space-pan is held does not arm a dust exclusion drag.
    canvas.set_space_pan_held(True)
    overlay.mousePressEvent(
        QMouseEvent(
            QEvent.Type.MouseButtonPress,
            QPointF(50.0, 50.0),
            Qt.MouseButton.RightButton,
            Qt.MouseButton.RightButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )
    assert overlay._exclude_drag_pts == []
    canvas.set_space_pan_held(False)

    # Frame/geometry swap in SCRATCH_LINE with unchanged _view_rect clears stale _line_hover and re-arms timer.
    state.preview_raw = np.full((60, 80, 3), 0.5, dtype=np.float32)
    state.active_tool = ToolMode.SCRATCH_LINE
    canvas.set_tool_mode(ToolMode.SCRATCH_LINE)
    overlay.mouseMoveEvent(_move_event(QPointF(50.0, 50.0)))
    overlay._line_hover_timer.stop()
    overlay._line_hover = (0.1, 0.5, 0.9, 0.5, 4.0)

    state.last_metrics["uv_grid"] = np.ascontiguousarray(_uv_grid()[:, ::-1])
    overlay.update_buffer(None, "sRGB", gpu_size=(100, 100))
    assert overlay._line_hover is None
    assert overlay._line_hover_timer.isActive()

    # Stationary scratch_threshold update via on_config_updated also clears stale _line_hover and re-arms timer.
    overlay._line_hover_timer.stop()
    overlay._line_hover = (0.2, 0.5, 0.8, 0.5, 4.0)
    state.config = replace(state.config, retouch=replace(state.config.retouch, scratch_threshold=0.25))
    overlay.on_config_updated()
    assert overlay._line_hover is None
    assert overlay._line_hover_timer.isActive()


def test_compare_split_never_hits_before_half_repairs_or_fabricates_mid_press_strokes(qapp) -> None:
    # Spot 0 sits at x=92 (radius 2, completely under BEFORE x < 100); Spot 1 sits at x=118 (visible on AFTER).
    hidden_before = ([[0.46, 0.50]], 8.0, 0.0, 0.0)
    visible_after = ([[0.59, 0.50]], 8.0, 0.0, 0.0)
    overlay = _overlay(manual_heal_strokes=[hidden_before, visible_after], manual_dust_size=400, dust_remove=True)
    overlay.resize(200, 200)
    overlay._current_size = (200, 200)
    overlay._view_rect = QRectF(0, 0, 200, 200)
    overlay.state.original_res = (200, 200)
    overlay.set_tool_mode(ToolMode.DUST_PICK)
    overlay.state.compare_mode = True
    overlay.state.compare_split = 0.5
    overlay.state.compare_before = np.zeros((10, 10, 3), dtype=np.float32)

    # At x=101 (1 px into AFTER, within 9.5 px of hidden_before's pin at x=92), hidden_before is ignored and visible_after wins.
    overlay.mouseMoveEvent(_move_event(QPointF(101.0, 100.0)))
    assert overlay._hovered_heal == ("stroke", 1)

    # With only hidden_before present, hovering AFTER at x=101 hits nothing and refuses delete.
    overlay.state.config = replace(
        overlay.state.config,
        retouch=replace(overlay.state.config.retouch, manual_heal_strokes=[hidden_before], manual_dust_size=16),
    )
    overlay.mouseMoveEvent(_move_event(QPointF(101.0, 100.0)))
    assert overlay._hovered_heal is None
    assert overlay.delete_hovered_heal() is False

    # Full-BEFORE split (compare_split == 1.0) closes retouch view even on inclusive right edge x=200.
    right_edge = ([[0.99, 0.50]], 16.0, 0.0, 0.0)
    overlay.state.config = replace(
        overlay.state.config,
        retouch=replace(overlay.state.config.retouch, manual_heal_strokes=[right_edge]),
    )
    overlay.state.compare_split = 1.0
    overlay.refresh_compare()
    assert not overlay._retouch_repairs_visible()
    assert not overlay._retouch_repairs_visible(QPointF(200.0, 100.0))
    assert overlay.retouch_hit_at(QPointF(200.0, 100.0)) is None

    # Compare baseline landing mid-press after pressing on x=40 (BEFORE) cancels the press instead of fabricating a stroke to x=100.
    overlay.state.compare_mode = False
    overlay.refresh_compare()
    strokes: list = []
    clicks: list = []
    overlay.scratch_completed.connect(strokes.append)
    overlay.clicked.connect(lambda x, y: clicks.append((x, y)))
    overlay.mousePressEvent(
        QMouseEvent(
            QEvent.Type.MouseButtonPress,
            QPointF(40.0, 100.0),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )
    assert len(overlay._heal_drag_pts) == 1
    overlay.state.compare_mode = True
    overlay.state.compare_split = 0.5
    overlay.refresh_compare()
    assert overlay._heal_drag_pts == []
    overlay.mouseReleaseEvent(
        QMouseEvent(
            QEvent.Type.MouseButtonRelease,
            QPointF(40.0, 100.0),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )
    assert strokes == []
    assert clicks == []

    # set_menu_pos(None) parks _mouse_pos when QApplication.widgetAt reports an occluding sibling (e.g. CanvasNavigator).
    sibling = QWidget()
    overlay._test_parent.show()  # type: ignore[attr-defined]
    overlay.show()
    overlay.mouseMoveEvent(_move_event(QPointF(100.0, 100.0)))
    assert overlay._view_rect.contains(overlay._mouse_pos)
    try:
        with patch.object(QApplication, "widgetAt", return_value=sibling):
            overlay.set_menu_pos(None)
            assert not overlay._view_rect.contains(overlay._mouse_pos)
    finally:
        overlay._test_parent.close()  # type: ignore[attr-defined]


def test_lingering_peek_frame_splash_split_nib_bleed_and_deferred_tab_jump_stay_consistent(qapp) -> None:
    from negpy.desktop.view.sidebar.right_panel import RightPanel

    state = AppState()
    state.original_res = (100, 100)
    spot_near_split = ([[0.47, 0.50]], 8.0, 0.0, 0.0)  # pin at x=94, < split_x=100
    state.config = replace(state.config, retouch=replace(state.config.retouch, manual_heal_strokes=[spot_near_split]))
    state.last_metrics["uv_grid"] = _uv_grid()
    canvas = ImageCanvas(state)
    canvas.fit_margin = 0.0
    canvas.overlay.fit_margin = 0.0
    canvas.resize(200, 200)
    overlay = canvas.overlay
    overlay.resize(200, 200)
    overlay._current_size = (200, 200)
    overlay._view_rect = QRectF(0, 0, 200, 200)

    # 1. Compare split does not paint severed pen-nib shards onto AFTER for repairs with pin.x() < split_x.
    state.active_tool = ToolMode.DUST_PICK
    canvas.set_tool_mode(ToolMode.DUST_PICK)
    state.compare_mode = True
    state.compare_split = 0.5
    state.compare_before = np.zeros((10, 10, 3), dtype=np.float32)
    img = QImage(200, 200, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(0)
    painter = QPainter(img)
    overlay._draw_placed_heals(painter)
    painter.end()
    assert all(img.pixel(x, y) == 0 for x in range(100, 112) for y in range(88, 112))

    # 2. Switching to a retouch tool mid-divider-drag clears _split_dragging and updates cursor cleanly.
    state.active_tool = ToolMode.NONE
    canvas.set_tool_mode(ToolMode.NONE)
    overlay.mousePressEvent(
        QMouseEvent(
            QEvent.Type.MouseButtonPress,
            QPointF(100.0, 100.0),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )
    assert overlay._split_dragging is True
    assert overlay.cursor().shape() == Qt.CursorShape.SplitHCursor
    overlay.mouseMoveEvent(_move_event(QPointF(200.0, 100.0)))
    state.active_tool = ToolMode.DUST_PICK
    canvas.set_tool_mode(ToolMode.DUST_PICK)
    assert overlay._split_dragging is False
    assert overlay.cursor().shape() == Qt.CursorShape.ArrowCursor
    state.compare_mode = False
    overlay.refresh_compare()

    # 3. Lingering non-export peek_frame (after peek flag drops) and splash/unmapped frames block retouch cursor & edits;
    #    export_view=True peek_frame remains open.
    overlay.mouseMoveEvent(_move_event(QPointF(120.0, 100.0)))
    assert overlay.cursor().shape() == Qt.CursorShape.BlankCursor
    state.peek_frame = {"base_positive": np.zeros((10, 10, 3), dtype=np.float32), "splash": False}
    overlay.sync_retouch_hover()
    assert overlay.cursor().shape() == Qt.CursorShape.ArrowCursor
    state.peek_frame = {"base_positive": np.zeros((10, 10, 3), dtype=np.float32), "export_view": True}
    overlay.sync_retouch_hover()
    assert overlay.cursor().shape() == Qt.CursorShape.BlankCursor
    state.peek_frame = None

    state.last_metrics["base_positive"] = np.zeros((10, 10, 3), dtype=np.float32)
    uv = state.last_metrics.pop("uv_grid")
    overlay.sync_retouch_hover()
    assert overlay.cursor().shape() == Qt.CursorShape.ArrowCursor
    state.last_metrics.pop("base_positive")
    state.current_file_path = "/scans/frame_b.nef"
    overlay._scratch_pts = [QPointF(110.0, 100.0), QPointF(130.0, 100.0)]
    overlay.on_file_changed()
    assert overlay._scratch_pts == []
    assert overlay.cursor().shape() == Qt.CursorShape.ArrowCursor
    state.last_metrics["uv_grid"] = uv
    overlay.sync_retouch_hover()
    assert overlay.cursor().shape() == Qt.CursorShape.BlankCursor

    # 4. RightPanel.show_tab_by_key("tone") from Roll preserves _suspended_tool without flashing set_active_tool.
    panel = MagicMock()
    panel_state = AppState(active_tool=ToolMode.FILM_BASE)
    panel.controller.session.state = panel_state
    panel.controller.active_diptych.return_value = None
    panel._group_keys = ["roll", "frame"]
    panel._tab_keys = ["tone", "finish"]
    panel._tab_buttons = [MagicMock(), MagicMock()]
    panel._group_buttons = [MagicMock(), MagicMock()]
    panel._scan_group_index = -1
    panel._active_group = 0
    panel._active_index = 1  # left on Finish before visiting Roll
    panel._section_tab_index = {"retouch_section": 1, "local_section": 0}
    panel._suspended_tool = ToolMode.DUST_PICK
    panel._defer_tool_sync = False
    panel._switch_group = lambda idx: RightPanel._switch_group(panel, idx)
    panel._switch_tab = lambda idx: RightPanel._switch_tab(panel, idx)
    panel._sync_suspended_tool = lambda: RightPanel._sync_suspended_tool(panel)
    panel._tool_tab_shows = lambda tool: RightPanel._tool_tab_shows(panel, tool)
    panel._on_light_table = lambda: False

    RightPanel.show_tab_by_key(panel, "tone")
    assert panel._suspended_tool == ToolMode.DUST_PICK
    panel.controller.set_active_tool.assert_not_called()


def test_right_click_heal_flat_intent_buffers_and_tap_jumps_stay_consistent(qapp) -> None:
    from negpy.desktop.view.sidebar.right_panel import RightPanel

    # 1. RightPanel._on_tool_synced reveals Frame > Finish when Heal is armed from another group
    #    (e.g. canvas right-click menu) and drops any stale _suspended_tool on tool arming.
    panel = MagicMock()
    panel_state = AppState(active_tool=ToolMode.DUST_PICK)
    panel.controller.session.state = panel_state
    panel.controller.active_diptych.return_value = None
    panel._group_keys = ["roll", "frame"]
    panel._tab_keys = ["tone", "finish"]
    panel._tab_buttons = [MagicMock(), MagicMock()]
    panel._group_buttons = [MagicMock(), MagicMock()]
    panel._scan_group_index = -1
    panel._active_group = 0
    panel._active_index = 0
    panel._section_tab_index = {"retouch_section": 1, "local_section": 0}
    panel._suspended_tool = ToolMode.CLONE
    panel._defer_tool_sync = False
    panel._switch_group = lambda idx: RightPanel._switch_group(panel, idx)
    panel._switch_tab = lambda idx: RightPanel._switch_tab(panel, idx)
    panel._sync_suspended_tool = lambda: RightPanel._sync_suspended_tool(panel)
    panel._tool_tab_shows = lambda tool: RightPanel._tool_tab_shows(panel, tool)
    panel._on_light_table = lambda: False
    panel.reveal_section = lambda attr: RightPanel.reveal_section(panel, attr)

    RightPanel._on_tool_synced(panel)
    assert panel._suspended_tool is None
    assert panel._active_group == 1
    assert panel._active_index == 1

    # Arming a non-retouch tool while away also clears _suspended_tool so it cannot resurrect later.
    panel._suspended_tool = ToolMode.CLONE
    panel._active_index = 0
    panel_state.active_tool = ToolMode.WB_PICK
    RightPanel._on_tool_synced(panel)
    assert panel._suspended_tool is None
    panel_state.active_tool = ToolMode.NONE
    RightPanel._switch_tab(panel, 1)
    panel.controller.set_active_tool.assert_not_called()

    # 2. flat_intent buffers (Flat export_size_view and lingering flat_peek in last_metrics) block retouch UI & cursor.
    state = AppState()
    state.original_res = (100, 100)
    spot_after = ([[0.75, 0.50]], 12.0, 0.0, 0.0)
    state.config = replace(state.config, retouch=replace(state.config.retouch, manual_heal_strokes=[spot_after], manual_dust_size=40))
    state.last_metrics["uv_grid"] = _uv_grid()
    canvas = ImageCanvas(state)
    canvas.fit_margin = 0.0
    canvas.overlay.fit_margin = 0.0
    canvas.resize(200, 200)
    overlay = canvas.overlay
    overlay.resize(200, 200)
    overlay._current_size = (200, 200)
    overlay._view_rect = QRectF(0, 0, 200, 200)
    state.active_tool = ToolMode.DUST_PICK
    canvas.set_tool_mode(ToolMode.DUST_PICK)
    overlay.mouseMoveEvent(_move_event(QPointF(150.0, 100.0)))
    assert overlay.cursor().shape() == Qt.CursorShape.BlankCursor

    state.peek_frame = {"base_positive": np.zeros((10, 10, 3), dtype=np.float32), "export_view": True, "flat_intent": True}
    overlay.sync_retouch_hover()
    assert overlay.cursor().shape() == Qt.CursorShape.ArrowCursor
    assert not overlay._retouch_repairs_visible()
    state.peek_frame = None

    state.last_metrics["flat_intent"] = True
    overlay.sync_retouch_hover()
    assert overlay.cursor().shape() == Qt.CursorShape.ArrowCursor
    assert not overlay._retouch_repairs_visible()
    state.last_metrics["flat_intent"] = False
    overlay.sync_retouch_hover()
    assert overlay.cursor().shape() == Qt.CursorShape.BlankCursor

    # 3. Position jump via press+release without a preceding MouseMove clears stale _hovered_heal, cache key, and cursor.
    state.compare_mode = True
    state.compare_split = 0.5
    state.compare_before = np.zeros((10, 10, 3), dtype=np.float32)
    overlay.mouseMoveEvent(_move_event(QPointF(150.0, 100.0)))
    _paint_ui(overlay)
    assert overlay._hovered_heal == ("stroke", 0)
    assert overlay.cursor().shape() == Qt.CursorShape.BlankCursor

    overlay.mousePressEvent(
        QMouseEvent(
            QEvent.Type.MouseButtonPress,
            QPointF(40.0, 100.0),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )
    overlay.mouseReleaseEvent(
        QMouseEvent(
            QEvent.Type.MouseButtonRelease,
            QPointF(40.0, 100.0),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )
    assert overlay._hovered_heal is None
    assert overlay.cursor().shape() == Qt.CursorShape.ArrowCursor
    _paint_ui(overlay)
    assert overlay._hovered_heal is None
