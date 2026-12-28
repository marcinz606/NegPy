"""Reset Crop, Auto Crop and Esc in the Crop tool are saved edits and undo steps, not only a render."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from negpy.desktop.controller import AppController
from negpy.desktop.session import DesktopSessionManager, ToolMode
from negpy.desktop.view.canvas.toolbar import ActionToolbar
from negpy.infrastructure.storage.repository import StorageRepository


@pytest.fixture
def ctrl(tmp_path):
    repo = StorageRepository(str(tmp_path / "edits.db"), str(tmp_path / "settings.db"))
    repo.initialize()
    session = DesktopSessionManager(repo)
    session.state.uploaded_files = [{"name": "a.tif", "path": str(tmp_path / "a.tif"), "hash": "ha"}]
    session.select_file(0)
    cfg = session.state.config
    session.update_config(replace(cfg, geometry=replace(cfg.geometry, crop_rect=(0.1, 0.1, 0.9, 0.9))), persist=True)
    c = AppController.__new__(AppController)
    c.session = session
    c.state = session.state
    c._active_batch = None
    c.request_render = MagicMock()
    c.end_rotation_drag = MagicMock()
    c.tool_sync_requested = MagicMock()
    c.loading_started = MagicMock()
    c._peek_sections = None
    return c


@pytest.mark.parametrize("action", ["reset_crop", "apply_auto_crop"])
def test_crop_clear_is_saved_and_undoable(ctrl, action):
    getattr(AppController, action)(ctrl)

    assert ctrl.session.repo.load_file_settings("ha").geometry.crop_rect is None
    ctrl.session.undo()
    assert ctrl.state.config.geometry.crop_rect == (0.1, 0.1, 0.9, 0.9)


def test_esc_after_a_turn_is_saved_and_undoable(ctrl):
    ctrl._crop_bounds_dirty = False
    ctrl._tool_entry = None
    ctrl._render_debounce = MagicMock()
    ctrl._diptych_blocks_canvas = ctrl.refuse_crop_edit = ctrl.crop_edits_blocked = lambda: False
    ctrl._shows_film = lambda interactive: False
    ctrl.reset_all_peeks = ctrl._carry_peek = ctrl.rerender_active_view = ctrl.thumbnail_turn_snapshot = MagicMock()
    ctrl.rotate_active_display = ctrl.config_updated = MagicMock()
    ctrl.rotate_test_strip = lambda _direction: False
    toolbar = SimpleNamespace(session=ctrl.session, controller=ctrl)
    entry = replace(ctrl.state.config.geometry, crop_rect=(0.1, 0.2, 0.7, 0.6))
    ctrl.session.update_config(replace(ctrl.state.config, geometry=entry), persist=True)
    ctrl.set_active_tool(ToolMode.CROP_MANUAL)
    ctrl.handle_crop_rect_changed(0.2, 0.15, 0.8, 0.5, True)
    ActionToolbar.rotate(toolbar, -1)
    before_esc = ctrl.state.config.geometry

    ctrl.revert_active_tool()

    after_esc = ctrl.state.config.geometry
    assert after_esc.rotation == before_esc.rotation == 3
    assert after_esc.crop_rect == pytest.approx((0.4, 0.1, 0.8, 0.7))
    assert ctrl.session.repo.load_file_settings("ha").geometry == after_esc
    ctrl.session.undo()
    assert ctrl.state.config.geometry == before_esc
    ctrl.session.undo()
    assert (ctrl.state.config.geometry.rotation, ctrl.state.config.geometry.crop_rect) == (0, (0.2, 0.15, 0.8, 0.5))
    ctrl.session.redo()
    ctrl.session.redo()
    assert ctrl.state.config.geometry == after_esc
