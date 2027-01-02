"""The On or Off that Find shows for a command, read from the real window while the command runs."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import shut_window
from PyQt6.QtCore import QSignalBlocker, Qt
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import QApplication, QLabel

from negpy.desktop import controller as controller_module
from negpy.desktop.controller import AppController
from negpy.desktop.session import DesktopSessionManager, ToolMode
from negpy.desktop.view.canvas import widget
from negpy.desktop.view.main_window import MainWindow
from negpy.desktop.view.shortcut_registry import REGISTRY
from negpy.desktop.view.widgets.command_palette import CommandPalette
from negpy.desktop.view.widgets.sliders import CompactSlider
from negpy.domain.models import WorkspaceConfig
from negpy.features.altprocess.models import AltProcess
from negpy.features.process.models import ProcessMode
from negpy.infrastructure.storage.repository import StorageRepository

# Marks, views that fill the window, and changes between two named things: a view shows by itself whether it is open.
NO_STATE = {
    "toggle_keep",
    "toggle_reject",
    "toggle_roll_done",
    "toggle_compare",
    "toggle_flat_peek",
    "toggle_negative_peek",
    "toggle_average_peek",
    "toggle_embedded_peek",
    "toggle_flatfield_peek",
    "toggle_export_size_view",
    "toggle_test_strip",
    "toggle_paper_strip",
    "toggle_pick_better",
    "toggle_ring_around",
    "toggle_analysis_below",
    "toggle_film_strip",
    "toggle_toolbar_mode",
    "toggle_side_panels",
    "toggle_light_table",
    "toggle_reference",
    "toggle_tab_cards",
}
# The window hides these until a scanner, a light, an infrared channel or an open chart needs them.
HIDDEN = {
    "scan_grain_dissolver",
    "scan_wb_lock",
    "scanlight_light",
    "scanlight_keep_light_on",
    "scanlight_infrared",
    "lento_strip_flat",
    "toggle_ir_removal",
    "toggle_semantic_search",
    "toggle_parade_overlay",
    "toggle_scan_parade_base",
}
# Grayed out: this photo has no flat field profile, no lens data and no roll average.
WAITING = {"toggle_flat_field", "lens_distortion_from_metadata", "lens_ca_from_metadata", "cast_average_toggle"}
# On for a new photo in a new library, whatever its film.
ON = {
    "toggle_auto_both",
    "toggle_auto_density",
    "toggle_auto_grade",
    "toggle_film_strip_scrollbar",
    "toggle_right_panel",
    "toggle_shortcut_hints",
    "toggle_soft_proof",
    "toggle_sticky_settings",
    "toggle_zone_hover_highlight",
}
_SLIDE_ONLY = {"fade_auto_red", "fade_white_anchor_toggle", "toggle_positive_source", "toggle_slide_bw"}
_PAPER_ONLY = {"toggle_lith", "toggle_cyanotype", "toggle_sabattier"}
# What only a print shows. Flat Scan grays it out, and leaves out the overlays.
PRINT = {
    "toggle_auto_density",
    "toggle_auto_grade",
    "toggle_auto_both",
    "toggle_hold_black",
    "toggle_auto_masking",
    "toggle_optical_removal",
    "toggle_right_click_excludes",
    "pick_dust",
    "pick_scratch",
    "pick_scratch_line",
    "clone_tool",
    "local_draw",
    "local_oval",
    "local_gradient",
}
OVERLAYS = {"toggle_zones", "toggle_clipping_overlay", "toggle_zone_hover_highlight"}
# What a film has no use for: its command says neither On nor Off.
UNUSED = {
    ProcessMode.C41: _SLIDE_ONLY | _PAPER_ONLY,
    ProcessMode.BW: _SLIDE_ONLY | {"pick_wb"},
    ProcessMode.E6: _PAPER_ONLY
    | {"film_base", "dmin_pick", "dmax_pick", "lock_bounds_toggle", "toggle_hold_black"}
    | {"local_draw", "local_oval", "local_gradient"},
}


@pytest.fixture(scope="module")
def window(qapp, tmp_path_factory):
    folder = tmp_path_factory.mktemp("window")
    repo = StorageRepository(str(folder / "edits.db"), str(folder / "settings.db"))
    repo.initialize()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(MainWindow, "_maybe_restore_session", lambda self: None)
        mp.setattr(controller_module, "orient_model_available", lambda: True)
        # This window is built before conftest's own guard is up.
        mp.setattr("negpy.desktop.view.widgets.update_dialog.find_update", lambda *a, **k: None)
        mp.setattr(widget, "GPUDevice", SimpleNamespace(get=lambda: SimpleNamespace(is_available=False)))
        mp.setattr(AppController, "request_render", lambda self, *a, **kw: None)
        mp.setattr(AppController, "load_file", lambda self, *a, **kw: None)
        controller = AppController(DesktopSessionManager(repo))
        window = MainWindow(controller)
        window.resize(1500, 900)
        window.show()
        QApplication.processEvents()
        yield window
    shut_window(window, controller)


def _open(window, mode: ProcessMode) -> None:
    controller, state = window.controller, window.state
    state.uploaded_files = [{"name": "photo.dng", "path": "photo.dng", "hash": "photo"}]
    state.current_file_hash, state.current_file_path = "photo", "photo.dng"
    state.preview_raw = np.full((40, 60, 3), 0.4, np.float32)
    controller.set_active_tool(ToolMode.NONE)
    config = WorkspaceConfig()
    controller.apply_config(replace(config, process=replace(config.process, process_mode=mode)), persist=False)
    QApplication.processEvents()
    # It ends with signals unblocked, so not inside a test's QSignalBlocker.
    window.controls_panel.finish_sync()


def test_every_on_off_command_of_the_window_has_a_state(window):
    named = {
        action_id
        for action_id, entry in REGISTRY.items()
        if entry.window == "main"
        and (action_id.startswith("toggle_") or any(word in entry.description for word in ("Toggle", "on/off", "on or off")))
    }
    states = set(window.shortcut_manager._states)
    assert named - states == NO_STATE
    assert states - named == {"apply_work_print_metadata", "lens_distortion_from_metadata", "lens_ca_from_metadata"}


@pytest.mark.parametrize("mode", UNUSED)
def test_a_new_photo_shows_what_its_film_uses_and_what_is_on(window, mode):
    _open(window, mode)
    states = {action_id: window.shortcut_manager.state_for(action_id) for action_id in window.shortcut_manager._states}
    assert {action_id for action_id, on in states.items() if on} == ON
    assert {action_id for action_id, on in states.items() if on is None} == HIDDEN | WAITING | UNUSED[mode]


def test_the_state_follows_each_command_on_every_film(window):
    manager = window.shortcut_manager
    followed = set()
    for mode in (ProcessMode.C41, ProcessMode.BW, ProcessMode.E6):
        for action_id in manager._states:
            _open(window, mode)
            before = manager.state_for(action_id)
            seen = []
            for _ in range(2):
                manager.action_for(action_id)()
                QApplication.processEvents()
                seen.append(manager.state_for(action_id))
            if before is None:
                # Two keys act on a button the panel hides or grays out: the WB picker's on B&W film,
                # and Cast Average's on color film without a roll average.
                acts = (mode, action_id) in ((ProcessMode.BW, "pick_wb"), (ProcessMode.C41, "cast_average_toggle"))
                assert seen == [True if acts else None, None], (mode, action_id)
            elif seen != [before, before]:
                assert seen == [not before, before], (mode, action_id)
                followed.add(action_id)
    # Restore Range has no levels to work from here.
    assert set(manager._states) - followed == HIDDEN | WAITING | {"fade_auto_red"}


def test_a_device_switch_has_a_state_only_with_its_device(window):
    manager, right = window.shortcut_manager, window.right_panel
    scan, light = right.scan_sidebar, right.scanlight_sidebar
    light.strip_flat_btn.setVisible(True)
    for action_id, switch, gate in (
        ("scan_grain_dissolver", scan.grain_dissolver_btn, scan.grain_dissolver_btn),
        ("scan_wb_lock", scan.wb_lock_btn, scan.wb_lock_btn),
        ("scanlight_light", light.light_btn, light.light_body),
        ("scanlight_keep_light_on", light.keep_light_btn, light.keep_light_btn),
        ("scanlight_infrared", light.ir_toggle, light._ir_exposure_widget),
        ("lento_strip_flat", light.strip_flat_btn, light.dock_body),
    ):
        gate.setVisible(False)
        assert manager.state_for(action_id) is None, action_id
        gate.setVisible(True)
        with QSignalBlocker(switch):
            for on in (True, False):
                switch.setChecked(on)
                assert manager.state_for(action_id) is on, action_id
        if action_id == "lento_strip_flat":
            switch.setVisible(False)  # Film is not on Whole Strip
            assert manager.state_for(action_id) is None
        gate.setVisible(False)


def test_a_switch_the_photo_cannot_use_moves_only_its_own_state(window):
    """These commands do nothing here, so the test above would not notice another switch in their place."""
    manager, controls, right = window.shortcut_manager, window.controls_panel, window.right_panel
    lens = controls.lens_sidebar
    for action_id, switch in (
        ("toggle_flat_field", controls.flatfield_sidebar.enable_btn),
        ("lens_distortion_from_metadata", lens.metadata_distortion_btn),
        ("lens_ca_from_metadata", lens.metadata_ca_btn),
        ("cast_average_toggle", controls.process_sidebar.use_cast_avg_btn),
        ("fade_auto_red", controls.fade_sidebar.fade_auto_red_btn),
        ("toggle_ir_removal", controls.retouch_sidebar.ir_dust_btn),
        ("toggle_parade_overlay", right.parade_overlay_btn),
        ("toggle_scan_parade_base", right.scan_base_btn),
        ("toggle_semantic_search", window.file_browser.semantic_action),
    ):
        _open(window, ProcessMode.E6 if action_id == "fade_auto_red" else ProcessMode.C41)
        shown, enabled = switch.isVisible() if isinstance(switch, QAction) else not switch.isHidden(), switch.isEnabled()
        switch.setVisible(True)
        switch.setEnabled(True)
        with QSignalBlocker(switch):
            was = switch.isChecked()
            states = []
            for on in (False, True):
                switch.setChecked(on)
                states.append({other: manager.state_for(other) for other in manager._states})
            switch.setChecked(was)
        switch.setEnabled(False)
        assert manager.state_for(action_id) is None, action_id
        switch.setEnabled(enabled)
        switch.setVisible(shown)
        assert (states[0][action_id], states[1][action_id]) == (False, True), action_id
        assert {other for other in manager._states if states[0][other] != states[1][other]} == {action_id}


def test_the_state_is_that_of_the_edit_before_the_panel_refreshes(window):
    _open(window, ProcessMode.C41)
    manager, controller = window.shortcut_manager, window.controller
    assert manager.state_for("auto_crop_square") is False
    config = window.state.config
    controller.apply_config(replace(config, geometry=replace(config.geometry, autocrop_square=True)), persist=False)
    assert not window.controls_panel.autocrop_sidebar.square_btn.isChecked()
    assert manager.state_for("auto_crop_square") is True
    assert not window.controls_panel._sync_debounce.isActive()
    # What a load finds beside the edit waits for the same refresh.
    window.state.has_ir = True
    controller.config_updated.emit()
    try:
        assert manager.state_for("toggle_ir_removal") is False
    finally:
        window.state.has_ir = False
        controller.config_updated.emit()


def test_the_state_is_that_of_the_edit_while_the_source_decodes_again(window):
    """The decode is stubbed, as one that fails: nothing tells the panel to refresh."""
    _open(window, ProcessMode.C41)
    manager = window.shortcut_manager
    assert manager.state_for("toggle_auto_density") is True and manager.state_for("toggle_hold_black") is False
    manager.action_for("mode_transparency")()
    assert window.state.config.process.process_mode == ProcessMode.E6
    assert manager.state_for("toggle_auto_density") is window.state.config.exposure.auto_exposure
    assert manager.state_for("toggle_hold_black") is None


def _silent(window) -> set:
    manager = window.shortcut_manager
    return {action_id for action_id in manager._states if manager.state_for(action_id) is None}


def test_a_diptych_has_no_state_where_its_panel_is_read_only(window, monkeypatch):
    """What Flat Scan grays out is part of it: the same cards, and the ones that shape the frame."""
    monkeypatch.setattr(window.controller, "active_diptych", lambda: ({}, (WorkspaceConfig(), WorkspaceConfig())))
    _open(window, ProcessMode.BW)
    frame = {"auto_crop", "auto_crop_square", "auto_crop_orient", "manual_crop", "crop_to_valid", "straighten", "keystone_lines"}
    assert _silent(window) == HIDDEN | WAITING | UNUSED[ProcessMode.BW] | PRINT | _PAPER_ONLY | frame
    monkeypatch.undo()
    _open(window, ProcessMode.BW)
    assert _silent(window) == HIDDEN | WAITING | UNUSED[ProcessMode.BW]


@pytest.mark.parametrize("mode", UNUSED)
def test_flat_scan_has_no_state_for_what_only_a_print_shows(window, mode):
    _open(window, mode)
    told = []
    tell = window.controls_panel.synced.connect(lambda: told.append(_silent(window)))
    window.controller.toggle_flat_peek(force=True)
    window.controls_panel.synced.disconnect(tell)
    try:
        paper = _PAPER_ONLY if mode == ProcessMode.BW else set()
        assert _silent(window) == HIDDEN | WAITING | UNUSED[mode] | PRINT | OVERLAYS | paper
        assert told == [_silent(window)], "the panel tells before it has grayed out its cards"
    finally:
        window.controller.toggle_flat_peek(force=False)
    assert _silent(window) == HIDDEN | WAITING | UNUSED[mode]


def test_the_crop_states_are_back_when_crop_all_frames_ends(window, monkeypatch):
    _open(window, ProcessMode.C41)
    controls, crop = window.controls_panel, {"auto_crop", "auto_crop_square", "auto_crop_orient", "manual_crop"}
    monkeypatch.setattr(window.controller, "crop_edits_blocked", lambda: True)
    controls._sync_crop_block()
    assert crop <= _silent(window)
    monkeypatch.undo()
    told = []
    tell = controls.synced.connect(lambda: told.append(_silent(window) & crop))
    controls._sync_crop_block()
    controls.synced.disconnect(tell)
    assert told == [set()]


def test_a_merged_bracket_shows_no_state_for_the_autos_it_ignores(window):
    _open(window, ProcessMode.C41)
    config = window.state.config
    merged = replace(config, hdr=replace(config.hdr, hdr_enabled=True, hdr_paths=("a.dng", "b.dng")))
    window.controller.apply_config(merged, persist=False)
    for action_id in ("toggle_auto_density", "toggle_auto_grade", "toggle_auto_both"):
        assert window.shortcut_manager.state_for(action_id) is None, action_id


def test_an_armed_tool_is_on_while_its_card_is_out_of_view(window):
    _open(window, ProcessMode.C41)
    manager = window.shortcut_manager
    manager.action_for("film_base")()
    window.toggle_controls_dock()
    try:
        assert window.state.active_tool == ToolMode.FILM_BASE
        assert manager.state_for("film_base") is True
        window.controller.set_active_tool(ToolMode.NONE)
        assert manager.state_for("film_base") is None
    finally:
        window.toggle_controls_dock()


def test_proof_scopes_have_no_state_while_no_proof_runs(window):
    _open(window, ProcessMode.C41)
    manager, state = window.shortcut_manager, window.state
    soft, scopes = state.soft_proof_enabled, state.proof_scopes
    try:
        for state.soft_proof_enabled, state.proof_scopes, said in ((True, True, True), (True, False, False), (False, True, None)):
            assert manager.state_for("toggle_proof_scopes") is said
    finally:
        state.soft_proof_enabled, state.proof_scopes = soft, scopes


def test_one_of_two_autos_reads_as_off_together(window):
    _open(window, ProcessMode.C41)
    manager = window.shortcut_manager
    assert manager.state_for("toggle_auto_both") is True
    for one, states in (("toggle_auto_grade", [True, False, False]), ("toggle_auto_density", [False, True, False])):
        manager.action_for(one)()
        assert [manager.state_for(a) for a in ("toggle_auto_density", "toggle_auto_grade", "toggle_auto_both")] == states
        manager.action_for(one)()


def test_a_closed_controls_panel_leaves_the_states_that_do_not_need_it(window):
    _open(window, ProcessMode.C41)
    manager = window.shortcut_manager
    window.toggle_controls_dock()
    try:
        assert manager.state_for("toggle_right_panel") is False
        for action_id in ("toggle_analysis_overlay", "toggle_auto_density", "auto_crop", "toggle_zones"):
            assert manager.state_for(action_id) is not None, action_id
    finally:
        window.toggle_controls_dock()
    assert manager.state_for("toggle_right_panel") is True


def test_a_slider_in_the_list_updates_the_words_beside_it(window):
    _open(window, ProcessMode.BW)
    told = window.controls_panel.receivers(window.controls_panel.synced)
    palette = CommandPalette(window)
    palette.show()
    palette.query.setText("lith")
    items = [palette.results.item(i) for i in range(palette.results.count())]
    rows = {item.data(Qt.ItemDataRole.UserRole).name: palette.results.itemWidget(item) for item in items}
    (word,) = [label for label in rows["Lith printing on/off"].findChildren(QLabel) if label.text() == "Off"]
    slider = rows["Exposure (Lith)"].findChild(CompactSlider)
    # As the wheel and the arrow keys move it: they never commit.
    slider.mirror_value(slider.value() + 0.1, commit=False)
    assert window.state.config.altproc.alt_process == AltProcess.LITH
    assert window.controls_panel._sync_debounce.isActive()
    window.controls_panel.finish_sync()
    assert word.text() == "On"
    # A load that finds slide film ends while Find is open.
    config = window.state.config
    window.controller.apply_config(replace(config, process=replace(config.process, process_mode=ProcessMode.E6)), persist=False)
    window.controls_panel.finish_sync()
    assert word.isHidden()
    palette.close()
    assert window.controls_panel.receivers(window.controls_panel.synced) == told
    palette.deleteLater()


def test_a_plain_action_has_no_state(window):
    for action_id in ("export", "rotate_cw", "density_up", "not an action"):
        assert window.shortcut_manager.state_for(action_id) is None
