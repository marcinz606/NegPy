from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QDialog

from negpy.features.exposure.models import TONE_VERSION
from negpy.desktop.session import DesktopSessionManager
from negpy.desktop.settings_catalog import all_rows
from negpy.desktop.view.sidebar.presets import PresetsSidebar
from negpy.domain.models import WorkspaceConfig
from negpy.infrastructure.storage.repository import StorageRepository
from negpy.kernel.system.config import APP_CONFIG
from negpy.services.assets.presets import Presets


def _sidebar() -> PresetsSidebar:
    controller = SimpleNamespace(
        state=SimpleNamespace(config=WorkspaceConfig(), current_file_hash=None), session=SimpleNamespace(repo=None)
    )
    return PresetsSidebar(controller)


def test_list_populates_with_summary_tooltip(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(APP_CONFIG, "presets_dir", str(tmp_path))
    Presets.save_preset("Portra", {"density": 1.5})
    sb = _sidebar()
    assert [sb.preset_list.item(i).text() for i in range(sb.preset_list.count())] == ["Portra"]
    assert "Print Density" in sb.preset_list.item(0).toolTip()


def test_preset_actions_wait_for_a_selected_preset(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(APP_CONFIG, "presets_dir", str(tmp_path))
    sb = _sidebar()
    actions = (sb.apply_btn, sb.edit_btn, sb.delete_btn)
    assert not sb.empty_hint.isHidden() and sb.preset_list.isHidden()

    Presets.save_preset("Portra", {"density": 1.5})
    sb.sync_ui()
    assert sb.empty_hint.isHidden() and not sb.preset_list.isHidden()
    assert not any(b.isEnabled() for b in actions) and sb.save_btn.isEnabled()

    sb.preset_list.setCurrentRow(0)
    assert all(b.isEnabled() for b in actions)

    Presets.delete_preset("Portra")
    sb.sync_ui()
    assert not any(b.isEnabled() for b in actions)


def test_edit_preset_renames_and_keeps_values(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(APP_CONFIG, "presets_dir", str(tmp_path))
    Presets.save_preset("Old", {"density": 1.5})
    sb = _sidebar()
    sb.preset_list.setCurrentRow(0)

    mock_dlg = MagicMock()
    mock_dlg.exec.return_value = QDialog.DialogCode.Accepted
    mock_dlg.name.return_value = "New"
    mock_dlg.selected.return_value = [next(r for r in all_rows() if r.label == "Print Density")]
    with patch("negpy.desktop.view.sidebar.presets.GranularSettingsDialog", return_value=mock_dlg):
        sb._on_edit_clicked()

    assert Presets.list_presets() == ["New"]
    # Saved before tone versions, so it goes on printing as the first one.
    assert Presets.load_preset("New") == {"density": 1.5, "tone_version": 1}


def _session() -> DesktopSessionManager:
    repo = MagicMock(spec=StorageRepository)
    repo.get_global_setting.return_value = None
    repo.load_file_settings.return_value = None
    repo.load_file_settings_by_path.return_value = None
    repo.get_max_history_index.return_value = 0
    mgr = DesktopSessionManager(repo)
    mgr.state.uploaded_files = [{"name": f"f{i}.tif", "path": f"/tmp/f{i}.tif", "hash": f"h{i}"} for i in range(3)]
    mgr.asset_model.refresh()
    mgr.state.selected_file_idx = 0
    mgr.state.selected_indices = [0, 1]
    mgr.state.current_file_hash = "h0"
    mgr.state.current_file_path = "/tmp/f0.tif"
    return mgr


def _density_row():
    return next(r for r in all_rows() if r.label == "Print Density")


def _preset_cfg(density: float) -> WorkspaceConfig:
    base = WorkspaceConfig()
    return replace(base, exposure=replace(base.exposure, density=density))


def test_apply_preset_fields_current_scope(qapp):
    mgr = _session()
    base = WorkspaceConfig()
    mgr.state.config = replace(base, lab=replace(base.lab, saturation=1.2))
    assert mgr.apply_preset_fields(_preset_cfg(1.5), [_density_row()], "current") == 1
    assert mgr.state.config.exposure.density == 1.5
    assert mgr.state.config.lab.saturation == 1.2
    saved_hashes = [c.args[0] for c in mgr.repo.save_file_settings.call_args_list]
    assert saved_hashes == ["h0"]


def test_apply_preset_fields_selection_scope(qapp):
    mgr = _session()
    assert mgr.apply_preset_fields(_preset_cfg(1.5), [_density_row()], "selection") == 2
    saved = {c.args[0]: c.args[1] for c in mgr.repo.save_file_settings.call_args_list}
    assert saved["h1"].exposure.density == 1.5
    assert "h2" not in saved
    assert mgr.state.config.exposure.density == 1.5


def test_apply_preset_fields_roll_scope(qapp):
    mgr = _session()
    assert mgr.apply_preset_fields(_preset_cfg(1.5), [_density_row()], "roll") == 3
    saved = {c.args[0]: c.args[1] for c in mgr.repo.save_file_settings.call_args_list}
    assert saved["h1"].exposure.density == 1.5
    assert saved["h2"].exposure.density == 1.5
    assert mgr.state.config.exposure.density == 1.5


def test_apply_preset_fields_emits_frames_edited_offscreen_for_non_active_targets(qapp):
    mgr = _session()
    offscreen = []
    mgr.frames_edited_offscreen.connect(offscreen.append)

    mgr.apply_preset_fields(_preset_cfg(1.5), [_density_row()], "roll")

    # h0 is the active frame, rendered live — not part of the offscreen batch.
    assert offscreen == [["h1", "h2"]]


def test_apply_preset_fields_current_scope_only_emits_nothing(qapp):
    mgr = _session()
    offscreen = []
    mgr.frames_edited_offscreen.connect(offscreen.append)

    mgr.apply_preset_fields(_preset_cfg(1.5), [_density_row()], "current")

    assert offscreen == []


def test_apply_dialog_routes_scope_and_mode(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(APP_CONFIG, "presets_dir", str(tmp_path))
    Presets.save_preset("P", {"density": 1.5})
    controller = SimpleNamespace(
        state=SimpleNamespace(config=WorkspaceConfig(), current_file_hash="h0", selected_indices=[0]),
        session=MagicMock(),
        request_render=MagicMock(),
    )
    controller.session.asset_model.visible_actual_indices.return_value = [0, 1, 2]
    controller.session.apply_preset_fields.return_value = 3
    sb = PresetsSidebar(controller)
    sb.preset_list.setCurrentRow(0)

    mock_dlg = MagicMock()
    mock_dlg.exec.return_value = QDialog.DialogCode.Accepted
    mock_dlg.selected.return_value = [_density_row()]
    mock_dlg.apply_mode.return_value = "replace"
    mock_dlg.scope.return_value = "roll"
    with patch("negpy.desktop.view.sidebar.presets.GranularSettingsDialog", return_value=mock_dlg):
        sb._apply_preset()

    (src_cfg, rows, scope), _ = controller.session.apply_preset_fields.call_args
    assert scope == "roll"
    assert src_cfg.exposure.density == 1.5
    assert len(rows) > 1
    controller.request_render.assert_called_once()


def test_sync_ui_skips_rebuild_when_names_unchanged(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(APP_CONFIG, "presets_dir", str(tmp_path))
    Presets.save_preset("Portra", {"density": 1.5})
    sb = _sidebar()
    sb.preset_list.item(0).setData(Qt.ItemDataRole.UserRole, "keep")
    sb.sync_ui()
    assert sb.preset_list.item(0).data(Qt.ItemDataRole.UserRole) == "keep"


def _preset_picker_labels(qapp, monkeypatch, open_dialog) -> set[str]:
    from negpy.desktop.view.widgets.granular_settings_dialog import GranularSettingsDialog

    seen: set[str] = set()

    def fake_exec(dlg):
        seen.update(row.label for _box, row, _edited, _line in dlg._checks)
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(GranularSettingsDialog, "exec", fake_exec)
    open_dialog()
    return seen


def test_save_offers_the_rig_and_format_rows_but_not_one_frames_placement(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(APP_CONFIG, "presets_dir", str(tmp_path))
    controller = SimpleNamespace(
        state=SimpleNamespace(config=WorkspaceConfig(), current_file_hash="h0"), session=SimpleNamespace(repo=None)
    )
    sb = PresetsSidebar(controller)
    labels = _preset_picker_labels(qapp, monkeypatch, sb._on_save_clicked)
    assert {"Crop Ratio", "Crop Mode", "Crop Offset", "Rebate Trim", "Auto Crop", "Square First"} <= labels
    assert {"Distortion Correction", "Embedded CA", "Flat Field"} <= labels
    assert not labels & {"Crop", "Rotation", "Fine Rotation", "Tilt", "Swing", "Flip Horizontal", "Flip Vertical"}


def test_save_with_no_frame_open_stores_the_panel_settings(qapp, tmp_path, monkeypatch):
    from negpy.desktop.view.widgets.granular_settings_dialog import GranularSettingsDialog

    from negpy.desktop.sticky import STICKY_CONFIG_KEY, STICKY_ROWS_KEY

    monkeypatch.setattr(APP_CONFIG, "presets_dir", str(tmp_path / "presets"))
    repo = StorageRepository(str(tmp_path / "edits.db"), str(tmp_path / "settings.db"))
    repo.initialize()
    repo.save_global_setting(STICKY_ROWS_KEY, [_density_row().id])
    repo.save_global_setting(STICKY_CONFIG_KEY, {"density": 1.7})
    mgr = DesktopSessionManager(repo)
    assert not mgr.state.current_file_hash
    sb = PresetsSidebar(SimpleNamespace(state=mgr.state, session=mgr))
    monkeypatch.setattr(GranularSettingsDialog, "exec", lambda dlg: QDialog.DialogCode.Accepted)
    monkeypatch.setattr(GranularSettingsDialog, "name", lambda dlg: "Carried")
    monkeypatch.setattr(GranularSettingsDialog, "selected", lambda dlg: [_density_row()])
    sb._on_save_clicked()
    assert Presets.load_preset("Carried") == {"density": 1.7, "tone_version": TONE_VERSION}
    assert [sb.preset_list.item(i).text() for i in range(sb.preset_list.count())] == ["Carried"]


def _empty_session(tmp_path, monkeypatch, carried_ids, stored=None, **settings):
    from negpy.desktop.sticky import STICKY_CONFIG_KEY, STICKY_ROWS_KEY

    monkeypatch.setattr(APP_CONFIG, "presets_dir", str(tmp_path / "presets"))
    repo = StorageRepository(str(tmp_path / "edits.db"), str(tmp_path / "settings.db"))
    repo.initialize()
    repo.save_global_setting(STICKY_ROWS_KEY, carried_ids)
    repo.save_global_setting(STICKY_CONFIG_KEY, {"density": 1.0, "grade": 100.0, **(stored or {})})
    for key, value in settings.items():
        repo.save_global_setting(key, value)
    mgr = DesktopSessionManager(repo)
    mgr.messages = []
    mgr.settings_synced.connect(mgr.messages.append)
    return mgr


def _apply_with_no_frame(qapp, mgr, monkeypatch, preset, mode="overlay"):
    from negpy.desktop.view.styles.templates import _HintLabel
    from negpy.desktop.view.widgets.granular_settings_dialog import GranularSettingsDialog

    Presets.save_preset("Scan", preset)
    sb = PresetsSidebar(SimpleNamespace(state=mgr.state, session=mgr, request_render=MagicMock()))
    sb.preset_list.setCurrentRow(0)
    seen = {}

    def accept(dlg):
        seen["rows"] = {row.id for _box, row, edited, _line in dlg._checks if edited}
        seen["hints"] = [w.text() for w in dlg.findChildren(_HintLabel) if w.text()]
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(GranularSettingsDialog, "exec", accept)
    monkeypatch.setattr(GranularSettingsDialog, "apply_mode", lambda dlg: mode)
    sb._apply_preset()
    return seen


def test_apply_with_no_frame_open_sets_the_carried_settings(qapp, tmp_path, monkeypatch):
    from negpy.desktop.sticky import load_sticky_config

    mgr = _empty_session(tmp_path, monkeypatch, ["exposure.density", "exposure.grade"])
    seen = _apply_with_no_frame(qapp, mgr, monkeypatch, {"density": 1.7, "grade": 120.0})
    assert seen["rows"] == {"exposure.density", "exposure.grade"}
    assert seen["hints"] == []
    assert (mgr.state.config.exposure.density, mgr.state.config.exposure.grade) == (1.7, 120.0)
    carried = load_sticky_config(mgr.repo)
    assert (carried.exposure.density, carried.exposure.grade) == (1.7, 120.0)
    assert mgr._empty_session_config().exposure.density == 1.7


def test_apply_with_no_frame_open_offers_only_carried_rows_and_says_why(qapp, tmp_path, monkeypatch):
    mgr = _empty_session(tmp_path, monkeypatch, ["exposure.density"])
    seen = _apply_with_no_frame(qapp, mgr, monkeypatch, {"density": 1.7, "grade": 120.0})
    assert seen["rows"] == {"exposure.density"}
    assert len(seen["hints"]) == 1 and "Persistent Settings" in seen["hints"][0]
    assert mgr.state.config.exposure.density == 1.7
    assert mgr._empty_session_config().exposure.grade == WorkspaceConfig().exposure.grade


def test_apply_with_carrying_off_says_so_instead_of_an_empty_dialog(qapp, tmp_path, monkeypatch):
    from negpy.desktop.view.widgets.granular_settings_dialog import GranularSettingsDialog

    mgr = _empty_session(tmp_path, monkeypatch, ["exposure.density"], sticky_settings_enabled=False)
    shown = MagicMock()
    monkeypatch.setattr("negpy.desktop.view.sidebar.presets.QMessageBox.information", shown)
    opened = MagicMock()
    monkeypatch.setattr(GranularSettingsDialog, "exec", opened)
    Presets.save_preset("Scan", {"density": 1.7})
    sb = PresetsSidebar(SimpleNamespace(state=mgr.state, session=mgr))
    sb.preset_list.setCurrentRow(0)
    sb._apply_preset()
    assert "Carry Settings Between Frames" in shown.call_args.args[2]
    assert not opened.called


def test_apply_with_no_frame_counts_only_the_settings_that_took(qapp, tmp_path, monkeypatch):
    # A black-and-white process keeps the stored Saturation, which it hides.
    mgr = _empty_session(
        tmp_path,
        monkeypatch,
        ["exposure.density", "process.process_mode", "lab.saturation"],
        {"process_mode": "B&W Negative", "saturation": 1.0},
    )
    _apply_with_no_frame(qapp, mgr, monkeypatch, {"density": 1.7, "saturation": 1.4})
    assert mgr.state.config.lab.saturation == 1.0
    assert mgr.state.config.exposure.density == 1.7
    assert mgr.messages[-1].startswith("Preset applied: 1 setting for the next file you open. 1 setting kept")


def test_apply_with_no_frame_that_changes_nothing_says_so(qapp, tmp_path, monkeypatch):
    mgr = _empty_session(
        tmp_path,
        monkeypatch,
        ["process.process_mode", "lab.saturation"],
        {"process_mode": "B&W Negative", "saturation": 1.0},
    )
    _apply_with_no_frame(qapp, mgr, monkeypatch, {"saturation": 1.4})
    assert mgr.state.config.lab.saturation == 1.0
    assert mgr.messages[-1] == "The preset changed nothing. 1 setting kept the carried value."


def test_apply_with_no_frame_leaves_out_camera_rows_for_a_film_scanner(qapp, tmp_path, monkeypatch):
    mgr = _empty_session(tmp_path, monkeypatch, ["exposure.density", "geometry.distortion_k1"], scan_source="film")
    seen = _apply_with_no_frame(qapp, mgr, monkeypatch, {"density": 1.7, "distortion_k1": 0.05})
    assert seen["rows"] == {"exposure.density"}
    assert len(seen["hints"]) == 1


def test_apply_with_no_frame_has_no_hint_for_rows_a_preset_cannot_apply(qapp, tmp_path, monkeypatch):
    mgr = _empty_session(tmp_path, monkeypatch, ["exposure.density"])
    seen = _apply_with_no_frame(qapp, mgr, monkeypatch, {"density": 1.7, "description_fields": ["stock"]})
    assert seen["rows"] == {"exposure.density"}
    assert seen["hints"] == []


def test_replace_look_with_no_frame_counts_each_setting_once(qapp, tmp_path, monkeypatch):
    mgr = _empty_session(tmp_path, monkeypatch, ["exposure.density", "exposure.grade"])
    _apply_with_no_frame(qapp, mgr, monkeypatch, {"density": 1.7, "grade": 120.0}, mode="replace")
    assert mgr.messages[-1] == "Preset applied: 2 settings for the next file you open"


def test_apply_after_a_frame_opened_says_so(qapp, tmp_path, monkeypatch):
    from negpy.desktop.settings_catalog import preset_config

    mgr = _empty_session(tmp_path, monkeypatch, ["exposure.density"])
    mgr.state.current_file_hash = "abc"
    assert mgr.apply_preset_to_carried(preset_config({"density": 1.7}), [_density_row()]) == 0
    assert "did not apply" in mgr.messages[-1]


def test_a_rig_preset_round_trips_and_applies_to_the_roll(qapp, tmp_path, monkeypatch):
    from negpy.desktop.settings_catalog import preset_config, selected_flat_dict

    monkeypatch.setattr(APP_CONFIG, "presets_dir", str(tmp_path))
    base = WorkspaceConfig()
    rig = replace(
        base,
        geometry=replace(base.geometry, distortion_k1=0.02, autocrop_ratio="6:7"),
        flatfield=replace(base.flatfield, apply=True, profile_id="ff-120"),
    )
    rows = [r for r in all_rows() if r.label in ("Distortion Correction", "Crop Ratio", "Flat Field")]
    Presets.save_preset("Camera rig", selected_flat_dict(rig, rows))
    assert Presets.load_preset("Camera rig")["profile_id"] == "ff-120"

    cfg = preset_config(Presets.load_preset("Camera rig"))
    mgr = _session()
    assert mgr.apply_preset_fields(cfg, rows, "roll") == 3
    saved = {c.args[0]: c.args[1] for c in mgr.repo.save_file_settings.call_args_list}
    for target in (saved["h1"], saved["h2"], mgr.state.config):
        assert target.geometry.distortion_k1 == 0.02
        assert target.geometry.autocrop_ratio == "6:7"
        assert target.flatfield.apply is True
        assert target.flatfield.profile_id == "ff-120"


def test_the_preset_section_filters_name_real_catalog_sections():
    from negpy.desktop.settings_catalog import CATALOG
    from negpy.desktop.view.sidebar import presets

    titles = {title for title, _rows in CATALOG}
    assert presets._PRESET_EXCLUDED_SECTIONS <= titles
    assert presets._REPLACE_KEPT_SECTIONS <= titles
    assert "geometry.crop_rect" in {r.id for _title, rows in CATALOG for r in rows}


def test_presets_leave_out_raw_decode():
    """A preset applied on top would change the decode of every frame it reaches."""
    from negpy.desktop.view.sidebar import presets

    assert "Raw Decode" in presets._PRESET_EXCLUDED_SECTIONS
