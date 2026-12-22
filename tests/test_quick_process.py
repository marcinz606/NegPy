"""Quick Process: stock looks and saved presets as a one-click look layer."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from PyQt6.QtWidgets import QDialog

from negpy.desktop.settings_catalog import (
    QUICK_LOOK_ROWS,
    apply_selected_fields,
    selected_flat_dict,
)
from negpy.desktop.view.sidebar.quick_process import QuickProcessSidebar
from negpy.desktop.view.sidebar.right_panel import _TAB_ICONS, saved_group_key
from negpy.domain.models import WorkspaceConfig
from negpy.features.exposure.models import ExposureConfig
from negpy.features.geometry.models import GeometryConfig
from negpy.features.process.models import ProcessConfig, ProcessMode
from negpy.kernel.system.config import APP_CONFIG
from negpy.services.assets.film_looks import FILM_LOOKS, build_look_config
from negpy.services.assets.presets import Presets


def _row(label: str):
    return next(row for row in QUICK_LOOK_ROWS if row.label == label)


def test_quick_rows_are_a_look_layer_not_a_conversion_layer() -> None:
    ids = {row.id for row in QUICK_LOOK_ROWS}
    assert {"exposure.density", "exposure.paper_profile", "lab.saturation", "lab.halation_strength"} <= ids
    assert {"exposure.auto_exposure", "exposure.auto_normalize_contrast", "exposure.cast_removal_strength"} & ids == set()
    assert "process.process_mode" not in ids
    assert "geometry.crop_rect" not in ids


def test_bundled_looks_are_unique_and_only_use_quick_rows() -> None:
    assert len({look.id for look in FILM_LOOKS}) == len(FILM_LOOKS)
    assert len({look.name for look in FILM_LOOKS}) == len(FILM_LOOKS)
    quick_fields = {field for row in QUICK_LOOK_ROWS for field in row.fields}
    for look in FILM_LOOKS:
        assert set(look.fields) <= quick_fields, look.name
    assert any(look.name == "Portra 400" for look in FILM_LOOKS)
    assert next(look for look in FILM_LOOKS if look.id == "tri-x-400").fields["saturation"] == 0.0


def test_a_look_keeps_process_metering_and_sharpening() -> None:
    target = replace(
        WorkspaceConfig(),
        process=replace(ProcessConfig(), process_mode=ProcessMode.E6),
        exposure=replace(ExposureConfig(), auto_exposure=False, auto_normalize_contrast=False, cast_removal_strength=0.0),
        geometry=replace(GeometryConfig(), rotation=7.0),
    )
    look = next(look for look in FILM_LOOKS if look.id == "portra-400")
    out = apply_selected_fields(build_look_config(look), target, QUICK_LOOK_ROWS)

    assert out.process.process_mode == ProcessMode.E6
    assert out.exposure.auto_exposure is False
    assert out.exposure.auto_normalize_contrast is False
    assert out.exposure.cast_removal_strength == 0.0
    assert out.geometry.rotation == 7.0
    assert out.lab.sharpen == target.lab.sharpen
    assert out.exposure.grade == look.fields["grade"]
    assert out.exposure.paper_profile == look.fields["paper_profile"]
    assert out.lab.saturation == look.fields["saturation"]


def _sidebar(*, current_hash="h0"):
    calls = []
    session = MagicMock()
    session.apply_preset_fields.side_effect = lambda cfg, rows, scope="current": calls.append((cfg, rows, scope)) or 1
    controller = SimpleNamespace(
        state=SimpleNamespace(config=WorkspaceConfig(), current_file_hash=current_hash),
        session=session,
        request_render=MagicMock(),
    )
    return QuickProcessSidebar(controller), calls, controller


def test_film_look_card_applies_every_quick_row_to_the_current_frame(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(APP_CONFIG, "presets_dir", str(tmp_path))
    sidebar, calls, controller = _sidebar()
    sidebar._apply_look(FILM_LOOKS[0])

    cfg, rows, scope = calls[0]
    assert scope == "current"
    assert rows == QUICK_LOOK_ROWS
    assert cfg.exposure.grade == FILM_LOOKS[0].fields["grade"]
    controller.request_render.assert_called_once()


def test_saved_presets_show_and_apply_only_their_quick_rows(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(APP_CONFIG, "presets_dir", str(tmp_path))
    Presets.save_preset("My look", {"density": 1.4, "saturation": 1.2, "distortion_k1": 0.01})
    sidebar, calls, controller = _sidebar()
    sidebar.refresh()

    assert sidebar.presets_grid.count() == 1
    card = sidebar.presets_grid.itemAt(0).widget()
    assert card.title_label.text() == "My look"
    card.click()

    cfg, rows, scope = calls[0]
    assert scope == "current"
    assert {row.id for row in rows} == {"exposure.density", "lab.saturation"}
    assert cfg.exposure.density == 1.4
    assert cfg.lab.saturation == 1.2
    controller.request_render.assert_called_once()


def test_a_preset_with_only_non_look_settings_is_not_shown(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(APP_CONFIG, "presets_dir", str(tmp_path))
    Presets.save_preset("Crop only", {"distortion_k1": 0.01})
    sidebar, _calls, _controller = _sidebar()
    sidebar.refresh()

    assert sidebar.presets_grid.count() == 0
    assert not sidebar.presets_empty.isHidden()


def test_save_current_uses_the_quick_rows(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(APP_CONFIG, "presets_dir", str(tmp_path))
    Presets.save_preset("Existing", {"density": 1.2})
    sidebar, _calls, _controller = _sidebar()
    density = _row("Print Density")

    dialog = MagicMock()
    dialog.exec.return_value = QDialog.DialogCode.Accepted
    dialog.name.return_value = "Quick Look"
    dialog.selected.return_value = [density]
    with patch("negpy.desktop.view.sidebar.quick_process.GranularSettingsDialog", return_value=dialog):
        sidebar._save_current()

    assert Presets.load_preset("Quick Look") == selected_flat_dict(sidebar.state.config, [density])


def test_save_is_disabled_without_a_frame(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(APP_CONFIG, "presets_dir", str(tmp_path))
    sidebar, _calls, _controller = _sidebar(current_hash="")
    sidebar.refresh()
    assert not sidebar.save_btn.isEnabled()


def test_quick_process_is_an_outer_right_panel_tab() -> None:
    assert "quick" in _TAB_ICONS
    assert saved_group_key("quick", ["roll", "frame", "quick"]) == "quick"
