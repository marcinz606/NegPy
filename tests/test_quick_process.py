"""Quick Process: stock looks, saved recipes and the condensed editing controls."""

from dataclasses import replace
from unittest.mock import MagicMock, patch

import pytest
from PyQt6.QtWidgets import QDialog

from conftest import FakeController, FakeRepo
from negpy.desktop.settings_catalog import (
    QUICK_LOOK_ROWS,
    QUICK_RECIPE_ROWS,
    apply_selected_fields,
    selected_flat_dict,
)
from negpy.desktop.view.sidebar.controls_panel import ControlsPanel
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
    return next(row for row in QUICK_RECIPE_ROWS if row.label == label)


def test_quick_look_rows_are_a_look_layer_not_a_conversion_layer() -> None:
    ids = {row.id for row in QUICK_LOOK_ROWS}
    assert {"exposure.density", "exposure.paper_profile", "lab.saturation", "lab.halation_strength"} <= ids
    assert {"exposure.auto_exposure", "exposure.auto_normalize_contrast", "exposure.cast_removal_strength"} & ids == set()
    assert "process.process_mode" not in ids
    assert "geometry.crop_rect" not in ids


def test_quick_recipes_include_the_crop_metering_and_finish_cards() -> None:
    ids = {row.id for row in QUICK_RECIPE_ROWS}
    assert {
        "exposure.auto_exposure",
        "exposure.auto_normalize_contrast",
        "exposure.cast_removal_strength",
        "geometry.crop_from_auto",
        "geometry.autocrop_ratio",
        "geometry.autocrop_offset",
        "geometry.fine_rotation",
        "finish.vignette_stops",
        "finish.vignette_size",
        "finish.vignette_roundness",
        "finish.border_size",
    } <= ids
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


@pytest.fixture
def quick_env(qapp):
    controller = FakeController(FakeRepo())
    controls = ControlsPanel(controller)
    return controller, controls


def _sidebar(controller, controls, *, current_hash="h0"):
    controller.state.current_file_hash = current_hash
    calls = []
    controller.session.apply_preset_fields.side_effect = lambda cfg, rows, scope="current": calls.append((cfg, rows, scope)) or 1
    controller.request_render.reset_mock()
    return QuickProcessSidebar(controller, controls), calls, controller


def test_quick_cards_are_the_edit_groups_and_resolve(quick_env):
    controller, controls = quick_env
    sidebar, _calls, _controller = _sidebar(controller, controls)
    assert [card._title_text for card in sidebar.quick_cards] == ["Crop", "Exposure", "Correct", "Finish", "Resolve AI"]


def test_quick_resolve_card_sends_the_frame(quick_env, tmp_path):
    controller, controls = quick_env
    controller.state.current_file_path = str(tmp_path / "scan.tif")
    sidebar, _calls, _controller = _sidebar(controller, controls)
    assert sidebar.resolve_send_btn.text().strip() == "Send to Resolve"
    assert sidebar.resolve_receive_btn.text().strip() == "Bring Back…"
    sidebar.resolve_send_btn.click()
    controller.request_resolve_roundtrip.assert_called_once()


def test_quick_crop_card_and_the_normal_crop_card_have_instagram_sizes(quick_env):
    controller, controls = quick_env
    sidebar, _calls, _controller = _sidebar(controller, controls)
    assert sidebar.instagram_btn.text() == "Instagram sizes"
    assert len(sidebar.instagram_btn.choice_menu.actions()) == 3
    assert controls.autocrop_sidebar.instagram_btn.text() == "Instagram sizes"


def test_quick_finish_shows_size_and_roundness_even_at_zero_burn(quick_env):
    controller, controls = quick_env
    sidebar, _calls, _controller = _sidebar(controller, controls)
    assert not sidebar.vignette_size_slider.isHidden()
    assert not sidebar.vignette_roundness_slider.isHidden()


def test_quick_density_mirror_moves_the_real_control(quick_env):
    controller, controls = quick_env
    sidebar, _calls, _controller = _sidebar(controller, controls)
    source = controls.tone_sidebar.density_slider

    sidebar.density_slider.mirror_value(1.4, commit=True)

    assert source.value() == pytest.approx(1.4)


def test_quick_auto_crop_button_calls_the_controller(quick_env):
    controller, controls = quick_env
    sidebar, _calls, _controller = _sidebar(controller, controls)

    sidebar.auto_crop_btn.click()

    controller.apply_auto_crop.assert_called_once()


def test_quick_auto_density_checkbox_edits_exposure(quick_env):
    controller, controls = quick_env
    sidebar, _calls, _controller = _sidebar(controller, controls)

    sidebar.auto_density_btn.click()

    config = controller.apply_config.call_args.args[0]
    assert config.exposure.auto_exposure is False


def test_quick_print_stock_combo_edits_the_profile(quick_env):
    controller, controls = quick_env
    sidebar, _calls, _controller = _sidebar(controller, controls)
    current = sidebar.paper_combo.currentIndex()
    other = 1 if current == 0 else 0
    key = sidebar.paper_combo.itemData(other)

    sidebar.paper_combo.setCurrentIndex(other)

    config = controller.apply_config.call_args.args[0]
    assert config.exposure.paper_profile == key


def test_film_look_card_applies_every_quick_look_row(qapp, tmp_path, quick_env, monkeypatch):
    monkeypatch.setattr(APP_CONFIG, "presets_dir", str(tmp_path))
    controller, controls = quick_env
    sidebar, calls, controller = _sidebar(controller, controls)
    sidebar._apply_look(FILM_LOOKS[0])

    cfg, rows, scope = calls[0]
    assert scope == "current"
    assert rows == QUICK_LOOK_ROWS
    assert cfg.exposure.grade == FILM_LOOKS[0].fields["grade"]
    controller.request_render.assert_called_once()


def test_saved_presets_show_and_apply_their_quick_recipe_rows(qapp, tmp_path, quick_env, monkeypatch):
    monkeypatch.setattr(APP_CONFIG, "presets_dir", str(tmp_path))
    Presets.save_preset(
        "My look",
        {"density": 1.4, "saturation": 1.2, "vignette_stops": 0.4, "distortion_k1": 0.01},
    )
    controller, controls = quick_env
    sidebar, calls, controller = _sidebar(controller, controls)
    sidebar.refresh()

    assert sidebar.presets_grid.count() == 1
    card = sidebar.presets_grid.itemAt(0).widget()
    assert card.title_label.text() == "My look"
    card.click()

    cfg, rows, scope = calls[0]
    assert scope == "current"
    assert {row.id for row in rows} == {"exposure.density", "lab.saturation", "finish.vignette_stops"}
    assert cfg.exposure.density == 1.4
    assert cfg.lab.saturation == 1.2
    controller.request_render.assert_called_once()


def test_a_preset_with_only_non_quick_settings_is_not_shown(qapp, tmp_path, quick_env, monkeypatch):
    monkeypatch.setattr(APP_CONFIG, "presets_dir", str(tmp_path))
    Presets.save_preset("Optics only", {"distortion_k1": 0.01})
    controller, controls = quick_env
    sidebar, _calls, _controller = _sidebar(controller, controls)
    sidebar.refresh()

    assert sidebar.presets_grid.count() == 0
    assert not sidebar.presets_empty.isHidden()


def test_save_current_uses_the_quick_recipe_rows(qapp, tmp_path, quick_env, monkeypatch):
    monkeypatch.setattr(APP_CONFIG, "presets_dir", str(tmp_path))
    Presets.save_preset("Existing", {"density": 1.2})
    controller, controls = quick_env
    sidebar, _calls, _controller = _sidebar(controller, controls)
    density = _row("Print Density")

    dialog = MagicMock()
    dialog.exec.return_value = QDialog.DialogCode.Accepted
    dialog.name.return_value = "Quick Look"
    dialog.selected.return_value = [density]
    with patch("negpy.desktop.view.sidebar.quick_process.GranularSettingsDialog", return_value=dialog):
        sidebar._save_current()

    assert dialog.limit_to_rows.call_args.args[0] == QUICK_RECIPE_ROWS
    assert Presets.load_preset("Quick Look") == selected_flat_dict(sidebar.state.config, [density])


def test_save_is_disabled_without_a_frame(qapp, tmp_path, quick_env, monkeypatch):
    monkeypatch.setattr(APP_CONFIG, "presets_dir", str(tmp_path))
    controller, controls = quick_env
    sidebar, _calls, _controller = _sidebar(controller, controls, current_hash="")
    sidebar.refresh()
    assert not sidebar.save_btn.isEnabled()


def test_quick_process_is_an_outer_right_panel_tab() -> None:
    assert "quick" in _TAB_ICONS
    assert saved_group_key("quick", ["roll", "frame", "quick"]) == "quick"
