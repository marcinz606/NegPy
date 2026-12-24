"""Preset save/apply building blocks: selected_flat_dict row atomicity,
the flat-dict merge apply path, and preset_summary tooltips."""

from dataclasses import replace

import pytest

from negpy.desktop.settings_catalog import (
    CATALOG,
    all_rows,
    apply_selected_fields,
    preset_config,
    preset_summary,
    roll_card_rows,
    selected_flat_dict,
)
from negpy.domain.models import WorkspaceConfig
from negpy.features.process.models import DemosaicMode, ProcessMode
from negpy.services.assets.rolls import card_fields


def _row(label: str):
    return next(r for r in all_rows() if r.label == label)


def _merge(cfg: WorkspaceConfig, preset: dict) -> WorkspaceConfig:
    d = cfg.to_dict()
    d.update(preset)
    return WorkspaceConfig.from_flat_dict(d)


def test_channel_grouped_row_stores_all_channels():
    base = WorkspaceConfig()
    cfg = replace(base, process=replace(base.process, white_point_trim_red=0.1))
    data = selected_flat_dict(cfg, [_row("White Point Trim")])
    assert set(data) == {"white_point_trim_red", "white_point_trim_green", "white_point_trim_blue"}
    assert data["white_point_trim_red"] == 0.1
    assert data["white_point_trim_green"] == base.process.white_point_trim_green


def test_crosstalk_row_bundles_fields():
    data = selected_flat_dict(WorkspaceConfig(), [_row("Crosstalk")])
    assert set(data) == {"crosstalk_strength", "crosstalk_profile", "crosstalk_matrix", "crosstalk_process"}


def test_positive_source_row_is_catalogued():
    """Regression: a source-decode toggle with no catalog row can't be copied, cloned
    onto a selection, or saved into a preset — Positive needs one to batch onto
    a roll of already-positive frames rather than being set one frame at a time."""
    base = WorkspaceConfig()
    cfg = replace(base, process=replace(base.process, process_mode=ProcessMode.E6, positive_source=True))
    data = selected_flat_dict(cfg, [_row("Positive")])
    assert data == {"positive_source": True}


@pytest.mark.parametrize("card", ["film", "sensor", "fade", "demosaic", "process", "baseline", "lens", "flatfield"])
def test_every_roll_card_field_has_a_row(card):
    """Copy Card Settings, Paste and the Roll tab's Apply offer only catalog rows."""
    listed = {f for r in roll_card_rows(card) for f in r.fields}
    assert set(card_fields(card)) <= listed


def test_calibration_and_fade_restoration_copy_apart():
    """Each card's Copy Card Settings and its picker group hold only its own rows."""
    fade = {f for r in roll_card_rows("fade") for f in r.fields}
    sensor = {f for r in roll_card_rows("sensor") for f in r.fields}
    assert not fade & sensor
    assert {title for title, rows in CATALOG if any(f in fade for r in rows for f in r.fields)} == {"Fade Restoration"}


def test_pasting_highlight_recovery_remeters():
    """It rebuilds a slide's brightest pixels, which the white point is measured from."""
    base = WorkspaceConfig()
    src = replace(base, process=replace(base.process, process_mode=ProcessMode.E6, highlight_reconstruction=5))
    target = replace(
        src, process=replace(base.process, process_mode=ProcessMode.E6, local_floors=(0.1, 0.1, 0.1), local_ceils=(0.9, 0.9, 0.9))
    )
    out = apply_selected_fields(src, target, [_row("Highlight Recovery")])
    assert out.process.highlight_reconstruction == 5
    assert not out.process.is_local_initialized


def test_pasting_demosaic_preview_remeters():
    """The preview decode is what the meters read."""
    base = WorkspaceConfig()
    src = replace(base, process=replace(base.process, demosaic_preview=DemosaicMode.DCB))
    target = replace(base, process=replace(base.process, local_floors=(0.1, 0.1, 0.1), local_ceils=(0.9, 0.9, 0.9)))
    out = apply_selected_fields(src, target, [_row("Demosaic Preview")])
    assert out.process.demosaic_preview == DemosaicMode.DCB
    assert not out.process.is_local_initialized


@pytest.mark.parametrize(("level", "label"), [(0, "Off"), (2, "Blend"), (5, "Reconstruct"), (7, "Reconstruct"), (1, "Off"), (42, "Off")])
def test_highlight_recovery_shows_the_card_choice(level, label):
    from negpy.desktop.settings_catalog import _format

    assert _format(_row("Highlight Recovery"), (level,)) == label


def test_pasting_raw_decode_carries_its_values_and_leaves_white_balance():
    base = WorkspaceConfig()
    src = replace(
        base,
        process=replace(base.process, linear_raw=True, demosaic_export=DemosaicMode.DCB, highlight_reconstruction=2),
    )
    out = apply_selected_fields(src, base, roll_card_rows("demosaic"))
    assert (out.process.linear_raw, out.process.demosaic_export, out.process.highlight_reconstruction) == (False, DemosaicMode.DCB, 2)


def test_pasting_white_balance_carries_it_and_remeters():
    from negpy.desktop.settings_catalog import WHITE_BALANCE_ROW_ID, rows_by_id

    base = WorkspaceConfig()
    src = replace(base, process=replace(base.process, linear_raw=True))
    target = replace(base, process=replace(base.process, local_floors=(0.1, 0.1, 0.1), local_ceils=(0.9, 0.9, 0.9)))
    out = apply_selected_fields(src, target, [rows_by_id()[WHITE_BALANCE_ROW_ID]])
    assert out.process.linear_raw is True
    assert not out.process.is_local_initialized


def test_overlay_apply_preserves_unrelated_edits():
    base = WorkspaceConfig()
    cfg = replace(base, lab=replace(base.lab, saturation=1.4))
    merged = _merge(cfg, {"density": 2.2})
    assert merged.lab.saturation == 1.4
    assert merged.exposure.density == 2.2


def test_legacy_preset_key_migrates():
    merged = _merge(WorkspaceConfig(), {"true_black": False})
    assert merged.exposure.paper_black is True


def test_full_snapshot_preset_applies():
    base = WorkspaceConfig()
    cfg = replace(base, lab=replace(base.lab, saturation=1.4))
    merged = _merge(cfg, WorkspaceConfig().to_dict())
    assert merged == WorkspaceConfig()


def test_preset_summary_lists_stored_settings():
    s = preset_summary({"density": 1.5, "wb_cyan": 0.2, "bogus": 1})
    assert s == "Tone: Print Density\nFiltration: Cyan"


def test_preset_summary_lists_a_deliberately_default_value():
    # A preset may store a default on purpose (#656), so presence decides, not value.
    assert preset_summary({"density": WorkspaceConfig().exposure.density}) == "Tone: Print Density"


def test_preset_summary_empty_for_no_data():
    assert preset_summary({}) == ""


def _faded(white: tuple, space: str) -> WorkspaceConfig:
    base = WorkspaceConfig()
    r, g, b = white
    process = replace(
        base.process, fade_ratio_g=0.8, fade_ratio_b=0.6, fade_white_r=r, fade_white_g=g, fade_white_b=b, fade_white_space=space
    )
    return replace(base, process=process)


def test_a_pasted_fade_keeps_the_targets_camera_raw_white():
    """A camera RAW's white moves with each frame's exposure, so Paste and Apply copy only the survivals."""
    source = _faded((-0.6, -0.55, -0.65), "cam")
    target = _faded((-0.3, -0.25, -0.35), "cam")
    out = apply_selected_fields(source, target, [_row("Fade Restoration")]).process
    assert (out.fade_ratio_g, out.fade_ratio_b) == (0.8, 0.6)
    assert (out.fade_white_r, out.fade_white_g, out.fade_white_b, out.fade_white_space) == (-0.3, -0.25, -0.35, "cam")


def test_a_fade_preset_keeps_the_targets_camera_raw_white():
    data = selected_flat_dict(_faded((-0.6, -0.55, -0.65), "cam"), [_row("Fade Restoration")])
    target = replace(WorkspaceConfig(), process=replace(WorkspaceConfig().process, fade_white_r=-0.3, fade_white_space="cam"))
    out = apply_selected_fields(preset_config(data), target, [_row("Fade Restoration")]).process
    assert out.fade_ratio_b == 0.6
    assert (out.fade_white_r, out.fade_white_space) == (-0.3, "cam")


def test_a_pasted_scanner_white_copies():
    """A scanner white is the file's full scale, the same on every frame, as on a roll."""
    out = apply_selected_fields(_faded((-0.05, -0.1, -0.3), ""), WorkspaceConfig(), [_row("Fade Restoration")]).process
    assert (out.fade_white_r, out.fade_white_g, out.fade_white_b) == (-0.05, -0.1, -0.3)


def test_a_color_stock_on_a_bw_frame_is_no_edit_to_apply():
    from dataclasses import replace

    from negpy.desktop.settings_catalog import catalog_sections
    from negpy.features.process.models import ProcessMode
    from negpy.kernel.system.config import DEFAULT_WORKSPACE_CONFIG as cfg

    def stock_edited(config):
        rows = [entry for _title, entries in catalog_sections(config) for entry in entries]
        return next(edited for row, _value, edited in rows if row.fields == ("paper_profile",))

    color = replace(cfg, exposure=replace(cfg.exposure, paper_profile="frontier"))
    assert stock_edited(color)
    assert not stock_edited(replace(color, process=replace(color.process, process_mode=ProcessMode.BW)))


def test_a_pasted_fade_carries_its_crossover_table():
    """The table travels with the strength, as on a Roll push."""
    import json

    table = tuple(float(i) / 100 for i in range(16))
    source = replace(
        WorkspaceConfig(),
        process=replace(_faded((0.0, 0.0, 0.0), "").process, fade_crossover=0.5, fade_crossover_table=table, fade_crossover_space="tag"),
    )
    out = apply_selected_fields(source, WorkspaceConfig(), [_row("Fade Restoration")]).process
    assert (out.fade_crossover, out.fade_crossover_table, out.fade_crossover_space) == (0.5, table, "tag")
    data = json.loads(json.dumps(selected_flat_dict(source, [_row("Fade Restoration")])))
    out = apply_selected_fields(preset_config(data), WorkspaceConfig(), [_row("Fade Restoration")]).process
    assert out.fade_crossover_table == table and isinstance(out.fade_crossover_table, tuple)
