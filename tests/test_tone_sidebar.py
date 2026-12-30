from dataclasses import replace
from unittest.mock import MagicMock

import pytest

from negpy.desktop.session import AppState
from negpy.desktop.view.sidebar.tone import ToneSidebar
from negpy.desktop.view.styles.theme import THEME
from negpy.features.process.models import ProcessMode


def test_channel_selector_retargets_and_syncs(qapp):
    controller = MagicMock()
    controller.state = AppState()
    sidebar = ToneSidebar(controller)

    cfg = controller.state.config
    controller.state.config = replace(
        cfg,
        exposure=replace(
            cfg.exposure,
            grade_trim_red=15.0,
            shadow_density=-0.45,
            highlight_density=0.2,
            shadow_grade=-12.0,
            highlight_grade=8.0,
            shadow_grade_trim_red=5.0,
            highlight_grade_trim_red=-3.0,
        ),
    )
    sidebar.sync_ui()

    # Global page: shared values, ISO-R grade slider shown.
    assert sidebar._curve_field("shadow_grade") == "shadow_grade"
    assert not sidebar.grade_slider.isHidden()
    assert sidebar.grade_trim_slider.isHidden()
    assert abs(sidebar.shadow_density_slider.value() - (-0.45)) < 1e-9
    assert abs(sidebar.highlight_density_slider.value() - 0.2) < 1e-9
    assert abs(sidebar.shadow_grade_slider.value() - (-12.0)) < 1e-9
    assert abs(sidebar.highlight_grade_slider.value() - 8.0) < 1e-9
    assert sidebar.shadow_density_slider in sidebar._global_only
    assert sidebar.highlight_density_slider in sidebar._global_only
    # Split grade follows the channel selector (per-layer trims), not global-only.
    assert sidebar.shadow_grade_slider not in sidebar._global_only
    assert sidebar.highlight_grade_slider not in sidebar._global_only
    # Long tooltips must be rich text so Qt word-wraps them; tooltips that carry
    # their own markup (shortcut chips) must not get double-escaped. Shortcut-bearing
    # sliders get their tooltips from ControlsPanel.apply_shortcut_tooltips (single
    # source), so only locally-tooltipped widgets are asserted here.
    assert sidebar.grade_trim_slider.toolTip().startswith("<qt>")
    assert "&lt;" not in sidebar.grade_trim_slider.toolTip()

    # Red page: sliders retarget to the red trims; global-only controls grey out.
    sidebar.ch_btn.setCurrentIndex(1)

    assert sidebar._curve_field("shadow_grade") == "shadow_grade_trim_red"
    assert sidebar._curve_field("highlight_grade") == "highlight_grade_trim_red"
    assert sidebar.grade_slider.isHidden()
    assert not sidebar.grade_trim_slider.isHidden()
    assert sidebar.grade_trim_slider.value() == 15.0
    assert abs(sidebar.shadow_grade_slider.value() - 5.0) < 1e-9
    assert abs(sidebar.highlight_grade_slider.value() - (-3.0)) < 1e-9
    assert sidebar.shadow_grade_slider.label.text() == "Shadows Grade R"
    assert sidebar.ch_btn._edited[1]
    for w in sidebar._global_only:
        assert not w.isEnabled()

    # Back to Global: values and enablement restore.
    sidebar.ch_btn.setCurrentIndex(0)
    assert abs(sidebar.shadow_grade_slider.value() - (-12.0)) < 1e-9
    for w in sidebar._global_only:
        assert w.isEnabled()


def test_channel_selector_hidden_in_bw(qapp):
    controller = MagicMock()
    controller.state = AppState()
    sidebar = ToneSidebar(controller)

    sidebar.sync_ui()
    assert not sidebar.ch_btn.isHidden()
    sidebar.ch_btn.setCurrentIndex(1)

    cfg = controller.state.config
    controller.state.config = replace(cfg, process=replace(cfg.process, process_mode=ProcessMode.BW))
    sidebar.sync_ui()
    assert sidebar.ch_btn.isHidden()
    # Forced back to the Global page.
    assert sidebar._channel_index() == 0
    assert not sidebar.grade_slider.isHidden()


def test_auto_density_grade_stay_on_a_raw_slide_and_a_positive(qapp):
    """Both meter a slide on the transfer curve (transfer_auto_terms), raw or Positive."""
    controller = MagicMock()
    controller.state = AppState()
    sidebar = ToneSidebar(controller)

    cfg = controller.state.config
    controller.state.config = replace(cfg, process=replace(cfg.process, process_mode=ProcessMode.E6, positive_source=False))
    sidebar.sync_ui()
    assert not sidebar.auto_btn.isHidden()

    controller.state.config = replace(controller.state.config, process=replace(controller.state.config.process, positive_source=True))
    sidebar.sync_ui()
    assert not sidebar.auto_btn.isHidden()


def test_hold_black_rides_the_auto_menu_without_lighting_it(qapp):
    controller = MagicMock()
    controller.state = AppState()
    cfg = controller.state.config
    controller.state.config = replace(
        cfg, exposure=replace(cfg.exposure, auto_exposure=False, auto_normalize_contrast=False, hold_black=True)
    )
    sidebar = ToneSidebar(controller)
    sidebar.sync_ui()
    assert sidebar.hold_black_action in sidebar.auto_btn.choice_menu.actions()
    assert sidebar.hold_black_action.isChecked()
    assert not sidebar.auto_btn.isChecked()

    sidebar.update_config_section = MagicMock()
    sidebar.hold_black_action.trigger()
    assert sidebar.update_config_section.call_args.kwargs["hold_black"] is False

    controller.state.config = replace(
        controller.state.config, process=replace(controller.state.config.process, process_mode=ProcessMode.E6)
    )
    sidebar.sync_ui()
    assert not sidebar.hold_black_action.isVisible()


def _metered_sidebar():
    from negpy.features.exposure.normalization import LogNegativeBounds

    controller = MagicMock()
    controller.state = AppState()
    controller.state.current_file_hash = "frame"
    controller.state.auto_meters["frame"] = {
        "metered_anchor": 0.6,
        "textural_range": 1.1,
        "norm_density_range": 1.4,
        "shadow_point": 0.9,
        "highlight_point": 0.03,
        "final_bounds": LogNegativeBounds((0.2, 0.5, 0.8), (1.6, 1.9, 2.1)),
    }
    return controller, ToneSidebar(controller)


def test_print_density_range_matches_its_mirrors(qapp):
    from negpy.features.exposure.placement import DENSITY_RANGE
    from negpy.features.pickbetter.models import PICK_PARAMS

    _, sidebar = _metered_sidebar()
    spin = sidebar.density_slider.spin
    pick = next(p for p in PICK_PARAMS if p.field == "density")

    assert (spin.minimum(), spin.maximum()) == DENSITY_RANGE == (pick.lo, pick.hi) == (-1.0, 3.0)


@pytest.mark.parametrize("tone_version", [1, 2])
def test_auto_driven_sliders_show_what_prints(qapp, tone_version):
    from negpy.desktop.auto_sliders import shown_values

    controller, sidebar = _metered_sidebar()
    conf = controller.state.config
    controller.state.config = replace(conf, exposure=replace(conf.exposure, tone_version=tone_version))
    sidebar.sync_ui()
    shown = shown_values(controller.state.config, controller.state.auto_meters["frame"])

    assert sidebar.density_slider.value() == pytest.approx(shown["density"], abs=0.005)
    assert sidebar.grade_slider.value() == pytest.approx(shown["grade"], abs=0.5)
    assert sidebar.highlight_density_slider.value() == pytest.approx(shown.get("highlight_density", 0.0), abs=0.005)
    # The meter's own choice is the default, so an untouched frame reads as unedited.
    for slider in (sidebar.density_slider, sidebar.grade_slider, sidebar.highlight_density_slider):
        assert not slider.property("edited")


def test_auto_driven_slider_edit_stores_the_offset(qapp):
    from negpy.desktop.auto_sliders import stored_value

    controller, sidebar = _metered_sidebar()
    sidebar.sync_ui()
    sidebar.density_slider.valueCommitted.emit(1.5)

    committed = controller.apply_config.call_args.args[0].exposure
    expected = stored_value(controller.state.config, controller.state.auto_meters["frame"], "density", 1.5)
    assert committed.density == pytest.approx(expected)
    assert committed.auto_exposure


def test_reset_on_an_auto_driven_slider_restores_the_neutral_offset(qapp):
    controller, sidebar = _metered_sidebar()
    conf = controller.state.config
    controller.state.config = replace(conf, exposure=replace(conf.exposure, density=1.3))
    sidebar.sync_ui()
    sidebar.density_slider.valueCommitted.emit(sidebar.density_slider.default_value())

    assert controller.apply_config.call_args.args[0].exposure.density == 1.0


def test_auto_toggle_flips_only_the_flag_so_the_slider_drops_the_meter(qapp):
    controller, sidebar = _metered_sidebar()
    conf = controller.state.config
    controller.state.config = replace(conf, exposure=replace(conf.exposure, density=1.2))
    sidebar.sync_ui()
    metered = sidebar.density_slider.value()

    sidebar.auto_density_action.setChecked(False)
    off = controller.apply_config.call_args.args[0]
    assert not off.exposure.auto_exposure
    assert off.exposure.density == 1.2

    controller.state.config = off
    sidebar.sync_ui()
    assert sidebar.density_slider.value() == pytest.approx(1.2)
    assert metered != pytest.approx(1.2)


def test_both_autos_toggle_together(qapp):
    controller, sidebar = _metered_sidebar()
    conf = controller.state.config
    controller.state.config = replace(conf, exposure=replace(conf.exposure, auto_exposure=True, auto_normalize_contrast=False))
    sidebar.sync_ui()
    assert not sidebar.auto_both_action.isChecked()

    sidebar.auto_both_action.trigger()
    on = controller.apply_config.call_args.args[0].exposure
    assert on.auto_exposure and on.auto_normalize_contrast

    controller.state.config = controller.apply_config.call_args.args[0]
    sidebar.sync_ui()
    assert sidebar.auto_both_action.isChecked()
    sidebar.auto_both_action.trigger()
    off = controller.apply_config.call_args.args[0].exposure
    assert not off.auto_exposure and not off.auto_normalize_contrast


def test_a_right_click_on_auto_turns_both_autos_on_then_off(qapp):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest

    controller, sidebar = _metered_sidebar()
    conf = controller.state.config
    controller.state.config = replace(conf, exposure=replace(conf.exposure, auto_exposure=True, auto_normalize_contrast=False))
    sidebar.sync_ui()

    QTest.mouseClick(sidebar.auto_btn, Qt.MouseButton.RightButton)
    on = controller.apply_config.call_args.args[0].exposure
    assert on.auto_exposure and on.auto_normalize_contrast

    controller.state.config = controller.apply_config.call_args.args[0]
    sidebar.sync_ui()
    QTest.mouseClick(sidebar.auto_btn, Qt.MouseButton.RightButton)
    off = controller.apply_config.call_args.args[0].exposure
    assert not off.auto_exposure and not off.auto_normalize_contrast


def test_bake_writes_shown_values_and_turns_both_autos_off(qapp):
    from negpy.desktop.auto_sliders import shown_values

    controller, sidebar = _metered_sidebar()
    sidebar.sync_ui()
    shown = shown_values(controller.state.config, controller.state.auto_meters["frame"])

    sidebar.auto_bake_action.trigger()

    baked = controller.apply_config.call_args.args[0].exposure
    assert not baked.auto_exposure
    assert not baked.auto_normalize_contrast
    assert "highlight_hold" in shown
    for field in ("density", "grade", "shadow_density", "highlight_density", "highlight_hold"):
        if field in shown:
            assert getattr(baked, field) == pytest.approx(shown[field], abs=0.005)


def test_bake_item_enabled_when_an_auto_is_on(qapp):
    controller, sidebar = _metered_sidebar()
    sidebar.sync_ui()
    assert sidebar.auto_bake_action.isEnabled()


def test_bake_item_disabled_when_both_autos_off(qapp):
    controller = MagicMock()
    controller.state = AppState()
    controller.state.config = replace(
        controller.state.config,
        exposure=replace(controller.state.config.exposure, auto_exposure=False, auto_normalize_contrast=False),
    )
    sidebar = ToneSidebar(controller)
    sidebar.sync_ui()
    assert not sidebar.auto_bake_action.isEnabled()


def test_confirmed_target_change_warns_but_no_change_does_not(qapp, monkeypatch):
    from PyQt6.QtWidgets import QDialog

    from negpy.desktop.view.sidebar import tone as tone_mod
    from negpy.features.exposure.models import TUNABLE_TARGETS

    controller, sidebar = _metered_sidebar()
    sidebar.sync_ui()
    sidebar._targets_snapshot = {k: 1.0 for k in TUNABLE_TARGETS}

    warned = []
    monkeypatch.setattr(tone_mod, "warn_targets_affect_unbaked", lambda parent, repo: warned.append(parent))
    monkeypatch.setattr(tone_mod, "apply_targets", lambda values: None)

    class _Changed:
        def values(self):
            return dict(sidebar._targets_snapshot, anchor_target_density=2.0)

    sidebar._on_targets_finished(_Changed(), int(QDialog.DialogCode.Accepted))
    assert len(warned) == 1

    warned.clear()

    class _Same:
        def values(self):
            return dict(sidebar._targets_snapshot)

    sidebar._on_targets_finished(_Same(), int(QDialog.DialogCode.Accepted))
    assert len(warned) == 0


def test_flat_negative_shows_the_softest_grade_hint(qapp):
    controller = MagicMock()
    controller.state = AppState()
    controller.state.current_file_hash = "flat"
    sidebar = ToneSidebar(controller)

    def warns() -> bool:
        spin = sidebar.grade_slider.spin
        return "Flat negative" in spin.toolTip() and THEME.warn_amber in spin.styleSheet()

    sidebar.sync_ui()
    assert not warns()

    flat = {"metered_anchor": 0.507, "textural_range": 0.221, "norm_density_range": 0.509, "shadow_point": 1.062, "highlight_point": 0.15}
    controller.state.auto_meters["flat"] = flat
    sidebar.sync_ui()
    assert not warns()

    cfg = controller.state.config
    controller.state.config = replace(cfg, exposure=replace(cfg.exposure, grade=170.0))
    sidebar.sync_ui()
    assert warns()

    sidebar.ch_btn.setCurrentIndex(1)
    assert not warns()


def _point_sidebar(flat=False, **process):
    controller = MagicMock()
    controller.state = AppState()
    controller.state.flat_peek = flat
    cfg = controller.state.config
    controller.state.config = replace(cfg, process=replace(cfg.process, **process))
    sidebar = ToneSidebar(controller)
    sidebar.sync_ui()
    return controller, sidebar


def test_the_channel_selector_retargets_the_points(qapp):
    _controller, sidebar = _point_sidebar(
        white_point_offset=0.1, black_point_offset=-0.05, white_point_trim_red=0.08, black_point_trim_red=-0.02
    )
    assert sidebar.white_point_slider.value() == pytest.approx(0.1)
    assert sidebar.black_point_slider.value() == pytest.approx(-0.05)

    sidebar.ch_btn.setCurrentIndex(1)
    assert sidebar.white_point_slider.value() == pytest.approx(0.08)
    assert sidebar.black_point_slider.value() == pytest.approx(-0.02)
    assert sidebar.white_point_slider.label.text() == "White Point R"
    assert sidebar.ch_btn.is_edited(1)
    assert not sidebar.ch_btn.is_edited(2)

    sidebar.ch_btn.setCurrentIndex(0)
    assert sidebar.white_point_slider.value() == pytest.approx(0.1)
    assert sidebar.white_point_slider.label.text() == "White Point"


def test_the_points_write_the_frame_not_a_roll_default(qapp):
    controller, sidebar = _point_sidebar()

    sidebar.white_point_slider.valueChanged.emit(0.1)
    dragged = controller.apply_config.call_args
    assert dragged.args[0].process.white_point_offset == 0.1
    assert dragged.kwargs == {"persist": False, "readback_metrics": False}

    sidebar.ch_btn.setCurrentIndex(2)
    sidebar.black_point_slider.valueCommitted.emit(-0.05)
    committed = controller.apply_config.call_args
    assert committed.args[0].process.black_point_trim_green == -0.05
    assert committed.kwargs == {"persist": True, "readback_metrics": True}
    controller.set_roll_default.assert_not_called()


@pytest.mark.parametrize("mode", [ProcessMode.C41, ProcessMode.E6])
def test_lock_bounds_leaves_the_points_live(qapp, mode):
    """The offsets apply after the bounds, so a locked frame can still move them."""
    _controller, sidebar = _point_sidebar(process_mode=mode, lock_bounds=True)
    for slider in (sidebar.white_point_slider, sidebar.black_point_slider):
        assert not slider.isHidden()
        assert slider.isEnabled()


@pytest.mark.parametrize("channel", [0, 1])
def test_flat_scan_leaves_only_the_points_and_the_selector_live(qapp, channel):
    _controller, sidebar = _point_sidebar(flat=True)
    sidebar.ch_btn.setCurrentIndex(channel)
    assert all(w.isEnabled() for w in (sidebar.white_point_slider, sidebar.black_point_slider, sidebar.ch_btn))
    print_only = (
        *sidebar._global_only,
        sidebar.grade_slider,
        sidebar.grade_trim_slider,
        sidebar.split_grade_fold.content,
        sidebar.aids_fold.content,
    )
    assert not any(w.isEnabled() for w in print_only)
