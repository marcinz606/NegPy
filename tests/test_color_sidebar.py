from dataclasses import replace
from unittest.mock import MagicMock, patch

from negpy.desktop.session import AppState
from negpy.desktop.view.sidebar.color import ColorSidebar
from negpy.features.exposure.logic import wb_to_kelvin
from negpy.features.process.models import ProcessMode


def _sidebar():
    controller = MagicMock()
    controller.state = AppState()
    controller.session.repo.get_global_setting.return_value = None
    return controller, ColorSidebar(controller)


def test_region_selector_retargets_sliders_and_temperature(qapp):
    controller, sidebar = _sidebar()
    cfg = controller.state.config
    controller.state.config = replace(
        cfg,
        exposure=replace(cfg.exposure, wb_magenta=0.2, shadow_cyan=0.1, shadow_magenta=-0.3, shadow_yellow=0.4),
    )
    sidebar.sync_ui()

    # Global page: global values.
    assert abs(sidebar.magenta_slider.value() - 0.2) < 1e-9
    assert abs(sidebar.temp_slider.value() - wb_to_kelvin(0.2, 0.0)) < 1.0

    # Shadows page: sliders and temperature lever retarget to the shadow pair,
    # and the WB picker is scoped to the region via AppState.
    sidebar.region_btn.setCurrentIndex(1)
    assert abs(sidebar.cyan_slider.value() - 0.1) < 1e-9
    assert abs(sidebar.magenta_slider.value() - (-0.3)) < 1e-9
    assert abs(sidebar.yellow_slider.value() - 0.4) < 1e-9
    assert abs(sidebar.temp_slider.value() - wb_to_kelvin(-0.3, 0.4)) < 1.0
    assert controller.state.wb_pick_region == 1
    assert sidebar._temp_pair(controller.state.config.exposure) == (-0.3, 0.4)


def test_temperature_writes_selected_region_fields(qapp):
    controller, sidebar = _sidebar()
    sidebar.region_btn.setCurrentIndex(2)

    sidebar._on_temp_changed(4500.0)

    call = controller.apply_config.call_args
    assert call is not None
    new_exposure = call.args[0].exposure
    assert new_exposure.highlight_magenta != 0.0 or new_exposure.highlight_yellow != 0.0
    assert new_exposure.wb_magenta == 0.0 and new_exposure.wb_yellow == 0.0


def test_cast_removal_is_a_filtration_field(qapp):
    controller, sidebar = _sidebar()
    cfg = controller.state.config
    controller.state.config = replace(cfg, exposure=replace(cfg.exposure, cast_removal_strength=0.3))
    sidebar.sync_ui()
    assert abs(sidebar.cast_removal_slider.value() - 0.3) < 1e-9

    sidebar.cast_removal_slider.valueCommitted.emit(0.6)
    applied = controller.apply_config.call_args.args[0]
    assert applied.exposure.cast_removal_strength == 0.6


def test_cast_removal_shows_wherever_the_render_honours_it(qapp):
    """A shown slider the render ignores is a dead control, and a hidden one it honours strands a
    live setting. The frame carries grays across the meter's three luma bands."""
    import numpy as np

    from negpy.desktop.view.sidebar.controls_panel import ControlsPanel
    from negpy.domain.models import WorkspaceConfig
    from negpy.services.rendering.engine import DarkroomEngine

    controller = MagicMock()
    controller.state = AppState()
    controller.active_diptych.return_value = None
    panel = ControlsPanel(controller)
    rng = np.random.default_rng(4)
    v = np.geomspace(5e-4, 0.9, 64 * 64).astype(np.float32).reshape(64, 64)
    img = np.ascontiguousarray(np.stack([v, v * 0.9, v * 0.78], -1) + rng.uniform(0, 1e-4, (64, 64, 3)).astype(np.float32))

    for mode, source in ((ProcessMode.C41, None), (ProcessMode.E6, None), (ProcessMode.BW, None), (ProcessMode.BW, True)):
        base = replace(WorkspaceConfig(), process=replace(WorkspaceConfig().process, process_mode=mode, source_color=source))
        renders = [
            DarkroomEngine().process(
                img, replace(base, exposure=replace(base.exposure, cast_removal_strength=s)), f"cast_{mode}_{source}_{s}"
            )
            for s in (0.0, 1.0)
        ]
        controller.state.config = base
        panel._sync_all_sidebars()
        shown = not panel.color_section.isHidden() and panel.color_sidebar.color_block.isVisibleTo(panel.color_section)
        shown = shown and not panel.color_sidebar.cast_removal_slider.isHidden()
        assert shown == (not np.allclose(renders[0], renders[1])), (mode, source)


def test_the_filter_shows_wherever_the_render_honours_it(qapp):
    """The B&W contrast Filter shows only on a color negative printed in B&W, where it changes the print."""
    import numpy as np

    from negpy.desktop.view.sidebar.controls_panel import ControlsPanel
    from negpy.domain.models import WorkspaceConfig
    from negpy.features.exposure.models import BwFilter
    from negpy.services.rendering.engine import DarkroomEngine

    controller = MagicMock()
    controller.state = AppState()
    controller.active_diptych.return_value = None
    panel = ControlsPanel(controller)
    rng = np.random.default_rng(5)
    v = np.geomspace(5e-3, 0.9, 64 * 64).astype(np.float32).reshape(64, 64)
    img = np.ascontiguousarray(np.stack([v, v[::-1] * 0.8, v.T * 0.6], -1) + rng.uniform(0, 1e-4, (64, 64, 3)).astype(np.float32))

    cases = [(ProcessMode.C41, True), (ProcessMode.BW, None), (ProcessMode.BW, False), (ProcessMode.BW, True)]
    for mode, source in cases:
        base = replace(WorkspaceConfig(), process=replace(WorkspaceConfig().process, process_mode=mode, source_color=source))
        renders = [
            DarkroomEngine().process(img, replace(base, exposure=replace(base.exposure, bw_filter=f)), f"filter_{mode}_{source}_{f}")
            for f in (BwFilter.NONE, BwFilter.RED_25)
        ]
        controller.state.config = base
        panel._sync_all_sidebars()
        shown = not panel.color_section.isHidden() and panel.color_sidebar.filter_block.isVisibleTo(panel.color_section)
        assert shown == (not np.allclose(renders[0], renders[1])), (mode, source)


def test_the_filter_combo_writes_bw_filter(qapp):
    from negpy.features.exposure.models import BwFilter

    controller, sidebar = _sidebar()
    sidebar.filter_combo.setCurrentIndex(sidebar.filter_combo.findData(BwFilter.ORANGE_21))

    assert controller.apply_config.call_args.args[0].exposure.bw_filter == BwFilter.ORANGE_21


def test_the_mode_blocks_do_not_paint_over_the_card(qapp):
    _controller, sidebar = _sidebar()
    for block in (sidebar.filter_block, sidebar.color_block):
        assert block.objectName() == "collapsible_content_body"


def test_the_card_count_in_bw_is_the_filter_alone(qapp):
    from negpy.desktop.view.sidebar.controls_panel import ControlsPanel
    from negpy.domain.models import WorkspaceConfig
    from negpy.features.exposure.models import BwFilter

    controller = MagicMock()
    controller.state = AppState()
    controller.active_diptych.return_value = None
    panel = ControlsPanel(controller)
    base = WorkspaceConfig()
    leftover = replace(base.exposure, wb_cyan=0.3, cast_removal_strength=0.25, bw_filter=BwFilter.RED_25)
    counts = {}
    for mode in (ProcessMode.C41, ProcessMode.BW):
        controller.state.config = replace(base, process=replace(base.process, process_mode=mode, source_color=True), exposure=leftover)
        panel._sync_modified_dots()
        counts[mode] = panel.color_section.modified_count
    assert counts == {ProcessMode.C41: 2, ProcessMode.BW: 1}


def _with_process(controller, **process):
    cfg = controller.state.config
    controller.state.config = replace(cfg, process=replace(cfg.process, **process))


def test_auto_wb_shows_for_color_negatives_and_its_strength_while_on(qapp):
    controller, sidebar = _sidebar()

    sidebar.sync_ui()
    assert not sidebar.auto_wb_btn.isHidden() and sidebar.auto_wb_rail.isHidden()

    _with_process(controller, auto_wb=True, auto_wb_strength=0.4)
    sidebar.sync_ui()
    assert sidebar.auto_wb_btn.isChecked() and not sidebar.auto_wb_rail.isHidden()
    assert abs(sidebar.auto_wb_strength_slider.value() - 0.4) < 1e-9
    controller.set_auto_wb.assert_not_called()

    _with_process(controller, process_mode=ProcessMode.E6)
    sidebar.sync_ui()
    assert sidebar.auto_wb_btn.isHidden() and sidebar.auto_wb_rail.isHidden()


def test_auto_wb_rests_where_the_frame_does_not_measure_its_own_white(qapp):
    controller, sidebar = _sidebar()
    for off in ({"lock_bounds": True}, {"use_color_average": True}, {"manual_dmax": (-2.0, -2.0, -2.0)}):
        plain = controller.state.config
        _with_process(controller, **off)
        sidebar.sync_ui()
        assert not sidebar.auto_wb_btn.isEnabled() and not sidebar.auto_wb_strength_slider.isEnabled(), off
        controller.state.config = plain
        sidebar.sync_ui()
        assert sidebar.auto_wb_btn.isEnabled()


def test_the_auto_wb_controls_act_on_this_photo(qapp):
    controller, sidebar = _sidebar()

    sidebar.auto_wb_btn.click()
    controller.set_auto_wb.assert_called_once_with(True)

    sidebar.auto_wb_strength_slider.valueChanged.emit(0.3)
    controller.set_auto_wb_strength.assert_called_once_with(0.3, persist=False)
    sidebar.auto_wb_strength_slider.valueCommitted.emit(0.3)
    assert controller.set_auto_wb_strength.call_args.args == (0.3,) and not controller.set_auto_wb_strength.call_args.kwargs


def test_auto_wb_hint_names_what_is_missing(qapp):
    controller, sidebar = _sidebar()

    def hint(ready, contrast):
        _with_process(controller, auto_wb=True, auto_wb_contrast=contrast)
        with patch("negpy.desktop.view.sidebar.color.white_model_ready", return_value=ready):
            sidebar.sync_ui()
        return "" if sidebar.auto_wb_hint.isHidden() else sidebar.auto_wb_hint.text()

    assert "download" in hint(False, (0.8, 1.2))
    assert hint(True, None) == hint(True, (0.8, 1.2)) == ""
