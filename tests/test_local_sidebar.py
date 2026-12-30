"""Dodge & Burn panel: the per-mask Burn and Grade controls, and how a mask is
labelled once it carries a grade as well as (or instead of) print exposure."""

from dataclasses import replace
from unittest.mock import MagicMock

from PyQt6.QtWidgets import QPushButton

from negpy.desktop.session import AppState, ToolMode
from negpy.desktop.view.keyboard_shortcuts import _toggle_tool_button
from negpy.desktop.view.sidebar.local import LocalSidebar
from negpy.desktop.view.styles.theme import THEME
from negpy.features.local.models import LocalAdjustmentsConfig, LocalMask, MaskKey, MaskShape
from negpy.features.process.models import ProcessMode

SQUARE = ((0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8))


def _sidebar(*masks: LocalMask, selected: int = 0):
    controller = MagicMock()
    controller.state = AppState()
    cfg = controller.state.config
    controller.state.config = replace(cfg, local=LocalAdjustmentsConfig(masks=masks))
    controller.state.local_selected_mask = selected
    return controller, LocalSidebar(controller)


def _row_text(sidebar: LocalSidebar, index: int = 0) -> str:
    """The mask row label. It is the second widget, after the shape icon."""
    row = sidebar.mask_list.itemWidget(sidebar.mask_list.item(index))
    return row.layout().itemAt(1).widget().text()


def test_grade_slider_is_disabled_without_a_selection(qapp):
    _, sidebar = _sidebar(selected=-1)
    sidebar.sync_ui()

    assert not sidebar.grade_slider.isEnabled()


def test_the_mask_controls_show_only_for_a_selected_mask(qapp):
    controller, sidebar = _sidebar(selected=-1)
    sidebar.sync_ui()
    assert sidebar.selected_block.isHidden() and sidebar.mask_hint.text().startswith("Draw a mask")

    controller, sidebar = _sidebar(LocalMask(vertices=SQUARE, stops=1.0), selected=-1)
    sidebar.sync_ui()
    assert sidebar.selected_block.isHidden() and sidebar.mask_hint.text() == "Click a mask to change it."

    controller.state.local_selected_mask = 0
    sidebar.sync_ui()
    assert not sidebar.selected_block.isHidden() and sidebar.mask_hint.isHidden()

    _set_mode(controller, ProcessMode.E6)
    sidebar.sync_ui()
    assert not sidebar.selected_block.isHidden() and sidebar.mask_hint.isHidden()


def test_grade_slider_syncs_from_the_selected_mask(qapp):
    _, sidebar = _sidebar(
        LocalMask(vertices=SQUARE, stops=1.0, grade=-20.0),
        LocalMask(vertices=SQUARE, stops=-0.5, grade=15.0),
        selected=1,
    )
    sidebar.sync_ui()

    assert sidebar.grade_slider.isEnabled()
    assert sidebar.grade_slider.value() == 15.0


def test_moving_the_grade_slider_edits_only_that_mask(qapp):
    controller, sidebar = _sidebar(LocalMask(vertices=SQUARE, stops=1.0), selected=0)
    sidebar.sync_ui()

    # setValue is the external-sync path and blocks signals; adjust_by is a gesture.
    sidebar.grade_slider.adjust_by(-25.0)

    controller.update_selected_local_mask.assert_called_with(grade=-25.0)


def test_moving_the_flash_slider_edits_only_that_mask(qapp):
    controller, sidebar = _sidebar(LocalMask(vertices=SQUARE, stops=1.0), selected=0)
    sidebar.sync_ui()

    sidebar.flash_slider.adjust_by(0.3)

    controller.update_selected_local_mask.assert_called_with(flash=0.3)


def test_flash_slider_is_off_on_a_tone_limited_mask(qapp):
    _, sidebar = _sidebar(LocalMask(vertices=SQUARE, stops=1.0, flash=0.4, key=MaskKey.HIGHLIGHTS), selected=0)
    sidebar.sync_ui()

    assert not sidebar.flash_slider.isEnabled()
    assert sidebar.flash_slider.value() == 0.4  # the value is kept for when the limit comes off


def test_a_tone_limited_masks_flash_is_not_listed(qapp):
    _, sidebar = _sidebar(LocalMask(vertices=SQUARE, stops=1.0, flash=0.4, key=MaskKey.HIGHLIGHTS))
    sidebar.sync_ui()

    assert "flash" not in _row_text(sidebar)


def test_a_flash_only_mask_is_labelled_flash(qapp):
    _, sidebar = _sidebar(LocalMask(vertices=SQUARE, stops=0.0, flash=0.25))
    sidebar.sync_ui()

    assert "Flash" in _row_text(sidebar) and "flash 0.25" in _row_text(sidebar)


def test_a_grade_only_mask_is_labelled_grade(qapp):
    """Strength 0 with a grade is neither dodge nor burn, and an EV of +0.00 would
    read as a dodge that does nothing."""
    _, sidebar = _sidebar(LocalMask(vertices=SQUARE, stops=0.0, grade=-30.0))
    sidebar.sync_ui()

    assert "Grade" in _row_text(sidebar) and "-30 R" in _row_text(sidebar)
    assert "st" not in _row_text(sidebar)


def test_a_burn_with_a_grade_shows_both(qapp):
    _, sidebar = _sidebar(LocalMask(vertices=SQUARE, stops=1.0, grade=-20.0))
    sidebar.sync_ui()

    text = _row_text(sidebar)
    assert "Burn" in text and "+1.00 st" in text and "-20 R" in text


def test_burn_slider_syncs_and_is_exposure_signed(qapp):
    """Positive is a burn, matching Print Density and the Finishing edge burn."""
    controller, sidebar = _sidebar(LocalMask(vertices=SQUARE, stops=0.75), selected=0)
    sidebar.sync_ui()

    assert sidebar.burn_slider.value() == 0.75
    assert "Burn" in _row_text(sidebar)

    sidebar.burn_slider.adjust_by(-1.5)
    controller.update_selected_local_mask.assert_called_with(stops=-0.75)


def test_a_dodge_is_a_negative_burn(qapp):
    _, sidebar = _sidebar(LocalMask(vertices=SQUARE, stops=-0.5))
    sidebar.sync_ui()

    text = _row_text(sidebar)
    assert "Dodge" in text and "-0.50 st" in text


def test_a_fresh_mask_starts_at_the_frames_own_exposure(qapp):
    """Default 0 stops: drawing a mask must not change the print until it is given
    a value, so the range can run the full +/-2 stops either way."""
    _, sidebar = _sidebar(LocalMask(vertices=SQUARE))
    sidebar.sync_ui()

    assert sidebar.burn_slider.value() == 0.0
    assert (sidebar.burn_slider._min, sidebar.burn_slider._max) == (-2.0, 2.0)
    assert "Grade" in _row_text(sidebar)


def test_each_draw_tool_arms_its_own_mode(qapp):
    controller, sidebar = _sidebar(LocalMask(vertices=SQUARE))
    for btn, mode in (
        (sidebar.draw_btn, ToolMode.LOCAL_DRAW),
        (sidebar.oval_btn, ToolMode.LOCAL_OVAL),
        (sidebar.gradient_btn, ToolMode.LOCAL_GRADIENT),
    ):
        btn.setChecked(True)
        controller.set_active_tool.assert_called_with(mode)
        btn.setChecked(False)
        controller.set_active_tool.assert_called_with(ToolMode.NONE)


def test_feather_is_inert_on_a_card_edge(qapp):
    """The handle distance sets the softness, so the slider does not apply."""
    _, sidebar = _sidebar(LocalMask(vertices=((0.2, 0.5), (0.8, 0.5)), shape=MaskShape.GRADIENT))
    sidebar.sync_ui()

    assert not sidebar.feather_slider.isEnabled()
    assert sidebar.burn_slider.isEnabled()


def test_the_row_invert_toggle_syncs_and_flips_that_mask(qapp):
    """Invert sits on the row like the eye and trash, so it acts on its own mask, selected or not."""
    controller, sidebar = _sidebar(LocalMask(vertices=SQUARE, stops=1.0), LocalMask(vertices=SQUARE, stops=1.0, invert=True), selected=0)
    sidebar.sync_ui()

    row = sidebar.mask_list.itemWidget(sidebar.mask_list.item(1))
    invert = row.layout().itemAt(3).widget()
    assert invert.isChecked()
    invert.click()

    controller.set_local_mask_inverted.assert_called_with(1, False)


def test_the_shape_icon_click_toggles_enabled(qapp):
    """Clicking the shape icon flips the mask's current enabled state."""
    controller, sidebar = _sidebar(LocalMask(vertices=SQUARE, stops=1.0, enabled=True))
    sidebar.sync_ui()

    row = sidebar.mask_list.itemWidget(sidebar.mask_list.item(0))
    shape_btn = row.layout().itemAt(0).widget()
    shape_btn.click()

    controller.set_local_mask_enabled.assert_called_with(0, False)


def test_a_disabled_mask_grays_out_its_row_text(qapp):
    _, sidebar = _sidebar(LocalMask(vertices=SQUARE, stops=1.0, enabled=False))
    sidebar.sync_ui()

    row = sidebar.mask_list.itemWidget(sidebar.mask_list.item(0))
    label = row.layout().itemAt(1).widget()
    assert THEME.text_muted in label.styleSheet()


def test_grabbing_a_slider_tells_the_canvas_to_drop_the_tint(qapp):
    """The mask tint sits over the area being judged, so it steps aside for the gesture."""
    controller, sidebar = _sidebar(LocalMask(vertices=SQUARE, stops=1.0))
    sidebar.sync_ui()

    for slider in (sidebar.burn_slider, sidebar.grade_slider, sidebar.feather_slider):
        controller.local_drag_changed.emit.reset_mock()
        slider.slider.setSliderDown(True)
        controller.local_drag_changed.emit.assert_called_once_with(True)
        slider.slider.setSliderDown(False)
        controller.local_drag_changed.emit.assert_called_with(False)


def test_all_tones_leaves_the_zone_controls_off(qapp):
    _, sidebar = _sidebar(LocalMask(vertices=SQUARE, stops=1.0))
    sidebar.sync_ui()

    assert sidebar.tone_btn.currentIndex() == 0
    assert not sidebar.key_zone_slider.isEnabled()
    assert not sidebar.key_softness_slider.isEnabled()


def test_choosing_highlights_limits_the_selected_mask(qapp):
    controller, sidebar = _sidebar(LocalMask(vertices=SQUARE, stops=1.0))
    sidebar.sync_ui()

    sidebar.tone_btn.setCurrentIndex(1)

    controller.update_selected_local_mask.assert_called_with(key=MaskKey.HIGHLIGHTS)


def test_a_limited_mask_syncs_its_zone_and_names_it_in_the_row(qapp):
    _, sidebar = _sidebar(LocalMask(vertices=SQUARE, stops=1.0, key=MaskKey.SHADOWS, key_zone=4.0, key_softness=2.0))
    sidebar.sync_ui()

    assert sidebar.tone_btn.currentIndex() == 2
    assert sidebar.key_zone_slider.isEnabled() and sidebar.key_zone_slider.value() == 4.0
    assert sidebar.key_softness_slider.value() == 2.0
    assert "≤IV" in _row_text(sidebar)


def test_moving_the_tone_zone_edits_the_mask(qapp):
    controller, sidebar = _sidebar(LocalMask(vertices=SQUARE, stops=1.0, key=MaskKey.HIGHLIGHTS))
    sidebar.sync_ui()

    sidebar.key_zone_slider.adjust_by(1.0)

    controller.update_selected_local_mask.assert_called_with(key_zone=7.0)


def test_a_fifth_mask_cannot_be_limited(qapp):
    """Four limited masks fill the GPU's shape planes; a fifth would print unlimited."""
    limited = [LocalMask(vertices=SQUARE, stops=1.0, key=MaskKey.HIGHLIGHTS) for _ in range(4)]
    _, sidebar = _sidebar(*limited, LocalMask(vertices=SQUARE, stops=1.0), selected=4)
    sidebar.sync_ui()

    assert not sidebar.tone_btn.is_choice_enabled(1)
    assert not sidebar.tone_btn.is_choice_enabled(2)
    assert sidebar.tone_btn.currentIndex() == 0


def test_a_limited_mask_among_four_stays_editable(qapp):
    limited = [LocalMask(vertices=SQUARE, stops=1.0, key=MaskKey.HIGHLIGHTS) for _ in range(4)]
    _, sidebar = _sidebar(*limited, selected=2)
    sidebar.sync_ui()

    assert sidebar.tone_btn.is_choice_enabled(2)


def test_the_masks_header_counts_the_frames_masks(qapp):
    _, sidebar = _sidebar(LocalMask(vertices=SQUARE, stops=1.0), LocalMask(vertices=SQUARE, stops=-0.5))
    sidebar.sync_ui()
    assert sidebar.masks_header.text() == "MASKS · 2"


def _set_mode(controller, mode: ProcessMode) -> None:
    cfg = controller.state.config
    controller.state.config = replace(cfg, process=replace(cfg.process, process_mode=mode))


def test_a_slide_keeps_the_panel_without_flash(qapp):
    """Flash lights the paper, and a slide renders on none. Its value stays for the negative."""
    controller, sidebar = _sidebar(LocalMask(vertices=SQUARE, stops=1.0, flash=0.4))
    controls = (
        sidebar.draw_btn,
        sidebar.oval_btn,
        sidebar.gradient_btn,
        sidebar.mask_list,
        sidebar.burn_slider,
        sidebar.grade_slider,
        sidebar.feather_slider,
        sidebar.tone_btn,
        sidebar.yellow_slider,
    )
    for mode in (ProcessMode.C41, ProcessMode.E6):
        _set_mode(controller, mode)
        sidebar.sync_ui()
        assert all(w.isEnabled() and not w.isHidden() for w in controls)
        assert not sidebar.filtration_fold.content.isHidden()
        assert sidebar.flash_slider.isHidden() == (mode == ProcessMode.E6)
        assert sidebar.burn_slider.value() == 1.0 and sidebar.flash_slider.value() == 0.4

        assert ("flash" in _row_text(sidebar)) == (mode == ProcessMode.C41)

    cfg = controller.state.config
    controller.state.config = replace(cfg, process=replace(cfg.process, slide_bw=True))
    sidebar.sync_ui()
    assert sidebar.filtration_fold.content.isHidden()

    controller.state.config = replace(cfg, process=replace(cfg.process, positive_source=True))
    sidebar.sync_ui()
    assert sidebar.flash_slider.isHidden() and "flash" not in _row_text(sidebar)


def test_a_slide_mask_takes_a_tone_limit(qapp):
    controller, sidebar = _sidebar(LocalMask(vertices=SQUARE, stops=1.0, key=MaskKey.HIGHLIGHTS, key_zone=6.0))
    _set_mode(controller, ProcessMode.E6)
    sidebar.sync_ui()
    assert not sidebar.tone_limit_rail.isHidden() and "VI" in _row_text(sidebar)
    assert sidebar.key_zone_slider.isEnabled() and sidebar.key_softness_slider.isEnabled()
    assert sidebar.key_zone_slider.value() == 6.0


def test_a_slide_keeps_an_armed_mask_tool(qapp):
    controller, sidebar = _sidebar()
    controller.state.active_tool = ToolMode.LOCAL_OVAL
    _set_mode(controller, ProcessMode.E6)
    sidebar.sync_ui()

    controller.cancel_active_tool.assert_not_called()
    assert sidebar.oval_btn.isChecked()


def test_a_grayed_tool_shortcut_shows_its_tab_without_arming(qapp):
    window = MagicMock()
    button = QPushButton("Draw")
    button.setCheckable(True)
    button.setEnabled(False)

    _toggle_tool_button(window, "tone", button)

    window.right_panel.show_tab_by_key.assert_called_once_with("tone")
    assert not button.isChecked()
    window.controller.set_status.assert_called_once_with("Draw not available", 1500, kind="warning")

    button.setEnabled(True)
    _toggle_tool_button(window, "tone", button)
    assert button.isChecked()


def test_a_shortcut_puts_down_an_armed_tool_on_a_grayed_page(qapp):
    window = MagicMock()
    button = QPushButton("Heal")
    button.setCheckable(True)
    button.setChecked(True)
    button.setEnabled(False)

    _toggle_tool_button(window, "finish", button)

    assert not button.isChecked()
    window.controller.set_status.assert_not_called()


def _row_color(sidebar: LocalSidebar, index: int = 0) -> str:
    row = sidebar.mask_list.itemWidget(sidebar.mask_list.item(index))
    return row.layout().itemAt(1).widget().styleSheet()


def test_mask_rows_take_the_color_vision_dodge_and_burn_colors(qapp):
    from negpy.desktop.view.styles.color_vision import palette_for

    controller, sidebar = _sidebar(LocalMask(vertices=SQUARE, stops=-0.5), LocalMask(vertices=SQUARE, stops=1.0), selected=-1)
    controller.state.color_vision = "tritan"
    sidebar.sync_ui()

    dodge, burn = palette_for("tritan").dodge_burn
    assert dodge in _row_color(sidebar, 0) and burn in _row_color(sidebar, 1)

    controller.state.local_selected_mask = 1
    sidebar.sync_ui()
    assert dodge in _row_color(sidebar, 0) and THEME.text_primary in _row_color(sidebar, 1)


def test_a_color_vision_change_rebuilds_the_rows(qapp):
    controller, _sidebar_ = _sidebar()
    controller.session.color_vision_changed.connect.assert_called_with(_sidebar_.sync_ui)


def test_moving_a_filter_slider_edits_only_that_mask(qapp):
    controller, sidebar = _sidebar(LocalMask(vertices=SQUARE, stops=1.0), selected=0)
    sidebar.sync_ui()

    sidebar.yellow_slider.adjust_by(0.3)

    controller.update_selected_local_mask.assert_called_with(yellow=0.3)


def test_a_filter_only_mask_is_labelled_filtration(qapp):
    _, sidebar = _sidebar(LocalMask(vertices=SQUARE, yellow=0.3))
    sidebar.sync_ui()

    assert "Filtration" in _row_text(sidebar) and "Y+0.30" in _row_text(sidebar)


def test_black_and_white_hides_the_mask_filtration(qapp):
    controller, sidebar = _sidebar(LocalMask(vertices=SQUARE, stops=1.0, yellow=0.3))
    cfg = controller.state.config
    controller.state.config = replace(cfg, process=replace(cfg.process, process_mode=ProcessMode.BW))
    sidebar.sync_ui()

    assert sidebar.filtration_fold.content.isHidden()
    assert "Y+0.30" not in _row_text(sidebar)
