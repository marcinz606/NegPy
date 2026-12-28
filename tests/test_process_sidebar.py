from dataclasses import replace
from unittest.mock import MagicMock, patch

from negpy.desktop.session import AppState
from negpy.desktop.view.sidebar.process import ProcessSidebar
from negpy.features.process.models import ProcessMode


def _sidebar():
    controller = MagicMock()
    controller.state = AppState()
    return controller, ProcessSidebar(controller)


def test_analysis_region_clear_reflects_committed_region_not_just_tool_state(qapp):
    """Confirming a freehand region closes the draw tool (button unchecks), so the
    inline clear is the only remaining cue that a region is active and overriding the
    Analysis Buffer slider — it must track analysis_rect, not active_tool."""
    controller, sidebar = _sidebar()
    clear = sidebar.clear_analysis_region_btn

    sidebar.sync_ui()
    assert not clear.isVisibleTo(sidebar.analysis_region_btn)

    cfg = controller.state.config
    controller.state.config = replace(cfg, process=replace(cfg.process, analysis_rect=(0.1, 0.1, 0.9, 0.9)))
    sidebar.sync_ui()

    assert clear.isVisibleTo(sidebar.analysis_region_btn)
    assert not sidebar.analysis_region_btn.isChecked()  # tool itself is closed
    assert not sidebar.analysis_buffer_slider.isEnabled()

    controller.state.config = replace(cfg, process=replace(cfg.process, analysis_rect=None))
    sidebar.sync_ui()
    assert not clear.isVisibleTo(sidebar.analysis_region_btn)


def test_mode_buttons_track_config_and_switch_mode(qapp):
    controller, sidebar = _sidebar()
    sidebar.sync_ui()

    assert sidebar.mode_btn.currentIndex() == 0

    cfg = controller.state.config
    controller.state.config = replace(cfg, process=replace(cfg.process, process_mode=ProcessMode.E6))
    sidebar.sync_ui()
    assert sidebar.mode_btn.currentIndex() == 2
    controller.set_process_mode.assert_not_called()

    sidebar.mode_btn.setCurrentIndex(1)
    controller.set_process_mode.assert_called_once_with(ProcessMode.BW)


def test_lock_bounds_sits_in_the_analysis_row_and_hides_on_the_transparency_transfer(qapp):
    controller, sidebar = _sidebar()
    cfg = controller.state.config
    controller.state.config = replace(cfg, process=replace(cfg.process, process_mode=ProcessMode.E6))
    sidebar.sync_ui()
    assert sidebar.lock_bounds_btn.isHidden()


def test_draw_region_and_its_clear_stay_on_the_transparency_transfer(qapp):
    """The slide meters, Estimate and Remove Stain read a drawn region, so a slide keeps the tool."""
    controller, sidebar = _sidebar()
    cfg = controller.state.config
    process = replace(cfg.process, process_mode=ProcessMode.E6, analysis_rect=(0.1, 0.1, 0.9, 0.9))
    controller.state.config = replace(cfg, process=process)
    sidebar.sync_ui()
    assert not sidebar.analysis_region_btn.isHidden()
    assert sidebar.clear_analysis_region_btn.isVisibleTo(sidebar.analysis_region_btn)
    assert sidebar.reanalyze_frame_btn.isHidden()
    assert sidebar.analysis_buffer_slider.isHidden()


def test_positive_is_slide_only(qapp):
    """Positive is a Slide-only fact, so it is hidden in the negative modes and always
    live on Slide."""
    controller, sidebar = _sidebar()
    sidebar.sync_ui()
    assert sidebar.positive_source_btn.isHidden()

    cfg = controller.state.config
    controller.state.config = replace(cfg, process=replace(cfg.process, process_mode=ProcessMode.E6))
    sidebar.sync_ui()
    assert not sidebar.positive_source_btn.isHidden()
    assert sidebar.positive_source_btn.isEnabled()

    cfg = controller.state.config
    controller.state.config = replace(cfg, process=replace(cfg.process, process_mode=ProcessMode.BW))
    sidebar.sync_ui()
    assert sidebar.positive_source_btn.isHidden()


def test_positive_lives_in_mode_bar_not_the_normalization_body(qapp):
    """Whether the source is already a finished positive is a fact about the file, not
    a Normalization setting -- it lives beside Film Mode in mode_bar, at the top of the
    "Setup" card, not inside Normalization's."""
    _, sidebar = _sidebar()
    assert sidebar.positive_source_btn.parentWidget() is sidebar.mode_bar


def test_positive_toggle_reaches_the_controller(qapp):
    controller, sidebar = _sidebar()
    cfg = controller.state.config
    controller.state.config = replace(cfg, process=replace(cfg.process, process_mode=ProcessMode.E6))
    sidebar.sync_ui()

    sidebar.positive_source_btn.setChecked(True)
    controller.set_positive_source.assert_called_once_with(True)


def _row_index_containing(layout, widget) -> int:
    """Index within *layout* of the (possibly nested) row that directly holds *widget*."""
    for i in range(layout.count()):
        item = layout.itemAt(i)
        if item.widget() is widget or (item.widget() is not None and item.widget().isAncestorOf(widget)):
            return i
        row = item.layout()
        if row is not None and any(row.itemAt(j).widget() is widget for j in range(row.count())):
            return i
    raise AssertionError(f"{widget} not found in layout")


def test_the_analysis_bar_holds_everything_that_meters_this_frame(qapp):
    """What the meters read, then
    how the measurement is clipped, then the nudge on what came out. The region tool
    comes before the buffer it overrides."""
    _, sidebar = _sidebar()
    col = sidebar.analysis_bar.layout()

    order = [
        _row_index_containing(col, w)
        for w in (
            sidebar.analysis_region_btn,
            sidebar.analysis_buffer_slider,
            sidebar.luma_range_clip_slider,
            sidebar.ch_btn,
            sidebar.white_point_slider,
        )
    ]
    assert order == sorted(order)
    assert _row_index_containing(col, sidebar.clipping_hint) == 0
    assert _row_index_containing(col, sidebar.reanalyze_frame_btn) == _row_index_containing(col, sidebar.analysis_region_btn)
    assert sidebar.clear_analysis_region_btn.parentWidget() is sidebar.analysis_region_btn


def test_the_region_buttons_carry_their_names(qapp):
    _, sidebar = _sidebar()
    assert sidebar.analysis_region_btn.text().strip() == "Draw Region"
    assert sidebar.clear_analysis_region_btn.text() == "", "an icon inside the tool it clears"


def test_average_toggles_ride_the_baseline_bar_not_the_analysis(qapp):
    """Use Luma/Color Average is about the roll baseline, so it travels with the picker
    in baseline_bar, apart from the metering controls."""
    _, sidebar = _sidebar()
    assert sidebar.baseline_bar.isAncestorOf(sidebar.use_luma_avg_btn)
    for widget in (sidebar.luma_range_clip_slider, sidebar.white_point_slider):
        assert not sidebar.baseline_bar.isAncestorOf(widget)


def test_lock_bounds_shares_the_clipping_row(qapp):
    _, sidebar = _sidebar()
    col = sidebar.analysis_bar.layout()
    assert _row_index_containing(col, sidebar.lock_bounds_btn) == _row_index_containing(col, sidebar.clipping_hint)
    assert sidebar.reanalyze_frame_btn.text().strip() == "Measure Alone"
    assert sidebar.lock_bounds_btn.text().strip() == "Lock"


def test_the_point_header_folds_the_channel_row_and_its_sliders(qapp):
    """The R/G/B selector scopes White/Black Point only, so it sits under their own
    header, after the clip sliders it does not reach."""
    _, sidebar = _sidebar()
    col = sidebar.analysis_bar.layout()
    header_i = _row_index_containing(col, sidebar.point_header)
    assert header_i > _row_index_containing(col, sidebar.color_range_clip_slider)
    assert _row_index_containing(col, sidebar.ch_btn) == header_i + 1
    assert _row_index_containing(col, sidebar.white_point_slider) == header_i + 1


def test_average_toggles_sync_from_config(qapp):
    controller, sidebar = _sidebar()
    cfg = controller.state.config
    controller.state.config = replace(cfg, process=replace(cfg.process, use_luma_average=True, use_color_average=False))
    sidebar.sync_ui()
    assert sidebar.use_luma_avg_btn.isChecked()
    assert not sidebar.use_color_avg_btn.isChecked()


def test_average_toggles_hide_on_the_transparency_transfer(qapp):
    controller, sidebar = _sidebar()
    cfg = controller.state.config
    controller.state.config = replace(cfg, process=replace(cfg.process, process_mode=ProcessMode.E6))
    sidebar.sync_ui()
    assert sidebar.use_luma_avg_btn.isHidden()
    assert sidebar.use_color_avg_btn.isHidden()


def test_a_right_click_on_any_average_toggle_turns_every_average_on(qapp):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest

    controller, sidebar = _sidebar()
    controller.state.active_roll_id = "roll-1"
    controller.state.config = replace(
        controller.state.config, process=replace(controller.state.config.process, process_mode=ProcessMode.BW)
    )
    sidebar.sync_ui()
    QTest.mouseClick(sidebar.use_color_avg_btn, Qt.MouseButton.RightButton)
    controller.set_roll_average.assert_called_with(use_luma_average=True, use_color_average=True)


def test_use_luma_average_toggle_reaches_the_controller(qapp):
    controller, sidebar = _sidebar()
    sidebar.use_luma_avg_btn.setChecked(True)
    controller.set_roll_average.assert_called_with(use_luma_average=True)


def test_use_color_average_toggle_reaches_the_controller(qapp):
    controller, sidebar = _sidebar()
    sidebar.use_color_avg_btn.setChecked(True)
    controller.set_roll_average.assert_called_with(use_color_average=True)


def test_white_black_point_retarget_and_sync(qapp):
    """White/Black Point retarget through their own Global/R/G/B selector."""
    controller, sidebar = _sidebar()

    cfg = controller.state.config
    controller.state.config = replace(
        cfg,
        process=replace(
            cfg.process,
            white_point_offset=0.1,
            black_point_offset=-0.05,
            white_point_trim_red=0.08,
            black_point_trim_red=-0.02,
        ),
    )
    sidebar.sync_ui()

    assert sidebar._wp_field() == "white_point_offset"
    assert sidebar._bp_field() == "black_point_offset"
    assert abs(sidebar.white_point_slider.value() - 0.1) < 1e-9
    assert abs(sidebar.black_point_slider.value() - (-0.05)) < 1e-9

    sidebar.ch_btn.setCurrentIndex(1)

    assert sidebar._wp_field() == "white_point_trim_red"
    assert sidebar._bp_field() == "black_point_trim_red"
    assert abs(sidebar.white_point_slider.value() - 0.08) < 1e-9
    assert abs(sidebar.black_point_slider.value() - (-0.02)) < 1e-9
    assert sidebar.white_point_slider.label.text() == "White Point R"
    assert sidebar.ch_btn.is_edited(1)

    sidebar.ch_btn.setCurrentIndex(0)
    assert abs(sidebar.white_point_slider.value() - 0.1) < 1e-9
    assert sidebar.white_point_slider.label.text() == "White Point"


def test_white_black_point_stay_visible_on_the_transparency_transfer(qapp):
    """They deviate the transfer path's fixed window the same way they deviate a
    measured one (TransparencyBaseProcessor), unlike the metering
    controls above, which have nothing to act on there."""
    controller, sidebar = _sidebar()

    cfg = controller.state.config
    controller.state.config = replace(cfg, process=replace(cfg.process, process_mode=ProcessMode.E6))
    sidebar.sync_ui()

    assert not sidebar.white_point_slider.isHidden()
    assert not sidebar.black_point_slider.isHidden()
    assert sidebar.analysis_buffer_slider.isHidden()


def test_white_black_point_disabled_when_bounds_are_locked(qapp):
    """Trims shift the frozen bounds themselves, so nudging stops once locked."""
    controller, sidebar = _sidebar()

    cfg = controller.state.config
    controller.state.config = replace(cfg, process=replace(cfg.process, lock_bounds=True))
    sidebar.sync_ui()

    assert not sidebar.white_point_slider.isEnabled()
    assert not sidebar.black_point_slider.isEnabled()


def test_white_black_point_ignore_the_lock_on_the_transparency_transfer(qapp):
    """The transfer path's window is fixed, never measured, so a Lock Bounds left on
    from another frame or mode has nothing there to freeze."""
    controller, sidebar = _sidebar()

    cfg = controller.state.config
    controller.state.config = replace(cfg, process=replace(cfg.process, process_mode=ProcessMode.E6, lock_bounds=True))
    sidebar.sync_ui()

    assert sidebar.white_point_slider.isEnabled()
    assert sidebar.black_point_slider.isEnabled()


def test_white_black_point_write_the_normalization_roll_card(qapp):
    controller, sidebar = _sidebar()

    sidebar._on_white_point_changed(0.15, persist=True)
    sidebar.ch_btn.setCurrentIndex(2)
    sidebar._on_black_point_changed(-0.05, persist=True)

    calls = [(c.args[0], c.kwargs) for c in controller.set_roll_default.call_args_list]
    assert ("process", {"persist": True, "readback_metrics": True, "white_point_offset": 0.15}) in calls
    assert ("process", {"persist": True, "readback_metrics": True, "black_point_trim_green": -0.05}) in calls


def test_white_black_point_are_normalization_roll_defaults():
    from negpy.services.assets import rolls

    fields = rolls.card_fields("process")
    for layer in ("red", "green", "blue"):
        assert f"white_point_trim_{layer}" in fields and f"black_point_trim_{layer}" in fields
    assert "white_point_offset" in fields and "black_point_offset" in fields
    assert "use_luma_average" not in fields
    assert rolls.card_fields("baseline") == ("use_luma_average", "use_color_average", "use_cast_average")


def test_reanalyze_frame_measures_the_selection_again(qapp):
    controller, sidebar = _sidebar()
    sidebar.sync_ui()

    sidebar.reanalyze_frame_btn.click()

    controller.reanalyze_selection.assert_called_once_with()


def test_reanalyze_frame_is_disabled_for_a_locked_frame(qapp):
    controller, sidebar = _sidebar()
    cfg = controller.state.config
    sidebar.sync_ui()
    assert sidebar.reanalyze_frame_btn.isEnabled()

    controller.state.config = replace(cfg, process=replace(cfg.process, lock_bounds=True))
    sidebar.sync_ui()
    assert not sidebar.reanalyze_frame_btn.isEnabled()


def test_reanalyze_names_the_selection(qapp):
    controller, sidebar = _sidebar()
    controller.session.selection_is_open_frame.return_value = False
    controller.state.selected_indices = [0, 1, 2]
    cfg = controller.state.config
    controller.state.config = replace(cfg, process=replace(cfg.process, lock_bounds=True))
    sidebar.sync_ui()
    assert sidebar.reanalyze_frame_btn.isEnabled()
    assert "Measure 3 Frames Alone" in sidebar.reanalyze_frame_btn.toolTip()


def test_baseline_hint_names_where_the_bounds_came_from(qapp):
    from negpy.services.assets import rolls

    controller, sidebar = _sidebar()
    cfg = controller.state.config
    riding = dict(use_luma_average=True, locked_floors=(0.1, 0.1, 0.1), locked_ceils=(0.9, 0.9, 0.9))

    sidebar.sync_ui()
    assert not sidebar.baseline_source_hint.isVisibleTo(sidebar.baseline_bar)

    controller.state.config = replace(cfg, process=replace(cfg.process, baseline_source="frame:f003.tif", **riding))
    sidebar.sync_ui()
    assert sidebar.baseline_source_hint.isVisibleTo(sidebar.baseline_bar)
    assert sidebar.baseline_source_hint.text() == "Baseline: Frame “f003.tif”"

    with patch.object(rolls, "roll_for_id", return_value={"name": "Tri-X"}):
        controller.state.config = replace(cfg, process=replace(cfg.process, baseline_source="roll:r1", **riding))
        sidebar.sync_ui()
    assert sidebar.baseline_source_hint.text() == "Baseline: Roll “Tri-X”"

    controller.state.config = replace(cfg, process=replace(cfg.process, use_color_average=True))
    sidebar.sync_ui()
    assert sidebar.baseline_source_hint.text().startswith("No baseline yet")


def test_baseline_hint_flags_a_roll_baseline_from_an_older_analysis(qapp):
    from negpy.services.assets import rolls

    controller, sidebar = _sidebar()
    cfg = controller.state.config
    riding = dict(use_luma_average=True, locked_floors=(0.1, 0.1, 0.1), locked_ceils=(0.9, 0.9, 0.9), baseline_source="roll:r1")
    unstamped = {"name": "Tri-X", "normalization": {"floors": [0.1] * 3, "ceils": [0.9] * 3}}

    with patch.object(rolls, "roll_for_id", return_value=unstamped):
        controller.state.config = replace(cfg, process=replace(cfg.process, **riding))
        sidebar.sync_ui()
    assert sidebar.baseline_source_hint.text() == "Baseline: Roll “Tri-X”, from an older analysis"
    assert sidebar.baseline_source_hint.property("hint") == "warning"


def test_baseline_hint_warns_on_an_outlier_riding_the_average(qapp):
    from negpy.services.assets import rolls

    controller, sidebar = _sidebar()
    controller.state.current_file_hash = "h1"
    cfg = controller.state.config
    riding = dict(use_luma_average=True, locked_floors=(0.1, 0.1, 0.1), locked_ceils=(0.9, 0.9, 0.9), baseline_source="roll:r1")
    saved = {"floors": [0.1] * 3, "ceils": [0.9] * 3, "bounds_version": rolls.BOUNDS_VERSION}

    with patch.object(rolls, "roll_for_id", return_value={"name": "Tri-X", "normalization": {**saved, "outliers": ["h1"]}}):
        controller.state.config = replace(cfg, process=replace(cfg.process, **riding))
        sidebar.sync_ui()
    assert "far from the average" in sidebar.baseline_source_hint.text()
    assert sidebar.baseline_source_hint.property("hint") == "warning"

    with patch.object(rolls, "roll_for_id", return_value={"name": "Tri-X", "normalization": {**saved, "outliers": ["h2"]}}):
        sidebar.sync_ui()
    assert sidebar.baseline_source_hint.text() == "Baseline: Roll “Tri-X”"
    assert sidebar.baseline_source_hint.property("hint") == "muted"


def test_baseline_hint_says_the_roll_is_being_measured(qapp):
    controller, sidebar = _sidebar()
    controller.measuring_baseline.return_value = True
    cfg = controller.state.config
    controller.state.config = replace(cfg, process=replace(cfg.process, use_luma_average=True))
    sidebar.sync_ui()
    assert sidebar.baseline_source_hint.text() == "Measuring the average…"


def test_the_clipping_hint_reads_as_the_analysis_row_does():
    _controller, sidebar = _sidebar()

    sidebar.set_clipping(0.003, 0.012)
    assert sidebar.clipping_hint.text() == "Clipping: Sh 0.3% · Hi 1.2%"
    assert sidebar.clipping_hint.property("hint") == "warning"  # the 1% rule the stats row applies

    sidebar.set_clipping(0.0, 0.0)
    assert sidebar.clipping_hint.property("hint") == "muted"

    sidebar.set_clipping(None, None)
    assert sidebar.clipping_hint.text() == "Clipping: —"


def test_average_toggles_gray_out_without_a_roll(qapp):
    """The averages read a roll baseline; the Roll Analysis hint above says why they are gray."""
    controller, sidebar = _sidebar()
    cfg = controller.state.config
    controller.state.config = replace(cfg, process=replace(cfg.process, use_luma_average=True))
    controller.state.active_roll_id = None
    sidebar.sync_ui()
    assert sidebar.use_luma_avg_btn.isChecked()
    # A checked average can still be turned off; an unchecked one cannot be turned on.
    assert sidebar.use_luma_avg_btn.isEnabled() and not sidebar.use_color_avg_btn.isEnabled()

    controller.state.active_roll_id = "roll-1"
    sidebar.sync_ui()
    assert sidebar.use_luma_avg_btn.isEnabled() and sidebar.use_color_avg_btn.isEnabled()


def test_hand_picks_gray_out_while_the_frame_prints_on_the_roll_average(qapp):
    """The render ignores Dmin/Dmax when Luma and Color both ride, so the picks say so."""
    controller, sidebar = _sidebar()
    cfg = controller.state.config
    controller.state.config = replace(cfg, process=replace(cfg.process, use_luma_average=True, use_color_average=True))
    sidebar.sync_ui()

    assert not sidebar.dmin_btn.isEnabled() and not sidebar.dmax_btn.isEnabled()
    assert "roll average" in sidebar.pick_hint.text() and not sidebar.pick_hint.isHidden()

    controller.state.config = replace(cfg, process=replace(cfg.process, use_luma_average=True, use_color_average=False))
    sidebar.sync_ui()

    assert sidebar.dmin_btn.isEnabled() and sidebar.dmax_btn.isEnabled()


def test_a_pick_by_hand_reads_only_once_it_is_made(qapp):
    controller, sidebar = _sidebar()
    sidebar.sync_ui()
    assert sidebar.pick_hint.isHidden()

    cfg = controller.state.config
    controller.state.config = replace(cfg, process=replace(cfg.process, manual_dmax=(-1.5, -1.6, -1.7)))
    sidebar.sync_ui()
    assert not sidebar.pick_hint.isHidden()
    assert sidebar.pick_hint.text().startswith("Dmax picked: ") and "Dmin" not in sidebar.pick_hint.text()


def test_a_frame_the_analysis_left_out_says_why(qapp):
    """The status bar names it once; the card keeps saying it."""
    from negpy.services.assets import rolls

    controller, sidebar = _sidebar()
    controller.state.active_roll_id, controller.state.current_file_hash = "r1", "h1"
    saved = ({"axis": None, "outliers": ("h1",)}, "roll:r1")

    def shown(defaults: dict, hash_: str = "h1") -> bool:
        controller.state.current_file_hash = hash_
        with patch.object(rolls, "frame_saved_baseline", return_value=saved), patch.object(rolls, "roll_defaults", return_value=defaults):
            sidebar.sync_ui()
        return not sidebar.baseline_source_hint.isHidden()

    assert shown({"use_luma_average": True})
    assert "far from the roll" in sidebar.baseline_source_hint.text()
    assert sidebar.baseline_source_hint.property("hint") == "warning"
    assert not shown({"use_luma_average": True}, "h2"), "a frame inside the average"
    assert not shown({}), "a roll that does not print on its average leaves nothing out"
