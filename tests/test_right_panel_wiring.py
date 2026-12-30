"""Signal wiring of the right panel's analysis refresh, and the outer Roll / Frame /
Metadata / Export / Scan tab switch.

_paint_negative_peek emits image_updated only, never metrics_available, so the
image_updated path must refresh the histograms itself or entering Peek Negative
leaves the chart in print mode.

Most tests call the unbound methods on stubs; the layout and focus tests build a real panel.
"""

from typing import Optional
from unittest.mock import MagicMock

import pytest
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtGui import QColor
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QAbstractScrollArea, QHeaderView

from conftest import FakeController, FakeRepo
from negpy.features.metadata.gear_models import Camera, GearLibrary
from negpy.services.assets.gear import GearProfiles
from negpy.desktop.session import AppState
from negpy.desktop.view.sidebar.library_tree import LibraryTree
from negpy.desktop.view.sidebar.right_panel import RightPanel, saved_group_key
from negpy.desktop.view.styles.templates import load_stylesheet
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.collapsible import CollapsibleSection
from negpy.desktop.view.widgets.sliders import CompactSlider
from negpy.desktop.view.widgets.sub_tabs import PageScroll, PageStack
from negpy.desktop.view.widgets.wheel_glide import WheelGlide
from negpy.features.exposure.logic import auto_highlight_from_metrics


def _panel_stub(last_metrics: dict, peek_frame: Optional[dict] = None) -> MagicMock:
    panel = MagicMock()
    state = AppState(last_metrics=last_metrics, negative_peek=peek_frame is not None, peek_frame=peek_frame)
    panel.controller.state = panel.controller.session.state = state
    panel._clip_fracs = (None, None)
    # Nothing is being soft-proofed in these stubs, so the printability row is absent.
    panel._gamut_fraction.return_value = None
    panel._lost_shares.return_value = None
    return panel


def test_update_analysis_refreshes_histograms() -> None:
    metrics = {"interactive": False, "histogram_density": [1.0]}
    panel = _panel_stub(metrics, peek_frame={"interactive": False})

    RightPanel._update_analysis(panel)

    panel._update_histograms.assert_called_once_with(metrics)


def test_update_analysis_hands_the_chart_the_highlight_hold_burn() -> None:
    metrics = {"norm_density_range": 1.4, "metered_anchor": 0.6, "highlight_point": -0.1}
    panel = _panel_stub(metrics)

    RightPanel._update_analysis(panel)

    state = panel.controller.state
    hold = auto_highlight_from_metrics(state.config.exposure, state.config.process.process_mode, metrics)
    assert hold > 0.1
    assert panel.curve_widget.update_curve.call_args.kwargs["highlight_hold"] == pytest.approx(hold)


def test_the_step_wedge_prints_the_highlight_hold_burn(monkeypatch) -> None:
    seen = []
    monkeypatch.setattr("negpy.services.rendering.engine.print_wedge", lambda config, curve: seen.append(curve) or curve)
    for point in (None, -0.1):
        metrics = {"norm_density_range": 1.4, "metered_anchor": 0.6, "highlight_point": point}
        panel = _panel_stub(metrics)
        panel.controller.display_transform_params.return_value = (None, None, None)
        exposure = panel.controller.state.config.exposure
        RightPanel._update_step_wedge(panel, exposure, "Color Negative", 3.0, 0.3, metrics)

    assert (seen[0] - seen[1]).max() > 1e-2


def test_update_analysis_tracks_mid_gesture_frames() -> None:
    metrics = {"interactive": True, "histogram_density": [1.0]}
    panel = _panel_stub(metrics)

    RightPanel._update_analysis(panel)

    panel._update_histograms.assert_called_once_with(metrics)


def test_a_peek_refreshes_over_a_stale_interactive_print() -> None:
    """Flat Peek renders with readback_metrics=False, so the print can still say interactive."""
    metrics = {"interactive": True, "histogram_density": [1.0]}
    panel = _panel_stub(metrics, peek_frame={"interactive": False})

    RightPanel._update_analysis(panel)

    panel._update_histograms.assert_called_once_with(metrics)


GROUP_KEYS = ["roll", "frame", "metadata", "export", "scan"]


def _group_panel_stub(*, active_group: int = 0) -> MagicMock:
    panel = MagicMock()
    panel._group_buttons = [MagicMock() for _ in GROUP_KEYS]
    panel._group_keys = list(GROUP_KEYS)
    panel._scan_group_index = GROUP_KEYS.index("scan")
    panel._active_group = active_group
    return panel


def test_switch_group_persists_the_key_and_updates_the_stack():
    panel = _group_panel_stub()

    RightPanel._switch_group(panel, 1)

    panel.controller.session.repo.save_global_setting.assert_called_once_with("right_panel_group", "frame")
    panel.group_stack.setCurrentIndex.assert_called_once_with(1)
    panel.group_switcher.set_pinned.assert_called_once_with(1)
    assert panel._active_group == 1
    panel._group_buttons[1].setChecked.assert_called_once_with(True)
    panel._group_buttons[0].setChecked.assert_called_once_with(False)


def test_analysis_shows_on_the_roll_and_frame_tabs_only():
    panel = _group_panel_stub()

    for index, key in enumerate(panel._group_keys):
        panel.analysis_section.reset_mock()
        RightPanel._switch_group(panel, index)
        panel.analysis_section.setVisible.assert_called_once_with(key in ("roll", "frame"))


def test_roll_and_frame_each_restore_their_own_analysis_expanded_state():
    panel = _group_panel_stub()
    panel._analysis_expanded_setting = lambda: RightPanel._analysis_expanded_setting(panel)
    saved = {"section_expanded_analysis_roll": False, "section_expanded_analysis": True}
    panel.controller.session.repo.get_global_setting.side_effect = saved.get

    RightPanel._switch_group(panel, 0)
    panel.analysis_section.set_expanded.assert_called_with(False)
    RightPanel._switch_group(panel, 1)
    panel.analysis_section.set_expanded.assert_called_with(True)

    panel.analysis_section.reset_mock()
    RightPanel._switch_group(panel, 2)
    panel.analysis_section.set_expanded.assert_not_called()


def test_only_an_expanded_analysis_drag_sets_the_saved_height():
    panel = MagicMock()
    panel._analysis_expanded_size = 300
    panel.splitter.sizes.return_value = [40, 860]
    panel.analysis_section.toggle_button.isChecked.return_value = False

    RightPanel._on_analysis_splitter_moved(panel)
    assert panel._analysis_expanded_size == 300
    panel.controller.session.repo.save_global_setting.assert_not_called()

    panel.analysis_section.toggle_button.isChecked.return_value = True
    for pane, sizes in ((0, [500, 400]), (1, [400, 500])):
        panel._analysis_expanded_size = 300
        panel.splitter.indexOf.return_value = pane
        panel.splitter.sizes.return_value = sizes
        RightPanel._on_analysis_splitter_moved(panel)
        assert panel._analysis_expanded_size == 500
        panel.controller.session.repo.save_global_setting.assert_called_with("analysis_splitter_sizes", [500, 400])


@pytest.mark.parametrize("below", [False, True])
def test_analysis_moves_between_the_top_and_the_bottom_of_the_panel(qapp, below) -> None:
    controller = FakeController(FakeRepo(analysis_splitter_sizes=[300, 600]))
    controller.session.state.analysis_below = below
    right = RightPanel(controller)
    right._switch_group(right._group_keys.index("frame"))
    right.resize(500, 1000)
    right.show()
    right.analysis_section.set_expanded(True)
    qapp.processEvents()

    for place in (below, not below, below):
        right._place_analysis(place)
        qapp.processEvents()
        analysis, tabs = right.analysis_section.geometry(), right.group_stack.geometry()
        assert (analysis.top() > tabs.bottom()) is place
        assert analysis.height() == 300
        assert not any(right.splitter.isCollapsible(i) for i in range(2))

        right.analysis_section.set_expanded(False)
        qapp.processEvents()
        assert right.analysis_section.height() < 60
        assert not right.splitter.handle(1).isEnabled()
        right.analysis_section.set_expanded(True)
        qapp.processEvents()
        assert right.analysis_section.height() == 300
        assert right.splitter.handle(1).isEnabled()
    right.close()


def test_analysis_is_a_card_in_line_with_the_cards_of_the_tabs(qapp) -> None:
    right = RightPanel(FakeController(FakeRepo()))
    right.setStyleSheet(load_stylesheet())
    right._switch_group(right._group_keys.index("frame"))
    right._switch_tab(right._section_tab_index["tone_section"])
    right.resize(500, 1000)
    right.show()
    right.analysis_section.set_expanded(True)
    qapp.processEvents()

    analysis, tone = right.analysis_section, right.controls_panel.tone_section
    assert analysis.toggle_button.mapTo(right, QPoint()).x() == tone.toggle_button.mapTo(right, QPoint()).x()
    image = right.grab().toImage()
    header, body, well = analysis.toggle_button, analysis.content_area, right.chart_well
    for widget, at in ((header, QPoint(3, header.height() // 2)), (body, QPoint(3, body.height() // 2)), (well, QPoint(0, 0))):
        assert image.pixelColor(widget.mapTo(right, at)).name() == QColor(THEME.bg_card).name(), widget
    right.close()


def test_the_roll_notes_card_lines_up_with_the_cards_of_the_basic_tab(qapp) -> None:
    right = RightPanel(FakeController(FakeRepo()))
    card = right.phone_preview_section
    assert card.isHidden()
    right.nfr_frame.has_link = lambda: True
    right.nfr_frame.refresh = lambda: None
    right._sync_phone_preview()
    assert not card.isHidden()
    page = card.parentWidget().layout()
    assert page.indexOf(right.controls_panel.presets_section) > page.indexOf(card) > 0


def test_my_gear_reads_the_library_again_after_a_roll_notes_import(qapp, monkeypatch) -> None:
    controller = FakeController(FakeRepo())
    right = RightPanel(controller)
    library = GearLibrary(cameras=[Camera(make="Yashica", model="FX-3")])
    monkeypatch.setattr(GearProfiles, "load_library", staticmethod(lambda: library))
    right.gear_panel.items._select_category("cameras")
    connected = [call.args[0] for call in controller.nfr_changed.connect.call_args_list]
    assert right.gear_panel.reload_library in connected
    right.gear_panel.reload_library()
    assert [c.model for c in right.gear_panel.library().cameras] == ["FX-3"]
    assert right.gear_panel.items.item_list.count() == 1


def test_analysis_split_waits_for_the_first_show():
    panel = MagicMock()
    panel.splitter.sizes.return_value = [189, 287]
    panel.analysis_section.sizeHint.return_value.height.return_value = 30
    panel._analysis_split_shown = False

    RightPanel._resize_splitter_for_analysis(panel, True)

    panel.splitter.setSizes.assert_not_called()


def test_switch_group_activates_the_chosen_scanner_only_on_the_scan_tab():
    panel = _group_panel_stub()

    RightPanel._switch_group(panel, 0)
    panel.scan_sidebar.on_activated.assert_not_called()
    panel.scanlight_sidebar.on_activated.assert_not_called()

    panel._active_scan_sidebar.return_value = panel.scan_sidebar
    RightPanel._switch_group(panel, GROUP_KEYS.index("scan"))
    panel.scan_sidebar.on_activated.assert_called_once_with()
    panel.scanlight_sidebar.on_activated.assert_not_called()


def test_show_tab_by_key_dispatches_to_a_group_tab():
    panel = _group_panel_stub()
    panel._tab_keys = ["favourites", "geometry"]

    RightPanel.show_tab_by_key(panel, "metadata")

    panel._switch_group.assert_called_once_with(2)
    panel._switch_tab.assert_not_called()


def test_show_tab_by_key_dispatches_to_a_frame_tab():
    panel = _group_panel_stub()
    panel._tab_keys = ["favourites", "geometry"]

    RightPanel.show_tab_by_key(panel, "geometry")

    panel._switch_group.assert_called_once_with(1)
    panel._switch_tab.assert_called_once_with(1)


def test_show_tab_by_key_ignores_an_unknown_key():
    panel = _group_panel_stub()
    panel._tab_keys = ["favourites", "geometry"]

    RightPanel.show_tab_by_key(panel, "not-a-real-tab")

    panel._switch_group.assert_not_called()
    panel._switch_tab.assert_not_called()


def test_reveal_section_switches_to_frame_then_the_section_tab():
    panel = _group_panel_stub()
    panel._section_tab_index = {"retouch_section": 3}

    RightPanel.reveal_section(panel, "retouch_section")

    panel._switch_group.assert_called_once_with(1)
    panel._switch_tab.assert_called_once_with(3)


def test_reveal_section_switches_to_roll_for_a_roll_section():
    """sensor_section (Calibration) lives on the Roll tab, not as a Frame sub-tab --
    switching group is the whole job, since Roll has no inner switcher to land on."""
    panel = _group_panel_stub()
    panel._section_tab_index = {}

    RightPanel.reveal_section(panel, "sensor_section")

    panel._switch_group.assert_called_once_with(0)
    panel._switch_tab.assert_not_called()


def test_reveal_section_switches_to_roll_for_the_optics_and_assembly_cards():
    """Optics and Frame Assembly are Roll-tab cards, so the ⓘ and the search must not
    look for them among Frame's sub-tabs."""
    for attr in ("optics_section", "assembly_section"):
        panel = _group_panel_stub()
        panel._section_tab_index = {}

        RightPanel.reveal_section(panel, attr)

        panel._switch_group.assert_called_once_with(0)
        panel._switch_tab.assert_not_called()


def test_reveal_section_ignores_an_unknown_section():
    panel = _group_panel_stub()
    panel._section_tab_index = {}

    RightPanel.reveal_section(panel, "nope")

    panel._switch_group.assert_not_called()
    panel._switch_tab.assert_not_called()


def test_scroll_to_centered_moves_a_row_already_in_view(qapp):
    from PyQt6.QtWidgets import QApplication, QLabel, QScrollArea, QVBoxLayout, QWidget

    area = QScrollArea()
    area.setWidgetResizable(True)
    body = QWidget()
    layout = QVBoxLayout(body)
    rows = [QLabel(f"row {i}") for i in range(60)]
    for row in rows:
        row.setFixedHeight(20)
        layout.addWidget(row)
    area.setWidget(body)
    area.resize(200, 300)
    area.show()
    QApplication.processEvents()
    target = rows[12]

    RightPanel.scroll_to(MagicMock(), target, centered=True)

    y = target.mapTo(area.viewport(), target.rect().topLeft()).y()
    assert abs(y - area.viewport().height() // 3) <= 1


def test_first_run_analysis_height_shrinks_on_a_short_screen():
    from negpy.desktop.view.sidebar.right_panel import default_analysis_split

    def screen(height):
        return MagicMock(availableGeometry=lambda: MagicMock(height=lambda: height))

    assert default_analysis_split(screen(1440))[0] == 320
    assert default_analysis_split(screen(900))[0] == 270
    assert default_analysis_split(None)[0] == 320


def test_update_analysis_tells_the_strip_whether_placement_is_available() -> None:
    panel = _panel_stub({"interactive": False, "histogram_density": [1.0]})
    panel.controller.zone_placement_available.return_value = False

    RightPanel._update_analysis(panel)

    panel.zone_strip.set_placement_enabled.assert_called_once_with(False)


def test_histogram_scale_choice_sets_the_chart_and_persists() -> None:
    panel = MagicMock()

    RightPanel._on_histogram_scale(panel, True)

    panel.curve_widget.set_log_scale.assert_called_once_with(True)
    panel.controller.session.repo.save_global_setting.assert_called_once_with("histogram_log_scale", True)


def test_chart_colors_follow_color_vision() -> None:
    from negpy.desktop.view.styles.color_vision import palette_for

    panel = MagicMock()
    panel.controller.state = AppState(color_vision="tritan")

    RightPanel._sync_chart_colors(panel)

    panel.curve_widget.set_zone_colors.assert_called_once_with(*palette_for("tritan").dodge_burn)
    panel.waveform_widget.set_clip_colors.assert_called_once_with(*palette_for("tritan").pair)
    panel.parade_widget.set_clip_colors.assert_called_once_with(*palette_for("tritan").pair)
    panel.zone_strip.set_clip_colors.assert_called_once_with(*palette_for("tritan").pair)


def test_the_tone_card_histogram_follows_color_vision() -> None:
    from negpy.desktop.view.sidebar.controls_panel import ControlsPanel
    from negpy.desktop.view.styles.color_vision import palette_for

    panel = MagicMock()
    panel.controller.state = AppState(color_vision="tritan")

    ControlsPanel._sync_clip_colors(panel)

    panel.tone_histogram.set_clip_colors.assert_called_once_with(*palette_for("tritan").pair)


def test_roll_tab_apply_gives_the_roll_every_card_of_the_visible_sections():
    """The Roll tab bar's Apply pushes, like each card's Roll button; a hidden card stays out."""
    from negpy.desktop.view.sidebar.controls_panel import ControlsPanel

    shown, hidden = MagicMock(), MagicMock()
    shown.isHidden.return_value = False
    hidden.isHidden.return_value = True
    panel = MagicMock()
    panel._roll_sections.return_value = (("film", shown), ("optics", shown), ("demosaic", hidden))

    ControlsPanel.push_roll_cards(panel)

    panel.controller.set_card_scope.assert_called_once_with(("film", "lens", "flatfield"), "roll")


@pytest.mark.parametrize(
    ("saved", "opens"),
    [
        ("export", "export"),
        (1, "frame"),
        (3, "metadata"),
        (4, "export"),
        ("gear", "metadata"),
        (99, "roll"),
        ("bogus", "roll"),
        (True, "roll"),
    ],
)
def test_a_saved_tab_opens_by_key_or_by_its_index_in_the_tab_order(saved, opens):
    assert saved_group_key(saved, GROUP_KEYS) == opens


def test_a_line_or_mask_tool_waits_while_another_tab_shows(qapp) -> None:
    from negpy.desktop.session import ToolMode

    right = RightPanel(FakeController(FakeRepo()))
    controller = right.controller
    right._switch_group(right._group_keys.index("frame"))
    for tool, section in ((ToolMode.SCRATCH_LINE, "retouch_section"), (ToolMode.LOCAL_OVAL, "local_section")):
        home = right._section_tab_index[section]
        other = next(i for i in range(len(right._tab_keys)) if i != home)
        right._switch_tab(home)
        controller.state.active_tool = tool
        controller.cancel_active_tool.reset_mock()
        right._switch_tab(other)
        controller.cancel_active_tool.assert_called_once()
        controller.state.active_tool = ToolMode.NONE
        right._switch_tab(home)
        controller.set_active_tool.assert_called_with(tool)
        controller.state.active_tool = tool
        controller.cancel_active_tool.reset_mock()
        right._switch_group(right._group_keys.index("roll"))
        controller.cancel_active_tool.assert_called_once()
        controller.state.active_tool = ToolMode.NONE
        right._switch_group(right._group_keys.index("frame"))
        assert right._suspended_tool is None


def test_the_panel_is_never_narrower_than_its_widest_page(qapp) -> None:
    right = RightPanel(FakeController(FakeRepo()))
    needs = [scroll.least_width() for scroll in right.findChildren(PageScroll)]
    assert len(needs) > 10
    assert right.minimumSizeHint().width() >= max(needs)


def test_the_mouse_wheel_glides_everything_in_the_panel_that_scrolls(qapp) -> None:
    right = RightPanel(FakeController(FakeRepo()))
    # A combo box's menu is a window of its own.
    areas = [a for a in right.findChildren(QAbstractScrollArea) if a.window() is right and not isinstance(a, QHeaderView)]
    # A list without a scroll bar is as tall as its rows, and the page scrolls it.
    areas = [a for a in areas if a.verticalScrollBarPolicy() != Qt.ScrollBarPolicy.ScrollBarAlwaysOff]
    assert len(areas) > 10
    assert [a for a in areas if a.verticalScrollBar().findChild(WheelGlide) is None] == []


def test_the_library_guide_button_sits_on_its_toolbar(qapp) -> None:
    right = RightPanel(FakeController(FakeRepo()))
    library = next(s for s in right.findChildren(CollapsibleSection) if right.library_tree in s.findChildren(LibraryTree))
    assert library.toggle_button.isHidden()
    assert library.info_btn.parent() is right.library_tree.more_btn.parent()


def test_a_click_on_a_page_ends_typing_and_one_on_a_tab_keeps_the_focus(qapp) -> None:
    right = RightPanel(FakeController(FakeRepo()))
    right._switch_group(right._group_keys.index("frame"))
    right._switch_tab(right._section_tab_index["tone_section"])
    right.resize(500, 900)
    right.show()
    right.activateWindow()
    qapp.processEvents()
    page = right.stack.currentWidget().findChild(PageScroll)
    box = page.findChild(CompactSlider).spin
    on_page = (page.widget(), right.controls_panel.tone_section.title_label)
    beside = (right.analysis_section.title_label, right.switcher, right.switcher.buttons[right._active_index])
    for place in (*on_page, *beside):
        box.setFocus()
        assert box.hasFocus()
        QTest.mouseClick(place, Qt.MouseButton.LeftButton, pos=QPoint(2, 2))
        assert box.hasFocus() is (place in beside), place


def test_no_control_takes_the_focus_when_analysis_leaves_with_its_tab(qapp) -> None:
    right = RightPanel(FakeController(FakeRepo()))
    right._switch_group(right._group_keys.index("frame"))
    right.resize(500, 900)
    right.show()
    right.activateWindow()
    qapp.processEvents()
    right.analysis_section.toggle_button.setFocus()
    assert qapp.focusWidget() is right.analysis_section.toggle_button
    right._switch_group(right._group_keys.index("metadata"))
    qapp.processEvents()
    assert isinstance(qapp.focusWidget(), PageStack)


def test_scan_stays_above_the_scrolling_cards_for_either_scanner(qapp) -> None:
    right = RightPanel(FakeController(FakeRepo()))
    card = right.scan_source_section
    assert not any(scroll.isAncestorOf(card) for scroll in right.findChildren(PageScroll))
    assert card.isAncestorOf(card.info_btn)
    scan, cam = right.scan_sidebar, right.scanlight_sidebar
    for source, shown, hidden in (("film", scan, cam), ("camera", cam, scan)):
        right.show_scan_source(source)
        assert shown.scan_btn.isVisibleTo(card) and not hidden.scan_btn.isVisibleTo(card)
