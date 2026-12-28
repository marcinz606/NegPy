import pytest
from PyQt6.QtWidgets import QPushButton

from conftest import FakeController as _Controller, FakeRepo as _Repo
from negpy.desktop.view.sidebar.right_panel import RightPanel, analysis_starts_open, saved_frame_tab
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.panel_tab import PanelTab
from negpy.desktop.view.widgets.sub_tabs import PageScroll
from negpy.features.process.models import ProcessMode


@pytest.fixture
def panel(qapp):
    return RightPanel(_Controller(_Repo()))


def test_basic_is_the_first_frame_tab_and_opens_by_default(panel):
    assert panel._tab_keys[0] == "basic"
    assert panel._active_index == 0


@pytest.mark.parametrize(
    "saved, key",
    [
        (None, "basic"),
        (0, "geometry"),
        (1, "tone"),
        (4, "basic"),
        (5, "history"),
        (9, "basic"),
        (True, "basic"),
        ("color", "color"),
        ("gone", "basic"),
        ("favourites", "basic"),
    ],
)
def test_a_saved_frame_tab_reads_as_a_key_or_an_old_index(panel, saved, key):
    assert panel._tab_keys[saved_frame_tab(saved, panel._tab_keys)] == key


def test_basic_holds_the_favorites_and_presets_cards(panel):
    basic = panel.stack.widget(panel._tab_keys.index("basic"))
    assert basic.isAncestorOf(panel.favourites_sidebar)
    assert basic.isAncestorOf(panel.controls_panel.presets_section)
    assert "favourites" not in panel._tab_keys


def test_new_favorites_line_up_with_the_basic_sliders(panel):
    favourites, basic = panel.favourites_sidebar, panel.basic_sidebar
    panel.controller.session.repo.save_global_setting("favourite_sliders", ["toe"])
    favourites._rebuild()
    favourites.rebuilt.emit()
    assert favourites._mirrors[0][0].label.width() == basic._mirrors[0][0].label.width()


def test_a_tab_header_stays_above_the_scrolling_cards(panel):
    for key, header in panel._frame_tab_headers.items():
        page = panel.stack.widget(panel._tab_keys.index(key))
        assert page.isAncestorOf(header)
        assert not any(scroll.isAncestorOf(header) for scroll in page.findChildren(PageScroll)), key


def test_the_roll_and_metadata_bars_stay_above_the_scrolling_cards(panel):
    metadata = panel.metadata_sidebar
    for header, card in (
        (panel.roll_tab_header, panel.controls_panel.film_section),
        (metadata.tab_header, metadata.gear_section),
    ):
        scrolls = panel.findChildren(PageScroll)
        assert panel.isAncestorOf(header) and not any(scroll.isAncestorOf(header) for scroll in scrolls)
        assert sum(scroll.isAncestorOf(card) for scroll in scrolls) == 1


def test_alternative_processes_shows_on_bw_film_only(panel):
    from dataclasses import replace

    state, cp = panel.controller.state, panel.controls_panel
    for mode, hidden in ((ProcessMode.C41, True), (ProcessMode.BW, False), (ProcessMode.E6, True)):
        state.config = replace(state.config, process=replace(state.config.process, process_mode=mode))
        cp._sync_all_sidebars()
        assert cp.altproc_section.isHidden() is hidden
        assert cp.toning_sidebar.split_header.isHidden() is hidden


def test_the_frame_tab_is_saved_as_a_key(panel):
    panel.show_tab_by_key("tone")
    assert panel.controller.session.repo.get_global_setting("right_panel_tab") == "tone"


def test_each_slider_matches_the_one_on_its_card(panel):
    for clone, src in panel.basic_sidebar._mirrors:
        assert clone.label.text() == src.label.text()
        assert clone.slider.invertedAppearance() == src.slider.invertedAppearance()
        assert clone.toolTip() == src.toolTip()

    clone, src = panel.basic_sidebar._mirrors[0]
    assert src is panel.controls_panel.tone_sidebar.density_slider
    committed = []
    src.valueCommitted.connect(committed.append)
    clone.mirror_value(0.4, commit=True)
    assert committed == [0.4]


def test_a_mirrored_drag_starts_and_ends_on_the_source(panel):
    src = panel.controls_panel.color_sidebar.temp_slider
    clone = next(c for c, s in panel.basic_sidebar._mirrors if s is src)
    seen = []
    src.dragStarted.connect(lambda: seen.append("start"))
    src.dragEnded.connect(lambda: seen.append("end"))
    clone.dragStarted.emit()
    clone.dragEnded.emit()
    assert seen == ["start", "end"]


def test_print_stock_shares_the_cards_list_and_drives_it(panel):
    src, combo = panel.controls_panel.paper_sidebar.paper_combo, panel.basic_sidebar.paper_combo
    assert [combo.itemData(i) for i in range(combo.count())] == [src.itemData(i) for i in range(src.count())]
    assert combo.currentIndex() == src.currentIndex()

    combo._step(1)
    assert src.currentIndex() == combo.currentIndex()


def test_auto_turns_density_and_grade_on_or_off_together(panel):
    tone, btn = panel.controls_panel.tone_sidebar, panel.basic_sidebar.auto_btn
    before = tone.auto_both_action.isChecked()
    btn.click()
    assert tone.auto_both_action.isChecked() is btn.isChecked() is (not before)
    assert tone.auto_density_action.isChecked() is tone.auto_grade_action.isChecked() is (not before)


def test_showing_basic_returns_the_cards_to_global(panel):
    cp = panel.controls_panel
    cp.color_sidebar.region_btn.setCurrentIndex(1)
    cp.tone_sidebar.ch_btn.setCurrentIndex(2)
    cp.paper_sidebar.ch_btn.setCurrentIndex(3)
    panel.show_tab_by_key("basic")
    panel.show()
    try:
        assert [c.currentIndex() for c in (cp.color_sidebar.region_btn, cp.tone_sidebar.ch_btn, cp.paper_sidebar.ch_btn)] == [0, 0, 0]
        assert not panel.basic_sidebar._mirrors[1][0].isHidden()
    finally:
        panel.hide()


def test_a_bw_frame_hides_the_color_controls(panel):
    from dataclasses import replace

    state, cp, basic = panel.controller.state, panel.controls_panel, panel.basic_sidebar
    state.config = replace(state.config, process=replace(state.config.process, process_mode=ProcessMode.BW))
    cp._sync_all_sidebars()
    basic.sync_ui()
    temperature = next(c for c, s in basic._mirrors if s is cp.color_sidebar.temp_slider)
    separation = next(c for c, s in basic._mirrors if s is cp.paper_sidebar.dye_separation_slider)
    assert basic.pick_wb_btn.isHidden() and temperature.isHidden() and separation.isHidden()
    assert not basic._mirrors[0][0].isHidden()


def test_analysis_starts_closed_on_a_short_screen():
    from types import SimpleNamespace

    def screen(height):
        return SimpleNamespace(availableGeometry=lambda: SimpleNamespace(height=lambda: height))

    assert not analysis_starts_open(screen(768)) and not analysis_starts_open(screen(900))
    assert analysis_starts_open(screen(1040)) and analysis_starts_open(None)


def test_a_card_names_its_scope(qapp):
    from negpy.desktop.view.widgets.collapsible import CollapsibleSection

    card = CollapsibleSection("Setup")
    card.set_scope_buttons(True, "roll")
    choice = card.scope_choice
    assert [choice.choice_text(i) for i in range(2)] == ["Frame", "Roll"]
    assert choice.accessibleDescription() == "Roll"
    card.set_scope_buttons(True, "frame")
    assert choice.accessibleDescription() == "Frame"


def test_every_frame_card_shows_apply_to_frames_without_the_pointer(panel):
    sections = [section for _key, section in panel.controls_panel._frame_sections()]
    assert sections
    for section in sections:
        buttons = section.toggle_button.findChildren(QPushButton)
        assert any(b.toolTip().find("Apply to Frames") >= 0 and not b.isHidden() for b in buttons), section._title_text


@pytest.mark.parametrize("count, asks", [(36, False), (100, False), (101, True)])
def test_only_a_large_folder_asks_before_it_loads(qapp, monkeypatch, count, asks):
    from negpy.desktop.view import confirm

    asked = []
    monkeypatch.setattr(confirm.QMessageBox, "exec", lambda box: asked.append(box) or 0)
    assert confirm.confirm_load_roll(None, _Repo(), count, "roll") is (not asks)
    assert bool(asked) is asks


def test_each_frame_tab_has_room_for_its_edit_count_at_any_width(panel):
    bar = panel.switcher
    named = {i: tab for i, tab in enumerate(panel._tab_buttons) if tab.minimumWidth() != tab.maximumWidth()}
    # Basic has no edits of its own, and a repaired spot is one, so only Finish can have 100.
    counts = {"basic": 0, "finish": 100}
    for i, tab in named.items():
        tab.set_edits(counts.get(panel._tab_keys[i], 88))
    least = {i: PanelTab.min_width([tab.text()], stacked=False, edits=tab.edits()) for i, tab in named.items()}

    for active in range(len(bar.buttons)):
        bar.set_pinned(active)
        for width in range(302, bar.sizeHint().width() + 10):
            bar.resize(width, bar.height())
            bar._relayout()
            assert all(tab.width() >= least[i] for i, tab in named.items() if i not in bar._hidden), (active, width)


def test_the_frame_tabs_move_only_for_a_count_that_is_tight(panel):
    bar = panel.switcher
    tone, finish = (panel._tab_buttons[panel._tab_keys.index(key)] for key in ("tone", "finish"))

    def widths(tone_edits, finish_edits):
        tone.set_edits(tone_edits)
        finish.set_edits(finish_edits)
        bar.resize(bar.sizeHint().width(), bar.height())
        bar._relayout()
        return [tab.width() for tab in bar.buttons]

    plain = widths(0, 0)
    assert widths(4, 3) == plain
    crowded = widths(4, 100)
    assert crowded != plain and sum(crowded) == sum(plain)
    for tab, crowd in ((finish, (4, 100)), (tone, (88, 3))):
        widths(*crowd)
        assert tab.width() >= PanelTab.min_width([tab.text()], stacked=False, edits=tab.edits()) + THEME.space_sm
