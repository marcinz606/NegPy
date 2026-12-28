"""Tests for the shared collapsible section container (widgets/collapsible.py)."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys
from unittest.mock import patch

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import QApplication, QSplitter, QWidget

from conftest import FakeRepo
from negpy.desktop.view.styles.templates import edit_count_width
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.collapsible import CollapsibleSection, HeaderChartBand, fit_pane, make_section

if not QApplication.instance():
    _app = QApplication(sys.argv)


class TestCollapsibleDefault:
    def test_has_a_chevron_and_a_checkable_header(self) -> None:
        section = CollapsibleSection("Title")
        assert section.collapsible is True
        assert section.chevron_label is not None
        assert section.toggle_button.isCheckable() is True

    def test_unchecking_the_header_hides_the_content(self) -> None:
        section = CollapsibleSection("Title", expanded=True)
        section.toggle_button.setChecked(False)
        assert section.content_area.isHidden() is True


class TestNonCollapsible:
    def test_has_no_chevron(self) -> None:
        section = CollapsibleSection("Title", collapsible=False)
        assert section.chevron_label is None

    def test_stays_expanded_regardless_of_the_expanded_argument(self) -> None:
        section = CollapsibleSection("Title", expanded=False, collapsible=False)
        assert section.content_area.isHidden() is False

    def test_header_is_not_checkable_and_a_click_does_not_collapse_it(self) -> None:
        section = CollapsibleSection("Title", collapsible=False)
        assert section.toggle_button.isCheckable() is False
        section.toggle_button.click()
        assert section.content_area.isHidden() is False

    def test_expand_is_a_no_op(self) -> None:
        section = CollapsibleSection("Title", collapsible=False)
        section.expand()
        assert section.content_area.isHidden() is False

    def test_info_button_is_unaffected(self) -> None:
        section = CollapsibleSection("Title", collapsible=False, info=True)
        assert section.info_btn is not None

    def test_title_and_icon_are_unaffected(self) -> None:
        import qtawesome as qta

        icon = qta.icon("fa5s.cog")
        section = CollapsibleSection("Title", collapsible=False, icon=icon)
        assert section.title_label.text() == "Title"


class TestScopeButtons:
    def test_hidden_until_set_scope_buttons_is_called(self) -> None:
        section = CollapsibleSection("Calibration")
        assert section.frame_btn is None
        assert section.roll_btn is None

    def test_visible_true_shows_them_visible_false_hides_them(self) -> None:
        section = CollapsibleSection("Calibration")
        section.set_scope_buttons(visible=True, scope="roll")
        assert section.frame_btn.isHidden() is False
        assert section.roll_btn.isHidden() is False
        section.set_scope_buttons(visible=False, scope="roll")
        assert section.frame_btn.isHidden() is True
        assert section.roll_btn.isHidden() is True

    def test_the_active_half_reads_the_scope(self) -> None:
        section = CollapsibleSection("Calibration")
        section.set_scope_buttons(visible=True, scope="roll")
        assert (section.roll_btn.isChecked(), section.frame_btn.isChecked()) == (True, False)
        section.set_scope_buttons(visible=True, scope="frame")
        assert (section.roll_btn.isChecked(), section.frame_btn.isChecked()) == (False, True)

    @pytest.mark.parametrize(("scope", "color"), [("frame", THEME.scope_frame), ("roll", THEME.scope_roll)])
    def test_the_active_half_takes_its_scopes_color(self, scope, color) -> None:
        section = CollapsibleSection("Calibration")
        section.set_scope_buttons(visible=True, scope=scope)

        def glyph(btn) -> set:
            image = btn.icon().pixmap(32, 32).toImage()
            return {image.pixelColor(x, y).name() for x in range(32) for y in range(32) if image.pixelColor(x, y).alpha() == 255}

        active, other = (section.frame_btn, section.roll_btn) if scope == "frame" else (section.roll_btn, section.frame_btn)
        assert glyph(active) == {QColor(color).name()}
        assert glyph(other) == {QColor(THEME.text_hint).name()}

    def test_roll_can_be_shown_disabled_rather_than_hidden(self) -> None:
        """Frames that are not one roll have no roll to move values to. The pair still
        reads Frame so the scope is stated, rather than vanishing and leaving it unsaid."""
        section = CollapsibleSection("Calibration")

        section.set_scope_buttons(visible=True, scope="frame", roll_enabled=False)

        assert section.roll_btn.isHidden() is False
        assert section.roll_btn.isEnabled() is False
        assert section.frame_btn.isEnabled() is True
        assert (section.frame_btn.isChecked(), section.roll_btn.isChecked()) == (True, False)

    def test_a_disabled_roll_half_is_enabled_again_once_there_is_a_roll(self) -> None:
        section = CollapsibleSection("Calibration")
        section.set_scope_buttons(visible=True, scope="frame", roll_enabled=False)

        section.set_scope_buttons(visible=True, scope="roll")

        assert section.roll_btn.isEnabled() is True

    def test_clicking_the_inactive_half_emits_its_scope(self) -> None:
        section = CollapsibleSection("Calibration")
        section.set_scope_buttons(visible=True, scope="roll")
        received = []
        section.scope_selected.connect(received.append)

        section.frame_btn.click()

        assert received == ["frame"]

    def test_clicking_the_active_half_emits_nothing_and_stays_checked(self) -> None:
        """The pair is a readout as much as a control: a click on the half already active
        must not leave it unchecked, which would read as a third, meaningless state."""
        section = CollapsibleSection("Calibration")
        section.set_scope_buttons(visible=True, scope="roll")
        received = []
        section.scope_selected.connect(received.append)

        section.roll_btn.click()

        assert received == []
        assert section.roll_btn.isChecked() is True

    def test_reuses_the_same_buttons_across_calls(self) -> None:
        section = CollapsibleSection("Calibration")
        section.set_scope_buttons(visible=True, scope="roll")
        first = (section.frame_btn, section.roll_btn)
        section.set_scope_buttons(visible=True, scope="frame")
        assert (section.frame_btn, section.roll_btn) == first

    def test_the_scope_does_not_touch_the_title_or_its_modified_count(self) -> None:
        """title_label's count is set_modified's own, unrelated fact (how far
        from NegPy's defaults) -- the scope pair must never chain onto it."""
        section = CollapsibleSection("Calibration")
        section.set_modified(2)
        section.set_scope_buttons(visible=True, scope="frame")
        assert (section.title_label.text(), section.title_label.edits()) == ("Calibration", 2)

    @pytest.mark.parametrize("count", [3, 42, 100])
    def test_the_edit_count_is_drawn_after_the_name_in_room_of_its_own(self, count: int) -> None:
        section = CollapsibleSection("Calibration")
        title = section.title_label
        title.setParent(None)  # else its header sizes it for each picture
        name = title.sizeHint().width()

        def image(edits: int):
            title.set_edits(edits)
            title.resize(title.sizeHint().width() if edits else name + 60, 24)
            return title.grab().toImage()

        plain, counted = image(0), image(count)
        changed = [x for x in range(counted.width()) for y in range(24) if counted.pixel(x, y) != plain.pixel(x, y)]
        assert counted.width() == name + edit_count_width(count) == title.minimumSizeHint().width()
        assert changed and min(changed) >= name and max(changed) < counted.width() - 1


class TestMakeSection:
    def test_collapsible_reads_and_persists_the_setting(self) -> None:
        repo = FakeRepo(section_expanded_demo=False)
        section = make_section(repo, "Demo", "demo", QWidget(), "fa5s.cog")
        assert section.content_area.isHidden() is True
        section.toggle_button.setChecked(True)
        assert repo.data["section_expanded_demo"] is True

    def test_non_collapsible_ignores_the_persisted_setting(self) -> None:
        repo = FakeRepo(section_expanded_demo=False)
        section = make_section(repo, "Demo", "demo", QWidget(), "fa5s.cog", collapsible=False)
        assert section.content_area.isHidden() is False

    def test_non_collapsible_never_writes_the_setting(self) -> None:
        repo = FakeRepo()
        make_section(repo, "Demo", "demo", QWidget(), "fa5s.cog", collapsible=False)
        assert "section_expanded_demo" not in repo.data


class TestResetToRoll:
    def test_hidden_until_the_frame_differs_from_the_roll(self) -> None:
        section = CollapsibleSection("Tone")
        assert section.roll_revert_btn.isHidden() is True

        section.set_roll_revert(True)
        assert section.roll_revert_btn.isHidden() is False
        assert section.roll_revert_available is True

        section.set_roll_revert(False)
        assert section.roll_revert_btn.isHidden() is True

    def test_a_click_asks_for_the_reset(self) -> None:
        section = CollapsibleSection("Tone")
        fired: list[bool] = []
        section.roll_revert_requested.connect(lambda: fired.append(True))
        section.set_roll_revert(True)

        section.roll_revert_btn.click()

        assert fired == [True]

    def test_it_sits_right_after_the_reset_arrow(self) -> None:
        section = CollapsibleSection("Tone")
        row = section._header_row
        assert row.indexOf(section.roll_revert_btn) == row.indexOf(section.reset_btn) + 1


def test_a_long_combo_does_not_hold_the_card_wide() -> None:
    from PyQt6.QtWidgets import QComboBox, QVBoxLayout

    from negpy.desktop.view.styles.templates import FIELD_LABEL_WIDTH

    body = QWidget()
    combo = QComboBox()
    combo.addItem("Kodak Ektar 100 (approx), a very long crosstalk matrix name")
    QVBoxLayout(body).addWidget(combo)
    section = CollapsibleSection("Calibration")

    section.set_content(body)

    assert combo.minimumWidth() == FIELD_LABEL_WIDTH
    assert combo.sizeHint().width() > FIELD_LABEL_WIDTH


def test_a_field_row_value_reserve_gives_way_in_a_narrow_card() -> None:
    from PyQt6.QtWidgets import QComboBox, QVBoxLayout

    from negpy.desktop.view.styles.templates import field_row
    from negpy.desktop.view.widgets.sliders import CompactSlider, align_slider_columns

    body = QWidget()
    col = QVBoxLayout(body)
    col.addWidget(CompactSlider("Strength", 0.0, 1.0, 0.5))
    combo = QComboBox()
    combo.addItem("Generic C41")
    row = field_row("Matrix", combo)
    col.addLayout(row)

    align_slider_columns(body)
    align_slider_columns(body)

    spacers = [row.itemAt(i).spacerItem() for i in range(row.count()) if row.itemAt(i).spacerItem() is not None]
    assert len(spacers) == 1
    assert spacers[0].sizeHint().width() > 0
    assert spacers[0].minimumSize().width() == 0


@pytest.mark.parametrize("index", [0, 1])
def test_a_folded_pane_holds_its_header_height_and_opens_to_its_saved_height(qapp, index):
    splitter = QSplitter(Qt.Orientation.Vertical)
    splitter.addWidget(QWidget())
    splitter.addWidget(QWidget())
    splitter.resize(200, 600)
    splitter.show()
    qapp.processEvents()
    pane = splitter.widget(index)

    fit_pane(splitter, index, False, 250, 30, 120)
    assert splitter.sizes()[index] == 30 and pane.minimumHeight() == pane.maximumHeight() == 30
    fit_pane(splitter, index, True, 250, 30, 120)
    assert splitter.sizes()[index] == 250 and pane.maximumHeight() > 600
    fit_pane(splitter, index, True, 900, 30, 120)
    assert splitter.sizes()[1 - index] == 120, "the other pane keeps its least height"
    splitter.hide()


def _charted(title: str, width: int = 520) -> CollapsibleSection:
    section = CollapsibleSection(title, header_chart=QWidget(), info=True)
    section.add_compare_button("Hold")
    section.toggle_button.resize(width, section.toggle_button.height())
    section._header_row.activate()
    return section


def test_header_charts_of_a_page_share_one_band_clear_of_titles_and_buttons(qapp) -> None:
    tone, paper = _charted("Tone"), _charted("Paper Response")
    HeaderChartBand((tone, paper))
    band = paper.header_chart.geometry()
    assert not paper.header_chart.isHidden() and band.width() >= HeaderChartBand.MIN_WIDTH
    assert tone.header_chart.geometry() == band
    assert band.left() > paper.title_label.x() + paper.title_label.sizeHint().width()

    # An edit shows its count, the eye and Reset; the charts stay where they are.
    paper.set_modified(3)
    paper._header_row.activate()
    assert paper.header_chart.geometry() == band
    first = min(b.x() for b in (paper.compare_btn, paper.reset_btn, paper.info_btn))
    assert band.right() < first and band.bottom() < paper.toggle_button.height()


def test_a_header_chart_hides_where_it_has_no_room(qapp) -> None:
    section = _charted("Paper Response", width=250)
    HeaderChartBand((section,))
    assert section.header_chart.isHidden()


def test_a_card_named_by_its_tab_has_no_header_and_stays_open(qapp) -> None:
    section = CollapsibleSection("Basic", info=True, header=False)
    section.set_content(QWidget())
    assert section.toggle_button.isHidden() and not section.collapsible
    assert not section.content_area.isHidden()
    assert section.info_btn is not None, "the caller places the guide button"
    assert section.face() is section.content_area


def test_a_click_leaves_no_focus_on_a_header(qapp) -> None:
    section = CollapsibleSection("Tone", info=True)
    for btn in (section.toggle_button, section.info_btn, section.reset_btn):
        assert btn.focusPolicy() == Qt.FocusPolicy.TabFocus


def test_the_compare_eye_sits_left_of_reset_and_shows_with_it(qapp) -> None:
    section = CollapsibleSection("Tone")
    eye = section.add_compare_button("Hold")
    row = section._header_row
    assert row.indexOf(eye) == row.indexOf(section.reset_btn) - 1
    assert eye.isHidden()
    section.set_modified(2)
    assert not eye.isHidden()
    section.set_modified(0)
    assert eye.isHidden()


@pytest.mark.parametrize("collapsible", [True, False])
def test_the_guide_button_keeps_one_place_at_the_end_of_every_header(qapp, collapsible) -> None:
    plain = CollapsibleSection("Plain", info=True)
    full = CollapsibleSection("Full", info=True, collapsible=collapsible)
    full.add_header_toggle("fa5s.adjust", "Toggle")
    full.add_header_button("fa5s.clone", "Copy", on_hover=True)
    full.add_compare_button("Hold")
    full.set_scope_buttons(True, "frame")
    full.set_modified(2)
    for section in (plain, full):
        section.resize(420, 60)
        section.show()
    qapp.processEvents()

    assert full.info_btn.x() == plain.info_btn.x()
    assert full.roll_btn.x() < full.info_btn.x()


def test_the_scope_words_give_way_before_the_cards_name(qapp) -> None:
    section = CollapsibleSection("Roll Analysis", info=True)
    section.set_scope_buttons(visible=True, scope="frame")
    header, title, word = section.toggle_button, section.title_label, section.scope_label

    def widths(room: int) -> tuple[int, int]:
        header.resize(room, header.height())
        section._header_row.activate()
        return title.width(), word.width()

    name, words = widths(520)
    assert (name, words) == (title.sizeHint().width(), word.sizeHint().width())
    short_name, short_words = widths(section._header_row.sizeHint().width() - words // 2)
    assert short_name == name and short_words < words


def test_an_edit_count_shows_whole_or_not_at_all(qapp) -> None:
    section = CollapsibleSection("Metering")
    title = section.title_label
    section.set_modified(3)
    title.setParent(None)
    counts: list[int] = []
    # The painter is not kept: one that outlives the grabbed picture ends the process.
    with patch("negpy.desktop.view.widgets.collapsible.paint_edit_count", lambda _p, _x, _top, count, *_: counts.append(count)):
        title.resize(title.sizeHint())
        title.grab()
        assert counts == [3]
        title.resize(title.width() - 1, title.height())
        title.grab()
        assert counts == [3]
