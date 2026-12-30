"""The tab header bar: how many of the tab's cards are edited, and the reset, apply and
expand that reach all of them at once. Cards keep their own headers."""

from unittest.mock import MagicMock, patch

from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import QPushButton, QWidget

from negpy.desktop.settings_catalog import GEOMETRY_FIELDS, rows_for_fields, rows_for_section
from negpy.desktop.view.sidebar.controls_panel import ControlsPanel
from negpy.desktop.view.widgets.collapsible import CollapsibleSection
from negpy.desktop.view.widgets.tab_header import TabHeader
from negpy.desktop.view.widgets.segmented_choice import ToggleMenuButton


def _card(count: int, hidden: bool = False, title: str = "Card") -> CollapsibleSection:
    section = CollapsibleSection(title)
    section.set_modified(count)
    section.setVisible(not hidden)
    return section


def test_the_state_line_reads_how_many_cards_are_edited():
    header = TabHeader("Exposure")
    header.bind([_card(2), _card(0), _card(3)])

    assert header.state_label.text() == "2 of 3 cards edited"
    # The tab above counts the edits themselves.
    assert header.modified_count == 5 and header.title_label.isHidden()


def test_the_state_line_says_so_when_nothing_is_edited():
    header = TabHeader("Exposure")
    header.bind([_card(0), _card(0)])

    assert header.state_label.text() == "No cards edited"


def test_the_state_line_names_the_cards_this_frame_keeps_from_the_roll():
    header = TabHeader("Roll", linked=True)
    setup, metering, hidden = _card(1, title="Setup"), _card(0, title="Metering"), _card(0, hidden=True, title="Fade")
    for card in (setup, metering):
        card.set_scope_buttons(True, "roll")
    hidden.set_scope_buttons(True, "frame")
    header.bind([setup, metering, hidden])
    assert header.state_label.text() == "This frame follows the roll"

    metering.set_scope_buttons(True, "frame")
    header.refresh()
    assert header.state_label.text() == "This frame keeps its own: Metering"


def test_the_state_line_counts_edits_where_no_roll_spans_the_frames():
    header = TabHeader("Roll", linked=True)
    card = _card(1)
    card.set_scope_buttons(True, "frame", roll_enabled=False)
    header.bind([card])
    assert header.state_label.text() == "1 of 1 card edited"


def test_the_state_line_tooltip_names_the_edited_cards():
    header = TabHeader("Exposure")
    density, paper, hidden = _card(1, title="Density"), _card(0, title="Paper"), _card(1, hidden=True, title="Toning")
    header.bind([density, paper, hidden])

    assert "Edited cards: Density" in header.state_label.toolTip()
    assert "Paper" not in header.state_label.toolTip()
    assert "Toning" not in header.state_label.toolTip()

    density.set_modified(0)
    header.refresh()
    assert header.state_label.toolTip() == ""


def test_the_cards_button_collapses_then_expands_every_card():
    header = TabHeader("Exposure")
    cards = [_card(0), _card(0)]
    header.bind(cards)

    header.cards_btn.click()
    assert [c.toggle_button.isChecked() for c in cards] == [False, False]

    header.cards_btn.click()
    assert [c.toggle_button.isChecked() for c in cards] == [True, True]


def test_the_cards_button_leaves_a_retired_card_alone():
    header = TabHeader("Exposure")
    live, hidden = _card(0), _card(0, hidden=True)
    header.bind([live, hidden])

    header.cards_btn.click()

    assert live.toggle_button.isChecked() is False
    assert hidden.toggle_button.isChecked() is True


def test_count_is_the_sum_of_the_cards_below_it():
    header = TabHeader("Exposure")
    header.bind([_card(2), _card(3)])

    header.refresh()

    assert header.modified_count == 5


def test_a_card_the_mode_retired_counts_for_nothing():
    header = TabHeader("Exposure")
    header.bind([_card(2), _card(3, hidden=True)])

    header.refresh()

    assert header.modified_count == 2


def test_reset_fires_every_touched_card_once_confirmed():
    header = TabHeader("Exposure")
    touched, untouched, hidden = _card(2), _card(0), _card(4, hidden=True)
    fired = []
    for name, section in (("touched", touched), ("untouched", untouched), ("hidden", hidden)):
        section.reset_requested.connect(lambda n=name: fired.append(n))
    header.bind([touched, untouched, hidden])

    with patch("negpy.desktop.view.widgets.tab_header.confirm_reset_tab", return_value=True):
        header.reset_requested.emit()

    assert fired == ["touched"]


def test_reset_does_nothing_when_the_confirm_is_cancelled():
    header = TabHeader("Exposure")
    section = _card(2)
    fired = []
    section.reset_requested.connect(lambda: fired.append(1))
    header.bind([section])

    with patch("negpy.desktop.view.widgets.tab_header.confirm_reset_tab", return_value=False):
        header.reset_requested.emit()

    assert fired == []


def _panel_stub(hidden=()) -> MagicMock:
    panel = MagicMock()
    for key in ("geometry", "color", "tone", "local", "lab"):
        section = MagicMock()
        section.isHidden.return_value = key in hidden
        setattr(panel, f"{key}_section", section)
    return panel


def test_apply_offers_every_row_the_tabs_cards_own():
    panel = _panel_stub()

    with patch("negpy.desktop.view.sidebar.controls_panel.open_apply_dialog", return_value=None) as dialog:
        ControlsPanel._apply_tab(panel, ("geometry", "lab"))

    rows = dialog.call_args.kwargs["rows"]
    assert rows == list(dict.fromkeys(rows_for_fields(GEOMETRY_FIELDS) + rows_for_section("lab")))


def test_apply_leaves_out_a_card_the_mode_retired():
    panel = _panel_stub(hidden=("color",))

    with patch("negpy.desktop.view.sidebar.controls_panel.open_apply_dialog", return_value=None) as dialog:
        ControlsPanel._apply_tab(panel, ("color", "lab"))

    assert dialog.call_args.kwargs["rows"] == rows_for_section("lab")


def test_a_card_with_no_catalog_rows_travels_with_nothing():
    """Dodge & Burn counts on the header but has no row: a mask drawn on one frame means
    nothing on the next."""
    panel = _panel_stub()

    with patch("negpy.desktop.view.sidebar.controls_panel.open_apply_dialog", return_value=None) as dialog:
        ControlsPanel._apply_tab(panel, ("local",))

    dialog.assert_not_called()


def test_a_frame_tab_copies_and_a_roll_tab_pushes():
    """The copy icon copies to other frames; the film icon gives the roll this frame's changed cards."""
    assert "Apply to Frames" in TabHeader("Exposure").apply_btn.toolTip()
    assert "Give the roll" in TabHeader("Roll", linked=True).apply_btn.toolTip()


def _revertible(available: bool, hidden: bool = False) -> CollapsibleSection:
    section = _card(0, hidden=hidden)
    section.set_roll_revert(available)
    return section


def test_reset_to_roll_shows_when_any_card_can_reset():
    header = TabHeader("Exposure")

    header.bind([_revertible(False), _revertible(True)])
    assert header.roll_revert_btn.isHidden() is False

    header.bind([_revertible(False), _revertible(False)])
    assert header.roll_revert_btn.isHidden() is True


def test_a_retired_card_does_not_count_for_reset_to_roll():
    header = TabHeader("Exposure")
    header.bind([_revertible(True, hidden=True), _revertible(False)])

    assert header.roll_revert_btn.isHidden() is True


def test_reset_to_roll_stays_beside_the_reset_arrow():
    header = TabHeader("Exposure")
    row = header.reset_btn.parentWidget().layout()

    assert row.indexOf(header.roll_revert_btn) == row.indexOf(header.reset_btn) + 1
    assert row.indexOf(header.apply_btn) == row.indexOf(header.roll_revert_btn) + 1


def test_reset_to_roll_on_a_tab_skips_a_retired_card():
    panel = _panel_stub(hidden=("color",))

    ControlsPanel.revert_cards_to_roll(panel, ("color", "tone", "lab"))

    panel.controller.revert_to_roll.assert_called_once_with(["tone", "lab"])


def test_reset_to_roll_on_the_roll_tab_reaches_both_optics_cards():
    panel = MagicMock()
    for key in ("process", "optics"):
        getattr(panel, f"{key}_section").isHidden.return_value = False

    ControlsPanel.revert_cards_to_roll(panel, ("process", "optics"))

    panel.controller.revert_to_roll.assert_called_once_with(["process", "lens", "flatfield"])


def test_a_lead_toggle_opens_the_track_before_the_state_line():
    header = TabHeader("Exposure")
    assert header._lead_track.isHidden()

    btn = header.add_lead_toggle(QIcon(), "Pick Better")

    assert btn.isCheckable()
    assert not header._lead_track.isHidden()
    assert header._lead_track.isAncestorOf(btn)
    assert header._header_row.indexOf(header._lead_track) < header._header_row.indexOf(header.state_label)


def test_the_lead_track_hides_while_every_mirror_source_is_hidden():
    header = TabHeader("Geometry")
    card = QWidget()
    first, second = QPushButton(card), QPushButton(card)
    header.add_mirror(first)
    header.add_mirror(second)

    first.setVisible(False)
    assert not header._lead_track.isHidden()
    second.setVisible(False)
    assert header._lead_track.isHidden()
    first.setVisible(True)
    assert not header._lead_track.isHidden()


def test_pick_better_leads_the_exposure_header():
    header = TabHeader("Exposure")
    panel = MagicMock()
    panel._pick_better_tooltip = ControlsPanel._pick_better_tooltip

    ControlsPanel._add_pick_better(panel, header)
    panel.pick_better_btn.click()

    assert header._lead_track.row.indexOf(panel.pick_better_btn) == 0
    panel.controller.toggle_pick_better.assert_called_once_with(force=True)


def test_auto_mirror_shares_the_tone_cards_menu_beside_pick_better():
    header = TabHeader("Exposure")
    panel = MagicMock()
    panel._pick_better_tooltip = ControlsPanel._pick_better_tooltip
    auto = ToggleMenuButton("ph.magic-wand", "", "Auto")
    density = auto.add_toggle("Auto Density", "")
    panel.tone_sidebar.auto_btn = auto

    ControlsPanel._add_pick_better(panel, header)
    ControlsPanel._add_auto_mirror(panel, header)

    assert header._lead_track.row.indexOf(panel.auto_mirror_btn) == 1
    assert panel.auto_mirror_btn.menu() is auto.choice_menu
    density.setChecked(True)
    assert panel.auto_mirror_btn.isChecked()
    density.setChecked(False)
    assert not panel.auto_mirror_btn.isChecked()


def test_mirror_forwards_clicks_and_follows_its_source():
    header = TabHeader("Finish")
    card = QWidget()
    source = QPushButton(card)
    source.setCheckable(True)
    clicks = []
    source.clicked.connect(clicks.append)

    mirror = header.add_mirror(source)
    mirror.click()
    assert clicks == [True]
    assert mirror.isChecked()

    source.setChecked(False)
    assert not mirror.isChecked()

    # A collapsed card is never shown, yet its explicit hide still reaches the mirror.
    source.setVisible(False)
    assert mirror.isHidden()
    source.setVisible(True)
    assert not mirror.isHidden()

    card.setEnabled(False)
    assert not mirror.isEnabled()


def test_mirror_of_a_one_shot_action_stays_unchecked():
    header = TabHeader("Geometry")
    source = QPushButton()
    clicks = []
    source.clicked.connect(clicks.append)

    mirror = header.add_mirror(source)
    mirror.click()

    assert clicks == [False]
    assert not mirror.isCheckable()
