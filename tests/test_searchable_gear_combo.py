from unittest.mock import patch

import pytest
from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtGui import QFocusEvent
from PyQt6.QtTest import QTest

from negpy.desktop.view.widgets.searchable_gear_combo import SearchableGearCombo


def test_the_filter_lets_events_pass_while_the_collector_tears_the_combo_down(qapp):
    # A collected combo loses its attributes before Qt destroys the field that still
    # sends it FocusOut. An exception here would make PyQt6 abort the process.
    combo = SearchableGearCombo()
    line = combo._line
    vars(combo).clear()

    assert combo.eventFilter(line, QFocusEvent(QEvent.Type.FocusOut)) is False


def _combo(selected_id):
    combo = SearchableGearCombo()
    combo.set_labeled_items([("Kodak Portra 400", "p400"), ("Ilford HP5", "hp5")], selected_id)
    changes = []
    combo.selection_changed.connect(changes.append)
    return combo, changes


def _type(line, text):
    line.setText(text)
    line.setModified(True)


def test_canceled_typing_shows_the_selection_again(qapp):
    combo, changes = _combo("p400")
    combo.line_edit().setText("Ilford HP5")
    combo._proxy.set_query("hp")
    combo.line_edit().cancel_typing()
    combo._finalize()
    assert combo.line_edit().text() == "Kodak Portra 400" and combo.selected_id() == "p400"
    assert combo._proxy.rowCount() == 2 and changes == []


def test_leaving_an_untouched_field_keeps_a_selection_the_list_no_longer_holds(qapp):
    combo, changes = _combo("sold")
    combo._finalize()
    assert combo.selected_id() == "sold" and changes == []


def test_leaving_a_half_typed_word_shows_the_selection_and_the_whole_list_again(qapp):
    combo, changes = _combo("p400")
    _type(combo.line_edit(), "hp")
    combo._proxy.set_query("hp")
    combo._finalize()
    assert combo.line_edit().text() == "Kodak Portra 400" and combo._proxy.rowCount() == 2 and changes == []


def test_leaving_an_emptied_field_clears_the_selection(qapp):
    combo, changes = _combo("p400")
    _type(combo.line_edit(), "")
    combo._finalize()
    assert combo.selected_id() == "" and changes == [""]


def test_leaving_an_emptied_field_clears_a_selection_the_list_no_longer_holds(qapp):
    combo, changes = _combo("sold")
    _type(combo.line_edit(), "")
    combo._finalize()
    assert combo.selected_id() == "" and changes == [""]


def test_leaving_an_untouched_field_shows_the_start_of_a_long_name_again(qapp):
    combo, changes = _combo("p400")
    line = combo.line_edit()
    line.selectAll()
    combo._finalize()
    assert line.cursorPosition() == 0 and not line.hasSelectedText() and changes == []


def test_the_menu_of_the_field_keeps_the_selected_text(qapp):
    # Its menu sends a FocusOut too, while the field keeps the focus: Copy needs what is selected.
    combo, _changes = _combo("p400")
    line = combo.line_edit()
    line.selectAll()
    with patch.object(line, "hasFocus", return_value=True):
        combo._finalize()
    assert line.selectedText() == "Kodak Portra 400"


def test_leaving_an_untouched_field_keeps_the_second_of_two_equal_names(qapp):
    combo = SearchableGearCombo()
    combo.set_labeled_items([("Nikon F3", "mine"), ("Nikon F3", "shared")], "shared")
    combo._finalize()
    assert combo.selected_id() == "shared"


@pytest.mark.parametrize("reason, selected", [(Qt.FocusReason.TabFocusReason, "eur"), (Qt.FocusReason.PopupFocusReason, "")])
def test_only_entering_the_field_selects_its_text(qapp, reason, selected):
    """The closing list gives the focus back too, and the next letter would replace the selected text."""
    combo, _changes = _combo("p400")
    line = combo.line_edit()
    _type(line, "eur")
    combo.eventFilter(line, QFocusEvent(QEvent.Type.FocusIn, reason))
    QTest.qWait(10)
    assert line.selectedText() == selected


def test_letters_typed_right_after_entering_an_empty_field_stay(qapp):
    combo, _changes = _combo("")
    line = combo.line_edit()
    combo.eventFilter(line, QFocusEvent(QEvent.Type.FocusIn, Qt.FocusReason.TabFocusReason))
    _type(line, "ca")
    QTest.qWait(10)
    assert not line.hasSelectedText()


@pytest.mark.parametrize("typed", ["hp", ""])
def test_after_a_pick_the_next_letter_starts_a_new_search(qapp, typed):
    combo, changes = _combo("p400")
    line = combo.line_edit()
    _type(line, typed)
    combo.eventFilter(line, QFocusEvent(QEvent.Type.FocusIn, Qt.FocusReason.PopupFocusReason))
    combo._commit_id("hp5")
    QTest.qWait(10)
    assert line.selectedText() == "Ilford HP5" and changes == ["hp5"]
