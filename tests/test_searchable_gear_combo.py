from PyQt6.QtCore import QEvent
from PyQt6.QtGui import QFocusEvent

from negpy.desktop.view.widgets.searchable_gear_combo import SearchableGearCombo


def test_the_filter_lets_events_pass_while_the_collector_tears_the_combo_down(qapp):
    # A collected combo loses its attributes before Qt destroys the field that still
    # sends it FocusOut. An exception here would make PyQt6 abort the process.
    combo = SearchableGearCombo()
    line = combo._line
    vars(combo).clear()

    assert combo.eventFilter(line, QFocusEvent(QEvent.Type.FocusOut)) is False
