import pytest
from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtGui import QColor, QFocusEvent

from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.panel_tab import PanelTab


def test_an_icon_only_tab_keeps_its_name_for_the_menu_and_find(qapp):
    tab = PanelTab("mdi6.star-outline", "Favorites", icon_only=True)
    assert tab.text() == "Favorites" and not tab.icon().isNull()
    assert tab.minimumWidth() == tab.maximumWidth() == PanelTab.ICON_ONLY_WIDTH


def test_a_page_tab_is_wide_enough_for_its_icon_and_name(qapp):
    assert PanelTab.min_width(["Geometry"], stacked=False) > PanelTab.min_width(["Geometry"], stacked=True)


def _image(tab, width: int, height: int = 38):
    tab.resize(width, height)
    return tab.grab().toImage()


def test_a_checked_tab_takes_the_warm_chip(qapp):
    tab = PanelTab("mdi6.crop", "Geometry")
    probe = (THEME.space_xs + THEME.space_sm, 19)
    rest = _image(tab, 105).pixelColor(*probe).name()
    tab.setChecked(True)

    assert rest != QColor(THEME.bg_checked).name()
    assert _image(tab, 105).pixelColor(*probe).name() == QColor(THEME.bg_checked).name()


@pytest.mark.parametrize("room, counts", [(99, (3, 42)), (100, (100,))])
def test_the_edit_count_stays_inside_the_chip_of_a_narrow_tab(qapp, room, counts):
    tab = PanelTab("mdi6.crop", "Geometry")
    tab.setChecked(True)
    width = PanelTab.min_width(["Geometry"], stacked=False, edits=room)
    plain = _image(tab, width)

    for count in counts:
        tab.set_edits(count)
        image = _image(tab, width)
        xs = [x for x in range(width) for y in range(38) if image.pixel(x, y) != plain.pixel(x, y)]

        # The chip's edge fills one pixel column on each side, just inside space_xs.
        assert xs and THEME.space_xs < min(xs) and max(xs) < width - THEME.space_xs - 1, count


def test_only_the_keyboard_draws_the_focus_ring(qapp, monkeypatch):
    tab = PanelTab("mdi6.tag-outline", "Metadata")
    tab.setChecked(True)
    monkeypatch.setattr(tab, "hasFocus", lambda: True)

    def ringed(reason) -> bool:
        tab.focusInEvent(QFocusEvent(QEvent.Type.FocusIn, reason))
        image = _image(tab, 120)
        colors = {image.pixelColor(x, y).name() for x in range(120) for y in range(38)}
        return QColor(THEME.border_focus).name() in colors

    assert not ringed(Qt.FocusReason.MouseFocusReason)
    assert ringed(Qt.FocusReason.TabFocusReason)
    # Back from another window or a menu, the tab keeps what it had.
    assert ringed(Qt.FocusReason.ActiveWindowFocusReason)
    assert not ringed(Qt.FocusReason.OtherFocusReason)
    assert not ringed(Qt.FocusReason.ActiveWindowFocusReason)
