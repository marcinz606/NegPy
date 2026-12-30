import time

import pytest
from conftest import FakeRepo
from PyQt6.QtCore import QEvent, QObject, QPoint, QRect, Qt
from PyQt6.QtGui import QCursor
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDockWidget, QFrame, QPushButton, QVBoxLayout, QWidget

from negpy.desktop.view.styles.templates import CARD_RAIL, load_stylesheet
from negpy.desktop.view.widgets.collapsible import CollapsibleSection
from negpy.desktop.view.widgets.fold import group_fold
from negpy.desktop.view.widgets.sliders import CompactSlider
from negpy.desktop.view.widgets.sub_tabs import PageScroll, PageStack, SubTabs, tab_page
from negpy.desktop.view.widgets.wheel_glide import WheelGlide


def _card(height: int) -> QFrame:
    card = QFrame()
    card.setFixedHeight(height)
    return card


def test_cards_keep_their_width_when_the_page_starts_to_scroll(qapp):
    card = _card(100)
    scroll = PageScroll(tab_page(card))
    scroll.setStyleSheet(load_stylesheet())
    scroll.resize(400, 300)
    scroll.show()
    QTest.qWait(20)
    at_rest = card.width()

    card.setFixedHeight(900)
    QTest.qWait(20)
    assert scroll.verticalScrollBar().isVisible()
    assert abs(card.width() - at_rest) <= 1
    card.setFixedHeight(100)
    QTest.qWait(20)
    assert card.width() == at_rest


def test_a_page_gives_its_spare_room_to_the_end_and_never_to_a_card(qapp):
    body = QWidget()  # takes any height it is given
    body.setMinimumHeight(50)
    section = CollapsibleSection("Lab", expanded=True)
    section.set_content(body)
    page = tab_page(section)
    page.resize(400, 900)
    page.layout().activate()
    assert section.height() <= section.sizeHint().height()


def _focus(widget) -> None:
    widget.window().activateWindow()
    widget.setFocus(Qt.FocusReason.MouseFocusReason)
    QTest.qWait(10)


def test_a_page_turn_leaves_no_control_focused_and_tab_enters_the_new_page(qapp):
    stack = PageStack()
    first, second = QPushButton("First"), QPushButton("Second")
    for button in (first, second):
        stack.addWidget(tab_page(button))
    stack.resize(200, 200)
    stack.show()
    _focus(first)
    stack.setCurrentIndex(1)
    assert QApplication.focusWidget() is stack
    QTest.keyClick(stack, Qt.Key.Key_Tab)
    assert QApplication.focusWidget() is second


def test_an_inner_page_turn_takes_the_focus_its_outer_stack_holds(qapp):
    proof = QPushButton("Proof")
    pages = (
        ("file", "File", "ph.file", tab_page(QPushButton("File"))),
        ("proof", "Proof", "ph.printer", tab_page(proof)),
    )
    tabs = SubTabs(FakeRepo(), "export_tab", pages)
    outer = PageStack()
    before = QPushButton("Before")
    outer.addWidget(before)
    outer.addWidget(tabs)
    outer.resize(400, 300)
    outer.show()
    _focus(before)
    outer.setCurrentIndex(1)
    assert QApplication.focusWidget() is outer
    tabs.stack.setCurrentIndex(1)
    assert QApplication.focusWidget() is tabs.stack


def test_slider_rows_keep_their_height_in_a_page_that_scrolls(qapp):
    dock = QDockWidget()
    dock.setObjectName("controls_dock")
    dock.setStyleSheet(load_stylesheet())
    sliders = [CompactSlider(f"Slider {i}", 0, 1, 0) for i in range(12)]
    dock.setWidget(PageScroll(tab_page(*sliders)))
    dock.resize(400, 900)
    dock.show()
    QTest.qWait(20)
    roomy = sliders[0].height()
    dock.resize(400, 200)
    QTest.qWait(20)
    assert sliders[0].height() == roomy


def test_the_least_width_of_a_page_is_the_same_with_and_without_a_scroll_bar(qapp):
    wide = _card(100)
    wide.setMinimumWidth(300)
    scroll = PageScroll(tab_page(wide))
    scroll.setStyleSheet(load_stylesheet())
    scroll.resize(400, 300)
    scroll.show()
    QTest.qWait(20)
    at_rest = scroll.least_width()
    assert at_rest == 300 + 2 * CARD_RAIL
    wide.setFixedHeight(900)
    QTest.qWait(20)
    assert scroll.verticalScrollBar().isVisible() and scroll.least_width() == at_rest


def test_the_header_charts_of_a_page_line_up(qapp):
    sections = [CollapsibleSection(name, header_chart=QWidget(), info=True) for name in ("Tone", "Paper Response")]
    page = tab_page(*sections)
    page.resize(500, 300)
    page.show()
    QTest.qWait(20)
    charts = [section.header_chart for section in sections]
    assert all(chart.isVisible() for chart in charts)
    assert charts[0].geometry() == charts[1].geometry()
    assert charts[0].x() > sections[1].title_label.geometry().right()


def test_tab_skips_the_page_around_the_controls(qapp):
    first, second = QPushButton("First"), QPushButton("Second")
    holder = QWidget()
    row = QVBoxLayout(holder)
    row.addWidget(first)
    row.addWidget(PageScroll(tab_page(second)))
    holder.show()
    _focus(first)
    QTest.keyClick(first, Qt.Key.Key_Tab)
    assert second.hasFocus()


def test_a_click_on_the_page_gives_it_the_keys_that_scroll(qapp):
    scroll = PageScroll(tab_page(_card(900)))
    scroll.resize(400, 300)
    scroll.show()
    scroll.activateWindow()
    QTest.qWait(20)
    QTest.mouseClick(scroll.viewport(), Qt.MouseButton.LeftButton)
    assert QApplication.focusWidget() is scroll
    QTest.keyClick(scroll, Qt.Key.Key_PageDown)
    assert scroll.verticalScrollBar().value() > 0


def _closed_card(body: QWidget) -> CollapsibleSection:
    card = CollapsibleSection("Dodge & Burn", expanded=False)
    card.set_content(body)
    return card


def _page_of(*cards: QWidget) -> PageScroll:
    scroll = PageScroll(tab_page(*cards))
    scroll.resize(400, 300)
    scroll.show()
    QTest.qWait(20)
    return scroll


def _at_rest(scroll: PageScroll) -> int:
    QTest.qWait(20)
    limit = time.monotonic() + 10
    while scroll.findChild(WheelGlide)._timer.isActive():
        assert time.monotonic() < limit
        QTest.qWait(2)
    return scroll.verticalScrollBar().value()


def _click(button: QWidget) -> None:
    QTest.mouseClick(button, Qt.MouseButton.LeftButton, pos=QPoint(60, button.height() // 2))


def _span(scroll: PageScroll, top: QWidget, end: QWidget) -> tuple[int, int]:
    """Where top starts and end ends in the view."""
    return top.mapTo(scroll.viewport(), QPoint(0, 0)).y(), end.mapTo(scroll.viewport(), QPoint(0, end.height())).y()


@pytest.mark.parametrize("below", [0, 400])
def test_a_card_opened_at_the_bottom_comes_into_view_and_the_page_goes_no_further(qapp, below):
    card = _closed_card(_card(150))
    scroll = _page_of(_card(500), card, _card(below))
    view = scroll.viewport().height()
    scroll.verticalScrollBar().setValue(card.y() + card.height() - view)
    _click(card.toggle_button)
    assert _at_rest(scroll) > 0
    top, end = _span(scroll, card, card)
    assert top > 0 and end == view - CARD_RAIL


def test_a_card_taller_than_the_view_opens_with_its_header_at_the_top(qapp):
    card = _closed_card(_card(900))
    scroll = _page_of(_card(500), card)
    scroll.verticalScrollBar().setValue(scroll.verticalScrollBar().maximum())
    _click(card.toggle_button)
    _at_rest(scroll)
    assert _span(scroll, card, card)[0] == scroll.widget().layout().contentsMargins().top()


def test_the_page_stays_where_it_is_when_the_opened_card_is_in_view(qapp):
    card = _closed_card(_card(100))
    scroll = _page_of(_card(200), card, _card(900))
    scroll.verticalScrollBar().setValue(150)
    _click(card.toggle_button)
    assert _at_rest(scroll) == 150
    _click(card.toggle_button)
    assert not card.toggle_button.isChecked() and _at_rest(scroll) == 150


def test_only_a_click_on_its_header_brings_a_card_into_view(qapp):
    """Expand All opens every card of a page at the same time."""
    card = _closed_card(_card(150))
    scroll = _page_of(_card(500), card)
    card.set_expanded(True)
    assert _at_rest(scroll) == 0


class _Steps(QObject):
    """Where each widget is on the page at every step of a layout where Qt can also draw a frame."""

    def __init__(self, scroll: PageScroll, widgets: list[QWidget]) -> None:
        super().__init__(scroll)
        self._widgets = widgets
        self._steps = {scroll: QEvent.Type.UpdateRequest, scroll.widget(): QEvent.Type.LayoutRequest, scroll.viewport(): QEvent.Type.Resize}
        self.seen: list[list[QRect]] = []
        for obj in self._steps:
            obj.installEventFilter(self)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if event.type() == self._steps.get(obj):
            self.seen.append(self.now())
        return False

    def now(self) -> list[QRect]:
        page = self.parent().widget()
        return [QRect(widget.mapTo(page, QPoint(0, 0)), widget.size()) for widget in self._widgets]


def _steps_beside(card: CollapsibleSection, rows: int) -> tuple[PageScroll, _Steps]:
    """A page with a card of sliders above card, and the steps of all that must not move."""
    body = QWidget()
    column = QVBoxLayout(body)
    sliders = [CompactSlider(f"Slider {i}", 0, 1, 0) for i in range(rows)]
    for slider in sliders:
        column.addWidget(slider)
    above = CollapsibleSection("Tone", expanded=True)
    above.set_content(body)
    scroll = PageScroll(tab_page(above, card))
    scroll.setStyleSheet(load_stylesheet())
    scroll.resize(400, 300)
    scroll.show()
    QTest.qWait(50)
    return scroll, _Steps(scroll, [above, *sliders, card.toggle_button])


@pytest.mark.parametrize("scrolls", [True, False], ids=["with a scroll bar", "the scroll bar comes and goes"])
def test_no_frame_shows_the_page_out_of_place_while_a_card_opens_and_closes(qapp, scrolls):
    card = _closed_card(_card(400))
    scroll, steps = _steps_beside(card, 12 if scrolls else 4)
    assert scroll.verticalScrollBar().isVisible() is scrolls
    at_rest = steps.now()
    for opens in (True, False):
        card.set_expanded(opens)
        height = scroll.widget().height()
        _at_rest(scroll)
        assert scroll.widget().height() == height
        assert scroll.verticalScrollBar().isVisible() is (scrolls or opens)
    assert len(steps.seen) > 2
    assert [step for step in steps.seen if step != at_rest] == []


def test_no_frame_squeezes_the_page_when_the_content_of_a_card_grows(qapp):
    late = _card(400)
    late.hide()
    card = CollapsibleSection("Dodge & Burn", expanded=True)
    card.set_content(late)
    scroll, steps = _steps_beside(card, 12)
    at_rest = steps.now()
    late.show()
    _at_rest(scroll)
    assert len(steps.seen) > 1
    assert [step for step in steps.seen if step != at_rest] == []


def test_a_fold_opened_at_the_bottom_comes_into_view(qapp):
    row, fold = group_fold("curve", "Curve Shape", _card(150))
    body = QWidget()
    layout = QVBoxLayout(body)
    layout.addLayout(row)
    layout.addWidget(fold)
    card = CollapsibleSection("Paper Response", expanded=True)
    card.set_content(body)
    scroll = _page_of(_card(500), card)
    scroll.verticalScrollBar().setValue(scroll.verticalScrollBar().maximum())
    _click(fold.button)
    assert _at_rest(scroll) > 0
    top, end = _span(scroll, fold.button, fold)
    assert top > 0 and end <= scroll.viewport().height()


class _Pressed(QWidget):
    """Counts what a press or a double-click does to it."""

    count = 0

    def mousePressEvent(self, _event) -> None:  # noqa: N802
        self.count += 1

    mouseDoubleClickEvent = mousePressEvent


@pytest.mark.parametrize(
    ("press", "wait", "aside", "reaches"),
    [
        (QTest.mouseClick, 0, 0, False),
        (QTest.mouseDClick, 0, 0, False),
        (QTest.mouseClick, 0, 40, True),
        (QTest.mouseClick, 300, 0, True),
    ],
    ids=["second click", "double-click", "click elsewhere", "later click"],
)
def test_the_second_click_of_a_double_click_misses_what_slid_under_the_pointer(qapp, monkeypatch, press, wait, aside, reaches):
    monkeypatch.setattr(QApplication, "doubleClickInterval", lambda: 300 if wait else 60_000)
    target = _Pressed()
    target.setFixedHeight(900)
    card = _closed_card(target)
    scroll = _page_of(_card(500), card)
    scroll.verticalScrollBar().setValue(scroll.verticalScrollBar().maximum())
    at = card.toggle_button.mapTo(scroll, QPoint(60, 15))
    QCursor.setPos(scroll.mapToGlobal(at))
    window = scroll.windowHandle()
    QTest.mouseClick(window, Qt.MouseButton.LeftButton, pos=at)
    _at_rest(scroll)
    QTest.qWait(wait)
    press(window, Qt.MouseButton.LeftButton, pos=at - QPoint(0, aside))
    assert card.toggle_button.isChecked()
    assert bool(target.count) is reaches
