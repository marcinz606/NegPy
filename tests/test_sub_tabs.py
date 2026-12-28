from conftest import FakeRepo
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDockWidget, QFrame, QPushButton, QVBoxLayout, QWidget

from negpy.desktop.view.styles.templates import CARD_RAIL, load_stylesheet
from negpy.desktop.view.widgets.collapsible import CollapsibleSection
from negpy.desktop.view.widgets.sliders import CompactSlider
from negpy.desktop.view.widgets.sub_tabs import PageScroll, PageStack, SubTabs, tab_page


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
        ("file", "File", "mdi6.file-outline", tab_page(QPushButton("File"))),
        ("proof", "Proof", "mdi6.printer-outline", tab_page(proof)),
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
