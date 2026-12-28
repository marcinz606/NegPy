from typing import Mapping, Sequence

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QApplication, QScrollArea, QStackedWidget, QVBoxLayout, QWidget

from negpy.desktop.view.styles.templates import CARD_RAIL
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.collapsible import CollapsibleSection, HeaderChartBand
from negpy.desktop.view.widgets.overflow_bar import OverflowBar
from negpy.desktop.view.widgets.panel_tab import PanelTab
from negpy.desktop.view.widgets.wheel_glide import WheelGlide


def tab_page(*widgets: QWidget) -> QWidget:
    """A tab's page: the cards in a column, top-aligned, off the panel's edges."""
    page = QWidget()
    layout = QVBoxLayout(page)
    layout.setContentsMargins(CARD_RAIL, THEME.space_sm, CARD_RAIL, CARD_RAIL)
    layout.setSpacing(THEME.space_lg)
    for widget in widgets:
        layout.addWidget(widget)
    layout.addStretch(1)
    charted = [w for w in widgets if isinstance(w, CollapsibleSection) and w.header_chart is not None]
    if charted:
        HeaderChartBand(charted)
    return page


def above_pages(*widgets: QWidget) -> QWidget:
    """Holds what stays above a tab's scrolling pages, in line with their cards."""
    holder = QWidget()
    layout = QVBoxLayout(holder)
    layout.setContentsMargins(CARD_RAIL, THEME.space_xs, CARD_RAIL, 0)
    for widget in widgets:
        layout.addWidget(widget)
    return holder


def held_page(cards: QWidget, *above: QWidget) -> QWidget:
    """A tab_page that scrolls under strips that stay in view."""
    page = QWidget()
    layout = QVBoxLayout(page)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(0)
    layout.addWidget(above_pages(*above))
    layout.addWidget(PageScroll(cards), 1)
    return page


class PageScroll(QScrollArea):
    """Scrolls a tab_page. The scroll bar takes its width out of the page's right margin, so the cards
    keep theirs and stay in line with the tab strip above."""

    def __init__(self, page: QWidget):
        super().__init__()
        self.setWidgetResizable(True)
        self._glide = WheelGlide(self)
        # A click on the page ends typing in a box; Tab goes on to the page's first control.
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setWidget(page)
        self.verticalScrollBar().rangeChanged.connect(self._fit_margin)

    def focusNextPrevChild(self, forward: bool) -> bool:  # noqa: N802
        # Qt scrolls to the control that takes the focus from where the page is now.
        self._glide.finish()
        return super().focusNextPrevChild(forward)

    def least_width(self) -> int:
        """What the page needs beside a scroll bar or a full margin, whichever it shows."""
        page = self.widget()
        return page.minimumSizeHint().width() - page.layout().contentsMargins().right() + CARD_RAIL

    def _fit_margin(self, _low: int, high: int) -> None:
        bar = self.verticalScrollBar().sizeHint().width() if high > 0 else 0
        layout = self.widget().layout()
        margins = layout.contentsMargins()
        margins.setRight(max(0, CARD_RAIL - bar))
        layout.setContentsMargins(margins)


class PageStack(QStackedWidget):
    """The pages behind a tab strip. Qt gives the focus of the page that leaves to the first control of the one
    that comes, which then draws a focus ring. The stack takes the focus, so the next Tab enters the page."""

    def __init__(self) -> None:
        super().__init__()
        self.setContentsMargins(0, 0, 0, 0)
        self.currentChanged.connect(self._take_focus)

    def _take_focus(self, _index: int) -> None:
        page, focus = self.currentWidget(), QApplication.focusWidget()
        if page is None or focus is None:
            return
        # An outer stack that holds the focus passes it on, or Tab would start at the inner tab strip.
        if page.isAncestorOf(focus) or (isinstance(focus, PageStack) and focus.isAncestorOf(self)):
            self.setFocus(Qt.FocusReason.OtherFocusReason)


class SubTabs(QWidget):
    """A tab's own strip of sub-tabs over a stack of scrolling pages, the Frame tab's look: named
    tabs first, then icon-only ones after a divider. The tab in front is kept under setting. held gives
    a page, by key, the strip that stays in view above its cards."""

    current_changed = pyqtSignal(str)

    def __init__(
        self,
        repo,
        setting: str,
        pages: Sequence[tuple[str, str, str, QWidget]],
        icon_only: Sequence[str] = (),
        held: Mapping[str, QWidget] | None = None,
    ):
        super().__init__()
        self._repo = repo
        self._setting = setting
        names = [title for key, title, _icon, _page in pages if key not in icon_only]
        self.bar = OverflowBar(
            height=38,
            min_item=PanelTab.min_width(names, stacked=False),
            inset=CARD_RAIL + THEME.space_xs,
            track=True,
        )
        self.stack = PageStack()
        self.keys: list[str] = []
        self.buttons: list[PanelTab] = []
        for i, (key, title, icon, page) in enumerate(pages):
            btn = PanelTab(icon, title, icon_only=key in icon_only, divider=bool(icon_only) and key == icon_only[0])
            btn.setToolTip(title)
            btn.clicked.connect(lambda _checked=False, idx=i: self.switch(idx))
            self.bar.add_button(btn, title)
            self.stack.addWidget(held_page(page, held[key]) if held and key in held else PageScroll(page))
            self.keys.append(key)
            self.buttons.append(btn)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, THEME.space_xs, 0, 0)
        layout.setSpacing(THEME.space_sm)
        layout.addWidget(self.bar)
        layout.addWidget(self.stack, 1)

        saved = repo.get_global_setting(setting, self.keys[0])
        self._current = self.keys.index(saved) if saved in self.keys else 0
        self.switch(self._current)

    def switch(self, index: int) -> None:
        self._current = index
        self._repo.save_global_setting(self._setting, self.keys[index])
        self.stack.setCurrentIndex(index)
        for i, btn in enumerate(self.buttons):
            btn.setChecked(i == index)
        self.bar.set_pinned(index)
        self.current_changed.emit(self.keys[index])

    def show_tab(self, key: str) -> None:
        self.switch(self.keys.index(key))

    def current_key(self) -> str:
        return self.keys[self._current]

    def button(self, key: str) -> PanelTab:
        return self.buttons[self.keys.index(key)]
