from typing import Mapping, Sequence

from PyQt6.QtCore import QElapsedTimer, QEvent, QObject, QPoint, Qt, pyqtSignal
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import QApplication, QLayout, QScrollArea, QStackedWidget, QVBoxLayout, QWidget

from negpy.desktop.view.styles.templates import CARD_RAIL
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.collapsible import CollapsibleSection, HeaderChartBand
from negpy.desktop.view.widgets.fold import Fold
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


class _SecondClick(QObject):
    """Takes the second click of a double-click on a button that slides away after the first one. It would
    change the control that comes under the pointer."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._since = QElapsedTimer()
        self._at = QPoint()

    def expect(self) -> None:
        self._at = QCursor.pos()
        self._since.start()
        self.parent().window().windowHandle().installEventFilter(self)

    def eventFilter(self, window, event) -> bool:  # noqa: N802
        if self._since.elapsed() >= QApplication.doubleClickInterval():
            window.removeEventFilter(self)
            return False
        if event.type() not in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick):
            return False
        return (event.globalPosition().toPoint() - self._at).manhattanLength() < QApplication.startDragDistance()


class PageScroll(QScrollArea):
    """Scrolls a tab_page. The scroll bar takes its width out of the page's right margin, so the cards
    keep theirs and stay in line with the tab strip above. A card or fold that a click opens comes into view."""

    def __init__(self, page: QWidget):
        super().__init__()
        self.setWidgetResizable(True)
        self._glide = WheelGlide(self)
        # A click on the page ends typing in a box; Tab goes on to the page's first control.
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setWidget(page)
        # The page grows in the same layout pass as its cards. Else one frame shows them squeezed into its old height.
        page.layout().setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        self._second_click = _SecondClick(self)
        openers = [(card.toggle_button, card) for card in page.findChildren(CollapsibleSection)]
        openers += [(button, fold) for fold in page.findChildren(Fold) for button in fold.buttons]
        for button, body in openers:
            button.toggled.connect(lambda _on, w=body: self._lay_out_now(w))
            # Not toggled: Expand All, a restored state and a jump to a control open cards too.
            button.clicked.connect(lambda on, b=button, w=body: self._show_opened(b, w) if on else None)

    def _lay_out_now(self, changed: QWidget) -> None:
        """Qt lays out one level at a time, from changed up to the page, and a frame can come between two."""
        if not self.isVisible():
            return
        while changed is not self.viewport():
            if (layout := QWidget.layout(changed)) is not None:
                layout.activate()
            changed = changed.parentWidget()
        QApplication.sendEvent(self, QEvent(QEvent.Type.LayoutRequest))  # fits the page and the scroll bar

    def _show_opened(self, button: QWidget, body: QWidget) -> None:
        """Scroll only as far as shows all of it, or as much as fits under the button that opened it."""
        if not self.isVisible():
            return
        page = self.widget()
        margins = page.layout().contentsMargins()
        top = button.mapTo(page, QPoint(0, 0)).y() - margins.top()
        end = body.mapTo(page, QPoint(0, body.height())).y() + margins.bottom()
        here = self.verticalScrollBar().value()
        if self._glide.glide_to(min(top, max(here, end - self.viewport().height()))):
            self._second_click.expect()

    def focusNextPrevChild(self, forward: bool) -> bool:  # noqa: N802
        # Qt scrolls to the control that takes the focus from where the page is now.
        self._glide.finish()
        return super().focusNextPrevChild(forward)

    def least_width(self) -> int:
        """What the page needs beside a scroll bar or a full margin, whichever it shows."""
        page = self.widget()
        return page.minimumSizeHint().width() - page.layout().contentsMargins().right() + CARD_RAIL

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if event.type() == QEvent.Type.Resize and obj is self.widget():
            self._fit_margin()
        return super().eventFilter(obj, event)

    def _fit_margin(self) -> None:
        # From the page's width: Qt changes the scroll bar's range, the page and the view in separate steps,
        # and a frame can come between them.
        bar = self.maximumViewportSize().width() - self.widget().width()
        layout = self.widget().layout()
        margins = layout.contentsMargins()
        margins.setRight(max(0, CARD_RAIL - bar))
        layout.setContentsMargins(margins)
        layout.activate()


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
