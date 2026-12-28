from negpy.kernel.system.i18n import tr
from typing import Optional, Sequence
from PyQt6.QtWidgets import (
    QApplication,
    QWIDGETSIZE_MAX,
    QSplitter,
    QWidget,
    QVBoxLayout,
    QComboBox,
    QPushButton,
    QFrame,
    QHBoxLayout,
    QLabel,
)
from PyQt6.QtGui import QFontMetrics, QIcon, QPainter
from PyQt6.QtCore import QEvent, QObject, QSize, Qt, pyqtSignal
from negpy.desktop.view.styles.templates import (
    CARD_RAIL,
    FIELD_LABEL_WIDTH,
    HEADER_HEIGHT,
    accessible_name_from_tooltip,
    edit_count_width,
    header_button,
    labeled_action,
    paint_edit_count,
    tool_toggle,
)
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.fold import Fold
from negpy.desktop.view.widgets.sliders import align_slider_columns
import qtawesome as qta

# Said by every card's Roll half where no roll spans the loaded frames, so the disabled
# control carries the reason once rather than each sidebar wording it again.
NO_ROLL_SCOPE_HINT = tr("These frames are not one roll, so save them as a roll to give them a shared value.")

# Shown under each tab that has a grayed control while Flat Scan is on.
FLAT_SCAN_HINT = tr("Flat Scan is on. The grayed controls change only the print. Turn Flat Scan off to use them.")


def roll_revert_icon(color: str, cutout: str = THEME.bg_card) -> QIcon:
    """Reset to Roll's icon, shared by the section headers and the frame-wide menu items:
    the reset arrow at full height, a film frame cut into its lower right. The cut-out is
    painted in `cutout`, the color of the surface under the icon."""
    film_offset = (0.188, 0.2)
    return qta.icon(
        "fa5s.undo",
        "fa5s.circle",
        "fa5s.film",
        options=[
            {"color": color, "color_disabled": THEME.text_muted},
            {"color": cutout, "scale_factor": 0.924, "offset": film_offset},
            {"color": color, "color_disabled": THEME.text_muted, "scale_factor": 0.66, "offset": film_offset},
        ],
    )


_CHEVRON = 12
_PANE_HEADER_HEIGHT = 34
_HEADER_ACTION_HEIGHT = 22


def header_icon(name: str) -> QIcon:
    return qta.icon(name, color=THEME.text_hint, color_on=THEME.text_primary, color_disabled=THEME.text_muted)


class _HoldReleaseGuard(QObject):
    """Qt drops QPushButton.released when a held button or its ancestor hides, disables, or loses
    window activation; end the hold here so the borrowed compare view cannot wedge."""

    def __init__(self, btn: QPushButton):
        super().__init__(btn)
        self._btn = btn
        self._active = False
        btn.installEventFilter(self)
        btn.pressed.connect(self._on_pressed)
        btn.released.connect(self._on_released)
        btn.destroyed.connect(self._cleanup)

    def _on_pressed(self) -> None:
        if not self._active:
            self._active = True
            app = QApplication.instance()
            if app is not None:
                app.installEventFilter(self)

    def _on_released(self) -> None:
        self._cleanup()

    def _cleanup(self, *_args) -> None:
        if self._active:
            self._active = False
            app = QApplication.instance()
            if app is not None:
                app.removeEventFilter(self)

    def _force_release(self) -> None:
        if not self._active:
            return
        self._cleanup()
        if self._btn.isDown():
            self._btn.setDown(False)
        self._btn.released.emit()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if not self._active:
            return False
        etype = event.type()
        if watched is self._btn:
            if etype in (
                QEvent.Type.Hide,
                QEvent.Type.HideToParent,
                QEvent.Type.WindowBlocked,
                QEvent.Type.WindowDeactivate,
            ) or (etype == QEvent.Type.EnabledChange and not self._btn.isEnabled()):
                self._force_release()
        elif etype == QEvent.Type.ApplicationDeactivate:
            self._force_release()
        elif etype == QEvent.Type.WindowDeactivate and isinstance(watched, QWidget) and watched.isWindow():
            win = self._btn.window()
            pwin = win.parentWidget().window() if win.parentWidget() is not None else None
            if watched is win or watched is pwin:
                self._force_release()
        elif etype == QEvent.Type.Show and isinstance(watched, QWidget) and watched.windowType() == Qt.WindowType.Popup:
            self._force_release()
        return False


class _ScopeWord(QLabel):
    """The words beside the scope icons. In a header short of room they give way before the card's name
    does, and show whole or not at all: the lit icon says the same."""

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(0, super().minimumSizeHint().height())

    def paintEvent(self, event) -> None:
        if self.width() >= self.sizeHint().width():
            super().paintEvent(event)


class _Title(QLabel):
    """A card's name, with its edit count raised after it as on a tab. text() is the name alone."""

    def __init__(self, text: str) -> None:
        super().__init__(text)
        self._edits = 0

    def set_edits(self, count: int) -> None:
        if count != self._edits:
            self._edits = count
            self.setAccessibleName(f"{self.text()} · {count}" if count else "")
            self.updateGeometry()
            self.update()

    def edits(self) -> int:
        return self._edits

    def sizeHint(self) -> QSize:  # noqa: N802
        return super().sizeHint() + QSize(edit_count_width(self._edits), 0)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return super().minimumSizeHint() + QSize(edit_count_width(self._edits), 0)

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        # Whole or not at all: a header short of room would cut the digit.
        if self._edits and self.width() >= self.sizeHint().width():
            fm = self.fontMetrics()
            x = fm.horizontalAdvance(self.text()) + THEME.space_xs / 2
            paint_edit_count(QPainter(self), x, (self.height() - fm.height()) // 2, self._edits)


class CollapsibleSection(QWidget):
    """
    A card: a header button over a body, which the header folds. *pane* is for a section that fills a pane of
    its own (Analysis): it lies on the panel ground, with no card surface. header=False is for one named by
    its tab alone (Basic, Library): it has no header and never folds, and the caller places info_btn.
    *header_chart* is a small chart drawn on the header; HeaderChartBand places it.
    """

    reset_requested = pyqtSignal()
    roll_revert_requested = pyqtSignal()
    expanded_changed = pyqtSignal(bool)
    info_requested = pyqtSignal()
    selection_toggled = pyqtSignal(bool)
    scope_selected = pyqtSignal(str)  # "frame" | "roll"

    def __init__(
        self,
        title: str,
        expanded: bool = True,
        icon: Optional[QIcon] = None,
        header_chart: Optional[QWidget] = None,
        info: bool = False,
        select: bool = False,
        collapsible: bool = True,
        header: bool = True,
        pane: bool = False,
        parent=None,
    ):
        super().__init__(parent)
        self._title_text = title
        collapsible = collapsible and header
        self.collapsible = collapsible
        if not collapsible:
            expanded = True

        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(0, 0, 0, 0)
        self.main_layout.setSpacing(0)

        self.toggle_button = QPushButton()
        if collapsible:
            self.toggle_button.setAccessibleName(self._title_text)
            self.toggle_button.setCheckable(True)
            # A click must not leave the focus ring on the header.
            self.toggle_button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            self.toggle_button.setChecked(expanded)
            self.toggle_button.setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            self.toggle_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.toggle_button.setFixedHeight(_PANE_HEADER_HEIGHT if pane else HEADER_HEIGHT)

        # Styled by the QPushButton#collapsible_header rules in modern_dark.qss.
        self.toggle_button.setObjectName("collapsible_header")
        self.toggle_button.setProperty("pane", pane)
        if not header:
            self.toggle_button.hide()

        btn_layout = QHBoxLayout(self.toggle_button)
        btn_layout.setContentsMargins(CARD_RAIL, 0, CARD_RAIL, 0)
        btn_layout.setSpacing(10)
        # Kept typed: toggle_button.layout() widens to QLayout | None.
        self._header_row = btn_layout

        # Nested in the header button like reset_btn, so a click on it does not also collapse
        # the section. It reads "on of total" and is checked only when every row is on; a click
        # turns them all on, or all off when they already are.
        self.select_box: Optional[QPushButton] = None
        if select:
            self.select_box = tool_toggle("", "0/0", tr("Turn every {title} setting on or off", title=title))
            self.select_box.setCursor(Qt.CursorShape.PointingHandCursor)
            self.select_box.clicked.connect(self._on_select_clicked)
            btn_layout.addWidget(self.select_box)

        self.icon_label: Optional[QLabel] = None
        if icon:
            self.icon_label = QLabel()
            self.icon_label.setPixmap(icon.pixmap(14, 14))
            btn_layout.addWidget(self.icon_label)

        self.title_label = _Title(self._title_text)
        self.title_label.setStyleSheet(
            f"font-weight: {THEME.weight_semibold}; font-size: {THEME.font_size_header}px; letter-spacing: 0.01em; background: transparent;"
        )
        btn_layout.addWidget(self.title_label)

        btn_layout.addStretch()

        # Built by add_compare_button; shown with reset_btn.
        self.compare_btn: Optional[QPushButton] = None

        self.reset_btn = header_button(header_icon("fa5s.undo"), tr("Reset {title} to defaults", title=title))
        self.reset_btn.setVisible(False)
        self.reset_btn.clicked.connect(self._on_reset_clicked)
        btn_layout.addWidget(self.reset_btn)

        # Hidden until set_roll_revert: most cards on most frames already follow the roll.
        self.roll_revert_btn = header_button(roll_revert_icon(THEME.text_hint), tr("Reset {title} to the roll's settings", title=title))
        self.roll_revert_btn.setVisible(False)
        self.roll_revert_btn.clicked.connect(self.roll_revert_requested)
        btn_layout.addWidget(self.roll_revert_btn)
        self.roll_revert_available = False

        self._hover_btns: list[QPushButton] = []

        # Lazily built by set_scope_buttons(): a section owning no settings has no scope
        # to choose between.
        self.scope_label: Optional[QLabel] = None
        self.frame_btn: Optional[QPushButton] = None
        self.roll_btn: Optional[QPushButton] = None
        self._scope = "frame"
        self.modified_count = 0

        # The guide button and the chevron end every header, so each card has them at the same place.
        self.info_btn: Optional[QPushButton] = None
        if info:
            # Nested in the header button, like reset_btn: it eats its own clicks, so opening the help
            # does not also collapse the section.
            self.info_btn = header_button(header_icon("fa5s.info-circle"), tr("Open the {title} guide", title=title))
            self.info_btn.clicked.connect(self.info_requested)
            if header:
                btn_layout.addWidget(self.info_btn)

        self.chevron_label: Optional[QLabel] = None
        if collapsible:
            self.chevron_label = QLabel()
            self.chevron_label.setStyleSheet("background: transparent;")
            self._update_chevron(expanded)
            btn_layout.addWidget(self.chevron_label)
        else:
            # The place of the chevron, so the guide button lines up with the other cards.
            btn_layout.addSpacing(_CHEVRON + btn_layout.spacing())

        self.header_chart = header_chart
        if header_chart is not None:
            header_chart.setParent(self.toggle_button)
            header_chart.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            header_chart.lower()
        self.main_layout.addWidget(self.toggle_button)

        self.content_area = QFrame(self)
        self.content_area.setObjectName("collapsible_content")
        self.content_area.setProperty("pane", pane)
        self.content_area.setProperty("headless", not header)
        self.content_layout = QVBoxLayout(self.content_area)
        top = (0 if pane else THEME.space_sm) if header else (THEME.space_lg if pane else CARD_RAIL)
        self.content_layout.setContentsMargins(CARD_RAIL, top, CARD_RAIL, THEME.space_sm if pane else CARD_RAIL)
        self.content_layout.setSpacing(THEME.space_sm)
        self.content_area.setVisible(expanded)

        self.main_layout.addWidget(self.content_area)

        if collapsible:
            self.toggle_button.toggled.connect(self._on_toggle)

    def face(self) -> QWidget:
        """What stands for the card on screen: its header, or its body where it has none."""
        return self.content_area if self.toggle_button.isHidden() else self.toggle_button

    def header_text_end(self) -> int:
        """Where the title ends in the header, with room for a count while it shows none."""
        title = self.title_label
        counted = QFontMetrics(title.font()).horizontalAdvance(title.text()) + edit_count_width(9)
        return title.x() + max(title.sizeHint().width(), counted) + self._header_row.spacing()

    def header_buttons_width(self, with_edit_buttons: bool) -> int:
        """What the buttons take at the header's right end. *with_edit_buttons* counts the eye and Reset while hidden."""
        row = self._header_row
        kept = [*self._hover_btns, *((self.compare_btn, self.reset_btn) if with_edit_buttons else ())]
        shown = [w for i in range(row.count()) if (w := row.itemAt(i).widget()) is not None]
        shown = [w for w in shown[shown.index(self.title_label) + 1 :] if w in kept or w.isVisibleTo(self.toggle_button)]
        return row.contentsMargins().right() + sum(w.width() + row.spacing() for w in shown)

    def set_content(self, widget: QWidget) -> None:
        # Plain QWidget content is painted bg_panel by the global `QWidget {}` QSS rule, covering
        # the bg_card card frame, since custom subclasses are not auto-painted. The objectName
        # rule forces it transparent either way.
        widget.setObjectName("collapsible_content_body")
        self.content_layout.addWidget(widget)
        align_slider_columns(widget)
        # A combo's own minimum is its longest item, which would hold the card wide; it elides instead.
        for combo in widget.findChildren(QComboBox):
            combo.setMinimumWidth(min(FIELD_LABEL_WIDTH, combo.minimumSizeHint().width()))

    def _update_chevron(self, expanded: bool) -> None:
        if self.chevron_label is None:
            return
        if expanded:
            self.chevron_label.setPixmap(qta.icon("fa5s.chevron-down", color=THEME.text_secondary).pixmap(_CHEVRON, _CHEVRON))
        else:
            self.chevron_label.setPixmap(qta.icon("fa5s.chevron-right", color=THEME.text_secondary).pixmap(_CHEVRON, _CHEVRON))

    def set_modified(self, count: int) -> None:
        """Count the edits after the title and show the reset button. The count is the
        distance from NegPy's defaults; the scope pair carries the roll state."""
        self.modified_count = count
        visible = count > 0
        self.reset_btn.setVisible(visible)
        if self.compare_btn is not None:
            self.compare_btn.setVisible(visible)
        self.title_label.set_edits(count)
        if self.collapsible:
            self.toggle_button.setAccessibleName(f"{self._title_text} · {count}" if visible else self._title_text)

    def set_roll_revert(self, available: bool) -> None:
        """Show Reset to Roll while this frame holds something other than the roll's value
        on this card."""
        self.roll_revert_available = available
        self.roll_revert_btn.setVisible(available)

    def set_selection_state(self, checked: int, total: int) -> None:
        """Reflect how many of the section's rows are on. Emits nothing."""
        if self.select_box is None:
            return
        self.select_box.blockSignals(True)
        self.select_box.setChecked(total > 0 and checked == total)
        self.select_box.setText(f"{checked}/{total}")
        self.select_box.blockSignals(False)

    def _on_select_clicked(self) -> None:
        if self.select_box is None:
            return
        self.selection_toggled.emit(self.select_box.isChecked())

    def _on_reset_clicked(self) -> None:
        self.reset_requested.emit()

    def _on_toggle(self, checked: bool) -> None:
        self.content_area.setVisible(checked)
        self._update_chevron(checked)
        self.expanded_changed.emit(checked)

    def expand(self) -> None:
        if self.collapsible and not self.toggle_button.isChecked():
            self.toggle_button.setChecked(True)

    def set_expanded(self, expanded: bool) -> None:
        if self.collapsible:
            self.toggle_button.setChecked(expanded)

    def add_header_toggle(self, icon_name: str, tooltip: str) -> QPushButton:
        btn = header_button(header_icon(icon_name), tooltip)
        btn.setCheckable(True)
        self._add_to_header(btn)
        return btn

    def add_header_action(self, icon_name: str, label: str, tooltip: str) -> QPushButton:
        """A labeled_action in the header of a pane."""
        btn = labeled_action(icon_name, label, tooltip)
        btn.setStyleSheet("")
        btn.setObjectName("header_action")
        btn.setIconSize(QSize(_CHEVRON, _CHEVRON))
        btn.setFixedHeight(_HEADER_ACTION_HEIGHT)
        self._add_to_header(btn)
        return btn

    def _add_to_header(self, widget: QWidget) -> None:
        last = self.info_btn or self.chevron_label
        self._header_row.insertWidget(self._header_row.indexOf(last) if last else -1, widget)

    def add_compare_button(self, tooltip: str) -> QPushButton:
        """The eye left of Reset: held, the canvas shows the frame without this card."""
        btn = header_button(header_icon("fa5s.eye"), tooltip)
        btn.setVisible(self.modified_count > 0)
        _HoldReleaseGuard(btn)
        self._header_row.insertWidget(self._header_row.indexOf(self.reset_btn), btn)
        self.compare_btn = btn
        return btn

    def add_header_button(self, icon_name: str, tooltip: str, on_hover: bool = False) -> QPushButton:
        """A one-shot action in the header, the twin of add_header_toggle. *on_hover* shows it only
        while the pointer is on the card; it keeps its place."""
        btn = header_button(header_icon(icon_name), tooltip)
        if on_hover:
            policy = btn.sizePolicy()
            policy.setRetainSizeWhenHidden(True)
            btn.setSizePolicy(policy)
            btn.setVisible(False)
            self._hover_btns.append(btn)
        self._add_to_header(btn)
        return btn

    def enterEvent(self, event) -> None:  # noqa: N802
        for btn in self._hover_btns:
            btn.setVisible(True)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        for btn in self._hover_btns:
            btn.setVisible(False)
        super().leaveEvent(event)

    def set_scope_buttons(
        self, visible: bool, scope: str, roll_tooltip: str = "", frame_tooltip: str = "", roll_enabled: bool = True
    ) -> None:
        """The header's Frame/Roll pair: which scope this card's values live at, and the
        one click that moves them to the other. The active half is checked and takes its scope's
        color; the other is the affordance, and clicking the active one does nothing. A
        Roll-tab card reads its lock here, a frame card is always Frame and uses Roll as a one-shot
        push.

        `roll_enabled=False` keeps the pair readable where there is no roll to move values
        to: the frames are not one roll, which is a fact worth showing rather than hiding
        the pair and leaving the scope unsaid."""
        if self.scope_label is None:
            self.scope_label = _ScopeWord()
            self.scope_label.setStyleSheet(f"font-size: {THEME.font_size_small}px; color: {THEME.text_secondary}; background: transparent;")
            self._add_to_header(self.scope_label)
        self.scope_label.setText(tr("This Frame") if scope == "frame" else tr("Roll"))
        self.scope_label.setVisible(visible)
        if self.frame_btn is None:
            self.frame_btn = self._build_scope_button("fa5s.image", "frame")
            self.roll_btn = self._build_scope_button("fa5s.film", "roll")
        self._scope = scope
        for btn, key, color in ((self.frame_btn, "frame", THEME.scope_frame), (self.roll_btn, "roll", THEME.scope_roll)):
            active = key == scope
            btn.setVisible(visible)
            btn.setChecked(active)
            btn.setIcon(qta.icon(btn.property("scope_icon"), color=color if active else THEME.text_hint, color_disabled=THEME.text_muted))
        self.roll_btn.setEnabled(roll_enabled)
        frame_tip = frame_tooltip or tr("{title} is this frame's own", title=self._title_text)
        roll_tip = roll_tooltip or tr("Give the roll this frame's {title}…", title=self._title_text)
        self.frame_btn.setToolTip(frame_tip)
        self.frame_btn.setAccessibleName(accessible_name_from_tooltip(frame_tip))
        self.roll_btn.setToolTip(roll_tip)
        self.roll_btn.setAccessibleName(accessible_name_from_tooltip(roll_tip))

    def _build_scope_button(self, icon_name: str, scope: str) -> QPushButton:
        btn = header_button(QIcon(), "")
        btn.setCheckable(True)
        btn.setProperty("scope_icon", icon_name)
        # Checked is display only: the pair is a readout as much as a control, so a click
        # on the half already active must not un-check it into a third, meaningless state.
        btn.clicked.connect(lambda: self._on_scope_clicked(scope))
        self._add_to_header(btn)
        return btn

    def _on_scope_clicked(self, scope: str) -> None:
        if scope == self._scope:
            self.frame_btn.setChecked(self._scope == "frame")
            self.roll_btn.setChecked(self._scope == "roll")
            return
        self.scope_selected.emit(scope)


class HeaderChartBand(QObject):
    """Places the header charts of a page on one band behind their titles: from the longest title to the first
    button. A page with several keeps room for the eye and Reset, so an edit never moves them; a lone chart
    uses that room until the buttons show."""

    HEIGHT = 19
    MIN_WIDTH = 60  # A narrower histogram says nothing, so it hides.

    def __init__(self, sections: Sequence[CollapsibleSection]) -> None:
        super().__init__(sections[0])
        self._sections = tuple(sections)
        for section in self._sections:
            section.toggle_button.installEventFilter(self)
        self._place()

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Show, QEvent.Type.LayoutRequest):
            self._place()
        return False

    def _place(self) -> None:
        left = max(s.header_text_end() for s in self._sections)
        right = max(s.header_buttons_width(with_edit_buttons=len(self._sections) > 1) for s in self._sections)
        for section in self._sections:
            button = section.toggle_button
            width = button.width() - left - right
            section.header_chart.setVisible(width >= self.MIN_WIDTH)
            section.header_chart.setGeometry(left, button.height() - self.HEIGHT, max(width, 0), self.HEIGHT)


def headless_card(content: QWidget) -> QFrame:
    """A card with no name of its own, around a body its tab already names."""
    card = QFrame()
    card.setObjectName("collapsible_content")
    card.setProperty("headless", True)
    layout = QVBoxLayout(card)
    layout.setContentsMargins(CARD_RAIL, CARD_RAIL, CARD_RAIL, CARD_RAIL)
    layout.addWidget(content)
    return card


# Between a pane that folds and the tabs under it: room to grab while it is open.
PANE_GAP = 6
PANE_GAP_FOLDED = 2


def fit_pane(
    splitter: QSplitter, index: int, expanded: bool, open_height: int, folded_height: int, rest_min: int, resize: bool = True
) -> None:
    """Folds pane *index* of a two-pane *splitter* to *folded_height*, held there so a drag cannot open an
    empty pane, or opens it to *open_height* and leaves the other pane at least *rest_min*. Before a
    splitter's first show Qt rescales any sizes set, so its owner passes resize=False until then."""
    pane = splitter.widget(index)
    pane.setMinimumHeight(0 if expanded else folded_height)
    pane.setMaximumHeight(QWIDGETSIZE_MAX if expanded else folded_height)
    total = sum(splitter.sizes())
    if total <= 0 or not resize:
        return
    height = min(max(open_height, folded_height), max(folded_height, total - rest_min)) if expanded else folded_height
    sizes = [total - height, total - height]
    sizes[index] = height
    splitter.setSizes(sizes)


def make_section(
    repo,
    title: str,
    key: str,
    content: QWidget,
    icon_name: str,
    default_expanded: bool = False,
    header_chart: Optional[QWidget] = None,
    collapsible: bool = True,
    *,
    header: bool = True,
    pane: bool = False,
    persist: bool = True,
) -> CollapsibleSection:
    """The one way a sidebar builds a section: persisted under section_expanded_{key}, and the
    ⓘ guide present exactly when docs/USER_GUIDE.md carries a `panel:{key}` marker. The help
    dialog is parented to the section, so it centres on the window the section is in.
    collapsible=False always expands and never reads or writes the persisted setting; repo=None
    or persist=False keeps the section but not its expanded state."""
    from negpy.desktop.view.widgets.section_help_dialog import SectionHelpDialog, has_guide

    collapsible = collapsible and header
    persist = persist and collapsible and repo is not None
    if collapsible:
        setting = f"section_expanded_{key}"
        persisted = repo.get_global_setting(setting) if persist else None
        expanded = default_expanded if persisted is None else bool(persisted)
    else:
        expanded = True
    section = CollapsibleSection(
        title,
        expanded=expanded,
        icon=qta.icon(icon_name, color=THEME.text_hint),
        header_chart=header_chart,
        info=has_guide(key),
        collapsible=collapsible,
        header=header,
        pane=pane,
    )
    section.set_content(content)
    if repo is not None:
        for fold in content.findChildren(Fold):
            fold.bind(repo)
    if persist:
        section.expanded_changed.connect(lambda checked: repo.save_global_setting(setting, checked))
    if section.info_btn:
        section.info_requested.connect(lambda: SectionHelpDialog(key, title, section, repo=repo).exec())
    return section


def hidden_by_gating(widget: QWidget) -> bool:
    """True when the mode or config retired *widget*, as opposed to it being off-screen.

    Not isVisible(): a collapsed section, an off-screen tab and a closed dock all read as
    invisible. Gating hides the widget, a block in its sidebar or the whole section, never
    the section's content_area — the collapse flag — so the walk stops there.
    """
    section = widget.parentWidget()
    while section is not None and not isinstance(section, CollapsibleSection):
        section = section.parentWidget()
    if section is None:
        return False
    # A closed fold hides its controls the way a collapsed card does: the user's choice, not gating.
    node = widget
    while node is not None and node is not section.content_area:
        # Explicitly: a child that was never shown also reads as hidden.
        if node.isHidden() and node.testAttribute(Qt.WidgetAttribute.WA_WState_ExplicitShowHide) and not isinstance(node, Fold):
            return True
        node = node.parentWidget()
    return section.isHidden()
