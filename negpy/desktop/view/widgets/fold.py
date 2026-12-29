"""Fine-tune controls folded behind a chevron: a rail under its parent control, or a group under its sub-header."""

from negpy.kernel.system.i18n import tr

from typing import Callable

from PyQt6.QtCore import QEvent, QPointF, QRectF, QSize, Qt
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QPainter
from PyQt6.QtWidgets import QAbstractButton, QHBoxLayout, QLayout, QVBoxLayout, QWidget
import qtawesome as qta

from negpy.desktop.view.styles.fonts import ui_font_family
from negpy.desktop.view.styles.templates import FieldLabel, edit_count_text, edit_count_width, paint_edit_count, wrap_tooltip
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.sliders import CompactSlider, SliderGroup

_CHEVRON = 10
_SIGN = 10


class FoldButton(QAbstractButton):
    """A chevron, and with text a sub-header that folds the group under it. It turns white while a
    control behind it is edited, and a closed sub-header counts the edits. A warning sign on a
    closed fold is a warning its owner reports."""

    GUTTER = 20

    def __init__(self, text: str = "", parent=None) -> None:
        super().__init__(parent)
        self.setCheckable(True)
        self._base_name = text
        self.setText(text.upper())
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setMinimumHeight(self.GUTTER)
        self._edits = 0
        self._warning = False
        self._font = QFont(ui_font_family())
        self._font.setPixelSize(THEME.font_size_base)
        self._font.setWeight(QFont.Weight(THEME.weight_semibold))
        if not text:
            self.setFixedWidth(self.GUTTER)
        self.toggled.connect(lambda _on: self._sync_accessible_name())
        self._sync_accessible_name()

    def set_base_accessible_name(self, name: str) -> None:
        self._base_name = name
        self._sync_accessible_name()

    def _sync_accessible_name(self) -> None:
        if not self._base_name:
            return
        if self._edits and not self.isChecked():
            name = f"{self._base_name} · {edit_count_text(self._edits)}"
        elif self.is_warning():
            name = f"{self._base_name} · ⚠"
        else:
            name = self._base_name
        self.setAccessibleName(name)

    def set_marks(self, edits: int, warning: bool) -> None:
        if (edits, warning) != (self._edits, self._warning):
            self._edits = edits
            self._warning = warning
            self._sync_accessible_name()
            self.update()

    def edits(self) -> int:
        return self._edits

    def is_warning(self) -> bool:
        return self._warning and not self._edits and not self.isChecked()

    def sizeHint(self) -> QSize:  # noqa: N802
        # A sub-header's mark follows its name.
        text = QFontMetrics(self._font).horizontalAdvance(self.text()) + edit_count_width(99) if self.text() else 0
        return QSize(self.GUTTER + text, max(self.GUTTER, QFontMetrics(self._font).height(), _CHEVRON + 2 * THEME.space_xs))

    def enterEvent(self, event) -> None:
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rest = THEME.text_primary if self.underMouse() else THEME.text_secondary if self.text() else THEME.text_hint
        color = THEME.mark_edited if self._edits else rest
        icon = qta.icon("ph.caret-down-bold" if self.isChecked() else "ph.caret-right-bold", color=color)
        chevron_x = 0 if self.text() else (self.GUTTER - _CHEVRON) // 2
        top = (self.height() - _CHEVRON) // 2
        p.drawPixmap(chevron_x, top, icon.pixmap(_CHEVRON, _CHEVRON))
        if self.text():
            p.setFont(self._font)
            p.setPen(QColor(color))
            p.drawText(QRectF(self.GUTTER, 0, self.width() - self.GUTTER, self.height()), Qt.AlignmentFlag.AlignVCenter, self.text())
            if self._edits and not self.isChecked():
                fm = QFontMetrics(self._font)
                x = self.GUTTER + fm.horizontalAdvance(self.text()) + THEME.space_xs / 2
                # The button is no higher than its name, so the count starts just inside it.
                paint_edit_count(p, x, max(1, (self.height() - fm.height()) // 2), self._edits, color)
        if self.is_warning():
            if self.text():
                center = QPointF(self.GUTTER + QFontMetrics(self._font).horizontalAdvance(self.text()) + THEME.space_md, self.height() / 2)
                center += QPointF(_SIGN / 2, 0)
            else:
                center = QPointF(chevron_x + _CHEVRON, top)
            sign = qta.icon("ph.warning-fill", color=THEME.warn_amber).pixmap(_SIGN, _SIGN)
            p.drawPixmap(int(center.x() - _SIGN / 2), int(center.y() - _SIGN / 2), sign)
        if self.hasFocus():
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QColor(THEME.border_focus))
            p.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), THEME.radius_sm, THEME.radius_sm)


def _names(content: QWidget) -> str:
    names = [s.label.text() for s in content.findChildren(CompactSlider)] + [f.text() for f in content.findChildren(FieldLabel)]
    return ", ".join(names)


class Fold(QWidget):
    """Holds content behind FoldButtons. Open or closed is the user's choice, saved per key
    once bound; mode gating hides the content, never the fold, so the buttons hide with it."""

    def __init__(self, key: str, content: QWidget, button: FoldButton, parent=None, *, default_open: bool = False, names: str = "") -> None:
        super().__init__(parent)
        self.key = key
        self.content = content
        self.button = button
        self.buttons: list[FoldButton] = []
        self._open = False
        self._warning = False
        self._default_open = default_open
        self._item_names = names  # for content with no labeled slider or field to name it by
        self._repo = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(content)
        content.installEventFilter(self)
        self._controls = [*content.findChildren(CompactSlider), *content.findChildren(QAbstractButton)]
        for control in self._controls:
            control.installEventFilter(self)
        self.setVisible(False)
        self._add(button)
        self.set_open(default_open)
        self._sync_mark()
        self._sync_tooltip()

    def _add(self, button: FoldButton) -> None:
        self.buttons.append(button)
        button.setChecked(self._open)
        button.toggled.connect(self.set_open)
        button.setVisible(not self.content.isHidden())

    def attach(self, parent: CompactSlider | QHBoxLayout) -> None:
        """A second chevron, for a parent row that stands in for the first (a channel trim)."""
        self._add(_gutter_button(parent))

    def bind(self, repo) -> None:
        """Restore the saved state, then save each change."""
        saved = repo.get_global_setting(f"fold_{self.key}")
        self.set_open(self._default_open if saved is None else bool(saved))
        self._repo = repo
        self._sync_tooltip()

    def is_open(self) -> bool:
        return self._open

    def set_open(self, open_: bool) -> None:
        if open_ == self._open:
            return
        self._open = open_
        for button in self.buttons:
            button.setChecked(open_)
        self.setVisible(open_)
        self._sync_mark()
        self._sync_tooltip()
        if self._repo is not None:
            self._repo.save_global_setting(f"fold_{self.key}", open_)

    def _sync_tooltip(self) -> None:
        names = self._item_names or _names(self.content)
        text = (tr("Hide {names}", names=names) if self._open else tr("Show {names}", names=names)) if names else ""
        for button in self.buttons:
            button.setToolTip(wrap_tooltip(text) if text else "")
            if not button.text() and text:
                button.set_base_accessible_name(text)

    def set_warning(self, warning: bool) -> None:
        """Mark the closed fold with a warning sign: something behind it needs a look (a clipping readout)."""
        self._warning = warning
        self._sync_mark()

    def _sync_mark(self) -> None:
        """A control is an edit while its "edited" property is set, a clearable_tool_toggle while its × shows."""
        edits = sum(
            not c.isHidden() and bool(c.property("edited") or ((clear := getattr(c, "clear_btn", None)) and not clear.isHidden()))
            for c in self._controls
        )
        for button in self.buttons:
            button.set_marks(edits, self._warning)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if event.type() in (QEvent.Type.ShowToParent, QEvent.Type.HideToParent, QEvent.Type.DynamicPropertyChange):
            if obj is self.content:
                for button in self.buttons:
                    button.setVisible(not self.content.isHidden())
            self._sync_mark()
        return False


def _gutter_button(parent: CompactSlider | QHBoxLayout) -> FoldButton:
    button = FoldButton()
    # The label gives the gutter up for good, so a gated chevron keeps its room.
    policy = button.sizePolicy()
    policy.setRetainSizeWhenHidden(True)
    button.setSizePolicy(policy)
    row = QWidget.layout(parent) if isinstance(parent, CompactSlider) else parent
    anchor = parent if isinstance(parent, CompactSlider) else parent.itemAt(0).widget()
    # An unparented row has no spacing yet; the style's default is space_md.
    if row.spacing() < 0:
        row.setSpacing(THEME.space_md)
    row.insertWidget(0, button)
    # align_slider_columns gives the anchor's label the gutter less.
    anchor.setProperty("fold_gutter", FoldButton.GUTTER + row.spacing())
    return button


def rail_fold(key: str, parent: CompactSlider | QHBoxLayout, *items: QWidget | QLayout) -> Fold:
    """The rail of items under parent, folded behind a chevron in the gutter of parent's row.
    parent is a CompactSlider or a field_row. Only the chevron toggles the fold: a click on the
    name is half of a slider's reset double-click."""
    return Fold(key, SliderGroup(*items), _gutter_button(parent))


def group_fold(
    key: str, title: str, *items: QWidget | QLayout, buttons: tuple[QWidget, ...] = (), default_open: bool = False
) -> tuple[QHBoxLayout, Fold]:
    """A sub-header that folds the items under it: (header row, fold). buttons sit at the row's
    right end, as in header_row."""
    button = FoldButton(tr(title))
    row = QHBoxLayout()
    row.setContentsMargins(0, THEME.space_xl, 0, 0)
    row.addWidget(button, 1)
    for btn in buttons:
        row.addWidget(btn)
    return row, Fold(key, SliderGroup(*items), button, default_open=default_open)


def show_while(parent: CompactSlider, rail: QWidget, active: Callable[[float], bool] = lambda v: v != 0.0) -> Callable[[], None]:
    """Show rail only while parent's value lets its members act. Returns the refresh a sidebar's
    sync_ui calls after it sets parent, since that path emits nothing."""

    def refresh(*_) -> None:
        rail.setVisible(active(parent.value()))

    parent.valueChanged.connect(refresh)
    refresh()
    return refresh
