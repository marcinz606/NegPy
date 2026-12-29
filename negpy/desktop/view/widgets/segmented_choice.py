import math
from functools import lru_cache

import numpy as np
import qtawesome as qta
from PyQt6.QtCore import QEvent, QObject, QPoint, QPointF, QRect, QRectF, QSize, Qt, QVariantAnimation, pyqtSignal
from PyQt6.QtGui import QAction, QColor, QCursor, QFont, QFontMetrics, QFontMetricsF, QImage, QPainter, QPen
from PyQt6.QtWidgets import QApplication, QMenu, QPushButton, QWidget

from negpy.desktop.view.styles.icons import small
from negpy.desktop.view.styles.templates import (
    COMPACT_BUTTON_HEIGHT,
    ICON_BUTTON_WIDTH,
    BarInks,
    accessible_name_from_tooltip,
    default_button_height,
    edit_count_width,
    paint_edit_count,
    tool_toggle_qss,
    wrap_tooltip,
)
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.sliders import BaseSlider


class RightClickToggleAll(QObject):
    """A right-click on any of *widgets* emits toggledAll: True unless every option is on.
    *options* returns the on state of each shown, enabled option; by default the widgets' own."""

    toggledAll = pyqtSignal(bool)

    def __init__(self, widgets: list[QWidget], options=None):
        super().__init__(widgets[0])
        self._widgets = list(widgets)
        self._options = options or (lambda: [w.isChecked() for w in self._widgets if not w.isHidden() and w.isEnabled()])
        for widget in self._widgets:
            widget.installEventFilter(self)

    def watch(self, widget: QWidget) -> None:
        """*widget* takes the same right-click."""
        widget.installEventFilter(self)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        # The context menu event follows the press; eaten so no parent menu opens over it.
        if event.type() == QEvent.Type.ContextMenu:
            return True
        if event.type() != QEvent.Type.MouseButtonPress or event.button() != Qt.MouseButton.RightButton:
            return False
        states = self._options()
        if states:
            self.toggledAll.emit(not all(states))
        return True


class _MenuButton(QPushButton):
    """A button that opens its menu on click."""

    def __init__(self, tooltip: str, parent=None):
        super().__init__(parent)
        # Not setMenu: any ::menu-indicator rule then drops the button's padding.
        self.choice_menu = menu = QMenu(self)
        menu.setToolTipsVisible(True)
        # Qt hides the popup on the press, then emits clicked on the release; that click is swallowed.
        self._swallow_next_click = False
        menu.aboutToHide.connect(self._note_menu_hidden)
        self.clicked.connect(self._open_menu)
        self.setFixedHeight(default_button_height())
        self.setToolTip(wrap_tooltip(tooltip))
        self.plain_tooltip = tooltip

    def _dismissed_by_press_on_button(self) -> bool:
        pressed = bool(QApplication.mouseButtons() & Qt.MouseButton.LeftButton)
        return pressed and self.rect().contains(self.mapFromGlobal(QCursor.pos()))

    def _note_menu_hidden(self) -> None:
        self._swallow_next_click = self._dismissed_by_press_on_button()

    def _open_menu(self) -> None:
        if self._swallow_next_click:
            self._swallow_next_click = False
            return
        self.choice_menu.exec(self.mapToGlobal(self.rect().bottomLeft()))

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        # clicked fires inside super(); clearing after it also disarms a release off the button.
        super().mouseReleaseEvent(event)
        self._swallow_next_click = False


class MenuButton(_MenuButton):
    """A button with a chevron that opens a menu of actions: the owner sets the text and fills
    `choice_menu`."""

    def __init__(self, tooltip: str, parent=None):
        super().__init__(tooltip, parent)
        self._chevron = qta.icon("ph.caret-down-bold", color=THEME.text_secondary, color_disabled=THEME.text_muted)
        self._chevron_size = THEME.font_size_small
        self._chevron_inset = THEME.space_2xl
        self.setStyleSheet(
            f"QPushButton {{font-size: {THEME.font_size_base}px;"
            f" padding: 6px {self._chevron_inset + self._chevron_size + THEME.space_md}px 6px {THEME.space_xl}px;"
            " text-align: left;}"
        )

    def set_inks(self, inks: BarInks) -> None:
        self._chevron = qta.icon("ph.caret-down-bold", color=inks.dim, color_disabled=inks.off)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        s = self._chevron_size
        mode = self._chevron.Mode.Normal if self.isEnabled() else self._chevron.Mode.Disabled
        pix = self._chevron.pixmap(s, s, mode)
        QPainter(self).drawPixmap(QPoint(self.width() - self._chevron_inset - s, (self.height() - s) // 2), pix)


class ToggleMenuButton(_MenuButton):
    """Several independent on/off options behind one button, in the tool-toggle look with no
    chevron. The button takes the checked look while any option is on; an empty label leaves
    it icon-only. With *toggle_all*, a right-click emits toggledAll: True unless every shown,
    enabled option is on. The owner applies it as one edit."""

    toggledAll = pyqtSignal(bool)

    def __init__(self, icon_name: str, label: str, tooltip: str, parent=None, toggle_all: bool = False):
        super().__init__(tooltip, parent)
        self.setStyleSheet(tool_toggle_qss(icon_only=not label))
        self.setCheckable(True)
        self.setIcon(qta.icon(icon_name, color=THEME.text_hint, color_on=THEME.text_primary, color_disabled=THEME.text_muted))
        self.setText(f" {label}" if label else "")
        if not label and tooltip:
            self.setAccessibleName(accessible_name_from_tooltip(tooltip))
        self._toggles: list[QAction] = []
        self._right_click = None
        if toggle_all:
            self._right_click = RightClickToggleAll(
                [self], lambda: [a.isChecked() for a in self._toggles if a.isVisible() and a.isEnabled()]
            )
            self._right_click.toggledAll.connect(self.toggledAll)

    def mirror_right_click(self, widget: QWidget) -> None:
        """*widget*, another button for this one's menu, takes the same right-click."""
        if self._right_click is not None:
            self._right_click.watch(widget)

    def add_toggle(self, label: str, tooltip: str) -> QAction:
        action = QAction(label, self)
        self.choice_menu.addAction(action)
        action.setCheckable(True)
        action.setToolTip(tooltip)
        action.plain_tooltip = tooltip
        action.toggled.connect(self.refresh)
        self._toggles.append(action)
        return action

    def refresh(self) -> None:
        """Re-read the options; call after setting them with signals blocked."""
        self.setChecked(any(a.isChecked() for a in self._toggles))

    def nextCheckState(self) -> None:  # noqa: N802
        # A click opens the menu; the checked look follows the options, not the click.
        pass


_INK_ALPHA = 32  # fainter pixels are an edge's antialiasing, not part of the shape


def _ink(img: QImage) -> QRectF:
    """The part of *img* that holds drawn pixels, in logical pixels; empty when nothing is drawn."""
    alpha = img.convertToFormat(QImage.Format.Format_Alpha8)
    bits = alpha.constBits()
    bits.setsize(alpha.sizeInBytes())
    drawn = np.frombuffer(bits, np.uint8).reshape(alpha.height(), alpha.bytesPerLine())[:, : alpha.width()] >= _INK_ALPHA
    xs, ys = np.flatnonzero(drawn.any(axis=0)), np.flatnonzero(drawn.any(axis=1))
    if not len(xs):
        return QRectF()
    d = img.devicePixelRatio()
    return QRectF(xs[0] / d, ys[0] / d, (xs[-1] + 1 - xs[0]) / d, (ys[-1] + 1 - ys[0]) / d)


@lru_cache(maxsize=256)
def _drawing(icon_name: str, size: int) -> str:
    return small(icon_name) if size <= SegmentedChoice._ICON else icon_name


def icon_ink(icon_name: str, size: int, dpr: float) -> QRectF:
    """Where icon *icon_name* has drawn pixels inside its *size* box: a glyph rarely fills the
    box, and a narrow one leaves empty columns on both sides."""
    box = QRectF(0, 0, size, size)
    ink = _ink(qta.icon(_drawing(icon_name, size), color=THEME.mark_photo).pixmap(QSize(size, size), dpr).toImage())
    return (ink & box) if not ink.isEmpty() else box


_label_ink_cache: dict[tuple[str, str, float], tuple[float, float]] = {}


def _label_ink(label: str, font: QFont, dpr: float) -> tuple[float, float]:
    """(left, width) of the pixels *label* draws, from the x it is drawn at on a whole device pixel.
    Measured from the drawn text: a font's own figures can be off by pixels where it falls back to
    another font for a script."""
    key = (label, font.key(), dpr)
    if key not in _label_ink_cache:
        if len(_label_ink_cache) >= 1024:
            _label_ink_cache.clear()
        _label_ink_cache[key] = _measure_label(label, font, dpr)
    return _label_ink_cache[key]


def _measure_label(label: str, font: QFont, dpr: float) -> tuple[float, float]:
    metrics = QFontMetricsF(font)
    pad = math.ceil(metrics.height())
    width, height = metrics.horizontalAdvance(label) + 2 * pad, 2 * pad
    img = QImage(math.ceil(width * dpr), math.ceil(height * dpr), QImage.Format.Format_ARGB32_Premultiplied)
    img.setDevicePixelRatio(dpr)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setFont(font)
    p.setPen(QColor(THEME.mark_photo))
    p.drawText(QRectF(pad, 0, width, height), Qt.AlignmentFlag.AlignVCenter, label)
    p.end()
    ink = _ink(img)
    return (ink.left() - pad, ink.width()) if not ink.isEmpty() else (0.0, 0.0)


def _paint_track(p: QPainter, rect: QRect, edge: str, fill: str) -> None:
    p.setPen(QPen(QColor(edge), 1))
    p.setBrush(QColor(fill))
    p.drawRoundedRect(QRectF(rect).adjusted(0.5, 0.5, -0.5, -0.5), THEME.radius_lg, THEME.radius_lg)


def _paint_chip(p: QPainter, segment: QRectF, live: bool, lit: bool = False) -> None:
    """The fill of a chosen segment, inside its track. A disabled track keeps a gray chip, so the
    warm chip always means a live choice."""
    fill, edge = (THEME.bg_checked_hover, THEME.border_checked_hover) if lit else (THEME.bg_checked, THEME.border_checked)
    p.setPen(QPen(QColor(edge), 1) if live else Qt.PenStyle.NoPen)
    p.setBrush(QColor(fill if live else THEME.bg_selected))
    pad = THEME.space_xs + 0.5
    p.drawRoundedRect(segment.adjusted(pad, pad, -pad, -pad), THEME.radius_lg - pad / 2, THEME.radius_lg - pad / 2)


class SegmentedChoice(QWidget):
    """One choice out of two to four, all in view: a track whose current segment is filled. A choice
    is (icon, label) or (icon, label, icon color); an icon_only segment shows its label as a
    tooltip. With *name_current*, only the current one shows its label. The colored icon of a choice
    dims while another one is current. *compact* is the low, quieter track over the Analysis chart."""

    currentChanged = pyqtSignal(int)

    _ICON = 14
    _SLIDE_MS = 120

    def __init__(
        self,
        choices: tuple[tuple[str, ...], ...],
        tooltip: str,
        parent=None,
        data: tuple | None = None,
        icon_only: tuple[int, ...] = (),
        compact: bool = False,
        name_current: bool = False,
    ):
        super().__init__(parent)
        self._choices = tuple(choices)
        self._compact = compact
        self._data = tuple(data) if data is not None else tuple(range(len(self._choices)))
        self._name_current = name_current
        self._icon_only = self._all_but(0) if name_current else frozenset(icon_only)
        self._edited = [0] * len(self._choices)
        self._enabled = [True] * len(self._choices)
        self._tips = [""] * len(self._choices)
        self._index = 0
        self._hover = -1
        self._inks: BarInks | None = None
        self._chip_x = 0.0
        self._slide = QVariantAnimation(self)
        self._slide.setDuration(self._SLIDE_MS)
        self._slide.valueChanged.connect(self._on_slide)
        self.setFixedHeight(COMPACT_BUTTON_HEIGHT if compact else default_button_height())
        self.setMouseTracking(True)
        # Tab focus only: a click must not leave the focus ring on the track.
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self._tab_focus = False
        self.setToolTip(wrap_tooltip(tooltip))
        if tooltip:
            self.setAccessibleName(accessible_name_from_tooltip(tooltip))
        if self._choices:
            self.setAccessibleDescription(self.choice_text(self._index))
        self.plain_tooltip = tooltip

    def _all_but(self, index: int) -> frozenset[int]:
        return frozenset(range(len(self._choices))) - {index}

    def set_inks(self, inks: BarInks) -> None:
        """The canvas bar's colors, in place of the panel's."""
        self._inks = inks
        self.update()

    def count(self) -> int:
        return len(self._choices)

    def choice_text(self, index: int) -> str:
        """The name of choice *index*, also for an icon-only one."""
        return self._choices[index][1]

    def currentIndex(self) -> int:  # noqa: N802
        return self._index

    def currentData(self):  # noqa: N802
        return self._data[self._index] if self._choices else None

    def findData(self, value) -> int:  # noqa: N802
        return self._data.index(value) if value in self._data else -1

    def setCurrentIndex(self, index: int) -> None:  # noqa: N802
        if index == self._index or not 0 <= index < len(self._choices):
            return
        if self.isVisible():
            segments = self._segments()
            self._slide.setStartValue(segments[self._index].x() if self._slide.state() != QVariantAnimation.State.Running else self._chip_x)
            self._slide.setEndValue(segments[index].x())
            self._slide.start()
        if not self.signalsBlocked():  # by hand, not by a sync
            BaseSlider.end_gesture()  # a channel or region choice points the same sliders at other settings
        self._index = index
        if self._name_current:
            self._icon_only = self._all_but(index)
            self.updateGeometry()
        self.setAccessibleDescription(self.choice_text(index))
        self.update()
        self.currentChanged.emit(index)

    def set_edited(self, index: int, count: int) -> None:
        self._edited[index] = count
        self.update()

    def is_edited(self, index: int) -> bool:
        return self._edited[index] > 0

    def set_choice_enabled(self, index: int, enabled: bool) -> None:
        self._enabled[index] = enabled
        self.update()

    def is_choice_enabled(self, index: int) -> bool:
        return self._enabled[index]

    def set_choice_tooltip(self, index: int, tooltip: str) -> None:
        self._tips[index] = tooltip

    def _font(self, current: bool) -> QFont:
        font = QFont(self.font())
        font.setPixelSize(THEME.font_size_base)
        font.setWeight(QFont.Weight.DemiBold if current else QFont.Weight.Normal)
        return font

    def _natural(self, i: int, with_icon: bool) -> int:
        if i in self._icon_only:
            return ICON_BUTTON_WIDTH
        icon_name, label, *_ = self._choices[i]
        icon = self._ICON + THEME.space_md if (icon_name and with_icon) else 0
        return 2 * THEME.space_lg + icon + QFontMetrics(self._font(True)).horizontalAdvance(label)

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(sum(self._natural(i, True) for i in range(len(self._choices))), default_button_height())

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(sum(self._natural(i, False) for i in range(len(self._choices))), default_button_height())

    def _show_icons(self) -> bool:
        return self.width() >= self.sizeHint().width()

    def _segments(self) -> list[QRectF]:
        """Labeled segments share the width equally when the widest fits, else each takes
        its own width plus an equal share of the rest."""
        icons = self._show_icons()
        natural = [self._natural(i, icons) for i in range(len(self._choices))]
        labeled = [i for i in range(len(self._choices)) if i not in self._icon_only]
        room = self.width() - sum(natural[i] for i in self._icon_only)
        if labeled and max(natural[i] for i in labeled) * len(labeled) <= room:
            widths = [natural[i] if i in self._icon_only else room / len(labeled) for i in range(len(natural))]
        else:
            share = max(0.0, room - sum(natural[i] for i in labeled)) / max(1, len(labeled))
            widths = [natural[i] + (0 if i in self._icon_only else share) for i in range(len(natural))]
        x, out = 0.0, []
        for w in widths:
            out.append(QRectF(x, 0, w, self.height()))
            x += w
        return out

    def _segment_at(self, pos) -> int:
        return next((i for i, r in enumerate(self._segments()) if r.contains(pos)), -1)

    def _on_slide(self, x) -> None:
        self._chip_x = x
        self.update()

    def tip_at(self, pos: QPoint) -> tuple[str, QRect | None] | None:
        i = self._segment_at(pos.toPointF())
        text = self._tips[i] or (self._choices[i][1] if i in self._icon_only else "") if i >= 0 else ""
        return (text, self._segments()[i].toRect()) if text else None

    def mouseMoveEvent(self, e) -> None:  # noqa: N802
        self._hover = self._segment_at(e.position())
        self.update()

    def leaveEvent(self, e) -> None:  # noqa: N802
        self._hover = -1
        self.update()

    def mousePressEvent(self, e) -> None:  # noqa: N802
        i = self._segment_at(e.position())
        if e.button() == Qt.MouseButton.LeftButton and i >= 0 and self._enabled[i]:
            self._pick(i)

    def keyPressEvent(self, e) -> None:  # noqa: N802
        step = {Qt.Key.Key_Left: -1, Qt.Key.Key_Right: 1}.get(Qt.Key(e.key()))
        if step is None:
            super().keyPressEvent(e)
            return
        i = self._index + step
        while 0 <= i < len(self._choices) and not self._enabled[i]:
            i += step
        if 0 <= i < len(self._choices):
            self._pick(i)

    def _pick(self, index: int) -> None:
        """A click or an arrow key on a choice."""
        self.setCurrentIndex(index)

    def wheelEvent(self, e) -> None:  # noqa: N802
        e.ignore()

    def focusInEvent(self, e) -> None:  # noqa: N802
        # A dialog focuses its first widget when it opens; only Tab earns the ring, and
        # a window regaining focus keeps the one it had.
        if e.reason() != Qt.FocusReason.ActiveWindowFocusReason:
            self._tab_focus = e.reason() in (Qt.FocusReason.TabFocusReason, Qt.FocusReason.BacktabFocusReason)
        super().focusInEvent(e)

    def paintEvent(self, e) -> None:  # noqa: N802
        if not self._choices:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        segments = self._segments()
        live = self.isEnabled()

        inks = self._inks
        edge = inks.track if inks else THEME.border_input if self._compact else THEME.border_primary
        fill = inks.track if inks else THEME.bg_card if self._compact else THEME.bg_input
        _paint_track(p, self.rect(), THEME.border_focus if self.hasFocus() and self._tab_focus else edge, fill)

        if live and 0 <= self._hover != self._index and self._enabled[self._hover]:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(inks.hover if inks else THEME.surface_hover_faint))
            p.drawRoundedRect(segments[self._hover], THEME.radius_lg, THEME.radius_lg)

        chip = QRectF(segments[self._index])
        if self._slide.state() == QVariantAnimation.State.Running:
            chip.moveLeft(self._chip_x)
        _paint_chip(p, chip, live)

        p.setPen(QPen(QColor(inks.line if inks else edge), 1))
        inset = THEME.space_md + 1
        for i in range(len(segments) - 1):
            if self._index not in (i, i + 1):
                x = int(segments[i].right())
                p.drawLine(x, inset, x, self.height() - inset)

        off, dim, rest = (inks.off, inks.dim, inks.ink) if inks else (THEME.text_muted, THEME.text_hint, THEME.text_secondary)
        icons = self._show_icons()
        for i, (r, (icon_name, label, *color)) in enumerate(zip(segments, self._choices)):
            current = i == self._index
            usable = live and self._enabled[i]
            font = self._font(current)
            p.setFont(font)
            show_label = i not in self._icon_only
            show_icon = bool(icon_name) and (icons or not show_label)
            # Centered on what is drawn, not on the icon's box or the label's advance: a narrow glyph
            # or a side bearing would put it off center.
            dpr = self.devicePixelRatioF()
            text_left, text_w = _label_ink(label, font, dpr) if show_label else (0.0, 0.0)
            ink = icon_ink(icon_name, self._ICON, dpr) if show_icon else QRectF()
            # Between what is drawn: what a glyph as wide as its box had, with the box's margin.
            gap = THEME.space_lg if (show_icon and show_label) else 0
            # Drawn in the segment's own padding, so an edit never moves the other segments.
            count_w = edit_count_width(self._edited[i]) if show_label else 0
            # On a whole device pixel, where Qt puts a pixmap anyway and where the label was measured.
            x = math.floor((r.center().x() - (ink.width() + gap + text_w + count_w) / 2) * dpr + 0.5) / dpr
            if show_icon:
                tint = color[0] if color else (THEME.text_primary if current else dim)
                p.setOpacity(1.0 if (current or not color or not usable) else 0.55)
                pix = qta.icon(small(icon_name), color=tint if usable else off).pixmap(QSize(self._ICON, self._ICON), dpr)
                p.drawPixmap(QPointF(x - ink.left(), int(r.center().y() - self._ICON / 2)), pix)
                p.setOpacity(1.0)
            if show_label:
                fg = off if not usable else (THEME.text_primary if current else rest)
                p.setPen(QColor(fg))
                text_x = x + ink.width() + gap
                advance = QFontMetricsF(font).horizontalAdvance(label)
                p.drawText(QRectF(text_x - text_left, r.top(), advance + 1, r.height()), Qt.AlignmentFlag.AlignVCenter, label)
            if self._edited[i]:
                if show_label:
                    count_x = text_x + text_w + THEME.space_xs / 2
                    top = r.center().y() - QFontMetrics(font).height() / 2
                else:
                    # Placed from the icon's box, so the counts of a row line up whatever the glyphs.
                    count_x = r.center().x() + self._ICON / 2 + THEME.space_xs
                    top = r.center().y() - self._ICON / 2 - THEME.space_xs
                paint_edit_count(p, count_x, top, self._edited[i], THEME.text_primary if usable else THEME.text_muted)


class CompactToggle(QPushButton):
    """An on/off icon in the look of the compact SegmentedChoice beside it: a track of one segment,
    with the chip while it is on."""

    def __init__(self, icon_name: str, tooltip: str, parent=None, icon_size: int = SegmentedChoice._ICON):
        super().__init__(parent)
        self._icon_name = icon_name
        self._icon_size = icon_size
        self.setCheckable(True)
        self.setFixedSize(ICON_BUTTON_WIDTH, COMPACT_BUTTON_HEIGHT)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)
        self.setToolTip(wrap_tooltip(tooltip))
        self.setAccessibleName(accessible_name_from_tooltip(tooltip))
        self.plain_tooltip = tooltip

    def paintEvent(self, e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        live, on = self.isEnabled(), self.isChecked()
        hover = live and self.underMouse()
        _paint_track(p, self.rect(), THEME.border_focus if self.hasFocus() else THEME.border_input, THEME.bg_card)
        if on or self.isDown():
            _paint_chip(p, QRectF(self.rect()), live, lit=hover or self.isDown())
        elif hover:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(THEME.surface_hover_faint))
            p.drawRoundedRect(QRectF(self.rect()), THEME.radius_lg, THEME.radius_lg)
        dpr, size = self.devicePixelRatioF(), self._icon_size
        color = THEME.text_muted if not live else THEME.text_primary if on else THEME.text_hint
        x = math.floor((self.width() / 2 - icon_ink(self._icon_name, size, dpr).center().x()) * dpr + 0.5) / dpr
        pix = qta.icon(_drawing(self._icon_name, size), color=color).pixmap(QSize(size, size), dpr)
        p.drawPixmap(QPointF(x, (self.height() - size) // 2), pix)
