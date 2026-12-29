"""The hover tooltip: one window, one look, for every control, list row and menu item.

Qt's own tooltip takes the style sheet of the widget under the pointer, picks its own wrap width
and opens over the control. A widget sets its text with setToolTip as usual. One whose parts have
their own tips also has `tip_at(pos)`, which returns (text, rect of the part) or None.
"""

import html
import os
import re
from dataclasses import dataclass
from math import ceil

from PyQt6 import sip
from PyQt6.QtCore import QEvent, QObject, QPoint, QPointF, QRect, QRectF, QSize, Qt, QTimer, QVariantAnimation
from PyQt6.QtGui import (
    QAbstractTextDocumentLayout,
    QColor,
    QFont,
    QFontMetricsF,
    QGuiApplication,
    QPainter,
    QPainterPath,
    QPalette,
    QPixmap,
    QRegion,
    QTextDocument,
    QTextOption,
)
from PyQt6.QtWidgets import QAbstractButton, QAbstractItemView, QApplication, QHeaderView, QLabel, QMenu, QWidget

from negpy.desktop.view.styles.fonts import ui_font_family
from negpy.desktop.view.styles.templates import sentence_start, set_line_height, with_alpha, wrap_tooltip
from negpy.desktop.view.styles.theme import THEME

# Longest line of text, about 50 characters. The keys come on top of it, so they never squeeze the text.
MAX_TEXT_WIDTH = 350
# Space between the box and its control, and between the box and the edge of the screen.
GAP = THEME.space_md
# How far below its hot spot an arrow pointer reaches.
_POINTER_HEIGHT = 20
# A taller widget (a photo, a chart, a list) gets the box at the pointer, not under its far edge.
_TALL = 48
_PAD_X, _PAD_Y = THEME.space_2xl, THEME.space_xl
_LINE_HEIGHT = 125
_KEY_FILL_ALPHA = 30
# Room around the box for its shadow, a faint one: the box's lighter surface sets it off already.
_SHADOW = 6
_SHADOW_DROP = 1
_FADE_MS = 120
# Bridges the gap between two controls, so the box moves over instead of blinking.
_LINGER_MS = 120
# A name ends at the first colon. A path, a sentence, a text of several "name: value" lines and a colon
# inside brackets have none.
_NAME = re.compile(
    r"(?!/)(?![^:：]*[(（][^)）:：]*[:：])((?:(?!\. )[^<:：。！？]){1,40})(?:: |：)\s*((?:(?!<br>[^<:：]{1,40}(?:: |：)).)+)", re.DOTALL
)


@dataclass(frozen=True)
class Tip:
    """The parts of a tooltip: `name` and `hint` are plain text, `body` is markup."""

    name: str = ""
    body: str = ""
    keys: tuple[str, ...] = ()
    hint: str = ""

    def __bool__(self) -> bool:
        return bool(self.name or self.body or self.keys)


def read_tip(text: str, shown_name: str = "", named: bool = True) -> Tip:
    """The parts of a widget's toolTip(), as `wrap_tooltip` and `tooltip_with_shortcut` build it. A name
    the control already shows (`shown_name`) is left out, so a tip that only repeats it is empty.
    `named` is off for the user's own words, such as a file name, which stay as written."""
    body = wrap_tooltip(text).removeprefix("<qt>").removesuffix("</qt>")
    keys = tuple(_plain(key) for key in re.findall(r"<td style=[^>]*>(.*?)</td>", body))
    body = re.sub(r"<table.*?</table>|<!--.*?-->", "", body, flags=re.DOTALL)
    hint = ""
    if found := re.search(r"<div[^>]*>(.*?)</div>$", body, re.DOTALL):
        body, hint = body[: found.start()], _plain(found.group(1))
    name = ""
    if named and (found := _NAME.fullmatch(body)):
        name, body = _plain(found.group(1)), sentence_start(found.group(2))
    shown_name = shown_name.strip()
    if shown_name and name == shown_name:
        name = ""
    if shown_name and _plain(body) == shown_name:
        body, hint = html.escape(hint), ""
    return Tip(name, body, keys, hint)


def _plain(markup: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", markup)).split())


def _shown_name(widget: QWidget) -> str:
    """The words the control shows in full; none for an icon-only tab or a cut label."""
    label = getattr(widget, "label", None)
    named = label if isinstance(label, QLabel) else widget
    if not isinstance(named, (QAbstractButton, QLabel)):
        return ""
    if isinstance(named, QLabel) and named.wordWrap():
        fits = named.heightForWidth(named.width()) <= named.height()
    else:
        fits = named.sizeHint().width() <= named.width()
    return named.text().replace("&&", "&") if fits else ""


def place(size: QSize, anchor: QRect, pointer: QPoint, bounds: QRect, beside: bool = False) -> QPoint:
    """The top left corner for a box of `size`: under its control, or above where there is no room, so
    the control stays in view. `beside` puts it at the side, for a row of an open menu."""
    if beside:
        x, y = anchor.right() + 1 + GAP, anchor.top()
        if x + size.width() > bounds.right() + 1:
            x = anchor.left() - GAP - size.width()
    else:
        tall = anchor.height() > _TALL
        middle = anchor.center().x() if anchor.width() <= size.width() else pointer.x()
        x = middle - size.width() // 2
        y = pointer.y() + _POINTER_HEIGHT if tall else anchor.bottom() + 1 + GAP
        if y + size.height() > bounds.bottom() + 1:
            y = (pointer.y() if tall else anchor.top()) - GAP - size.height()
    x = max(bounds.left(), min(x, bounds.right() + 1 - size.width()))
    y = max(bounds.top(), min(y, bounds.bottom() + 1 - size.height()))
    return QPoint(x, y)


def _font(weight: int = THEME.weight_regular) -> QFont:
    font = QFont(QApplication.font())
    font.setFamily(ui_font_family())
    font.setPixelSize(THEME.font_size_header)
    font.setWeight(QFont.Weight(weight))
    return font


def _document(markup: str, weight: int = THEME.weight_regular) -> QTextDocument:
    doc = QTextDocument()
    doc.setDocumentMargin(0)
    doc.setDefaultFont(_font(weight))
    option = QTextOption()
    option.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
    doc.setDefaultTextOption(option)
    doc.setHtml(markup)
    set_line_height(doc, _LINE_HEIGHT)
    return doc


def _fit(doc: QTextDocument, widest: float) -> None:
    """Wrap to `widest`, then pull the edge in as far as the number of lines allows, so no line
    is left with one word."""
    doc.setTextWidth(widest)
    height = doc.size().height()
    narrow, wide = 0, ceil(min(doc.idealWidth(), widest))
    while narrow < wide:
        middle = (narrow + wide) // 2
        doc.setTextWidth(middle)
        if doc.size().height() > height or doc.idealWidth() > middle:
            narrow = middle + 1
        else:
            wide = middle
    doc.setTextWidth(wide)


def _draw(tip: Tip, dpr: float) -> QPixmap:
    """The box and its shadow."""
    key_font = _font()
    metrics = QFontMetricsF(key_font)
    key_height = ceil(metrics.height()) + THEME.space_xs
    key_widths = [max(key_height, ceil(metrics.horizontalAdvance(key)) + 2 * THEME.space_md) for key in tip.keys]
    keys_width = sum(key_widths) + THEME.space_sm * max(0, len(key_widths) - 1)
    beside_keys = keys_width + 2 * THEME.space_xl if tip.keys else 0

    # The keys share the first line: the name's, or the text's where the tip has no name.
    rows: list[tuple[QTextDocument, str]] = []
    if tip.name:
        rows.append((_document(html.escape(tip.name), THEME.weight_semibold), THEME.text_primary))
    if tip.body:
        rows.append((_document(tip.body), THEME.text_secondary if tip.name else THEME.text_primary))
    if tip.hint:
        rows.append((_document(html.escape(tip.hint)), THEME.text_secondary))
    for doc, _color in rows:
        _fit(doc, MAX_TEXT_WIDTH)
    width = max([keys_width, *(ceil(doc.textWidth()) + (beside_keys if i == 0 else 0) for i, (doc, _) in enumerate(rows))])
    heights = [ceil(doc.size().height()) for doc, _ in rows]
    # A name belongs to its text; the reset hint stands apart from both.
    gaps = [THEME.space_sm if row == 1 and tip.name and tip.body else THEME.space_lg for row in range(1, len(rows))]
    # Qt puts a line's extra height under it, where it would deepen the lower margin.
    glyphs = ceil(metrics.height())
    last = rows[-1][0].lastBlock() if rows else None
    spare = 0
    if last is not None and last.layout().lineCount():
        spare = ceil(last.layout().lineAt(0).height() * last.blockFormat().lineHeight() / 100) - glyphs
    text_height = sum(heights) + sum(gaps) - spare

    box = QRectF(_SHADOW, _SHADOW, width + 2 * _PAD_X, text_height + 2 * _PAD_Y)
    pixmap = QPixmap(QSize(int(box.right()) + _SHADOW, int(box.bottom()) + _SHADOW) * dpr)
    pixmap.setDevicePixelRatio(dpr)
    pixmap.fill(Qt.GlobalColor.transparent)
    p = QPainter(pixmap)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(with_alpha(THEME.mark_shadow, 6))
    for spread in range(_SHADOW - _SHADOW_DROP, 0, -1):
        ring = box.adjusted(-spread, -spread, spread, spread).translated(0, _SHADOW_DROP)
        p.drawRoundedRect(ring, THEME.radius_xl + spread, THEME.radius_xl + spread)
    p.setBrush(QColor(THEME.bg_selected))
    p.drawRoundedRect(box, THEME.radius_xl, THEME.radius_xl)

    left, top = box.left() + _PAD_X, box.top() + _PAD_Y
    x = left + width - keys_width
    for key, key_width in zip(tip.keys, key_widths):
        cap = QRectF(x, top + (glyphs - key_height) / 2, key_width, key_height)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(with_alpha(THEME.text_primary, _KEY_FILL_ALPHA))
        p.drawRoundedRect(cap, THEME.radius_md, THEME.radius_md)
        p.setPen(QColor(THEME.text_primary))
        p.setFont(key_font)
        p.drawText(cap, Qt.AlignmentFlag.AlignCenter, key)
        x += key_width + THEME.space_sm
    for (doc, color), height, gap in zip(rows, heights, [*gaps, 0]):
        p.save()
        p.translate(QPointF(left, top))
        context = QAbstractTextDocumentLayout.PaintContext()
        context.palette.setColor(QPalette.ColorRole.Text, QColor(color))
        doc.documentLayout().draw(p, context)
        p.restore()
        top += height + gap
    p.end()
    return pixmap


def _blends() -> bool:
    """Whether a window's clear pixels show what is behind it. An X11 desktop may have no compositor and
    draw them black, and Qt cannot tell, so there the box goes without its shadow."""
    return QGuiApplication.platformName() != "xcb" or bool(os.environ.get("WAYLAND_DISPLAY"))


class _TipWindow(QWidget):
    """Shows one drawn tip. The pointer passes through it, so it never takes the hover it explains."""

    def __init__(self, window: QWidget) -> None:
        super().__init__(
            window,
            Qt.WindowType.ToolTip
            | Qt.WindowType.FramelessWindowHint  # Windows needs it for a translucent window
            | Qt.WindowType.NoDropShadowWindowHint
            | Qt.WindowType.WindowTransparentForInput,
        )
        self.setObjectName("tooltip")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self._face = QPixmap()
        self.opacity = 0.0
        self._fade = QVariantAnimation(self)
        self._fade.setDuration(_FADE_MS)
        self._fade.setStartValue(0.0)
        self._fade.setEndValue(1.0)
        self._fade.valueChanged.connect(self._on_fade)
        self._fade.finished.connect(self._on_faded)

    def present(self, face: QPixmap, box_at: QPoint) -> None:
        """Fades in from hidden; a box already in view changes and moves at once."""
        self._face = face
        self.setGeometry(QRect(box_at - QPoint(_SHADOW, _SHADOW), face.deviceIndependentSize().toSize()))
        if not _blends():
            shape = QPainterPath()
            shape.addRoundedRect(QRectF(self.rect().adjusted(_SHADOW, _SHADOW, -_SHADOW, -_SHADOW)), THEME.radius_xl, THEME.radius_xl)
            self.setMask(QRegion(shape.toFillPolygon().toPolygon()))
        self.update()
        self._fade.setDirection(QVariantAnimation.Direction.Forward)  # turns a running fade-out around
        if not self.isVisible():
            self._fade.stop()
            self.opacity = 0.0
            self.show()
            self._fade.start()

    def fade_out(self) -> None:
        self._fade.setDirection(QVariantAnimation.Direction.Backward)
        if self._fade.state() != QVariantAnimation.State.Running:
            self._fade.start()

    def _on_fade(self, opacity: float) -> None:
        self.opacity = opacity
        self.update()

    def _on_faded(self) -> None:
        if self._fade.direction() == QVariantAnimation.Direction.Backward:
            self.hide()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setOpacity(self.opacity)
        p.drawPixmap(0, 0, self._face)


class Tooltips(QObject):
    """Shows and hides the tooltip from the application's events; the app's event filter calls
    `handle`. Qt decides when the pointer has rested, and sends the ToolTip event."""

    _MODIFIERS = {Qt.Key.Key_Shift, Qt.Key.Key_Control, Qt.Key.Key_Alt, Qt.Key.Key_Meta}
    _DISMISS = {
        QEvent.Type.MouseButtonPress,
        QEvent.Type.MouseButtonDblClick,
        QEvent.Type.Wheel,
        QEvent.Type.WindowActivate,
        QEvent.Type.WindowDeactivate,
        QEvent.Type.ApplicationDeactivate,
        QEvent.Type.Close,
    }

    def __init__(self, parent: QObject) -> None:
        super().__init__(parent)
        self._window: _TipWindow | None = None
        self._owner: QWidget | None = None
        self._shown: tuple[Tip, QRect | None] = (Tip(), None)
        self._leave, self._expire = QTimer(self), QTimer(self)
        for timer in (self._leave, self._expire):
            timer.setSingleShot(True)
            timer.timeout.connect(self._fade_out)

    def handle(self, kind: QEvent.Type, obj, event) -> bool:
        """True for a ToolTip event this has answered. It takes no other event."""
        if kind == QEvent.Type.ToolTip and isinstance(obj, QWidget):
            found = _tip_at(obj, event.pos())
            if found is None:
                return False
            tip, part = found
            if tip:
                if obj is not self._owner or found != self._shown:
                    self._show(obj, tip, part, event.globalPos())
                self._leave.stop()
                # As long as Qt keeps its own: ten seconds, and longer for a long text.
                self._expire.start(10_000 + 40 * max(0, len(tip.name + tip.body) - 100))
            else:
                self.dismiss()
            return True
        if self._owner is not None:
            self._watch(kind, obj, event)
        return False

    def _watch(self, kind: QEvent.Type, obj, event) -> None:
        if sip.isdeleted(self._owner) or kind in self._DISMISS:
            self.dismiss()
        elif kind == QEvent.Type.KeyPress and event.key() not in self._MODIFIERS:
            self.dismiss()
        elif kind == QEvent.Type.Leave and obj is self._owner:
            self._leave.start(_LINGER_MS)
        elif kind == QEvent.Type.MouseMove and obj is self._owner:
            part = self._shown[1]
            if part is not None and not part.contains(event.position().toPoint()):
                self._leave.start(_LINGER_MS)
        elif kind == QEvent.Type.Hide and obj is self._owner:  # Qt tells each child of a hidden page
            self.dismiss()

    def _show(self, owner: QWidget, tip: Tip, part: QRect | None, pointer: QPoint) -> None:
        window = owner.window()
        if self._window is None or sip.isdeleted(self._window) or self._window.parentWidget() is not window:
            self.dismiss()
            if self._window is not None and not sip.isdeleted(self._window):
                self._window.deleteLater()
            self._window = _TipWindow(window)
        self._owner, self._shown = owner, (tip, part)
        screen = QGuiApplication.screenAt(pointer) or owner.screen()
        face = _draw(tip, screen.devicePixelRatio())
        anchor = (part or owner.rect()) & owner.visibleRegion().boundingRect()
        anchor = QRect(owner.mapToGlobal(anchor.topLeft()), anchor.size())
        size = face.deviceIndependentSize().toSize() - QSize(2 * _SHADOW, 2 * _SHADOW)
        in_menu = window.windowType() == Qt.WindowType.Popup and part is not None
        edge = THEME.space_sm
        bounds = screen.availableGeometry().adjusted(edge, edge, -edge, -edge)
        self._window.present(face, place(size, anchor, pointer, bounds, beside=in_menu))

    def _fade_out(self) -> None:
        self._owner = None
        if self._window is not None and not sip.isdeleted(self._window):
            self._window.fade_out()

    def dismiss(self) -> None:
        """Hide at once."""
        self._leave.stop()
        self._expire.stop()
        self._owner = None
        if self._window is not None and not sip.isdeleted(self._window):
            self._window.hide()


def _tip_at(widget: QWidget, pos: QPoint) -> tuple[Tip, QRect | None] | None:
    """The tip for `pos` in `widget`, and the part of the widget it is about; None when it has none."""
    # A widget sets this where its tip can hold the user's own words.
    named = not getattr(widget, "tip_as_written", False)
    if (own := getattr(widget, "tip_at", None)) is not None and (found := own(pos)) is not None:
        text, part = found
        return read_tip(text, named=named), part
    if isinstance(widget, QMenu):
        action = widget.actionAt(pos) if widget.toolTipsVisible() else None
        # Without a tip of its own an action answers with its label.
        if action is None or _bare(action.toolTip()) == _bare(action.text()):
            return None
        return read_tip(action.toolTip()), widget.actionGeometry(action)
    view = widget.parentWidget()
    # A header is a view too, but keeps its tips to itself.
    if isinstance(view, QAbstractItemView) and not isinstance(view, QHeaderView) and widget is view.viewport():
        index = view.indexAt(pos)
        text = index.data(Qt.ItemDataRole.ToolTipRole) if index.isValid() else None
        return (read_tip(str(text), named=False), view.visualRect(index)) if text else None
    return (read_tip(widget.toolTip(), _shown_name(widget), named), None) if widget.toolTip() else None


def _bare(label: str) -> str:
    return re.sub(r"[&…]|\.{3}", "", label).strip()
