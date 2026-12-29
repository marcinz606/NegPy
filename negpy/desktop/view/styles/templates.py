from negpy.kernel.system.i18n import mark, tr
from collections.abc import Callable, Iterable
import dataclasses
import html
import math
import re

import qtawesome as qta
from PyQt6.QtCore import QEvent, QObject, QPoint, QPointF, QRect, QSize, Qt
from PyQt6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QFontMetricsF,
    QIcon,
    QIconEngine,
    QImage,
    QLinearGradient,
    QPainter,
    QPalette,
    QPixmap,
    QTextBlockFormat,
    QTextCursor,
    QTextDocument,
    QTextLayout,
)
from PyQt6.QtWidgets import (
    QAbstractButton,
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialogButtonBox,
    QHBoxLayout,
    QKeySequenceEdit,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QStackedLayout,
    QStyle,
    QStyleOptionButton,
    QStylePainter,
    QTextEdit,
    QWidget,
)

from negpy.desktop.view.styles.fonts import complete_mac_font, ui_font_family
from negpy.desktop.view.styles.theme import THEME

_CHOICE_LABELS = {
    "Other": mark("Other"),
    "ColorNegative": mark("Color Negative"),
    "ColorSlide": mark("Color Slide"),
    "B&W Negative": mark("B&W Negative"),
    "B&W Slide": mark("B&W Slide"),
    "Normal": mark("Normal"),
    "Push +1": mark("Push +1"),
    "Push +2": mark("Push +2"),
    "Push +3": mark("Push +3"),
    "Pull -1": mark("Pull -1"),
    "Pull -2": mark("Pull -2"),
    "Pull -3": mark("Pull -3"),
    "Original": mark("Original"),
    "Same as Source": mark("Same as Source"),
    "Free": mark("Free"),
    "Greyscale": mark("Grayscale"),
}


def choice_label(value: str) -> str:
    """Translate static enum labels; exclude file names and user gear names."""
    return tr(_CHOICE_LABELS.get(value, value))


def add_choice_items(combo: QComboBox, values: Iterable[str]) -> None:
    """Show translated labels and store the original enum values in itemData."""
    for value in values:
        combo.addItem(choice_label(value), value)


def select_choice(combo: QComboBox, value: str) -> None:
    """Normalize StrEnum values to strings for Qt's QVariant lookup."""
    combo.setCurrentIndex(max(0, combo.findData(str(value))))


# One width for every icon-only button, so mixed rows keep a common right edge.
ICON_BUTTON_WIDTH = 36
# Label column beside a combo or entry, wide enough for the longest field name in a form.
FIELD_LABEL_WIDTH = 90
# The Scan buttons: the one control that moves a transport and writes files, so taller than a row button.
SCAN_BUTTON_HEIGHT = 40
# Section-header buttons: the ⓘ/reset/scope row, and the header height that fits them
# with the row's own vertical padding.
HEADER_BUTTON_SIZE = 24
HEADER_ICON_SIZE = 13
HEADER_HEIGHT = 40
# The controls panel's side margin, and the padding inside a card.
CARD_RAIL = THEME.space_xl
# A labeled button on a sub-header's row, and the tools over the Analysis chart: no taller than the line they sit on.
COMPACT_BUTTON_HEIGHT = 26
# The section toolbars (Film Strip, Library): one height and one icon size, so the two
# rows read as one control set.
TOOLBAR_BUTTON_HEIGHT = 28
TOOLBAR_ICON_SIZE = 16
# The canvas bar above the picture, the app's main toolbar: larger than a section toolbar.
# Every box on the bar is this tall: a track, a field, a segmented control.
BAR_BUTTON_HEIGHT = 36
# A track's edge sits this far outside the buttons it groups, as a segmented chip sits inside its track.
BAR_TRACK_PAD = THEME.space_xs + 0.5
BAR_TRACK_BUTTON_HEIGHT = BAR_BUTTON_HEIGHT - int(2 * BAR_TRACK_PAD)
# The canvas bar, one row high.
TOP_ROW_HEIGHT = BAR_BUTTON_HEIGHT + 2 * THEME.space_md
# The info line below the picture: a line of text with room above it for the job bar.
INFO_LINE_HEIGHT = 28
BAR_ICON_SIZE = 18

_default_btn_height: int | None = None


def themed_palette(palette: QPalette) -> QPalette:
    """The roles QSS cannot reach: Fusion fills selected text, an item view's focus frame and
    every rich-text link with its own blue, and dims placeholder text below 4.5:1 on dark inputs."""
    palette = QPalette(palette)
    palette.setColor(QPalette.ColorRole.Highlight, QColor(THEME.bg_checked_hover))
    palette.setColor(QPalette.ColorRole.PlaceholderText, QColor(THEME.text_hint))
    for role in (QPalette.ColorRole.HighlightedText, QPalette.ColorRole.Link, QPalette.ColorRole.LinkVisited):
        palette.setColor(role, QColor(THEME.text_primary))
    return palette


def load_stylesheet() -> str:
    """modern_dark.qss with @theme tokens and icon placeholders resolved."""
    from negpy.kernel.system.paths import get_resource_path

    qss_path = get_resource_path("negpy/desktop/view/styles/modern_dark.qss")
    with open(qss_path, "r", encoding="utf-8") as f:
        qss = f.read()
    # Longest token name first so a shorter one can't clobber its prefix. Ints substitute
    # bare, so a size token is written with its unit attached: `font-size: @font_size_basepx`.
    for f_ in sorted(dataclasses.fields(THEME), key=lambda f_: -len(f_.name)):
        value = getattr(THEME, f_.name)
        if isinstance(value, (str, int)):
            qss = qss.replace(f"@{f_.name}", str(value))
    # QSS url() cannot resolve relative paths reliably across dev and frozen runs, so bake in
    # the absolute icon path, with forward slashes for Qt.
    qss = qss.replace("__CHEVRON_DOWN_ICON__", get_resource_path("media/icons/chevron_down.svg").replace("\\", "/"))
    return qss.replace("__UI_FONT__", ui_font_family())


def apply_theme(app: QApplication) -> None:
    """The style sheet, font and palette of the whole app, in the order they need."""
    app.setStyleSheet(load_stylesheet())
    complete_mac_font(app)
    app.setPalette(themed_palette(app.palette()))


def default_button_height() -> int:
    """Height a default-styled button renders at under the live app font/QSS —
    measured from a reference button, not hardcoded (a wrong constant makes
    mixed button rows stair-step)."""
    global _default_btn_height
    if _default_btn_height is None:
        ref = QPushButton(tr(" Ref"))
        ref.setIcon(qta.icon("fa5s.circle"))
        _default_btn_height = ref.sizeHint().height()
    return _default_btn_height


def pin_dialog_default(default: QPushButton | None, *others: QPushButton, scope: QWidget | None = None) -> None:
    """Give a hand-rolled dialog footer one Enter target and one filled button.

    Qt hands "default" to whichever autoDefault button was clicked last, so pressing Enter
    repeats that button instead of the dialog's action until another is clicked (issue #997).
    Every button that is not the default has to opt out. Pass default=None where the footer
    swaps its default at runtime and only the opt-out is wanted. A dialog whose body holds
    buttons too (section headers, row actions) passes scope=self once everything is built, so
    the opt-out reaches all of them, not only the footer.
    """
    if default is not None:
        default.setDefault(True)
        default.setAutoDefault(True)
        default.setProperty("primary", True)
    if scope is not None:
        others = tuple(b for b in scope.findChildren(QPushButton) if b is not default)
    for btn in others:
        btn.setAutoDefault(False)


def pin_button_box(box: QDialogButtonBox) -> None:
    """QDialogButtonBox twin of pin_dialog_default: the accept button is the one filled Enter target."""
    accept = None
    for btn in box.buttons():
        if box.buttonRole(btn) == QDialogButtonBox.ButtonRole.AcceptRole:
            accept = btn
            break
    pin_dialog_default(accept, *(b for b in box.buttons() if b is not accept))


def _button_icon(icon_name: str, checkable: bool, on_accent: bool = False):
    color = THEME.text_on_accent if on_accent else THEME.text_primary
    if checkable:
        return qta.icon(icon_name, color=THEME.text_hint, color_on=THEME.text_primary, color_disabled=THEME.text_muted)
    return qta.icon(icon_name, color=color, color_disabled=THEME.text_muted)


def with_alpha(color: str, alpha: int) -> QColor:
    c = QColor(color)
    c.setAlpha(alpha)
    return c


def _luminance(color: QColor) -> float:
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in (color.redF(), color.greenF(), color.blueF()))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: str, b: str) -> float:
    """WCAG contrast ratio of two colors, 1 to 21."""
    low, high = sorted((_luminance(QColor(a)), _luminance(QColor(b))))
    return (high + 0.05) / (low + 0.05)


def mix(a: str, b: str, t: float) -> str:
    """The opaque color *t* of the way from *a* to *b*."""
    return QColor(*(round(x + (y - x) * t) for x, y in zip(QColor(a).getRgb()[:3], QColor(b).getRgb()[:3]))).name()


def ink_on(color: str, ground: str) -> str:
    """color for text on the canvas background: moved toward white or black until it reads at 4.5:1."""
    if contrast(color, ground) >= 4.5:
        return color
    end = max((THEME.mark_photo, THEME.mark_shadow), key=lambda c: contrast(c, ground))
    for step in range(1, 20):
        mixed = mix(color, end, step / 20)
        if contrast(mixed, ground) >= 4.5:
            return mixed
    return end


@dataclasses.dataclass(frozen=True)
class BarInks:
    """The canvas bar's colors on one canvas background: a track is a shade of it, and what lies
    in a track is light or dark to read there."""

    track: str
    ink: str
    dim: str  # an icon that is off, and secondary text
    off: str  # disabled
    line: str
    hover: str


def bar_inks(ground: str) -> BarInks:
    light_ink = contrast(THEME.mark_photo, ground) > contrast(THEME.mark_shadow, ground)
    if contrast(THEME.mark_photo, ground) > 15:  # too near black to darken
        track = mix(ground, THEME.mark_photo, 0.12)
    else:
        track = mix(ground, THEME.mark_shadow, 0.18 if light_ink else 0.09)
    ink = THEME.text_primary if light_ink else THEME.text_on_light
    return BarInks(
        track=track,
        ink=ink,
        dim=ink_on(THEME.text_hint, track),
        off=mix(track, ink, 0.42),
        line=mix(track, ink, 0.22),
        hover=mix(track, ink, 0.14),
    )


class _BarIconEngine(QIconEngine):
    """Another icon's shape in the canvas bar's colors as they are when it paints, so a new canvas
    background needs no new icons. On a warm chip it is `text_primary`, as every lit icon."""

    def __init__(self, button: QAbstractButton, source: QIcon, inks: Callable[[], BarInks]):
        super().__init__()
        self._button, self._source, self._inks = button, source, inks

    def _color(self, mode: QIcon.Mode, state: QIcon.State) -> QColor:
        inks = self._inks()
        if mode == QIcon.Mode.Disabled:
            return QColor(inks.off)
        if state == QIcon.State.On or self._button.property("filtering"):
            return QColor(THEME.text_primary)
        return QColor(inks.dim if self._button.isCheckable() else inks.ink)

    def paint(self, painter: QPainter | None, rect: QRect, mode: QIcon.Mode, state: QIcon.State) -> None:
        if painter is None or rect.isEmpty():
            return
        device = painter.device()
        dpr = device.devicePixelRatioF() if device is not None else 1.0
        local = QRect(QPoint(0, 0), rect.size())
        image = QImage(rect.size() * dpr, QImage.Format.Format_ARGB32_Premultiplied)
        image.setDevicePixelRatio(dpr)
        image.fill(Qt.GlobalColor.transparent)
        layer = QPainter(image)
        self._source.paint(layer, local, Qt.AlignmentFlag.AlignCenter, mode, state)
        layer.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
        layer.fillRect(local, self._color(mode, state))
        layer.end()
        painter.drawImage(rect, image)

    def pixmap(self, size: QSize, mode: QIcon.Mode, state: QIcon.State) -> QPixmap:
        pixmap = QPixmap(size)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        self.paint(painter, QRect(QPoint(0, 0), size), mode, state)
        painter.end()
        return pixmap

    def clone(self) -> QIconEngine:
        return _BarIconEngine(self._button, self._source, self._inks)


def bar_icon(button: QAbstractButton, source: QIcon, inks: Callable[[], BarInks]) -> QIcon:
    """*source* for a *button* of the canvas bar, in the colors *inks* returns when it paints."""
    return QIcon(_BarIconEngine(button, source, inks))


def icon_text(label: str) -> str:
    """A label that sits beside an icon. QPushButton draws the two with no gap between them."""
    return " " + label.lstrip() if label else label


class _LabeledButton(QPushButton):
    """Icon + label button that shows only its icon while its row is too narrow for the label.
    The text stays set, so the size hint keeps asking for the full label."""

    def __init__(self, text: str):
        super().__init__(text)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, self.sizePolicy().verticalPolicy())

    def _compact(self) -> bool:
        return bool(self.text()) and not self.icon().isNull() and self.width() < self.sizeHint().width()

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        hint = super().minimumSizeHint()
        if not self.text() or self.icon().isNull():
            return hint
        return QSize(ICON_BUTTON_WIDTH, hint.height())

    def paintEvent(self, event) -> None:  # noqa: N802
        if not self._compact():
            super().paintEvent(event)
            return
        opt = QStyleOptionButton()
        self.initStyleOption(opt)
        opt.text = ""
        QStylePainter(self).drawControl(QStyle.ControlElement.CE_PushButton, opt)


def tool_toggle(icon_name: str, label: str, tooltip: str, align_left: bool = False) -> QPushButton:
    """Checkable tool button; empty label keeps it icon-only, empty icon_name keeps it text-only.
    align_left lines the label up with toggles stacked above or below it; centered by default."""
    btn = _LabeledButton(icon_text(label) if icon_name else label)
    btn.setCheckable(True)
    if icon_name:
        btn.setIcon(_button_icon(icon_name, checkable=True))
    btn.setStyleSheet(tool_toggle_qss(icon_only=not label, align_left=align_left))
    btn.setFixedHeight(default_button_height())
    btn.setToolTip(wrap_tooltip(tooltip))
    if not label and tooltip:
        btn.setAccessibleName(accessible_name_from_tooltip(tooltip))
    btn.plain_tooltip = tooltip
    return btn


class _PinRight(QObject):
    """Holds an overlay child centered on its parent's right edge."""

    def __init__(self, child: QWidget, margin: int) -> None:
        super().__init__(child)
        self._margin = margin
        child.parentWidget().installEventFilter(self)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if event.type() == QEvent.Type.Resize:
            child = self.parent()
            child.move(obj.width() - child.width() - self._margin, (obj.height() - child.height()) // 2)
        return False


def clearable_tool_toggle(icon_name: str, label: str, tooltip: str, clear_tooltip: str) -> QPushButton:
    """tool_toggle for a tool that leaves a saved result. btn.clear_btn, an inline × at its right
    edge, clears that result; show it while the result exists."""
    btn = tool_toggle(icon_name, label, tooltip)
    inset = THEME.space_sm
    # Both sides, so the label stays centered and never runs under the ×.
    btn.setStyleSheet(f"QPushButton {{padding-left: {HEADER_BUTTON_SIZE + inset}px; padding-right: {HEADER_BUTTON_SIZE + inset}px;}}")
    btn.clear_btn = header_button(qta.icon("fa5s.times", color=THEME.text_primary), clear_tooltip)
    btn.clear_btn.setParent(btn)
    btn.clear_btn.hide()
    _PinRight(btn.clear_btn, inset)
    return btn


def labeled_toggle(icon_name: str, label: str, checked: bool, tooltip: str) -> QPushButton:
    """Labeled checkable button (icon + text), the Pick WB / Linear RAW look."""
    btn = _LabeledButton(icon_text(label) if icon_name else label)
    btn.setCheckable(True)
    btn.setChecked(checked)
    if icon_name:
        btn.setIcon(_button_icon(icon_name, checkable=True))
    btn.setStyleSheet(labeled_toggle_qss())
    btn.setFixedHeight(default_button_height())
    btn.setToolTip(wrap_tooltip(tooltip))
    btn.plain_tooltip = tooltip
    return btn


def set_toggle_suggested(btn: QPushButton, icon_name: str, suggested: bool) -> None:
    """Paints an off toggle's icon `warn_amber` while the panel suggests turning it on; on, it is
    `text_primary` as usual."""
    color = THEME.warn_amber if suggested else THEME.text_hint
    btn.setIcon(qta.icon(icon_name, color=color, color_on=THEME.text_primary, color_disabled=THEME.text_muted))
    btn.setProperty("suggested", suggested)


def box_toggle(label: str, checked: bool = False, tooltip: str = "") -> QCheckBox:
    """A labeled toggle for QMessageBox.setCheckBox, which takes only a QCheckBox; the QSS draws
    it as a toggle (QCheckBox#box_toggle). Everywhere else a toggle is labeled_toggle."""
    box = QCheckBox(label)
    box.setObjectName("box_toggle")
    box.setChecked(checked)
    box.setFixedHeight(default_button_height())
    if tooltip:
        box.setToolTip(wrap_tooltip(tooltip))
    return box


def labeled_action(icon_name: str, label: str, tooltip: str, primary: bool = False) -> QPushButton:
    """One-shot action with an optional icon and a label; the non-checkable twin of labeled_toggle.
    primary=True gives it the one filled look (the panel's call to action)."""
    btn = _LabeledButton(icon_text(label) if icon_name else label)
    if icon_name:
        btn.setIcon(_button_icon(icon_name, checkable=False, on_accent=primary))
    if primary:
        btn.setProperty("primary", True)
    btn.setStyleSheet(labeled_toggle_qss())
    btn.setFixedHeight(default_button_height())
    btn.setToolTip(wrap_tooltip(tooltip))
    btn.plain_tooltip = tooltip
    return btn


def name_labeled_button(btn: QPushButton, text: str, sheet: str, named: bool) -> None:
    """A labeled button with its text and look, or with its icon alone where the bar has no room."""
    btn.setText(text if named else "")
    btn.setStyleSheet(sheet if named else tool_toggle_qss(icon_only=True))
    # A narrow bar lays out at minimum widths, which would cut a name down to the icon.
    btn.setMinimumWidth(btn.sizeHint().width())


def icon_button(icon_name: str, tooltip: str, width: int | None = ICON_BUTTON_WIDTH) -> QPushButton:
    """Icon-only button, sized to sit flush beside toggles and text buttons.

    width=None leaves it stretchable, for rows that size their buttons by layout stretch.
    Module-level so the panels that are not BaseSidebar subclasses share the one look.
    """
    btn = QPushButton()
    btn.setIcon(qta.icon(icon_name, color=THEME.text_primary, color_disabled=THEME.text_muted))
    btn.setStyleSheet("QPushButton {padding: 6px;}")
    if width is not None:
        btn.setFixedWidth(width)
    btn.setFixedHeight(default_button_height())
    btn.setToolTip(wrap_tooltip(tooltip))
    if tooltip:
        btn.setAccessibleName(accessible_name_from_tooltip(tooltip))
    btn.plain_tooltip = tooltip
    return btn


@dataclasses.dataclass(frozen=True)
class Sweep:
    """A gradient icon's fill: theme-token stops, evenly spaced, running at `angle` degrees
    (0 is left to right, 90 top to bottom)."""

    colors: tuple[str, ...]
    angle: float = 0.0


# Each sweep shows what its tool changes or paints.
# Red to green to blue, for a tool that works on the whole image at once (Pick Better).
RGB_SWEEP = Sweep((THEME.channel_red_text, THEME.channel_green_text, THEME.channel_blue_text))


def channel_markup(parts: Iterable[str]) -> str:
    """Rich text for an R · G · B readout, each part in its channel's text color."""
    colors = (THEME.channel_red_text, THEME.channel_green_text, THEME.channel_blue_text)
    return " · ".join(f'<span style="color:{color}">{part}</span>' for color, part in zip(colors, parts))


# The two filters a ring-around varies.
RING_AROUND_SWEEP = Sweep((THEME.filter_magenta, THEME.filter_yellow))
# Light to dark on the diagonal: a test strip's density runs across it and its grade down it.
TEST_STRIP_SWEEP = Sweep((THEME.canvas_bg_white, THEME.mode_bw), angle=45)
# Paper white to a warm print, across the bands: a paper test strip prints one stock per band.
PAPER_STRIP_SWEEP = Sweep((THEME.canvas_bg_white, THEME.mode_c41))


def clipping_sweep(pair: tuple[str, str]) -> Sweep:
    """The Clipping Overlay's own two colors, a Color vision pair: clipped highlights, then clipped shadows."""
    shadow, highlight = pair
    return Sweep((highlight, shadow))


class _GradientIconEngine(QIconEngine):
    """Paints a qtawesome glyph, then fills its shape with a sweep. A disabled or checked glyph
    stays flat, gray or `text_primary`, so it reads like every other toggle in that state."""

    def __init__(self, icon_name: str, sweep: Sweep):
        super().__init__()
        self._icon_name, self._sweep = icon_name, sweep
        self._glyph = qta.icon(icon_name, color=THEME.text_primary, color_on=THEME.text_primary, color_disabled=THEME.text_muted)

    def paint(self, painter: QPainter | None, rect: QRect, mode: QIcon.Mode, state: QIcon.State) -> None:
        if painter is None or rect.isEmpty():
            return
        device = painter.device()
        dpr = device.devicePixelRatioF() if device is not None else 1.0
        local = QRect(QPoint(0, 0), rect.size())
        image = QImage(rect.size() * dpr, QImage.Format.Format_ARGB32_Premultiplied)
        image.setDevicePixelRatio(dpr)
        image.fill(Qt.GlobalColor.transparent)
        layer = QPainter(image)
        self._glyph.paint(layer, local, Qt.AlignmentFlag.AlignCenter, mode, state)
        if mode != QIcon.Mode.Disabled and state != QIcon.State.On:
            # The gradient line spans the box's projection on the sweep direction, so the
            # first and last stops touch its corners at any angle.
            dx, dy = math.cos(math.radians(self._sweep.angle)), math.sin(math.radians(self._sweep.angle))
            cx, cy = rect.width() / 2, rect.height() / 2
            half = abs(dx) * cx + abs(dy) * cy
            gradient = QLinearGradient(cx - dx * half, cy - dy * half, cx + dx * half, cy + dy * half)
            colors = self._sweep.colors
            for i, color in enumerate(colors):
                gradient.setColorAt(i / max(len(colors) - 1, 1), QColor(color))
            layer.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
            layer.fillRect(local, gradient)
        layer.end()
        painter.drawImage(rect, image)

    def pixmap(self, size: QSize, mode: QIcon.Mode, state: QIcon.State) -> QPixmap:
        pixmap = QPixmap(size)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        self.paint(painter, QRect(QPoint(0, 0), size), mode, state)
        painter.end()
        return pixmap

    def clone(self) -> QIconEngine:
        return _GradientIconEngine(self._icon_name, self._sweep)


def gradient_icon(icon_name: str, sweep: Sweep = RGB_SWEEP) -> QIcon:
    """A qtawesome glyph filled with `sweep`, for an icon that has to stand out from the flat
    gray ones beside it."""
    return QIcon(_GradientIconEngine(icon_name, sweep))


def header_button(icon: QIcon, tooltip: str) -> QPushButton:
    """A section header's small flat icon button (reset, scope pair, header toggles), also for a
    help or row icon that sits in a line of text."""
    btn = QPushButton()
    btn.setIcon(icon)
    btn.setFixedSize(HEADER_BUTTON_SIZE, HEADER_BUTTON_SIZE)
    btn.setIconSize(QSize(HEADER_ICON_SIZE, HEADER_ICON_SIZE))
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    # A click must not leave the focus ring on the icon.
    btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
    btn.setObjectName("collapsible_reset_btn")
    if tooltip:
        btn.setToolTip(wrap_tooltip(tooltip))
        btn.setAccessibleName(accessible_name_from_tooltip(tooltip))
    return btn


def accessible_name_from_tooltip(tip: str) -> str:
    """First clause of a tooltip, stripped of <qt> and shortcut-chip markup, for screen readers."""
    head = tip.split("<table", 1)[0]
    head = re.sub(r"<!--.*?-->", " ", head, flags=re.DOTALL)
    plain = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", head)).split())
    return re.split(r": | — ", plain, maxsplit=1)[0]


class _LitOnHover(QObject):
    """Lights a button's icon while the pointer is on it."""

    def __init__(self, btn: QPushButton, rest: QIcon, lit: QIcon) -> None:
        super().__init__(btn)
        self._icons = {QEvent.Type.Enter: lit, QEvent.Type.Leave: rest}
        btn.installEventFilter(self)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if (icon := self._icons.get(event.type())) is not None:
            obj.setIcon(icon)
        return False


def guide_button(tooltip: str) -> QPushButton:
    """The ⓘ that opens a guide: a header button that lights up under the pointer."""
    rest, lit = (
        qta.icon("fa5s.info-circle", color=color, color_disabled=THEME.text_muted) for color in (THEME.text_hint, THEME.text_primary)
    )
    btn = header_button(rest, tooltip)
    _LitOnHover(btn, rest, lit)
    return btn


_PLAIN_WORD = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*(?=[\s,;(]|\.(?:\s|$))")


def sentence_start(text: str) -> str:
    """Capitalizes what followed a "name: ", now a sentence of its own. A path, a file name or a number
    stays as written."""
    word = _PLAIN_WORD.match(text)
    return text[0].upper() + text[1:] if word and word.group().islower() else text


def set_line_height(doc: QTextDocument, percent: int) -> None:
    """Space the lines of `doc` to `percent` of the height of its letters. Qt's own percentage counts the
    space a font already leaves between lines, which is a lot in Japanese and none in English."""
    sample = QTextLayout(doc.toPlainText().strip().partition("\n")[0], doc.defaultFont())
    sample.beginLayout()
    line = sample.createLine()
    sample.endLayout()
    own_space = 1 + line.leading() / line.height()
    spacing = QTextBlockFormat()
    spacing.setLineHeight(max(100, percent / own_space), QTextBlockFormat.LineHeightTypes.ProportionalHeight.value)
    cursor = QTextCursor(doc)
    cursor.select(QTextCursor.SelectionType.Document)
    cursor.mergeBlockFormat(spacing)


def wrap_tooltip(text: str, footer: str = "") -> str:
    """Plain-text tooltips never word-wrap in Qt; rich text does. Wrap in <qt> so
    long tooltips break into lines instead of spanning the screen. Text that
    already carries markup (e.g. tooltip_with_shortcut's chips) must pass through
    unescaped or its tags render as literal text.

    `footer` is trusted markup appended inside the <qt> document, so callers adding
    a boilerplate line don't have to re-implement the escape/passthrough rule."""
    if not text.startswith("<qt>"):
        body = text if ("<" in text and ">" in text) else html.escape(text).replace("\n", "<br>")
        text = tr("<qt>{body}</qt>", body=body)
    if footer:
        text = text.removesuffix("</qt>") + footer + "</qt>"
    return text


# A warning or an error leads with an icon, so it never rests on its hue alone.
_HINT_ICONS = {"warning": ("mdi6.alert-outline", "warn_amber"), "error": ("mdi6.alert-circle-outline", "error_text")}


class _HintLabel(QLabel):
    """hint_label's label: a warning or an error paints its icon in a left margin it keeps for it."""

    def __init__(self, text: str) -> None:
        super().__init__(text)
        self._icon: QIcon | None = None

    def sync_icon(self) -> None:
        self.ensurePolished()
        spec = _HINT_ICONS.get(self.property("hint"))
        self._icon = qta.icon(spec[0], color=getattr(THEME, spec[1]), color_disabled=THEME.text_muted) if spec else None
        self.setContentsMargins(self.fontMetrics().ascent() + THEME.space_sm if spec else 0, 0, 0, 0)
        self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if self._icon is None or not self.text():
            return
        fm, size = self.fontMetrics(), self.fontMetrics().ascent()
        flags = int(self.alignment().value) | (int(Qt.TextFlag.TextWordWrap.value) if self.wordWrap() else 0)
        block = fm.boundingRect(self.contentsRect(), flags, self.text())
        rect = QRect(block.left() - THEME.space_sm - size, block.top() + (fm.height() - size) // 2, size, size)
        mode = QIcon.Mode.Normal if self.isEnabled() else QIcon.Mode.Disabled
        p = QPainter(self)
        self._icon.paint(p, rect, Qt.AlignmentFlag.AlignCenter, mode)


def hint_label(text: str = "", kind: str = "muted") -> QLabel:
    """Small informational label under a control. kind: "muted" | "warning" | "success" |
    "error" — styled by the QLabel[hint=...] rules in modern_dark.qss. Change
    kind at runtime with set_hint_kind (a plain setProperty won't repolish)."""
    lbl = _HintLabel(text)
    lbl.setWordWrap(True)
    lbl.setProperty("hint", kind)
    lbl.sync_icon()
    return lbl


def set_hint_kind(lbl: QLabel, kind: str) -> None:
    lbl.setProperty("hint", kind)
    style = lbl.style()
    style.unpolish(lbl)
    style.polish(lbl)
    if isinstance(lbl, _HintLabel):
        lbl.sync_icon()


def caption_label(text: str) -> QLabel:
    """A white, bold caption that sits directly above an image (the A/Skip/B frames in Pick Better)."""
    lbl = QLabel(text)
    lbl.setStyleSheet(
        f"color: {THEME.text_on_accent}; font-size: {THEME.font_size_small}px; font-weight: {THEME.weight_bold}; border: none;"
    )
    return lbl


def pane_header_qss() -> str:
    """Bold mini-header for dialog panes (preset list / gear library columns)."""
    return f"color: {THEME.text_hint}; font-size: {THEME.font_size_small}px; font-weight: bold; letter-spacing: 1px;"


def dialog_pane_qss() -> str:
    """Left column pane in two-pane dialogs: panel fill + right divider. Scoped to the pane, so the
    pane takes the objectName "dialog_pane" and its controls keep their own look."""
    return f"QWidget#dialog_pane {{background: {THEME.bg_panel}; border-right: 1px solid {THEME.border_primary};}}"


def labeled_toggle_qss() -> str:
    """Segmented/selector toggle. Vertical padding matches default_button_height()'s reference, or descenders clip."""
    return f"font-size: {THEME.font_size_base}px; padding: 6px 8px;"


def paint_edit_count(p: QPainter, x: float, top: float, count: int, color: str = THEME.text_primary) -> None:
    """The number of edits behind a tab or an icon, raised at its right."""
    font = edit_count_font()
    p.setFont(font)
    p.setPen(QColor(color))
    p.drawText(QPointF(x, top + QFontMetrics(font).capHeight()), edit_count_text(count))


def edit_count_text(count: int) -> str:
    return str(count) if count < 100 else "99+"


def edit_count_width(count: int) -> int:
    """What a count adds to the name before it."""
    return THEME.space_xs + math.ceil(QFontMetricsF(edit_count_font()).horizontalAdvance(edit_count_text(count))) if count else 0


def edit_count_font() -> QFont:
    font = QFont(ui_font_family())
    font.setPixelSize(THEME.font_size_micro)
    font.setWeight(QFont.Weight(THEME.weight_semibold))
    return font


class CornerDot(QLabel):
    """Dot pinned to a widget's top-right corner."""

    _MARGIN = 4

    def __init__(self, parent: QWidget, color: str) -> None:
        super().__init__(parent)
        self.setFixedSize(8, 8)
        self.setStyleSheet(f"background-color: {color}; border-radius: 4px;")
        self.hide()
        parent.installEventFilter(self)

    def set_active(self, active: bool) -> None:
        self.setVisible(active)
        self._reposition()

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if obj is self.parent() and event.type() == QEvent.Type.Resize:
            self._reposition()
        return False

    def _reposition(self) -> None:
        parent = self.parent()
        self.move(parent.width() - self.width() - self._MARGIN, self._MARGIN)


class StatusStrip(QWidget):
    """One fixed-height row for a surface's transient state: the pass that is running, the
    message it left behind, or the resting summary — whichever is current, in that order.

    The height is reserved once, at construction. That is the whole point: a scan surface
    that shows each of these in its own appearing row moves the button underneath them.
    """

    def __init__(self, parent: QWidget | None = None, lines: int = 2) -> None:
        super().__init__(parent)
        self._stack = QStackedLayout(self)
        self._stack.setContentsMargins(0, 0, 0, 0)

        self._summary = QLabel("")
        self._summary.setWordWrap(True)
        self._summary.setStyleSheet(f"color: {THEME.text_secondary}; font-size: {THEME.font_size_small}px;")

        self._message = QLabel("")
        self._message.tip_as_written = True  # it may name a file
        self._message.setWordWrap(True)
        self._message.setStyleSheet(f"color: {THEME.text_secondary}; font-size: {THEME.font_size_small}px;")

        self._bar = QProgressBar()
        self._bar.setRange(0, 100)
        self._bar.setValue(0)

        for w in (self._summary, self._message, self._bar):
            self._stack.addWidget(w)
        self._stack.setAlignment(Qt.AlignmentFlag.AlignVCenter)

        self.setFixedHeight(self._summary.fontMetrics().lineSpacing() * lines + THEME.space_lg)
        self._running = False
        self._show_current()

    def set_summary(self, markup: str) -> None:
        """The resting line. Rich text: callers weight the parts that matter."""
        self._summary.setText(markup)
        self._summary.setToolTip(markup)
        self._show_current()

    def set_message(self, text: str) -> None:
        """A result, a warning or an error. Empty falls back to the summary."""
        self._message.setText(text)
        self._message.setToolTip(text)  # the strip clips rather than grows; nothing is lost
        self._show_current()

    def message(self) -> str:
        return self._message.text()

    def showing(self) -> str:
        """Which role the row currently carries: "progress" | "message" | "summary"."""
        return {self._bar: "progress", self._message: "message"}.get(self._stack.currentWidget(), "summary")

    def start_progress(self, fmt: str) -> None:
        self._bar.setRange(0, 100)
        self._bar.setFormat(fmt)
        self._bar.setValue(0)
        self._running = True
        self._show_current()

    def set_progress_indeterminate(self, fmt: str) -> None:
        self._bar.setRange(0, 0)
        self._bar.setFormat(fmt)
        self._running = True
        self._show_current()

    def set_progress(self, fmt: str, fraction: float) -> None:
        if self._bar.maximum() == 0:
            self._bar.setRange(0, 100)
        self._bar.setFormat(fmt)
        self._bar.setValue(int(max(0.0, min(1.0, fraction)) * 100))
        self._running = True
        self._show_current()

    def stop_progress(self) -> None:
        self._running = False
        self._bar.setRange(0, 100)
        self._bar.setValue(0)
        self._show_current()

    def _show_current(self) -> None:
        if self._running:
            self._stack.setCurrentWidget(self._bar)
        elif self._message.text():
            self._stack.setCurrentWidget(self._message)
        else:
            self._stack.setCurrentWidget(self._summary)


def header_row(header: QLabel, *buttons: QWidget) -> QHBoxLayout:
    """A section_subheader with icon buttons at its right end, for tools and actions that
    act on the whole subsection. The header's top margin moves to the row, so the icons
    center on the text rather than on the margin."""
    # 1px, not 0: any nonzero QSS margin also indents the label text, and this keeps it
    # in line with every other subheader.
    header.setStyleSheet(header.styleSheet().replace(f"margin-top: {THEME.space_xl}px;", "margin-top: 1px;"))
    row = QHBoxLayout()
    row.setContentsMargins(0, THEME.space_xl - 1, 0, 0)
    row.addWidget(header, 1)
    for btn in buttons:
        row.addWidget(btn)
    return row


def compact_button(btn: QPushButton) -> QPushButton:
    """A button with a label at COMPACT_BUTTON_HEIGHT."""
    btn.setFixedHeight(COMPACT_BUTTON_HEIGHT)
    # More vertical padding than this clips a descender.
    btn.setStyleSheet(f"font-size: {THEME.font_size_base}px; padding: 1px {THEME.space_lg}px;")
    return btn


def header_actions(header: QLabel, *buttons: QPushButton) -> QHBoxLayout:
    """header_row for labeled actions (labeled_action, labeled_toggle), compact: a pair shares the row's
    right half and a lone action takes a quarter, in line with a pair above it."""
    row = header_row(header)
    row.setContentsMargins(0, THEME.space_md + 1, 0, 0)
    for btn in buttons:
        compact_button(btn)
    row.setStretch(0, 2 * max(len(buttons), 2) - len(buttons))
    # Never narrower than the longest label: a _LabeledButton below its size hint drops its text.
    widest = max(btn.sizeHint().width() for btn in buttons)
    for btn in buttons:
        # Ignored: the stretch alone sets the width, so every action in a card lines up.
        btn.setSizePolicy(QSizePolicy.Policy.Ignored, btn.sizePolicy().verticalPolicy())
        btn.setMinimumWidth(widest)
        row.addWidget(btn, 1)
    return row


def section_subheader(text: str, top: int = THEME.space_xl) -> QLabel:
    """All-caps label for section grouping in sidebars; wraps in a panel too narrow for it.
    FoldButton draws a folding sub-header in the same size and color."""
    lbl = QLabel(tr(text).upper())
    lbl.setWordWrap(True)
    lbl.setStyleSheet(
        f"font-size: {THEME.font_size_base}px; color: {THEME.text_secondary}; font-weight: {THEME.weight_semibold}; margin-top: {top}px;"
    )
    return lbl


def field_label_qss(color: str = THEME.text_secondary) -> str:
    """Style for labels sitting next to a combo/entry field (muted, semibold)."""
    return f"font-size: {THEME.font_size_base}px; color: {color}; font-weight: {THEME.weight_semibold};"


class FieldLabel(QLabel):
    """A field_label; its own type so a card can find it and align it with the slider labels."""


def field_label(text: str, width: int | None = None) -> QLabel:
    """Muted semibold label for a combo/entry field."""
    lbl = FieldLabel(tr(text))
    lbl.setStyleSheet(field_label_qss())
    if width is not None:
        lbl.setFixedWidth(width)
        lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    return lbl


def field_row(label: str, field: QWidget, *trailing: QWidget) -> QHBoxLayout:
    """The label is the layout's first item, so a caller can hide it with its field."""
    row = QHBoxLayout()
    row.setSpacing(THEME.space_md)
    caption = field_label(label, FIELD_LABEL_WIDTH)
    row.addWidget(caption)
    row.addWidget(field, 1)
    for widget in trailing:
        row.addWidget(widget)
    return row


def tool_toggle_qss(icon_only: bool = False, align_left: bool = False) -> str:
    """Icon-only padding; the checked look is the app-wide rule in modern_dark.qss."""
    if icon_only:
        return "QPushButton {padding: 6px;}"
    return f"QPushButton {{text-align: left; padding-left: {THEME.space_xl}px;}}" if align_left else ""


def slider_label_qss(color: str) -> str:
    return f"font-size: {THEME.font_size_base}px; color: {color};"


def slider_value_qss(color: str = THEME.text_primary) -> str:
    return (
        f"QDoubleSpinBox {{font-size: {THEME.font_size_base}px; color: {color}; background: transparent;"
        " border: none; border-bottom: 1px solid transparent; padding: 0px;}"
        f"QDoubleSpinBox:focus {{border-bottom: 1px solid {THEME.border_focus};}}"
        f"QDoubleSpinBox:disabled {{color: {THEME.text_muted};}}"
    )


def is_text_input_focused() -> bool:
    fw = QApplication.focusWidget()
    return isinstance(fw, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox, QKeySequenceEdit)) or (
        isinstance(fw, QComboBox) and fw.isEditable()
    )
