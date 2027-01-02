"""Find: one box that reaches every slider, card and action by name."""

from negpy.kernel.system.i18n import digital_names, other_names, tr

from dataclasses import dataclass

import qtawesome as qta
from PyQt6.QtCore import QEvent, QRect, QRectF, QSize, Qt, QTimer
from PyQt6.QtGui import QPainter
from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
    QWidget,
)

from negpy.desktop.view.shortcut_editor_search import HIGHLIGHT_MS
from negpy.desktop.view.shortcut_registry import REGISTRY, display_key, key_for
from negpy.desktop.view.sidebar.base import BaseSidebar
from negpy.desktop.view.slider_shortcut_groups import SLIDER_GROUPS
from negpy.desktop.view.styles.templates import TOOLBAR_BUTTON_HEIGHT, header_button, hint_label, set_hint_kind
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.collapsible import CollapsibleSection, hidden_by_gating
from negpy.desktop.view.widgets.elided_label import ElidedLabel
from negpy.desktop.view.widgets.floating import SHADOW, KeyCap, cut_to_box, paint_box
from negpy.desktop.view.widgets.segmented_choice import SegmentedChoice
from negpy.desktop.view.widgets.sliders import CompactSlider, align_slider_columns, clone_slider
from negpy.desktop.view.widgets.tab_header import TabHeader
from negpy.features.process.models import ProcessMode

# Another editor's word for a job, and the NegPy names that do it, closest first.
SYNONYMS: dict[str, tuple[str, ...]] = {
    "对比度": ("ISO-R Grade", "Contrast Mask"),
    "亮度": ("Print Density",),
    "饱和度": ("Chroma", "Dye Separation"),
    "白平衡": ("Filtration", "Temperature", "ML AWB Frame", "ML AWB Roll"),
    "自动白平衡": ("ML AWB Frame", "ML AWB Roll"),
    "透视": ("Tilt", "Swing"),
    "除尘": ("Retouch",),
    "コントラスト": ("ISO-R Grade", "Contrast Mask"),
    "明るさ": ("Print Density",),
    "彩度": ("Chroma", "Dye Separation"),
    "ホワイトバランス": ("Filtration", "Temperature", "ML AWB Frame", "ML AWB Roll"),
    "自動ホワイトバランス": ("ML AWB Frame", "ML AWB Roll"),
    "パース": ("Tilt", "Swing"),
    "ほこり除去": ("Retouch",),
    "대비": ("ISO-R Grade", "Contrast Mask"),
    "밝기": ("Print Density",),
    "채도": ("Chroma", "Dye Separation"),
    "화이트 밸런스": ("Filtration", "Temperature", "ML AWB Frame", "ML AWB Roll"),
    "자동 화이트 밸런스": ("ML AWB Frame", "ML AWB Roll"),
    "원근": ("Tilt", "Swing"),
    "먼지 제거": ("Retouch",),
    "kontrast": ("ISO-R Grade", "Contrast Mask"),
    "helligkeit": ("Print Density",),
    "sättigung": ("Chroma", "Dye Separation"),
    "weißabgleich": ("Filtration", "Temperature", "ML AWB Frame", "ML AWB Roll"),
    "automatischer weißabgleich": ("ML AWB Frame", "ML AWB Roll"),
    "perspektive": ("Tilt", "Swing"),
    "staubentfernung": ("Retouch",),
    "độ tương phản": ("ISO-R Grade", "Contrast Mask"),
    "độ sáng": ("Print Density",),
    "độ bão hòa": ("Chroma", "Dye Separation"),
    "cân bằng trắng": ("Filtration", "Temperature", "ML AWB Frame", "ML AWB Roll"),
    "cân bằng trắng tự động": ("ML AWB Frame", "ML AWB Roll"),
    "phối cảnh": ("Tilt", "Swing"),
    "xóa bụi": ("Retouch",),
    "lysstyrke": ("Print Density",),
    "metning": ("Chroma", "Dye Separation"),
    "hvitbalanse": ("Filtration", "Temperature", "ML AWB Frame", "ML AWB Roll"),
    "automatisk hvitbalanse": ("ML AWB Frame", "ML AWB Roll"),
    "perspektiv": ("Tilt", "Swing"),
    "støvfjerning": ("Retouch",),
    "luminosità": ("Print Density",),
    "saturazione": ("Chroma", "Dye Separation"),
    "bilanciamento del bianco": ("Filtration", "Temperature", "ML AWB Frame", "ML AWB Roll"),
    "bilanciamento del bianco automatico": ("ML AWB Frame", "ML AWB Roll"),
    "prospettiva": ("Tilt", "Swing"),
    "polvere": ("Retouch",),
    "exposure": ("Print Density",),
    "brightness": ("Print Density",),
    "contrast": ("ISO-R Grade", "Contrast Mask"),
    "white balance": ("Filtration", tr("Temperature"), "ML AWB Frame", "ML AWB Roll"),
    "whitebalance": ("Filtration", tr("Temperature"), "ML AWB Frame", "ML AWB Roll"),
    "auto white balance": ("ML AWB Frame", "ML AWB Roll"),
    "wb": ("Filtration", tr("Temperature")),
    "tint": ("Magenta",),
    "kelvin": (tr("Temperature"),),
    "blacks": ("Black Point", "Toe"),
    "whites": ("White Point", "Shoulder"),
    "highlights": ("Highlights Density", "Shoulder"),
    "shadows": ("Shadows Density", "Toe"),
    "levels": ("White Point", "Black Point"),
    "curve": ("Tone",),
    "saturation": ("Chroma", "Dye Separation"),
    "vibrance": ("Chroma", "Skin Protection"),
    "clarity": ("CLAHE", "Contrast Mask"),
    "local contrast": ("CLAHE",),
    "sharpness": ("Sharpening",),
    "noise": ("Chroma Denoise", "Grain Reduction"),
    "orange mask": ("Cast Removal",),
    "invert": ("Setup",),
    "straighten": ("Fine Rotation",),
    "perspective": ("Tilt", "Swing"),
    "keystone": ("Tilt", "Swing"),
    "vignette": ("Finishing",),
    "border": ("Finishing",),
    "dust": ("Retouch",),
    "spots": ("Retouch",),
    "split toning": ("Toning",),
    "local adjustments": ("Dodge & Burn",),
    "lens correction": ("Optics",),
    "demosaic": ("Raw Decode",),
    "bloom": ("Glow",),
}

# Listed only while a color negative is open, as their buttons are.
_COLOR_NEGATIVE_ACTIONS = {"auto_wb_frame", "batch_auto_wb"}

_KIND_ORDER = {"slider": 0, "card": 1, "action": 2, "preset": 3}
_MAX_ROWS = 30
_VISIBLE_ROWS = 12
_WIDTH = 640
_ROW_HEIGHT = TOOLBAR_BUTTON_HEIGHT + THEME.space_sm


@dataclass(frozen=True, eq=False)
class Entry:
    kind: str  # "slider" | "card" | "action" | "preset"
    name: str
    where: str
    target: object  # the widget, the action id, or the preset name
    words: str
    # A slider on a [Global/R/G/B] card: the page that shows it, and its value there.
    page: tuple[SegmentedChoice, int] | None = None
    value: float | None = None
    control: str = ""  # a paged slider's name without its page, for synonyms and order
    other_names: tuple[str, ...] = ()  # its names in the set not in use

    @property
    def stem(self) -> str:
        return self.control or self.name


def make_entry(
    kind: str,
    name: str,
    where: str,
    target: object,
    page: tuple[SegmentedChoice, int] | None = None,
    value: float | None = None,
    control: str = "",
) -> Entry:
    stem = control or name
    aliases = [word for word, names in SYNONYMS.items() if any(stem == tr(label) for label in names)]
    others = {*other_names(stem), *filter(None, [getattr(target, "find_words", "")])}
    originals = {label for names in SYNONYMS.values() for label in names if tr(label) == stem}
    words = " ".join([name, where, *aliases, *sorted(originals)]).casefold()
    return Entry(kind, name, where, target, words, page, value, control, tuple(sorted(other.casefold() for other in others)))


def show_page(entry: Entry) -> None:
    if entry.page is not None:
        chooser, index = entry.page
        chooser.setCurrentIndex(index)


def _closeness(names: tuple[str, ...], q: str) -> int:
    if q in names:
        return 1
    if any(name.startswith(q) for name in names):
        return 2
    if any(word.startswith(q) for name in names for word in name.split()):
        return 3
    return 4 if any(q in name for name in names) else 5


def rank(entries: list[Entry], query: str) -> list[Entry]:
    """Entries holding every query word: synonyms first, then exact, prefix, word prefix, substring. A
    Darkroom name counts as much as the Digital one shown, after it on a tie; a Digital name in the Darkroom set
    only adds its control at the end."""
    q = " ".join(query.casefold().split())
    if not q:
        return []
    synonym_rank: dict[str, int] = {}
    for word, names in SYNONYMS.items():
        if word == q or (len(q) >= 3 and word.startswith(q)):
            for i, name in enumerate(names):
                name = tr(name)
                synonym_rank[name] = min(i, synonym_rank.get(name, i))
    scored = []
    for entry in entries:
        named = all(token in entry.words for token in q.split())
        if not named and not all(token in entry.words or any(token in name for name in entry.other_names) for token in q.split()):
            continue
        if entry.stem in synonym_rank:
            score = (0, synonym_rank[entry.stem])
        else:
            score = (_closeness((entry.name.casefold(), entry.stem.casefold()), q) if named else 6, 0)
            if digital_names():
                # The scan's Exposure was never Print Density: the slider with the Digital numbers comes first.
                renamed = 1 if getattr(entry.target, "scale", None) is not None else 2
                score = min(score, (_closeness(entry.other_names, q), renamed))
        scored.append((score, _KIND_ORDER[entry.kind], entry.stem, entry.page[1] if entry.page else 0, entry))
    scored.sort(key=lambda item: item[:4])
    return [item[4] for item in scored]


def _card_of(widget: QWidget) -> CollapsibleSection | None:
    parent = widget.parentWidget()
    while parent is not None and not isinstance(parent, CollapsibleSection):
        parent = parent.parentWidget()
    return parent


def _where(panel, slider: CompactSlider) -> str:
    card = _card_of(slider)
    return " › ".join(panel.tab_path(slider)[-1:] + ([card.title_label.text()] if card is not None else []))


def build_index(window) -> list[Entry]:
    """Live cards and sliders in the controls panel, every action with a handler, and every preset."""
    panel = window.right_panel
    entries = []
    for section in panel.findChildren(CollapsibleSection):
        if isinstance(section, TabHeader) or section.isHidden():
            continue
        entries.append(make_entry("card", section.title_label.text(), " › ".join(panel.tab_path(section)[-1:]), section))
    pages = [page for sidebar in panel.findChildren(BaseSidebar) for page in sidebar.slider_pages()]
    for page in pages:
        name = tr("{control} ({page})", control=page.name, page=page.chooser.choice_text(page.index))
        target = (page.chooser, page.index)
        entries.append(make_entry("slider", name, _where(panel, page.slider), page.slider, target, page.value, page.name))
    paged = {page.slider for page in pages}
    mirrors = (panel.basic_sidebar, panel.favourites_sidebar)
    for slider in panel.findChildren(CompactSlider):
        if slider in paged or any(m.isAncestorOf(slider) for m in mirrors) or hidden_by_gating(slider):
            continue
        entries.append(make_entry("slider", slider.label.text(), _where(panel, slider), slider))
    nudges = {group.inc_action for group in SLIDER_GROUPS} | {group.dec_action for group in SLIDER_GROUPS}
    for action_id, spec in REGISTRY.items():
        if action_id in nudges or action_id == "command_palette" or window.shortcut_manager.action_for(action_id) is None:
            continue
        if action_id in _COLOR_NEGATIVE_ACTIONS and window.controller.state.config.process.process_mode != ProcessMode.C41:
            continue
        entries.append(make_entry("action", spec.description, display_key(key_for(action_id)), action_id))
    presets = window.controls_panel.presets_sidebar.preset_list
    for row in range(presets.count()):
        name = presets.item(row).text()
        entries.append(make_entry("preset", name, "Preset", name))
    return entries


def _drive(entry: Entry, value: float, commit: bool) -> None:
    # The card's page first: a shared widget writes the channel its card shows.
    show_page(entry)
    entry.target.mirror_value(value, commit=commit)


def flash_widget(widget: QWidget) -> None:
    frame = QFrame(widget)
    frame.setObjectName("reveal_flash")
    frame.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    frame.setGeometry(widget.rect())
    frame.show()
    frame.raise_()
    QTimer.singleShot(HIGHLIGHT_MS, frame.deleteLater)


def open_entry(window, entry: Entry) -> None:
    if entry.kind == "action":
        handler = window.shortcut_manager.action_for(entry.target)
        if handler is not None:
            handler()
        return
    if entry.kind == "preset":
        presets = window.controls_panel.presets_sidebar
        hits = presets.preset_list.findItems(entry.target, Qt.MatchFlag.MatchExactly)
        if hits:
            presets.preset_list.setCurrentItem(hits[0])
            presets.apply_btn.click()
        return
    if not window.drawer.isVisible():
        window.toggle_controls_dock()
    show_page(entry)
    window.right_panel.reveal_widget(entry.target)
    if entry.kind == "slider":
        entry.target.slider.setFocus()
    flash = entry.target.face() if entry.kind == "card" else entry.target
    # Deferred: a card opened just now lays its widgets out on the next pass.
    QTimer.singleShot(0, lambda: flash_widget(flash))


def _word_width(label: QLabel) -> int:
    """The room for On or Off, so that nothing moves when one becomes the other."""
    widths = []
    for word in (tr("On"), tr("Off")):
        label.setText(word)
        widths.append(label.sizeHint().width())
    return max(widths)


class CommandPalette(QDialog):
    def __init__(self, window):
        super().__init__(
            window,
            Qt.WindowType.Popup
            | Qt.WindowType.FramelessWindowHint  # Windows needs it for a translucent window
            | Qt.WindowType.NoDropShadowWindowHint,
        )
        self.setObjectName("command_palette")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self._window = window
        self._watching_app = False
        self._entries = build_index(window)
        self._states: list[tuple[QLabel, str]] = []

        root = QVBoxLayout(self)
        margin = SHADOW + THEME.space_lg
        root.setContentsMargins(margin, margin, margin, margin)
        root.setSpacing(THEME.space_lg)

        self.query = QLineEdit()
        self.query.setObjectName("palette_query")
        self.query.setPlaceholderText(tr("Find a control, card or action…"))
        self.query.addAction(qta.icon("ph.magnifying-glass", color=THEME.text_primary), QLineEdit.ActionPosition.LeadingPosition)
        self.query.textChanged.connect(self._refresh)
        self.query.installEventFilter(self)
        # Not QLineEdit's own, which has one small size.
        self.clear_btn = header_button(qta.icon("ph.x-bold", color=THEME.bg_card), tr("Clear"))
        self.clear_btn.setIconSize(QSize(16, 16))
        self.clear_btn.setObjectName("palette_clear")
        self.clear_btn.clicked.connect(self.query.clear)
        field = QHBoxLayout()
        field.setContentsMargins(THEME.space_xs, 0, THEME.space_lg, 0)
        field.setSpacing(THEME.space_lg)
        field.addWidget(self.query, 1)
        field.addWidget(self.clear_btn)
        root.addLayout(field)

        self.results = QListWidget()
        self.results.setObjectName("palette_results")
        self.results.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.results.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.results.itemClicked.connect(self._activate)
        root.addWidget(self.results, 1)

        self.empty = hint_label(tr("Type a slider, card or action, or another editor's word for it: contrast, white balance."))
        self.empty.setContentsMargins(THEME.space_lg, 0, THEME.space_lg, THEME.space_sm)
        root.addWidget(self.empty)

        self.setFixedWidth(_WIDTH + 2 * SHADOW)
        self._refresh("")

    def _box(self) -> QRect:
        return self.rect().adjusted(SHADOW, SHADOW, -SHADOW, -SHADOW)

    def paintEvent(self, event) -> None:
        paint_box(QPainter(self), QRectF(self._box()), THEME.bg_card)

    def mousePressEvent(self, event) -> None:
        # The shadow is part of the window, so Qt does not count a click there as one outside.
        pos = event.position().toPoint()
        if self.rect().contains(pos) and not self._box().contains(pos):
            self.reject()
            return
        super().mousePressEvent(event)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        cut_to_box(self)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        # Over the photo, so the panel keeps showing the control a row moves.
        host, photo = self._window.geometry(), self._window.centralWidget()
        x = photo.mapToGlobal(photo.rect().topLeft()).x() + (photo.width() - self.width()) // 2
        self.move(max(host.x(), x), host.y() + host.height() // 8 - SHADOW)
        # On macOS the popup first lays out below a stale top inset, squeezing the query box.
        self.layout().invalidate()
        self.layout().activate()
        self.query.setFocus()
        # Qt closes a popup on a click in the app, but not when another app takes the focus.
        # Spontaneous show and hide events do not pair up, so the flag keeps one connection.
        if not self._watching_app:
            QApplication.instance().applicationStateChanged.connect(self._on_app_state)
            # A slider of the list, or a load that ends, can change a state: Lith's sliders pick Lith.
            self._window.controls_panel.synced.connect(self._show_states)
            self._watching_app = True

    def hideEvent(self, event) -> None:
        if self._watching_app:
            QApplication.instance().applicationStateChanged.disconnect(self._on_app_state)
            self._window.controls_panel.synced.disconnect(self._show_states)
            self._watching_app = False
        super().hideEvent(event)

    def _on_app_state(self, state: Qt.ApplicationState) -> None:
        if state != Qt.ApplicationState.ApplicationActive:
            self.reject()

    def _refresh(self, text: str) -> None:
        self.clear_btn.setVisible(bool(text))
        self.results.clear()
        hits = rank(self._entries, text)[:_MAX_ROWS]
        rows = [self._row(entry) for entry in hits]
        height = max([_ROW_HEIGHT, *(row.sizeHint().height() for row, *_ in rows)])
        for entry, (row, *_) in zip(hits, rows):
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, entry)
            # The list's width, not the row's: a long name gives way instead of widening the list.
            item.setSizeHint(QSize(0, height))
            self.results.addItem(item)
            self.results.setItemWidget(item, row)
        align_slider_columns(self.results)
        places = [end for entry, (_, _, end) in zip(hits, rows) if entry.kind == "slider"]
        widest = max((place.sizeHint().width() for place in places), default=0)
        for place in places:
            place.setMinimumWidth(widest)
        states = [(state, end, entry.target) for entry, (_, state, end) in zip(hits, rows) if state is not None]
        if states:
            # The words start at one edge, left of the keys.
            keys = max((end.sizeHint().width() for *_, end in rows if isinstance(end, KeyCap)), default=0)
            words = _word_width(states[0][0])
            for state, end, _ in states:
                end.setVisible(keys > 0)
                state.setMinimumWidth(words + (keys - end.sizeHint().width() if keys else 0))
        self._states = [(state, action_id) for state, _, action_id in states]
        self._show_states()
        if hits:
            self.results.setCurrentRow(0)
            self.results.setFixedHeight(min(len(hits), _VISIBLE_ROWS) * height + 2 * self.results.frameWidth())
        self.results.setVisible(bool(hits))
        self.empty.setVisible(not hits)
        # Not adjustSize: it measures a wrapped text at another width, and the spare height moves the field.
        layout = self.layout()
        layout.activate()
        height = layout.totalHeightForWidth(self.width()) if layout.hasHeightForWidth() else layout.totalSizeHint().height()
        self.resize(self.width(), height)

    def _row(self, entry: Entry) -> tuple[QWidget, QWidget | None, QWidget]:
        """The row, the place of a command's On or Off, and what closes the row: where the control is, or an action's key."""
        row = QWidget()
        row.setObjectName("palette_row")
        layout = QHBoxLayout(row)
        layout.setContentsMargins(THEME.space_lg, THEME.space_xs, THEME.space_lg, THEME.space_xs)
        layout.setSpacing(THEME.space_xl)
        if entry.kind == "slider":
            source = entry.target
            mirror = clone_slider(source)
            # A shared widget carries the label of the page its card shows, not this row's page.
            mirror.label.setText(entry.name)
            # A result's name reads the same for a slider, a card and an action.
            mirror.label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            mirror.set_name_color(THEME.text_primary)
            QWidget.layout(mirror).setContentsMargins(0, 0, 0, 0)
            mirror.setValue(source.value() if entry.value is None else entry.value)
            mirror.setEnabled(source.isEnabled())
            mirror.valueChanged.connect(lambda v, e=entry: _drive(e, v, commit=False))
            mirror.valueCommitted.connect(lambda v, e=entry: _drive(e, v, commit=True))
            layout.addWidget(mirror, 1)
        else:
            layout.addWidget(ElidedLabel(entry.name), 1)
        state = None
        if entry.kind == "action":
            state = hint_label()
            state.setWordWrap(False)
            layout.addWidget(state)
        if entry.kind == "action" and entry.where:
            end = KeyCap(entry.where)
        else:
            # A card its tab is named after says its place already.
            end = hint_label(entry.where if entry.where != entry.name else "")
            end.setWordWrap(False)
            end.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(end)
        return row, state, end

    def _show_states(self) -> None:
        for label, action_id in self._states:
            on = self._window.shortcut_manager.state_for(action_id)
            label.setVisible(on is not None)
            label.setText(tr("On") if on else tr("Off"))
            set_hint_kind(label, "on" if on else "off")

    def eventFilter(self, obj, event) -> bool:
        if event.type() == QEvent.Type.KeyPress and obj is self.query:
            key = event.key()
            count = self.results.count()
            if key in (Qt.Key.Key_Down, Qt.Key.Key_Up) and count:
                step = 1 if key == Qt.Key.Key_Down else -1
                self.results.setCurrentRow((self.results.currentRow() + step) % count)
                return True
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                item = self.results.currentItem()
                if item is not None:
                    self._activate(item)
                return True
        return super().eventFilter(obj, event)

    def _activate(self, item: QListWidgetItem) -> None:
        entry = item.data(Qt.ItemDataRole.UserRole)
        self.accept()
        # Once the popup has closed, so a dialog the action opens is not parented to it.
        QTimer.singleShot(0, lambda: open_entry(self._window, entry))
