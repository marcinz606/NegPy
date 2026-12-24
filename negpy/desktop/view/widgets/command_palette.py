"""Find: one box that reaches every slider, card and action by name."""

from negpy.kernel.system.i18n import tr

from dataclasses import dataclass
from typing import Callable

import qtawesome as qta
from PyQt6.QtCore import QEvent, Qt, QTimer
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
from negpy.desktop.view.shortcut_registry import REGISTRY, display_key, key_for, label_with_shortcut
from negpy.desktop.view.sidebar.base import BaseSidebar
from negpy.desktop.view.slider_shortcut_groups import SLIDER_GROUPS
from negpy.desktop.view.styles.templates import BAR_BUTTON_HEIGHT, TOP_ROW_HEIGHT, hint_label
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.collapsible import CollapsibleSection, hidden_by_gating
from negpy.desktop.view.widgets.segmented_choice import SegmentedChoice
from negpy.desktop.view.widgets.sliders import CompactSlider, align_slider_columns, clone_slider
from negpy.desktop.view.widgets.tab_header import TabHeader

# Another editor's word for a job, and the NegPy names that do it, closest first.
SYNONYMS: dict[str, tuple[str, ...]] = {
    "对比度": ("ISO-R Grade", "Contrast Mask"),
    "亮度": ("Print Density",),
    "饱和度": ("Chroma", "Dye Separation"),
    "白平衡": ("Filtration", "Temperature"),
    "透视": ("Tilt", "Swing"),
    "除尘": ("Retouch",),
    "コントラスト": ("ISO-R Grade", "Contrast Mask"),
    "明るさ": ("Print Density",),
    "彩度": ("Chroma", "Dye Separation"),
    "ホワイトバランス": ("Filtration", "Temperature"),
    "パース": ("Tilt", "Swing"),
    "ほこり除去": ("Retouch",),
    "대비": ("ISO-R Grade", "Contrast Mask"),
    "밝기": ("Print Density",),
    "채도": ("Chroma", "Dye Separation"),
    "화이트 밸런스": ("Filtration", "Temperature"),
    "원근": ("Tilt", "Swing"),
    "먼지 제거": ("Retouch",),
    "kontrast": ("ISO-R Grade", "Contrast Mask"),
    "helligkeit": ("Print Density",),
    "sättigung": ("Chroma", "Dye Separation"),
    "weißabgleich": ("Filtration", "Temperature"),
    "perspektive": ("Tilt", "Swing"),
    "staubentfernung": ("Retouch",),
    "độ tương phản": ("ISO-R Grade", "Contrast Mask"),
    "độ sáng": ("Print Density",),
    "độ bão hòa": ("Chroma", "Dye Separation"),
    "cân bằng trắng": ("Filtration", "Temperature"),
    "phối cảnh": ("Tilt", "Swing"),
    "xóa bụi": ("Retouch",),
    "lysstyrke": ("Print Density",),
    "metning": ("Chroma", "Dye Separation"),
    "hvitbalanse": ("Filtration", "Temperature"),
    "perspektiv": ("Tilt", "Swing"),
    "støvfjerning": ("Retouch",),
    "luminosità": ("Print Density",),
    "saturazione": ("Chroma", "Dye Separation"),
    "bilanciamento del bianco": ("Filtration", "Temperature"),
    "prospettiva": ("Tilt", "Swing"),
    "polvere": ("Retouch",),
    "exposure": ("Print Density",),
    "brightness": ("Print Density",),
    "contrast": ("ISO-R Grade", "Contrast Mask"),
    "white balance": ("Filtration", tr("Temperature")),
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
    "noise": ("Chroma Denoise",),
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

_KIND_ORDER = {"slider": 0, "card": 1, "action": 2, "preset": 3}
_MAX_ROWS = 30
_VISIBLE_ROWS = 12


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
    originals = {label for names in SYNONYMS.values() for label in names if tr(label) == stem}
    words = " ".join([name, where, *aliases, *sorted(originals)]).casefold()
    return Entry(kind, name, where, target, words, page, value, control)


def show_page(entry: Entry) -> None:
    if entry.page is not None:
        chooser, index = entry.page
        chooser.setCurrentIndex(index)


def rank(entries: list[Entry], query: str) -> list[Entry]:
    """Entries holding every query word: synonyms first, then exact, prefix, word prefix, substring."""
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
        if not all(token in entry.words for token in q.split()):
            continue
        name = entry.name.casefold()
        if entry.stem in synonym_rank:
            score = (0, synonym_rank[entry.stem])
        elif name == q or entry.stem.casefold() == q:
            score = (1, 0)
        elif name.startswith(q):
            score = (2, 0)
        elif any(word.startswith(q) for word in name.split()):
            score = (3, 0)
        elif q in name:
            score = (4, 0)
        else:
            score = (5, 0)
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
    flash = entry.target.toggle_button if entry.kind == "card" else entry.target
    # Deferred: a card opened just now lays its widgets out on the next pass.
    QTimer.singleShot(0, lambda: flash_widget(flash))


class FindField(QWidget):
    """The controls panel's title bar: a box that opens Find, as wide as the tab strip and cards below
    it; its top and bottom margins still drag the panel."""

    def __init__(self, open_palette: Callable[[], None]):
        super().__init__()
        self._open = open_palette
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, THEME.space_sm, 0, THEME.space_sm)
        self.setFixedHeight(TOP_ROW_HEIGHT)
        self.box = QLineEdit()
        self.box.setFixedHeight(BAR_BUTTON_HEIGHT)
        self.box.setReadOnly(True)
        self.box.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.box.setCursor(Qt.CursorShape.PointingHandCursor)
        search = self.box.addAction(qta.icon("fa5s.search", color=THEME.text_secondary), QLineEdit.ActionPosition.LeadingPosition)
        search.triggered.connect(self._open)
        self.box.installEventFilter(self)
        layout.addWidget(self.box)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.box.setPlaceholderText(label_with_shortcut(tr("Find a control, card or action…"), "command_palette"))

    def eventFilter(self, obj, event) -> bool:
        if event.type() == QEvent.Type.MouseButtonPress and obj is self.box:
            self._open()
            return True
        return super().eventFilter(obj, event)


class CommandPalette(QDialog):
    def __init__(self, window):
        super().__init__(window, Qt.WindowType.Popup)
        self.setObjectName("command_palette")
        self._window = window
        self._watching_app = False
        self._entries = build_index(window)

        root = QVBoxLayout(self)
        root.setContentsMargins(THEME.space_lg, THEME.space_lg, THEME.space_lg, THEME.space_lg)
        root.setSpacing(THEME.space_md)

        self.query = QLineEdit()
        self.query.setPlaceholderText(tr("Find a control, card or action…"))
        self.query.setClearButtonEnabled(True)
        self.query.textChanged.connect(self._refresh)
        self.query.installEventFilter(self)
        root.addWidget(self.query)

        self.results = QListWidget()
        self.results.setObjectName("palette_results")
        self.results.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.results.itemClicked.connect(self._activate)
        root.addWidget(self.results, 1)

        self.empty = hint_label(tr("Type a slider, card or action, or another editor's word for it: contrast, white balance."))
        root.addWidget(self.empty)
        root.addWidget(hint_label(tr("Press Esc to close.")))

        self.setFixedWidth(560)
        self._refresh("")

    def showEvent(self, event) -> None:
        super().showEvent(event)
        host = self._window.geometry()
        self.move(host.x() + (host.width() - self.width()) // 2, host.y() + host.height() // 8)
        # On macOS the popup first lays out below a stale top inset, squeezing the query box.
        self.layout().invalidate()
        self.layout().activate()
        self.query.setFocus()
        # Qt closes a popup on a click in the app, but not when another app takes the focus.
        # Spontaneous show and hide events do not pair up, so the flag keeps one connection.
        if not self._watching_app:
            QApplication.instance().applicationStateChanged.connect(self._on_app_state)
            self._watching_app = True

    def hideEvent(self, event) -> None:
        if self._watching_app:
            QApplication.instance().applicationStateChanged.disconnect(self._on_app_state)
            self._watching_app = False
        super().hideEvent(event)

    def _on_app_state(self, state: Qt.ApplicationState) -> None:
        if state != Qt.ApplicationState.ApplicationActive:
            self.reject()

    def _refresh(self, text: str) -> None:
        self.results.clear()
        hits = rank(self._entries, text)[:_MAX_ROWS]
        wheres = []
        for entry in hits:
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, entry)
            row, where = self._row(entry)
            item.setSizeHint(row.sizeHint())
            self.results.addItem(item)
            self.results.setItemWidget(item, row)
            wheres.append(where)
        align_slider_columns(self.results)
        for where in wheres:
            where.setMinimumWidth(max(w.sizeHint().width() for w in wheres))
        if hits:
            self.results.setCurrentRow(0)
            shown = hits[:_VISIBLE_ROWS]
            self.results.setFixedHeight(sum(self.results.sizeHintForRow(i) for i in range(len(shown))) + 2 * self.results.frameWidth())
        self.results.setVisible(bool(hits))
        self.empty.setVisible(not hits)
        self.adjustSize()

    def _row(self, entry: Entry) -> tuple[QWidget, QLabel]:
        row = QWidget()
        row.setObjectName("palette_row")
        layout = QHBoxLayout(row)
        layout.setContentsMargins(THEME.space_md, THEME.space_xs, THEME.space_md, THEME.space_xs)
        layout.setSpacing(THEME.space_lg)
        if entry.kind == "slider":
            source = entry.target
            mirror = clone_slider(source)
            # A shared widget carries the label of the page its card shows, not this row's page.
            mirror.label.setText(entry.name)
            mirror.setValue(source.value() if entry.value is None else entry.value)
            mirror.setEnabled(source.isEnabled())
            mirror.valueChanged.connect(lambda v, e=entry: _drive(e, v, commit=False))
            mirror.valueCommitted.connect(lambda v, e=entry: _drive(e, v, commit=True))
            layout.addWidget(mirror, 1)
        else:
            layout.addWidget(QLabel(entry.name), 1)
        where = hint_label(entry.where)
        where.setWordWrap(False)
        layout.addWidget(where)
        return row, where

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
