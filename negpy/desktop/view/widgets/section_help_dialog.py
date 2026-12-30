"""Panel guides: the ⓘ in a section header opens that panel's slice of the user guide.

docs/USER_GUIDE.md provides the English guides; localized guides use the same panel markers.
Both ship in the frozen build. Stable panel keys select each slice independently of its title.
"""

from negpy.kernel.system.i18n import digital_names, language, tr

import re
import sys
from functools import lru_cache
from itertools import groupby
from math import ceil
from pathlib import Path
from typing import Optional

from PyQt6.QtCore import QEvent, QPoint, QRect, Qt
from PyQt6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QKeySequence,
    QShortcut,
    QTextBlockFormat,
    QTextCharFormat,
    QTextCursor,
    QTextDocument,
    QTextFormat,
    QTextLength,
    QTextListFormat,
    QTextTable,
    QTextTableFormat,
)
from PyQt6.QtWidgets import QDialog, QFrame, QHBoxLayout, QLabel, QPushButton, QTextBrowser, QVBoxLayout, QWidget

from negpy.desktop.view.shortcut_registry import display_key
from negpy.desktop.view.styles.fonts import mono_font_family, ui_font_family
from negpy.desktop.view.styles.templates import pin_dialog_default, sentence_start, set_line_height
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.dialog_geometry import remember_dialog_geometry
from negpy.kernel.system.paths import get_resource_path

# A localized guide's marker also records its English source (src:<hash>), checked by tests/test_i18n.py.
_MARKER = re.compile(r"^<!--\s*panel:([a-z_]+)(?:\s+src:[0-9a-f]+)?\s*-->\s*$")
_HEADING = re.compile(r"^(#{1,6})\s")
# Cross-doc links ([CROSSTALK.md](CROSSTALK.md)) have nowhere to go from a modal. Flattened
# to their text, so they read as the file names they are.
_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
# "(§10.7)" and "(Calibration, §10.8)": the number of a section that the window never shows.
_SECTION_NUMBER = re.compile(r" ?\(§[\d.]+\)|、§[\d.]+ ?|[,，] ?§[\d.]+")
_MODIFIER_KEYS = re.compile(r"`((?:Ctrl|Shift|Maiusc|Alt)(?:\+[^`]+)?)`")

_ITEM = re.compile(r"( *)[*-] +(.*)")
# An item about one control, "**Auto** (the wand): sets …": its name, a note on it, and the text.
_NAMED_ITEM = re.compile(r"((?:[^\W\d]{1,3} )?\*\*(?:(?!\. )[^:：。])+?)\s*(?:[(（]([^()（）]*)[)）])?\s*[:：]\s*(.*)")
_LONGEST_NAME = 60

_WIDTH = 760
_MIN_WIDTH = 520
_MAX_HEIGHT = 900
_LINE_HEIGHT = 125
# The text sizes that ⌘+ and ⌘- step through, in pixels.
_SMALLEST, _LARGEST = THEME.font_size_small, 20
_SIZE_SETTING = "guide_text_size"
# Widest column for the names, at the normal text size; a longer one wraps.
_NAMES_WIDTH = 180
_NEST = THEME.space_xl
_GUTTER = 2 * THEME.space_xl
_HEADING_GAP = 2 * THEME.space_xl


def _guides() -> dict[str, str]:
    return _localized_guides(language(), digital_names())


@lru_cache(maxsize=4)
def _localized_guides(locale: str, digital: bool = False) -> dict[str, str]:
    """Section key → the markdown under its heading. Empty when the doc is unreadable,
    which just means no section offers a guide. *digital* swaps in the panels whose control
    names or numbers differ in the Digital set."""
    guides = _read_guides("docs/USER_GUIDE.md") or _read_guides("negpy/translations/USER_GUIDE.en.md")
    # Fall back per panel so missing translations keep the help button available.
    if digital:
        guides.update(_read_guides("negpy/translations/USER_GUIDE.digital.en.md"))
    if locale != "en":
        guides.update(_read_guides(f"negpy/translations/USER_GUIDE.{locale}.md"))
        if digital:
            guides.update(_read_guides(f"negpy/translations/USER_GUIDE.digital.{locale}.md"))
    return guides


def _read_guides(relative_path: str) -> dict[str, str]:
    try:
        lines = Path(get_resource_path(relative_path)).read_text(encoding="utf-8").splitlines()
    except OSError:
        return {}

    guides: dict[str, str] = {}
    for i, line in enumerate(lines):
        marker = _MARKER.match(line)
        if not marker or i + 1 >= len(lines):
            continue
        heading = _HEADING.match(lines[i + 1])
        if not heading:
            continue
        # Stop at the next heading of the same or higher rank. Deeper ones belong to this slice.
        closing = re.compile(rf"^#{{1,{len(heading.group(1))}}}\s")
        body = lines[i + 2 :]
        for j, later in enumerate(body):
            if closing.match(later):
                body = body[:j]
                break
        body = [ln for ln in body if not _MARKER.match(ln)]
        guides[marker.group(1)] = _LINK.sub(r"\1", "\n".join(body).strip().removesuffix("---").strip())
    return guides


def has_guide(key: str) -> bool:
    return bool(_guides().get(key))


def guide_markdown(key: str) -> str:
    return _guides().get(key, "")


def _platform_keys(markdown: str) -> str:
    """The keys as the tooltips show them: on a Mac `Ctrl+Shift+S` is ⇧⌘S, in the text's own font, since
    the code font draws the symbols very small."""
    if sys.platform != "darwin":
        return markdown

    def symbols(found: re.Match[str]) -> str:
        keys = found.group(1).replace("Maiusc", "Shift")  # Italian
        return "⌘" if keys == "Ctrl" else display_key(keys)

    return _MODIFIER_KEYS.sub(symbols, markdown)


def _items(lines: list[str]) -> list[tuple[bool, str, str, str]]:
    """(nested, name, note, text) of each list item. A plain sentence has no name."""
    items = []
    for line in lines:
        indent, text = _ITEM.fullmatch(line).groups()
        found = _NAMED_ITEM.fullmatch(text)
        name = found.group(1).replace("**", "") if found else ""
        if found and len(name) <= _LONGEST_NAME:
            items.append((bool(indent), name, found.group(2) or "", sentence_start(found.group(3))))
        else:
            items.append((bool(indent), "", "", text))
    return items


def _small(size: int) -> int:
    """The size of notes and code beside text of `size`."""
    return size - (THEME.font_size_base - THEME.font_size_small)


def _fill(doc: QTextDocument, markdown: str, size: int = THEME.font_size_base) -> None:
    """The guide with its lists as two columns, the names of the controls on the left."""
    parts = []
    for listed, lines in groupby(markdown.splitlines(), key=lambda line: bool(_ITEM.fullmatch(line))):
        lines = [line for line in lines if line] if listed else "\n".join(lines).strip()
        if lines:
            parts.append(_items(lines) if listed else lines)
    widths = [_width(name, not nested, size) + nested * _NEST for part in parts if isinstance(part, list) for nested, name, _, _ in part]
    names_width = min(_NAMES_WIDTH * size // THEME.font_size_base, max(widths, default=0))
    cursor = QTextCursor(doc)
    for i, part in enumerate(parts):
        cursor.movePosition(QTextCursor.MoveOperation.End)
        if isinstance(part, str):
            cursor.insertMarkdown(part)
            continue
        # Next to a table Qt leaves out the margins of the text.
        before, after = parts[i - 1] if i else "", parts[i + 1] if i + 1 < len(parts) else ""
        last_line = before.rpartition("\n")[2] if isinstance(before, str) else ""
        introduced = last_line.startswith("#") or last_line.endswith((":", "："))
        above = 0 if not before else THEME.space_lg if introduced else THEME.space_2xl
        below = _HEADING_GAP if isinstance(after, str) and after.startswith("#") else THEME.space_2xl if after else 0
        _insert_items(cursor, part, names_width, above, below, size)


def _width(name: str, bold: bool, size: int) -> int:
    font = QFont(ui_font_family())
    font.setPixelSize(size)
    font.setBold(bold)
    return ceil(QFontMetricsF(font).horizontalAdvance(name))


def _insert_items(
    cursor: QTextCursor, items: list[tuple[bool, str, str, str]], names_width: int, above: int, below: int, size: int
) -> None:
    look = QTextTableFormat()
    look.setBorder(0)
    look.setTopMargin(above)
    look.setBottomMargin(below)
    look.setCellPadding(0)
    look.setCellSpacing(0)
    look.setWidth(QTextLength(QTextLength.Type.PercentageLength, 100))
    look.setColumnWidthConstraints([QTextLength(QTextLength.Type.FixedLength, names_width + _GUTTER), QTextLength()])
    table = cursor.insertTable(len(items), 2, look)
    quiet = QTextCharFormat()
    quiet.setForeground(QColor(THEME.text_hint))
    quiet.setProperty(QTextFormat.Property.FontPixelSize, _small(size))
    indent = QTextBlockFormat()
    indent.setLeftMargin(_NEST)
    plain = QTextCharFormat()
    plain.setFontWeight(QFont.Weight.Normal)
    plain.setForeground(QColor(THEME.text_primary))
    for row, (nested, name, note, text) in enumerate(items):
        if not name:
            table.mergeCells(row, 0, 1, 2)
        for column in range(2 if name else 1):
            cell = table.cellAt(row, column)
            look = cell.format().toTableCellFormat()
            look.setTopPadding(0 if row == 0 else THEME.space_md if nested else THEME.space_xl)
            if column == 0 and name:
                look.setRightPadding(_GUTTER)
            cell.setFormat(look)
        at = table.cellAt(row, 0).firstCursorPosition()
        if name and _width(name, not nested, size) > names_width:
            name = re.sub(r" / |／", lambda slash: slash.group().rstrip() + "  \n", name)
        at.insertMarkdown(f"**{name}**" if name else text)
        if nested:
            at.mergeBlockFormat(indent)
        if not name:
            continue
        if nested:
            at.movePosition(QTextCursor.MoveOperation.StartOfBlock, QTextCursor.MoveMode.KeepAnchor)
            at.mergeCharFormat(plain)
            at.movePosition(QTextCursor.MoveOperation.EndOfBlock)
        if note:
            at.insertBlock()
            start = at.position()
            at.insertMarkdown(note)
            at.setPosition(start, QTextCursor.MoveMode.KeepAnchor)
            at.mergeCharFormat(quiet)
        table.cellAt(row, 1).firstCursorPosition().insertMarkdown(text)


def _typeset(doc: QTextDocument, size: int = THEME.font_size_base) -> None:
    """Qt's markdown importer puts no space between blocks, gives code a font that no system has and
    draws a table's grid in the brightest line of the app."""
    doc.setDocumentMargin(0)
    doc.setIndentWidth(THEME.space_2xl + THEME.space_xs)
    page = doc.rootFrame().frameFormat()
    page.setRightMargin(THEME.space_xl)  # clear of the scroll bar
    doc.rootFrame().setFrameFormat(page)
    set_line_height(doc, _LINE_HEIGHT)
    for frame in doc.rootFrame().childFrames():
        if isinstance(frame, QTextTable) and frame.format().border():
            grid = frame.format()
            grid.setBorderBrush(QColor(THEME.border_primary))
            grid.setCellPadding(THEME.space_md)
            grid.setTopMargin(THEME.space_sm)
            grid.setBottomMargin(THEME.space_lg)
            frame.setFormat(grid)
    name, code = QTextCharFormat(), QTextCharFormat()
    name.setForeground(QColor(THEME.text_primary))
    code.setFontFamilies([mono_font_family()])
    code.setProperty(QTextFormat.Property.FontPixelSize, _small(size))
    cursor = QTextCursor(doc)
    block = doc.begin()
    while block.isValid():
        items = block.textList()
        # The importer draws '*' items as hollow circles.
        if items is not None and items.format().style() != QTextListFormat.Style.ListDisc:
            disc = items.format()
            disc.setStyle(QTextListFormat.Style.ListDisc)
            items.setFormat(disc)
        cursor.setPosition(block.position())
        spacing = QTextBlockFormat()
        table = cursor.currentTable()
        if table is None:
            gap = THEME.space_sm if items is not None else THEME.space_lg
            is_heading = block.blockFormat().headingLevel() > 0
            spacing.setTopMargin(_HEADING_GAP if is_heading else gap if block.blockNumber() else 0)
            spacing.setBottomMargin(THEME.space_sm if is_heading else gap)
        elif table.format().border():
            spacing.setLineHeight(100, QTextBlockFormat.LineHeightTypes.ProportionalHeight.value)
        cursor.mergeBlockFormat(spacing)
        runs, at = [], block.begin()
        while not at.atEnd():
            run = at.fragment()
            runs.append((run.position(), run.length(), run.charFormat()))
            at += 1
        for start, length, style in runs:
            if style.fontFixedPitch() or style.fontWeight() > QFont.Weight.Normal:
                cursor.setPosition(start)
                cursor.setPosition(start + length, QTextCursor.MoveMode.KeepAnchor)
                cursor.mergeCharFormat(code if style.fontFixedPitch() else name)
        block = block.next()
    # On a Mac this symbol comes from a Chinese font that pushes its line apart; the code font has it too.
    symbol = doc.find("⋯")
    while not symbol.isNull():
        symbol.mergeCharFormat(code)
        symbol = doc.find("⋯", symbol)


class SectionHelpDialog(QDialog):
    """Modal reference for one panel, rendered from the user guide. It opens as tall as its guide.
    ⌘+, ⌘- and ⌘0 (Ctrl elsewhere) change the size of its text, which every guide then keeps."""

    def __init__(self, key: str, title: str, parent: Optional[QWidget] = None, *, repo=None):
        super().__init__(parent)
        heading = tr("Reading the {title} Panel", title=title)
        self.setWindowTitle(tr("{title} Guide", title=title))
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.WindowCloseButtonHint)
        self.setModal(True)
        self._repo = repo
        self._markdown = _platform_keys(_SECTION_NUMBER.sub("", guide_markdown(key)))
        stored = repo.get_global_setting(_SIZE_SETTING) if repo is not None else None
        self._size = min(_LARGEST, max(_SMALLEST, stored)) if isinstance(stored, int) else THEME.font_size_base
        self.resize(_WIDTH, _MAX_HEIGHT)

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 24, 24, 20)
        root.setSpacing(THEME.space_xl)

        self._heading = QLabel(heading)
        root.addWidget(self._heading)
        root.addSpacing(THEME.space_md)

        self.body = QTextBrowser()
        self.body.setReadOnly(True)
        self.body.setOpenExternalLinks(False)
        # Backstop for a link the loader cannot flatten, such as a GitHub-dialect bare-URL
        # autolink: navigating would replace the guide with a load error.
        self.body.setOpenLinks(False)
        self.body.setFrameShape(QFrame.Shape.NoFrame)
        self.body.setAccessibleName(heading)
        self.body.viewport().installEventFilter(self)
        self._wheel = 0
        self._write()
        root.addWidget(self.body, stretch=1)

        actions = QHBoxLayout()
        actions.addStretch()
        close_btn = QPushButton(tr("Close"))
        close_btn.clicked.connect(self.accept)
        pin_dialog_default(close_btn)
        close_btn.setProperty("primary", False)  # there is nothing to do here but read
        actions.addWidget(close_btn)
        root.addLayout(actions)
        for keys, change in ((("Ctrl++", "Ctrl+="), self._larger), (("Ctrl+-",), self._smaller), (("Ctrl+0",), self._normal_size)):
            shortcut = QShortcut(self)
            shortcut.setKeys([QKeySequence(key) for key in keys])
            shortcut.activated.connect(change)
        remember_dialog_geometry(self, repo, "section_help")

    def _write(self) -> None:
        """The heading and the guide, at the current text size."""
        self.setMinimumWidth(min(_WIDTH, _MIN_WIDTH * self._size // THEME.font_size_base))
        title = round(THEME.font_size_title * self._size / THEME.font_size_base)
        self._heading.setStyleSheet(f"color: {THEME.text_primary}; font-size: {title}px; font-weight: bold;")
        # No padding: the text starts in line with the heading.
        self.body.setStyleSheet(
            "QTextBrowser { background: transparent; border: none; padding: 0;"
            f" color: {THEME.text_secondary}; font-size: {self._size}px; }}"
        )
        self.body.ensurePolished()
        doc = self.body.document()
        doc.clear()
        _fill(doc, self._markdown, self._size)
        _typeset(doc, self._size)
        self.body.moveCursor(QTextCursor.MoveOperation.Start)

    def _larger(self) -> None:
        self._set_size(self._size + 1)

    def _smaller(self) -> None:
        self._set_size(self._size - 1)

    def _normal_size(self) -> None:
        self._set_size(THEME.font_size_base)

    def _set_size(self, size: int) -> None:
        size = min(_LARGEST, max(_SMALLEST, size))
        if size == self._size:
            return
        self._size = size
        if self._repo is not None:
            self._repo.save_global_setting(_SIZE_SETTING, size)
        bar, middle = self.body.verticalScrollBar(), self.frameGeometry().center()
        read = bar.value() / max(1, bar.maximum())
        screen = self.screen().availableGeometry()  # its own: the window may have been moved to another one
        self._write()
        self._fit_height(screen)
        self._center_on(middle, screen)
        bar.setValue(round(read * bar.maximum()))

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        """⌘ and the wheel step the size too: Qt's own zoom leaves the notes, the code and the columns as they are."""
        if event.type() != QEvent.Type.Wheel or not event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            return super().eventFilter(obj, event)
        self._wheel += event.angleDelta().y()
        steps = int(self._wheel / 120)
        self._wheel -= steps * 120
        self._set_size(self._size + steps)
        return True

    def showEvent(self, event) -> None:  # noqa: N802
        if event.spontaneous():
            super().showEvent(event)
            return
        # Always over its opener: a guide of another length left the remembered place.
        opener = self.parentWidget()
        screen = (opener or self).screen().availableGeometry()
        self._fit_height(screen)
        super().showEvent(event)
        self._center_on(opener.window().frameGeometry().center() if opener else screen.center(), screen)

    def _center_on(self, middle: QPoint, screen: QRect) -> None:
        """Keeps the whole window on the screen."""
        frame = self.frameGeometry()
        frame.moveCenter(middle)
        frame.moveBottomRight(QPoint(min(frame.right(), screen.right()), min(frame.bottom(), screen.bottom())))
        frame.moveTopLeft(QPoint(max(frame.left(), screen.left()), max(frame.top(), screen.top())))
        self.move(frame.topLeft())

    def _fit_height(self, screen: QRect) -> None:
        """Every guide has its own length, so the height follows the text; the width is kept."""
        tallest = min(_MAX_HEIGHT, screen.height() * 85 // 100)
        # Measured at the full height, where no scroll bar narrows the text.
        self.resize(self.width(), tallest)
        self.layout().activate()
        text = ceil(self.body.document().size().height())
        self.resize(self.width(), min(tallest, tallest - self.body.viewport().height() + text))
