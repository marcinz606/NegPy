"""The ⓘ in a section header and the guide it renders out of docs/USER_GUIDE.md."""

import re
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from PyQt6.QtCore import QEvent, QPoint, QPointF, QRect, QSize, Qt
from PyQt6.QtGui import QColor, QFont, QIcon, QTextCursor, QTextDocument, QTextTable, QWheelEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QPushButton, QWidget

from negpy.desktop.view.styles.fonts import mono_font_family
from negpy.desktop.view.styles.templates import guide_button, set_line_height
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets import section_help_dialog as shd
from negpy.desktop.view.widgets.collapsible import CollapsibleSection
from negpy.desktop.view.widgets.section_help_dialog import SectionHelpDialog, _guides, guide_markdown, has_guide
from tests.conftest import FakeRepo

# Every section make_section builds, plus the strip-preview dialog's own ⓘ. A key here with
# no marker in the doc silently drops that ⓘ, which nothing else would catch;
# tests/test_section_guides.py checks the reverse direction against the live call sites.
GUIDED_KEYS = (
    "basic",
    "analysis",
    "favourites",
    "presets",
    "work_prints",
    "edit_history",
    "film",
    "assembly",
    "sensor",
    "fade",
    "demosaic",
    "baseline",
    "process",
    "geometry",
    "autocrop",
    "optics",
    "color",
    "tone",
    "paper",
    "local",
    "lab",
    "altproc",
    "toning",
    "retouch",
    "finish",
    "phone_preview",
    "nfr_roll",
    "library",
    "frames",
    "export_presets",
    "export_alongside",
    "contact_sheet",
    "soft_proof",
    "metadata_gear",
    "metadata_capture",
    "assign_capture_times",
    "metadata_process",
    "metadata_scanning",
    "metadata_preview",
    "gear_items",
    "gear_presets",
    "scan_source",
    "scan_device",
    "scan_quality",
    "scan_framing",
    "scan_camera",
    "scan_light",
    "scan_output",
    "scan_strip",
)


def test_every_panel_key_resolves_to_a_guide() -> None:
    assert set(_guides()) == set(GUIDED_KEYS)
    for key in GUIDED_KEYS:
        assert has_guide(key), f"no <!-- panel:{key} --> marker above a heading in USER_GUIDE.md"


def test_a_slice_stops_at_the_next_section() -> None:
    """Slices end at the next same-or-higher heading, so a panel can't show its neighbour's
    controls; the #### topics inside §3 are deeper and must stay in. Roll Analysis is
    legitimately part of "process" now (one merged Normalization card), not a neighbour
    bleeding in -- "Presets", its actual next-heading neighbour, is the boundary to check."""
    assert "Presets" not in guide_markdown("process")
    assert "Setup tab" not in guide_markdown("analysis")
    assert "step wedge" in guide_markdown("analysis")


def test_cross_doc_links_are_flattened_to_their_text() -> None:
    """Qt paints anchors in the app's accent red, unreadable at body size, and the modal has
    nowhere to navigate to anyway."""
    # The CROSSTALK.md links live in the Calibration section, which owns the crosstalk
    # matrix; Process only cross-references it in prose.
    sensor = guide_markdown("sensor")

    assert "CROSSTALK.md" in sensor
    for key in ("sensor", "process"):
        assert "](" not in guide_markdown(key), f"unflattened link in the {key} guide"


def test_the_analysis_guide_still_covers_every_read_out() -> None:
    """One topic per widget stacked in the Analysis section; a dropped topic leaves that
    part of the panel unexplained with nothing else in the UI to explain it."""
    text = guide_markdown("analysis")

    for topic in ("Curve", "histogram", "**Log**", "Clipping", "step wedge", "zone strip", "Readouts"):
        assert topic in text, f"the guide never mentions {topic!r}"


@pytest.mark.parametrize("key", GUIDED_KEYS)
def test_the_dialog_renders_markdown_for_every_panel(key: str) -> None:
    dlg = SectionHelpDialog(key, key.title())
    text = dlg.body.toPlainText()

    assert text.strip()
    assert "###" not in text, "markdown syntax leaked into the rendered body"


def test_a_guide_table_draws_its_grid_in_the_card_edge_color() -> None:
    dlg = SectionHelpDialog("frames", "Film Strip")
    tables = [t for t in tables_of(dlg) if t.format().border()]

    assert tables
    assert {t.format().borderBrush().color().name() for t in tables} == {QColor(THEME.border_primary).name()}


@pytest.fixture
def opened(monkeypatch):
    """Opens a guide the way the ⓘ does, without the app's modal loop."""
    dialogs = []

    def _open(key: str, repo=None, parent: QWidget | None = None) -> SectionHelpDialog:
        dlg = SectionHelpDialog(key, key.title(), parent, repo=repo)
        dlg.setModal(False)
        dlg.show()
        QApplication.processEvents()
        dialogs.append(dlg)
        return dlg

    # A laptop's screen: the offscreen one is smaller than the guide's window.
    monkeypatch.setattr(shd.SectionHelpDialog, "screen", lambda _self: SimpleNamespace(availableGeometry=lambda: QRect(0, 0, 1440, 860)))
    yield _open
    for dlg in dialogs:
        dlg.close()
        dlg.deleteLater()


def test_a_guide_opens_as_tall_as_its_text(opened) -> None:
    short, longest = opened("scan_source"), opened("frames")
    assert short.height() < 300
    assert not short.body.verticalScrollBar().isVisible()
    assert longest.height() == 860 * 85 // 100
    assert longest.body.verticalScrollBar().isVisible()


def test_a_guide_keeps_its_width_and_stays_on_the_screen(opened) -> None:
    repo = FakeRepo()
    first = opened("scan_source", repo)
    first.setGeometry(50, 550, 700, 140)
    first.close()
    again = opened("tone", repo)
    assert again.width() == 700
    assert again.geometry().bottom() <= 860


def tables_of(dlg: SectionHelpDialog) -> list[QTextTable]:
    return [f for f in dlg.body.document().rootFrame().childFrames() if isinstance(f, QTextTable)]


def rows_of(dlg: SectionHelpDialog) -> dict[str, tuple[QTextTable, int]]:
    """Each row of a guide's lists by the first line in it."""
    rows = {}
    for table in tables_of(dlg):
        if not table.format().border():
            rows |= {table.cellAt(row, 0).firstCursorPosition().block().text(): (table, row) for row in range(table.rows())}
    return rows


def cell_text(cell) -> str:
    cursor = cell.firstCursorPosition()
    cursor.setPosition(cell.lastCursorPosition().position(), QTextCursor.MoveMode.KeepAnchor)
    return cursor.selection().toPlainText()


# Its own words, so that an edit of the user guide leaves these tests alone.
SAMPLE = "Brightness and contrast.\n\n*   **Test Strip** (`Shift+T`): a grid of versions. `Esc` closes it.\n*   **Grade** (fold): contrast."


def test_a_named_item_is_a_row_with_the_name_and_its_note_on_the_left(monkeypatch) -> None:
    monkeypatch.setattr(shd.sys, "platform", "win32")
    monkeypatch.setattr(shd, "guide_markdown", lambda _key: SAMPLE)
    dlg = SectionHelpDialog("tone", "Tone")
    rows = rows_of(dlg)
    table, row = rows["Test Strip"]
    assert cell_text(table.cellAt(row, 0)) == "Test Strip\nShift+T"
    assert cell_text(table.cellAt(row, 1)) == "A grid of versions. Esc closes it."
    note = dlg.body.document().find("Shift+T")
    assert note.charFormat().fontFamilies() == [mono_font_family()]
    assert note.charFormat().foreground().color() == QColor(THEME.text_hint)


def test_a_nested_item_is_indented_and_lighter_than_its_parent() -> None:
    dlg = SectionHelpDialog("tone", "Tone")
    rows = rows_of(dlg)

    def look(name: str) -> tuple[float, bool]:
        table, row = rows[name]
        cursor = table.cellAt(row, 0).firstCursorPosition()
        cursor.movePosition(QTextCursor.MoveOperation.NextCharacter)
        return cursor.blockFormat().leftMargin(), cursor.charFormat().fontWeight() > QFont.Weight.Normal

    assert look("Printing Aids") == (0, True)
    assert look("Preflash") == (THEME.space_xl, False)


def test_an_item_without_a_name_runs_across_both_columns() -> None:
    dlg = SectionHelpDialog("library", "Library")
    rows = rows_of(dlg)
    table, row = rows["Click a roll to see its facts and a few photos above the list. Double-click it (or press Enter) to open it."]
    assert table.cellAt(row, 0).columnSpan() == 2


def test_two_names_in_one_break_at_the_slash_when_they_are_long() -> None:
    dlg = SectionHelpDialog("tone", "Tone")
    names = [cell_text(table.cellAt(row, 0)).replace("\u2028", "\n") for table, row in rows_of(dlg).values()]
    assert "Shadows Density /\nHighlights Density\nfold under Print Density" in names
    assert "Global / R / G / B" in names


def test_a_long_name_keeps_clear_of_the_text_beside_it(opened) -> None:
    dlg = opened("scan_quality")
    layout = dlg.body.document().documentLayout()
    for table, row in rows_of(dlg).values():
        if table.cellAt(row, 0).columnSpan() == 2 or not cell_text(table.cellAt(row, 1)):
            continue
        name, text = (table.cellAt(row, column).firstCursorPosition().block() for column in range(2))
        right = layout.blockBoundingRect(name).left() + max(
            name.layout().lineAt(i).naturalTextRect().right() for i in range(name.layout().lineCount())
        )
        assert right + THEME.space_xl <= layout.blockBoundingRect(text).left(), name.text()


@pytest.mark.parametrize("locale", ["en", "de", "it", "ja", "ko", "nb", "zh_CN"])
def test_the_columns_keep_every_word_of_every_guide(locale: str) -> None:
    def words(doc: QTextDocument) -> str:
        return re.sub(r"[\W_]+", "", doc.toPlainText()).lower()

    for key, markdown in shd._localized_guides(locale).items():
        whole, laid_out = QTextDocument(), QTextDocument()
        whole.setMarkdown(markdown)
        shd._fill(laid_out, markdown)
        assert words(laid_out) == words(whole), key


def test_a_guide_has_space_between_its_parts_and_rows() -> None:
    """Qt's markdown importer leaves it out, and next to a table it leaves out the margins of the text."""
    dlg = SectionHelpDialog("process", "Metering")
    (table,) = tables_of(dlg)
    assert table.format().topMargin() > 0 and table.format().bottomMargin() > 0
    paddings = [table.cellAt(row, 0).format().toTableCellFormat().topPadding() for row in range(table.rows())]
    assert paddings[0] == 0 and min(paddings[1:]) > 0
    paragraph, cell = dlg.body.document().begin(), table.cellAt(0, 1).firstCursorPosition().block()
    assert paragraph.blockFormat().lineHeight() > 100 and cell.blockFormat().lineHeight() > 100


def test_a_long_guide_opens_at_its_start(opened) -> None:
    assert opened("frames").body.verticalScrollBar().value() == 0


def test_the_close_button_is_quiet_and_still_answers_enter() -> None:
    dlg = SectionHelpDialog("tone", "Tone")
    (close,) = dlg.findChildren(QPushButton)
    assert close.isDefault() and not close.property("primary")


def test_lines_are_spaced_by_their_letters_not_by_the_space_a_font_adds() -> None:
    def spacing(leading: float) -> float:
        doc = QTextDocument("Words")
        line = SimpleNamespace(leading=lambda: leading, height=lambda: 16.0)
        layout = SimpleNamespace(beginLayout=lambda: None, createLine=lambda: line, endLayout=lambda: None)
        with patch("negpy.desktop.view.styles.templates.QTextLayout", lambda *_args: layout):
            set_line_height(doc, 125)
        return doc.begin().blockFormat().lineHeight()

    assert spacing(0.0) == 125
    assert spacing(1.6) == pytest.approx(113.6, abs=0.1)
    assert spacing(6.0) == 100


def test_the_info_button_lights_up_under_the_pointer() -> None:
    def brightness(btn) -> int:
        image = btn.icon().pixmap(32, 32).toImage()
        return max(QColor(image.pixel(x, y)).lightness() for x in range(image.width()) for y in range(image.height()))

    btn = guide_button("Open the guide")
    rest = brightness(btn)
    QApplication.sendEvent(btn, QEvent(QEvent.Type.Enter))
    assert brightness(btn) > rest
    QApplication.sendEvent(btn, QEvent(QEvent.Type.Leave))
    assert brightness(btn) == rest


def test_the_info_button_of_a_grayed_card_is_dim() -> None:
    btn = guide_button("Open the guide")
    colors = [
        QColor(btn.icon().pixmap(QSize(32, 32), mode).toImage().pixel(4, 16)).lightness()
        for mode in (QIcon.Mode.Normal, QIcon.Mode.Disabled)
    ]
    assert colors[1] < colors[0]


def test_a_guide_fits_the_screen_its_window_is_on(monkeypatch) -> None:
    """A dialog moves over its parent only after its height is set."""
    parent = QWidget()
    monkeypatch.setattr(parent, "screen", lambda: SimpleNamespace(availableGeometry=lambda: QRect(0, 0, 1024, 600)), raising=False)
    dlg = SectionHelpDialog("frames", "Film Strip", parent)
    dlg.setModal(False)
    dlg.show()
    assert dlg.height() == 510
    dlg.close()


def test_the_info_button_is_opt_in() -> None:
    """CollapsibleSection also backs the Export and Metadata sections, which have no guide."""
    assert CollapsibleSection("Plain").info_btn is None
    assert CollapsibleSection("Analysis", info=True).info_btn is not None


def test_expanded_section_does_not_show_orphan_content(top_level_show_spy) -> None:
    CollapsibleSection("Analysis", expanded=True)

    assert top_level_show_spy.events == []


def test_the_guide_is_parented_to_the_section_not_the_panel() -> None:
    """Qt centres a dialog on parent.window(). ControlsPanel is never added to a layout —
    only its pages are — so as the parent it centres the guide on a phantom window at 0,0
    and the guide opens in the screen corner. The section is in the tree."""
    from negpy.desktop.view.widgets import section_help_dialog as shd
    from negpy.desktop.view.widgets.collapsible import make_section

    repo = SimpleNamespace(get_global_setting=lambda _k: None, save_global_setting=lambda _k, _v: None)
    parents: list[object] = []
    with patch.object(shd, "SectionHelpDialog", lambda k, t, parent, repo=None: parents.append(parent) or MagicMock()):
        section = make_section(repo, "Analysis", "analysis", QWidget(), "ph.chart-bar", True)
        section.info_requested.emit()

    assert parents == [section]


def test_clicking_info_asks_for_help_without_collapsing_the_section() -> None:
    """The button is nested inside the header's toggle button, so a click that leaked
    through would fold the panel shut behind the dialog."""
    section = CollapsibleSection("Analysis", expanded=True, info=True)
    section.show()
    requests: list[int] = []
    section.info_requested.connect(lambda: requests.append(1))

    assert section.info_btn is not None
    QTest.mouseClick(section.info_btn, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(10, 10))

    assert requests == [1]
    assert section.toggle_button.isChecked()


@pytest.mark.parametrize("key", GUIDED_KEYS)
def test_a_panel_guide_stays_short(key: str) -> None:
    """The ⓘ opens over the work: a panel that grows past one screen of reading is skipped."""
    words = re.findall(r"[^\W\d_][\w'’-]*", guide_markdown(key))
    assert len(words) <= 350, f"panel:{key} has {len(words)} words; cut it, the full detail belongs in docs/PIPELINE.md"


@pytest.mark.parametrize(
    ("platform", "keys"),
    [("darwin", "Hold ⌘ or ⌥, press ⇧⌘S, ⇧T, ⇧Z, `Esc`"), ("win32", None)],
)
def test_a_guide_names_the_keys_of_the_platform(monkeypatch, platform, keys):
    written = "Hold `Ctrl` or `Alt`, press `Ctrl+Shift+S`, `Shift+T`, `Maiusc+Z`, `Esc`"
    monkeypatch.setattr(shd.sys, "platform", platform)
    monkeypatch.setattr(shd, "display_key", lambda key: key.replace("Ctrl+Shift+", "⇧⌘").replace("Shift+", "⇧").replace("Alt", "⌥"))
    assert shd._platform_keys(written) == (keys or written)


@pytest.mark.parametrize("locale", ["en", "de", "it", "ja", "ko", "nb", "zh_CN"])
def test_a_guide_names_no_section_number(locale):
    guides = {key: shd._SECTION_NUMBER.sub("", text) for key, text in shd._localized_guides(locale).items()}
    assert not [key for key, text in guides.items() if "§" in text or "( " in text or "()" in text]


def test_a_section_number_leaves_the_words_around_it_whole():
    def strip(text: str) -> str:
        return shd._SECTION_NUMBER.sub("", text)

    assert strip("the **Metering** card (§10.3).") == "the **Metering** card."
    assert strip("(Calibration, §10.7).") == "(Calibration)."
    assert strip("（见校准，§10.7）。") == "（见校准）。"
    assert strip("스캔에 씁니다(보정, §10.7 참고).") == "스캔에 씁니다(보정 참고)."


def test_a_list_sits_closer_to_the_line_that_introduces_it(qapp):
    def above(lead: str) -> float:
        doc = QTextDocument()
        shd._fill(doc, f"{lead}\n\n- **Auto**: sets it\n")
        return next(f for f in doc.rootFrame().childFrames()).format().topMargin()

    assert above("The row holds:") == above("行の内容：") == above("### Row") == THEME.space_lg
    assert above("The row holds buttons.") == THEME.space_2xl


def test_a_guide_window_says_what_it_is_and_stays_readable(opened):
    dlg = opened("tone")
    assert dlg.windowTitle() == "Tone Guide"
    assert dlg.body.accessibleName() == "Reading the Tone Panel"
    dlg.resize(100, 300)
    assert dlg.width() == shd._MIN_WIDTH


def test_a_width_remembered_from_before_the_limit_is_widened(opened):
    repo = FakeRepo()
    first = opened("tone", repo)
    first.setMinimumWidth(0)
    first.resize(300, 300)
    first.close()
    assert opened("tone", repo).width() == shd._MIN_WIDTH


def test_a_guide_window_leaves_section_numbers_out(opened):
    assert "§" in guide_markdown("geometry")
    assert "§" not in opened("geometry").body.toPlainText()


def test_the_steps_between_rows_and_around_a_list(qapp):
    doc = QTextDocument()
    shd._fill(doc, "Lead.\n\n- **Aa**: one\n- **Bb**: two\n  - **Cc**: three\n  - **Dd**: four\n")
    shd._typeset(doc)
    doc.setTextWidth(700)

    def top(text: str) -> float:
        return doc.documentLayout().blockBoundingRect(doc.find(text).block()).top()

    entries, nested = top("Bb") - top("Aa"), top("Dd") - top("Cc")
    assert entries - nested == pytest.approx(THEME.space_xl - THEME.space_md, abs=1)


@pytest.fixture
def main_window(qapp, monkeypatch):
    """A window on a large screen, and the card in it that a guide opens from."""
    win = QWidget()
    card = QWidget(win)
    monkeypatch.setattr(card, "screen", lambda: SimpleNamespace(availableGeometry=lambda: QRect(0, 0, 2000, 1300)), raising=False)
    win.setGeometry(300, 150, 1400, 1000)
    win.show()
    QApplication.processEvents()
    yield win, card
    win.close()


def test_every_guide_opens_centered_on_its_window(opened, main_window):
    win, card = main_window
    repo = FakeRepo()
    for key in ("scan_source", "frames", "tone", "scan_source"):
        dlg = opened(key, repo, card)
        off = dlg.frameGeometry().center() - win.frameGeometry().center()
        assert max(abs(off.x()), abs(off.y())) <= 1, key
        dlg.move(40, 60)
        dlg.close()


@pytest.mark.parametrize(("left", "top"), [(300, -500), (300, 900), (-1000, 150), (1700, 150)])
def test_a_guide_stays_on_the_screen_when_its_window_reaches_past_it(opened, main_window, left, top):
    win, card = main_window
    win.move(left, top)
    assert QRect(0, 0, 2000, 1300).contains(opened("frames", None, card).frameGeometry())


def text_size(dlg: SectionHelpDialog, words: str) -> int:
    cursor = dlg.body.document().find(words)
    layout_font = cursor.charFormat().font().resolve(dlg.body.document().defaultFont())
    return layout_font.pixelSize()


def press(dlg: SectionHelpDialog, key: Qt.Key, modifiers=Qt.KeyboardModifier.ControlModifier) -> None:
    dlg.activateWindow()
    dlg.body.setFocus()
    QTest.keyClick(dlg.body, key, modifiers)
    QApplication.processEvents()


def test_the_keys_for_larger_and_smaller_resize_every_text(opened, monkeypatch):
    monkeypatch.setattr(shd, "guide_markdown", lambda _key: SAMPLE)
    dlg = opened("tone")
    normal = THEME.font_size_base

    def sizes() -> tuple[int, int, int]:
        return text_size(dlg, "Test Strip"), text_size(dlg, "fold"), text_size(dlg, "Esc")

    assert sizes() == (normal, normal - 1, normal - 1)
    press(dlg, Qt.Key.Key_Equal)
    press(dlg, Qt.Key.Key_Plus)
    assert sizes() == (normal + 2, normal + 1, normal + 1)
    assert f"font-size: {round(THEME.font_size_title * (normal + 2) / normal)}px" in dlg._heading.styleSheet()
    press(dlg, Qt.Key.Key_Minus)
    assert sizes() == (normal + 1, normal, normal)
    press(dlg, Qt.Key.Key_0)
    assert sizes() == (normal, normal - 1, normal - 1)


def test_the_text_size_has_limits_and_every_guide_keeps_it(opened):
    repo = FakeRepo()
    dlg = opened("tone", repo)
    for _ in range(12):
        press(dlg, Qt.Key.Key_Plus)
    assert text_size(dlg, "Print Density") == shd._LARGEST
    assert dlg.minimumWidth() <= shd._WIDTH
    dlg.close()
    other = opened("frames", repo)
    assert text_size(other, "Roll Settings") == shd._LARGEST
    for _ in range(12):
        press(other, Qt.Key.Key_Minus)
    assert text_size(other, "Roll Settings") == shd._SMALLEST


@pytest.mark.parametrize("stored", [500, -3, "large"])
def test_a_stored_text_size_that_makes_no_sense_is_not_used(opened, stored):
    dlg = opened("tone", FakeRepo(**{shd._SIZE_SETTING: stored}))
    assert shd._SMALLEST <= text_size(dlg, "Print Density") <= shd._LARGEST


def test_a_new_text_size_keeps_the_middle_of_the_window_and_the_place_in_the_text(opened, main_window):
    dlg = opened("scan_source", None, main_window[1])
    middle, height = dlg.frameGeometry().center(), dlg.height()
    for _ in range(4):
        press(dlg, Qt.Key.Key_Plus)
    assert dlg.height() > height
    assert (dlg.frameGeometry().center() - middle).manhattanLength() <= 2
    dlg.close()

    long = opened("frames", None, main_window[1])
    bar = long.body.verticalScrollBar()
    bar.setValue(bar.maximum() // 2)
    press(long, Qt.Key.Key_Plus)
    assert bar.value() / bar.maximum() == pytest.approx(0.5, abs=0.02)


def test_the_wheel_with_the_command_key_steps_the_size_and_alone_scrolls(opened):
    dlg = opened("frames")
    view = dlg.body.viewport()

    def turn(modifiers, delta: int) -> None:
        at = QPointF(view.rect().center())
        QApplication.sendEvent(
            view,
            QWheelEvent(
                at,
                view.mapToGlobal(at),
                QPoint(),
                QPoint(0, delta),
                Qt.MouseButton.NoButton,
                modifiers,
                Qt.ScrollPhase.NoScrollPhase,
                False,
            ),
        )

    normal = THEME.font_size_base
    turn(Qt.KeyboardModifier.NoModifier, -120)
    assert dlg.body.verticalScrollBar().value() > 0
    assert text_size(dlg, "Roll Settings") == normal
    turn(Qt.KeyboardModifier.ControlModifier, 60)
    assert text_size(dlg, "Roll Settings") == normal
    turn(Qt.KeyboardModifier.ControlModifier, 60)
    assert (text_size(dlg, "Roll Settings"), text_size(dlg, "the tag")) == (normal + 1, normal)


def test_the_column_of_names_grows_with_the_text(qapp):
    def column(size: int) -> float:
        doc = QTextDocument()
        shd._fill(doc, "- **A name so long that it needs two lines**: text\n", size)
        table = next(f for f in doc.rootFrame().childFrames())
        return table.format().columnWidthConstraints()[0].rawValue() - shd._GUTTER

    assert column(THEME.font_size_base) == shd._NAMES_WIDTH
    assert column(shd._LARGEST) == shd._NAMES_WIDTH * shd._LARGEST // THEME.font_size_base


def test_a_new_text_size_leaves_the_window_on_the_screen_it_was_moved_to(opened, main_window, monkeypatch):
    dlg = opened("scan_source", None, main_window[1])
    beside = SimpleNamespace(availableGeometry=lambda: QRect(2000, 0, 1440, 860))
    monkeypatch.setattr(shd.SectionHelpDialog, "screen", lambda _self: beside)
    dlg.move(2200, 300)
    press(dlg, Qt.Key.Key_Plus)
    assert dlg.frameGeometry().left() == pytest.approx(2200, abs=2)
