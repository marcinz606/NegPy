"""The app's own tooltip window: what it reads from a toolTip(), where it opens, and when it goes."""

import html
from dataclasses import replace

import pytest
from PyQt6 import sip
from PyQt6.QtCore import QEvent, QPoint, QPointF, QRect, QSize, Qt
from PyQt6.QtGui import QColor, QFontMetricsF, QGuiApplication, QHelpEvent, QKeyEvent, QMouseEvent, QWheelEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget, QMenu, QPushButton, QTableWidget, QWidget

from negpy.desktop.main import AppEventFilter
from negpy.desktop.view.shortcut_registry import tooltip_with_shortcut
from negpy.desktop.view.styles.templates import StatusStrip, wrap_tooltip
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets import capture_strip, tooltip
from negpy.desktop.view.widgets.capture_strip import CaptureStrip
from negpy.desktop.view.widgets.elided_label import ElidedLabel
from negpy.desktop.view.widgets.panel_tab import PanelTab
from negpy.desktop.view.widgets.segmented_choice import SegmentedChoice
from negpy.desktop.view.widgets.sliders import CompactSlider
from negpy.desktop.view.widgets.tooltip import GAP, MAX_TEXT_WIDTH, Tip, place, read_tip

SCREEN = QRect(0, 0, 1000, 700)


@pytest.fixture
def tips(qapp, monkeypatch):
    # Offscreen windows have no NSWindow to color.
    monkeypatch.setattr("negpy.desktop.view.mac_window.paint_window_background", lambda _widget: None)
    guard = AppEventFilter(qapp)
    qapp.installEventFilter(guard)
    yield guard._tooltips
    guard._tooltips.dismiss()
    qapp.removeEventFilter(guard)


@pytest.fixture
def window(qapp):
    win = QWidget()
    QHBoxLayout(win)
    win.resize(400, 200)
    yield win
    if not sip.isdeleted(win):
        win.close()
        win.deleteLater()


def add(win: QWidget, widget: QWidget, tip: str = "") -> QWidget:
    win.layout().addWidget(widget)
    if tip:
        widget.setToolTip(tip)
    win.show()
    QApplication.processEvents()
    return widget


def two_segments(first: str, second: str) -> SegmentedChoice:
    choice = SegmentedChoice((("ph.sun", "Warm"), ("ph.snowflake", "Cold")), "")
    choice.set_choice_tooltip(0, first)
    choice.set_choice_tooltip(1, second)
    return choice


def rest_on(widget: QWidget, at: QPoint | None = None) -> bool:
    """The event Qt sends once the pointer has rested on a widget; True when something answered it."""
    at = at or widget.rect().center()
    return QApplication.sendEvent(widget, QHelpEvent(QEvent.Type.ToolTip, at, widget.mapToGlobal(at)))


def box_on_screen(tips) -> QRect:
    edge = tooltip.SHADOW
    return tips._window.geometry().adjusted(edge, edge, -edge, -edge)


def shown(tips) -> Tip | None:
    return tips._shown[0] if tips._window is not None and not sip.isdeleted(tips._window) and tips._window.isVisible() else None


# --- reading a tooltip ---


def test_a_name_before_a_colon_becomes_the_first_line():
    assert read_tip("Test Strip: show a grid of versions") == Tip("Test Strip", "Show a grid of versions")
    assert read_tip("テストストリップ：版のグリッド") == Tip("テストストリップ", "版のグリッド")


def test_keys_and_the_reset_hint_are_read_from_a_slider():
    slider = CompactSlider("Density", 0.0, 4.0, 1.0)
    slider.setToolTip(tooltip_with_shortcut("Print brightness; lower is brighter", ["density_up", "density_down"]))
    tip = read_tip(slider.toolTip())
    assert tip.body == "Print brightness; lower is brighter"
    assert len(tip.keys) == 2 and all(tip.keys)
    assert tip.hint == "Double-click the handle to reset"


@pytest.mark.parametrize(
    "text",
    [
        "/Users/me/Paris : London/001.tif",
        "Drops the frame. Note: it stays on disk",
        "A sentence that runs on for much longer than a name does: then more",
        "ファイル名のパターン。例：{date}",
        "Tone: Print Density, Snap\nLab: Sharpening",
        "Contrast in the shadows only (Darkroom: Shadows Grade).",
        "仅暗部的对比度（暗房：暗部反差等级）。",
    ],
)
def test_a_text_without_a_name_stays_whole(text):
    assert read_tip(text) == Tip("", html.escape(text).replace("\n", "<br>"))


def test_the_users_own_words_have_no_name():
    assert read_tip("Paris: London", named=False) == Tip("", "Paris: London")


@pytest.mark.parametrize(
    ("body", "read"),
    [
        ("orange-masked negative", "Orange-masked negative"),
        ("keep it.", "Keep it."),
        ("dsc_0001.tif", "dsc_0001.tif"),
        ("roll.tif", "roll.tif"),
        ("iPhone photos", "iPhone photos"),
    ],
)
def test_only_a_plain_first_word_takes_a_capital(body, read):
    assert read_tip(f"Name: {body}").body == read


def test_line_breaks_and_special_characters_survive():
    assert read_tip("a < b\nc & d").body == "a &lt; b<br>c &amp; d"


def test_a_tip_that_repeats_its_control_is_empty():
    assert not read_tip("Export", "Export")
    assert read_tip("Export: write the files", "Export") == Tip("", "Write the files")
    assert read_tip(tooltip_with_shortcut("Undo", "undo"), "Undo").keys


def test_every_key_of_a_shortcut_tooltip_is_read():
    """The keys are read back out of the markup, so a change to it must not lose them silently."""
    tip = read_tip(wrap_tooltip(tooltip_with_shortcut("Undo", "undo")))
    assert tip.body == "Undo" and len(tip.keys) == 1


# --- its place ---


def test_it_opens_under_its_control_and_centered():
    assert place(QSize(100, 40), QRect(400, 100, 20, 20), QPoint(410, 110), SCREEN) == QPoint(359, 120 + GAP)


def test_it_opens_above_where_the_screen_ends():
    at = place(QSize(100, 40), QRect(400, 670, 20, 20), QPoint(410, 680), SCREEN)
    assert at.y() + 40 == 670 - GAP


def test_it_never_leaves_the_screen():
    for x in (0, 980):
        at = place(QSize(300, 40), QRect(x, 100, 20, 20), QPoint(x + 10, 110), SCREEN)
        assert SCREEN.contains(QRect(at, QSize(300, 40)))


def test_on_a_photo_or_a_chart_it_stays_at_the_pointer():
    at = place(QSize(100, 40), QRect(0, 0, 900, 600), QPoint(300, 200), SCREEN)
    assert at.x() == 250 and 200 < at.y() < 240


def test_at_a_wide_control_it_follows_the_pointer():
    assert place(QSize(100, 40), QRect(0, 100, 900, 24), QPoint(700, 110), SCREEN).x() == 650


def test_a_menu_row_gets_it_at_its_side():
    row = QRect(400, 100, 150, 24)
    assert place(QSize(200, 40), row, QPoint(450, 110), SCREEN, beside=True) == QPoint(550 + GAP, 100)
    row = QRect(840, 100, 150, 24)
    assert place(QSize(200, 40), row, QPoint(850, 110), SCREEN, beside=True).x() == 840 - GAP - 200


# --- its look ---


def test_every_control_gets_the_same_look(tips, window):
    """Qt's own tooltip takes the style sheet of the widget under the pointer."""
    faces = []
    for sheet in ("", "font-size: 30px; color: red; background: blue;", "* { color: lime; border: 4px solid lime; }"):
        label = add(window, QLabel("x"), "The same words")
        label.setStyleSheet(sheet)
        rest_on(label)
        faces.append(tips._window._face.toImage())
    assert faces[0] == faces[1] == faces[2]


def test_the_last_line_never_holds_one_word(qapp):
    def lines(text: str, fitted: bool) -> list[float]:
        doc = tooltip._document(text)
        doc.setTextWidth(MAX_TEXT_WIDTH)
        if fitted:
            tooltip._fit(doc, MAX_TEXT_WIDTH)
        doc.size()  # lays the text out
        layout = doc.begin().layout()
        return [layout.lineAt(i).naturalTextWidth() for i in range(layout.lineCount())]

    text = "grain"
    while len(lines(text, fitted=False)) == 1:
        text += " grain"
    plain, fitted = lines(text, fitted=False), lines(text, fitted=True)
    assert plain[1] < 0.3 * plain[0]
    assert len(fitted) == 2 and fitted[1] > 0.7 * fitted[0]


def test_a_path_without_spaces_wraps_inside_the_box(qapp):
    doc = tooltip._document("/Volumes/" + "x" * 300)
    tooltip._fit(doc, MAX_TEXT_WIDTH)
    assert doc.idealWidth() <= MAX_TEXT_WIDTH + 1


def test_a_tip_of_keys_only_can_be_drawn(qapp):
    assert not tooltip._draw(Tip(keys=("⌘Z",)), 2.0).isNull()


def test_name_keys_and_hint_are_all_drawn(qapp):
    whole = Tip("Name", "Words", ("Q",), "Hint")
    faces = [tooltip._draw(replace(whole, **gone), 1.0).toImage() for gone in ({}, {"name": ""}, {"body": ""}, {"keys": ()}, {"hint": ""})]
    assert all(face != faces[0] for face in faces[1:])
    assert tooltip._draw(Tip(keys=("i",)), 1.0).toImage() != tooltip._draw(Tip(keys=("l",)), 1.0).toImage()


def test_the_space_above_and_below_the_text_is_the_same(qapp):
    image = tooltip._draw(Tip(body="xxxx"), 1.0).toImage()
    middle = range(tooltip.SHADOW + 12, image.width() - tooltip.SHADOW - 12)
    lit = [y for y in range(image.height()) if any(image.pixelColor(x, y).lightness() > 150 for x in middle)]
    metrics = QFontMetricsF(tooltip._font())
    above = lit[0] - tooltip.SHADOW - (metrics.ascent() - metrics.xHeight())
    below = image.height() - tooltip.SHADOW - 1 - lit[-1] - metrics.descent()
    assert abs(above - below) <= 2


def test_without_a_compositor_the_box_has_no_black_margin(tips, window, monkeypatch):
    monkeypatch.setattr(QGuiApplication, "platformName", staticmethod(lambda: "xcb"))
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    rest_on(add(window, QPushButton("x"), "Words"))
    box = tips._window.rect().adjusted(tooltip.SHADOW, tooltip.SHADOW, -tooltip.SHADOW, -tooltip.SHADOW)
    assert box.adjusted(-1, -1, 1, 1).contains(tips._window.mask().boundingRect())


# --- which part of a widget it is about ---


def test_a_segment_shows_its_own_tip(tips, window):
    choice = add(window, two_segments("Toward red", "Toward blue"))
    rest_on(choice, QPoint(5, 5))
    assert shown(tips).body == "Toward red"
    rest_on(choice, QPoint(choice.width() - 5, 5))
    assert shown(tips).body == "Toward blue"


def test_the_ends_of_a_slider_show_their_own_tip(tips, window):
    slider = add(window, CompactSlider("Density", 0.0, 4.0, 1.0))
    groove = slider.slider
    middle = groove.height() // 2
    rest_on(groove, QPoint(2, middle))
    less = shown(tips).body
    rest_on(groove, QPoint(groove.width() - 2, middle))
    more = shown(tips).body
    rest_on(groove, QPoint(groove.width() // 2, middle))
    assert len({less, more, shown(tips).name + shown(tips).body}) == 3


def test_a_cut_label_shows_its_full_text_and_a_whole_one_nothing(tips, window):
    label = add(window, ElidedLabel("Paris: a file name that does not fit in its box.tif"))
    label.setFixedWidth(60)
    QApplication.processEvents()
    rest_on(label)
    assert shown(tips) == Tip("", "Paris: a file name that does not fit in its box.tif")
    tips.dismiss()
    label.setFixedWidth(390)
    QApplication.processEvents()
    rest_on(label)
    assert shown(tips) is None


def test_a_list_row_shows_the_tip_of_its_item(tips, window):
    rows = add(window, QListWidget())
    rows.addItems(["one", "two", "three"])
    rows.item(2).setToolTip("Paris: london")
    rows.item(1).setToolTip("The second")
    assert rest_on(rows.viewport(), rows.visualItemRect(rows.item(1)).center())
    assert shown(tips).body == "The second"
    rest_on(rows.viewport(), rows.visualItemRect(rows.item(2)).center())
    assert shown(tips) == Tip("", "Paris: london")
    tips.dismiss()
    rest_on(rows.viewport(), rows.visualItemRect(rows.item(0)).center())
    assert shown(tips) is None


def test_a_menu_row_shows_a_tip_only_when_it_has_one(tips, window):
    add(window, QLabel("x"))
    menu = QMenu(window)
    menu.setToolTipsVisible(True)
    plain, explained = menu.addAction("Black && &White…"), menu.addAction("Unload")
    explained.setToolTip("Takes the frames out of the strip")
    menu.popup(window.mapToGlobal(QPoint(10, 10)))
    rest_on(menu, menu.actionGeometry(plain).center())
    assert shown(tips) is None
    rest_on(menu, menu.actionGeometry(explained).center())
    assert shown(tips).body == "Takes the frames out of the strip"
    menu.close()
    assert shown(tips) is None


def test_a_menu_tip_opens_beside_its_row(tips, window):
    add(window, QLabel("x"))
    menu = QMenu(window)
    menu.setToolTipsVisible(True)
    action = menu.addAction("Unload")
    action.setToolTip("Takes the frames out of the strip")
    menu.addAction("Another row")
    menu.popup(window.mapToGlobal(QPoint(10, 10)))
    rest_on(menu, menu.actionGeometry(action).center())
    assert not box_on_screen(tips).intersects(QRect(menu.mapToGlobal(QPoint(0, 0)), menu.size()))
    menu.close()


def test_a_table_header_does_not_break_it(tips, window):
    """PyQt hides indexAt on a header, though a header is an item view."""
    table = add(window, QTableWidget(2, 2))
    header = table.horizontalHeader()
    rest_on(header.viewport(), QPoint(20, 5))
    assert shown(tips) is None


def test_a_name_that_is_not_in_view_stays_in_the_tip(tips, window):
    tab = add(window, PanelTab("ph.star", "Favorites", icon_only=True), "Favorites")
    rest_on(tab)
    assert shown(tips).body == "Favorites"
    named = add(window, PanelTab("ph.star", "Look"), "Look: sharpness and toning")
    named.setFixedWidth(200)
    QApplication.processEvents()
    rest_on(named)
    assert shown(tips) == Tip("", "Sharpness and toning")


def test_a_message_that_does_not_fit_its_strip_shows_in_full(tips, window):
    strip = add(window, StatusStrip())
    long = "The scan stopped because the camera went to sleep. " * 8
    strip.set_message(long)
    QApplication.processEvents()
    rest_on(strip._message)
    assert shown(tips).body == long
    tips.dismiss()
    strip.set_message("Done")
    QApplication.processEvents()
    rest_on(strip._message)
    assert shown(tips) is None


def test_a_label_that_wraps_and_fits_gets_no_tip_of_its_own_words(tips, window):
    words = "Several words that take three lines in this label"
    area = add(window, QWidget())
    label = QLabel(words, area)
    label.setToolTip(words)
    label.setWordWrap(True)
    label.setGeometry(0, 0, 60, 300)
    label.show()
    rest_on(label)
    assert shown(tips) is None


def test_a_slider_leaves_out_the_name_beside_it(tips, window):
    slider = add(window, CompactSlider("Density", 0.0, 4.0, 1.0), "Density: how dark the print is")
    rest_on(slider.slider, slider.slider.rect().center())
    assert shown(tips).name == "" and shown(tips).body == "How dark the print is"


def test_a_control_cut_off_by_its_panel_gets_it_under_the_visible_part(tips, window):
    window.move(200, 200)
    area = QWidget()
    add(window, area)
    half = QPushButton("x", area)
    half.setGeometry(-140, 0, 200, 24)
    half.setToolTip("A text that is wider than the button it is about, on one line")
    half.show()
    QApplication.processEvents()
    rest_on(half, QPoint(150, 10))
    assert abs(box_on_screen(tips).center().x() - area.mapToGlobal(QPoint(30, 0)).x()) <= 1


def test_it_keeps_clear_of_the_edge_of_the_screen(tips, window):
    button = add(window, QPushButton("x"), "Words that make it wide enough")
    screen = window.screen().availableGeometry()
    button.setFixedWidth(20)
    window.move(screen.right() - window.width() // 2, 100)
    QApplication.processEvents()
    rest_on(button)
    assert box_on_screen(tips).right() == screen.right() - THEME.space_sm


def test_a_widget_without_a_tip_leaves_the_event_to_its_parent(tips, window):
    label = add(window, QLabel("x"))
    window.setToolTip("The whole window")
    rest_on(label)
    assert shown(tips).body == "The whole window"


# --- when it goes ---


def test_it_takes_no_clicks_and_no_focus(tips, window):
    field = add(window, QLineEdit(), "A value")
    field.setFocus()
    rest_on(field)
    assert tips._window.windowFlags() & Qt.WindowType.WindowTransparentForInput
    assert tips._window.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
    assert field.hasFocus()


def test_a_click_or_a_key_hides_it_at_once(tips, window):
    button = add(window, QPushButton("x"), "Words")
    rest_on(button)
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    assert shown(tips) is None
    rest_on(button)
    QApplication.sendEvent(button, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Shift, Qt.KeyboardModifier.NoModifier))
    assert shown(tips) is not None, "a modifier alone is no answer yet"
    QTest.keyClick(button, Qt.Key.Key_A)
    assert shown(tips) is None


@pytest.mark.parametrize("kind", [QEvent.Type.WindowDeactivate, QEvent.Type.ApplicationDeactivate, QEvent.Type.Close])
def test_it_goes_when_the_window_loses_its_place(tips, window, kind):
    button = add(window, QPushButton("x"), "Words")
    rest_on(button)
    tips.handle(kind, window, QEvent(kind))
    assert shown(tips) is None


def test_a_scroll_hides_it_at_once(tips, window):
    button = add(window, QPushButton("x"), "Words")
    rest_on(button)
    at, none = QPointF(5, 5), Qt.MouseButton.NoButton
    wheel = QWheelEvent(
        at, button.mapToGlobal(at), QPoint(), QPoint(0, 120), none, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False
    )
    QApplication.sendEvent(button, wheel)
    assert shown(tips) is None


def test_it_fades_in_and_out(tips, window):
    button = add(window, QPushButton("x"), "Words")
    rest_on(button)
    box = tips._window
    seen: list[tuple[float, bool]] = []
    box._fade.valueChanged.connect(lambda _value: seen.append((box.opacity, box.isVisible())))
    assert box.opacity < 0.5
    assert box.grab().toImage().pixelColor(box.rect().center()).alpha() < 128
    QTest.qWait(tooltip._FADE_MS + 100)
    assert box.opacity == 1.0
    assert box.grab().toImage() == box._face.toImage().convertToFormat(box.grab().toImage().format())
    seen.clear()
    QApplication.sendEvent(button, QEvent(QEvent.Type.Leave))
    QTest.qWait(tooltip._LINGER_MS + tooltip._FADE_MS + 150)
    assert shown(tips) is None
    steps = [opacity for opacity, visible in seen if visible]
    assert steps == sorted(steps, reverse=True) and any(0.1 < opacity < 0.9 for opacity in steps)


def test_it_goes_by_itself_after_a_while_and_later_for_a_long_text(tips, window):
    button = add(window, QPushButton("x"), "Words")
    rest_on(button)
    short = tips._expire.remainingTime()
    button.setToolTip("Many words. " * 40)
    rest_on(button)
    assert 5_000 < short < tips._expire.remainingTime()
    tips._expire.timeout.emit()
    QTest.qWait(tooltip._FADE_MS + 100)
    assert shown(tips) is None


def test_it_goes_shortly_after_the_pointer_leaves(tips, window):
    button = add(window, QPushButton("x"), "Words")
    rest_on(button)
    QApplication.sendEvent(button, QEvent(QEvent.Type.Leave))
    assert shown(tips) is not None
    QTest.qWait(tooltip._LINGER_MS + tooltip._FADE_MS + 150)
    assert shown(tips) is None


def test_it_goes_when_the_pointer_moves_to_another_part(tips, window):
    choice = add(window, two_segments("Toward red", ""))
    rest_on(choice, QPoint(5, 5))
    at = QPointF(choice.width() - 5, 5)
    none = Qt.MouseButton.NoButton
    QApplication.sendEvent(
        choice, QMouseEvent(QEvent.Type.MouseMove, at, choice.mapToGlobal(at), none, none, Qt.KeyboardModifier.NoModifier)
    )
    QTest.qWait(tooltip._LINGER_MS + tooltip._FADE_MS + 150)
    assert shown(tips) is None


def test_moving_on_to_the_next_control_keeps_the_box_in_view(tips, window):
    first, second = add(window, QPushButton("x"), "One"), add(window, QPushButton("y"), "Two")
    rest_on(first)
    box = tips._window
    QApplication.sendEvent(first, QEvent(QEvent.Type.Leave))
    rest_on(second)
    QTest.qWait(tooltip._LINGER_MS + tooltip._FADE_MS + 150)
    assert tips._window is box and shown(tips).body == "Two"


def test_it_goes_with_its_control(tips, window):
    page = add(window, QWidget())
    QHBoxLayout(page)
    button = add(page, QPushButton("x"), "Words")
    rest_on(button)
    page.hide()
    assert shown(tips) is None


def test_it_goes_when_its_control_is_deleted(tips, window):
    button = add(window, QPushButton("x"), "Words")
    rest_on(button)
    sip.delete(button)
    QApplication.processEvents()
    assert shown(tips) is None


def test_the_next_tip_shows_after_its_dialog_is_deleted(tips, window):
    button = add(window, QPushButton("x"), "In the window")
    dialog = QDialog(window)
    QHBoxLayout(dialog)
    rest_on(add(dialog, QPushButton("y"), "In the dialog"))
    sip.delete(dialog)
    rest_on(button)
    assert shown(tips).body == "In the window"


def test_a_tip_opened_over_a_dialog_belongs_to_the_dialog(tips, window):
    """Otherwise macOS keeps it under a modal dialog."""
    rest_on(add(window, QPushButton("x"), "In the window"))
    dialog = QDialog(window)
    QHBoxLayout(dialog)
    rest_on(add(dialog, QPushButton("y"), "In the dialog"))
    assert tips._window.parentWidget() is dialog
    dialog.close()
    assert shown(tips) is None


def test_the_text_is_drawn_in_the_theme_color(qapp):
    """Qt draws a document's text black unless told otherwise."""
    image = tooltip._draw(Tip(body="Words"), 1.0).toImage()
    brightest = max(QColor(image.pixel(x, y)).lightness() for x in range(image.width()) for y in range(image.height()))
    assert brightest > 180


def test_a_file_name_with_a_colon_is_shown_as_written(tips, window):
    name = "Portra 400 : roll 3.tif"
    strip = add(window, CaptureStrip())
    strip._hits = [capture_strip._Hit("frame", QRect(0, 0, 50, 50), 0, tooltip=name)]
    rest_on(strip, QPoint(5, 5))
    assert shown(tips) == Tip("", name)

    status = add(window, StatusStrip())
    message = f"Saved: {name} " + "and the other frames of the roll " * 12
    status.set_message(message)
    QApplication.processEvents()
    rest_on(status._message)
    assert shown(tips) == Tip("", message)


def test_the_words_are_a_little_larger_than_the_panel_text():
    assert tooltip._font().pixelSize() == THEME.font_size_header > THEME.font_size_base


def box_size(tip: Tip) -> QSize:
    image = tooltip._draw(tip, 1.0).toImage()
    return image.size() - QSize(2 * tooltip.SHADOW, 2 * tooltip.SHADOW)


def test_the_keys_take_no_room_from_the_text(qapp):
    words = "grain "
    while box_size(Tip(body=words + "grain ")).width() < MAX_TEXT_WIDTH:
        words += "grain "
    alone, with_keys = box_size(Tip(body=words)), box_size(Tip(body=words, keys=("Q", "A")))
    assert with_keys.height() == alone.height()
    keys = box_size(Tip(keys=("Q", "A"))).width() - 2 * tooltip._PAD_X
    assert with_keys.width() == alone.width() + keys + 2 * THEME.space_xl


def test_the_reset_hint_stands_further_off_than_a_name_from_its_text(qapp):
    one = box_size(Tip(body="Words")).height()
    named, hinted = box_size(Tip("Name", "Words")).height(), box_size(Tip(body="Words", hint="Reset")).height()
    assert hinted - named == THEME.space_lg - THEME.space_sm
    assert box_size(Tip("Name", "Words", hint="Reset")).height() == named + hinted - one
    assert box_size(Tip("Name", hint="Reset")).height() == hinted
