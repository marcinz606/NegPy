from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt6.QtGui import QColor, QGuiApplication, QKeyEvent, QMouseEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QLabel, QListWidget, QMainWindow, QVBoxLayout, QWidget

from conftest import FakeController, FakeRepo
from negpy.desktop.view.shortcut_registry import REGISTRY
from negpy.desktop.view.sidebar.controls_panel import ControlsPanel
from negpy.desktop.view.styles.templates import HEADER_BUTTON_SIZE, load_stylesheet
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets import command_palette
from negpy.desktop.view.widgets.collapsible import CollapsibleSection
from negpy.desktop.view.widgets.command_palette import (
    SYNONYMS,
    CommandPalette,
    build_index,
    make_entry,
    rank,
)
from negpy.desktop.view.widgets.elided_label import ElidedLabel
from negpy.desktop.view.widgets.floating import SHADOW, KeyCap
from negpy.desktop.view.widgets.sliders import CompactSlider


def _names(entries):
    return [e.name for e in entries]


def test_a_synonym_ranks_its_darkroom_names_first():
    entries = [make_entry("slider", n, "Exposure › Tone", None) for n in ("Contrast Mask", "ISO-R Grade", "Toe")]
    assert _names(rank(entries, "contrast")) == ["ISO-R Grade", "Contrast Mask"]


def test_exact_name_beats_prefix_beats_substring():
    entries = [make_entry("slider", n, "Exposure › Tone", None) for n in ("Shoulder Trim", "Toe Trim", "Toe")]
    assert _names(rank(entries, "toe")) == ["Toe", "Toe Trim"]
    assert _names(rank(entries, "trim")) == ["Shoulder Trim", "Toe Trim"]


def test_every_query_word_must_match_and_the_card_counts():
    entries = [make_entry("slider", "Width", "Finish › Finishing", None), make_entry("slider", "Width", "Roll › Crop", None)]
    assert [e.where for e in rank(entries, "width finishing")] == ["Finish › Finishing"]
    assert rank(entries, "   ") == []


def test_a_partial_synonym_already_matches():
    entries = [make_entry("card", "Filtration", "Exposure", None)]
    assert _names(rank(entries, "white bal")) == ["Filtration"]


@pytest.mark.parametrize("query", ["awb", "ml awb", "auto white balance", "auto white bal", "auto whitebalance", "auto wb"])
def test_the_white_balance_model_is_found_by_its_usual_names(query):
    entries = [make_entry("action", n, "", None) for n in ("Export Roll", "ML AWB Roll", "ML AWB Frame", "Toggle WB picker")]
    assert _names(rank([*entries, make_entry("card", "Filtration", "Exposure", None)], query)) == ["ML AWB Frame", "ML AWB Roll"]


def test_white_balance_finds_the_card_before_the_model():
    entries = [make_entry("action", "ML AWB Frame", "", None), make_entry("card", "Filtration", "Exposure", None)]
    for query in ("white balance", "whitebalance"):
        assert _names(rank(entries, query)) == ["Filtration", "ML AWB Frame"]


def test_every_synonym_names_a_real_control_or_card(qapp):
    panel = ControlsPanel(FakeController(FakeRepo()))
    sections = [v for v in vars(panel).values() if isinstance(v, CollapsibleSection)]
    names = {s.title_label.text() for s in sections}
    names |= {slider.label.text() for s in sections for slider in s.findChildren(CompactSlider)}
    names |= {entry.description for entry in REGISTRY.values()}
    missing = sorted({n for targets in SYNONYMS.values() for n in targets} - names)
    assert missing == []


def _fake_window():
    root = QWidget()
    card = CollapsibleSection("Tone")
    body = QWidget()
    body_layout = QVBoxLayout(body)
    toe = CompactSlider("Toe", -1.0, 1.0, 0.0)
    retired = CompactSlider("Toe Width", 0.1, 5.0, 2.5)
    body_layout.addWidget(toe)
    body_layout.addWidget(retired)
    card.set_content(body)
    retired.setVisible(False)
    favourites = QWidget()
    QVBoxLayout(favourites).addWidget(CompactSlider("Toe", -1.0, 1.0, 0.0))
    layout = QVBoxLayout(root)
    layout.addWidget(card)
    layout.addWidget(favourites)
    panel = SimpleNamespace(
        findChildren=root.findChildren,
        tab_path=lambda _w: ["Frame", "Exposure"],
        basic_sidebar=QWidget(root),
        favourites_sidebar=favourites,
        reveal_widget=MagicMock(),
    )
    manager = SimpleNamespace(
        action_for=lambda action_id: (lambda: None) if action_id in ("toggle_compare", "density_up") else None,
        state_for=lambda _id: None,
    )
    presets = QListWidget()
    presets.addItem("Portra Warm")
    window = QMainWindow()
    window.setCentralWidget(QWidget())
    window.right_panel = panel
    presets_sidebar = SimpleNamespace(preset_list=presets, apply_btn=MagicMock())
    window.controls_panel = SimpleNamespace(presets_sidebar=presets_sidebar, synced=MagicMock())
    window.shortcut_manager = manager
    window.drawer = SimpleNamespace(isVisible=lambda: True)
    window._keep = root
    return window, root, toe


def test_index_holds_live_controls_and_actions_only(qapp):
    window, _root, toe = _fake_window()
    entries = build_index(window)
    sliders = [e for e in entries if e.kind == "slider"]
    assert [(e.name, e.where, e.target) for e in sliders] == [("Toe", "Exposure › Tone", toe)]
    assert [(e.kind, e.name) for e in entries if e.kind == "card"] == [("card", "Tone")]
    assert [e.target for e in entries if e.kind == "action"] == ["toggle_compare"]
    assert [(e.name, e.where) for e in entries if e.kind == "preset"] == [("Portra Warm", "Preset")]


def test_an_edited_card_keeps_its_name_and_synonyms(qapp):
    window, root, _toe = _fake_window()
    root.findChild(CollapsibleSection).set_modified(2)
    entries = build_index(window)
    assert [(e.kind, e.name) for e in rank(entries, "curve")] == [("card", "Tone")]
    assert [e.where for e in entries if e.kind == "slider"] == ["Exposure › Tone"]


def test_opening_a_preset_selects_it_and_starts_its_apply(qapp):
    window, _root, _toe = _fake_window()
    command_palette.open_entry(window, make_entry("preset", "Portra Warm", "Preset", "Portra Warm"))
    presets = window.controls_panel.presets_sidebar
    assert presets.preset_list.currentItem().text() == "Portra Warm"
    presets.apply_btn.click.assert_called_once_with()


def test_a_slider_row_drives_the_real_control(qapp):
    window, _root, toe = _fake_window()
    palette = CommandPalette(window)
    palette.query.setText("toe")
    mirror = palette.results.itemWidget(palette.results.item(0)).findChild(CompactSlider)
    mirror.mirror_value(0.4, commit=True)
    assert abs(toe.value() - 0.4) < 1e-9


@pytest.mark.parametrize("locked", [False, True])
def test_a_slider_rows_name_leaves_find_open_and_its_double_click_resets(qapp, monkeypatch, locked):
    window, _root, toe = _fake_window()
    toe.setValue(0.4)
    toe.setEnabled(not locked)
    opened = []
    monkeypatch.setattr(CommandPalette, "_activate", lambda _self, item: opened.append(item))
    palette = CommandPalette(window)
    palette.show()
    palette.query.setText("to")
    rows = [palette.results.itemWidget(palette.results.item(i)).findChild(CompactSlider) for i in range(palette.results.count())]
    mirror, other = next(r for r in rows if r is not None), rows.index(None)
    palette.results.setCurrentRow(other)
    name = mirror.label

    QTest.mouseClick(name, Qt.MouseButton.LeftButton)
    QTest.mousePress(name, Qt.MouseButton.LeftButton)
    for x in (10, 40, 90):
        pos = QPointF(x, 5)
        move = QMouseEvent(
            QEvent.Type.MouseMove,
            pos,
            name.mapToGlobal(pos),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(name, move)
    QTest.mouseRelease(name, Qt.MouseButton.LeftButton)
    assert not opened and palette.results.currentRow() == other

    # The list knows of the right press, so a left release that got through would count as its click.
    for act, button in (
        (QTest.mousePress, Qt.MouseButton.RightButton),
        (QTest.mousePress, Qt.MouseButton.LeftButton),
        (QTest.mouseRelease, Qt.MouseButton.RightButton),
        (QTest.mouseRelease, Qt.MouseButton.LeftButton),
    ):
        act(name, button)
    assert not opened
    palette.results.setCurrentRow(other)
    assert mirror.value() == toe.value() == 0.4

    QTest.mouseDClick(name, Qt.MouseButton.LeftButton)
    QTest.mouseRelease(name, Qt.MouseButton.LeftButton)  # Qt holds the button after mouseDClick, for every later test.
    assert not opened and palette.results.currentRow() == other
    assert mirror.value() == toe.value() == (0.4 if locked else 0.0)
    palette.close()


def test_enter_opens_the_first_hit(qapp, monkeypatch):
    window, _root, toe = _fake_window()
    opened = []
    monkeypatch.setattr(command_palette, "open_entry", lambda _w, entry: opened.append(entry.target))
    monkeypatch.setattr(command_palette.QTimer, "singleShot", staticmethod(lambda _ms, fn: fn()))
    palette = CommandPalette(window)
    palette.query.setText("toe")
    palette.eventFilter(palette.query, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier))
    assert opened == [toe]


def test_opening_a_slider_reveals_and_focuses_it(qapp, monkeypatch):
    window, _root, toe = _fake_window()
    monkeypatch.setattr(command_palette.QTimer, "singleShot", staticmethod(lambda _ms, fn: fn()))
    command_palette.open_entry(window, make_entry("slider", "Toe", "Exposure › Tone", toe))
    window.right_panel.reveal_widget.assert_called_once_with(toe)


def test_opening_an_action_runs_it(qapp):
    ran = []
    window = SimpleNamespace(shortcut_manager=SimpleNamespace(action_for=lambda action_id: lambda: ran.append(action_id)))
    command_palette.open_entry(window, make_entry("action", "Before/after split", "\\", "toggle_compare"))
    assert ran == ["toggle_compare"]


def _real_window():
    from negpy.desktop.view.sidebar.right_panel import RightPanel

    panel = RightPanel(FakeController(FakeRepo()))
    window = QMainWindow()
    window.setCentralWidget(QWidget())
    window.right_panel = panel
    window.controls_panel = panel.controls_panel
    window.shortcut_manager = SimpleNamespace(action_for=lambda _id: None, state_for=lambda _id: None)
    window.drawer = SimpleNamespace(isVisible=lambda: True)
    return window, panel


def test_a_channel_card_indexes_every_page_whichever_it_shows(qapp):
    window, panel = _real_window()
    chooser = panel.controls_panel.tone_sidebar.ch_btn
    for index in (0, 2):
        chooser.setCurrentIndex(index)
        names = [e.name for e in build_index(window) if e.kind == "slider" and e.name.startswith("Black Point")]
        assert sorted(names) == ["Black Point (Blue)", "Black Point (Global)", "Black Point (Green)", "Black Point (Red)"]
    swapped = {e.name for e in build_index(window) if e.kind == "slider" and "Dye Separation" in e.name}
    assert swapped == {"Dye Separation (Global)", "Dye Separation (Red)", "Dye Separation (Green)", "Dye Separation (Blue)"}


def test_a_channel_row_shows_its_page_and_writes_its_channel(qapp, monkeypatch):
    window, panel = _real_window()
    sidebar = panel.controls_panel.tone_sidebar
    written = []
    sidebar.controller.apply_config = lambda config, **_kw: written.append(config.process)
    palette = CommandPalette(window)
    palette.query.setText("black point")
    labels = [palette.results.itemWidget(palette.results.item(i)).findChild(CompactSlider).label.text() for i in range(4)]
    assert sorted(labels) == ["Black Point (Blue)", "Black Point (Global)", "Black Point (Green)", "Black Point (Red)"]
    palette.query.setText("black point green")
    entry = palette.results.item(0).data(Qt.ItemDataRole.UserRole)
    assert entry.name == "Black Point (Green)" and sidebar.ch_btn.currentIndex() == 0
    mirror = palette.results.itemWidget(palette.results.item(0)).findChild(CompactSlider)
    mirror.mirror_value(0.1, commit=True)
    assert sidebar.ch_btn.currentIndex() == 2
    assert abs(written[-1].black_point_trim_green - 0.1) < 1e-9
    assert written[-1].black_point_offset == 0.0
    monkeypatch.setattr(command_palette.QTimer, "singleShot", staticmethod(lambda _ms, fn: None))
    command_palette.open_entry(window, make_entry("slider", "Black Point", "", sidebar.black_point_slider, (sidebar.ch_btn, 0)))
    assert sidebar.ch_btn.currentIndex() == 0


def test_alt_process_sliders_are_found_on_bw_and_pick_their_process(qapp):
    from dataclasses import replace

    from negpy.features.altprocess.models import AltProcess
    from negpy.features.process.models import ProcessMode

    window, panel = _real_window()
    sidebar = panel.controls_panel.altproc_sidebar
    state = sidebar.state
    panel.controls_panel._sync_all_sidebars()
    assert not [e for e in build_index(window) if e.name.startswith("Snatch Point")]
    state.config = replace(state.config, process=replace(state.config.process, process_mode=ProcessMode.BW))
    panel.controls_panel._sync_all_sidebars()
    hits = [e for e in build_index(window) if e.name in ("Snatch Point (Lith)", "Exposure (Lith)", "Exposure (Cyanotype)")]
    assert len(hits) == 3
    written = []
    sidebar.update_config_section = lambda section, **kw: written.append(kw)
    snatch = next(e for e in hits if e.name == "Snatch Point (Lith)")
    command_palette.show_page(snatch)
    assert written[-1]["alt_process"] == AltProcess.LITH


def test_auto_white_balance_is_found_for_the_roll_and_the_frame_of_a_color_negative(qapp):
    from dataclasses import replace

    from negpy.features.process.models import ProcessMode

    window, panel = _real_window()
    window.controller = panel.controller
    window.shortcut_manager = SimpleNamespace(action_for=lambda _id: lambda: None)
    state = panel.controller.state
    for mode, names in (
        (ProcessMode.C41, ["ML AWB Frame", "ML AWB Roll"]),
        (ProcessMode.BW, []),
        (ProcessMode.E6, []),
    ):
        state.config = replace(state.config, process=replace(state.config.process, process_mode=mode))
        assert sorted(e.name for e in build_index(window) if e.kind == "action" and e.name.startswith("ML AWB")) == names


def test_color_sliders_are_found_in_every_region(qapp):
    window, panel = _real_window()
    panel.controls_panel.color_sidebar.sync_ui()
    temps = [e.name for e in build_index(window) if e.name.startswith("Temperature")]
    assert sorted(temps) == ["Temperature (Global)", "Temperature (Highlights)", "Temperature (Shadows)"]


def test_a_paged_slider_keeps_its_synonyms_and_lists_its_pages_in_order(qapp):
    window, panel = _real_window()
    panel.controls_panel.process_sidebar.sync_ui()
    hits = [e.name for e in rank(build_index(window), "blacks") if e.name.startswith("Black Point")]
    assert hits == ["Black Point (Global)", "Black Point (Red)", "Black Point (Green)", "Black Point (Blue)"]


def test_leaving_the_app_closes_find(qapp):
    window, _root, _toe = _fake_window()
    palette = CommandPalette(window)
    palette.show()
    palette._on_app_state(Qt.ApplicationState.ApplicationInactive)
    assert not palette.isVisible()


def test_unpaired_show_and_hide_events_keep_one_app_state_connection(qapp):
    from PyQt6.QtGui import QHideEvent, QShowEvent

    window, _root, _toe = _fake_window()
    palette = CommandPalette(window)
    palette.hideEvent(QHideEvent())
    palette.show()
    palette.showEvent(QShowEvent())
    palette.hide()
    palette.hideEvent(QHideEvent())
    assert not palette._watching_app
    palette.show()
    palette._on_app_state(Qt.ApplicationState.ApplicationInactive)
    assert not palette.isVisible()


def test_a_paged_slider_typed_in_full_ranks_as_exact():
    paged = make_entry("slider", "Black Point (Global)", "Roll › Metering", None, None, None, "Black Point")
    card = make_entry("card", "Black Point", "Roll", None)
    assert rank([card, paged], "black point")[0] is paged


def test_the_tour_sees_find_open(qapp):
    from negpy.desktop.view.widgets import tutorial_steps

    # A popup another test left open would be the active one.
    while (stale := qapp.activePopupWidget()) is not None:
        stale.close()
    window, _root, _toe = _fake_window()
    palette = CommandPalette(window)
    # No event pass: an app-state change queued by an earlier test would close Find.
    palette.show()
    assert tutorial_steps._palette_open(window)
    palette.reject()
    assert not tutorial_steps._palette_open(window)


def test_find_flashes_the_face_of_a_card_that_has_no_header(qapp, monkeypatch):
    window, panel = _real_window()
    flashed = []
    monkeypatch.setattr(command_palette, "flash_widget", flashed.append)
    monkeypatch.setattr(command_palette.QTimer, "singleShot", staticmethod(lambda _ms, fn: fn()))
    card = next(e for e in build_index(window) if e.kind == "card" and e.target.toggle_button.isHidden())
    command_palette.open_entry(window, card)
    assert flashed == [card.target.content_area]


LONG = "Leave the current view (peek, split, strip, zone overlay) or cancel the active tool; Crop and Level keep their result"


@pytest.fixture
def bar(qapp):
    """Find in the app's style over a wide window, with results of every kind. "zz" finds them all."""
    window, _root, toe = _fake_window()
    window.resize(1400, 900)
    window.setStyleSheet(load_stylesheet())
    window.show()
    # Qt closes a popup when a window becomes active, so that comes first.
    QApplication.processEvents()
    palette = CommandPalette(window)
    palette._entries = [
        make_entry("slider", "Toe zz", "Exposure › Paper Response", toe),
        make_entry("card", "Tone zz", "Exposure", None),
        make_entry("card", "Exports zz", "Exports zz", None),
        make_entry("action", LONG + " zz", "Shift+A", "toggle_compare"),
        make_entry("action", "Plain zz", "", "toggle_compare"),
        *(make_entry("action", f"Other {i} zz", "", "toggle_compare") for i in range(20)),
    ]
    palette.show()
    yield palette
    palette.close()
    window.close()


def _rows(palette):
    list_ = palette.results
    return {
        list_.item(i).data(Qt.ItemDataRole.UserRole).name.removesuffix(" zz"): list_.itemWidget(list_.item(i)) for i in range(list_.count())
    }


def test_rows_share_one_height_and_a_long_name_gives_way(bar):
    bar.query.setText("zz")
    QApplication.processEvents()
    rows = _rows(bar)
    assert len({row.height() for row in rows.values()}) == 1
    assert {row.width() for row in rows.values()} == {bar.results.viewport().width()}
    assert bar.results.horizontalScrollBar().maximum() == 0
    name, key = rows[LONG].findChild(ElidedLabel), rows[LONG].findChild(KeyCap)
    assert name.is_elided() and LONG in name.tip_at(QPoint(1, 1))[0]
    assert key.geometry().right() < rows[LONG].width() and key.width() >= key.sizeHint().width()


def test_the_field_stays_in_place_while_results_come_and_go(bar):
    bar.empty.setText("A hint that takes two lines, as it does in German. " * 3)
    bar.query.setText("toe")
    places, heights = set(), []
    for text in ("", "toe", "zz", "nothing at all", "tone", ""):
        bar.query.setText(text)
        QApplication.processEvents()
        places.add((bar.query.mapTo(bar, QPoint()).y(), bar.query.height()))
        heights.append(bar.height())
    assert len(places) == 1
    assert heights[0] == heights[3] == heights[5] and heights[1] == heights[4] < heights[2]


def test_the_x_empties_the_field_and_esc_closes_find(bar):
    x = bar.clear_btn
    assert not x.isVisible()
    bar.query.setText("toe")
    QApplication.processEvents()
    assert x.isVisible() and x.height() == x.width() == HEADER_BUTTON_SIZE

    def circle():
        """The fill's color, and how far it goes down the middle and from corner to corner."""
        face, at = bar.grab().toImage(), x.mapTo(bar, QPoint())
        fill, card = face.pixelColor(at + QPoint(12, 5)), QColor(THEME.bg_card).lightness()
        far = [face.pixelColor(at + QPoint(12, i)).lightness() - card for i in range(5)]
        corner = [face.pixelColor(at + QPoint(i, i)).lightness() - card for i in range(5)]
        return fill, [d > 50 for d in far], max(map(abs, far[:2] + corner)) < 20

    assert circle() == (QColor(THEME.text_unit), [False, False, True, True, True], True)
    x.setFocus()
    assert circle()[0] == QColor(THEME.text_secondary)
    _rows(bar)["Toe"].findChild(CompactSlider).slider.setFocus()
    QTest.mouseClick(x, Qt.MouseButton.LeftButton, pos=QPoint(0, x.height() // 2))
    assert bar.isVisible() and bar.query.text() == "" and bar.query.hasFocus()
    assert not x.isVisible() and bar.results.count() == 0
    QTest.keyClick(bar.query, Qt.Key.Key_Escape)
    assert not bar.isVisible()


def test_every_name_starts_at_one_edge_in_one_color(bar):
    bar.query.setText("zz")
    QApplication.processEvents()
    rows = _rows(bar)
    slider = rows["Toe"].findChild(CompactSlider)
    names = [slider.label, rows["Tone"].findChild(ElidedLabel), rows["Plain"].findChild(ElidedLabel)]
    assert len({label.mapTo(bar, QPoint(label.contentsRect().left(), 0)).x() for label in names}) == 1
    assert slider.label.alignment() & Qt.AlignmentFlag.AlignLeft
    slider.setValue(0.4)
    for label in names:
        label.ensurePolished()
        assert label.palette().color(label.foregroundRole()) == QColor(THEME.text_primary)


def test_a_slider_with_a_color_of_its_own_keeps_it(qapp):
    slider = CompactSlider("Red", 0.0, 1.0, 0.5, color=THEME.channel_red_text)
    slider.set_name_color(THEME.text_primary)
    assert THEME.channel_red_text in slider.label.styleSheet()


def test_a_key_is_a_key_cap_and_a_card_named_as_its_tab_shows_no_place(bar):
    bar.query.setText("zz")
    rows = _rows(bar)
    key = rows[LONG].findChild(KeyCap)
    assert key.text() == "Shift+A"
    QApplication.processEvents()
    at, face = key.mapTo(bar, QPoint(THEME.space_sm, 0)), bar.grab().toImage()
    fills = [face.pixelColor(at.x(), at.y() + y) != QColor(THEME.bg_card) for y in range(key.height())]
    above, below = fills.index(True), fills[::-1].index(True)
    assert above and abs(above - below) <= 1
    assert rows["Plain"].findChild(KeyCap) is None
    shown = {name: [w.text() for w in rows[name].findChildren(QLabel) if w.text()] for name in ("Tone", "Exports")}
    assert shown == {"Tone": ["Tone zz", "Exposure"], "Exports": ["Exports zz"]}


def test_an_on_off_command_says_its_state_before_its_key(bar):
    states = {"on": True, "off": False, "keyed": False, "action": None}
    bar._window.shortcut_manager.state_for = states.get
    bar._entries = [
        make_entry("action", "Toggle One zz", "", "on"),
        make_entry("action", "Toggle Two zz", "", "off"),
        make_entry("action", LONG + " zz", "Ctrl+Shift+F", "keyed"),
        make_entry("action", "Plain zz", "Shift+A", "action"),
        make_entry("card", "Tone zz", "Exposure", None),
    ]
    bar.query.setText("zz")
    QApplication.processEvents()
    rows = _rows(bar)

    def words(name):
        return [label for label in rows[name].findChildren(QLabel) if label.text() in ("On", "Off") and not label.isHidden()]

    said = {name: [w.text() for w in words(name)] for name in rows}
    assert said == {"Tone": [], LONG: ["Off"], "Plain": [], "Toggle One": ["On"], "Toggle Two": ["Off"]}
    (on,), (off,), (keyed,) = words("Toggle One"), words("Toggle Two"), words(LONG)
    assert len({w.mapTo(bar, QPoint()).x() for w in (on, off, keyed)}) == 1
    assert keyed.geometry().right() < rows[LONG].findChild(KeyCap).geometry().left()
    assert all(w.width() >= w.sizeHint().width() for w in (on, off, keyed))
    assert rows[LONG].findChild(ElidedLabel).geometry().right() < keyed.geometry().left()
    colors = [w.palette().color(w.foregroundRole()) for w in (on, off)]
    assert colors == [QColor(THEME.text_primary), QColor(THEME.text_off)]

    # They can change in place. The words that stay do not move.
    places = [w.geometry() for w in (on, off)]
    states.update(on=False, off=True, keyed=None, action=True)
    bar._show_states()
    QApplication.processEvents()
    assert {name: [w.text() for w in words(name)] for name in rows} == {
        "Tone": [],
        LONG: [],
        "Plain": ["On"],
        "Toggle One": ["Off"],
        "Toggle Two": ["On"],
    }
    colors = [w.palette().color(w.foregroundRole()) for w in (on, off)]
    assert colors == [QColor(THEME.text_off), QColor(THEME.text_primary)]
    assert [w.geometry() for w in (on, off)] == places
    assert words("Plain")[0].mapTo(bar, QPoint()).x() == on.mapTo(bar, QPoint()).x()
    states.update(on=True, off=False, action=None)

    # The words stay left of the keys when only a command without a state has one.
    bar._entries = [make_entry("action", "Toggle Two zz", "", "off"), make_entry("action", "Plain zz", "Shift+A", "action")]
    bar.query.setText(" zz")
    QApplication.processEvents()
    key = next(cap for row in _rows(bar).values() for cap in row.findChildren(KeyCap))
    word = next(
        label for row in _rows(bar).values() for label in row.findChildren(QLabel) if label.text() == "Off" and not label.isHidden()
    )
    assert word.mapTo(bar, QPoint()).x() + word.fontMetrics().horizontalAdvance(word.text()) < key.mapTo(bar, QPoint()).x()

    # With no key in the list, the words end where a card's place does.
    bar._entries = [make_entry("action", "Toggle Two zz", "", "off"), make_entry("card", "Tone zz", "Exposure", None)]
    bar.query.setText("zz ")
    QApplication.processEvents()
    ends = [
        label.mapTo(bar, label.rect().topRight()).x()
        for row in _rows(bar).values()
        for label in row.findChildren(QLabel)
        if label.text() in ("Off", "Exposure")
    ]
    assert len(ends) == 2 and len(set(ends)) == 1

    bar._entries = [make_entry("action", "Toggle One zz", "", "on")]
    states["on"] = False
    bar.query.setText("toggle one")
    assert [w.text() for w in _rows(bar)["Toggle One"].findChildren(QLabel) if w.text() in ("On", "Off")] == ["Off"]


def test_find_lies_over_the_photo_and_never_starts_left_of_the_window(bar):
    window = bar._window
    photo = window.centralWidget()
    photo.setFixedWidth(900)
    QApplication.processEvents()
    bar.hide()
    bar.show()
    middle = photo.mapToGlobal(photo.rect().center()).x()
    assert abs(bar.geometry().center().x() - middle) <= 1
    photo.setFixedWidth(300)
    QApplication.processEvents()
    bar.hide()
    bar.show()
    assert bar.x() == window.geometry().x()


def test_find_is_a_borderless_box_in_its_shadow_and_a_click_on_the_shadow_closes_it(bar):
    assert bar.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    face = bar.grab().toImage()
    middle = face.height() // 2
    assert face.pixelColor(0, 0).alpha() < 10
    assert 0 < face.pixelColor(SHADOW - 1, middle).alpha() < 128
    assert face.pixelColor(SHADOW, middle) == face.pixelColor(SHADOW + 4, middle) == QColor(THEME.bg_card)
    QTest.mouseClick(bar, Qt.MouseButton.LeftButton, pos=QPoint(SHADOW + 2, middle))
    assert bar.isVisible()
    QTest.mouseClick(bar, Qt.MouseButton.LeftButton, pos=QPoint(SHADOW - 2, middle))
    assert not bar.isVisible()


def test_find_drops_its_shadow_where_clear_pixels_may_turn_black(bar, monkeypatch):
    assert bar.mask().isEmpty()
    monkeypatch.setattr(QGuiApplication, "platformName", staticmethod(lambda: "xcb"))
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    bar.query.setText("zz")
    assert bar.mask().isEmpty()
    monkeypatch.delenv("WAYLAND_DISPLAY")
    bar.query.setText("toe")
    assert bar.mask().boundingRect() == bar._box()


@pytest.mark.parametrize("part", [ElidedLabel, KeyCap])
def test_a_click_anywhere_on_an_action_row_runs_it(bar, monkeypatch, part):
    ran = []
    monkeypatch.setattr(command_palette, "open_entry", lambda _w, entry: ran.append(entry.name))
    bar.query.setText("zz")
    QApplication.processEvents()
    QTest.mouseClick(_rows(bar)[LONG].findChild(part), Qt.MouseButton.LeftButton)
    assert not bar.isVisible()
    QTest.qWait(10)
    assert ran == [LONG + " zz"]


def test_the_words_share_one_edge_in_a_list_without_keys(bar, monkeypatch):
    monkeypatch.setattr(command_palette, "tr", {"On": "Attivato", "Off": "Disattivato"}.get)
    states = {"one": True, "two": False, "three": None}
    bar._window.shortcut_manager.state_for = states.get
    bar._entries = [make_entry("action", f"Toggle {name} zz", "", name) for name in states]
    bar.query.setText("zz")
    QApplication.processEvents()

    def words():
        labels = {name: [w for w in row.findChildren(QLabel) if w.property("hint") in ("on", "off")] for name, row in _rows(bar).items()}
        return {name: (w.text(), w.geometry()) for name, found in labels.items() for w in found if not w.isHidden()}

    before = words()
    assert {name: text for name, (text, _) in before.items()} == {"Toggle one": "Attivato", "Toggle two": "Disattivato"}
    states.update(one=False, two=True, three=True)
    bar._show_states()
    QApplication.processEvents()
    after = words()
    assert {name: text for name, (text, _) in after.items()} == {
        "Toggle one": "Disattivato",
        "Toggle two": "Attivato",
        "Toggle three": "Attivato",
    }
    assert len({(place.x(), place.width()) for _, place in [*before.values(), *after.values()]}) == 1

    # A refresh of the panel finds no words of an earlier list.
    bar.query.setText("no such control")
    assert bar._states == []
