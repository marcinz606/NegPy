from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QPushButton, QSplitter, QWidget

from conftest import FakeController, FakeRepo
from negpy.desktop.view.main_window import MainWindow
from negpy.desktop.view.sidebar.controls_panel import ControlsPanel
from negpy.desktop.view.sidebar.modified_panel import ModifiedPanel
from negpy.desktop.view.widgets.collapsible import CollapsibleSection
from negpy.desktop.view.widgets.sliders import CompactSlider
from negpy.desktop.view.styles.theme import THEME


@pytest.fixture(scope="module")
def controls(qapp):
    controller = FakeController(FakeRepo())
    controller.frame_ai_recognition.return_value = False
    return ControlsPanel(controller)


@pytest.fixture
def right_panel(qapp):
    stub = SimpleNamespace(revealed=[])
    stub.reveal_widget = lambda widget: stub.revealed.append(widget)
    stub.findChildren = lambda cls: stub._sections
    stub._sections = []
    return stub


def _panel(controls, right_panel):
    panel = ModifiedPanel(controls.controller, right_panel, controls)
    _PANELS.append(panel)
    return panel


_PANELS: list[ModifiedPanel] = []


def test_the_panel_is_a_fixed_splitter_pane_not_a_window(controls, right_panel, qapp):
    splitter = QSplitter()
    splitter.addWidget(QWidget())
    splitter.addWidget(QWidget())
    panel = ModifiedPanel(controls.controller, right_panel, controls, parent=splitter)
    splitter.insertWidget(0, panel)
    splitter.show()
    panel.show()
    qapp.processEvents()

    assert splitter.widget(0) is panel
    assert splitter.widget(1) is not panel
    assert splitter.widget(2) is not panel
    assert panel.parent() is splitter
    assert panel.window() is splitter.window()
    assert not panel.isWindow()
    forbidden = Qt.WindowType.Window | Qt.WindowType.Tool | Qt.WindowType.Dialog | Qt.WindowType.WindowStaysOnTopHint
    assert not (panel.windowFlags() & forbidden)


def _wait(qapp, panel):
    qapp.processEvents()
    panel._rebuild()
    qapp.processEvents()


def test_the_panel_is_empty_by_default(controls, right_panel, qapp):
    panel = _panel(controls, right_panel)
    panel.show()
    _wait(qapp, panel)
    assert panel.empty_hint.isVisible()
    assert all(panel._layout.itemAt(index).widget() is None for index in range(panel._layout.count()))


def test_ai_recognition_enabled_shows_its_card_and_status(controls, right_panel, qapp):
    original = CollapsibleSection("AI Recognition")
    right_panel._sections.append(original)
    controls.controller.frame_ai_recognition.return_value = True
    panel = _panel(controls, right_panel)
    panel.show()
    _wait(qapp, panel)

    cards = [
        widget
        for index in range(panel._layout.count())
        if (widget := panel._layout.itemAt(index).widget()) is not None
        and isinstance(widget, CollapsibleSection)
        and widget.title_label.text().startswith("AI Recognition")
    ]
    assert [card.modified_count for card in cards] == [1]
    buttons = [button for button in panel._body.findChildren(QPushButton) if button.text() == "AI Recognition: On"]
    assert buttons
    buttons[0].click()
    assert right_panel.revealed == [original]

    controls.controller.frame_ai_recognition.return_value = False
    _wait(qapp, panel)
    cards = [
        widget
        for index in range(panel._layout.count())
        if (widget := panel._layout.itemAt(index).widget()) is not None
        and isinstance(widget, CollapsibleSection)
        and widget.title_label.text().startswith("AI Recognition")
    ]
    assert not cards
    controls.controller.frame_ai_recognition.return_value = False


def test_ai_recognition_status_stays_beside_modified_children(controls, right_panel, qapp):
    original = CollapsibleSection("AI Recognition")
    right_panel._sections.append(original)
    previous = controls.controller.state.config
    controls.controller.state.config = replace(
        previous,
        process=replace(previous.process, ai_face_priority=True),
    )
    controls.controller.frame_ai_recognition.return_value = True
    try:
        panel = _panel(controls, right_panel)
        panel.show()
        _wait(qapp, panel)

        cards = [
            widget
            for index in range(panel._layout.count())
            if (widget := panel._layout.itemAt(index).widget()) is not None
            and isinstance(widget, CollapsibleSection)
            and widget.title_label.text().startswith("AI Recognition")
        ]
        assert [card.modified_count for card in cards] == [2]
        labels = [button.text() for button in cards[0].findChildren(QPushButton)]
        assert "AI Recognition: On" in labels
        assert "Face Priority: On" in labels

        controls.controller.frame_ai_recognition.return_value = False
        _wait(qapp, panel)
        cards = [
            widget
            for index in range(panel._layout.count())
            if (widget := panel._layout.itemAt(index).widget()) is not None
            and isinstance(widget, CollapsibleSection)
            and widget.title_label.text().startswith("AI Recognition")
        ]
        assert [card.modified_count for card in cards] == [1]
        labels = [button.text() for button in cards[0].findChildren(QPushButton)]
        assert "AI Recognition: On" not in labels
        assert "Face Priority: On" in labels
    finally:
        controls.controller.state.config = previous
        controls.controller.frame_ai_recognition.return_value = False


def test_a_modified_slider_appears_and_drives_the_original(controls, right_panel, qapp):
    controls.controller.state.config = replace(
        controls.controller.state.config, exposure=replace(controls.controller.state.config.exposure, density=1.4)
    )
    panel = _panel(controls, right_panel)
    panel.show()
    _wait(qapp, panel)

    mirrors = panel.findChildren(CompactSlider)
    assert [mirror.label.text() for mirror in mirrors] == ["Print Density"]
    cards = [card for card in panel.findChildren(CollapsibleSection) if card.title_label.text().startswith("Tone")]
    assert [card.modified_count for card in cards] == [1]
    assert cards[0].content_area.isAncestorOf(mirrors[0])
    assert mirrors[0].value() == pytest.approx(1.4)

    committed = []
    controls.tone_sidebar.density_slider.valueCommitted.connect(committed.append)
    mirrors[0].mirror_value(0.7, commit=True)
    assert committed[0] == pytest.approx(0.7)
    assert controls.tone_sidebar.density_slider.value() == pytest.approx(0.7)

    controls.controller.state.config = replace(
        controls.controller.state.config, exposure=replace(controls.controller.state.config.exposure, density=1.0)
    )
    _wait(qapp, panel)
    assert panel.empty_hint.isVisible()


def test_paged_trim_sliders_show_non_current_pages(controls, right_panel, qapp):
    exposure = replace(
        controls.controller.state.config.exposure,
        grade_trim_red=1.0,
        grade_trim_green=2.0,
    )
    controls.controller.state.config = replace(controls.controller.state.config, exposure=exposure)
    panel = _panel(controls, right_panel)
    panel.show()
    _wait(qapp, panel)

    mirrors = [mirror for mirror in panel.findChildren(CompactSlider) if mirror.label.text() == "Grade"]
    assert len(mirrors) == 2
    committed = []
    controls.tone_sidebar.grade_trim_slider.valueCommitted.connect(committed.append)
    mirrors[0].mirror_value(3.0, commit=True)
    assert controls.tone_sidebar.ch_btn.currentIndex() == 1
    assert committed[0] == pytest.approx(3.0)


def test_a_non_slider_change_shows_and_jumps_to_its_card(controls, right_panel, qapp):
    section = CollapsibleSection("Raw Decode")
    right_panel._sections.append(section)
    controls.controller.state.config = replace(
        controls.controller.state.config,
        process=replace(controls.controller.state.config.process, linear_raw=True),
    )
    panel = _panel(controls, right_panel)
    panel.show()
    _wait(qapp, panel)

    buttons = [button for button in panel._body.findChildren(QPushButton) if button.text().startswith("White Balance")]
    assert buttons
    buttons[0].click()
    assert right_panel.revealed == [section]


def test_panel_visibility_is_persisted(qapp):
    splitter = QSplitter()
    modified = QWidget()
    reference = QWidget()
    canvas = QWidget()
    for widget in (modified, reference, canvas):
        splitter.addWidget(widget)
    modified.hide()
    reference.hide()
    modified.setMinimumWidth(ModifiedPanel.MIN_WIDTH)
    modified.setMaximumWidth(ModifiedPanel.MAX_WIDTH)
    splitter.show()
    splitter.resize(900, 100)
    qapp.processEvents()
    stub = SimpleNamespace(
        modified_panel=modified,
        reference_pane=reference,
        central_splitter=splitter,
        controller=MagicMock(),
    )
    stub.controller.session.repo.save_global_setting = MagicMock()
    MainWindow.toggle_modified_panel(stub)

    assert modified.isVisibleTo(splitter)
    assert splitter.sizes()[0] > 0
    assert modified.maximumWidth() == ModifiedPanel.MAX_WIDTH
    assert splitter.sizes()[0] == ModifiedPanel.DEFAULT_WIDTH
    stub.controller.session.repo.save_global_setting.assert_any_call("panel_modified_visible", True)

    MainWindow.toggle_modified_panel(stub)
    assert not modified.isVisibleTo(splitter)
    stub.controller.session.repo.save_global_setting.assert_any_call("panel_modified_visible", False)


def test_a_card_reset_drives_the_original(controls, right_panel, qapp):
    original = CollapsibleSection("Metering")
    right_panel._sections.append(original)
    controls.controller.state.config = replace(
        controls.controller.state.config,
        process=replace(controls.controller.state.config.process, luma_range_clip=20),
    )
    panel = _panel(controls, right_panel)
    panel.show()
    _wait(qapp, panel)

    cards = [card for card in panel.findChildren(CollapsibleSection) if card.title_label.text().startswith("Metering")]
    assert [card.modified_count for card in cards] == [1]
    resets = []
    original.reset_requested.connect(lambda: resets.append(True))
    cards[0].reset_requested.emit()
    assert resets == [True]


def test_a_card_toggle_syncs_the_original(controls, right_panel, qapp):
    original = CollapsibleSection("Metering", expanded=False)
    right_panel._sections.append(original)
    controls.controller.state.config = replace(
        controls.controller.state.config,
        process=replace(controls.controller.state.config.process, luma_range_clip=20),
    )
    panel = _panel(controls, right_panel)
    panel.show()
    _wait(qapp, panel)

    cards = [card for card in panel.findChildren(CollapsibleSection) if card.title_label.text().startswith("Metering")]
    cards[0].toggle_button.setChecked(True)
    assert original.toggle_button.isChecked()


def test_modified_cards_stack_compactly(controls, right_panel, qapp):
    controls.controller.state.config = replace(
        controls.controller.state.config,
        exposure=replace(controls.controller.state.config.exposure, density=1.4),
        process=replace(controls.controller.state.config.process, luma_range_clip=20),
    )
    panel = _panel(controls, right_panel)
    panel.resize(280, 700)
    panel.show()
    _wait(qapp, panel)

    cards = sorted(panel.findChildren(CollapsibleSection), key=lambda card: card.y())
    card_indices = [panel._layout.indexOf(card) for card in cards]
    assert len(card_indices) >= 2
    assert panel._layout.spacing() == THEME.space_lg
    assert all(panel._layout.stretch(index) == 0 for index in card_indices)
    assert panel._layout.itemAt(panel._layout.count() - 1).spacerItem() is not None


def test_ai_settings_show_on_their_card(controls, right_panel, qapp):
    original = CollapsibleSection("AI Recognition")
    right_panel._sections.append(original)
    controls.controller.state.config = replace(
        controls.controller.state.config,
        process=replace(
            controls.controller.state.config.process,
            ai_metering_region=True,
            ai_metering_expand=12.0,
            ai_face_priority=True,
            ai_face_weight=70.0,
        ),
    )
    panel = _panel(controls, right_panel)
    panel.show()
    _wait(qapp, panel)

    cards = [
        widget
        for index in range(panel._layout.count())
        if (widget := panel._layout.itemAt(index).widget()) is not None
        and isinstance(widget, CollapsibleSection)
        and widget.title_label.text().startswith("AI Recognition")
    ]
    assert [card.modified_count for card in cards] == [4]
    assert len(cards[0].findChildren(CompactSlider)) == 2

    buttons = [button for button in panel._body.findChildren(QPushButton) if button.text().startswith("AI Metering Region")]
    buttons[0].click()
    assert right_panel.revealed == [original]

    controls.controller.state.config = replace(
        controls.controller.state.config,
        process=replace(controls.controller.state.config.process, ai_metering_region=False),
    )
    _wait(qapp, panel)
    cards = [
        widget
        for index in range(panel._layout.count())
        if (widget := panel._layout.itemAt(index).widget()) is not None
        and isinstance(widget, CollapsibleSection)
        and widget.title_label.text().startswith("AI Recognition")
    ]
    assert [card.modified_count for card in cards] == [3]

    controls.controller.state.config = replace(
        controls.controller.state.config,
        process=replace(
            controls.controller.state.config.process,
            ai_metering_expand=3.0,
            ai_face_priority=False,
            ai_face_weight=50.0,
        ),
    )
    _wait(qapp, panel)
    cards = [
        widget
        for index in range(panel._layout.count())
        if (widget := panel._layout.itemAt(index).widget()) is not None
        and isinstance(widget, CollapsibleSection)
        and widget.title_label.text().startswith("AI Recognition")
    ]
    assert not cards
