from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QLabel, QPushButton, QSplitter, QWidget

from conftest import FakeController, FakeRepo
from negpy.desktop.view.main_window import MainWindow
from negpy.desktop.view.sidebar.controls_panel import ControlsPanel
from negpy.desktop.view.sidebar.modified_panel import ModifiedPanel
from negpy.desktop.view.widgets.sliders import CompactSlider


@pytest.fixture(scope="module")
def controls(qapp):
    return ControlsPanel(FakeController(FakeRepo()))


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
    assert not panel._layout.count()


def test_a_modified_slider_appears_and_drives_the_original(controls, right_panel, qapp):
    controls.controller.state.config = replace(
        controls.controller.state.config, exposure=replace(controls.controller.state.config.exposure, density=1.4)
    )
    panel = _panel(controls, right_panel)
    panel.show()
    _wait(qapp, panel)

    mirrors = panel.findChildren(CompactSlider)
    assert [mirror.label.text() for mirror in mirrors] == ["Print Density"]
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
    section = QWidget()
    section.title_label = QLabel("Raw Decode")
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
    modified.setMinimumWidth(220)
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
    stub.controller.session.repo.save_global_setting.assert_any_call("panel_modified_visible", True)

    MainWindow.toggle_modified_panel(stub)
    assert not modified.isVisibleTo(splitter)
    stub.controller.session.repo.save_global_setting.assert_any_call("panel_modified_visible", False)
