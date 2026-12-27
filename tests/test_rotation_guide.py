from unittest.mock import MagicMock

import pytest
from PyQt6 import sip
from PyQt6.QtCore import QObject, QPoint, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QImage, QPainter
from PyQt6.QtTest import QTest

from negpy.desktop.controller import AppController
from negpy.desktop.session import AppState, ToolMode
from negpy.desktop.view.canvas.overlay import CanvasOverlay, grid_interior_fractions
from negpy.desktop.view.sidebar.geometry import GeometrySidebar
from negpy.desktop.view.sidebar.lens import LensSidebar


def test_rotation_grid_toggles_with_timer() -> None:
    overlay = CanvasOverlay(AppState())
    assert overlay._rotation_grid_visible is False

    overlay.show_rotation_grid()
    assert overlay._rotation_grid_visible is True
    assert overlay._rotation_grid_timer.isActive()

    overlay._hide_rotation_grid()
    assert overlay._rotation_grid_visible is False


def test_grid_interior_fractions() -> None:
    assert grid_interior_fractions(3) == [1 / 3, 2 / 3]
    assert len(grid_interior_fractions(10)) == 9


def test_draw_rotation_grid_paints_without_error() -> None:
    overlay = CanvasOverlay(AppState())
    img = QImage(64, 64, QImage.Format.Format_ARGB32)
    painter = QPainter(img)
    try:
        overlay._draw_rotation_grid(painter, QRectF(0, 0, 64, 64))
    finally:
        painter.end()


def test_letting_go_hides_the_grid_and_the_trimmed_wedge_at_once() -> None:
    overlay = CanvasOverlay(AppState())
    overlay.show_rotation_grid()
    overlay._crop_preview_visible = True
    overlay._crop_preview_timer.start(1000)

    overlay.hide_rotation_guides()
    assert not overlay._rotation_grid_visible and not overlay._crop_preview_visible
    assert not overlay._rotation_grid_timer.isActive() and not overlay._crop_preview_timer.isActive()


class _Guide(QObject):
    """The controller's guide signals, in the order they come."""

    rotation_guide_requested = pyqtSignal()
    rotation_guide_dropped = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[str] = []
        self.rotation_guide_requested.connect(lambda: self.calls.append("show"))
        self.rotation_guide_dropped.connect(lambda: self.calls.append("hide"))


@pytest.fixture
def slider_of(qapp):
    """A sidebar's slider by name. The sidebar is destroyed with the test, not later by the garbage collector."""
    sidebars = []

    def make(name: str, guide: _Guide):
        controller = MagicMock(state=AppState(), rotation_guide_dropped=guide.rotation_guide_dropped)
        controller.show_rotation_guide.side_effect = guide.rotation_guide_requested.emit
        controller.finish_warp_drag.side_effect = guide.rotation_guide_dropped.emit
        controller.begin_warp_drag.side_effect = lambda: guide.calls.append("begin")
        sidebar = (LensSidebar if name == "distortion_slider" else GeometrySidebar)(controller)
        sidebar.update_config_section = MagicMock()
        sidebars.append(sidebar)
        return getattr(sidebar, name)

    yield make
    for sidebar in sidebars:
        sip.delete(sidebar)


@pytest.mark.parametrize("name", ["fine_rot_slider", "converge_v_slider", "converge_h_slider", "distortion_slider"])
@pytest.mark.parametrize("end", ["elsewhere", "back at the start"])
def test_the_release_is_the_last_word_on_the_grid(slider_of, name, end) -> None:
    guide = _Guide()
    slider = slider_of(name, guide)
    start = slider.slider.value()
    slider.slider.setSliderDown(True)
    assert guide.calls == ["begin"]
    guide.calls.clear()
    slider.slider.setValue(start + 40)
    QTest.qWait(60)
    assert guide.calls and set(guide.calls) == {"show"}
    if end == "back at the start":
        slider.slider.setValue(start)
    slider.slider.setSliderDown(False)
    assert guide.calls[-1] == "hide"
    seen = len(guide.calls)
    QTest.qWait(60)
    assert len(guide.calls) == seen


def test_a_drag_on_the_label_ends_like_one_on_the_handle(slider_of) -> None:
    guide = _Guide()
    slider = slider_of("fine_rot_slider", guide)
    QTest.mousePress(slider.label, Qt.MouseButton.LeftButton, pos=QPoint(2, 2))
    QTest.mouseMove(slider.label, QPoint(60, 2))
    QTest.qWait(60)
    QTest.mouseRelease(slider.label, Qt.MouseButton.LeftButton, pos=QPoint(60, 2))
    assert "show" in guide.calls and guide.calls[-1] == "hide"


def test_the_grid_stays_a_moment_after_a_single_step(slider_of) -> None:
    guide = _Guide()
    slider_of("fine_rot_slider", guide).adjust_by(0.1)
    assert guide.calls and set(guide.calls) == {"show"}


def test_the_crop_tools_handle_drops_the_grid_on_release() -> None:
    guide = _Guide()
    ctl = MagicMock(state=AppState(active_tool=ToolMode.CROP_MANUAL))
    ctl.rotation_guide_requested, ctl.rotation_guide_dropped = guide.rotation_guide_requested, guide.rotation_guide_dropped
    AppController.handle_crop_rotation_changed(ctl, 2.0, persist=False)
    assert guide.calls == ["show"]
    AppController.handle_crop_rotation_changed(ctl, 2.0, persist=True)
    assert guide.calls == ["show", "hide"]


def test_a_slider_release_reaches_the_canvas_through_the_controller() -> None:
    guide = _Guide()
    ctl = MagicMock(state=AppState(), _unsettled=False, rotation_guide_dropped=guide.rotation_guide_dropped)
    AppController.finish_warp_drag(ctl)
    assert guide.calls == ["hide"]
