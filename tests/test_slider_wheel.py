"""The mouse wheel on a focused slider: what one notch moves once the panel has synced, and what many small events move."""

import pytest
from conftest import FakeController, FakeRepo
from PyQt6.QtCore import QPoint, QPointF, Qt
from PyQt6.QtGui import QWheelEvent

from negpy.desktop.view.sidebar.right_panel import RightPanel
from negpy.desktop.view.widgets.sliders import CompactSlider, KelvinSlider, PillSlider, clone_slider


def _turn(track: PillSlider, angle: int, phase: Qt.ScrollPhase = Qt.ScrollPhase.NoScrollPhase) -> QWheelEvent:
    at = QPointF(5.0, 5.0)
    # macOS gives a plain wheel a pixel delta too, so only the phase tells a trackpad apart.
    event = QWheelEvent(at, at, QPoint(0, 2), QPoint(0, angle), Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, phase, False)
    track.wheelEvent(event)
    return event


def _slow_notch(slider: CompactSlider, direction: int) -> float:
    """One notch, then the panel's sync, which puts the track on the value shown."""
    before = slider.value()
    _turn(slider.slider, 120 * direction)
    slider.setValue(slider.value())
    return slider.value() - before


@pytest.fixture
def focused(monkeypatch):
    sliders: list[CompactSlider] = []

    def focus(slider: CompactSlider) -> CompactSlider:
        monkeypatch.setattr(slider.slider, "hasFocus", lambda: True)
        sliders.append(slider)
        return slider

    yield focus
    # A value left waiting would go out in a later test.
    for slider in sliders:
        slider.timer.stop()
        slider.max_wait.stop()


@pytest.fixture(scope="module")
def panel(qapp):
    """Its sliders are tested as clones, which run no card's binding."""
    return RightPanel(FakeController(FakeRepo()))


def _grade() -> CompactSlider:
    return CompactSlider("ISO-R Grade", 50.0, 180.0, 110.0, step=1.0, inverted=True, unit=" R")


@pytest.mark.parametrize("name, start", [("grade_slider", 84.0), ("shadow_grade_slider", 0.0), ("highlight_grade_slider", 0.0)])
def test_slow_notches_move_the_grades_one_step_each(panel, focused, name, start):
    slider = focused(clone_slider(getattr(panel.controls_panel.tone_sidebar, name)))
    slider.setValue(start)
    assert [_slow_notch(slider, 1) for _ in range(8)] == [-1.0] * 8
    assert [_slow_notch(slider, -1) for _ in range(8)] == [1.0] * 8


def test_a_notch_shows_on_every_slider_of_the_right_panel(panel, focused):
    still = []
    for slider in panel.findChildren(CompactSlider):
        # From the low end, where one direction has room.
        slider = focused(clone_slider(slider))
        slider.setValue(slider._min)
        if not (_slow_notch(slider, 1) or _slow_notch(slider, -1)):
            still.append(slider.label.text())
    assert still == []


@pytest.mark.parametrize(
    "build, moved",
    [
        (lambda: CompactSlider("Print Density", 0.0, 2.0, 1.0), 0.03),
        (lambda: CompactSlider("Fine Rotation", -45.0, 45.0, 0.0, step=0.1), 0.1),
        (lambda: CompactSlider("Brush Size", 2.0, 64.0, 20.0, step=1.0, precision=1), 3.0),
        (lambda: KelvinSlider("Temperature"), -30.0),
    ],
    ids=["fine step", "tenths", "whole steps", "mired travel"],
)
def test_a_notch_that_shows_keeps_its_size(qapp, focused, build, moved):
    assert _slow_notch(focused(build()), 1) == pytest.approx(moved)


@pytest.mark.parametrize("events", [2, 4, 8])
def test_a_notch_in_parts_moves_as_far_as_a_whole_one(qapp, focused, events):
    slider = focused(_grade())
    for _ in range(events):
        _turn(slider.slider, 120 // events)
    assert slider.value() == 109.0


def test_a_trackpad_keeps_qts_own_pace(qapp, focused):
    slider = focused(_grade())
    for phase in [Qt.ScrollPhase.ScrollUpdate] * 5 + [Qt.ScrollPhase.ScrollMomentum] * 15:
        _turn(slider.slider, 160, phase)
    assert slider.value() == 108.0
    _turn(slider.slider, 120)
    assert slider.value() == 107.0


@pytest.mark.parametrize("angle, phase", [(160, Qt.ScrollPhase.ScrollUpdate), (160, Qt.ScrollPhase.NoScrollPhase)])
def test_a_slider_with_a_page_step_of_its_own_scrolls_by_it(qapp, monkeypatch, angle, phase):
    """The tile size in the film strip dialog."""
    track = PillSlider()
    monkeypatch.setattr(track, "hasFocus", lambda: True)
    track.setRange(0, 400)
    track.setSingleStep(10)
    track.setPageStep(40)
    track.setValue(200)
    _turn(track, angle, phase)
    assert (abs(track.value() - 200), track.pageStep()) == (40, 40)


def test_the_wheel_over_a_slider_without_focus_scrolls_the_panel(qapp):
    slider = _grade()
    event = _turn(slider.slider, 120)
    assert (slider.value(), event.isAccepted()) == (110.0, False)
