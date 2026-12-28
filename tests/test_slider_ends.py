"""A press beside the handle of a slider: one step to that side, ten with Shift, one commit per release."""

from unittest.mock import patch

import pytest
from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from negpy.desktop.view.widgets.sliders import CompactSlider, KelvinSlider

LEFT = Qt.MouseButton.LeftButton


def _slider(**kwargs) -> tuple[CompactSlider, list[float]]:
    slider = CompactSlider("Grade", 0.0, 5.0, 2.0, step=0.05, **kwargs)
    slider.resize(360, 21)
    slider.show()
    committed: list[float] = []
    slider.valueCommitted.connect(committed.append)
    return slider, committed


def _end(slider: CompactSlider, side: int) -> QPoint:
    """The middle of the left (-1) or right (1) end."""
    track = slider.slider
    return QPoint(8 if side < 0 else track.width() - 8, track.height() // 2)


def test_a_press_steps_once_and_the_release_commits(qapp):
    slider, committed = _slider()
    QTest.mousePress(slider.slider, LEFT, pos=_end(slider, 1))
    assert slider.value() == 2.05
    assert committed == []
    QTest.mouseRelease(slider.slider, LEFT, pos=_end(slider, 1))
    assert committed == [2.05]
    QTest.mouseClick(slider.slider, LEFT, pos=_end(slider, -1))
    assert committed == [2.05, 2.0]


def test_a_held_press_repeats_until_the_release(qapp):
    slider, committed = _slider()
    QTest.mousePress(slider.slider, LEFT, pos=_end(slider, 1))
    slider.slider._repeat.timeout.emit()
    slider.slider._repeat.timeout.emit()
    assert slider.value() == 2.15
    assert slider.slider._repeat.isActive()
    QTest.mouseRelease(slider.slider, LEFT, pos=_end(slider, 1))
    assert not slider.slider._repeat.isActive()
    assert committed == [2.15]


def test_a_step_held_while_the_slider_locks_stops_and_commits(qapp):
    slider, committed = _slider()
    QTest.mousePress(slider.slider, LEFT, pos=_end(slider, 1))
    slider.setEnabled(False)
    assert not slider.slider._repeat.isActive()
    assert committed == [2.05]


def _handle(slider: CompactSlider) -> QPoint:
    return QPoint(round(slider.slider._handle_x()), slider.slider.height() // 2)


def test_a_press_anywhere_beside_the_handle_steps_to_that_side(qapp):
    slider, committed = _slider()
    x = _handle(slider)
    QTest.mouseClick(slider.slider, LEFT, pos=x + QPoint(20, 0))
    QTest.mouseClick(slider.slider, LEFT, pos=x + QPoint(80, 0))
    QTest.mouseClick(slider.slider, LEFT, pos=x - QPoint(80, 0))
    assert committed == [2.05, 2.1, 2.05]


def test_a_double_click_steps_beside_the_handle_and_resets_on_it(qapp):
    slider, _ = _slider()
    slider.setValue(4.0)
    for kind in (QTest.mousePress, QTest.mouseRelease, QTest.mouseDClick, QTest.mouseRelease):
        kind(slider.slider, LEFT, pos=_end(slider, 1))
    assert slider.value() == 4.1
    QTest.mouseClick(slider.slider, LEFT, pos=_handle(slider))
    assert slider.value() == 4.1
    QTest.mouseDClick(slider.slider, LEFT, pos=_handle(slider))
    assert slider.value() == 2.0


@pytest.mark.parametrize("part", ["name", "handle", "value"])
def test_a_double_click_does_not_reset_a_locked_slider(qapp, part):
    slider, committed = _slider()
    slider.setValue(4.0)
    slider.setEnabled(False)
    widget, at = {
        "name": (slider.label, slider.label.rect().center()),
        "handle": (slider.slider, _handle(slider)),
        "value": (slider.spin.lineEdit(), slider.spin.lineEdit().rect().center()),
    }[part]
    QTest.mouseDClick(widget, LEFT, pos=at)
    assert slider.value() == 4.0 and committed == []
    slider.setEnabled(True)
    QTest.mouseDClick(widget, LEFT, pos=at)
    # A double-click on the value selects it to type over.
    assert (slider.value(), committed) == ((4.0, []) if part == "value" else (2.0, [2.0]))


def _send(slider: CompactSlider, kind: QEvent.Type, pos: QPoint) -> None:
    QApplication.sendEvent(slider.slider, QMouseEvent(kind, QPointF(pos), LEFT, LEFT, Qt.KeyboardModifier.NoModifier))


def test_fast_clicks_do_not_reset_when_the_handle_arrives_under_the_pointer(qapp):
    slider = CompactSlider("Frames", 0.0, 4.0, 0.0, step=1.0, precision=1)
    slider.resize(360, 21)
    slider.show()
    at = QPoint(round(slider.slider._x_from_pos(0.25)), 10)
    _send(slider, QEvent.Type.MouseButtonPress, at)
    _send(slider, QEvent.Type.MouseButtonRelease, at)
    assert slider.value() == 1.0
    _send(slider, QEvent.Type.MouseButtonDblClick, at)
    _send(slider, QEvent.Type.MouseButtonRelease, at)
    assert slider.value() == 1.0


def test_a_press_on_the_padding_beside_the_handle_steps(qapp):
    slider, committed = _slider()
    at = slider.slider.mapTo(slider, _end(slider, -1))
    for kind, button in (
        (QEvent.Type.MouseButtonPress, slider.mousePressEvent),
        (QEvent.Type.MouseButtonRelease, slider.mouseReleaseEvent),
    ):
        button(QMouseEvent(kind, QPointF(at.x(), 0), LEFT, LEFT, Qt.KeyboardModifier.NoModifier))
    assert committed == [1.95]


@pytest.mark.parametrize("modifier", [Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ControlModifier])
def test_a_drag_or_a_reset_from_the_padding_works_as_on_the_bar(qapp, modifier):
    slider, committed = _slider()
    slider.setValue(4.0)
    start = slider.slider.mapTo(slider, _handle(slider)).x()
    slider.mousePressEvent(QMouseEvent(QEvent.Type.MouseButtonPress, QPointF(start, 0), LEFT, LEFT, modifier))
    slider.mouseMoveEvent(QMouseEvent(QEvent.Type.MouseMove, QPointF(0, 0), LEFT, LEFT, modifier))
    slider.mouseReleaseEvent(QMouseEvent(QEvent.Type.MouseButtonRelease, QPointF(0, 0), LEFT, LEFT, modifier))
    assert committed == [2.0 if modifier else 0.0]


@pytest.mark.parametrize("inverted", [False, True])
def test_a_press_that_moves_becomes_a_drag_with_one_commit(qapp, inverted):
    slider, committed = _slider(inverted=inverted)
    track = slider.slider
    seen: list[str] = []
    slider.dragStarted.connect(lambda: seen.append("start"))
    slider.dragEnded.connect(lambda: seen.append("end"))
    press = _end(slider, 1)
    QTest.mousePress(track, LEFT, pos=press)
    QTest.mouseMove(track, press - QPoint(2, 0))
    assert seen == [] and track._repeat.isActive()
    QTest.mouseMove(track, track.rect().center())
    assert abs(slider.value() - 2.5) < 0.05
    assert seen == ["start"] and not track._repeat.isActive()
    QTest.mouseMove(track, QPoint(track.width(), 5))
    assert slider.value() == (0.0 if inverted else 5.0)
    QTest.mouseRelease(track, LEFT, pos=QPoint(track.width(), 5))
    assert seen == ["start", "end"]
    assert committed == [slider.value()]


@pytest.mark.parametrize("inverted", [False, True])
def test_fast_clicks_on_a_sign_stop_at_the_limit(qapp, inverted):
    """A click that grabs the handle there makes the next one a double-click, which resets."""
    slider, _ = _slider(inverted=inverted)
    track = slider.slider
    for x, limit in ((track.END_WIDTH - 1, 0.0), (track.width() - track.END_WIDTH, 5.0)):
        limit = 5.0 - limit if inverted else limit
        slider.setValue(abs(limit - 0.1))
        for click in range(6):
            (QTest.mouseDClick if click % 2 else QTest.mouseClick)(track, LEFT, pos=QPoint(x, 10))
        assert slider.value() == limit


def test_a_press_on_the_handle_grabs_it_where_it_is(qapp):
    slider, committed = _slider()
    at = _handle(slider) + QPoint(8, 0)  # the handle is drawn to 7
    QTest.mouseClick(slider.slider, LEFT, pos=at)
    assert slider.value() == 2.0 and committed == []
    QTest.mousePress(slider.slider, LEFT, pos=at)
    QTest.mouseMove(slider.slider, at + QPoint(30, 0))
    assert abs(slider.slider._handle_x() - (at.x() - 8 + 30)) <= 1
    QTest.mouseRelease(slider.slider, LEFT, pos=at + QPoint(30, 0))


def test_a_shift_drag_beside_the_handle_starts_at_the_value_before_the_press(qapp):
    slider, _ = _slider()
    shift = Qt.KeyboardModifier.ShiftModifier
    slider.slider.press_at(_end(slider, 1).x(), shift)
    slider.slider.drag_to(_end(slider, 1).x() - 20, shift)
    assert 1.9 < slider.value() < 2.0
    slider.slider.release()


def test_plus_raises_the_number_and_the_handle_moves_to_the_pressed_end(qapp):
    grade, _ = _slider(inverted=True)
    kelvin = KelvinSlider("Temperature")
    kelvin.resize(360, 21)
    kelvin.show()
    for slider in (grade, kelvin):
        assert not slider.slider.right_raises
        before, x = slider.value(), slider.slider._handle_x()
        QTest.mouseClick(slider.slider, LEFT, pos=_end(slider, -1))
        assert slider.value() > before
        assert slider.slider._handle_x() < x


def test_shift_steps_by_ten_and_the_range_clamps(qapp):
    slider, _ = _slider()
    with patch("negpy.desktop.view.widgets.sliders.QApplication.keyboardModifiers", return_value=Qt.KeyboardModifier.ShiftModifier):
        slider.step(-1)
        assert slider.value() == 1.5
        for _ in range(10):
            slider.step(-1)
    assert slider.value() == 0.0


def test_a_step_marks_the_row_edited(qapp):
    slider, _ = _slider()
    slider.step(1)
    assert slider.property("edited")


def test_a_kelvin_step_moves_by_its_own_step(qapp):
    slider = KelvinSlider("Temperature")
    slider.step(1)
    assert slider.value() == 5550.0


def test_the_value_field_is_as_wide_as_its_widest_value(qapp):
    for slider in (
        KelvinSlider("Temperature"),
        CompactSlider("Cyan", -1.0, 1.0, 0.0),
        CompactSlider("Grade", 0, 200, 110, step=1.0, unit=" R"),
    ):
        spin = slider.spin
        fm = spin.fontMetrics()
        widest = max(
            fm.horizontalAdvance(f"{spin.prefix()}{spin.textFromValue(v)}{spin.suffix()}") for v in (spin.minimum(), spin.maximum())
        )
        assert widest < spin.sizeHint().width() <= widest + 12


def test_a_step_finer_than_the_shown_decimals_still_moves(qapp):
    slider = CompactSlider("Feather", 0.0, 0.15, 0.04, step=0.005, precision=1000)
    slider.step(1)
    assert slider.value() == 0.05


def test_a_log_slider_steps_over_the_gap_below_its_floor(qapp):
    from negpy.desktop.view.widgets.sliders import LogSlider

    slider = LogSlider("Capture Delay", 0, 10, 0, log_floor=0.1, unit=" s")
    slider.step(1)
    assert slider.value() == 0.1
    slider.step(-1)
    assert slider.value() == 0.0
