import time
from types import SimpleNamespace

import pytest
from PyQt6.QtCore import QEvent, QObject, QPoint, QPointF, Qt
from PyQt6.QtGui import QCursor, QWheelEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QFrame, QListWidget, QPushButton, QSlider, QVBoxLayout, QWidget

from negpy.desktop.view.widgets import wheel_glide
from negpy.desktop.view.widgets.sub_tabs import PageScroll, tab_page
from negpy.desktop.view.widgets.wheel_glide import WheelGlide

NOTCH = 60  # px: three lines of 20
SPRING_MS = wheel_glide._SPRING_MS


@pytest.fixture(autouse=True)
def _slow_glide(monkeypatch):
    """Slow enough that a busy machine still sees the page on its way."""
    monkeypatch.setattr(wheel_glide, "_SPRING_MS", 100.0)


@pytest.fixture
def scroll(qapp):
    card = QFrame()
    card.setFixedHeight(2000)
    area = PageScroll(tab_page(card))
    area.resize(400, 300)
    area.show()
    QTest.qWait(20)
    return area


def _wheel(target, delta: int, phase=Qt.ScrollPhase.NoScrollPhase, modifiers=Qt.KeyboardModifier.NoModifier) -> bool:
    """Turn the wheel over target; whether it took the event. The pixelDelta is what macOS adds for a mouse too."""
    at = QPointF(target.rect().center())
    buttons = Qt.MouseButton.NoButton
    event = QWheelEvent(at, target.mapToGlobal(at), QPoint(0, 2), QPoint(0, delta), buttons, modifiers, phase, False)
    QApplication.sendEvent(target, event)
    return event.isAccepted()


def _list_of_rows(glides: bool = True) -> QListWidget:
    rows = QListWidget()
    rows.addItems([f"Row {i}" for i in range(60)])
    if glides:
        WheelGlide(rows)
    rows.resize(200, 160)
    rows.show()
    QTest.qWait(20)
    return rows


class _Clock:
    """Stands in for the glide's QElapsedTimer; now is in ms."""

    now = began = 0

    def start(self) -> None:
        self.began = self.now

    def nsecsElapsed(self) -> int:  # noqa: N802
        return (self.now - self.began) * 1_000_000


def _frames(glide, clock, count: int = 500) -> list[int]:
    """What the bar shows at each of the next frames, 16 ms apart, at most until the glide ends."""
    seen = []
    while glide._timer.isActive() and len(seen) < count:
        clock.now += 16
        glide._step()
        seen.append(glide._bar.value())
    return seen


class _Moves(QObject):
    count = 0

    def eventFilter(self, _obj, event) -> bool:  # noqa: N802
        self.count += event.type() == QEvent.Type.MouseMove
        return False


def _until(done) -> None:
    limit = time.monotonic() + 10
    while not done():
        assert time.monotonic() < limit
        QTest.qWait(2)


def _positions(bar) -> list[int]:
    """The values the bar shows until its glide is over."""
    seen = [bar.value()]
    bar.valueChanged.connect(seen.append)
    _until(lambda: not bar.findChild(WheelGlide)._timer.isActive())
    bar.valueChanged.disconnect(seen.append)
    return seen


@pytest.mark.parametrize("over", ["page", "scroll bar"])
def test_a_wheel_notch_glides_the_page_to_where_qt_would_jump(scroll, over):
    bar = scroll.verticalScrollBar()
    target = bar if over == "scroll bar" else scroll.viewport()
    assert _wheel(target, -120)
    down = _positions(bar)
    assert down[0] < NOTCH and down[-1] == NOTCH
    assert len(down) > 3 and down == sorted(down)

    assert _wheel(target, 120)
    assert _positions(bar)[-1] == 0


def test_notches_during_a_glide_add_up(scroll):
    bar = scroll.verticalScrollBar()
    for _ in range(4):
        _wheel(scroll.viewport(), -120)
        QTest.qWait(20)
    assert 0 < bar.value() < 4 * NOTCH
    assert _positions(bar)[-1] == 4 * NOTCH


def test_an_even_spin_runs_evenly(scroll, monkeypatch):
    """Every millisecond of ten notches: neither the position nor the speed jumps, also not at a notch or
    when the page grows."""
    monkeypatch.setattr(wheel_glide, "_SPRING_MS", SPRING_MS)
    bar = scroll.verticalScrollBar()
    glide = bar.findChild(WheelGlide)
    clock = glide._clock = _Clock()
    seen = []
    for clock.now in range(700):
        if clock.now % 50 == 0 and clock.now < 500:
            _wheel(scroll.viewport(), -120)
        if clock.now % 50 == 20:
            bar.setMaximum(bar.maximum() + 10)
        seen.append(glide._now()[0])
    steps = [b - a for a, b in zip(seen, seen[1:])]
    assert min(steps) >= 0 and 1.2 < max(steps) < 2
    assert max(abs(b - a) for a, b in zip(steps, steps[1:])) < 0.15
    assert seen[-1] == pytest.approx(10 * NOTCH, abs=0.5)


@pytest.mark.parametrize(("hertz", "ms"), [(60, 16), (120, 8), (0, 16)])
def test_a_glide_draws_once_per_frame_of_the_screen(scroll, hertz, ms):
    bar = scroll.verticalScrollBar()
    bar.screen = lambda: SimpleNamespace(refreshRate=lambda: hertz)
    _wheel(scroll.viewport(), -120)
    assert bar.findChild(WheelGlide)._timer.interval() == ms


def test_the_systems_scroll_speed_counts(scroll):
    lines = QApplication.wheelScrollLines()
    QApplication.setWheelScrollLines(1)
    try:
        _wheel(scroll.viewport(), -120)
    finally:
        QApplication.setWheelScrollLines(lines)
    assert _positions(scroll.verticalScrollBar())[-1] == NOTCH / 3


@pytest.mark.parametrize("modifier", [Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.ShiftModifier])
def test_a_modifier_still_turns_the_page_at_once(scroll, modifier):
    bar = scroll.verticalScrollBar()
    _wheel(scroll.viewport(), -120, modifiers=modifier)
    assert bar.value() == bar.pageStep()


@pytest.mark.parametrize(
    ("delta", "phase"), [(-60, Qt.ScrollPhase.NoScrollPhase), (-60, Qt.ScrollPhase.ScrollUpdate), (0, Qt.ScrollPhase.ScrollBegin)]
)
def test_a_small_step_ends_a_glide_where_it_was_going(scroll, delta, phase):
    """A flick whose first event is a whole notch would otherwise trail behind the fingers to its end."""
    bar = scroll.verticalScrollBar()
    _wheel(scroll.viewport(), -120)
    _wheel(scroll.viewport(), delta, phase)
    assert bar.value() == NOTCH - delta // 2
    assert _positions(bar) == [NOTCH - delta // 2]


def test_a_mouse_glides_again_soon_after_a_touchpad(scroll, monkeypatch):
    monkeypatch.setattr(wheel_glide, "_FINE_MS", 30)
    bar = scroll.verticalScrollBar()
    _wheel(scroll.viewport(), -30)
    QTest.qWait(60)
    _wheel(scroll.viewport(), -120)
    assert bar.value() == 15
    assert _positions(bar)[-1] == 15 + NOTCH


def test_a_touchpad_flick_without_a_phase_never_waits_for_a_glide(scroll, monkeypatch):
    """Windows and X11 send no phase, and a fast flick passes a whole notch per event, some of them exactly."""
    monkeypatch.setattr(wheel_glide, "_FINE_MS", 60_000)
    bar, moved = scroll.verticalScrollBar(), []
    for delta in (-46, -96, -144, -240, -120, -84, -30):
        before = bar.value()
        _wheel(scroll.viewport(), delta)
        moved.append(bar.value() - before)
        QTest.qWait(8)
    assert moved == [23, 48, 72, 120, 60, 42, 15]


def test_a_notch_back_up_counts_when_the_page_became_shorter_during_the_glide(scroll):
    """Also when the glide still has the speed to run past the new end."""
    bar = scroll.verticalScrollBar()
    bar.setValue(bar.maximum() - 600)
    glide = bar.findChild(WheelGlide)
    clock = glide._clock = _Clock()
    for _ in range(8):
        _wheel(scroll.viewport(), -120)
    clock.now = 100
    glide._step()
    bar.setMaximum(bar.value() + 20)
    _wheel(scroll.viewport(), 120)
    seen = _frames(glide, clock)
    assert max(seen) <= bar.maximum()
    assert seen[-1] == bar.maximum() - NOTCH


def test_a_scroll_down_never_steps_back_when_the_page_becomes_shorter(scroll):
    bar = scroll.verticalScrollBar()
    glide = bar.findChild(WheelGlide)
    clock = glide._clock = _Clock()
    for _ in range(16):
        _wheel(scroll.viewport(), -120)
    seen = _frames(glide, clock, 10)
    bar.setMaximum(bar.value() + 100)
    seen += _frames(glide, clock)
    assert seen == sorted(seen)
    assert seen[-1] == bar.maximum()


def test_a_scroll_up_goes_on_when_the_page_becomes_shorter(scroll):
    bar = scroll.verticalScrollBar()
    bar.setValue(bar.maximum())
    end = bar.maximum() - 5 * NOTCH
    glide = bar.findChild(WheelGlide)
    clock = glide._clock = _Clock()
    for _ in range(5):
        _wheel(scroll.viewport(), 120)
    seen = _frames(glide, clock, 6)
    bar.setMaximum(end + 60)
    seen += _frames(glide, clock)
    assert seen == sorted(seen, reverse=True)
    assert seen[-1] == end


def test_a_scroll_up_goes_on_when_its_next_frame_lays_out_a_shorter_list(qapp):
    rows = _list_of_rows()
    QCursor.setPos(rows.mapToGlobal(rows.rect().center()))  # or the list puts off its layout
    QApplication.processEvents()
    bar = rows.verticalScrollBar()
    bar.setValue(bar.maximum())
    end = bar.maximum() - 15 * bar.singleStep()
    glide = bar.findChild(WheelGlide)
    clock = glide._clock = _Clock()
    for _ in range(5):
        _wheel(rows.viewport(), 120)
    for _ in range(12):
        rows.takeItem(rows.count() - 1)
    clock.now = 40
    glide._step()
    assert bar.value() == bar.maximum() > end
    clock.now = 2000
    _positions(bar)
    assert bar.value() == end


def test_a_page_rebuilt_during_a_scroll_down_never_steps_back(scroll):
    """As short as nothing, and as long as before again, in one go."""
    bar = scroll.verticalScrollBar()
    end = bar.maximum()
    glide = bar.findChild(WheelGlide)
    clock = glide._clock = _Clock()
    for _ in range(16):
        _wheel(scroll.viewport(), -120)
    _frames(glide, clock, 10)
    bar.setMaximum(200)
    bar.setMaximum(end)
    assert set(_frames(glide, clock)) == {200}


@pytest.fixture
def buttons(qapp):
    """Forty buttons below each other, with the pointer over the third."""
    for window in QApplication.topLevelWidgets():
        window.hide()  # one that another test left open would get the pointer's moves
    pointer = QCursor.pos()
    page = QWidget()
    column = QVBoxLayout(page)
    for i in range(40):
        column.addWidget(QPushButton(str(i)))
    scroll = PageScroll(page)
    scroll.setGeometry(60, 40, 300, 400)
    QCursor.setPos(QPoint(700, 700))  # from outside, or offscreen the window never hears that it leaves
    scroll.show()
    QTest.qWait(20)
    QCursor.setPos(page.findChildren(QPushButton)[2].mapToGlobal(QPoint(40, 5)))
    _until(lambda: page.findChildren(QPushButton)[2].underMouse())
    yield scroll
    scroll.close()
    QCursor.setPos(pointer)


def _under_mouse(scroll) -> list[str]:
    return [b.text() for b in scroll.widget().findChildren(QPushButton) if b.underMouse()]


def _window_event(scroll) -> None:
    """One that has nothing to do with the pointer, such as a real window gets with every frame."""
    QApplication.sendEvent(scroll.windowHandle(), QEvent(QEvent.Type.User))


@pytest.mark.parametrize("way", [(1,), (1, -1)], ids=["one pixel", "and back"])
def test_the_control_under_the_pointer_knows_it_after_a_glide(buttons, way):
    """Or a tooltip would open for the one that was there while the pointer still moved."""
    _wheel(buttons.viewport(), -120)
    for dx in way:
        _window_event(buttons)
        QCursor.setPos(QCursor.pos() + QPoint(dx, 0))
        QApplication.processEvents()
    _window_event(buttons)
    _positions(buttons.verticalScrollBar())
    assert _under_mouse(buttons) == [QApplication.widgetAt(QCursor.pos()).text()] != ["2"]


def _moves_until_rest(*bars) -> int:
    QApplication.processEvents()
    seen = _Moves()
    QApplication.instance().installEventFilter(seen)
    for bar in bars:
        _positions(bar)
    QApplication.instance().removeEventFilter(seen)
    return seen.count


@pytest.mark.parametrize("pointer", ["rests", "leaves the window", "holds a button down", "moved before the last notch"])
def test_a_glide_sends_no_pointer_move_of_its_own(buttons, pointer):
    """At rest it would open a tooltip, which in Qt takes a real move, and it would disturb a drag."""
    bar = buttons.verticalScrollBar()
    held = QApplication.widgetAt(QCursor.pos())
    _wheel(buttons.viewport(), -120)
    if pointer == "holds a button down":
        QTest.mousePress(held, Qt.MouseButton.LeftButton)
    if pointer != "rests":
        QCursor.setPos(QCursor.pos() + QPoint(1, 0))
        QApplication.processEvents()
    if pointer == "leaves the window":
        QCursor.setPos(buttons.mapToGlobal(buttons.rect().bottomRight()) + QPoint(50, 50))
    if pointer == "moved before the last notch":
        _wheel(buttons.viewport(), -120)
    _window_event(buttons)
    moves = _moves_until_rest(bar)
    QTest.mouseRelease(held, Qt.MouseButton.LeftButton)
    assert buttons.underMouse() == (pointer != "leaves the window")
    assert bar.value() == (2 * NOTCH if pointer == "moved before the last notch" else NOTCH)
    assert moves == 0


def test_a_spin_that_runs_on_from_a_list_to_its_page_opens_no_tooltip(buttons):
    """In Qt a notch calls off the tooltip of the move before it, whichever of the two it scrolls."""
    rows = QListWidget(buttons.widget())
    rows.addItems([f"Row {i}" for i in range(60)])
    WheelGlide(rows)
    rows.show()
    QTest.qWait(20)
    _wheel(rows.viewport(), -120)
    QCursor.setPos(QCursor.pos() + QPoint(1, 0))
    QApplication.processEvents()
    _wheel(buttons.viewport(), -120)
    assert _moves_until_rest(rows.verticalScrollBar(), buttons.verticalScrollBar()) == 0


@pytest.mark.parametrize("moves_on", [False, True])
def test_a_notch_that_a_slider_takes_calls_off_the_tooltip_too(buttons, moves_on):
    slider = QSlider(Qt.Orientation.Vertical, buttons.widget())
    slider.setGeometry(0, 0, 20, 2000)
    slider.show()
    _wheel(buttons.viewport(), -120)
    QCursor.setPos(QCursor.pos() + QPoint(1, 0))
    QApplication.processEvents()
    at, none = QPointF(5, 200), Qt.MouseButton.NoButton
    notch = (QPoint(), QPoint(0, 120), none, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(buttons.windowHandle(), QWheelEvent(at, buttons.mapToGlobal(at), *notch))
    assert slider.value() > 0
    if moves_on:
        QCursor.setPos(QCursor.pos() + QPoint(1, 0))
    QApplication.processEvents()
    assert bool(_moves_until_rest(buttons.verticalScrollBar())) == moves_on
    assert buttons.verticalScrollBar().value() == NOTCH


@pytest.mark.parametrize("put_back", [False, True])
def test_a_list_refilled_during_a_glide_stays_at_its_top_or_where_it_is_put(qapp, put_back):
    rows = _list_of_rows()
    _wheel(rows.viewport(), -120)
    bar = rows.verticalScrollBar()
    _until(bar.value)
    before = bar.value()
    rows.clear()
    rows.doItemsLayout()
    assert bar.maximum() == 0
    rows.addItems([f"Row {i}" for i in range(60)])
    rows.doItemsLayout()
    if put_back:
        bar.setValue(before)
    _positions(bar)
    assert bar.maximum() > 0 and bar.value() == (before if put_back else 0)


def test_a_key_during_a_glide_moves_on_from_its_end(scroll):
    bar = scroll.verticalScrollBar()
    _wheel(scroll.viewport(), -120)
    QTest.keyClick(scroll, Qt.Key.Key_PageDown)
    assert _positions(bar)[-1] == NOTCH + bar.pageStep()
    bar.setValue(0)
    _wheel(scroll.viewport(), -120)
    QTest.keyClick(scroll, Qt.Key.Key_Up)
    assert _positions(bar)[-1] == NOTCH - bar.singleStep()


def test_an_arrow_key_during_a_glide_keeps_the_current_row_in_view(qapp):
    rows = _list_of_rows()
    rows.setCurrentRow(3)
    for _ in range(4):
        _wheel(rows.viewport(), -120)
    QTest.keyClick(rows, Qt.Key.Key_Down)
    _positions(rows.verticalScrollBar())
    assert rows.currentRow() == 4
    assert rows.viewport().rect().contains(rows.visualItemRect(rows.currentItem()))


def test_a_spin_past_the_end_of_a_list_moves_the_page_at_once(qapp):
    rows = _list_of_rows()
    bar = rows.verticalScrollBar()
    bar.setValue(bar.maximum() - 5)
    assert _wheel(rows.viewport(), -120)
    assert not _wheel(rows.viewport(), -120)
    assert _positions(bar)[-1] == bar.maximum()


def test_a_fast_wheel_event_is_capped_at_a_page_as_in_qt(scroll):
    bar = scroll.verticalScrollBar()
    _wheel(scroll.viewport(), -120 * 50)
    assert _positions(bar)[-1] == bar.pageStep()


@pytest.mark.parametrize(
    ("delta", "phase"),
    [(-240, Qt.ScrollPhase.ScrollUpdate), (-240, Qt.ScrollPhase.ScrollMomentum), (-30, Qt.ScrollPhase.NoScrollPhase)],
)
def test_a_trackpad_and_a_high_resolution_wheel_move_the_page_at_once(scroll, delta, phase):
    bar = scroll.verticalScrollBar()
    _wheel(scroll.viewport(), delta, phase)
    assert bar.value() == -delta // 2
    assert _positions(bar) == [-delta // 2]


def test_a_jump_during_a_glide_has_the_last_word(scroll):
    bar = scroll.verticalScrollBar()
    _wheel(scroll.viewport(), -120)
    _until(bar.value)
    bar.setValue(900)
    assert _positions(bar) == [900]
    # The next notch starts from there, not from the old glide.
    _wheel(scroll.viewport(), -120)
    assert _positions(bar)[-1] == 900 + NOTCH
    # A jump before the first frame counts too, also to where the bar was before.
    bar.setValue(400)
    _wheel(scroll.viewport(), -120)
    bar.setValue(900 + NOTCH)
    assert _positions(bar) == [900 + NOTCH]


def test_a_slot_that_moves_the_page_during_a_glide_has_the_last_word(scroll):
    bar = scroll.verticalScrollBar()
    bar.valueChanged.connect(lambda value: bar.setValue(900) if 0 < value < 900 else None)
    _wheel(scroll.viewport(), -120)
    _positions(bar)
    assert bar.value() == 900


def test_pressing_the_handle_stops_the_glide(scroll):
    bar = scroll.verticalScrollBar()
    _wheel(scroll.viewport(), -120)
    _until(bar.value)
    bar.setSliderDown(True)
    held = bar.value()
    assert 0 < held < NOTCH
    assert _positions(bar) == [held]
    bar.setSliderDown(False)


def test_tab_during_a_glide_leaves_the_focused_control_in_view(qapp):
    buttons = [QPushButton(str(i)) for i in range(60)]
    scroll = PageScroll(tab_page(*buttons))
    scroll.resize(400, 300)
    scroll.show()
    scroll.activateWindow()
    QTest.qWait(20)
    buttons[0].setFocus()
    for _ in range(4):
        _wheel(scroll.viewport(), -120)
    QTest.keyClick(buttons[0], Qt.Key.Key_Tab)
    _positions(scroll.verticalScrollBar())
    assert buttons[1].hasFocus() and not buttons[1].visibleRegion().isEmpty()


def test_the_wheel_passes_on_at_the_end_of_the_page(scroll):
    bar = scroll.verticalScrollBar()
    assert not _wheel(scroll.viewport(), 120)
    bar.setValue(bar.maximum() - 10)
    assert _wheel(scroll.viewport(), -120)
    assert _positions(bar)[-1] == bar.maximum()
    assert not _wheel(scroll.viewport(), -120)


def test_a_page_that_shrinks_during_a_glide_stays_in_range(scroll):
    bar = scroll.verticalScrollBar()
    bar.setValue(bar.maximum() - 100)
    _wheel(scroll.viewport(), -120)
    scroll.widget().findChild(QFrame).setFixedHeight(600)
    assert _positions(bar)[-1] == bar.maximum()
    assert _wheel(scroll.viewport(), 120)
    assert _positions(bar)[-1] == bar.maximum() - NOTCH


def test_a_list_glides_as_many_rows_as_qt_jumps(qapp):
    ends, seen = [], []
    for glides in (False, True):
        rows = _list_of_rows(glides)
        _wheel(rows.viewport(), -120)
        if glides:
            seen = _positions(rows.verticalScrollBar())
        ends.append(rows.row(rows.itemAt(5, 2)))
    assert ends == [3, 3]
    assert seen[-1] > 3 and len(seen) > 2  # px, not rows
