import math

from PyQt6.QtCore import QElapsedTimer, QEvent, QObject, QPointF, Qt, QTimer
from PyQt6.QtGui import QCursor, QMouseEvent, QWindow
from PyQt6.QtWidgets import QAbstractItemView, QAbstractScrollArea, QApplication

_NOTCH = 120  # angleDelta of one mouse wheel notch
_FINE_MS = 500  # how long a device counts as fine after it sent part of a notch
_SPRING_MS = 25.0  # a notch is 95% done after about five times this


class Spring:
    """Moves a value like a damped spring, which keeps its speed from one mouse wheel notch to the next, so a fast
    spin runs evenly."""

    _target: float
    _start: float
    _speed: float  # per ms, at the start of the current leg
    _clock: QElapsedTimer
    _lead = 0.0  # ms it is ahead of the clock
    _fine: QElapsedTimer  # since the last part of a notch

    def _by_small_steps(self, event) -> bool:
        """A trackpad and a high-resolution wheel already move in small steps; easing those adds lag.
        macOS gives a plain mouse a pixelDelta too, so the phase tells a trackpad apart. Windows and X11
        send no phase, but parts of a notch, which a fast flick mixes with whole ones."""
        if event.phase() != Qt.ScrollPhase.NoScrollPhase:
            return True
        if event.angleDelta().y() % _NOTCH:
            self._fine.start()
        return self._fine.isValid() and self._fine.elapsed() < _FINE_MS

    def _aim(self, target: float, start: float, speed: float) -> None:
        self._start, self._speed, self._target = start, speed, target
        self._clock.start()

    def _push(self, target: float, start: float) -> None:
        """Leaves rest at half the speed of a plain decay: a spring alone starts too slowly for a hand that waits."""
        self._aim(target, start, 0.5 * (target - start) / _SPRING_MS)

    def _now(self) -> tuple[float, float]:
        """Position and speed of a critically damped spring on its way from start to target."""
        t = (self._clock.nsecsElapsed() / 1e6 + self._lead) / _SPRING_MS
        offset = self._start - self._target
        pull = self._speed * _SPRING_MS + offset
        decay = math.exp(-t)
        left = (offset + pull * t) * decay
        return self._target + left, (pull * decay - left) / _SPRING_MS


class WheelGlide(QObject, Spring):
    """Glides a scroll area through mouse wheel notches, where Qt jumps three lines at once."""

    _pointer_moved = False  # since the last notch; shared, as a spin can run on from a list to its page

    def __init__(self, view: QAbstractScrollArea) -> None:
        # The view hands its wheel events to this bar. Replacing the bar would cut a list's own connections to it.
        bar = view.verticalScrollBar()
        super().__init__(bar)
        self._bar = bar
        if isinstance(view, QAbstractItemView):
            view.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self._target = 0.0
        self._start = 0.0
        self._speed = 0.0  # px per ms, at the start of the current leg
        self._shown = 0  # the value the glide set last
        self._clock = QElapsedTimer()
        self._fine = QElapsedTimer()  # since the last part of a notch
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._step)
        # Whoever else moves the bar, such as a drag or a jump to a card, has the last word.
        self._bar.valueChanged.connect(self._on_value_changed)
        self._bar.rangeChanged.connect(self._on_range_changed)
        self._bar.sliderPressed.connect(self._timer.stop)
        self._bar.installEventFilter(self)
        view.installEventFilter(self)

    def finish(self) -> None:
        """End a running glide where it was going."""
        if self._timer.isActive():
            self._timer.stop()
            self._bar.setValue(round(self._target))

    def glide_to(self, value: int) -> bool:
        """Glide to this value of the bar, wherever a running glide was going; False when it is there."""
        return self._glide_by(value - (self._target if self._timer.isActive() else self._bar.value()))

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        kind = event.type()
        if isinstance(obj, QWindow):
            if kind in (QEvent.Type.MouseMove, QEvent.Type.Wheel):  # also a notch that a slider takes
                WheelGlide._pointer_moved = kind == QEvent.Type.MouseMove
            if not self._timer.isActive():
                obj.removeEventFilter(self)
            return False
        if kind == QEvent.Type.KeyPress:
            self.finish()  # the key moves on from there, and a list brings its row into view from there
        if kind != QEvent.Type.Wheel or obj is not self._bar:
            return False
        WheelGlide._pointer_moved = False
        delta = event.angleDelta()
        sideways = abs(delta.y()) < abs(delta.x())
        paged = event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier)
        if sideways or paged or self._by_small_steps(event):
            self.finish()
            return False
        distance = -delta.y() / _NOTCH * QApplication.wheelScrollLines() * self._bar.singleStep()
        page = self._bar.pageStep()
        event.setAccepted(self._glide_by(max(-page, min(page, distance))))
        return True

    def _glide_by(self, distance: float) -> bool:
        """Glide this much further than the notches so far; False when they already reach the end."""
        bar, running = self._bar, self._timer.isActive()
        base = self._target if running else float(bar.value())
        target = max(bar.minimum(), min(bar.maximum(), base + distance))
        if target == base:
            return False
        self._aim(target, *(self._now() if running else (base, 0.0)))
        if not running:
            self._shown = bar.value()
            bar.window().windowHandle().installEventFilter(self)  # for as long as the glide runs
            self._timer.start(max(1, int(1000 / (bar.screen().refreshRate() or 60))))
        return True

    def _step(self) -> None:
        position, _speed = self._now()
        at_rest = abs(self._target - position) < 0.5
        if at_rest:
            self._timer.stop()
        self._shown = round(position)
        self._bar.setValue(self._shown)
        if at_rest:
            self._tell_qt_where_the_pointer_is()

    def _tell_qt_where_the_pointer_is(self) -> None:
        """After a pointer move during the glide, Qt still lights up the control that was there then, and
        would open its tooltip. Another move to where the pointer is puts that right."""
        at, window = QCursor.pos(), self._bar.window()
        if not self._pointer_moved or not window.underMouse() or QApplication.mouseButtons():
            return
        local, none = QPointF(window.mapFromGlobal(at)), Qt.MouseButton.NoButton
        move = QMouseEvent(QEvent.Type.MouseMove, local, QPointF(at), none, none, QApplication.keyboardModifiers())
        QApplication.sendEvent(window.windowHandle(), move)

    def _on_value_changed(self, _value: int) -> None:
        # Not the signal's value: a list may lay itself out during the signal and move the bar once more.
        if self._bar.value() != self._shown:
            self._timer.stop()

    def _on_range_changed(self, low: int, high: int) -> None:
        # On a page that becomes shorter Qt moves the bar to the new end next, and the glide goes on.
        self._shown = max(low, min(high, self._shown))
        if self._timer.isActive():
            position, speed = self._now()
            start, target = max(low, min(high, position)), max(low, min(high, self._target))
            most = abs(target - start) / _SPRING_MS  # any faster and it would run past the target and back
            self._aim(target, start, max(-most, min(most, speed)))
