import math
from typing import TYPE_CHECKING, Optional, Tuple

from PyQt6.QtCore import QElapsedTimer, QObject, QPointF, Qt, QTimer

from negpy.desktop.view.widgets.wheel_glide import Spring

if TYPE_CHECKING:
    from negpy.desktop.view.canvas.widget import ImageCanvas

_AT_REST = 3e-4  # of the size: less than a pixel at the edge of the view


class ZoomGlide(QObject, Spring):
    """Glides the canvas through mouse wheel notches, around the pointer. In logarithms of the zoom, so that it looks
    equally fast at every size."""

    def __init__(self, canvas: "ImageCanvas") -> None:
        super().__init__(canvas)
        self._canvas = canvas
        self._anchor = QPointF()
        self._zoom = 0.0  # where it leads
        self._shown = 0.0  # the zoom it set last
        self._target = self._start = self._speed = 0.0
        self._clock, self._fine = QElapsedTimer(), QElapsedTimer()
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._step)

    def running(self) -> bool:
        """Whether it still moves the view. Whoever else sets the zoom has the last word."""
        if self._timer.isActive() and self._canvas.zoom_level != self._shown:
            self._timer.stop()
        return self._timer.isActive()

    def zoom(self) -> float:
        """The zoom of the canvas once this is at rest."""
        return self._zoom if self.running() else self._canvas.zoom_level

    def end(self) -> Optional[Tuple[float, float, float]]:
        """The (zoom, pan_x, pan_y) it leads to, or None at rest."""
        if not self.running():
            return None
        if self._zoom <= 1.0:
            return self._zoom, 0.0, 0.0
        canvas = self._canvas
        pan = canvas.anchored_pan(canvas.pan_offset, self._zoom / max(canvas.zoom_level, 1.0), self._anchor)
        return self._zoom, pan.x(), pan.y()

    def takes(self, event) -> bool:
        """Whether this turn of the wheel is a jump that needs a glide."""
        return not self._by_small_steps(event) and event.angleDelta().y() != 0

    def stop(self) -> None:
        self._timer.stop()

    def to(self, zoom: float, anchor: QPointF) -> None:
        canvas, running = self._canvas, self.running()
        self._zoom, self._anchor = zoom, anchor
        if running:
            self._aim(math.log(zoom), *self._now())
        self._lead = 0.0
        if not running:
            self._push(math.log(zoom), math.log(canvas.zoom_level))
            self._shown = canvas.zoom_level
            screen = canvas.screen()
            hertz = (screen.refreshRate() if screen is not None else 0) or 60.0
            canvas.gpu_widget.follow_screen(hertz)
            frame = 1000 / hertz
            self._timer.start(max(1, int(frame)))
            # The first step in the frame of the notch.
            self._lead = frame
            self._step()

    def _step(self) -> None:
        if not self.running():
            return
        canvas, old = self._canvas, self._canvas.zoom_level
        position, _speed = self._now()
        at_rest = abs(self._target - position) < _AT_REST
        zoom, anchor = self._zoom if at_rest else math.exp(position), self._anchor
        if self._zoom <= 1.0 < old:
            # On the way to the whole photo it also moves to the middle, where that ends.
            w, h, pan = canvas.width(), canvas.height(), canvas.pan_offset
            anchor = QPointF((0.5 - pan.x() / (old - 1.0)) * w, (0.5 - pan.y() / (old - 1.0)) * h)
        self._shown = zoom
        if at_rest:
            self._timer.stop()
        canvas._commit_anchored_zoom(zoom, anchor)
