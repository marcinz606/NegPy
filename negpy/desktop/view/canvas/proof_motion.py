"""How the prints of a Paper Test Strip move: a page that scrolls, and a print that is dragged."""

import math
from dataclasses import dataclass
from typing import List, Optional

from PyQt6.QtCore import QPointF, QRectF

_SPRING_MS = 25.0  # a wheel notch is 95% done after about five times this
_EDGE_PX = 48.0  # how near an edge a dragged print scrolls the page
_EDGE_SPEED = 1.2  # px per ms, at the edge itself


@dataclass
class Carry:
    """A print that the pointer holds."""

    paper: str
    grip: QPointF  # where it is held, in sizes of the picture
    pos: QPointF
    order: Optional[List[str]] = None  # the page with the print at the pointer; None while the page stays as it was


class Spring:
    """A page on its way to where the wheel sent it. It moves like a damped spring, which keeps its speed from
    one notch to the next, so a fast spin runs evenly."""

    def __init__(self) -> None:
        self.moving = False
        self.at = self.target = 0.0
        self._speed = 0.0  # px per ms

    def push(self, at: float, distance: float, end: float) -> None:
        """Go this much further than the notches so far, from `at` where nothing moves yet."""
        if not self.moving:
            self.at = self.target = at
            self._speed = 0.0
        self.target = min(max(self.target + distance, 0.0), end)
        self.moving = self.target != self.at

    def step(self, ms: float) -> int:
        t = ms / _SPRING_MS
        offset = self.at - self.target
        pull = self._speed * _SPRING_MS + offset
        decay = math.exp(-t)
        left = (offset + pull * t) * decay
        self._speed = (pull * decay - left) / _SPRING_MS
        self.at = self.target + left
        if abs(left) < 0.5:
            self.at, self.moving = self.target, False
        return round(self.at)


def between(start: QRectF, end: QRectF, t: float) -> QRectF:
    """A rectangle this far on its way, slower toward the end."""
    k = (1.0 - t) ** 3
    return QRectF(
        end.x() + (start.x() - end.x()) * k,
        end.y() + (start.y() - end.y()) * k,
        end.width() + (start.width() - end.width()) * k,
        end.height() + (start.height() - end.height()) * k,
    )


def edge_speed(y: float, height: float) -> float:
    """How fast a page scrolls under a print held at `y`, in px per ms; negative is up."""
    near = min(_EDGE_PX, height / 4)
    if not 0 <= y <= height or near <= 0:
        return 0.0
    return _EDGE_SPEED * (max(0.0, y - height + near) - max(0.0, near - y)) / near
