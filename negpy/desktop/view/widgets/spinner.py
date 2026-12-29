"""The turning arc that says a picture is on its way."""

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QPainter, QPen

SPIN_INTERVAL_MS = 70
SPIN_STEP_DEG = 30
SPINNER_RADIUS = 16.0


def draw_spinner(painter: QPainter, center: QPointF, angle: int, color: QColor) -> None:
    pen = QPen(color, 3)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    painter.setPen(pen)
    r = SPINNER_RADIUS
    # drawArc angles are 1/16 degree.
    painter.drawArc(QRectF(center.x() - r, center.y() - r, 2 * r, 2 * r), -angle * 16, 90 * 16)
