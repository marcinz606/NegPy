from negpy.kernel.system.i18n import tr
from typing import Optional, Sequence

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QPainter, QPixmap
from PyQt6.QtWidgets import QSizePolicy, QWidget

from negpy.desktop.view.canvas.overlay import draw_point_mark
from negpy.desktop.view.styles.templates import with_alpha
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.stats import PIN_COLORS

_HEIGHT = 300


class PhonePreview(QWidget):
    """The phone picture NFR took of the shot, fitted to the card, with each metered
    spot marked in the color its zone pin takes on the canvas."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pixmap = QPixmap()
        self._points: Sequence = ()
        self.setFixedHeight(_HEIGHT)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setToolTip(tr("The phone picture of this shot, with the spots you metered and their planned zones"))

    def set_preview(self, data: Optional[bytes], points: Sequence) -> None:
        self._pixmap = QPixmap()
        if isinstance(data, (bytes, bytearray)) and data:
            self._pixmap.loadFromData(data)
        self._points = tuple(points) if not self._pixmap.isNull() else ()
        self.update()

    def has_preview(self) -> bool:
        return not self._pixmap.isNull()

    def _image_rect(self) -> QRectF:
        size = self._pixmap.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        return QRectF((self.width() - size.width()) / 2, (self.height() - size.height()) / 2, size.width(), size.height())

    def paintEvent(self, event) -> None:
        if self._pixmap.isNull():
            return
        from negpy.features.exposure.densitometer import zone_roman

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self._image_rect()
        painter.drawPixmap(rect, self._pixmap, QRectF(self._pixmap.rect()))
        for i, point in enumerate(self._points):
            color = QColor(PIN_COLORS[i]) if i < len(PIN_COLORS) else with_alpha(THEME.mark_photo, 230)
            p = QPointF(rect.x() + point.x * rect.width(), rect.y() + point.y * rect.height())
            draw_point_mark(painter, p, f"{i + 1} · {zone_roman(point.zone)}", color)
        painter.end()
