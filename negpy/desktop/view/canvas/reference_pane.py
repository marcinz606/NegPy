from negpy.kernel.system.i18n import tr
from typing import Callable, Optional

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QMouseEvent, QImage, QPainter, QWheelEvent
from PyQt6.QtWidgets import QWidget

from negpy.desktop.view.canvas.overlay import draw_view_badge
from negpy.desktop.view.canvas.widget import WHEEL_ZOOM_NOTCH, clamp_canvas_zoom_level
from negpy.desktop.view.styles.templates import icon_button, tool_toggle
from negpy.desktop.view.styles.theme import THEME


class ReferencePane(QWidget):
    """A frame pinned beside the canvas, to match the rest of a roll against.

    Scroll zooms at the pointer, a drag pans, and ``view_changed`` reports the view the
    pane chose so a linked canvas can follow it. ``apply_view`` takes an outside view
    silently: a pane does not report a view it did not choose.
    """

    closed = pyqtSignal()
    view_changed = pyqtSignal(float, float, float)

    def __init__(self, background: Callable[[], QColor]):
        super().__init__()
        self._background = background
        self._image: Optional[QImage] = None
        self._name = ""
        self._zoom = 1.0
        self._center = QPointF()
        self._drag_last: Optional[QPointF] = None
        self.setMinimumWidth(160)
        self.close_btn = icon_button("fa5s.times", tr("Close the reference"))
        self.close_btn.setParent(self)
        self.close_btn.clicked.connect(self.closed)
        self.link_btn = tool_toggle("fa5s.link", tr("Link"), tr("Keep the reference at the canvas view"))
        self.link_btn.setParent(self)
        self.link_btn.setChecked(True)

    @property
    def image(self) -> Optional[QImage]:
        return self._image

    @property
    def zoom(self) -> float:
        return self._zoom

    def set_reference(self, image: Optional[QImage], name: str = "") -> None:
        self._image = image
        self._name = name
        self._zoom = 1.0
        if image is not None and not image.isNull():
            self._center = QPointF(image.width() / 2, image.height() / 2)
        else:
            self._center = QPointF()
        self._drag_last = None
        self.update()

    def apply_view(self, zoom: float, x: float, y: float) -> None:
        self._zoom = max(0.01, float(zoom))
        self._center = QPointF(float(x), float(y))
        self.update()

    def _emit_view(self) -> None:
        if self.link_btn.isChecked():
            self.view_changed.emit(self._zoom, self._center.x(), self._center.y())

    def _fit_scale(self) -> float:
        """The scale at which the frame fills the inset area; zoom 1.0 draws at it."""
        if self._image is None or self._image.isNull() or self.width() <= 0 or self.height() <= 0:
            return 1.0
        area = QRectF(self.rect()).adjusted(THEME.space_2xl, THEME.space_2xl, -THEME.space_2xl, -THEME.space_2xl)
        return max(0.01, min(area.width() / self._image.width(), area.height() / self._image.height()))

    def _to_image(self, at: QPointF) -> QPointF:
        """Frame coordinates under a widget point, in image pixels."""
        scale = self._fit_scale() * self._zoom
        return QPointF(
            self._center.x() + (at.x() - self.width() / 2) / scale,
            self._center.y() + (at.y() - self.height() / 2) / scale,
        )

    def _zoom_to(self, zoom: float, at: QPointF) -> None:
        """Zoom so the frame point under ``at`` stays under it. Fit is the floor."""
        zoom = max(1.0, clamp_canvas_zoom_level(zoom))
        if abs(zoom - self._zoom) < 1e-9:
            return
        keep = self._to_image(at)
        self._zoom = zoom
        scale = self._fit_scale() * self._zoom
        self._center = QPointF(
            keep.x() - (at.x() - self.width() / 2) / scale,
            keep.y() - (at.y() - self.height() / 2) / scale,
        )
        self.update()
        self._emit_view()

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        if self._image is None or self._image.isNull():
            super().wheelEvent(event)
            return
        steps = event.angleDelta().y() / 120.0
        if event.inverted():
            steps = -steps
        if steps:
            # A natural trackpad scrolls down to zoom in, matching the canvas.
            self._zoom_to(self._zoom * (WHEEL_ZOOM_NOTCH ** (-steps)), event.position())
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._image is not None and not self._image.isNull():
            self._drag_last = event.position()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._drag_last is not None:
            delta = event.position() - self._drag_last
            self._drag_last = event.position()
            scale = self._fit_scale() * self._zoom
            self._center = QPointF(self._center.x() - delta.x() / scale, self._center.y() - delta.y() / scale)
            self.update()
            self._emit_view()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._drag_last is not None:
            self._drag_last = None
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.close_btn.move(self.width() - self.close_btn.width() - THEME.space_lg, THEME.space_lg)
        self.link_btn.move(self.close_btn.x() - self.link_btn.width() - THEME.space_sm, THEME.space_lg)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), self._background())
        if self._image is None or self._image.isNull():
            return
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        scale = self._fit_scale() * self._zoom
        width, height = self._image.width() * scale, self._image.height() * scale
        left = self.width() / 2 - self._center.x() * scale
        top = self.height() / 2 - self._center.y() * scale
        painter.drawImage(QRectF(left, top, width, height), self._image)
        text = tr("REFERENCE · {_name}", _name=self._name) if self._name else tr("REFERENCE")
        draw_view_badge(painter, text, THEME.space_xl, THEME.space_xl)
