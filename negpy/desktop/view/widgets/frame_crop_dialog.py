"""One contact sheet frame, large, with the crop lines the sheet prints on it."""

from typing import Optional

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter
from PyQt6.QtWidgets import QDialog, QHBoxLayout, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from negpy.desktop.view.canvas.overlay import draw_resize_handles, hit_resize_handle, resize_cursor
from negpy.desktop.view.styles.templates import hint_label, labeled_action, labeled_toggle, pin_dialog_default
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.dialog_geometry import remember_dialog_geometry
from negpy.domain.interfaces import IRepository
from negpy.kernel.system.i18n import tr
from negpy.services.export.contact_sheet_marks import MIN_CROP, PENCIL_RED, Edges, pencil_rectangle, valid_crop

_PAD = 16.0
_MOVE, _NEW = "move", "new"
# The pencil on screen: the line's width in mm, and the pixels of a mm in the large view.
_PENCIL_MM = 0.9
_PX_PER_MM = 9.0


def paint_pencil_rectangle(painter: QPainter, rect: QRectF, seed: int, px_per_mm: float = _PX_PER_MM) -> None:
    """The crop lines of the sheet, in the same grease pencil, about *rect* in widget pixels."""
    device = painter.device()
    ratio = device.devicePixelRatioF() if device is not None else 1.0
    size = (rect.width() / px_per_mm, rect.height() / px_per_mm)
    for left, top, alpha in pencil_rectangle(size, _PENCIL_MM, px_per_mm * ratio, seed):
        height, width = alpha.shape
        pixels = np.empty((height, width, 4), np.uint8)
        pixels[..., :3] = PENCIL_RED
        pixels[..., 3] = np.clip(alpha * 255.0 + 0.5, 0, 255).astype(np.uint8)
        image = QImage(pixels.data, width, height, pixels.strides[0], QImage.Format.Format_RGBA8888)
        painter.drawImage(QRectF(rect.x() + left / ratio, rect.y() + top / ratio, width / ratio, height / ratio), image)


class FrameCropCanvas(QWidget):
    """Holds the crop in fractions of the upright print."""

    crop_changed = pyqtSignal()

    def __init__(self, crop: Optional[Edges], seed: int = 0, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(360, 300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._image: Optional[QImage] = None
        self._crop = crop
        self._seed = seed
        self._cropped_view = False
        self._drag: Optional[str] = None
        self._start = (0.0, 0.0)
        self._before: Optional[Edges] = None

    def set_tile(self, tile: np.ndarray) -> None:
        data = np.ascontiguousarray(tile[..., :3], dtype=np.uint8)
        self._image = QImage(data.data, data.shape[1], data.shape[0], data.strides[0], QImage.Format.Format_RGB888).copy()
        self.update()

    def crop(self) -> Optional[Edges]:
        return self._crop

    def set_crop(self, crop: Optional[Edges]) -> None:
        self._crop = crop
        self.update()
        self.crop_changed.emit()

    def set_cropped_view(self, on: bool) -> None:
        self._cropped_view = on
        self._drag = None
        self.unsetCursor()
        self.update()

    def _source(self) -> QRectF:
        """The part of the image in view, in image pixels."""
        if self._image is None:
            return QRectF()
        w, h = self._image.width(), self._image.height()
        x0, y0, x1, y1 = self._crop if self._cropped_view and self._crop else (0.0, 0.0, 1.0, 1.0)
        return QRectF(x0 * w, y0 * h, (x1 - x0) * w, (y1 - y0) * h)

    def image_rect(self) -> QRectF:
        source = self._source()
        if source.isEmpty():
            return QRectF()
        scale = min(max(1.0, self.width() - 2 * _PAD) / source.width(), max(1.0, self.height() - 2 * _PAD) / source.height())
        w, h = source.width() * scale, source.height() * scale
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def crop_rect(self) -> Optional[QRectF]:
        if self._crop is None:
            return None
        r = self.image_rect()
        x0, y0, x1, y1 = self._crop
        return QRectF(r.x() + x0 * r.width(), r.y() + y0 * r.height(), (x1 - x0) * r.width(), (y1 - y0) * r.height())

    def _handles(self) -> tuple[dict[str, QPointF], dict[str, QPointF]]:
        r = self.crop_rect()
        if r is None:
            return {}, {}
        c = r.center()
        return (
            {"tl": r.topLeft(), "tr": r.topRight(), "br": r.bottomRight(), "bl": r.bottomLeft()},
            {
                "top": QPointF(c.x(), r.top()),
                "bottom": QPointF(c.x(), r.bottom()),
                "left": QPointF(r.left(), c.y()),
                "right": QPointF(r.right(), c.y()),
            },
        )

    def _tool_at(self, pos: QPointF) -> Optional[str]:
        """A handle's name, else a move inside the crop, else a new crop on the picture."""
        if self._image is None or self._cropped_view:
            return None
        corners, edges = self._handles()
        handle = hit_resize_handle(pos, corners) or hit_resize_handle(pos, edges)
        if handle is not None:
            return handle
        crop = self.crop_rect()
        if crop is not None and crop.contains(pos):
            return _MOVE
        return _NEW if self.image_rect().contains(pos) else None

    def _fraction(self, pos: QPointF) -> tuple[float, float]:
        r = self.image_rect()
        return (pos.x() - r.x()) / r.width(), (pos.y() - r.y()) / r.height()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(THEME.canvas_bg_dark_grey))
        if self._image is not None:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            picture = self.image_rect()
            painter.drawImage(picture, self._image, self._source())
            crop = self.crop_rect()
            if crop is not None and not self._cropped_view:
                shade = QColor(THEME.mark_shadow)
                painter.fillRect(QRectF(picture.left(), picture.top(), picture.width(), crop.top() - picture.top()), shade)
                painter.fillRect(QRectF(picture.left(), crop.bottom(), picture.width(), picture.bottom() - crop.bottom()), shade)
                painter.fillRect(QRectF(picture.left(), crop.top(), crop.left() - picture.left(), crop.height()), shade)
                painter.fillRect(QRectF(crop.right(), crop.top(), picture.right() - crop.right(), crop.height()), shade)
                paint_pencil_rectangle(painter, crop, self._seed)
                draw_resize_handles(painter, *self._handles())
        painter.end()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        tool = self._tool_at(event.position())
        if event.button() != Qt.MouseButton.LeftButton or tool is None:
            super().mousePressEvent(event)
            return
        self._drag = tool
        self._start = self._fraction(event.position())
        self._before = self._crop

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag is None:
            self._show_cursor(self._tool_at(event.position()))
            return
        x, y = self._fraction(event.position())
        if self._drag == _NEW:
            x0, y0 = self._start
            drawn = valid_crop([min(x0, x), min(y0, y), max(x0, x), max(y0, y)])
            # Too small to be a crop yet: the one before the drag stays.
            self.set_crop(drawn or self._before)
        elif self._before is not None:
            self.set_crop(self._dragged(self._drag, self._before, x, y))

    def _dragged(self, tool: str, crop: Edges, x: float, y: float) -> Edges:
        x0, y0, x1, y1 = crop
        dx, dy = x - self._start[0], y - self._start[1]
        if tool == _MOVE:
            dx, dy = min(1.0 - x1, max(-x0, dx)), min(1.0 - y1, max(-y0, dy))
            return x0 + dx, y0 + dy, x1 + dx, y1 + dy
        if tool in ("tl", "bl", "left"):
            x0 = max(0.0, min(x1 - MIN_CROP, x0 + dx))
        if tool in ("tr", "br", "right"):
            x1 = min(1.0, max(x0 + MIN_CROP, x1 + dx))
        if tool in ("tl", "tr", "top"):
            y0 = max(0.0, min(y1 - MIN_CROP, y0 + dy))
        if tool in ("bl", "br", "bottom"):
            y1 = min(1.0, max(y0 + MIN_CROP, y1 + dy))
        return x0, y0, x1, y1

    def _show_cursor(self, tool: Optional[str]) -> None:
        if tool is None:
            self.unsetCursor()
        elif tool == _MOVE:
            self.setCursor(Qt.CursorShape.SizeAllCursor)
        elif tool == _NEW:
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.setCursor(resize_cursor(tool))

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._drag = None
        self._show_cursor(self._tool_at(event.position()))


class FrameCropDialog(QDialog):
    def __init__(
        self,
        name: str,
        tile: Optional[np.ndarray],
        crop: Optional[Edges],
        parent: Optional[QWidget] = None,
        *,
        repo: Optional[IRepository] = None,
        seed: int = 0,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("Frame Crop"))
        self.setModal(True)
        self.resize(900, 700)
        root = QVBoxLayout(self)
        root.setContentsMargins(THEME.space_2xl, THEME.space_2xl, THEME.space_2xl, THEME.space_2xl)
        root.setSpacing(THEME.space_lg)
        self.canvas = FrameCropCanvas(crop, seed)
        root.addWidget(self.canvas, 1)
        self.name_label = hint_label(name)
        root.addWidget(self.name_label)

        footer = QHBoxLayout()
        footer.setSpacing(THEME.space_md)
        self.view_btn = labeled_toggle("fa5s.eye", tr("Preview Crop"), False, tr("Show only the cropped picture, as you want it printed"))
        # Room for the bold label of a checked toggle.
        self.view_btn.ensurePolished()
        self.view_btn.setMinimumWidth(self.view_btn.sizeHint().width() + THEME.space_2xl)
        self.view_btn.toggled.connect(self.canvas.set_cropped_view)
        self.clear_btn = labeled_action("fa5s.times", tr("Clear Crop"), tr("Remove the crop lines from this frame"))
        self.clear_btn.clicked.connect(lambda: self.canvas.set_crop(None))
        footer.addWidget(self.view_btn)
        footer.addWidget(self.clear_btn)
        footer.addStretch()
        self.cancel_btn = QPushButton(tr("Cancel"))
        self.cancel_btn.clicked.connect(self.reject)
        self.apply_btn = QPushButton(tr("Apply"))
        self.apply_btn.clicked.connect(self.accept)
        footer.addWidget(self.cancel_btn)
        footer.addWidget(self.apply_btn)
        root.addLayout(footer)

        self.canvas.crop_changed.connect(self._refresh)
        self._refresh()
        if tile is not None:
            self.canvas.set_tile(tile)
        pin_dialog_default(self.apply_btn, scope=self)
        remember_dialog_geometry(self, repo, "contact_sheet_frame")

    def _refresh(self) -> None:
        has_crop = self.canvas.crop() is not None
        if not has_crop:
            self.view_btn.setChecked(False)
        self.view_btn.setEnabled(has_crop)
        self.clear_btn.setEnabled(has_crop)

    def set_tile(self, tile: np.ndarray) -> None:
        self.canvas.set_tile(tile)

    def crop(self) -> Optional[Edges]:
        return self.canvas.crop()
