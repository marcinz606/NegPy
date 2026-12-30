import numpy as np
import pytest
from PyQt6.QtCore import QEvent, QPointF, Qt
from PyQt6.QtGui import QMouseEvent

from negpy.desktop.view.widgets.frame_crop_dialog import FrameCropDialog
from negpy.services.export.contact_sheet_marks import MIN_CROP

CROP = (0.2, 0.2, 0.6, 0.6)


def _make(crop=CROP):
    d = FrameCropDialog("a.tif", np.full((200, 300, 3), 90, np.uint8), crop)
    d.canvas.resize(632, 432)
    return d


def _drag(d, start, end):
    r = d.canvas.image_rect()
    points = [QPointF(r.x() + x * r.width(), r.y() + y * r.height()) for x, y in (start, end)]
    for kind, pos in zip((QEvent.Type.MouseButtonPress, QEvent.Type.MouseMove, QEvent.Type.MouseButtonRelease), (*points, points[1])):
        handler = {2: d.canvas.mousePressEvent, 5: d.canvas.mouseMoveEvent, 3: d.canvas.mouseReleaseEvent}[kind.value]
        handler(QMouseEvent(kind, pos, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))


@pytest.mark.parametrize(
    "start,end,crop",
    [
        ((0.6, 0.6), (0.8, 0.9), (0.2, 0.2, 0.8, 0.9)),
        ((0.2, 0.4), (0.1, 0.9), (0.1, 0.2, 0.6, 0.6)),
        ((0.4, 0.4), (0.5, 0.3), (0.3, 0.1, 0.7, 0.5)),
        ((0.4, 0.4), (3.0, 3.0), (0.6, 0.6, 1.0, 1.0)),
        ((0.7, 0.7), (0.95, 0.9), (0.7, 0.7, 0.95, 0.9)),
        ((0.6, 0.4), (0.0, 0.4), (0.2, 0.2, 0.2 + MIN_CROP, 0.6)),
        ((0.8, 0.8), (0.81, 0.81), CROP),
    ],
    ids=["corner", "edge", "move", "move-stops", "redraw", "smallest", "slip"],
)
def test_dragging_changes_the_crop(qapp, start, end, crop):
    d = _make()
    _drag(d, start, end)
    assert d.crop() == pytest.approx(crop, abs=1e-6)


def test_a_first_crop_is_drawn_and_cleared(qapp):
    d = _make(None)
    assert not d.clear_btn.isEnabled() and not d.view_btn.isEnabled()
    _drag(d, (0.1, 0.1), (0.5, 0.6))
    assert d.crop() == pytest.approx((0.1, 0.1, 0.5, 0.6))
    d.view_btn.setChecked(True)
    d.clear_btn.click()
    assert d.crop() is None and not d.view_btn.isChecked()


def test_preview_crop_shows_the_crops_own_shape_and_locks_it(qapp):
    d = _make((0.0, 0.0, 0.5, 1.0))
    d.view_btn.setChecked(True)
    r = d.canvas.image_rect()
    assert r.width() / r.height() == pytest.approx(150 / 200)
    _drag(d, (0.3, 0.3), (0.8, 0.8))
    assert d.crop() == (0.0, 0.0, 0.5, 1.0)


def test_a_sharper_tile_keeps_the_crop(qapp):
    d = _make()
    before = d.canvas.crop_rect()
    d.set_tile(np.zeros((800, 1200, 3), np.uint8))
    assert d.crop() == CROP and d.canvas.crop_rect() == before


def test_the_picture_outside_the_crop_is_solid_black(qapp):
    d = _make()
    image = d.canvas.grab().toImage()
    ratio, r = image.devicePixelRatio(), d.canvas.image_rect()

    def color(x, y):
        return image.pixelColor(int((r.x() + x * r.width()) * ratio), int((r.y() + y * r.height()) * ratio)).name()

    assert {color(0.1, 0.1), color(0.8, 0.4), color(0.4, 0.8)} == {"#000000"}
    assert color(0.4, 0.4) == "#5a5a5a"


def test_the_crop_is_drawn_in_red_pencil(qapp):
    d = _make()
    image = d.canvas.grab().toImage()
    r, ratio = d.canvas.crop_rect(), image.devicePixelRatio()
    y = int((r.top() + 0.25 * r.height()) * ratio)
    colors = [image.pixelColor(int((r.left() + dx) * ratio), y) for dx in range(-4, 5)]
    assert any(c.red() > 150 and c.green() < 90 for c in colors)
