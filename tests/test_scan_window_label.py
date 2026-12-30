"""Offline geometry tests for the scan-preview label.

An offset scan returns a raster shorter than the frame (the device blacks out one
pitch past the frame start, so the backend caps the window). The tile is anchored
to the NEXT scan: a current raster sits flush left and ends at the blackout
boundary; a stale one is re-placed by the offset delta and may clip off the left
edge. Widget fractions are then exactly the window fractions the batch applies.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys

import pytest
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtGui import QPixmap
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from negpy.desktop.view.widgets.scan_window_label import ScanWindowLabel

if not QApplication.instance():
    _app = QApplication(sys.argv)

_PITCH = 37.83
_OFFSET = 4.8


def _label(width: int = 380, height: int = 140) -> ScanWindowLabel:
    label = ScanWindowLabel()
    label.setFixedSize(width, height)
    return label


def _offset_preview(label: ScanWindowLabel, offset_mm: float, *, slider_mm: float | None = None) -> None:
    """Feed the label what the backend returns for this offset, placed for `slider_mm`."""
    x = offset_mm / _PITCH
    y = x if slider_mm is None else slider_mm / _PITCH
    label.set_frame(QPixmap(max(1, int(round(380 * (1.0 - x)))), 140), (x - y, 1.0 - y))


def test_fresh_offset_preview_sits_flush_left_and_ends_at_the_boundary() -> None:
    label = _label()
    _offset_preview(label, _OFFSET)

    draw = label._display()
    content = label._content_rect(draw)

    assert content.left() == draw.left()
    assert content.width() / draw.width() == pytest.approx(1.0 - _OFFSET / _PITCH, abs=4e-3)


def test_raising_the_slider_slides_a_stale_raster_left_past_the_edge() -> None:
    # Previewed at 0, slider raised to _OFFSET: the same film sits _OFFSET/_PITCH
    # further left, clipping off the tile — content moves, the frame does not shrink.
    label = _label()
    _offset_preview(label, 0.0, slider_mm=_OFFSET)

    draw = label._display()
    content = label._content_rect(draw)

    assert (draw.left() - content.left()) / draw.width() == pytest.approx(_OFFSET / _PITCH, abs=3e-3)
    assert content.width() / draw.width() == pytest.approx(1.0, abs=4e-3)  # raster length unchanged
    label.grab()  # negative-start coverage must paint (clipped), not crash


def test_every_raster_ends_at_the_current_blackout_boundary() -> None:
    # Delivery ends at a fixed film position, so stale and fresh rasters share
    # one right edge: 1 - slider/pitch in next-scan coordinates.
    label = _label()
    _offset_preview(label, 0.0, slider_mm=_OFFSET)
    draw = label._display()
    stale = label._content_rect(draw)
    stale_right = stale.left() + stale.width()

    _offset_preview(label, _OFFSET)
    fresh = label._content_rect(draw)
    fresh_right = fresh.left() + fresh.width()

    assert abs(stale_right - fresh_right) <= 1
    assert (fresh_right - draw.left()) / draw.width() == pytest.approx(1.0 - _OFFSET / _PITCH, abs=4e-3)


def test_no_coverage_keeps_the_pixmap_filling_the_widget() -> None:
    label = _label()
    label.set_frame(QPixmap(380, 140))

    draw = label._display()
    assert label._content_rect(draw) == draw


def test_zero_offset_covers_the_whole_frame() -> None:
    label = _label()
    _offset_preview(label, 0.0)

    draw = label._display()
    assert label._content_rect(draw).width() == draw.width()


def test_crop_rect_round_trips_through_widget_pixels_under_an_offset() -> None:
    label = _label()
    _offset_preview(label, _OFFSET)
    draw = label._display()

    point = QPoint(draw.left() + int(0.75 * draw.width()), draw.top() + 20)
    fx, fy = label._to_fraction(point, draw)
    back = label._rect_in_widget((fx, fy, fx, fy), draw)

    assert abs(back.left() - point.x()) <= 1


def _render(label: ScanWindowLabel):
    from PyQt6.QtGui import QImage, QPainter

    shot = QImage(label.width(), label.height(), QImage.Format.Format_RGB32)
    shot.fill(0)
    painter = QPainter(shot)
    label.render(painter)
    painter.end()
    return shot


def test_the_frame_boundary_is_outlined_once_there_is_a_frame() -> None:
    """The offset is measured from the frame edge, so that edge has to be visible."""
    from PyQt6.QtGui import QColor

    from negpy.desktop.view.styles.theme import THEME

    label = ScanWindowLabel()
    label.setFixedSize(120, 80)
    black = QPixmap(120, 80)
    black.fill(QColor("#000000"))
    label.set_frame(black)

    shot = _render(label)
    rect = label._display()
    assert rect is not None

    on_edge = shot.pixelColor(rect.left(), rect.top() + rect.height() // 2)
    inside = shot.pixelColor(rect.left() + rect.width() // 2, rect.top() + rect.height() // 2)
    # The house red, undiluted, with the picture itself left alone.
    assert on_edge.name() == QColor(THEME.mark_photo).name()
    assert inside.red() == 0


def test_an_empty_tile_is_not_outlined() -> None:
    """Nothing was detected there, so there is no boundary to mark."""
    label = ScanWindowLabel()
    label.setFixedSize(120, 80)

    shot = _render(label)

    assert label._display() is None
    assert shot.pixelColor(0, 40).red() == shot.pixelColor(60, 40).red()


def test_an_enlarged_preview_is_drawn_smooth_not_in_blocks() -> None:
    """A low-dpi preview is shown larger than its pixels; nearest-neighbour scaling made its noise read as blocks."""
    from PyQt6.QtGui import QColor, QImage

    img = QImage(2, 1, QImage.Format.Format_RGB32)
    img.setPixel(0, 0, QColor(0, 0, 0).rgb())
    img.setPixel(1, 0, QColor(255, 255, 255).rgb())
    label = _label(200, 100)
    label.set_frame(QPixmap.fromImage(img))

    shot = label.grab().toImage()
    row = shot.height() // 2
    middle = [QColor(shot.pixel(x, row)).red() for x in range(shot.width() * 3 // 10, shot.width() * 7 // 10)]

    assert any(40 < v < 215 for v in middle), "the step between the two pixels is not interpolated"


# ── cropping ──────────────────────────────────────────────────────────────


def _croppable(rect=None) -> tuple[ScanWindowLabel, list]:
    label = _label(400, 200)
    label.set_frame(QPixmap(400, 200))
    label.set_window(rect)
    changes: list = []
    label.windowChanged.connect(changes.append)
    return label, changes


def _drag(label: ScanWindowLabel, start: tuple[int, int], end: tuple[int, int]) -> None:
    QTest.mousePress(label, Qt.MouseButton.LeftButton, pos=QPoint(*start))
    QTest.mouseMove(label, QPoint(*end))
    QTest.mouseRelease(label, Qt.MouseButton.LeftButton, pos=QPoint(*end))


@pytest.mark.parametrize("rect", [None, (0.3, 0.3, 0.7, 0.7)])
@pytest.mark.parametrize("wobble", [0, 3])
def test_a_click_makes_no_crop_and_keeps_the_one_that_is_there(rect, wobble) -> None:
    label, changes = _croppable(rect)

    _drag(label, (380, 180), (380 - wobble, 180 - wobble))

    assert label.scan_rect() == rect
    assert changes == []


def test_a_drag_outside_the_crop_starts_a_new_one_from_the_press() -> None:
    label, changes = _croppable((0.6, 0.6, 0.9, 0.9))

    _drag(label, (40, 20), (200, 100))

    assert label.scan_rect() == pytest.approx((0.1, 0.1, 0.5, 0.5), abs=0.01)
    assert len(changes) == 1


def test_a_view_only_label_leaves_the_mouse_and_the_keyboard_to_its_tile() -> None:
    label = ScanWindowLabel(editable=False)

    assert label.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    assert label.focusPolicy() == Qt.FocusPolicy.NoFocus


def _key(label: ScanWindowLabel, key: Qt.Key, mods=Qt.KeyboardModifier.NoModifier) -> None:
    QTest.keyClick(label, key, mods)


def test_the_keyboard_makes_moves_and_removes_a_crop() -> None:
    label, changes = _croppable()
    assert label.focusPolicy() == Qt.FocusPolicy.StrongFocus and label.accessibleName()

    _key(label, Qt.Key.Key_Right)  # the whole frame has nowhere to go
    assert label.scan_rect() is None and changes == []

    _key(label, Qt.Key.Key_Left, Qt.KeyboardModifier.ShiftModifier)
    _key(label, Qt.Key.Key_Up, Qt.KeyboardModifier.ShiftModifier)
    assert label.scan_rect() == pytest.approx((0.0, 0.0, 0.99, 0.99))

    _key(label, Qt.Key.Key_Right)
    _key(label, Qt.Key.Key_Down)
    assert label.scan_rect() == pytest.approx((0.01, 0.01, 1.0, 1.0))
    assert len(changes) == 4

    _key(label, Qt.Key.Key_Delete)
    assert label.scan_rect() is None and changes[-1] is None


def test_the_keyboard_cannot_shrink_a_crop_to_a_speck() -> None:
    label, _ = _croppable((0.5, 0.5, 0.53, 0.53))

    for _ in range(9):
        _key(label, Qt.Key.Key_Left, Qt.KeyboardModifier.ShiftModifier)

    x1, _y1, x2, _y2 = label.scan_rect()
    assert (x1, x2) == pytest.approx((0.5, 0.52))
