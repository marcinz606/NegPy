"""What floats over the window, a tooltip or Find: a borderless box in a faint shadow, and key caps."""

import os
from math import ceil

from PyQt6.QtCore import QPoint, QRect, QRectF, QSize, Qt
from PyQt6.QtGui import QColor, QFont, QFontMetricsF, QGuiApplication, QPainter, QPainterPath, QRegion
from PyQt6.QtWidgets import QLabel, QWidget

from negpy.desktop.view.styles.templates import with_alpha
from negpy.desktop.view.styles.theme import THEME

# Room around the box for its shadow, a faint one: the box's lighter surface sets it off already.
SHADOW = 6
_SHADOW_DROP = 1
_KEY_FILL_ALPHA = 30


def paint_box(p: QPainter, box: QRectF, surface: str) -> None:
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(with_alpha(THEME.mark_shadow, 6))
    for spread in range(SHADOW - _SHADOW_DROP, 0, -1):
        ring = box.adjusted(-spread, -spread, spread, spread).translated(0, _SHADOW_DROP)
        p.drawRoundedRect(ring, THEME.radius_xl + spread, THEME.radius_xl + spread)
    p.setBrush(QColor(surface))
    p.drawRoundedRect(box, THEME.radius_xl, THEME.radius_xl)


def cut_to_box(window: QWidget) -> None:
    """Drop the shadow where a window's clear pixels may not show what is behind it. An X11 desktop
    may have no compositor and draw them black, and Qt cannot tell."""
    if QGuiApplication.platformName() != "xcb" or os.environ.get("WAYLAND_DISPLAY"):
        return
    shape = QPainterPath()
    shape.addRoundedRect(QRectF(window.rect().adjusted(SHADOW, SHADOW, -SHADOW, -SHADOW)), THEME.radius_xl, THEME.radius_xl)
    window.setMask(QRegion(shape.toFillPolygon().toPolygon()))


def key_cap_size(key: str, font: QFont) -> QSize:
    metrics = QFontMetricsF(font)
    height = ceil(metrics.height()) + THEME.space_xs
    return QSize(max(height, ceil(metrics.horizontalAdvance(key)) + 2 * THEME.space_md), height)


def paint_key_cap(p: QPainter, cap: QRectF, key: str, font: QFont) -> None:
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(with_alpha(THEME.text_primary, _KEY_FILL_ALPHA))
    p.drawRoundedRect(cap, THEME.radius_md, THEME.radius_md)
    p.setPen(QColor(THEME.text_primary))
    p.setFont(font)
    p.drawText(cap, Qt.AlignmentFlag.AlignCenter, key)


class KeyCap(QLabel):
    """A shortcut as a key."""

    def sizeHint(self) -> QSize:
        return key_cap_size(self.text(), self.font())

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def paintEvent(self, a0) -> None:
        size = self.sizeHint()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        cap = QRect(QPoint(0, (self.height() - size.height()) // 2), size)
        paint_key_cap(p, QRectF(cap), self.text(), self.font())
