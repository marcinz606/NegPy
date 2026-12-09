"""A 135 film carton, drawn as the picker shows it.

The carton face follows a real 135 box: the maker's wordmark and the exposure count
on top, the model word large, and a band along the bottom carrying the format and
the ISO. A stock with no carton colors of its own takes the ones its film type uses.
"""

from __future__ import annotations


from PyQt6.QtCore import QRect, Qt
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPixmap

from negpy.features.metadata.gear_models import FilmStock
from negpy.features.metadata.carton import (
    EXPOSURES,
    band_ink,
    carton_colors,
    format_label,
    maker_mark,
    model_word,
    shade,
)

# The picker's carton and the summary strip's.
BOX_WIDTH, BOX_HEIGHT = 56, 42
MINI_WIDTH, MINI_HEIGHT = 36, 26


def draw_carton(painter: QPainter, stock: FilmStock, rect: QRect, *, scale: float = 1.0) -> None:
    """Paint one carton into *rect*, at *scale* of the picker's size."""
    face, band, brand_ink = carton_colors(stock)
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setClipRect(rect)
    painter.fillRect(rect, QColor(face))

    # The lid's seam, and the darker spine on the right.
    painter.fillRect(QRect(rect.left(), rect.top() + round(rect.height() * 0.14), rect.width(), 1), QColor(0, 0, 0, 71))
    spine = round(rect.width() * 0.08)
    painter.fillRect(QRect(rect.right() - spine + 1, rect.top(), spine, round(rect.height() * 0.76)), QColor(shade(face, -0.22)))

    # The bottom band: the format on the left, the ISO on the right.
    band_height = round(rect.height() * 0.24)
    band_rect = QRect(rect.left(), rect.bottom() - band_height + 1, rect.width(), band_height)
    painter.fillRect(band_rect, QColor(band))
    band_font = QFont(painter.font())
    band_font.setPixelSize(max(4, round(6 * scale)))
    band_font.setWeight(QFont.Weight.Bold)
    painter.setFont(band_font)
    painter.setPen(QColor(band_ink(band)))
    inner = band_rect.adjusted(round(rect.width() * 0.06), 0, -round(rect.width() * 0.06), 0)
    painter.drawText(inner, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, format_label(stock))
    painter.drawText(inner, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, str(stock.iso))

    # The maker's wordmark and the exposure count, then the model word.
    pad_x = round(rect.width() * 0.08)
    top = rect.top() + round(rect.height() * 0.18)
    word, ink, weight = maker_mark(stock, face, brand_ink)
    mark_font = QFont(painter.font())
    mark_font.setPixelSize(max(4, round(6 * scale)))
    mark_font.setWeight(QFont.Weight(weight))
    painter.setFont(mark_font)
    painter.setPen(QColor(ink))
    mark_rect = QRect(rect.left() + pad_x, top, rect.width() - 2 * pad_x - round(rect.width() * 0.14), round(rect.height() * 0.24))
    painter.drawText(mark_rect, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft, _elided(painter, word, mark_rect.width()))
    count_font = QFont(painter.font())
    count_font.setPixelSize(max(4, round(6 * scale)))
    count_font.setFamily("monospace")
    painter.setFont(count_font)
    painter.setPen(QColor(brand_ink))
    painter.drawText(mark_rect, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight, EXPOSURES)

    model_font = QFont(painter.font())
    model_font.setPixelSize(max(5, round(8 * scale)))
    model_font.setWeight(QFont.Weight.Black)
    painter.setFont(model_font)
    painter.setPen(QColor(brand_ink))
    model_rect = QRect(rect.left() + pad_x, mark_rect.bottom(), rect.width() - 2 * pad_x, round(rect.height() * 0.3))
    painter.drawText(
        model_rect, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft, _elided(painter, model_word(stock), model_rect.width())
    )
    painter.restore()


def _elided(painter: QPainter, text: str, width: int) -> str:
    return QFontMetrics(painter.font()).elidedText(text, Qt.TextElideMode.ElideRight, width)


def carton_pixmap(stock: FilmStock, *, mini: bool = False) -> QPixmap:
    """The stock's carton as a pixmap, at the picker's size or the summary strip's."""
    width, height = (MINI_WIDTH, MINI_HEIGHT) if mini else (BOX_WIDTH, BOX_HEIGHT)
    pixmap = QPixmap(width, height)
    pixmap.fill(QColor(0, 0, 0, 0))
    painter = QPainter(pixmap)
    draw_carton(painter, stock, QRect(0, 0, width, height), scale=MINI_WIDTH / BOX_WIDTH if mini else 1.0)
    painter.end()
    return pixmap
