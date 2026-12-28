from PyQt6.QtCore import QPoint, QRect, QSize, Qt
from PyQt6.QtGui import QPainter
from PyQt6.QtWidgets import QLabel

from negpy.desktop.view.styles.templates import wrap_tooltip


class ElidedLabel(QLabel):
    """Single-line label that shrinks below its text, ending it in … and showing the
    full text on hover. `text()` stays the full text."""

    tip_as_written = True

    def minimumSizeHint(self) -> QSize:
        return QSize(0, super().minimumSizeHint().height())

    def is_elided(self) -> bool:
        return self.fontMetrics().horizontalAdvance(self.text()) > self.contentsRect().width()

    def paintEvent(self, a0) -> None:
        rect = self.contentsRect()
        text = self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight, rect.width())
        QPainter(self).drawText(rect, int(self.alignment()), text)

    def tip_at(self, pos: QPoint) -> tuple[str, QRect | None] | None:
        if not self.is_elided():
            return None
        full = wrap_tooltip(self.text())
        own = "" if self.toolTip() in (full, self.text()) else self.toolTip()
        return wrap_tooltip(full, footer=f"<br>{own.removeprefix('<qt>').removesuffix('</qt>')}" if own else ""), None
