from negpy.kernel.system.i18n import mark, tr
from typing import List, Optional, Sequence, Tuple

from PyQt6.QtCore import QPoint, QRect, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QPainter
import qtawesome as qta
from PyQt6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from negpy.desktop.view.styles.templates import channel_markup, header_button, labeled_action, wrap_tooltip
from negpy.desktop.view.styles.theme import THEME
from negpy.features.exposure.stats import StatRow

CLIPPING_TOOLTIP = tr("Share of the picture that prints pure black in the shadows or pure white in the highlights.")

_TOOLTIPS = {
    mark("Negative"): (tr("How contrasty the negative is: its estimated density range (Δ), read as flat, normal or contrasty.")),
    mark("Exposure"): (tr("Where the midtones sit, in stops: positive is bright (high-key), negative is dark (low-key).")),
    mark("Black"): (tr("Share of the negative that prints as paper black, with no detail in the shadows.")),
    mark("White"): (tr("Share of the negative that prints as paper white, with no detail in the highlights.")),
    mark("Clipping"): CLIPPING_TOOLTIP,
    mark("Scan clip"): (tr("Share of each channel at the scanner's maximum, which no edit can bring back.")),
    mark("Gamut"): (tr("Share of the picture that the proof printer or paper cannot print, shown while soft proofing.")),
    mark("Repair"): (tr("Share of the scan that dust removal rewrote, which can change the picture itself above 5%.")),
}


def _row_tip(row: StatRow) -> str:
    tip = _TOOLTIPS.get(row.name, "")
    return f"{tip}\n\n{row.detail}" if tip and row.detail else tip or row.detail


# One per zone-placement pin, in pin order. The canvas overlay draws its rings in these
# same colors, so the sidebar row and the pin on the photo match by eye.
PIN_COLORS = (THEME.mark_photo, THEME.channel_blue, THEME.status_success)


def _lock_height(label: QLabel, sample: str) -> None:
    """Freeze a label at the height of *sample*. Zone fractions can come from a taller
    fallback font, and the Analysis chart above absorbs every pixel a row gains."""
    text = label.text()
    label.setText(sample)
    label.ensurePolished()
    label.setFixedHeight(label.sizeHint().height())
    label.setText(text)


class ZonePlacementRows(QWidget):
    """Zone-placement rows under the zone strip: one per pinned spot with a ⅓-step target
    stepper and its own remove button, plus Place zones. Dumb widget — the controller
    owns the pins and the solve; rows arrive via refresh() as (index, measured roman,
    target zone, achieved roman when the target is out of the paper's scale, solvable)."""

    target_changed = pyqtSignal(int, float)
    apply_clicked = pyqtSignal()
    remove_clicked = pyqtSignal(int)

    _TOOLTIP = tr("Zone placement: pick a zone on the strip, then click the picture, and that spot prints in that zone.")

    def __init__(self, parent=None):
        super().__init__(parent)
        col = QVBoxLayout(self)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(THEME.space_xs)
        name_css = f"color: {THEME.text_secondary}; font-size: {THEME.font_size_small}px;"
        value_css = f"color: {THEME.text_primary}; font-size: {THEME.font_size_small}px;"
        warn_css = f"color: {THEME.warn_amber}; font-size: {THEME.font_size_small}px;"

        self._targets: dict = {}
        self._rows: List[QWidget] = []
        self._names: List[QLabel] = []
        self._target_labels: List[QLabel] = []
        self._lands: List[QLabel] = []
        self._steppers: List[Tuple[QPushButton, QPushButton]] = []
        self._removes: List[QPushButton] = []
        for i, color in enumerate(PIN_COLORS):
            row = QWidget()
            grid = QGridLayout(row)
            grid.setContentsMargins(0, 0, 0, 0)
            grid.setHorizontalSpacing(THEME.space_md)
            grid.setColumnStretch(1, 1)
            swatch = QLabel()
            swatch.setFixedSize(2 * THEME.radius_md, 2 * THEME.radius_md)
            swatch.setStyleSheet(f"background: {color}; border-radius: {THEME.radius_md}px;")
            name = QLabel("")
            name.setStyleSheet(name_css)
            minus = header_button(qta.icon("ph.minus-bold", color=THEME.text_secondary), tr("One third of a zone darker"))
            plus = header_button(qta.icon("ph.plus-bold", color=THEME.text_secondary), tr("One third of a zone lighter"))
            target = QLabel("")
            target.setStyleSheet(value_css)
            target.setAlignment(Qt.AlignmentFlag.AlignCenter)
            target.setMinimumWidth(34)
            lands = QLabel("")
            lands.setStyleSheet(warn_css)
            remove = header_button(qta.icon("ph.x-bold", color=THEME.text_secondary), tr("Remove this pin"))
            minus.clicked.connect(lambda _=False, idx=i: self._step(idx, -1.0 / 3.0))
            plus.clicked.connect(lambda _=False, idx=i: self._step(idx, 1.0 / 3.0))
            remove.clicked.connect(lambda _=False, idx=i: self.remove_clicked.emit(idx))
            grid.addWidget(swatch, 0, 0)
            grid.addWidget(name, 0, 1)
            grid.addWidget(minus, 0, 2)
            grid.addWidget(target, 0, 3)
            grid.addWidget(plus, 0, 4)
            grid.addWidget(remove, 0, 5)
            grid.addWidget(lands, 1, 1, 1, 5)
            _lock_height(name, "Pin 1 · reads VIII⅔")
            _lock_height(target, "VIII⅔")
            _lock_height(lands, "→ lands VIII⅔")
            col.addWidget(row)
            self._rows.append(row)
            self._names.append(name)
            self._target_labels.append(target)
            self._lands.append(lands)
            self._steppers.append((minus, plus))
            self._removes.append(remove)

        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, THEME.space_xs, 0, THEME.space_xs)
        self.apply_btn = labeled_action("", tr("Place Zones"), tr("Commit the solved print (Enter)"), primary=True)
        self.apply_btn.clicked.connect(self.apply_clicked.emit)
        buttons.addWidget(self.apply_btn)
        col.addLayout(buttons)

        self.solving = QLabel("")
        self.solving.setStyleSheet(name_css)
        self.solving.setVisible(False)
        col.addWidget(self.solving)

        self.setToolTip(self._TOOLTIP)
        self.setVisible(False)

    def _step(self, index: int, delta: float) -> None:
        if index in self._targets:
            self.target_changed.emit(index, self._targets[index] + delta)

    def refresh(self, readouts: Sequence[Tuple[int, str, float, Optional[str], bool]], solving: str = "") -> None:
        from negpy.features.exposure.densitometer import zone_roman

        self._targets = {}
        self.setVisible(bool(readouts))
        for row in self._rows:
            row.setVisible(False)
        solvable = False
        for index, measured, target, achieved, row_solvable in readouts:
            if not 0 <= index < len(self._rows):
                continue
            self._targets[index] = target
            self._rows[index].setVisible(True)
            self._names[index].setText(tr("Pin {value} · reads {measured}", value=index + 1, measured=measured))
            self._target_labels[index].setText(zone_roman(target))
            if achieved is not None:
                self._lands[index].setText(tr("→ lands {achieved}", achieved=achieved))
                self._lands[index].setToolTip(tr("Outside the paper's range at this grade and exposure, so the closest print is shown."))
            else:
                self._lands[index].setText("")
                self._lands[index].setToolTip("")
            self._lands[index].setVisible(achieved is not None)
            solvable = row_solvable
        self.apply_btn.setEnabled(solvable)
        self.apply_btn.setToolTip(tr("Grade needs two different tones, but the outer pins read the same tone.") if not solvable else "")
        self.solving.setText(solving)
        self.solving.setVisible(bool(solving))


# Grid columns for a stat's (name, value) pair: even slots sit left of the divider
# (column 2), odd slots to its right.
_PAIR_COLUMNS = ((0, 1), (3, 4))


class FactsLine(QWidget):
    """Readouts on one line, with short names where the full ones do not fit. A warning takes a
    sign as well as amber; a fact past the end of the line is left out. Where no fact fits, the
    sign of a warning stands alone."""

    _SIGN = 10
    _GAP = 2 * THEME.space_lg + 1  # between two facts, around the divider

    def __init__(self, parent=None):
        super().__init__(parent)
        self._rows: List[StatRow] = []
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_rows(self, rows: Sequence[StatRow]) -> None:
        self._rows = list(rows)
        self.setAccessibleName(self.text())
        self.updateGeometry()
        self.update()

    def rows(self) -> List[StatRow]:
        return self._rows

    def text(self) -> str:
        return ", ".join(("⚠ " if row.warn else "") + " ".join(self._words(row, False)) for row in self._rows)

    @staticmethod
    def _words(row: StatRow, short: bool) -> List[str]:
        name = row.short_label if short else row.label or tr(row.name)
        return [name, row.value] if name else [row.value]

    def _metrics(self) -> QFontMetrics:
        font = QFont(self.font())
        font.setPixelSize(THEME.font_size_small)
        return QFontMetrics(font)

    def _widths(self, short: bool) -> List[int]:
        fm = self._metrics()
        return [
            fm.horizontalAdvance(" ".join(self._words(row, short))) + (self._SIGN + THEME.space_xs if row.warn else 0) for row in self._rows
        ]

    def _total(self, short: bool) -> int:
        return sum(self._widths(short)) + self._GAP * max(0, len(self._rows) - 1)

    def _places(self) -> Tuple[bool, List[Tuple[StatRow, QRect]]]:
        short = self._total(False) > self.width()
        x, places = 0, []
        for row, width in zip(self._rows, self._widths(short)):
            if x + width > self.width():
                break
            places.append((row, QRect(x, 0, width, self.height())))
            x += width + self._GAP
        return short, places

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(self._total(False), self._metrics().height() + 2 * THEME.space_xs)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(0, self.sizeHint().height())

    def tip_at(self, pos: QPoint) -> Optional[Tuple[str, Optional[QRect]]]:
        return next(((wrap_tooltip(_row_tip(row)), rect) for row, rect in self._places()[1] if rect.contains(pos)), None)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        font = QFont(self.font())
        font.setPixelSize(THEME.font_size_small)
        painter.setFont(font)
        space = painter.fontMetrics().horizontalAdvance(" ")
        short, places = self._places()
        for i, (row, rect) in enumerate(places):
            x = rect.x()
            if i:
                painter.fillRect(
                    x - self._GAP // 2 - 1, THEME.space_xs, 1, self.height() - 2 * THEME.space_xs, QColor(THEME.border_primary)
                )
            if row.warn:
                self._draw_sign(painter, x)
                x += self._SIGN + THEME.space_xs
            words = self._words(row, short)
            for n, word in enumerate(words, 1):
                color = THEME.warn_amber if row.warn else THEME.text_primary if n == len(words) else THEME.text_secondary
                painter.setPen(QColor(color))
                width = painter.fontMetrics().horizontalAdvance(word)
                painter.drawText(QRect(x, 0, width + 1, self.height()), Qt.AlignmentFlag.AlignVCenter, word)
                x += width + space
        if not places and any(row.warn for row in self._rows):
            self._draw_sign(painter, 0)

    def _draw_sign(self, painter: QPainter, x: int) -> None:
        sign = qta.icon("ph.warning-fill", color=THEME.warn_amber).pixmap(QSize(self._SIGN, self._SIGN), self.devicePixelRatioF())
        painter.drawPixmap(x, (self.height() - self._SIGN) // 2, sign)


class NegativeStatsWidget(QWidget):
    """Compact numerical read-out of the negative behind the Analysis card's fold.

    Two stats share each grid row (name|value|name|value) so the read-out
    claims about half the vertical height of one-stat-per-row.
    """

    _ROWS = 4

    # True while any stat shows amber.
    warning_changed = pyqtSignal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        grid = QGridLayout(self)
        grid.setContentsMargins(0, THEME.space_sm, 0, THEME.space_xs)
        grid.setHorizontalSpacing(THEME.space_lg)
        grid.setVerticalSpacing(THEME.space_xs)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(4, 1)

        name_css = f"color: {THEME.text_secondary}; font-size: {THEME.font_size_small}px;"
        self._value_css = f"color: {THEME.text_primary}; font-size: {THEME.font_size_small}px;"
        self._warn_css = f"color: {THEME.warn_amber}; font-size: {THEME.font_size_small}px;"

        self._names: List[QLabel] = []
        self._values: List[QLabel] = []
        self._dividers: List[QFrame] = []
        for i in range(self._ROWS):
            grid_row = i // 2
            name_col, value_col = _PAIR_COLUMNS[i % 2]
            name = QLabel("")
            name.setStyleSheet(name_css)
            value = QLabel("")
            value.setStyleSheet(self._value_css)
            value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            grid.addWidget(name, grid_row, name_col)
            grid.addWidget(value, grid_row, value_col)
            self._names.append(name)
            self._values.append(value)
            if i % 2 == 0:
                divider = QFrame()
                divider.setFrameShape(QFrame.Shape.VLine)
                divider.setFrameShadow(QFrame.Shadow.Plain)
                divider.setStyleSheet(f"color: {THEME.border_color};")
                grid.addWidget(divider, grid_row, 2)
                self._dividers.append(divider)

    def update_stats(self, rows: List[StatRow]) -> None:
        for i in range(self._ROWS):
            # Unused slots hide rather than blank: an empty QLabel still claims its font
            # height, and the Analysis chart above absorbs every pixel a row takes.
            used = i < len(rows)
            self._names[i].setVisible(used)
            self._values[i].setVisible(used)
            if not used:
                self._names[i].setText("")
                self._values[i].setText("")
                self._names[i].setToolTip("")
                self._values[i].setToolTip("")
                continue
            row = rows[i]
            tip = _row_tip(row)
            self._names[i].setText(tr(row.name))
            # A warning stays all amber, so the amber reads.
            self._values[i].setText(channel_markup(row.value.split(" · ")) if row.per_channel and not row.warn else row.value)
            css = self._warn_css if row.warn else self._value_css
            if self._values[i].styleSheet() != css:
                self._values[i].setStyleSheet(css)
            # Tooltip per stat (hover its name or value), not merged across the pair.
            self._names[i].setToolTip(tip)
            self._values[i].setToolTip(tip)
        for pair, divider in enumerate(self._dividers):
            # A divider separates two stats; hide it when the pair's second slot is empty.
            divider.setVisible(2 * pair + 1 < len(rows))
        self.warning_changed.emit(any(row.warn for row in rows[: self._ROWS]))
