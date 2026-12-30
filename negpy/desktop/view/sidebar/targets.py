"""The card of the targets page: the Auto Density and Auto Grade targets, which hold for every roll."""

from typing import Dict

from PyQt6.QtCore import QEvent, QObject, Qt, pyqtSignal
from PyQt6.QtGui import QKeyEvent
from PyQt6.QtWidgets import QAbstractSpinBox, QApplication, QHBoxLayout, QSizePolicy, QVBoxLayout, QWidget

from negpy.desktop.targets_page import TargetsPage
from negpy.desktop.view.styles.templates import hint_label, wrap_tooltip
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.sliders import BaseSlider, CompactSlider, PillSlider
from negpy.features.exposure.models import DEFAULT_TARGETS, TUNABLE_TARGETS
from negpy.kernel.system.i18n import tr

# Fractions in the model, shown as percent.
_PERCENT_KEYS = frozenset({"anchor_meter_strength", "auto_grade_strength"})
# At its minimum the target is off.
_OFF_AT_MIN = frozenset({"shadow_hold_strength", "highlight_hold_density"})

# (key, slider label, what its low end does, what its high end does, tooltip).
_ROWS = (
    (
        "anchor_target_density",
        tr("Print Density Target"),
        tr("Brighter"),
        tr("Darker"),
        tr("Raise to print the middle tones darker, or lower to print them brighter."),
    ),
    (
        "anchor_meter_strength",
        tr("Metering Strength"),
        tr("Keep the mood"),
        tr("All alike"),
        tr("How closely Auto Density follows the meter, so a higher value prints dark and bright scenes more alike."),
    ),
    (
        "anchor_meter_band",
        tr("Metering Band"),
        tr("Small changes"),
        tr("Big changes"),
        tr("The largest brightness change Auto Density may make, so a lower value keeps a roll more even."),
    ),
    (
        "auto_grade_target",
        tr("Contrast Target"),
        tr("Softer"),
        tr("Punchier"),
        tr("The printed contrast Auto Grade aims for on every frame, higher for punchier prints."),
    ),
    (
        "auto_grade_strength",
        tr("Adaptation Strength"),
        tr("Keep contrast"),
        tr("All alike"),
        tr("How much Auto Grade adapts the grade to each negative to give every frame the same detail range."),
    ),
    (
        "shadow_reach_density",
        tr("Shadow Reach"),
        tr("Gray shadows"),
        tr("Black shadows"),
        tr("How dark the darkest detail must print, so a flat negative still gets a black."),
    ),
    (
        "shadow_hold_strength",
        tr("Shadow Hold"),
        tr("Off"),
        tr("Lighter shadows"),
        tr("Lifts the shadows of a contrasty frame when its darkest detail would go black."),
    ),
    (
        "highlight_hold_density",
        tr("Highlight Hold"),
        tr("Off"),
        tr("Grayer whites"),
        tr("Keeps detail in the brightest areas, such as a sunlit wall or sky, so they do not print pure white."),
    ),
)


def _shown(key: str, value: float) -> float:
    return value * 100.0 if key in _PERCENT_KEYS else value


def _stored(key: str, value: float) -> float:
    return value / 100.0 if key in _PERCENT_KEYS else value


def _make_slider(key: str, label: str, value: float) -> CompactSlider:
    lo, hi = TUNABLE_TARGETS[key]
    if key in _PERCENT_KEYS:
        slider = CompactSlider(label, lo * 100.0, hi * 100.0, value * 100.0, step=1.0, precision=1, unit="%")
    else:
        slider = CompactSlider(label, lo, hi, value)
    slider.set_default(_shown(key, DEFAULT_TARGETS[key]))
    if key in _OFF_AT_MIN:
        slider.spin.setSpecialValueText(tr("Off"))
    return slider


class _EndWords(QWidget):
    """What each end of a slider does, under the two ends of its line."""

    def __init__(self, slider: CompactSlider, low: str, high: str) -> None:
        super().__init__()
        self._slider = slider
        self._row = QHBoxLayout(self)
        self._row.setContentsMargins(0, 0, 0, 0)
        self._labels = [hint_label(low), hint_label(high)]
        for label in self._labels:
            label.setWordWrap(False)
            policy = label.sizePolicy()
            policy.setRetainSizeWhenHidden(True)  # or the card would change its height with its width
            label.setSizePolicy(policy)
            self._row.addWidget(label)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)  # a narrow panel goes without them
        self._row.insertStretch(1, 1)
        slider.slider.setAccessibleDescription(f"{low}, {high}")
        slider.slider.installEventFilter(self)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Move):
            line = self._slider.slider.geometry().adjusted(PillSlider.END_WIDTH, 0, -PillSlider.END_WIDTH, 0)
            self._row.setContentsMargins(line.left(), 0, max(0, self._slider.width() - line.right() - 1), 0)
            fits = sum(label.sizeHint().width() for label in self._labels) + self._row.spacing() <= line.width()
            for label in self._labels:
                label.setVisible(fits)
        return False


class TargetsCard(QWidget):
    kept = pyqtSignal()

    def __init__(self, page: TargetsPage) -> None:
        super().__init__()
        self._page = page
        self.sliders: Dict[str, CompactSlider] = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(THEME.space_md)
        for key, label, low, high, tooltip in _ROWS:
            slider = _make_slider(key, label, page.values[key])
            slider.setToolTip(wrap_tooltip(tooltip))
            slider.valueChanged.connect(lambda value, key=key: page.move(key, _stored(key, value)))
            slider.valueCommitted.connect(lambda value, key=key: self._on_committed(key, value))
            self.sliders[key] = slider
            row = QVBoxLayout()
            row.setSpacing(0)
            row.addWidget(slider)
            row.addWidget(_EndWords(slider, low, high))
            layout.addLayout(row)
        layout.addSpacing(THEME.space_sm)
        how = tr("Click a photo in the Film Strip to add or remove it, or drag it onto the page. Drag the photos to reorder them.")
        layout.addWidget(hint_label(how))
        self._reach_hint = hint_label("")
        layout.addWidget(self._reach_hint)
        self._sync_reach()
        page.arranged.connect(self._sync_reach)
        page.replaced.connect(self._follow)
        page.settling.connect(self._settle)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        """Enter keeps the targets, as on the photos. In a number box it only ends the typing."""
        if event.key() not in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            super().keyPressEvent(event)
        elif self._end_typing():
            self.setFocus()
        else:
            self.kept.emit()

    def _settle(self) -> None:
        BaseSlider.end_gesture()
        if self._end_typing():
            self.setFocus()

    def _end_typing(self) -> bool:
        """Read the number that is being typed. False when there is none."""
        box = QApplication.focusWidget()
        if not isinstance(box, QAbstractSpinBox):
            return False
        box.clearFocus()
        return True

    def _sync_reach(self) -> None:
        """What the targets change."""
        if self._page.moves_photos or not self._page.photos:
            self._reach_hint.setText(tr("Changes apply to all your rolls."))
        else:
            self._reach_hint.setText(tr("Auto Density and Auto Grade are off on these photos, so the targets do not change them."))

    def _on_committed(self, key: str, value: float) -> None:
        self._page.move(key, _stored(key, value))  # the only signal of a quick release
        self._page.commit()

    def _follow(self) -> None:
        for key, slider in self.sliders.items():
            slider.replace_value(_shown(key, self._page.values[key]))
