import math
from typing import Optional

from PyQt6.QtWidgets import (
    QApplication,
    QPushButton,
    QWidget,
    QHBoxLayout,
    QSlider,
    QLabel,
    QDoubleSpinBox,
    QLayout,
    QSizePolicy,
    QSpacerItem,
    QStyle,
    QVBoxLayout,
)
from PyQt6.QtGui import QPainter, QColor, QPen, QValidator
from PyQt6.QtCore import Qt, pyqtSignal, QTimer, QRectF, QEvent, QLocale, QSize
from negpy.desktop.view.styles.theme import THEME
from negpy.kernel.system.i18n import tr
from negpy.desktop.view.styles.templates import (
    EditedDot,
    FieldLabel,
    slider_handle_qss,
    slider_label_qss,
    slider_value_qss,
    STEP_ARROW_WIDTH,
    step_arrow,
    wrap_tooltip,
)


# text_muted is too dim to read on the tooltip background.
_RESET_HINT = f'<div style="color:{THEME.text_secondary};">{tr("Double-click to reset")}</div>'

# Quiet period after the last slider step before a render is asked for.
_EMIT_INTERVAL_MS = 16
# Longest a moving drag waits for a render: without it a steady drag renders only when it pauses.
_MAX_WAIT_MS = 16


class _NoScrollSlider(QSlider):
    def __init__(self, *args, default_pos: Optional[float] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._default_pos = default_pos
        self._default_slider_value: Optional[int] = None
        self._drag_anchor_px: Optional[float] = None
        self._drag_anchor_value: int = 0

    def wheelEvent(self, event) -> None:
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()

    def _value_from_x(self, x: float) -> int:
        # Mirrors paintEvent's handle mapping (handle_w=12), so click-to-position and the
        # default-marker tick agree. Any y within the widget maps here.
        handle_w = 12
        usable = max(1, self.width() - handle_w)
        pos = max(0.0, min(1.0, (x - handle_w / 2) / usable))
        if self.invertedAppearance():
            pos = 1.0 - pos
        return self.minimum() + round(pos * (self.maximum() - self.minimum()))

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            mods = event.modifiers()
            if mods & Qt.KeyboardModifier.ControlModifier and self._default_slider_value is not None:
                self.setValue(self._default_slider_value)
                self.sliderReleased.emit()
                event.accept()
                return
            # Jump the handle under the cursor, ignoring y, then let Qt grab it so the drag continues
            # from there. Shift keeps the handle put for a relative fine-drag from where it is.
            if not mods & Qt.KeyboardModifier.ShiftModifier:
                self.setValue(self._value_from_x(event.position().x()))
            self._drag_anchor_px = event.position().x()
            self._drag_anchor_value = self.value()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self.isSliderDown() and self._drag_anchor_px is not None and event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            usable = max(1, self.width() - 12)
            rng = self.maximum() - self.minimum()
            delta_px = event.position().x() - self._drag_anchor_px
            if self.invertedAppearance():
                delta_px = -delta_px
            value_change = int(round(delta_px * 0.1 * rng / usable))
            new_value = max(self.minimum(), min(self.maximum(), self._drag_anchor_value + value_change))
            self.setValue(new_value)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._drag_anchor_px = None
        super().mouseReleaseEvent(event)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if self._default_pos is None:
            return
        groove_y = self.height() // 2
        handle_w = 12
        usable = self.width() - handle_w
        x = handle_w // 2 + int(self._default_pos * usable)
        handle_x = handle_w // 2 + QStyle.sliderPositionFromValue(
            self.minimum(), self.maximum(), self.value(), usable, self.invertedAppearance()
        )
        # Over the handle the tick would read as a notch in it.
        if abs(handle_x - x) <= handle_w // 2 + 1:
            return
        p = QPainter(self)
        pen = QPen(QColor(THEME.text_unit), 1)
        p.setPen(pen)
        p.drawLine(x, groove_y - 1, x, groove_y + 2)


class _NoScrollSpinBox(QDoubleSpinBox):
    """Always prints a decimal point; a typed comma is read as one."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        locale = QLocale.c()
        locale.setNumberOptions(QLocale.NumberOption.OmitGroupSeparator)
        self.setLocale(locale)

    def validate(self, text: str, pos: int):
        state, text, pos = super().validate(text.replace(",", "."), pos)
        if state == QValidator.State.Invalid:
            # A number past an end may be typed; fixup then takes that end.
            try:
                float(text.removesuffix(self.suffix()).strip())
                state = QValidator.State.Intermediate
            except ValueError:
                pass
        return state, text, pos

    def valueFromText(self, text: str) -> float:
        return super().valueFromText(text.replace(",", "."))

    def fixup(self, text: str) -> str:
        try:
            value = float(text.replace(",", ".").removesuffix(self.suffix()).strip())
        except ValueError:
            return super().fixup(text)
        return self.textFromValue(min(max(value, self.minimum()), self.maximum()))

    # The inner line edit's text margins, both sides.
    _TEXT_PAD = 4

    def sizeHint(self) -> QSize:
        """As wide as the widest value the range allows, every digit at the font's widest digit."""
        fm = self.fontMetrics()
        digit = max("0123456789", key=fm.horizontalAdvance)
        texts = (self.prefix() + self.textFromValue(v) + self.suffix() for v in (self.minimum(), self.maximum()))
        width = max(fm.horizontalAdvance("".join(digit if c.isdigit() else c for c in t)) for t in texts)
        return QSize(width + self._TEXT_PAD, super().sizeHint().height())

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()


class BaseSlider(QWidget):
    """
    Base class for sliders with value synchronization, debouncing, and reset functionality.
    """

    valueChanged = pyqtSignal(float)
    valueCommitted = pyqtSignal(float)
    # Handle grab/release, independent of whether the value actually changed.
    dragStarted = pyqtSignal()
    dragEnded = pyqtSignal()

    def setToolTip(self, text: str) -> None:
        super().setToolTip(wrap_tooltip(text, _RESET_HINT))

    def __init__(
        self,
        min_val: float,
        max_val: float,
        default_val: float,
        precision: int = 100,
        has_neutral: bool = False,
        inverted: bool = False,
        parent=None,
    ):
        super().__init__(parent)
        if precision <= 0:
            raise ValueError(f"precision is the value-to-track scale and must be positive, not {precision}")
        self._min = min_val
        self._max = max_val
        self._default = default_val
        self._precision = precision
        self._last_committed_value = default_val

        # sorted() keeps a decreasing value->int mapping (e.g. Kelvin->mired) legal.
        lo, hi = sorted((self._to_int(min_val), self._to_int(max_val)))
        default_pos = (self._to_int(default_val) - lo) / (hi - lo) if hi > lo else None
        if inverted and default_pos is not None:
            default_pos = 1.0 - default_pos
        self.slider = _NoScrollSlider(Qt.Orientation.Horizontal, default_pos=default_pos)
        if inverted:
            self.slider.setInvertedAppearance(True)
            self.slider.setInvertedControls(True)
        if has_neutral:
            self.slider.setObjectName("neutral_slider")
        self.slider.setRange(lo, hi)
        self.slider.setValue(self._to_int(default_val))
        self.slider._default_slider_value = self._to_int(default_val)

        self.spin = _NoScrollSpinBox()
        self.spin.setRange(min_val, max_val)
        self.spin.setValue(default_val)

        # Trailing debounce, capped by max_wait. See _schedule_emit.
        self.timer = QTimer()
        self.timer.setSingleShot(True)
        self.timer.setInterval(_EMIT_INTERVAL_MS)
        self.max_wait = QTimer()
        self.max_wait.setSingleShot(True)
        self.max_wait.setInterval(_MAX_WAIT_MS)
        # The value max_wait emitted in this gesture, so the trailing frame does not render it again.
        self._wait_emitted: Optional[float] = None

        self._connect_base_signals()

        self.slider.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.spin.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.slider.installEventFilter(self)
        self.spin.installEventFilter(self)
        self._tab_focus = False

    def _connect_base_signals(self) -> None:
        self.slider.valueChanged.connect(self._on_slider_changed)
        self.spin.valueChanged.connect(self._on_spin_changed)
        self.timer.timeout.connect(self._on_trailing)
        self.max_wait.timeout.connect(self._on_max_wait)
        self.slider.sliderReleased.connect(self._on_committed)
        self.spin.editingFinished.connect(self._on_committed)
        self.slider.sliderPressed.connect(self.dragStarted.emit)
        self.slider.sliderReleased.connect(self.dragEnded.emit)

    def _on_committed(self) -> None:
        # The commit below renders this value; a trailing frame would repeat it.
        pending = self.timer.isActive()
        self.timer.stop()
        self.max_wait.stop()
        current_val = self.spin.value()
        shown = self._wait_emitted
        self._wait_emitted = None
        if current_val != self._last_committed_value:
            self._last_committed_value = current_val
            self.valueCommitted.emit(current_val)
        elif pending and current_val != shown:
            # Dragged away and back: no commit fires, so that trailing frame is the only thing that
            # would put the preview back on the committed value.
            self._emit_value()

    def _to_int(self, value: float) -> int:
        """Value -> slider int; subclasses override the pair for nonlinear
        travel. Must stay stateless: called during __init__.

        round(), not int(): truncation drops the handle a step on the
        commit->sync round-trip (e.g. 0.29*100 == 28.9999) — a visible jump-back."""
        return round(value * self._precision)

    def _from_int(self, i: int) -> float:
        return i / self._precision

    def _on_slider_changed(self, value: int) -> None:
        f_val = self._from_int(value)
        self.spin.blockSignals(True)
        self.spin.setValue(f_val)
        self.spin.blockSignals(False)
        self._schedule_emit()

    def _on_spin_changed(self, value: float) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(self._to_int(value))
        self.slider.blockSignals(False)
        self._schedule_emit()

    def _schedule_emit(self) -> None:
        """Trailing debounce, with at most one frame per `_MAX_WAIT_MS` while the drag moves.
        A move after a quiet period fires on the next event-loop tick. The drag renders at once,
        and the move event itself does no render work."""
        if not self.max_wait.isActive():
            first_step = not self.timer.isActive() and self._wait_emitted is None
            self.max_wait.start(0 if first_step else _MAX_WAIT_MS)
        self.timer.start(_EMIT_INTERVAL_MS)

    def _on_max_wait(self) -> None:
        if self.timer.isActive():
            self._wait_emitted = self.spin.value()
            self._emit_value()

    def _on_trailing(self) -> None:
        self.max_wait.stop()
        shown = self._wait_emitted
        self._wait_emitted = None
        if self.spin.value() != shown:
            self._emit_value()

    def _emit_value(self) -> None:
        self.valueChanged.emit(self.spin.value())

    def setValue(self, value: float, _rebase_commit: bool = True) -> None:
        """_rebase_commit=True is the external-sync path (a sidebar reflecting a newly
        loaded config onto this reused widget) and rebases the commit baseline — or a
        later drag landing on a value some *other* image last committed here would
        silently no-op in _on_committed. Internal gesture steps (adjust_by, dbl-click
        reset, label-scrub) pass False so their own trailing _on_committed() still sees
        the pre-gesture baseline and fires correctly. A sync to the value already shown
        rebases nothing: it can land in a pause of a scrub or of a mirror's drag, where this
        slider is not down."""
        if self.slider.isSliderDown() or self.spin.hasFocus():
            return
        shown = self.spin.value()
        self.slider.blockSignals(True)
        self.spin.blockSignals(True)
        self.slider.setValue(self._to_int(value))
        self.spin.setValue(value)
        self.slider.blockSignals(False)
        self.spin.blockSignals(False)
        if _rebase_commit and self.spin.value() != shown:
            self._last_committed_value = value

    def value(self) -> float:
        return self.spin.value()

    def set_range(self, min_val: float, max_val: float) -> None:
        """New limits, set without emitting; the reset value moves inside them."""
        self._min, self._max = min_val, max_val
        self._default = min(max(self._default, min_val), max_val)
        self.slider._default_slider_value = self._to_int(self._default)
        self.slider.blockSignals(True)
        self.spin.blockSignals(True)
        self.slider.setRange(*sorted((self._to_int(min_val), self._to_int(max_val))))
        self.spin.setRange(min_val, max_val)
        self.slider.blockSignals(False)
        self.spin.blockSignals(False)

    def default_value(self) -> float:
        return self._default

    def set_default(self, value: float) -> None:
        """Move the reset value and its tick. Snapped to the displayed decimals, so a value
        shown at the default reads as unedited."""
        lo, hi = sorted((self._to_int(self._min), self._to_int(self._max)))
        tick = min(max(self._to_int(round(float(value), self.spin.decimals())), lo), hi)
        self._default = self._from_int(tick)
        pos = (tick - lo) / (hi - lo) if hi > lo else None
        if pos is not None and self.slider.invertedAppearance():
            pos = 1.0 - pos
        self.slider._default_pos = pos
        self.slider._default_slider_value = tick
        self.slider.update()

    def is_default(self, value: float) -> bool:
        decimals = self.spin.decimals()
        return round(float(value), decimals) == round(self._default, decimals)

    def adjust_by(self, delta: float) -> None:
        new_value = max(self._min, min(self._max, self.value() + delta))
        self.setValue(new_value, _rebase_commit=False)
        self._emit_value()
        self._on_committed()

    def mirror_value(self, value: float, commit: bool) -> None:
        """Drive this slider from a mirror copy of it (see clone_slider), so the mirror's
        gesture runs the original's own binding chain instead of writing config itself.

        _rebase_commit=False for the same reason as adjust_by: it leaves the commit baseline
        pre-gesture, or the trailing _on_committed() would see no change and never fire."""
        self.setValue(value, _rebase_commit=False)
        self._emit_value()
        if commit:
            self._on_committed()

    def mouseDoubleClickEvent(self, event) -> None:
        """Resets to default value."""
        self.setValue(self._default, _rebase_commit=False)
        self._emit_value()
        self._on_committed()

    def _torn_down(self) -> bool:
        """The garbage collector clears a slider's attributes before Qt destroys its children,
        and the children still send events to this filter in between."""
        return "spin" not in self.__dict__

    def eventFilter(self, obj, event) -> bool:
        if self._torn_down():
            return False
        if event.type() == QEvent.Type.MouseButtonDblClick:
            self.mouseDoubleClickEvent(event)
            return True
        # The collector clears the attributes before Qt hides the children of a window it frees.
        if obj is getattr(self, "slider", None) and event.type() in (QEvent.Type.FocusIn, QEvent.Type.FocusOut):
            # A window regaining focus keeps the edge it had.
            if event.type() == QEvent.Type.FocusIn and event.reason() != Qt.FocusReason.ActiveWindowFocusReason:
                self._tab_focus = event.reason() in (Qt.FocusReason.TabFocusReason, Qt.FocusReason.BacktabFocusReason)
            self.update()
        return super().eventFilter(obj, event)

    def paintEvent(self, event) -> None:
        # Keyboard focus on the track: the neutral edge a focused button takes, round the whole row.
        # Tab focus only, so a click or a drag leaves no edge behind.
        if not (self.slider.hasFocus() and self._tab_focus):
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor(THEME.border_focus), 1))
        p.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), THEME.radius_md, THEME.radius_md)


class CompactSlider(BaseSlider):
    """One row: label, track, value; click the value to type one. A drag on the label scrubs the
    value."""

    def __init__(
        self,
        label: str,
        min_val: float,
        max_val: float,
        default_val: float,
        step: float = 0.01,
        precision: int = 100,
        color: str = None,
        has_neutral: bool = False,
        unit: str = "",
        inverted: bool = False,
        value: float | None = None,
        parent=None,
    ):
        """*default_val* is the reset value; *value*, when given, is the starting value."""
        super().__init__(min_val, max_val, default_val, precision=precision, has_neutral=has_neutral, inverted=inverted, parent=parent)

        self._label_color = color if color else THEME.text_secondary
        self._applied_label_color: Optional[str] = None
        self._applied_edited_dot: Optional[bool] = None

        layout = QHBoxLayout(self)
        layout.setContentsMargins(THEME.space_xs, 0, THEME.space_xs, 0)
        layout.setSpacing(THEME.space_md)

        self.label = QLabel(tr(label))
        self.label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.setToolTip(label)

        # Keeps its slot while hidden, so the track does not shift.
        self._edited_dot = EditedDot()
        dot_policy = self._edited_dot.sizePolicy()
        dot_policy.setRetainSizeWhenHidden(True)
        self._edited_dot.setSizePolicy(dot_policy)
        self._update_edited_state()

        self.spin.setSingleStep(step)
        # The slider's own arrow-key step lives in its internal precision-scaled int
        # space; without the scaling, a fractional step (most of them) never reaches
        # it and every slider falls back to Qt's raw 1-unit default (1/precision).
        self.slider.setSingleStep(max(1, round(step * precision)))
        if step >= 1.0:
            self.spin.setDecimals(0)
            self.slider.setTickInterval(int(step))

        if unit:
            self.spin.setSuffix(unit)

        self.spin.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        self.spin.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.spin.setStyleSheet(slider_value_qss())
        self._advisory = ""

        # Label-scrub: drag the label horizontally to change value
        self.label.setCursor(Qt.CursorShape.SizeHorCursor)
        self.label.installEventFilter(self)
        self._scrub_active = False
        self._scrubbing = False
        self._scrub_start_x = 0.0
        self._scrub_start_val = 0.0
        self._band_drag = False

        label_cell = QHBoxLayout()
        label_cell.setSpacing(THEME.space_xs)
        label_cell.addWidget(self.label)
        label_cell.addWidget(self._edited_dot)
        layout.addLayout(label_cell)
        layout.addWidget(self.slider, 1)
        value_cell = QHBoxLayout()
        value_cell.setSpacing(THEME.space_xs)
        value_cell.addWidget(self.spin)
        value_cell.addWidget(self._make_step_arrows())
        layout.addLayout(value_cell)
        if value is not None:
            self.setValue(value)

    def _make_step_arrows(self) -> QWidget:
        """Up and down chevrons after the value, shown while the pointer is on the row. A step
        lands on press and repeats while held; the release commits it, as a drag's does."""
        self._step_arrows = QWidget()
        column = QVBoxLayout(self._step_arrows)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        for direction, tip in (
            (1, tr("Increase by one step, or by ten with Shift held")),
            (-1, tr("Decrease by one step, or by ten with Shift held")),
        ):
            btn = step_arrow(direction > 0, tip)
            # A held button repeats released/clicked/pressed while still down; only the real release is up.
            btn.pressed.connect(lambda d=direction: self.step(d))
            btn.released.connect(lambda b=btn: None if b.isDown() else self._on_step_released())
            column.addWidget(btn)
        policy = self._step_arrows.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self._step_arrows.setSizePolicy(policy)
        self._step_arrows.setVisible(False)
        return self._step_arrows

    def _on_step_released(self) -> None:
        self._on_committed()
        if not self.underMouse():
            self._step_arrows.setVisible(False)

    def step(self, direction: int) -> None:
        """Move one step up (1) or down (-1), ten with Shift held, without committing."""
        if self.spin.hasFocus():
            self.spin.clearFocus()  # setValue skips a focused field; its typed value commits first
        count = 10 if QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier else 1
        # A step finer than the shown decimals would round back onto the same value.
        step = max(self.spin.singleStep(), 10.0 ** -self.spin.decimals())
        target = self.value() + direction * count * step
        self.setValue(round(min(self._max, max(self._min, target)), self.spin.decimals()), _rebase_commit=False)
        self._schedule_emit()

    def enterEvent(self, event) -> None:
        self._step_arrows.setVisible(self.isEnabled())
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        # A held arrow keeps repeating; hidden, it would lose its release.
        if not any(b.isDown() for b in self._step_arrows.findChildren(QPushButton)):
            self._step_arrows.setVisible(False)
        super().leaveEvent(event)

    def setToolTip(self, text: str) -> None:
        """Mirror onto the label: a child with its own tooltip shadows the parent's, and
        without one here the label would show nothing on hover. toolTip() is the already
        wrapped string, so the reset footer is never appended twice."""
        super().setToolTip(text)
        self.label.setToolTip(self.toolTip())

    def set_advisory(self, text: str) -> None:
        """Paint the value amber and show text when the pointer is on it; "" clears both."""
        if text == self._advisory:
            return
        self._advisory = text
        self.spin.setStyleSheet(slider_value_qss(THEME.warn_amber if text else THEME.text_primary))
        # Empty, the value shows the row's tooltip.
        self.spin.setToolTip(wrap_tooltip(text) if text else "")

    def natural_column_widths(self) -> tuple[int, int]:
        self.label.ensurePolished()
        self.spin.ensurePolished()
        return self.label.sizeHint().width(), self.spin.sizeHint().width()

    def set_column_widths(self, label_width: int, value_width: int) -> None:
        """Minimums, so a label that grows at runtime (a channel suffix) widens its row, not clips."""
        self.label.setMinimumWidth(label_width)
        self.spin.setMinimumWidth(value_width)

    # Extra clickable px above and below the thin slider, so a near-miss on the handle still
    # grabs it. The slider widget's own rect is only as tall as the handle, so these clicks
    # land on the container's padding and are forwarded as a real grab-drag, with no layout
    # or height change to the visible row.
    _GRAB_PAD = 8

    def _band_hit(self, pos) -> bool:
        if not self.isEnabled():
            return False
        r = self.slider.geometry()
        return r.left() <= pos.x() <= r.right() and (r.top() - self._GRAB_PAD) <= pos.y() <= (r.bottom() + self._GRAB_PAD)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._band_hit(event.position()):
            mods = event.modifiers()
            if mods & Qt.KeyboardModifier.ControlModifier and self.slider._default_slider_value is not None:
                self.slider.setValue(self.slider._default_slider_value)
                self.slider.sliderReleased.emit()
            else:
                self._band_drag = True
                self.slider.setSliderDown(True)  # emits sliderPressed -> dragStarted
                self.slider.setValue(self.slider._value_from_x(event.position().x() - self.slider.x()))
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._band_drag:
            self.slider.setValue(self.slider._value_from_x(event.position().x() - self.slider.x()))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._band_drag:
            self._band_drag = False
            self.slider.setSliderDown(False)  # emits sliderReleased -> commit + dragEnded
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _on_slider_changed(self, value: int) -> None:
        super()._on_slider_changed(value)
        self._update_edited_state()

    def setValue(self, value: float, _rebase_commit: bool = True) -> None:
        super().setValue(value, _rebase_commit=_rebase_commit)
        self._update_edited_state()

    def set_default(self, value: float) -> None:
        super().set_default(value)
        self._update_edited_state()

    def setEnabled(self, enabled: bool) -> None:
        super().setEnabled(enabled)
        self._update_edited_state()

    def _update_edited_state(self) -> None:
        target_color = self._label_color if self.isEnabled() else THEME.text_muted
        dot_visible = self.isEnabled() and abs(self.spin.value() - self._default) > 1e-6
        if target_color != self._applied_label_color:
            self._applied_label_color = target_color
            self.label.setStyleSheet(slider_label_qss(target_color))
        if dot_visible != self._applied_edited_dot:
            self._applied_edited_dot = dot_visible
            self._edited_dot.setVisible(dot_visible)

    def eventFilter(self, obj, event) -> bool:
        if self._torn_down():
            return False
        if obj is getattr(self, "label", None):  # absent while the collector frees the window
            et = event.type()
            if et == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                if not self.isEnabled():
                    return True
                self._scrub_active = True
                self._scrubbing = False
                self._scrub_start_x = event.position().x()
                self._scrub_start_val = self.spin.value()
                return True
            if et == QEvent.Type.MouseMove and self._scrub_active and self.isEnabled():
                dx = event.position().x() - self._scrub_start_x
                # Within the drag distance it is still a click, so a shaky click never nudges the value.
                if not self._scrubbing and abs(dx) < QApplication.startDragDistance():
                    return True
                self._scrubbing = True
                span = self._max - self._min
                sensitivity = span / 400.0
                mods = event.modifiers()
                if mods & Qt.KeyboardModifier.ShiftModifier:
                    sensitivity *= 0.1
                elif mods & Qt.KeyboardModifier.ControlModifier:
                    sensitivity *= 10.0
                new_val = max(self._min, min(self._max, self._scrub_start_val + dx * sensitivity))
                self.setValue(new_val, _rebase_commit=False)
                # throttle like groove drags; a direct emit renders per mouse-move
                self._schedule_emit()
                return True
            if et == QEvent.Type.MouseButtonRelease and self._scrub_active:
                self._scrub_active = False
                if self._scrubbing:
                    self._on_committed()
                    self.dragEnded.emit()
                return True
        return super().eventFilter(obj, event)


class PowerWarpSlider(CompactSlider):
    """
    CompactSlider variant with travel concentrated around `center` via a
    power-law warp: physical drag near center moves the value slowly (fine
    control), drag near the min/max extremes moves it quickly (coarse). Value
    and slider-int conversion stay exact inverses of each other so committed
    values still round-trip precisely; only the *spacing* is nonlinear.
    """

    def __init__(self, label: str, min_val: float, max_val: float, default_val: float, center: float, gamma: float = 2.2, **kwargs):
        self._warp_center = center
        self._warp_gamma = gamma
        self._warp_half_lo = center - min_val
        self._warp_half_hi = max_val - center
        super().__init__(label, min_val, max_val, default_val, **kwargs)

    def _to_int(self, value: float) -> int:
        if value >= self._warp_center:
            half = self._warp_half_hi
            frac = 0.0 if half <= 0 else (value - self._warp_center) / half
            sign = 1.0
        else:
            half = self._warp_half_lo
            frac = 0.0 if half <= 0 else (self._warp_center - value) / half
            sign = -1.0
        s = sign * max(0.0, frac) ** (1.0 / self._warp_gamma)
        return round(s * self._precision)

    def _from_int(self, i: int) -> float:
        s = i / self._precision
        frac = abs(s) ** self._warp_gamma
        half = self._warp_half_hi if s >= 0 else self._warp_half_lo
        return self._warp_center + math.copysign(frac * half, s)


class LogSlider(CompactSlider):
    """
    CompactSlider variant with logarithmic travel from `log_floor` to the maximum, and the
    minimum as the one step below the floor (0 = off). Equal drags move the value by equal
    ratios, so 0.15 is as easy to set as 2.5.
    """

    _LOG_STEPS = 1000

    def __init__(self, label: str, min_val: float, max_val: float, default_val: float, *, log_floor: float, **kwargs):
        self._log_floor = log_floor
        self._log_span = math.log(max_val / log_floor)
        super().__init__(label, min_val, max_val, default_val, **kwargs)

    def _to_int(self, value: float) -> int:
        if value < self._log_floor:
            return 0
        return 1 + round(math.log(value / self._log_floor) / self._log_span * (self._LOG_STEPS - 1))

    def _from_int(self, i: int) -> float:
        if i <= 0:
            return self._min
        return self._log_floor * math.exp((i - 1) / (self._LOG_STEPS - 1) * self._log_span)

    def step(self, direction: int) -> None:
        """A step into the gap between off and the floor lands on the floor going up, off going down."""
        super().step(direction)
        if 0.0 < self.value() < self._log_floor:
            self.setValue(self._log_floor if direction > 0 else self._min, _rebase_commit=False)

    def _on_spin_changed(self, value: float) -> None:
        if 0.0 < value < self._log_floor:  # typed under the floor: the floor, since off is 0 alone
            value = self._log_floor
            self.spin.blockSignals(True)
            self.spin.setValue(value)
            self.spin.blockSignals(False)
        super()._on_spin_changed(value)


class HueSlider(CompactSlider):
    """
    CompactSlider variant for 0–360° hue selection.
    The label color and slider handle track the current hue.
    """

    def __init__(self, label: str, default_val: float = 0.0, value: float | None = None, parent=None):
        self._applied_handle_color: Optional[str] = None
        super().__init__(label, 0.0, 360.0, default_val, step=1.0, precision=1, unit="°", value=value, parent=parent)
        self._apply_hue(self.value())

    def _apply_hue(self, hue_deg: float) -> None:
        """Tint the slider handle to the current hue."""
        if self.isEnabled():
            h = int(hue_deg) % 360
            color = QColor.fromHsv(h, 200, 210).name()
        else:
            color = THEME.text_muted
        self._update_edited_state()
        if color != self._applied_handle_color:
            self._applied_handle_color = color
            self.slider.setStyleSheet(slider_handle_qss(color))

    def _on_slider_changed(self, value: int) -> None:
        super()._on_slider_changed(value)
        self._apply_hue(value / self._precision)

    def setValue(self, value: float, _rebase_commit: bool = True) -> None:
        super().setValue(value, _rebase_commit=_rebase_commit)
        self._apply_hue(value)

    def setEnabled(self, enabled: bool) -> None:
        super().setEnabled(enabled)
        self._apply_hue(self.value())


def _kelvin_handle_color(kelvin: float) -> QColor:
    """Blackbody color (Tanner Helland approximation), softened to the same
    saturation/brightness as the HueSlider handles."""
    t = kelvin / 100.0
    r = 255.0 if t <= 66 else 329.698727446 * (t - 60) ** -0.1332047592
    g = 99.4708025861 * math.log(t) - 161.1195681661 if t <= 66 else 288.1221695283 * (t - 60) ** -0.0755148492
    b = 255.0 if t >= 66 else 138.5177312231 * math.log(t - 10.0) - 305.0447927307
    c = QColor(*(int(min(255.0, max(0.0, v))) for v in (r, g, b)))
    if c.hue() < 0:
        return QColor(210, 210, 210)
    return QColor.fromHsv(c.hue(), min(c.saturation(), 200), 210)


class KelvinSlider(CompactSlider):
    """
    Kelvin readout with mired-linear travel: slider ints are mired*10, so warm
    (low K) sits on the right and equal drag distance = equal perceived shift.
    The handle tints to the blackbody color of the current temperature.
    """

    def __init__(self, label: str, parent=None):
        self._applied_handle_color: Optional[str] = None
        super().__init__(label, 3000.0, 12000.0, 5500.0, step=50.0, precision=1, unit="K", parent=parent)
        self._apply_temp(5500.0)

    def _to_int(self, value: float) -> int:
        return round(1e7 / max(value, 1.0))

    def _from_int(self, i: int) -> float:
        # Snap to 10K so the 5500 default round-trips exactly (edited-state check).
        return round(1e6 / (i / 10.0) / 10.0) * 10.0

    def _apply_temp(self, kelvin: float) -> None:
        color = _kelvin_handle_color(kelvin).name() if self.isEnabled() else THEME.text_muted
        if color != self._applied_handle_color:
            self._applied_handle_color = color
            self.slider.setStyleSheet(slider_handle_qss(color))

    def _on_slider_changed(self, value: int) -> None:
        super()._on_slider_changed(value)
        self._apply_temp(self._from_int(value))

    def setValue(self, value: float, _rebase_commit: bool = True) -> None:
        super().setValue(value, _rebase_commit=_rebase_commit)
        self._apply_temp(self.value())

    def setEnabled(self, enabled: bool) -> None:
        super().setEnabled(enabled)
        self._apply_temp(self.value())


def clone_slider(src: CompactSlider) -> CompactSlider:
    """A second widget onto the same control, for the Favourites panel: a QWidget has one
    parent, so a favourite mirrors its slider rather than re-parenting it out of its section.

    Exact-type dispatch, and unhandled classes raise: a PowerWarpSlider rebuilt as a plain
    CompactSlider would keep its range but silently lose its nonlinear travel."""
    label = src.label.text()
    cls = type(src)
    if cls is HueSlider:
        return HueSlider(label, src._default)
    if cls is KelvinSlider:
        return KelvinSlider(label)
    if cls in (CompactSlider, LogSlider):
        extra = {"log_floor": src._log_floor} if cls is LogSlider else {}
        clone = cls(
            label,
            src._min,
            src._max,
            src._default,
            step=src.spin.singleStep(),
            precision=src._precision,
            color=src._label_color,
            has_neutral=src.slider.objectName() == "neutral_slider",
            unit=src.spin.suffix(),
            inverted=src.slider.invertedAppearance(),
            **extra,
        )
        # Decimals are not a constructor argument, so a fine slider would drop back to 2.
        clone.spin.setDecimals(src.spin.decimals())
        return clone
    raise TypeError(tr("clone_slider: unhandled slider class {value}", value=cls.__name__))


class SliderGroup(QWidget):
    """Related controls or rows stacked tight, tied by a rail in the left gutter."""

    RAIL_WIDTH = 2
    INDENT = THEME.space_lg

    def __init__(self, *items: QWidget | QLayout, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(self.INDENT, 0, 0, 0)
        layout.setSpacing(THEME.space_xs)
        for item in items:
            if isinstance(item, QLayout):
                layout.addLayout(item)
            else:
                layout.addWidget(item)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(THEME.border_color))
        painter.drawRoundedRect(QRectF(0, 0, self.RAIL_WIDTH, self.height()), 1, 1)


def _group_indent(widget: QWidget) -> int:
    indent = widget.property("fold_gutter") or 0
    parent = widget.parentWidget()
    while parent is not None:
        if isinstance(parent, SliderGroup):
            indent += SliderGroup.INDENT
        parent = parent.parentWidget()
    return indent


def _row_layout(widget: QWidget) -> QHBoxLayout | None:
    """The horizontal layout that opens with widget, if any."""
    parent = widget.parentWidget()
    # QWidget.layout, not parent.layout: BaseSidebar shadows it with an attribute.
    root = QWidget.layout(parent) if parent is not None else None
    pending = [root] if root is not None else []
    while pending:
        layout = pending.pop()
        if layout.indexOf(widget) >= 0:
            # A fold's chevron may open the row, ahead of the widget.
            opens = layout.indexOf(widget) == (1 if widget.property("fold_gutter") else 0)
            return layout if isinstance(layout, QHBoxLayout) and opens else None
        for k in range(layout.count()):
            item = layout.itemAt(k)
            child = item.layout() if item is not None else None
            if child is not None:
                pending.append(child)
    return None


def align_slider_columns(root: QWidget) -> None:
    """Give every CompactSlider under root the widest label and value among them, and every field
    label the label column. A grouped row's label is shorter by the group's indent."""
    sliders = root.findChildren(CompactSlider)
    if not sliders:
        return
    fields = [(f, row) for f in root.findChildren(FieldLabel) if (row := _row_layout(f)) is not None]
    for field, _ in fields:
        field.ensurePolished()
    widths = [slider.natural_column_widths() for slider in sliders]
    label_width = max(
        [w[0] + _group_indent(s) for w, s in zip(widths, sliders)]
        + [f.sizeHint().width() - f.contentsMargins().right() + _group_indent(f) for f, _ in fields]
    )
    value_width = max(w[1] for w in widths)
    for slider in sliders:
        slider.set_column_widths(label_width - _group_indent(slider), value_width)
    # A field row spans the slider's label cell (edited dot and track gap included) and track; the value column stays clear.
    slider_row = QWidget.layout(sliders[0])
    margins = slider_row.contentsMargins()
    trail = THEME.space_xs + sliders[0]._edited_dot.width() + slider_row.spacing()
    for field, row in fields:
        pad = max(trail - max(row.spacing(), 0), 0)
        field.setContentsMargins(0, 0, pad, 0)
        field.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        field.setFixedWidth(margins.left() + label_width - _group_indent(field) + pad)
        # A spacer, not a margin: it gives way in a narrow panel, so the row compacts instead of clipping.
        spacer = getattr(field, "value_spacer", None)
        if spacer is None:
            spacer = field.value_spacer = QSpacerItem(0, 0)
            row.addSpacerItem(spacer)
        reserve = slider_row.spacing() + value_width + THEME.space_xs + STEP_ARROW_WIDTH + margins.right()
        # A trailing widget marked value_column sits in the value column instead of narrowing the field.
        for k in range(row.count()):
            item = row.itemAt(k)
            if item.widget() is not None and item.widget().property("value_column"):
                # The item's hint, not the widget's: it honors a fixed size.
                reserve -= item.sizeHint().width() + row.spacing()
        spacer.changeSize(max(reserve, 0), 0, QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        row.invalidate()
