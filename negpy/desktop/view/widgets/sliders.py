import math
import re
import weakref
from time import perf_counter
from typing import ClassVar, NamedTuple, Optional

from PyQt6 import sip
from PyQt6.QtWidgets import (
    QApplication,
    QWidget,
    QHBoxLayout,
    QSlider,
    QLabel,
    QDoubleSpinBox,
    QLayout,
    QSizePolicy,
    QSpacerItem,
    QVBoxLayout,
)
from PyQt6.QtGui import QPainter, QPainterPath, QColor, QPen, QValidator
from PyQt6.QtCore import Qt, pyqtSignal, QTimer, QPoint, QPointF, QRect, QRectF, QEvent, QLocale, QSize
from negpy.desktop.view.styles.theme import THEME
from negpy.features.exposure.shown_units import ShownScale
from negpy.kernel.system.i18n import tr
from negpy.desktop.view.styles.templates import (
    BarInks,
    FieldLabel,
    ink_on,
    slider_label_qss,
    slider_value_qss,
    wrap_tooltip,
)


# text_muted is too dim to read on the tooltip background.
_RESET_HINT = f'<div style="color:{THEME.text_secondary};">{tr("Double-click the handle to reset")}</div>'

# Quiet period after the last slider step before a render is asked for.
_EMIT_INTERVAL_MS = 16
# Longest a moving drag waits for a render: without it a steady drag renders only when it pauses.
_MAX_WAIT_MS = 16
# A held step repeats like a held button.
_REPEAT_DELAY_MS = 300
_REPEAT_INTERVAL_MS = 100
# The angle of one wheel notch, in Qt's eighths of a degree.
_NOTCH_ANGLE = 120


class Tint(NamedTuple):
    """What a handle turns to at the left and right ends of its line; it is gray at the default."""

    left: str
    right: str


CYAN_TINT = Tint(THEME.channel_red, THEME.filter_cyan)
MAGENTA_TINT = Tint(THEME.channel_green, THEME.filter_magenta)
YELLOW_TINT = Tint(THEME.channel_blue, THEME.filter_yellow)
_TEMP_TINT = Tint(THEME.temp_cool, THEME.temp_warm)
# Under 1, so a small move off the default already shows its color.
_TINT_GAMMA = 0.6


def _mix(a: str, b: str, t: float) -> QColor:
    ca, cb = QColor(a), QColor(b)
    return QColor(*(round(x + (y - x) * t) for x, y in zip(ca.getRgb()[:3], cb.getRgb()[:3])))


class PillSlider(QSlider):
    """A thin line with a round handle; a press beside the handle steps the value to that side. The
    signs at the ends show where the number rises. The line is brighter from the default to the
    handle, and the handle is dim at the default, so a changed slider stands out."""

    # The value direction (1 or -1) of a press beside the handle, again for each repeat while it is held.
    stepPressed = pyqtSignal(int)
    stepReleased = pyqtSignal()

    HEIGHT = 20
    END_WIDTH = 20
    # A press this wide round the handle grabs it; the handle is drawn smaller.
    _HANDLE = HEIGHT - 2
    _KNOB = 14
    _SIGN = 7
    _LINE = 4
    # Counts the presses of a sign, on all sliders.
    _presses: ClassVar[int] = 0

    def __init__(self, default: int = 0, right_raises: bool = True):
        super().__init__(Qt.Orientation.Horizontal)
        self.right_raises = right_raises
        # The end that shows the +, for a row whose lower value is the larger thing to the user.
        self.plus_right = right_raises
        self.default = default
        self.handle_color: Optional[str] = None
        self.tint: Optional[Tint] = None
        self.inks: Optional[BarInks] = None
        # A row that rounds its value for display says itself whether it is changed.
        self.moved: Optional[bool] = None
        # The page for small scroll events, where a row has raised the page step for a whole notch.
        self.scroll_page: Optional[int] = None
        self._press_x = 0.0
        self._press_value = 0
        self._press_side = 0
        self._grab_offset = 0.0
        self._held_side = 0
        self._press_number = 0
        self._hover_side = 0
        self._repeat = QTimer(self)
        self._repeat.timeout.connect(self._on_repeat)
        self.setMouseTracking(True)

    def sizeHint(self) -> QSize:
        return QSize(super().sizeHint().width() + 2 * self.END_WIDTH, self.HEIGHT)

    def minimumSizeHint(self) -> QSize:
        return QSize(2 * (self.END_WIDTH + self.HEIGHT), self.HEIGHT)

    def set_handle_color(self, color: str) -> None:
        if color != self.handle_color:
            self.handle_color = color
            self.update()

    def set_moved(self, moved: bool) -> None:
        if moved != self.moved:
            self.moved = moved
            self.update()

    def is_moved(self) -> bool:
        return self.sliderPosition() != self.default if self.moved is None else self.moved

    def wheelEvent(self, event) -> None:
        if not self.hasFocus():
            event.ignore()
            return
        # Qt moves at most one page per event. A run of small events would race on a raised page, so
        # part of a notch gets that part of it, and a trackpad (it reports a phase) the page it had.
        page, angle = self.pageStep(), event.angleDelta()
        turn = abs(angle.y() or angle.x()) / _NOTCH_ANGLE if event.phase() == Qt.ScrollPhase.NoScrollPhase else 0.0
        self.setPageStep(min(page, max(self.scroll_page or page, math.ceil(page * turn))))
        super().wheelEvent(event)
        self.setPageStep(page)

    def end_at(self, x: float) -> int:
        """-1 on the left sign, 1 on the right one, 0 between them."""
        if x < self.END_WIDTH:
            return -1
        return 1 if x >= self.width() - self.END_WIDTH else 0

    def side_at(self, x: float) -> int:
        """-1 left of the handle, 1 right of it, 0 on it."""
        if end := self.end_at(x):
            return end  # the grab area of a handle at its end reaches over the sign, where clicks step
        dx = x - self._handle_x()
        if abs(dx) <= self._HANDLE / 2:
            return 0
        return 1 if dx > 0 else -1

    def resets_at(self, x: float) -> bool:
        """Whether a double-click at x resets. After a step the handle can arrive under a pointer that
        still clicks to step, so the first click must be on the handle too."""
        return not self._press_side and not self.side_at(x)

    def _usable(self) -> int:
        return max(1, self.width() - 2 * self.END_WIDTH - self._KNOB)

    def _x_from_pos(self, pos: float) -> float:
        return self.END_WIDTH + self._KNOB / 2 + pos * self._usable()

    def _pos_of(self, value: int) -> float:
        """Where value sits on the line: 0 at the left, 1 at the right."""
        span = self.maximum() - self.minimum()
        pos = (value - self.minimum()) / span if span else 0.0
        return 1.0 - pos if self.invertedAppearance() else pos

    def _handle_x(self) -> float:
        return self._x_from_pos(self._pos_of(self.sliderPosition()))

    def handle_fill(self) -> QColor:
        inks = self.inks
        if not self.isEnabled():
            return QColor(inks.off if inks else THEME.border_indicator)
        if self.handle_color:
            return QColor(self.handle_color)
        lit = self.isSliderDown() or (self.underMouse() and not self._hover_side)
        gray = THEME.text_primary if lit else THEME.text_secondary if self.is_moved() or self.underMouse() else THEME.text_unit
        if inks:
            gray = inks.ink if lit or self.is_moved() or self.underMouse() else inks.dim
        pos, default = self._pos_of(self.sliderPosition()), self._pos_of(self.default)
        if self.tint is None or pos == default:
            return QColor(gray)
        if pos < default:
            return _mix(gray, self.tint.left, ((default - pos) / default) ** _TINT_GAMMA)
        return _mix(gray, self.tint.right, ((pos - default) / (1.0 - default)) ** _TINT_GAMMA)

    def _value_from_x(self, x: float) -> int:
        pos = max(0.0, min(1.0, (x - self._x_from_pos(0.0)) / self._usable()))
        if self.invertedAppearance():
            pos = 1.0 - pos
        return self.minimum() + round(pos * (self.maximum() - self.minimum()))

    def press_at(self, x: float, mods: Qt.KeyboardModifier) -> None:
        self._press_x = x
        self._press_value = self.value()
        self._press_side = self.side_at(x)
        if mods & Qt.KeyboardModifier.ControlModifier:
            self.setValue(self.default)
            self.sliderReleased.emit()
        elif self._press_side:
            self._held_side = self._press_side
            PillSlider._presses += 1
            self._press_number = PillSlider._presses
            self._repeat.start(_REPEAT_DELAY_MS)
            self.update()
            self._step()
        else:
            self._grab_offset = self._handle_x() - x
            self.setSliderDown(True)

    def drag_to(self, x: float, mods: Qt.KeyboardModifier) -> None:
        if self._held_side and abs(x - self._press_x) >= QApplication.startDragDistance():
            self._held_side = 0
            self._repeat.stop()
            self._grab_offset = 0.0
            self.setSliderDown(True)
        if not self.isSliderDown():
            return
        if mods & Qt.KeyboardModifier.ShiftModifier:
            # A fine drag starts at the value before the press, also after the press stepped.
            delta_px = x - self._press_x
            if self.invertedAppearance():
                delta_px = -delta_px
            self.setValue(self._press_value + round(delta_px * 0.1 * (self.maximum() - self.minimum()) / self._usable()))
        else:
            self.setValue(self._value_from_x(x + self._grab_offset))

    def release(self) -> None:
        if self._held_side:
            self._held_side = 0
            self._repeat.stop()
            self.update()
            self.stepReleased.emit()
        elif self.isSliderDown():
            self.setSliderDown(False)

    def _step(self) -> None:
        self.stepPressed.emit(self._held_side if self.right_raises else -self._held_side)

    def _on_repeat(self) -> None:
        self._repeat.setInterval(_REPEAT_INTERVAL_MS)
        self._step()

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            event.ignore()
            return
        self.press_at(event.position().x(), event.modifiers())
        event.accept()

    def mouseDoubleClickEvent(self, event) -> None:
        self.mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        x = event.position().x()
        self.drag_to(x, event.modifiers())
        self._set_hover_side(self.side_at(x))
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            event.ignore()
            return
        self.release()
        self._set_hover_side(self.side_at(event.position().x()))
        event.accept()

    def leaveEvent(self, event) -> None:
        self._set_hover_side(0)
        super().leaveEvent(event)

    def _set_hover_side(self, side: int) -> None:
        if side != self._hover_side:
            self._hover_side = side
            self.update()

    def changeEvent(self, event) -> None:
        # A locked slider gets no release.
        if event.type() == QEvent.Type.EnabledChange and self._held_side and not self.isEnabled():
            self.release()
        super().changeEvent(event)

    def tip_at(self, pos: QPoint) -> tuple[str, QRect | None] | None:
        """The - and + have their own tips; the line between them, and signs against the value, show the row's."""
        end = self.end_at(pos.x()) if self.isEnabled() else 0
        if not end or self.plus_right != self.right_raises:
            return None
        raises = (end > 0) == self.right_raises
        text = tr("Increase by one step, or by ten with Shift held") if raises else tr("Decrease by one step, or by ten with Shift held")
        return text, QRect(self.width() - self.END_WIDTH if end > 0 else 0, 0, self.END_WIDTH, self.height())

    def paintEvent(self, event) -> None:
        live, inks = self.isEnabled(), self.inks
        w, h = self.width(), self.HEIGHT
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.translate(0, (self.height() - h) // 2)
        p.setPen(Qt.PenStyle.NoPen)
        middle = h / 2

        def shape() -> QPainterPath:
            # What touches is one shape: two translucent layers leave a bright spot where they overlap.
            path = QPainterPath()
            path.setFillRule(Qt.FillRule.WindingFill)
            return path

        def add_line(path: QPainterPath, start: float, end: float) -> None:
            path.addRoundedRect(QRectF(start, middle - self._LINE / 2, end - start, self._LINE), self._LINE / 2, self._LINE / 2)

        track = shape()
        add_line(track, self.END_WIDTH, w - self.END_WIDTH)
        p.fillPath(track, QColor(inks.line if inks else THEME.slider_line))

        lit = self._held_side or (0 if self.isSliderDown() else self._hover_side)
        rest = THEME.border_primary if not live else THEME.text_secondary if self.underMouse() else THEME.text_unit
        if inks:
            rest = inks.dim if live and self.underMouse() else inks.off
        half = self._SIGN / 2
        # A whole pixel, as the middle is: both strokes of a plus are then equally sharp.
        for side, x in ((-1, self.END_WIDTH // 2), (1, w - self.END_WIDTH // 2)):
            sign = shape()
            sign.addRect(QRectF(x - half, middle - 0.65, self._SIGN, 1.3))
            if (side > 0) == self.plus_right:
                sign.addRect(QRectF(x - 0.65, middle - half, 1.3, self._SIGN))
            p.fillPath(sign, QColor((inks.ink if inks else THEME.text_primary) if live and side == lit else rest))

        handle_x = self._handle_x()
        default_x = self._x_from_pos(self._pos_of(self.default))
        # A neutral slider marks its middle as well as its reset value.
        ticks = {default_x} | ({self._x_from_pos(0.5)} if self.objectName() == "neutral_slider" else set())
        if live:
            changed = shape()
            add_line(changed, min(default_x, handle_x), max(default_x, handle_x))
            for x in map(int, ticks):
                # Under the handle the tick would read as a notch in it.
                if abs(handle_x - x) > self._KNOB / 2 + 1:
                    changed.addRect(QRectF(x, middle - self._LINE, 1, 2 * self._LINE))
            p.fillPath(changed, QColor(inks.off if inks else THEME.slider_fill))
        p.setBrush(self.handle_fill())
        p.drawEllipse(QPointF(handle_x, middle), self._KNOB / 2, self._KNOB / 2)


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


class _ScaledSpinBox(_NoScrollSpinBox):
    """Holds the stored value and shows it on another scale."""

    _DECIMALS = 6

    def __init__(self, scale: ShownScale):
        self._scale = scale  # first: Qt asks for the text while it constructs
        super().__init__()
        self.setDecimals(self._DECIMALS)

    def _number(self, text: str) -> float | None:
        body = text.replace(",", ".").removesuffix(self.suffix()).strip()
        return round(float(body), self._scale.decimals) if re.fullmatch(r"[+-]?(\d+\.?\d*|\.\d+)", body) else None

    def textFromValue(self, value: float) -> str:
        return self._scale.text(value)

    def valueFromText(self, text: str) -> float:
        number = self._number(text)
        # The number already there is no edit: read back, it would round the stored value.
        if number is None or number == self._scale.shown(self.value()):
            return self.value()
        return self._scale.stored(number)

    def validate(self, text: str, pos: int):
        number = self._number(text)
        if number is None:
            partial = text.replace(",", ".").removesuffix(self.suffix()).strip() in ("", "+", "-", ".", "+.", "-.")
            return QValidator.State.Intermediate if partial else QValidator.State.Invalid, text, pos
        inside = self.minimum() <= self._scale.stored(number) <= self.maximum()
        return QValidator.State.Acceptable if inside else QValidator.State.Intermediate, text, pos

    def fixup(self, text: str) -> str:
        number = self._number(text)
        if number is None:
            return self.text()
        return self._scale.text(min(max(self._scale.stored(number), self.minimum()), self.maximum()))

    def stepBy(self, steps: int) -> None:
        self.setValue(self._scale.stored(self._scale.shown(self.value()) + steps * self._scale.step))

    def stepEnabled(self) -> QDoubleSpinBox.StepEnabledFlag:
        return QDoubleSpinBox.StepEnabledFlag.StepUpEnabled | QDoubleSpinBox.StepEnabledFlag.StepDownEnabled


class BaseSlider(QWidget):
    """
    Base class for sliders with value synchronization, debouncing, and reset functionality.
    """

    valueChanged = pyqtSignal(float)
    valueCommitted = pyqtSignal(float)
    # Handle grab/release, independent of whether the value actually changed.
    dragStarted = pyqtSignal()
    dragEnded = pyqtSignal()
    # The only slider that can hold a value that waits: one hand moves one slider.
    _last_moved: ClassVar[Optional["weakref.ref[BaseSlider]"]] = None
    # A step has gone out since the sidebars last read the edit.
    stepped: ClassVar[bool] = False
    # A slider is sending: what happens now is its own doing.
    _sending: ClassVar[bool] = False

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
        scale: ShownScale | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self.scale = scale
        if scale is not None:
            # The track runs in the shown numbers, which rise to the right.
            precision, inverted = 10**scale.decimals, False
        if precision <= 0:
            raise ValueError(f"precision is the value-to-track scale and must be positive, not {precision}")
        self._min = min_val
        self._max = max_val
        self._default = default_val
        self._precision = precision
        self._last_committed_value = default_val
        # What the edit holds as far as this slider knows: the last value it sent or was given.
        self._known: float = default_val
        # The press of a sign, here or on a copy, that the last step belongs to. 0 for none.
        self._step_press = 0

        # sorted() keeps a decreasing value->int mapping (e.g. Kelvin->mired) legal.
        lo, hi = sorted((self._to_int(min_val), self._to_int(max_val)))
        rises = self._to_int(max_val) >= self._to_int(min_val)
        self.slider = PillSlider(self._to_int(default_val), right_raises=scale is not None or rises != inverted)
        if inverted:
            self.slider.setInvertedAppearance(True)
            self.slider.setInvertedControls(True)
        if has_neutral:
            self.slider.setObjectName("neutral_slider")
        self.slider.setRange(lo, hi)
        self.slider.setValue(self._to_int(default_val))

        self.spin = _NoScrollSpinBox() if scale is None else _ScaledSpinBox(scale)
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
        self._emitted_at = -math.inf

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
        if not pending and self._at_rest():
            return
        if current_val != self._last_committed_value:
            self._last_committed_value = current_val
            self._send(self.valueCommitted, current_val)
        elif pending and current_val != shown:
            # Dragged away and back: no commit fires, so that trailing frame is the only thing that
            # would put the preview back on the committed value.
            self._emit_value()

    def _at_rest(self) -> bool:
        """Nothing was sent since the last commit or sync, and the box shows that value, though it may round it."""
        return self._known == self._last_committed_value and self._shown(self.spin.value()) == self._shown(self._known)

    def _to_int(self, value: float) -> int:
        """Value -> slider int; subclasses override the pair for nonlinear
        travel. Must stay stateless: called during __init__.

        round(), not int(): truncation drops the handle a step on the
        commit->sync round-trip (e.g. 0.29*100 == 28.9999) — a visible jump-back."""
        if self.scale is not None:
            value = self.scale.shown(value)
        return round(value * self._precision)

    def _from_int(self, i: int) -> float:
        value = i / self._precision
        return value if self.scale is None else self.scale.stored(value)

    def _shown(self, value: float) -> float:
        """The number the row shows for a stored value."""
        return round(float(value), self.spin.decimals()) if self.scale is None else self.scale.shown(value)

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
        if not self._at_rest():  # Qt sends this for Return in an unchanged box too
            self._schedule_emit()

    def _schedule_emit(self) -> None:
        """Trailing debounce, with at most one frame per `_MAX_WAIT_MS` while the drag moves.
        The wait counts from the last frame, not from this move: the moves come about as often, and one
        that waited again in full would drop the next. A move past it fires on the next event-loop tick.
        The drag renders at once, and the move event itself does no render work."""
        BaseSlider._last_moved = weakref.ref(self)
        if not self.max_wait.isActive():
            self.max_wait.start(math.ceil(max(0.0, _MAX_WAIT_MS - (perf_counter() - self._emitted_at) * 1000.0)))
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
        self._emitted_at = perf_counter()
        self._step_press = BaseSlider._sign_press()
        self._send(self.valueChanged, self.spin.value())

    def _send(self, signal, value: float) -> None:
        self._known = value
        BaseSlider._sending = True
        signal.emit(value)
        BaseSlider._sending = False
        BaseSlider.stepped = True

    def setValue(self, value: float, _rebase_commit: bool = True) -> None:
        """_rebase_commit=True is the external-sync path (a sidebar reflecting a newly
        loaded config onto this reused widget) and rebases the commit baseline — or a
        later drag landing on a value some *other* image last committed here would
        silently no-op in _on_committed. Internal gesture steps (adjust_by, dbl-click
        reset, step) pass False so their own trailing _on_committed() still sees
        the pre-gesture baseline and fires correctly. A sync to the value already shown
        rebases nothing: it can land in a pause of a held step or of a mirror's drag, where this
        slider is not down."""
        if self.slider.isSliderDown() or self.spin.hasFocus():
            return
        if _rebase_commit:
            if self.timer.isActive():
                # The known value again is the echo of an earlier step: the newer value still waits here.
                # Any other comes from outside and replaces the one that waits.
                if self._shown(value) == self._shown(self._known):
                    return
                self._drop_waiting()
        at_rest = self._at_rest()
        if _rebase_commit:
            if self._step_press and self._step_press == BaseSlider._sign_press():
                # At a limit, the render answers a held step with another number, here or on a copy.
                # The release still has to save the step.
                _rebase_commit = False
            self._known = float(value)
        shown = self._shown(self.spin.value())
        self.slider.blockSignals(True)
        self.spin.blockSignals(True)
        self.spin.setValue(value)
        # A slow scroll moves the track by less than the number shows: back on the number, it would never add up.
        half_a_step = 0.5 * 10.0 ** -self.spin.decimals() + 1e-9
        if abs(self._from_int(self.slider.value()) - self.spin.value()) > half_a_step:
            self.slider.setValue(self._to_int(value))
        self.slider.blockSignals(False)
        self.spin.blockSignals(False)
        if _rebase_commit and (at_rest or self._shown(self.spin.value()) != shown):
            self._last_committed_value = value

    def replace_value(self, value: float) -> None:
        """Set a value the user picked elsewhere, such as a dialog's Reset. Unlike a sync, it always
        replaces a value that waits."""
        self._drop_waiting()
        self.setValue(value)

    def _drop_waiting(self) -> None:
        self.timer.stop()
        self.max_wait.stop()
        self._wait_emitted = None

    def value(self) -> float:
        return self.spin.value()

    @staticmethod
    def _in_hand() -> Optional["BaseSlider"]:
        slider = BaseSlider._last_moved() if BaseSlider._last_moved is not None else None
        return None if slider is None or sip.isdeleted(slider) or slider._torn_down() else slider

    @staticmethod
    def _sign_press() -> int:
        """The number of the press that holds a sign down now, on any slider. 0 for none."""
        slider = BaseSlider._in_hand()
        return slider.slider._press_number if slider is not None and slider.slider._held_side else 0

    @staticmethod
    def ahead_of_panels() -> bool:
        """A step waits, or has gone out since the sidebars last read the edit. Never for a held track: it
        takes no value from a sync, and what a landed render writes to the edit must not slow its drag."""
        slider = BaseSlider._in_hand()
        if slider is None or BaseSlider._sending or slider.slider.isSliderDown():
            return False
        return BaseSlider.stepped or slider.max_wait.isActive()

    @staticmethod
    def end_gesture() -> None:
        """Send the value that waits, and let go of a slider still held, or its release would save the value again.
        Call before the sliders start to show another photo, another step or another page. Does nothing when a
        slider's own step causes that: a drag in Find turns the card to the page it writes to."""
        slider = BaseSlider._in_hand()
        if slider is None or BaseSlider._sending:
            return
        slider._let_go()
        if slider.max_wait.isActive():
            slider.timer.stop()
            slider._on_trailing()

    def _let_go(self) -> None:
        self.slider.release()  # a held handle or a held step, either commits

    def set_range(self, min_val: float, max_val: float) -> None:
        """New limits, set without emitting; the reset value moves inside them."""
        self._min, self._max = min_val, max_val
        self._default = min(max(self._default, min_val), max_val)
        self.slider.default = self._to_int(self._default)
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
        if tick != self.slider.default:
            self.slider.default = tick
            self.slider.update()

    def is_default(self, value: float) -> bool:
        return self._shown(value) == self._shown(self._default)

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
        self._reset_to_default()

    def _reset_to_default(self) -> None:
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
            if obj is getattr(self, "slider", None) and not self.slider.resets_at(event.position().x()):
                return False  # fast clicks beside the handle are steps
            if self.isEnabled():
                self._reset_to_default()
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


_CLICK_EVENTS = (QEvent.Type.MouseButtonPress, QEvent.Type.MouseMove, QEvent.Type.MouseButtonRelease)


class CompactSlider(BaseSlider):
    """One row: label, track, value; click the value to type one. A double-click on the label resets it."""

    find_words = ""  # another name Find takes for this slider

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
        tint: Tint | None = None,
        scale: ShownScale | None = None,
        parent=None,
    ):
        """*default_val* is the reset value; *value*, when given, is the starting value. All of them are
        stored values; with a *scale* the row shows other numbers, and *scale* sets its step, unit and direction."""
        super().__init__(
            min_val, max_val, default_val, precision=precision, has_neutral=has_neutral, inverted=inverted, scale=scale, parent=parent
        )
        self.slider.tint = tint

        self._label_color = color
        self._applied_label_color: Optional[str] = None
        self._applied_value_color: Optional[str] = None
        self._advisory = ""

        layout = QHBoxLayout(self)
        layout.setContentsMargins(THEME.space_xs, 0, THEME.space_xs, 0)
        layout.setSpacing(THEME.space_md)

        self.label = QLabel(tr(label))
        self.label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.setToolTip(label)
        self.slider.setAccessibleName(self.label.text())
        self.spin.setAccessibleName(self.label.text())

        self._update_edited_state()

        if scale is not None:
            step, precision, unit = scale.step, self._precision, scale.suffix
        self.spin.setSingleStep(step)
        # The slider's own arrow-key step lives in its internal precision-scaled int
        # space; without the scaling, a fractional step (most of them) never reaches
        # it and every slider falls back to Qt's raw 1-unit default (1/precision).
        self.slider.setSingleStep(max(1, round(step * precision)))
        if step >= 1.0:
            if scale is None:
                self.spin.setDecimals(0)
            self.slider.setTickInterval(int(step))
        # Qt moves a wheel notch by at most one page, so a page is never finer than the value shows.
        self.slider.scroll_page = self.slider.pageStep()
        self.slider.setPageStep(max(self.slider.scroll_page, round(precision * 10.0 ** -self.spin.decimals())))

        if unit:
            self.spin.setSuffix(unit)

        self.spin.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        self.spin.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        self.label.installEventFilter(self)
        self._band_press = False

        layout.addWidget(self.label)
        layout.addWidget(self.slider, 1)
        layout.addWidget(self.spin)
        self.slider.stepPressed.connect(self.step)
        self.slider.stepReleased.connect(self._on_committed)
        if value is not None:
            self.setValue(value)

    def step(self, direction: int) -> None:
        """Move the shown number one step up (1) or down (-1), ten with Shift held, without committing."""
        if self.spin.hasFocus():
            self.spin.clearFocus()  # setValue skips a focused field; its typed value commits first
        count = 10 if QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier else 1
        if self.scale is not None:
            target = self.scale.stored(self.scale.shown(self.value()) + direction * count * self.scale.step)
            self.setValue(target, _rebase_commit=False)
            self._schedule_emit()
            return
        # A step finer than the shown decimals would round back onto the same value.
        step = max(self.spin.singleStep(), 10.0 ** -self.spin.decimals())
        target = self.value() + direction * count * step
        self.setValue(round(min(self._max, max(self._min, target)), self.spin.decimals()), _rebase_commit=False)
        self._schedule_emit()

    def setToolTip(self, text: str) -> None:
        """Mirror onto the label: a child with its own tooltip shadows the parent's, and
        without one here the label would show nothing on hover. toolTip() is the already
        wrapped string, so the reset footer is never appended twice."""
        super().setToolTip(text)
        self.label.setToolTip(self.toolTip())

    def set_name_color(self, color: str) -> None:
        """One color for the name, edited or not, unless it has a color of its own."""
        self._label_color = self._label_color or color
        self._update_edited_state()

    def set_advisory(self, text: str) -> None:
        """Paint the value amber and show text when the pointer is on it; "" clears both."""
        if text == self._advisory:
            return
        self._advisory = text
        self._update_edited_state()
        # Empty, the value shows the row's tooltip.
        self.spin.setToolTip(wrap_tooltip(text) if text else "")

    def set_inks(self, inks: BarInks) -> None:
        """The canvas bar's colors, in place of the panel's."""
        self.slider.inks = inks
        self._update_edited_state()
        self.update()

    def natural_column_widths(self) -> tuple[int, int]:
        self.label.ensurePolished()
        self.spin.ensurePolished()
        return self.label.sizeHint().width(), self.spin.sizeHint().width()

    def set_column_widths(self, label_width: int, value_width: int) -> None:
        """Minimums, so a label that grows at runtime (a channel suffix) widens its row, not clips."""
        self.label.setMinimumWidth(label_width)
        self.spin.setMinimumWidth(value_width)

    # Extra clickable px above and below the slider, so a near-miss still reaches it. The
    # slider widget's own rect is not as tall as the row, so these clicks land on the
    # container's padding and are forwarded, with no layout or height change to the row.
    _GRAB_PAD = 8

    def _band_hit(self, pos) -> bool:
        if not self.isEnabled():
            return False
        r = self.slider.geometry()
        return r.left() <= pos.x() <= r.right() and (r.top() - self._GRAB_PAD) <= pos.y() <= (r.bottom() + self._GRAB_PAD)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._band_hit(event.position()):
            self._band_press = True
            self.slider.press_at(event.position().x() - self.slider.x(), event.modifiers())
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._band_press:
            self.slider.drag_to(event.position().x() - self.slider.x(), event.modifiers())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event is not None and self._band_hit(event.position()) and not self.slider.resets_at(event.position().x() - self.slider.x()):
            self.mousePressEvent(event)
        else:
            super().mouseDoubleClickEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._band_press:
            self._band_press = False
            self.slider.release()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _on_slider_changed(self, value: int) -> None:
        super()._on_slider_changed(value)
        self._update_edited_state()

    def _on_spin_changed(self, value: float) -> None:
        super()._on_spin_changed(value)
        self._update_edited_state()

    def setValue(self, value: float, _rebase_commit: bool = True) -> None:
        super().setValue(value, _rebase_commit=_rebase_commit)
        self._update_edited_state()

    def set_default(self, value: float) -> None:
        super().set_default(value)
        self._update_edited_state()

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        # Not setEnabled: a card or a rail can lock its rows. The label can be absent, as in eventFilter.
        if event.type() == QEvent.Type.EnabledChange and "label" in self.__dict__:
            self._update_edited_state()

    def _update_edited_state(self) -> None:
        edited = self.isEnabled() and not self.is_default(self.spin.value())
        inks = self.slider.inks
        name, value, dim = (inks.ink, inks.ink, inks.dim) if inks else (THEME.mark_edited, THEME.text_primary, THEME.text_hint)
        rest = self._label_color or (name if edited else dim)
        target_color = rest if self.isEnabled() else inks.off if inks else THEME.text_muted
        if target_color != self._applied_label_color:
            self._applied_label_color = target_color
            self.label.setStyleSheet(slider_label_qss(target_color))
        amber = ink_on(THEME.warn_amber, inks.track) if inks else THEME.warn_amber
        value_color = amber if self._advisory else value if edited else dim
        if value_color != self._applied_value_color:
            self._applied_value_color = value_color
            self.spin.setStyleSheet(slider_value_qss(value_color))
        self.slider.set_moved(edited)
        if edited != self.property("edited"):
            # A Fold counts this property.
            self.setProperty("edited", edited)

    def eventFilter(self, obj, event) -> bool:
        # A click on the name ends here: Find would take it as a click on the row and jump to the card.
        if obj is getattr(self, "label", None) and event.type() in _CLICK_EVENTS:
            if Qt.MouseButton.LeftButton in event.button() | event.buttons():
                return True
        return super().eventFilter(obj, event)

    def _let_go(self) -> None:
        self._band_press = False
        super()._let_go()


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
        super().__init__(label, 0.0, 360.0, default_val, step=1.0, precision=1, unit="°", value=value, parent=parent)
        self._apply_hue(self.value())

    def _apply_hue(self, hue_deg: float) -> None:
        """Tint the slider handle to the current hue."""
        self.slider.set_handle_color(QColor.fromHsv(int(hue_deg) % 360, 200, 210).name())

    def _on_slider_changed(self, value: int) -> None:
        super()._on_slider_changed(value)
        self._apply_hue(value / self._precision)

    def setValue(self, value: float, _rebase_commit: bool = True) -> None:
        super().setValue(value, _rebase_commit=_rebase_commit)
        self._apply_hue(self.value())


class KelvinSlider(CompactSlider):
    """
    Kelvin readout with mired-linear travel: slider ints are mired*10, so warm
    (low K) sits on the right and equal drag distance = equal perceived shift.
    """

    def __init__(self, label: str, parent=None):
        super().__init__(label, 3000.0, 12000.0, 5500.0, step=50.0, precision=1, unit="K", tint=_TEMP_TINT, parent=parent)

    def _to_int(self, value: float) -> int:
        return round(1e7 / max(value, 1.0))

    def _from_int(self, i: int) -> float:
        # Snap to 10K so the 5500 default round-trips exactly (edited-state check).
        return round(1e6 / (i / 10.0) / 10.0) * 10.0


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
            tint=src.slider.tint,
            scale=src.scale,
            **extra,
        )
        # Decimals are not a constructor argument, so a fine slider would drop back to 2.
        clone.spin.setDecimals(src.spin.decimals())
        return clone
    raise TypeError(tr("clone_slider: unhandled slider class {value}", value=cls.__name__))


def _add_rows(layout: QVBoxLayout, items: tuple[QWidget | QLayout, ...]) -> None:
    layout.setSpacing(THEME.space_sm)
    for item in items:
        if isinstance(item, QLayout):
            layout.addLayout(item)
        else:
            layout.addWidget(item)


def slider_rows(*items: QWidget | QLayout) -> QVBoxLayout:
    """Sliders and their rails, one under the other at the row spacing of a rail."""
    layout = QVBoxLayout()
    _add_rows(layout, items)
    return layout


class SliderGroup(QWidget):
    """The controls that depend on the one above them, held together to show, hide or gray out as one."""

    def __init__(self, *items: QWidget | QLayout, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        _add_rows(layout, items)


def _label_inset(widget: QWidget) -> int:
    return widget.property("fold_gutter") or 0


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
    label the label column. A root whose fields_to_edge property is set is a form with few sliders: its
    fields end at the card's edge, in line with its buttons, instead of at the track's end."""
    sliders = root.findChildren(CompactSlider)
    if not sliders:
        return
    fields = [(f, row) for f in root.findChildren(FieldLabel) if (row := _row_layout(f)) is not None]
    for field, _ in fields:
        field.ensurePolished()
    widths = [slider.natural_column_widths() for slider in sliders]
    label_width = max(
        [w[0] + _label_inset(s) for w, s in zip(widths, sliders)]
        + [f.sizeHint().width() - f.contentsMargins().right() + _label_inset(f) for f, _ in fields]
    )
    value_width = max(w[1] for w in widths)
    for slider in sliders:
        slider.set_column_widths(label_width - _label_inset(slider), value_width)
    # A field row spans the slider's label (track gap included) and track; the value column stays clear unless fields_to_edge.
    slider_row = QWidget.layout(sliders[0])
    margins = slider_row.contentsMargins()
    trail = slider_row.spacing()
    for field, row in fields:
        pad = max(trail - max(row.spacing(), 0), 0)
        field.setContentsMargins(0, 0, pad, 0)
        field.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        field.setFixedWidth(margins.left() + label_width - _label_inset(field) + pad)
        # A spacer, not a margin: it gives way in a narrow panel, so the row compacts instead of clipping.
        spacer = getattr(field, "value_spacer", None)
        if spacer is None:
            spacer = field.value_spacer = QSpacerItem(0, 0)
            row.addSpacerItem(spacer)
        reserve = slider_row.spacing() + value_width + margins.right()
        # A trailing widget marked value_column sits in the value column instead of narrowing the field.
        for k in range(row.count()):
            item = row.itemAt(k)
            if item.widget() is not None and item.widget().property("value_column"):
                # The item's hint, not the widget's: it honors a fixed size.
                reserve -= item.sizeHint().width() + row.spacing()
        if root.property("fields_to_edge"):
            reserve = 0
        spacer.changeSize(max(reserve, 0), 0, QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        row.invalidate()
