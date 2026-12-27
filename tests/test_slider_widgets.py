import time
from unittest.mock import MagicMock

import pytest
from PyQt6.QtCore import QEvent, QPointF, Qt
from PyQt6.QtGui import QColor, QMouseEvent

from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.sliders import CYAN_TINT, CompactSlider, KelvinSlider, clone_slider


def _label_event(event_type, x: float, button=Qt.MouseButton.LeftButton, buttons=Qt.MouseButton.LeftButton):
    pos = QPointF(x, 5.0)
    return QMouseEvent(event_type, pos, pos, button, buttons, Qt.KeyboardModifier.NoModifier)


def test_adjust_by_emits_change_and_commit(qapp):
    slider = CompactSlider("Density", 0.0, 2.0, 1.0)
    changed = MagicMock()
    committed = MagicMock()
    slider.valueChanged.connect(changed)
    slider.valueCommitted.connect(committed)

    slider.adjust_by(0.1)

    assert slider.value() == 1.1
    changed.assert_called_once_with(1.1)
    committed.assert_called_once_with(1.1)


def test_the_event_filter_survives_a_slider_whose_attributes_are_cleared(qapp):
    # An exception in a Qt event filter aborts the process.
    slider = CompactSlider("Density", 0.0, 2.0, 1.0)
    label = slider.label
    del slider.label, slider.slider

    assert slider.eventFilter(label, QEvent(QEvent.Type.Hide)) is False


def test_adjust_by_clamps_to_range(qapp):
    slider = CompactSlider("Density", 0.0, 2.0, 1.0)

    slider.adjust_by(99.0)
    assert slider.value() == 2.0

    slider.adjust_by(-99.0)
    assert slider.value() == 0.0


def test_slider_keyboard_step_matches_the_declared_step(qapp):
    """The slider's own arrow-key step lives in its internal precision-scaled int
    space. Passing step=0.1 at precision=100 must move the handle by 0.1, not by
    Qt's raw 1-unit default (1/precision = 0.01), which read as no movement at all."""
    slider = CompactSlider("Fine Rotation", -45.0, 45.0, 0.0, step=0.1)
    assert slider.slider.singleStep() == 10  # 0.1 * precision(100)


def test_slider_keyboard_step_scales_with_a_nondefault_precision(qapp):
    slider = CompactSlider("Hue Trim", -30.0, 30.0, 0.0, step=0.5, precision=10)
    assert slider.slider.singleStep() == 5  # 0.5 * precision(10)


def test_integer_slider_keyboard_step_is_unaffected(qapp):
    """precision=1 sliders (ISO, grade points) already worked; the fix must not move them."""
    slider = CompactSlider("Grade", -40.0, 40.0, 0.0, step=5.0, precision=1)
    assert slider.slider.singleStep() == 5


def test_label_scrub_debounces_value_changes(qapp):
    """The handle must never wait on a render.

    Emitting mid-drag pulls the whole per-render UI fan-out onto the handle's own
    thread, so moves are coalesced until the gesture pauses.
    """
    slider = CompactSlider("Density", 0.0, 2.0, 1.0)
    changed = MagicMock()
    committed = MagicMock()
    slider.valueChanged.connect(changed)
    slider.valueCommitted.connect(committed)

    press = _label_event(QEvent.Type.MouseButtonPress, 0.0)
    move = _label_event(QEvent.Type.MouseMove, 40.0, button=Qt.MouseButton.NoButton)
    move_again = _label_event(QEvent.Type.MouseMove, 60.0, button=Qt.MouseButton.NoButton)
    release = _label_event(QEvent.Type.MouseButtonRelease, 60.0, buttons=Qt.MouseButton.NoButton)

    assert slider.eventFilter(slider.label, press)
    assert slider.eventFilter(slider.label, move)
    assert slider.eventFilter(slider.label, move_again)

    changed.assert_not_called()
    assert slider.timer.isActive()
    assert slider.value() == 1.3  # dx=60 * span/400 sensitivity

    assert slider.eventFilter(slider.label, release)
    committed.assert_called_once_with(1.3)
    # The commit renders that value, so the pending frame must not fire again.
    assert not slider.timer.isActive()


def test_commit_flushes_a_pending_frame_when_the_value_returned(qapp):
    """Dragging away and back emits no commit, so the trailing frame is the only
    thing that would restore the preview."""
    slider = CompactSlider("Density", 0.0, 2.0, 1.0)
    changed = MagicMock()
    committed = MagicMock()
    slider.valueChanged.connect(changed)
    slider.valueCommitted.connect(committed)

    slider.slider.setValue(slider._to_int(1.5))
    assert slider.timer.isActive()
    changed.assert_not_called()

    slider.slider.setValue(slider._to_int(1.0))  # back to the committed value
    slider._on_committed()

    committed.assert_not_called()
    changed.assert_called_once_with(1.0)
    assert not slider.timer.isActive()


def test_a_steady_drag_renders_on_the_max_wait(qapp):
    slider = CompactSlider("Density", 0.0, 2.0, 1.0)
    changed = MagicMock()
    slider.valueChanged.connect(changed)

    slider.slider.setValue(slider._to_int(1.2))
    assert slider.timer.isActive() and slider.max_wait.isActive()
    slider.max_wait.timeout.emit()  # the drag is still moving when the cap runs out
    changed.assert_called_once_with(1.2)

    slider.timer.timeout.emit()  # the hand stops on the value already shown
    changed.assert_called_once_with(1.2)
    assert not slider.max_wait.isActive()

    slider.slider.setValue(slider._to_int(1.4))
    slider.timer.timeout.emit()
    assert changed.call_args_list[-1].args == (1.4,)
    assert changed.call_count == 2


def test_commit_after_a_max_wait_frame_does_not_render_it_again(qapp):
    slider = CompactSlider("Density", 0.0, 2.0, 1.0)
    changed = MagicMock()
    committed = MagicMock()
    slider.valueChanged.connect(changed)
    slider.valueCommitted.connect(committed)

    slider.slider.setValue(slider._to_int(1.5))
    slider.slider.setValue(slider._to_int(1.0))  # back to the committed value
    slider.max_wait.timeout.emit()
    changed.assert_called_once_with(1.0)
    slider._on_committed()

    committed.assert_not_called()
    changed.assert_called_once_with(1.0)
    assert not slider.timer.isActive() and not slider.max_wait.isActive()


def test_a_later_move_does_not_restart_the_max_wait(qapp):
    slider = CompactSlider("Density", 0.0, 2.0, 1.0)

    slider.slider.setValue(slider._to_int(1.1))
    time.sleep(0.03)
    slider.slider.setValue(slider._to_int(1.2))

    assert slider.max_wait.isActive()
    assert slider.max_wait.remainingTime() < 50


def test_a_max_wait_frame_does_not_leak_into_the_next_gesture(qapp):
    slider = CompactSlider("Density", 0.0, 2.0, 1.0)
    changed = MagicMock()
    slider.valueChanged.connect(changed)

    slider.slider.setValue(slider._to_int(1.2))
    slider.max_wait.timeout.emit()
    slider._on_committed()
    slider.setValue(1.0)  # an undo puts the slider back

    slider.slider.setValue(slider._to_int(1.2))
    slider.timer.timeout.emit()
    assert changed.call_args_list == [((1.2,),), ((1.2,),)]


def test_label_scrub_renders_on_the_max_wait_and_commits_once(qapp):
    slider = CompactSlider("Density", 0.0, 2.0, 1.0)
    changed = MagicMock()
    committed = MagicMock()
    slider.valueChanged.connect(changed)
    slider.valueCommitted.connect(committed)

    assert slider.eventFilter(slider.label, _label_event(QEvent.Type.MouseButtonPress, 0.0))
    assert slider.eventFilter(slider.label, _label_event(QEvent.Type.MouseMove, 40.0, button=Qt.MouseButton.NoButton))
    assert slider.max_wait.isActive()
    slider.max_wait.timeout.emit()
    changed.assert_called_once_with(1.2)

    assert slider.eventFilter(slider.label, _label_event(QEvent.Type.MouseMove, 60.0, button=Qt.MouseButton.NoButton))
    release = _label_event(QEvent.Type.MouseButtonRelease, 60.0, buttons=Qt.MouseButton.NoButton)
    assert slider.eventFilter(slider.label, release)

    committed.assert_called_once_with(1.3)
    changed.assert_called_once_with(1.2)
    assert not slider.timer.isActive() and not slider.max_wait.isActive()
    assert slider._wait_emitted is None


def test_max_wait_does_not_emit_once_the_trailing_frame_is_done(qapp):
    slider = CompactSlider("Density", 0.0, 2.0, 1.0)
    changed = MagicMock()
    slider.valueChanged.connect(changed)

    slider.slider.setValue(slider._to_int(1.2))
    slider.timer.stop()
    slider.max_wait.timeout.emit()

    changed.assert_not_called()
    assert slider._wait_emitted is None


def test_setvalue_rebases_commit_baseline_across_reuse(qapp):
    """Regression for #crosstalk-separation-not-saved: a widget reused across images
    (setValue() on file switch, e.g. Process sidebar sync_ui()) must rebase its commit
    baseline, or dragging a later image to the same value the widget last committed for
    a *different* image silently no-ops the commit (valueCommitted never fires)."""
    slider = CompactSlider("Separation", 0.0, 1.0, 0.0)
    committed = MagicMock()
    slider.valueCommitted.connect(committed)

    slider.adjust_by(1.0)
    assert slider.value() == 1.0
    committed.assert_called_once_with(1.0)

    # Simulate switching to another image whose saved value happens to also be 0.0.
    slider.setValue(0.0)
    committed.reset_mock()

    # Dragging the new image's slider back up to 1.0 must commit again.
    slider.adjust_by(1.0)
    assert slider.value() == 1.0
    committed.assert_called_once_with(1.0)


def test_kelvin_slider_mired_travel(qapp):
    s = KelvinSlider("Temperature")
    # Slider ints are mired*10: 12000K left, 3000K right (warm on the right).
    assert (s.slider.minimum(), s.slider.maximum()) == (833, 3333)
    assert s.value() == 5500

    s.slider.setValue(3333)
    assert s.value() == 3000
    s.slider.setValue(833)
    assert s.value() == 12000

    s.setValue(12000)
    assert s.slider.value() == 833
    s.setValue(3000)
    assert s.slider.value() == 3333
    s.timer.stop()


def test_a_tinted_handle_is_gray_at_the_default_and_takes_the_color_of_its_side(qapp):
    s = CompactSlider("Cyan", -1.0, 1.0, 0.0, tint=CYAN_TINT)
    assert s.slider.handle_fill().name().upper() == THEME.text_secondary
    s.setValue(-1.0)
    assert s.slider.handle_fill().name().upper() == THEME.channel_red
    s.setValue(1.0)
    assert s.slider.handle_fill().name().upper() == THEME.filter_cyan
    s.setValue(0.1)
    near = s.slider.handle_fill()
    s.setValue(0.6)
    assert QColor(THEME.text_secondary).red() > near.red() > s.slider.handle_fill().red() > 0

    assert clone_slider(s).slider.tint == CYAN_TINT


def test_the_temperature_handle_is_warm_right_of_the_default_and_cool_left_of_it(qapp):
    s = KelvinSlider("Temperature")
    assert s.slider.handle_fill().name().upper() == THEME.text_secondary
    s.setValue(3000)
    assert s.slider.handle_fill().name().upper() == THEME.temp_warm
    s.setValue(12000)
    assert s.slider.handle_fill().name().upper() == THEME.temp_cool


@pytest.mark.parametrize("inverted", [False, True])
def test_a_line_runs_from_the_default_to_the_handle(qapp, inverted):
    s = CompactSlider("Density", 0.0, 2.0, 1.0, inverted=inverted)
    s.resize(360, 21)
    s.show()
    y = s.slider.height() // 2
    middle = round(s.slider._x_from_pos(0.5))

    def at(x: int) -> str:
        return s.slider.grab().toImage().pixelColor(x, y).name().upper()

    s.setValue(1.8)
    side = -1 if inverted else 1
    assert at(middle + side * 15) == THEME.slider_fill
    assert at(middle - side * 15) == THEME.bg_input
    s.setEnabled(False)
    assert at(middle + side * 15) == THEME.bg_input
    s.setEnabled(True)
    s.setValue(1.0)
    assert at(middle + side * 15) == THEME.bg_input


def test_the_line_starts_at_a_default_that_a_new_range_moved(qapp):
    s = CompactSlider("Gain", 0.0, 10.0, 0.0)
    s.set_range(5.0, 10.0)
    assert s.slider.default == 500
    assert s.slider._pos_of(s.slider.default) == 0.0


def test_an_edited_slider_has_a_white_name(qapp):
    slider = CompactSlider("Density", 0.0, 2.0, 1.0)
    assert THEME.text_hint in slider.label.styleSheet() and not slider.property("edited")

    slider.setValue(1.5)
    assert THEME.mark_edited in slider.label.styleSheet() and slider.property("edited")

    slider.setEnabled(False)
    assert THEME.text_muted in slider.label.styleSheet() and not slider.property("edited")

    slider.setEnabled(True)
    assert THEME.mark_edited in slider.label.styleSheet()

    slider.setValue(1.0)
    assert THEME.text_hint in slider.label.styleSheet() and not slider.property("edited")


def test_a_slider_with_its_own_name_color_keeps_it(qapp):
    slider = CompactSlider("R", 0.0, 2.0, 1.0, color=THEME.channel_red)
    slider.setValue(1.5)
    assert THEME.channel_red in slider.label.styleSheet() and slider.property("edited")


def test_a_locked_slider_drops_its_handle_color(qapp):
    s = KelvinSlider("Temperature")
    s.resize(360, 21)
    s.show()
    x, y = round(s.slider._handle_x()), s.slider.height() // 2
    live = s.slider.grab().toImage().pixelColor(x, y).name()
    assert live == s.slider.handle_fill().name()

    s.setEnabled(False)
    assert s.slider.grab().toImage().pixelColor(x, y).name() == THEME.border_color
    s.timer.stop()


def test_kelvin_slider_default_roundtrips_exactly(qapp):
    s = KelvinSlider("Temperature")
    s.setValue(4300)
    s.setValue(5500)
    # The 10K snap keeps the default exact so the edited-state check stays clean.
    assert abs(s.spin.value() - 5500.0) < 1e-6
    assert s.slider.value() == 1818
    s.timer.stop()


def test_value_box_prints_a_point_and_reads_a_comma(qapp):
    slider = CompactSlider("Print Density", -2.0, 2.0, 0.5)
    assert slider.spin.text() == "0.50"
    assert slider.spin.valueFromText("1,25") == 1.25


def test_align_slider_columns_lines_up_label_and_value(qapp):
    from PyQt6.QtWidgets import QVBoxLayout, QWidget

    from negpy.desktop.view.widgets.sliders import align_slider_columns

    root = QWidget()
    layout = QVBoxLayout(root)
    short = CompactSlider("Toe", 0.0, 1.0, 0.5)
    long = CompactSlider("Highlights Density", -1.0, 1.0, 0.0, unit=" st")
    layout.addWidget(short)
    layout.addWidget(long)

    align_slider_columns(root)

    assert short.label.minimumWidth() == long.label.minimumWidth() >= long.label.sizeHint().width()
    assert short.spin.minimumWidth() == long.spin.minimumWidth() >= long.spin.sizeHint().width()


def test_align_slider_columns_starts_grouped_tracks_at_same_x(qapp):
    from PyQt6.QtWidgets import QVBoxLayout, QWidget

    from negpy.desktop.view.widgets.sliders import SliderGroup, align_slider_columns

    root = QWidget()
    layout = QVBoxLayout(root)
    layout.setContentsMargins(0, 0, 0, 0)
    alone = CompactSlider("Toe", 0.0, 1.0, 0.5)
    grouped = CompactSlider("Highlights Density", -1.0, 1.0, 0.0)
    layout.addWidget(alone)
    layout.addWidget(SliderGroup(grouped, CompactSlider("Shadows Density", -1.0, 1.0, 0.0)))

    align_slider_columns(root)
    root.resize(400, 200)
    root.show()
    qapp.processEvents()

    assert alone.slider.mapTo(root, alone.slider.rect().topLeft()).x() == grouped.slider.mapTo(root, grouped.slider.rect().topLeft()).x()
    assert alone.slider.width() == grouped.slider.width()


def test_a_slider_group_draws_nothing_and_takes_no_height_while_its_members_are_hidden(qapp):
    from PyQt6.QtWidgets import QVBoxLayout, QWidget

    from negpy.desktop.view.widgets.sliders import SliderGroup

    root = QWidget()
    layout = QVBoxLayout(root)
    slider = CompactSlider("Size", 0.0, 1.0, 0.5)
    group = SliderGroup(slider)
    layout.addWidget(group)
    layout.addStretch()
    root.resize(400, 200)
    root.show()
    qapp.processEvents()
    image, y = root.grab().toImage(), group.geometry().center().y()
    assert image.pixelColor(group.x() + 1, y) == image.pixelColor(group.x() - 3, y)
    assert group.height() == slider.height()

    slider.hide()
    qapp.processEvents()
    assert group.height() == 0


def test_label_text_sits_against_the_track(qapp):
    slider = CompactSlider("Density", 0.0, 2.0, 1.0)

    assert slider.label.alignment() & Qt.AlignmentFlag.AlignRight


def test_field_label_right_aligns_only_in_a_column(qapp):
    from negpy.desktop.view.styles.templates import field_label

    assert not field_label("Camera").alignment() & Qt.AlignmentFlag.AlignRight
    assert field_label("Format", 90).alignment() & Qt.AlignmentFlag.AlignRight


def test_field_row_in_a_slider_card_spans_the_track(qapp):
    from PyQt6.QtWidgets import QComboBox, QHBoxLayout, QVBoxLayout, QWidget

    from negpy.desktop.view.styles.templates import field_label
    from negpy.desktop.view.widgets.sliders import align_slider_columns

    card = QWidget()
    body = QVBoxLayout(card)
    slider = CompactSlider("Sharpening", 0.0, 1.0, 0.5)
    body.addWidget(slider)
    row = QHBoxLayout()
    label = field_label("Method")
    combo = QComboBox()
    row.addWidget(label)
    row.addWidget(combo, 1)
    body.addLayout(row)
    align_slider_columns(card)
    card.resize(400, 100)
    card.show()
    qapp.processEvents()

    assert label.alignment() & Qt.AlignmentFlag.AlignRight
    assert combo.x() == slider.x() + slider.slider.x()
    assert combo.geometry().right() == slider.x() + slider.slider.geometry().right()


def test_log_slider_round_trips_the_decades_and_keeps_zero_as_off(qapp):
    from negpy.desktop.view.widgets.sliders import LogSlider

    slider = LogSlider("Capture Delay", 0, 10, 0, log_floor=0.1, unit=" s")
    for value in (0.0, 0.1, 0.15, 0.4, 1.0, 2.5, 10.0):
        slider.setValue(value)
        assert abs(slider.value() - value) < 0.005, value
    assert slider.spin.decimals() == 2
    assert slider._to_int(0.0) == 0 and slider._to_int(10.0) == slider._LOG_STEPS
    assert abs((slider._to_int(1.0) - slider._to_int(0.1)) - (slider._to_int(10.0) - slider._to_int(1.0))) <= 1  # one decade per equal drag


def test_log_slider_takes_a_typed_value_under_the_floor_as_the_floor(qapp):
    from negpy.desktop.view.widgets.sliders import LogSlider

    slider = LogSlider("Capture Delay", 0, 10, 0, log_floor=0.1, unit=" s")
    slider.spin.setValue(0.05)  # as typing does: the spin box emits, the slider follows
    assert slider.value() == 0.1
    slider.spin.setValue(0.0)
    assert slider.value() == 0.0


def test_a_value_column_button_leaves_the_field_the_whole_track(qapp):
    from PyQt6.QtWidgets import QComboBox, QHBoxLayout, QPushButton, QVBoxLayout, QWidget

    from negpy.desktop.view.styles.templates import HEADER_BUTTON_SIZE, field_label
    from negpy.desktop.view.widgets.sliders import align_slider_columns

    card = QWidget()
    body = QVBoxLayout(card)
    slider = CompactSlider("Sharpening", 0.0, 1.0, 0.5)
    body.addWidget(slider)
    row = QHBoxLayout()
    combo = QComboBox()
    button = QPushButton()
    button.setFixedSize(HEADER_BUTTON_SIZE, HEADER_BUTTON_SIZE)
    button.setProperty("value_column", True)
    row.addWidget(field_label("Method"))
    row.addWidget(combo, 1)
    row.addWidget(button)
    body.addLayout(row)
    align_slider_columns(card)
    card.resize(400, 100)
    card.show()
    qapp.processEvents()

    track_right = slider.x() + slider.slider.geometry().right()
    assert combo.geometry().right() == track_right
    assert track_right < button.x() and button.geometry().right() <= card.width()


def test_the_event_filter_lets_events_pass_while_the_collector_tears_the_slider_down(qapp):
    # A collected slider loses its attributes before Qt destroys the children that still
    # send it events. An exception here would make PyQt6 abort the process.
    slider = CompactSlider("Density", 0.0, 2.0, 1.0)
    label, spin = slider.label, slider.spin
    vars(slider).clear()

    assert slider.eventFilter(label, QEvent(QEvent.Type.Hide)) is False
    assert slider.eventFilter(spin, _label_event(QEvent.Type.MouseButtonDblClick, 4.0)) is False


def test_a_slider_rejects_a_scale_that_collapses_its_track(qapp):
    with pytest.raises(ValueError):
        CompactSlider("Strength", 0.0, 100.0, 50.0, step=1.0, precision=0)


def test_first_drag_step_arms_zero_delay_and_skips_redundant_label_qss(qapp, monkeypatch):
    from negpy.desktop.view.widgets.sliders import _MAX_WAIT_MS

    slider = CompactSlider("Print Density", 0.0, 2.0, 1.0)
    qss_calls = []
    real_set_qss = slider.label.setStyleSheet
    monkeypatch.setattr(slider.label, "setStyleSheet", lambda s: (qss_calls.append(s), real_set_qss(s)))

    slider.slider.setValue(slider._to_int(1.1))
    assert slider.max_wait.interval() == 0
    slider.max_wait.timeout.emit()
    slider.max_wait.stop()

    slider.slider.setValue(slider._to_int(1.2))
    assert slider.max_wait.interval() == _MAX_WAIT_MS
    slider.slider.setValue(slider._to_int(1.3))
    # Once, as the name turns white.
    assert len(qss_calls) == 1
    slider.timer.stop()
    slider.max_wait.stop()


def test_a_sync_during_a_mirror_drag_does_not_swallow_its_commit(qapp):
    slider = CompactSlider("Density", 0.0, 2.0, 1.0)
    committed = MagicMock()
    slider.valueCommitted.connect(committed)

    slider.mirror_value(1.5, commit=False)
    slider.setValue(1.5)
    slider.mirror_value(1.5, commit=True)

    committed.assert_called_once_with(1.5)


def test_a_sync_during_a_label_scrub_does_not_swallow_its_commit(qapp):
    slider = CompactSlider("Density", 0.0, 2.0, 1.0)
    committed = MagicMock()
    slider.valueCommitted.connect(committed)

    slider.eventFilter(slider.label, _label_event(QEvent.Type.MouseButtonPress, 0.0))
    slider.eventFilter(slider.label, _label_event(QEvent.Type.MouseMove, 40.0))
    live = slider.value()
    slider.setValue(live)
    slider.eventFilter(slider.label, _label_event(QEvent.Type.MouseButtonRelease, 40.0))

    committed.assert_called_once_with(live)
