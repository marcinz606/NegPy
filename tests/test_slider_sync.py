"""A slider moved without its handle held (wheel steps, arrow keys, a press beside the handle)
against the syncs that land while its newest value still waits in its timers."""

import time
from dataclasses import replace
from functools import partial
from unittest.mock import MagicMock

import numpy as np
import pytest
from conftest import FakeController
from PyQt6 import sip
from PyQt6.QtCore import QEvent, QObject, QPoint, QPointF, Qt, pyqtSignal
from PyQt6.QtGui import QKeyEvent, QMouseEvent, QWheelEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from negpy.desktop.controller import AppController
from negpy.desktop.session import DesktopSessionManager
from negpy.desktop.settings_catalog import rows_for_fields
from negpy.desktop.targets_page import TargetsPage
from negpy.desktop.view.sidebar.basic import BasicSidebar
from negpy.desktop.view.sidebar.controls_panel import ControlsPanel
from negpy.desktop.view.sidebar.targets import TargetsCard
from negpy.desktop.view.widgets.command_palette import _drive, make_entry
from negpy.desktop.view.widgets.crosstalk_editor_dialog import CrosstalkEditorDialog
from negpy.desktop.view.widgets.half_frame_dialog import HalfFrameDialog
from negpy.desktop.view.widgets.sliders import BaseSlider, CompactSlider, HueSlider, clone_slider
from negpy.domain.models import WorkspaceConfig
from negpy.features.local.models import LocalMask
from negpy.infrastructure.storage.repository import StorageRepository

_NONE = Qt.KeyboardModifier.NoModifier


def _waiting() -> BaseSlider | None:
    """The slider whose newest value has not gone out yet."""
    slider = BaseSlider._in_hand()
    return slider if slider is not None and slider.max_wait.isActive() else None


def _let_timers_run() -> None:
    """Runs the event loop until the slider moved last has nothing left to send."""
    slider, end = BaseSlider._in_hand(), time.monotonic() + 5.0
    while slider is not None and (slider.timer.isActive() or slider.max_wait.isActive()):
        assert time.monotonic() < end
        QTest.qWait(1)


class _Signals(QObject):
    config_updated = pyqtSignal()
    image_updated = pyqtSignal()


class _App:
    """The cards and the Basic tab on a real session, with no renderer: `render_lands` stands in for one."""

    def __init__(self, folder):
        self.folder, self.opened = folder, 0
        repo = StorageRepository(str(folder / "edits.db"), str(folder / "settings.db"))
        repo.initialize()
        self.repo, self.signals = repo, _Signals()
        self.session = DesktopSessionManager(repo)
        self.state = self.session.state
        ctl = FakeController(repo)
        ctl.session, ctl.state = self.session, self.state
        ctl.config_updated, ctl.image_updated = self.signals.config_updated, self.signals.image_updated
        ctl.active_diptych = lambda: None
        ctl.apply_config = lambda config, persist=False, readback_metrics=True: self.session.update_config(config, persist=persist)
        ctl.set_roll_default = self._set_roll_default
        for name in ("select_local_mask", "update_selected_local_mask"):
            setattr(ctl, name, partial(getattr(AppController, name), ctl))
        self.controller = ctl
        self.session.state_changed.connect(self.signals.config_updated)
        self.cards = ControlsPanel(ctl)
        self.basic = BasicSidebar(ctl, self.cards)
        self.tone = self.cards.tone_sidebar

    def _set_roll_default(self, _card, persist=True, readback_metrics=True, **changes) -> None:
        config = self.state.config
        self.session.update_config(replace(config, process=replace(config.process, **changes)), persist=persist)

    def open_two_photos(self) -> None:
        self.opened += 1
        self.a, self.b = f"a{self.opened}", f"b{self.opened}"
        self.state.uploaded_files = [{"name": n, "path": str(self.folder / n), "hash": n} for n in (self.a, self.b)]
        self.session.asset_model.refresh()
        for photo in (self.a, self.b):
            self.repo.save_file_settings(photo, WorkspaceConfig())
        self.session.select_file(0)
        self.panels_sync()

    def panels_sync(self) -> None:
        """The sync that follows a change of the edit, without its debounce."""
        self.cards._sync_debounce.stop()
        self.cards._sync_all_sidebars()

    def settle(self) -> None:
        _let_timers_run()
        self.panels_sync()

    @property
    def exposure(self):
        return self.state.config.exposure

    def saved(self, photo: str):
        return self.repo.load_file_settings(photo).exposure

    def render_lands(self) -> None:
        self.signals.image_updated.emit()

    def slider(self, where: str, name: str = "density_slider") -> CompactSlider:
        src = getattr(self.tone, name)
        return src if where == "card" else next(clone for clone, s in self.basic._mirrors if s is src)


@pytest.fixture(scope="module")
def panels(qapp, tmp_path_factory):
    others = QApplication.topLevelWidgets()
    app = _App(tmp_path_factory.mktemp("sync"))
    yield app
    app.cards._sync_debounce.stop()
    # The cards have no parent here, and a window left over crashes PyQt when the process ends.
    for window in QApplication.topLevelWidgets():
        if not sip.isdeleted(window) and sip.ispyowned(window) and window not in others:
            sip.delete(window)
    app.repo.close()


@pytest.fixture
def app(panels):
    panels.open_two_photos()
    yield panels
    panels.settle()


def _mouse(widget, kind, x: float, y: float) -> None:
    pos = QPointF(x, y)
    held = Qt.MouseButton.NoButton if kind == QEvent.Type.MouseButtonRelease else Qt.MouseButton.LeftButton
    QApplication.sendEvent(widget, QMouseEvent(kind, pos, pos, Qt.MouseButton.LeftButton, held, _NONE))


class _Track:
    def __init__(self, slider):
        self.slider = slider
        slider.slider.setSliderDown(True)

    def move(self) -> None:
        self.slider.slider.setValue(self.slider.slider.value() + 5)

    def release(self) -> None:
        self.slider.slider.setSliderDown(False)


class _Wheel:
    def __init__(self, slider):
        self.slider = slider
        slider.slider.hasFocus = lambda: True

    def move(self, angle: int = 120) -> None:
        pos = QPointF(self.slider.slider.rect().center())
        event = QWheelEvent(pos, pos, QPoint(), QPoint(0, angle), Qt.MouseButton.NoButton, _NONE, Qt.ScrollPhase.NoScrollPhase, False)
        QApplication.sendEvent(self.slider.slider, event)


class _Arrow:
    def __init__(self, slider):
        self.slider = slider

    def move(self) -> None:
        QApplication.sendEvent(self.slider.slider, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Right, _NONE))


class _HeldStep:
    """A press beside the handle: it steps at once, and again while it is held."""

    def __init__(self, slider):
        self.slider, self.pressed = slider, False

    def move(self) -> None:
        bar = self.slider.slider
        if self.pressed:
            bar._on_repeat()
        else:
            self.pressed = True
            bar.press_at(bar._handle_x() + bar.HEIGHT, _NONE)
        bar._repeat.stop()  # the tests time the repeats

    def release(self) -> None:
        self.slider.slider.release()


_GESTURES = pytest.mark.parametrize("gesture", [_Wheel, _Arrow, _HeldStep])


def _step(hand) -> float:
    """One move that goes out to the edit."""
    before = hand.slider.value()
    hand.move()
    _let_timers_run()
    assert hand.slider.value() != before and _waiting() is None
    return hand.slider.value()


def _move_that_waits(hand) -> float:
    before = hand.slider.value()
    hand.move()
    assert hand.slider.value() != before and _waiting() is hand.slider
    return hand.slider.value()


# What a render measured, so that Auto Density and Auto Grade shift what the Tone sliders show.
_METERS = {"metered_anchor": 0.4321, "norm_density_range": 1.1, "textural_range": 0.8}


@_GESTURES
@pytest.mark.parametrize("where", ["card", "mirror"])
@pytest.mark.parametrize("sync", ["render", "panels"])
@pytest.mark.parametrize("meters", [{}, _METERS], ids=["plain", "auto"])
def test_a_sync_keeps_the_value_that_waits(app, gesture, where, sync, meters):
    app.state.auto_meters[app.a] = meters
    app.render_lands()
    slider = app.slider(where)
    hand = gesture(slider)
    for _ in range(3):  # the first value waits with none sent before it
        newest = _move_that_waits(hand)
        app.render_lands() if sync == "render" else app.panels_sync()
        assert slider.value() == newest
        _let_timers_run()
        assert slider.value() == app.tone.density_slider.value() == newest
    app.render_lands()
    assert slider.value() == app.tone.density_slider.value() == newest


@pytest.mark.parametrize("where", ["card", "mirror"])
@pytest.mark.parametrize("sync", ["render", "panels"])
@pytest.mark.parametrize("meters", [{}, _METERS], ids=["plain", "auto"])
def test_a_slow_scroll_adds_up_over_the_syncs(app, where, sync, meters):
    """An event of a slow trackpad scroll moves the track by a tenth of the smallest Grade that shows."""
    app.state.auto_meters[app.a] = meters
    app.render_lands()
    grade = app.slider(where, "grade_slider")
    start, hand = grade.value(), _Wheel(grade)
    for _ in range(40):
        hand.move(4)
        _let_timers_run()
        app.render_lands() if sync == "render" else app.panels_sync()
    assert abs(grade.value() - start) == 4.0 and grade.value() == app.tone.grade_slider.value()


@pytest.mark.parametrize("where", ["card", "mirror"])
def test_a_held_step_saves_its_last_value_after_a_render_lands_before_the_release(app, where):
    slider = app.slider(where)
    commits = []
    app.tone.density_slider.valueCommitted.connect(commits.append)
    hand = _HeldStep(slider)
    _step(hand)
    newest = _move_that_waits(hand)
    app.render_lands()
    hand.release()
    assert commits == [newest]
    assert app.exposure.density == app.saved(app.a).density == newest

    # The next gesture starts from the saved value, which no live step sent.
    hand = _HeldStep(slider)
    newest = _move_that_waits(hand)
    app.render_lands()
    hand.release()
    assert commits[1:] == [newest] and app.saved(app.a).density == newest


@_GESTURES
@pytest.mark.parametrize("sent", [False, True])
@pytest.mark.parametrize("where", ["card", "mirror"])
@pytest.mark.parametrize("same", [False, True])
def test_a_file_switch_takes_no_value_along(app, gesture, sent, where, same):
    """The value that waits stays with the photo it was made on, also where the next photo holds the known value."""
    hand = gesture(app.slider(where))
    if sent:
        _step(hand)
    theirs = app.exposure.density if same else 1.7
    config = app.state.config
    app.repo.save_file_settings(app.b, replace(config, exposure=replace(config.exposure, density=theirs)))
    newest = _move_that_waits(hand)

    app.session.select_file(1)
    app.settle()

    assert app.saved(app.a).density == newest
    assert app.exposure.density == app.saved(app.b).density == theirs
    assert hand.slider.value() == app.tone.density_slider.value() == theirs


@_GESTURES
@pytest.mark.parametrize("sent", [False, True])
def test_undo_takes_back_the_value_that_waits_and_redo_returns_it(app, gesture, sent):
    start = app.exposure.density
    hand = gesture(app.slider("card"))
    if sent:
        _step(hand)
    newest = _move_that_waits(hand)

    app.session.undo()
    app.settle()
    assert app.exposure.density == hand.slider.value() == start

    app.session.redo()
    app.settle()
    assert app.exposure.density == hand.slider.value() == newest


@pytest.mark.parametrize("gesture", [_Track, _HeldStep])
@pytest.mark.parametrize("where", ["card", "mirror"])
@pytest.mark.parametrize("waits", [False, True])
def test_a_slider_held_over_a_file_switch_lets_go_of_it(app, gesture, where, waits):
    """The release comes after the switch, and before or after the panels show the next photo."""
    config = app.state.config
    app.repo.save_file_settings(app.b, replace(config, exposure=replace(config.exposure, density=1.7)))
    hand = gesture(app.slider(where))
    newest = _step(hand)
    if waits:
        newest = _move_that_waits(hand)

    app.session.select_file(1)
    hand.release()
    app.settle()

    assert app.saved(app.a).density == newest
    assert app.exposure.density == app.saved(app.b).density == hand.slider.value() == 1.7


@pytest.mark.parametrize("grab", ["track", "above the track"])
def test_a_drag_that_goes_on_after_a_file_switch_leaves_the_next_photo_alone(app, grab):
    """By mouse events, because Qt goes on with its own drag of the track."""
    slider = app.slider("card")
    slider.resize(400, 30)
    slider.layout().activate()
    track = slider.slider.geometry()
    x = track.width() / 2
    widget, x, y = {
        "track": (slider.slider, x, track.height() / 2),
        "above the track": (slider, track.left() + x, track.top() - 3.0),
    }[grab]
    _mouse(widget, QEvent.Type.MouseButtonPress, x, y)
    _mouse(widget, QEvent.Type.MouseMove, x + 20.0, y)
    _let_timers_run()
    newest = slider.value()
    assert newest != 1.0

    app.session.select_file(1)
    _mouse(widget, QEvent.Type.MouseMove, x + 50.0, y)
    _mouse(widget, QEvent.Type.MouseButtonRelease, x + 50.0, y)
    app.settle()
    assert app.saved(app.a).density == newest
    assert app.exposure.density == app.saved(app.b).density == slider.value() == 1.0


@pytest.mark.parametrize("gesture", [_Track, _HeldStep])
@pytest.mark.parametrize("waits", [False, True])
def test_a_slider_held_over_an_undo_does_not_redo_it(app, gesture, waits):
    start = app.exposure.density
    hand = gesture(app.slider("card"))
    newest = _step(hand)
    if waits:
        newest = _move_that_waits(hand)

    app.session.undo()
    hand.release()
    app.settle()
    assert app.exposure.density == hand.slider.value() == start

    app.session.redo()
    app.settle()
    assert app.exposure.density == hand.slider.value() == newest


def test_a_step_held_over_a_file_switch_stops_repeating(app):
    slider = app.slider("card")
    bar = slider.slider
    bar.press_at(bar._handle_x() + bar.HEIGHT, _NONE)
    assert bar._repeat.isActive() and slider.value() != 1.0
    app.session.select_file(1)
    app.settle()
    bar.drag_to(bar._handle_x() + 200.0, _NONE)  # the button is still down
    assert not bar._repeat.isActive() and not bar.isSliderDown()
    assert slider.value() == app.exposure.density == 1.0


def _preset(app) -> None:
    config = app.state.config
    preset = replace(config, exposure=replace(config.exposure, density=0.5))
    app.session.apply_preset_fields(preset, rows_for_fields(["density"]))
    app.session.state_changed.emit()


@_GESTURES
@pytest.mark.parametrize("where", ["card", "mirror"])
@pytest.mark.parametrize(
    "change, left",
    [
        (lambda app: app.session.reset_section("exposure"), 1.0),
        (lambda app: app.session.reset_settings(), 1.0),
        (lambda app: app.cards._reset_tone_fields(), 1.0),
        (_preset, 0.5),
    ],
    ids=["section", "photo", "card", "preset"],
)
def test_a_reset_or_a_preset_replaces_the_value_that_waits(app, gesture, where, change, left):
    hand = gesture(app.slider(where))
    _step(hand)
    _move_that_waits(hand)
    change(app)
    app.settle()
    assert app.exposure.density == hand.slider.value() == app.tone.density_slider.value() == left


@_GESTURES
def test_a_preset_replaces_a_first_step_that_waits(app, gesture):
    hand = gesture(app.slider("card"))
    _move_that_waits(hand)
    _preset(app)
    app.settle()
    assert app.exposure.density == hand.slider.value() == 0.5


@pytest.mark.parametrize("gesture", [_Wheel, _Arrow])
@pytest.mark.parametrize("where", ["card", "mirror"])
@pytest.mark.parametrize(
    "change, left",
    [
        (lambda app: app.session.select_file(1), 1.0),
        (lambda app: app.session.undo(), 1.0),
        (lambda app: app.session.reset_section("exposure"), 1.0),
        (_preset, 0.5),
    ],
    ids=["file switch", "undo", "reset", "preset"],
)
def test_steps_that_go_on_after_a_change_count_from_the_new_value(app, gesture, where, change, left):
    """As a trackpad's momentum does. The change lands between two steps, so no value waits."""
    hand = gesture(app.slider(where))
    size = _step(hand) - 1.0
    _step(hand)
    change(app)
    assert hand.slider.value() == left
    assert _step(hand) == pytest.approx(left + size)
    assert app.exposure.density == hand.slider.value()


def test_a_reset_that_moves_a_choice_replaces_the_value_that_waits(app):
    """A choice moved by a sync sends nothing. This card syncs before the slider's own."""
    app.cards.altproc_sidebar.mode_btn.setCurrentIndex(1)
    app.panels_sync()
    hand = _Wheel(app.cards.finish_sidebar.vignette_burn_slider)
    _step(hand)
    _move_that_waits(hand)
    app.session.reset_settings()
    app.settle()
    assert app.cards.altproc_sidebar.mode_btn.currentIndex() == 0
    assert app.state.config.finish.vignette_stops == hand.slider.value() == 0.0


@pytest.mark.parametrize("gesture", [_Track, _Wheel, _Arrow, _HeldStep])
@pytest.mark.parametrize("where", ["card", "mirror"])
def test_a_gesture_alone_syncs_the_panels_only_after_it(app, gesture, where, monkeypatch):
    """A full sync takes long enough to slow a drag down."""
    syncs, changes = [], []
    monkeypatch.setattr(app.cards, "_sync_all_sidebars", lambda: syncs.append(1))
    app.signals.config_updated.connect(lambda: changes.append(1))
    hand = gesture(app.slider(where))
    for _ in range(3):
        _move_that_waits(hand)
        if gesture is _Track:  # as when a render lands that found another crop
            app.signals.config_updated.emit()
        _let_timers_run()
    if gesture is _Track:
        app.signals.config_updated.emit()
    if hasattr(hand, "release"):
        hand.release()
    assert len(changes) >= 3 and not syncs


def test_only_the_first_change_after_a_step_syncs_the_panels_at_once(app, monkeypatch):
    _step(_Wheel(app.slider("card")))
    syncs, sync = [], app.cards._sync_all_sidebars
    monkeypatch.setattr(app.cards, "_sync_all_sidebars", lambda: (syncs.append(1), sync()))
    for _ in range(3):
        app.signals.config_updated.emit()
    assert syncs == [1]


@_GESTURES
def test_a_reset_of_another_card_keeps_the_value_that_waits(app, gesture):
    hand = gesture(app.slider("card"))
    _step(hand)
    newest = _move_that_waits(hand)
    app.session.reset_section("lab")
    app.settle()
    assert app.exposure.density == hand.slider.value() == newest


@_GESTURES
def test_a_value_that_waits_stays_on_the_channel_it_was_made_on(app, gesture):
    paper = app.cards.paper_sidebar
    paper.ch_btn.setCurrentIndex(0)
    hand = gesture(paper.toe_slider)
    newest = _move_that_waits(hand)
    paper.ch_btn.setCurrentIndex(1)
    app.settle()
    assert (app.exposure.toe, app.exposure.toe_trim_red, hand.slider.value()) == (newest, 0.0, 0.0)


@pytest.mark.parametrize("gesture", [_Track, _HeldStep])
def test_a_drag_in_find_goes_on_when_its_first_step_turns_the_page(app, gesture):
    paper = app.cards.paper_sidebar
    paper.ch_btn.setCurrentIndex(0)
    entry = make_entry("slider", "Toe (Red)", "", paper.toe_slider, (paper.ch_btn, 1))
    row = clone_slider(paper.toe_slider)
    row.valueChanged.connect(lambda v: _drive(entry, v, commit=False))
    row.valueCommitted.connect(lambda v: _drive(entry, v, commit=True))
    hand = gesture(row)
    for _ in range(3):
        newest = _step(hand)
    hand.release()
    app.settle()
    sip.delete(row)
    assert paper.ch_btn.currentIndex() == 1
    assert (app.exposure.toe, app.exposure.toe_trim_red) == (0.0, newest) and app.saved(app.a).toe_trim_red == newest
    app.session.undo()
    assert app.exposure.toe_trim_red == 0.0


@_GESTURES
@pytest.mark.parametrize("sent", [False, True])
@pytest.mark.parametrize("theirs", [0.0, 0.7])
def test_a_value_that_waits_stays_on_the_mask_it_was_made_on(app, gesture, sent, theirs):
    config = app.state.config
    masks = (
        LocalMask(vertices=((0.1, 0.1), (0.4, 0.1), (0.4, 0.4))),
        LocalMask(vertices=((0.5, 0.5), (0.9, 0.5), (0.9, 0.9)), stops=theirs),
    )
    app.session.update_config(replace(config, local=replace(config.local, masks=masks)), persist=True)
    app.state.local_selected_mask = 0
    app.panels_sync()
    hand = gesture(app.cards.local_sidebar.burn_slider)
    if sent:
        _step(hand)
    newest = _move_that_waits(hand)
    app.controller.select_local_mask(1)
    app.settle()
    assert [m.stops for m in app.state.config.local.masks] == [newest, theirs]
    assert hand.slider.value() == theirs


def test_a_preview_that_waits_in_the_crosstalk_editor_reaches_no_photo(app):
    fields = ("crosstalk_matrix", "crosstalk_strength", "crosstalk_process")
    before = {f: getattr(app.state.config.process, f) for f in fields}
    sensor = app.cards.sensor_sidebar
    sensor._open_crosstalk_editor()
    strength = sensor._crosstalk_dialog.preview_strength_slider
    strength.slider.setValue(90)
    _let_timers_run()
    assert app.state.config.process.crosstalk_strength == 0.9
    strength.slider.setValue(80)
    assert _waiting() is strength

    app.session.select_file(1)
    app.settle()
    for process in (app.repo.load_file_settings(app.a).process, app.state.config.process):
        assert {f: getattr(process, f) for f in fields} == before


def _half_frame_dialog():
    dlg = HalfFrameDialog(np.zeros((32, 48, 3), dtype=np.uint8))
    return dlg, dlg._gutter_slider, dlg._on_reset


def _crosstalk_dialog():
    dlg = CrosstalkEditorDialog("", 1.0)
    plain = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    dlg._set_grid(plain)
    return dlg, dlg._cells[0][1], lambda: dlg._set_grid(plain)


@pytest.mark.parametrize("dialog", [_half_frame_dialog, _crosstalk_dialog])
def test_a_dialogs_reset_replaces_a_first_step_that_waits(qapp, dialog):
    """The slider goes back to the value it already had, which from a sync would be an echo."""
    dlg, slider, reset = dialog()
    start, sent = slider.value(), []
    slider.valueChanged.connect(sent.append)
    slider.slider.setValue(slider.slider.value() + 5)
    assert _waiting() is slider and slider.value() != start
    reset()
    _let_timers_run()
    assert slider.value() == start and not sent
    sip.delete(dlg)


def test_a_restore_of_the_targets_comes_after_a_first_step_that_waits(qapp):
    """So Undo brings the step back, and it does not come by itself."""
    page = TargetsPage(MagicMock(frames=[]), ())
    card = TargetsCard(page)
    slider = card.sliders["anchor_target_density"]
    start = slider.value()
    slider.slider.setValue(slider.slider.value() + 5)
    stepped = slider.value()
    assert _waiting() is slider and stepped != start
    page.restore_defaults()
    _let_timers_run()
    assert slider.value() == page.values["anchor_target_density"] == start
    page.undo()
    assert slider.value() == page.values["anchor_target_density"] == pytest.approx(stepped)
    page.close(keep=False)
    sip.delete(card)


def test_an_outside_value_ends_the_gesture(qapp):
    """It is not sent back rounded, and the next gesture may stop on a value of the last one."""
    slider = CompactSlider("Density", 0.0, 2.0, 1.0)
    sent = []
    slider.valueChanged.connect(sent.append)
    slider.slider.setValue(120)
    slider.max_wait.timeout.emit()
    slider.slider.setValue(130)
    slider.setValue(0.123456)
    assert _waiting() is None
    _let_timers_run()
    assert sent == [1.2] and slider.value() == 0.12

    slider.slider.setValue(120)
    slider.timer.timeout.emit()
    assert sent == [1.2, 1.2]


def test_a_sync_off_by_a_float_error_is_still_the_known_value(qapp):
    """An auto's offset is added when a value is stored and taken off when it is shown."""
    slider = CompactSlider("Density", 0.0, 2.0, 1.0)
    slider.slider.setValue(120)
    slider.max_wait.timeout.emit()
    slider.slider.setValue(130)
    slider.setValue(1.2 + 1e-12)
    assert slider.value() == 1.3


def test_the_hue_handle_keeps_the_color_of_the_value_that_waits(qapp):
    slider = HueSlider("Hue")
    slider.slider.setValue(120)
    color = slider.slider.handle_color
    slider.setValue(0.0)
    assert (slider.value(), slider.slider.handle_color) == (120.0, color)


@pytest.mark.parametrize("end", [sip.delete, lambda slider: vars(slider).clear()], ids=["by Qt", "by the collector"])
def test_a_deleted_slider_holds_no_value(qapp, end):
    slider = CompactSlider("Density", 0.0, 2.0, 1.0)
    slider.slider.setValue(slider._to_int(1.2))
    assert _waiting() is slider
    end(slider)
    assert _waiting() is None
    BaseSlider.end_gesture()
