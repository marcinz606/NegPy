"""The canvas glides through mouse wheel notches, around the pointer, where one notch is a jump of 10%."""

from types import SimpleNamespace

import numpy as np
import pytest
from PyQt6.QtCore import QPoint, QPointF, Qt
from PyQt6.QtGui import QWheelEvent

from negpy.desktop.session import AppState
from negpy.desktop.view.canvas.widget import WHEEL_ZOOM_NOTCH, ImageCanvas

AT = QPointF(300.0, 100.0)


class _Clock:
    """Stands in for the glide's QElapsedTimer; now is in ms."""

    now = began = 0

    def start(self) -> None:
        self.began = self.now

    def nsecsElapsed(self) -> int:  # noqa: N802
        return (self.now - self.began) * 1_000_000


@pytest.fixture
def canvas(qapp):
    canvas = ImageCanvas(AppState())
    canvas.resize(800, 600)
    canvas._zoom_glide._clock = _Clock()
    yield canvas
    canvas._zoom_glide.stop()


def _wheel(canvas, notches: float, phase=Qt.ScrollPhase.NoScrollPhase, at=AT) -> None:
    none, plain = Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier
    canvas.wheelEvent(QWheelEvent(at, at, QPoint(), QPoint(0, round(-120 * notches)), none, plain, phase, False))


def _frames(canvas, count: int = 100, ms: int = 16) -> list:
    """(zoom, pan) at each of the next frames, at most until the glide ends."""
    seen, glide = [], canvas._zoom_glide
    while glide.running() and len(seen) < count:
        glide._clock.now += ms
        glide._step()
        seen.append((canvas.zoom_level, canvas.pan_offset.x(), canvas.pan_offset.y()))
    return seen


def _under(zoom: float, pan_x: float, pan_y: float) -> tuple:
    """What lies under the pointer, from the middle of the picture, in canvas sizes at fit."""
    return (AT.x() / 800 - 0.5 - pan_x) / zoom, (AT.y() / 600 - 0.5 - pan_y) / zoom


def test_a_notch_glides_around_the_pointer(canvas) -> None:
    canvas.set_zoom(2.0)
    before = _under(2.0, 0.0, 0.0)
    _wheel(canvas, 1)
    assert 1.02 < canvas.zoom_level / 2.0 < 1.04, "it starts in the frame of the notch, and nothing jumps"
    seen = [(canvas.zoom_level, canvas.pan_offset.x(), canvas.pan_offset.y()), *_frames(canvas)]
    zooms = [2.0] + [zoom for zoom, _x, _y in seen]
    assert zooms == sorted(zooms) and len(zooms) > 8 and zooms[-1] == pytest.approx(2.0 * WHEEL_ZOOM_NOTCH)
    assert max(b / a for a, b in zip(zooms, zooms[1:])) < 1.035
    assert all(_under(*frame) == pytest.approx(before) for frame in seen)


def test_an_even_spin_runs_evenly_and_ends_where_the_notches_add_up(canvas) -> None:
    canvas.set_zoom(1.5)
    zooms = [1.5]
    for notch in range(8):
        _wheel(canvas, 1)
        zooms += [canvas.zoom_level] if notch == 0 else []
        zooms += [zoom for zoom, _x, _y in _frames(canvas, count=4)]
    zooms += [zoom for zoom, _x, _y in _frames(canvas)]
    steps = np.diff(np.log(zooms))
    assert zooms[-1] == pytest.approx(1.5 * WHEEL_ZOOM_NOTCH**8)
    assert steps.min() >= 0 and np.abs(np.diff(steps)).max() < 0.4 * np.log(WHEEL_ZOOM_NOTCH)
    assert steps[12:28].min() > 0.5 * steps.max(), "it keeps its speed between the notches"


def test_zooming_out_to_the_whole_photo_moves_it_to_the_middle_on_the_way(canvas) -> None:
    canvas.set_zoom(1.09)
    canvas.pan_offset = QPointF(0.4, -0.3)
    _wheel(canvas, -1)
    seen = [(1.09, 0.4, -0.3), (canvas.zoom_level, canvas.pan_offset.x(), canvas.pan_offset.y()), *_frames(canvas)]
    assert seen[-1] == (pytest.approx(1.09 / WHEEL_ZOOM_NOTCH), 0.0, 0.0)
    assert max(abs(b[1] - a[1]) for a, b in zip(seen, seen[1:])) < 0.15, "not in one jump"


def test_whoever_else_sets_the_zoom_has_the_last_word(canvas) -> None:
    canvas.set_zoom(3.0)
    _wheel(canvas, 1)
    _frames(canvas, count=2)
    canvas.fit_to_window()
    assert _frames(canvas) == [] and canvas.zoom_level == 1.0
    _wheel(canvas, 1)
    assert _frames(canvas)[-1][0] == pytest.approx(WHEEL_ZOOM_NOTCH), "and the next notch counts from there"


@pytest.mark.parametrize(("notches", "phase"), [(0.25, Qt.ScrollPhase.NoScrollPhase), (1, Qt.ScrollPhase.ScrollUpdate)])
def test_small_steps_are_not_eased(canvas, notches, phase) -> None:
    """Of a trackpad or a finer wheel: a glide would only trail behind the fingers."""
    canvas.set_zoom(2.0)
    _wheel(canvas, 1)
    _wheel(canvas, notches, phase)
    assert not canvas._zoom_glide.running()
    assert canvas.zoom_level == pytest.approx(2.0 * WHEEL_ZOOM_NOTCH ** (1 + notches))


def test_the_wheel_stops_at_the_limits(canvas) -> None:
    canvas.set_zoom(canvas._zoom_max() / 1.05)
    for _ in range(3):
        _wheel(canvas, 1)
    assert _frames(canvas)[-1][0] == pytest.approx(canvas._zoom_max())
    _wheel(canvas, 1)
    assert not canvas._zoom_glide.running()


def _limited(canvas, zmax: float) -> None:
    canvas._zoom_max = lambda: zmax
    canvas.state.original_res = (4000, 6000)
    canvas.state.last_metrics["render_identity"] = ("photo", canvas.state.config)


def test_a_lower_limit_takes_the_view_back_around_its_middle(canvas) -> None:
    """The next photo is a smaller scan, or the window grows: 1600% is less of the fit view then."""
    _limited(canvas, 40.0)
    canvas.set_zoom(40.0)
    canvas.pan_offset = QPointF(8.0, -4.0)
    _limited(canvas, 10.0)
    canvas.limit_zoom()
    assert (canvas.zoom_level, canvas.pan_offset.x(), canvas.pan_offset.y()) == pytest.approx((10.0, 2.0, -1.0))
    canvas.set_zoom(9.0)
    canvas.limit_zoom()
    assert canvas.zoom_level == 9.0
    _wheel(canvas, 3)
    _limited(canvas, 9.9)
    canvas.limit_zoom()
    assert _frames(canvas) == [] and canvas.zoom_level < 9.9, "nor does a glide go past it"


@pytest.mark.parametrize("missing", ("print", "size"))
def test_the_limit_waits_for_the_print_of_the_photo(canvas, missing) -> None:
    """A photo that opens shows its small embedded picture first."""
    canvas.state.original_res = (4000, 6000)
    canvas._zoom_max = lambda: 40.0
    canvas.set_zoom(40.0)
    _limited(canvas, 10.0)
    if missing == "print":
        canvas.state.last_metrics.pop("render_identity")
    else:
        canvas.state.original_res = (0, 0)
    canvas.limit_zoom()
    assert canvas.zoom_level == 40.0


def test_from_past_the_limit_the_wheel_comes_back_step_by_step(canvas) -> None:
    canvas._zoom_max = lambda: 40.0
    canvas.set_zoom(40.0)
    canvas._zoom_max = lambda: 10.0
    _wheel(canvas, 1)
    assert not canvas._zoom_glide.running() and canvas.zoom_level == 40.0, "no further in"
    _wheel(canvas, -1)
    assert _frames(canvas)[-1][0] == pytest.approx(40.0 / WHEEL_ZOOM_NOTCH)
    canvas._apply_scale_at(0.5, AT)
    assert canvas.zoom_level == pytest.approx(20.0 / WHEEL_ZOOM_NOTCH), "and so does a pinch"


def test_a_window_of_another_size_keeps_the_limit(canvas) -> None:
    canvas._zoom_max = lambda: 40.0
    canvas.set_zoom(40.0)
    _limited(canvas, 20.0)
    canvas.show()
    canvas.resize(1600, 1200)
    assert canvas.zoom_level == 20.0


@pytest.mark.parametrize("sets", (lambda c: c.set_zoom(2.0), lambda c: c.zoom_to_percent(100.0), lambda c: c.clear()))
def test_a_glide_ends_where_the_zoom_is_set(canvas, sets) -> None:
    canvas._zoom_level_for_percent = lambda percent: percent / 40
    canvas.set_zoom(2.0)
    _wheel(canvas, 1)
    sets(canvas)
    assert not canvas._zoom_glide._timer.isActive()


def test_the_sharp_print_is_made_for_the_end_of_the_glide(canvas) -> None:
    """So that it is there when the picture comes to rest."""
    canvas.set_zoom(2.0)
    canvas.pan_offset = QPointF(0.1, 0.05)
    canvas.gpu_widget.place = SimpleNamespace(size=(800, 600), rect=(0, 0, 800, 600), frame_crop=(0.0, 0.0, 1.0, 1.0))
    asked = []
    canvas.gpu_widget.picture_on_canvas = lambda _w, _h, view=None: asked.append(view) or (0.0, 0.0, 800.0, 600.0)
    _wheel(canvas, 1)
    asked.clear()  # the largest zoom goes by the picture too
    for _ in range(3):
        canvas.part_in_view((8000, 6000))
        _frames(canvas, count=2)
    zoom, x, y = _frames(canvas)[-1]
    assert len(asked) == 3 and all(view == pytest.approx((zoom, x, y)) for view in asked)
    canvas.part_in_view((8000, 6000))
    assert asked[-1] is None, "at rest it is the view of the canvas"


@pytest.mark.parametrize(("hertz", "ms"), [(60, 16), (120, 8), (0, 16)])
def test_a_glide_draws_once_per_frame_of_the_screen(canvas, hertz, ms) -> None:
    canvas.screen, caps = lambda: SimpleNamespace(refreshRate=lambda: hertz), []
    canvas.gpu_widget.canvas.set_update_mode = lambda mode, max_fps: caps.append((mode, max_fps))
    _wheel(canvas, 1)
    assert canvas._zoom_glide._timer.interval() == ms
    assert caps == [("ondemand", hertz or 60)]
