"""A crop on a photo turned by Fine Rotation never holds film the photo does not have."""

from dataclasses import replace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PyQt6.QtCore import QEvent, QPointF, QRectF, Qt
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtWidgets import QWidget

import negpy.desktop.workers.render as render_workers
from negpy.desktop.controller import AppController
from negpy.desktop.session import AppState, DesktopSessionManager, ToolMode
from negpy.desktop.view.canvas.overlay import CanvasOverlay
from negpy.desktop.view.sidebar.controls_panel import ControlsPanel
from negpy.desktop.view.sidebar.geometry import GeometrySidebar
from negpy.desktop.workers.render import BatchAutoCropInput, BatchAutoCropTask, BatchAutoCropWorker
from negpy.domain.interfaces import PipelineContext
from negpy.domain.models import WorkspaceConfig
from negpy.features.geometry.batch_autocrop import CropEvidence, ResolvedCrop
from negpy.features.geometry.logic import (
    autocrop_detection_key,
    fit_crop_to_photo,
    resize_crop_on_photo,
    rotate_geometry_and_analysis,
    slide_crop_on_photo,
    toggle_flip,
    turned_crop,
)
from negpy.features.geometry.models import GeometryConfig, with_auto_crop
from negpy.features.geometry.processor import GeometryProcessor
from negpy.kernel.system.config import render_scale_factor
from negpy.services.rendering.image_processor import _resolve_armed_autocrop

_SHAPE = (400, 600)
_WIDE = (0.05, 0.05, 0.95, 0.95)

_WARPS = [
    {"fine_rotation": 2.0},
    {"fine_rotation": -9.0},
    {"fine_rotation": 45.0},
    {"fine_rotation": 6.0, "rotation": 1},
    {"fine_rotation": -6.0, "rotation": 3, "flip_horizontal": True},
    {"fine_rotation": 6.0, "converge_v": 12.0, "converge_h": -8.0},
    {"fine_rotation": 6.0, "distortion_k1": 0.1},
    {"fine_rotation": -6.0, "distortion_k1": -0.1, "converge_v": -10.0},
    {"fine_rotation": 6.0, "autocrop_offset": -20},
    {"converge_v": 12.0},
    {"converge_h": -8.0},
]


def _positions(shape=_SHAPE) -> np.ndarray:
    """A photo whose pixels are their own coordinates. The warps repeat the outermost pixel past its edges."""
    y, x = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float32)
    return np.ascontiguousarray(np.stack([x, y, x], axis=-1))


def _on_photo(rect, geometry: GeometryConfig, shape=_SHAPE) -> bool:
    context = PipelineContext(scale_factor=render_scale_factor(shape), original_size=(shape[1], shape[0]), process_mode="C41")
    out = GeometryProcessor(replace(geometry, crop_rect=rect, crop_from_auto=False)).process(_positions(shape), context)
    y1, y2, x1, x2 = context.active_roi
    x, y = out[y1:y2, x1:x2, 0], out[y1:y2, x1:x2, 1]
    return bool(x.min() > 0 and y.min() > 0 and x.max() < shape[1] - 1 and y.max() < shape[0] - 1)


def _ratio(rect) -> float:
    return (rect[2] - rect[0]) / (rect[3] - rect[1])


# --- the math ---


@pytest.mark.parametrize("warp", _WARPS, ids=str)
@pytest.mark.parametrize("rect", [_WIDE, (0.0, 0.0, 1.0, 1.0), (0.0, 0.0, 0.3, 0.3), (0.5, 0.1, 1.0, 0.6)], ids=str)
def test_a_fitted_crop_holds_only_the_photo_in_its_own_shape(rect, warp):
    geometry = GeometryConfig(**warp)
    assert not _on_photo((0.0, 0.0, 1.0, 1.0), geometry)

    fitted = fit_crop_to_photo(rect, _SHAPE, geometry)

    assert _on_photo(fitted, geometry)
    assert _ratio(fitted) == pytest.approx(_ratio(rect))
    assert fitted[2] - fitted[0] <= rect[2] - rect[0] + 1e-9


def test_a_crop_the_photo_covers_is_left_alone():
    inner = (0.3, 0.3, 0.7, 0.7)
    assert fit_crop_to_photo(inner, _SHAPE, GeometryConfig(fine_rotation=10.0)) is inner
    # Distortion alone scales to fill the frame, so it leaves no edge to stay clear of.
    for geometry in (GeometryConfig(), GeometryConfig(distortion_k1=0.1)):
        assert fit_crop_to_photo(_WIDE, _SHAPE, geometry) is _WIDE
        assert slide_crop_on_photo(_WIDE, _SHAPE, geometry) is _WIDE
        assert resize_crop_on_photo(_WIDE, (2, 3), False, _SHAPE, geometry) is _WIDE


@pytest.mark.parametrize("warp", _WARPS, ids=str)
@pytest.mark.parametrize(
    ("sides", "keep_ratio"),
    [(sides, ratio) for sides in ((0, 1), (2, 1), (2, 3), (0, 1, 2, 3)) for ratio in (False, True)] + [((0,), False), ((3,), False)],
    ids=str,
)
def test_a_resized_crop_is_the_nearest_box_on_the_photo(sides, keep_ratio, warp):
    """Moved only at the dragged sides, in its shape with a ratio, and no closer box is on the photo."""
    geometry, size = GeometryConfig(**warp), np.tile(_SHAPE[::-1], 2)
    asked = tuple(edge if i in sides else rest for i, (edge, rest) in enumerate(zip((0.0, 0.0, 1.0, 1.0), (0.4, 0.4, 0.6, 0.6))))

    got = resize_crop_on_photo(asked, sides, keep_ratio, _SHAPE, geometry)

    assert _on_photo(got, geometry)
    assert [got[i] for i in range(4) if i not in sides] == pytest.approx([asked[i] for i in range(4) if i not in sides])
    if keep_ratio:
        assert _ratio(got) == pytest.approx(_ratio(asked))
        return
    away = np.linalg.norm((np.array(got) - asked) * size)
    for step in np.random.default_rng(0).normal(0.0, 0.03, (200, len(sides))):
        other = np.array(got)
        other[list(sides)] += step
        if np.linalg.norm((other - asked) * size) < away - 0.5 and other.min() >= 0.0 and other.max() <= 1.0:
            assert resize_crop_on_photo(tuple(other), (0, 1, 2, 3), False, _SHAPE, geometry) != tuple(other)


@pytest.mark.parametrize("keep_ratio", [False, True])
def test_a_resize_lets_go_of_a_corner_that_is_off_the_photo(keep_ratio):
    geometry = GeometryConfig(fine_rotation=8.0)
    got = resize_crop_on_photo((0.02, 0.02, 0.9, 0.8), (2, 3), keep_ratio, _SHAPE, geometry)
    assert _on_photo(got, geometry)
    assert got[2] - got[0] > 0.7 and got[3] - got[1] > 0.6


@pytest.mark.parametrize("keep_ratio", [False, True])
def test_a_resize_lets_go_of_a_corner_on_the_photo_edge(keep_ratio):
    """The box cannot grow at all from there, so it leaves the corner behind."""
    geometry = GeometryConfig(fine_rotation=-8.0)
    top = resize_crop_on_photo((0.55, 0.0, 0.55 + 1e-6, 0.5), (1,), False, _SHAPE, geometry)[1]
    got = resize_crop_on_photo((0.55, top + 1e-4, 0.95, top + 0.4), (2, 3), keep_ratio, _SHAPE, geometry)
    assert _on_photo(got, geometry)
    assert got[2] - got[0] > 0.3 and got[3] - got[1] > 0.25


@pytest.mark.parametrize("angle", [-30.0, -8.0, 8.0, 30.0])
def test_a_flat_crop_pulled_far_outward_keeps_its_size(angle):
    geometry = GeometryConfig(fine_rotation=angle)
    start = fit_crop_to_photo((0.5, 0.08, 0.8, 0.13), _SHAPE, geometry)
    wide, high = start[2] - start[0], start[3] - start[1]
    for sides, corner in (((0, 1), (0.0, 0.0)), ((2, 1), (1.0, 0.0)), ((0, 3), (0.0, 1.0)), ((2, 3), (1.0, 1.0))):
        asked = list(start)
        asked[sides[0]], asked[sides[1]] = corner
        got = resize_crop_on_photo(tuple(asked), sides, False, _SHAPE, geometry, start)
        assert _on_photo(got, geometry)
        assert got[2] - got[0] > wide - 1e-6 and got[3] - got[1] > high - 1e-6
        assert [got[i] for i in range(4) if i not in sides] == pytest.approx([start[i] for i in range(4) if i not in sides])


def test_a_flat_crop_drawn_from_an_empty_corner_keeps_a_height():
    geometry = GeometryConfig(fine_rotation=30.0)
    for asked in ((0.0, 0.0, 0.9, 0.16), (0.1, 0.0, 1.0, 0.16), (0.0, 0.84, 0.9, 1.0), (0.1, 0.84, 1.0, 1.0)):
        got = resize_crop_on_photo(asked, (0, 1, 2, 3), False, _SHAPE, geometry)
        assert _on_photo(got, geometry)
        assert got[2] - got[0] > 0.2 and got[3] - got[1] > 0.03


def test_a_box_beside_the_photo_has_no_area():
    x1, y1, x2, y2 = resize_crop_on_photo((0.0, 0.0, 0.02, 0.03), (0, 1, 2, 3), False, _SHAPE, GeometryConfig(fine_rotation=20.0))
    assert 0.0 <= x2 - x1 < 1e-6 or 0.0 <= y2 - y1 < 1e-6
    assert x2 - x1 > -1e-9 and y2 - y1 > -1e-9


@pytest.mark.parametrize("tilt", [{"converge_v": 10.0}, {"converge_h": -10.0}], ids=str)
def test_the_first_step_of_a_turn_on_a_tilted_photo_does_not_jump(tilt):
    drawn = (0.02, 0.02, 0.98, 0.98)
    straight, turned = (fit_crop_to_photo(drawn, _SHAPE, GeometryConfig(fine_rotation=a, **tilt)) for a in (0.0, 0.01))
    assert straight != drawn
    assert turned == pytest.approx(straight, abs=5e-4)


def test_a_crop_shrinks_about_its_own_center():
    rect = (0.05, 0.1, 0.75, 0.9)
    fitted = fit_crop_to_photo(rect, _SHAPE, GeometryConfig(fine_rotation=12.0))
    assert fitted[2] - fitted[0] < rect[2] - rect[0]
    assert (fitted[0] + fitted[2], fitted[1] + fitted[3]) == pytest.approx((0.8, 1.0))


def test_a_corner_crop_moves_onto_the_photo_and_does_not_vanish():
    rect, geometry = (0.0, 0.0, 0.2, 0.2), GeometryConfig(fine_rotation=12.0)
    fitted = fit_crop_to_photo(rect, _SHAPE, geometry)
    assert _on_photo(fitted, geometry)
    assert fitted[2] - fitted[0] > 0.6 * 0.2


# --- every way to turn the picture ---


@pytest.fixture
def ctl(qapp):
    session = MagicMock(spec=DesktopSessionManager)
    session.state = AppState()
    session.repo = MagicMock()
    with patch("negpy.desktop.controller.RenderWorker"), patch("negpy.desktop.controller.PreviewManager"):
        controller = AppController(session)
    session.update_config.side_effect = lambda config, **_kw: setattr(session.state, "config", config)
    controller.request_render = MagicMock()
    controller.state.preview_raw = _positions()
    _set(controller, crop_rect=_WIDE)
    yield controller
    for name, thread in vars(controller).items():
        if name.endswith("_thread") and thread is not None and thread.isRunning():
            thread.quit()
            thread.wait()


def _set(ctl, **geometry) -> None:
    ctl.state.config = replace(ctl.state.config, geometry=replace(ctl.state.config.geometry, **geometry))


def _slider(ctl, angle, persist=True):
    slider = GeometrySidebar(ctl).fine_rot_slider
    (slider.valueCommitted if persist else slider.valueChanged).emit(-angle)


def _handle(ctl, angle, persist=True):
    ctl.state.active_tool = ToolMode.CROP_MANUAL
    ctl.handle_crop_rotation_changed(angle, persist)


def _level(ctl, angle):
    ctl.state.active_tool = ToolMode.STRAIGHTEN
    ctl.handle_straighten_completed(angle - ctl.state.config.geometry.fine_rotation)


def _square(ctl, angle):
    turned = replace(ctl.state.config.geometry, fine_rotation=angle, converge_v=4.0)
    with patch("negpy.desktop.controller.squared_geometry", return_value=(turned, MagicMock(converge_v=4.0, converge_h=None))):
        ctl.auto_skew_frame()


@pytest.mark.parametrize("turn", [_slider, _handle, _level, _square])
def test_a_turn_keeps_a_drawn_crop_on_the_photo(ctl, turn):
    turn(ctl, 8.0)
    geometry = ctl.state.config.geometry
    assert geometry.fine_rotation == pytest.approx(8.0)
    assert geometry.crop_rect != _WIDE
    assert _on_photo(geometry.crop_rect, geometry)


@pytest.mark.parametrize("turn", [_slider, _handle])
def test_turning_back_grows_the_crop_again(ctl, turn):
    for angle in (3.0, 12.0, 20.0):
        turn(ctl, angle, persist=False)
    turn(ctl, 20.0)
    small = ctl.state.config.geometry.crop_rect
    turn(ctl, 3.0)
    assert ctl.state.config.geometry.crop_rect == fit_crop_to_photo(_WIDE, _SHAPE, ctl.state.config.geometry)
    assert ctl.state.config.geometry.crop_rect[0] < small[0]
    turn(ctl, 0.0)
    assert ctl.state.config.geometry.crop_rect == _WIDE


def test_a_crop_changed_after_a_turn_is_the_new_start(ctl):
    _slider(ctl, 8.0)
    ctl.state.active_tool = ToolMode.CROP_MANUAL
    ctl.handle_crop_rect_changed(0.4, 0.4, 0.6, 0.6, True)
    _slider(ctl, 0.0)
    assert ctl.state.config.geometry.crop_rect == (0.4, 0.4, 0.6, 0.6)


def _config(ctl, geometry: GeometryConfig) -> None:
    ctl.state.config = replace(ctl.state.config, geometry=geometry)


def _undo(ctl):
    """Two turns, and the second taken back."""
    first = ctl.state.config.geometry
    _slider(ctl, 14.0)
    _config(ctl, first)


def _esc(ctl):
    ctl.set_active_tool(ToolMode.CROP_MANUAL)
    _handle(ctl, -3.0)
    ctl.revert_active_tool()


def _other_photo(ctl):
    first = ctl.state.config.geometry
    ctl.state.current_file_hash = "other"
    _set(ctl, crop_rect=(0.0, 0.0, 1.0, 1.0), fine_rotation=0.0)
    _slider(ctl, 5.0)
    ctl.state.current_file_hash = "frame"
    _config(ctl, first)


def _turned_frame(ctl):
    _config(ctl, rotate_geometry_and_analysis(ctl.state.config.geometry, None, 1)[0])


def _flipped(ctl):
    _config(ctl, toggle_flip(ctl.state.config.geometry, True))


def _tilted(ctl):
    _set(ctl, converge_v=6.0)


@pytest.mark.parametrize("between", [_undo, _esc, _other_photo, _turned_frame, _flipped, _tilted])
@pytest.mark.parametrize("live", [False, True], ids=["commit", "drag"])
def test_the_crop_grows_back_after(ctl, between, live):
    ctl.state.current_file_hash = "frame"
    _set(ctl, crop_rect=(0.05, 0.02, 0.9, 0.95))
    straight = ctl.state.config.geometry
    _slider(ctl, 10.0)
    between(ctl)
    if between is _turned_frame:
        straight = rotate_geometry_and_analysis(straight, None, 1)[0]
    if between is _flipped:
        straight = toggle_flip(straight, True)
    assert ctl.state.config.geometry.crop_rect != pytest.approx(straight.crop_rect)
    if live:
        ctl.move_rotation(0.0)
        assert ctl.hand_geometry.crop_rect == pytest.approx(straight.crop_rect)
    _slider(ctl, 0.0)
    assert ctl.state.config.geometry.crop_rect == pytest.approx(straight.crop_rect)


def test_the_crop_grows_back_after_an_undo_on_another_preview_size(ctl):
    """HQ Preview switched between the turn and the undo."""
    small, ctl.state.preview_raw = ctl.state.preview_raw, _positions((1200, 1800))
    _slider(ctl, 5.0)
    first = ctl.state.config.geometry
    _slider(ctl, 10.0)
    ctl.state.preview_raw = small
    _config(ctl, first)
    _slider(ctl, 0.0)
    assert ctl.state.config.geometry.crop_rect == _WIDE


def test_a_reset_of_the_straighten_card_grows_the_crop_back(ctl):
    _slider(ctl, 10.0)
    panel = MagicMock(controller=ctl)
    ctl.apply_config = lambda config, persist: setattr(ctl.state, "config", config)
    ControlsPanel._reset_geometry_fields(panel)
    assert ctl.state.config.geometry.fine_rotation == 0.0
    assert ctl.state.config.geometry.crop_rect == _WIDE


@pytest.mark.parametrize("photo", ["frame", "other"])
def test_a_small_crop_put_on_a_straight_photo_is_a_new_crop(ctl, photo):
    """As a paste of the Crop row does. It must not grow into the crop that it came from."""
    ctl.state.current_file_hash = "frame"
    _slider(ctl, 10.0)
    small = ctl.state.config.geometry.crop_rect
    ctl.state.current_file_hash = photo
    _set(ctl, crop_rect=small, fine_rotation=0.0)
    _slider(ctl, 0.5)
    assert ctl.state.config.geometry.crop_rect == small


def test_each_photo_grows_back_its_own_crop(ctl):
    crops, turned = {"a": _WIDE, "b": (0.0, 0.1, 0.9, 1.0)}, {}
    for photo, rect in crops.items():
        ctl.state.current_file_hash = photo
        _set(ctl, crop_rect=rect, fine_rotation=0.0)
        _slider(ctl, 9.0)
        turned[photo] = ctl.state.config.geometry
    for photo, rect in crops.items():
        ctl.state.current_file_hash = photo
        _config(ctl, turned[photo])
        _slider(ctl, 0.0)
        assert ctl.state.config.geometry.crop_rect == rect


@pytest.mark.parametrize("earlier", [0.0, 10.0])
def test_a_turn_made_while_the_photo_loads_is_limited_when_it_arrives(ctl, earlier):
    ctl.state.current_file_hash = "frame"
    _slider(ctl, earlier)
    saved = ctl.state.config.geometry.crop_rect
    raw, ctl.state.preview_raw = ctl.state.preview_raw, None
    _slider(ctl, 3.0, persist=False)
    _slider(ctl, 8.0)
    assert ctl.state.config.geometry.crop_rect == saved
    ctl._requested_file_path = "frame.arw"
    ctl._on_preview_loaded("frame.arw", raw, _SHAPE, "", None, "")
    geometry = ctl.state.config.geometry
    assert geometry.fine_rotation == 8.0
    assert _on_photo(geometry.crop_rect, geometry)
    _slider(ctl, 0.0)
    assert ctl.state.config.geometry.crop_rect == _WIDE


def test_turns_on_two_loading_photos_are_both_limited(ctl):
    """The first also gets a quarter turn before it arrives."""
    raw, ctl.state.preview_raw = ctl.state.preview_raw, None
    straight, left = replace(ctl.state.config.geometry, crop_rect=(0.02, 0.05, 0.9, 0.97)), {}
    for photo in ("a", "b"):
        ctl.state.current_file_hash = photo
        _config(ctl, straight)
        _slider(ctl, 8.0)
        if photo == "a":
            _turned_frame(ctl)
        left[photo] = ctl.state.config.geometry
    for photo in ("b", "a"):
        ctl.state.current_file_hash, ctl._requested_file_path = photo, photo
        _config(ctl, left[photo])
        ctl.state.preview_raw = None
        ctl._on_preview_loaded(photo, raw, _SHAPE, "", None, "")
        assert not _on_photo(left[photo].crop_rect, left[photo])
        assert _on_photo(ctl.state.config.geometry.crop_rect, ctl.state.config.geometry)


@pytest.mark.parametrize("geometry", [{"crop_rect": None}, {"crop_from_auto": True}], ids=["no crop", "auto crop not found yet"])
def test_a_turn_leaves_any_other_crop_to_its_own_rule(ctl, geometry):
    _set(ctl, **geometry)
    before = ctl.state.config.geometry
    _slider(ctl, 8.0)
    assert ctl.state.config.geometry == replace(before, fine_rotation=8.0)


# --- the exposure ---

_READING = {"local_floors": (0.1, 0.2, 0.3), "local_ceils": (0.7, 0.8, 0.9)}


@pytest.mark.parametrize(
    "act, kept",
    [
        (lambda c: _handle(c, 6.0), True),
        (lambda c: (_handle(c, 6.0, persist=False), _handle(c, 0.0)), True),
        (lambda c: c.handle_crop_rect_changed(0.2, 0.2, 0.6, 0.6, True), False),
        (lambda c: (c.handle_crop_rect_changed(0.2, 0.2, 0.6, 0.6, True), _handle(c, 6.0)), False),
    ],
    ids=["turn", "turn and back", "new crop", "new crop, then turn"],
)
@pytest.mark.parametrize("leave", ["close", "esc"])
def test_only_a_new_crop_measures_the_exposure_again(ctl, act, kept, leave):
    ctl.state.config = replace(ctl.state.config, process=replace(ctl.state.config.process, **_READING))
    ctl.state.current_file_hash = "frame"
    ctl.set_active_tool(ToolMode.CROP_MANUAL)
    act(ctl)
    ctl.revert_active_tool() if leave == "esc" else ctl.set_active_tool(ToolMode.NONE)
    process = ctl.state.config.process
    assert (process.local_floors == _READING["local_floors"]) is kept
    assert (process.local_ceils == _READING["local_ceils"]) is kept
    if leave == "esc":
        assert ctl.state.config.geometry.crop_rect == _WIDE and ctl.state.config.geometry.fine_rotation == 0.0


def test_esc_measures_again_when_the_crop_was_cleared(ctl):
    """Clearing it measured the whole frame, which is not what the crop that comes back holds."""
    ctl.state.current_file_hash = "frame"
    ctl.set_active_tool(ToolMode.CROP_MANUAL)
    _set(ctl, crop_rect=None)
    ctl.state.config = replace(ctl.state.config, process=replace(ctl.state.config.process, **_READING))
    ctl.revert_active_tool()
    assert ctl.state.config.geometry.crop_rect == _WIDE
    assert ctl.state.config.process.local_floors == (0.0, 0.0, 0.0)


# --- the crop tool on a turned photo ---

_VIEW = (600.0, 400.0)
_TURNED = GeometryConfig(fine_rotation=8.0)


def _overlay(rect, geometry=_TURNED) -> CanvasOverlay:
    parent = QWidget()
    parent._is_panning = False
    state = AppState()
    state.preview_raw = _positions()
    state.config = replace(state.config, geometry=replace(geometry, crop_rect=rect))
    overlay = CanvasOverlay(state, parent)
    overlay._test_parent = parent
    overlay.setFixedSize(int(_VIEW[0]), int(_VIEW[1]))
    overlay._view_rect = QRectF(0, 0, *_VIEW)
    overlay._current_size = _VIEW
    overlay.set_tool_mode(ToolMode.CROP_MANUAL)
    overlay.sent = []
    overlay.crop_rect_changed.connect(lambda *args: overlay.sent.append(args))
    return overlay


def _drag(overlay, start, *path) -> tuple:
    """The crop that a drag through `path` commits, in view pixels."""

    def send(kind, at, handler, buttons=Qt.MouseButton.LeftButton):
        handler(QMouseEvent(kind, QPointF(*at), Qt.MouseButton.LeftButton, buttons, Qt.KeyboardModifier.NoModifier))

    send(QEvent.Type.MouseButtonPress, start, overlay.mousePressEvent)
    for at in path:
        send(QEvent.Type.MouseMove, at, overlay.mouseMoveEvent)
    send(QEvent.Type.MouseButtonRelease, path[-1], overlay.mouseReleaseEvent, Qt.MouseButton.NoButton)
    assert overlay.sent[-1][-1] is True
    return overlay.sent[-1][:4]


_BOX = (0.3, 0.3, 0.7, 0.7)


@pytest.mark.parametrize(
    ("mode", "start", "end"),
    [
        ("corner", (420, 280), (599, 399)),
        ("corner", (180, 120), (1, 1)),
        ("edge", (420, 200), (599, 200)),
        ("edge", (300, 120), (300, 1)),
        ("move", (300, 200), (590, 390)),
        ("draw", (150, 300), (599, 1)),
        ("draw", (3, 3), (400, 300)),
    ],
)
def test_the_crop_tool_stops_at_the_photo(qapp, mode, start, end):
    overlay = _overlay(None if mode == "draw" else _BOX)
    overlay.state.config = replace(overlay.state.config, geometry=replace(overlay.state.config.geometry, autocrop_ratio="Free"))
    middle = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
    rect = _drag(overlay, start, middle, end)
    assert _on_photo(rect, _TURNED)
    assert rect != _BOX
    assert rect[2] - rect[0] > 0.1 and rect[3] - rect[1] > 0.1
    if mode == "move":
        assert (rect[2] - rect[0], rect[3] - rect[1]) == pytest.approx((0.4, 0.4))
    if mode == "corner":
        fixed = (0, 1) if end[0] > start[0] else (2, 3)
        assert [rect[i] for i in fixed] == pytest.approx([_BOX[i] for i in fixed])
    if mode == "edge":
        moved = 2 if end[0] > start[0] else 1
        assert [rect[i] for i in range(4) if i != moved] == [_BOX[i] for i in range(4) if i != moved]


@pytest.mark.parametrize("angle", [-8.0, 8.0])
@pytest.mark.parametrize("ratio", ["Free", "3:2"])
@pytest.mark.parametrize("way", [-1, 1], ids=["left", "right"])
@pytest.mark.parametrize("below", [1.0, 4.0, 12.0])
def test_a_crop_drawn_from_the_photo_edge_follows_the_hand(qapp, ratio, way, below, angle):
    turned = GeometryConfig(fine_rotation=angle, autocrop_ratio=ratio)
    top = resize_crop_on_photo((0.5, 0.0, 0.5 + 1e-6, 0.5), (1,), False, _SHAPE, turned)[1] * _VIEW[1]
    x, y = 300.0, top + below
    rect = _drag(_overlay(None, turned), (x, y), (x + 60 * way, y + 40), (x + 180 * way, y + 120))
    assert _on_photo(rect, turned)
    assert rect[2] - rect[0] > 0.8 * 180 / _VIEW[0] and rect[3] - rect[1] > 0.75 * 120 / _VIEW[1]


@pytest.mark.parametrize("angle", [-12.0, 8.0])
def test_a_free_corner_pulled_outward_never_loses_height(qapp, angle):
    turned = GeometryConfig(fine_rotation=angle, autocrop_ratio="Free")
    box = _drag(_overlay(_BOX, turned), (420, 280), (599, 399))
    x, y = box[0] * _VIEW[0], box[1] * _VIEW[1]
    wider = _drag(_overlay(box, turned), (x, y), (x - 40, y - 5), (x - 120, y - 15))
    assert _on_photo(wider, turned)
    assert wider[1] <= box[1] + 1e-9 and wider[0] <= box[0] + 1e-9
    assert (wider[2] - wider[0]) * (wider[3] - wider[1]) > 1.02 * (box[2] - box[0]) * (box[3] - box[1])
    assert wider[2:] == pytest.approx(box[2:])


def test_a_flat_crop_pulled_to_the_canvas_corner_is_not_lost(qapp):
    turned = GeometryConfig(fine_rotation=20.0, autocrop_ratio="Free")
    box = fit_crop_to_photo((0.6, 0.12, 0.85, 0.24), _SHAPE, turned)
    x, y = box[0] * _VIEW[0], box[1] * _VIEW[1]
    wider = _drag(_overlay(box, turned), (x, y), (x / 2, y / 2), (0, 0))
    assert _on_photo(wider, turned)
    assert wider[3] - wider[1] > box[3] - box[1] - 1e-6 and wider[2] - wider[0] > 1.5 * (box[2] - box[0])


def test_a_corner_can_make_a_crop_smaller_on_one_side_at_the_photo_edge(qapp):
    turned = GeometryConfig(fine_rotation=20.0, autocrop_ratio="Free")
    box = (0.4, 0.35, 0.7, 0.75)
    x, y = box[0] * _VIEW[0], box[1] * _VIEW[1]
    rect = _drag(_overlay(box, turned), (x, y), (x - 20, y + 40), (0, y + 100))
    assert _on_photo(rect, turned)
    assert rect[1] == pytest.approx(box[1] + 100 / _VIEW[1]) and rect[0] < box[0]


def test_a_corner_dragged_over_the_far_side_still_holds_its_anchor(qapp):
    turned = GeometryConfig(fine_rotation=-12.0, autocrop_ratio="Free")
    box = (0.43, 0.32, 0.73, 0.62)
    x, y = box[0] * _VIEW[0], box[1] * _VIEW[1]
    rect = _drag(_overlay(box, turned), (x, y), (0.7 * _VIEW[0], 0.35 * _VIEW[1]), (_VIEW[0] - 1, 0.38 * _VIEW[1]))
    assert _on_photo(rect, turned)
    assert (rect[0], rect[3]) == pytest.approx((0.73, 0.62)) and rect[2] > 0.9


def test_a_locked_ratio_survives_the_photo_edge(qapp):
    overlay = _overlay(_BOX, replace(_TURNED, autocrop_ratio="3:2"))
    rect = _drag(overlay, (420, 280), (500, 330), (599, 399))
    assert _on_photo(rect, _TURNED)
    assert _ratio(rect) * _VIEW[0] / _VIEW[1] == pytest.approx(1.5, rel=1e-3)


def test_a_rotation_handle_drag_shows_the_crop_it_leaves(qapp, ctl):
    overlay = _overlay(_WIDE, GeometryConfig())
    overlay.state = ctl.state
    ctl.state.active_tool = ToolMode.CROP_MANUAL
    overlay.crop_rotation_changed.connect(ctl.handle_crop_rotation_changed)
    overlay._crop_drag_mode, overlay._rotate_center, overlay._rotate_press = "rotate", QPointF(300, 200), QPointF(300, 20)
    move = QMouseEvent(
        QEvent.Type.MouseMove, QPointF(340, 20), Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
    )
    overlay.mouseMoveEvent(move)
    assert ctl.state.config.geometry.fine_rotation != 0.0
    assert overlay._crop_rect_norm == ctl.state.config.geometry.crop_rect != _WIDE


# --- Auto Crop ---


def _armed(**geometry) -> WorkspaceConfig:
    config = with_auto_crop(WorkspaceConfig(), True)
    return replace(config, geometry=replace(config.geometry, **geometry))


def test_auto_crop_keeps_a_new_crop_on_the_photo():
    with patch("negpy.services.rendering.image_processor.resolve_autocrop_rect", return_value=_WIDE):
        straight, _ = _resolve_armed_autocrop(_positions(), _armed())
        turned, frozen = _resolve_armed_autocrop(_positions(), _armed(fine_rotation=8.0))
        saved, _ = _resolve_armed_autocrop(_positions(), replace(turned, geometry=replace(turned.geometry, crop_rect=_WIDE)))
    assert straight.geometry.crop_rect == _WIDE
    assert _on_photo(turned.geometry.crop_rect, turned.geometry)
    assert frozen.rect == turned.geometry.crop_rect
    assert saved.geometry.crop_rect == _WIDE  # found and saved before: it stays


_FOUND = (0.05, 0.1, 0.85, 0.95)


def _find(ctl, rect=_FOUND, **geometry) -> GeometryConfig:
    """The edit after a render froze the auto crop that it found."""
    armed = _armed(**geometry).geometry
    _config(ctl, replace(armed, crop_rect=rect, crop_detect_key=autocrop_detection_key(armed)))
    return ctl.state.config.geometry


def _looks_again(ctl) -> bool:
    geometry = ctl.state.config.geometry
    return geometry.crop_rect is None or geometry.crop_detect_key != autocrop_detection_key(geometry)


def _tilt(ctl, value):
    GeometrySidebar(ctl).converge_v_slider.valueCommitted.emit(value)


def _swing(ctl, value):
    GeometrySidebar(ctl).converge_h_slider.valueCommitted.emit(value)


def _distort(ctl, value):
    ctl.set_roll_default("lens", distortion_k1=value / 100.0)


def _keystone_lines(ctl, value):
    ctl.state.active_tool = ToolMode.KEYSTONE_LINES
    with patch("negpy.desktop.controller.solve_keystone_from_edges", return_value=(value, 0.0)):
        for edge in ("left", "right", "top", "bottom"):
            ctl.handle_keystone_line_marked(edge, 0.1, 0.1, 0.9, 0.9)


@pytest.mark.parametrize("warp", [_slider, _handle, _level, _tilt, _swing, _distort, _keystone_lines])
def test_a_found_crop_goes_with_its_film_and_is_not_looked_for_again(ctl, warp):
    before = _find(ctl)
    warp(ctl, 8.0)
    after = ctl.state.config.geometry
    assert not _looks_again(ctl)
    assert after.crop_from_auto and after.crop_rect != before.crop_rect
    assert after.crop_rect == turned_crop(before, after, _SHAPE).crop_rect
    if after.fine_rotation:
        assert _on_photo(after.crop_rect, after)


@pytest.mark.parametrize("warp", [_slider, _handle, _tilt, _swing, _distort])
def test_a_found_crop_comes_back_as_it_was(ctl, warp):
    before = _find(ctl)
    for value in (6.0, 14.0, 9.0):
        warp(ctl, value)
    assert ctl.state.config.geometry.crop_rect != pytest.approx(before.crop_rect)
    warp(ctl, 0.0)
    assert ctl.state.config.geometry.crop_rect == before.crop_rect and not _looks_again(ctl)


def test_a_slider_let_go_where_it_was_looks_for_nothing(ctl):
    before = _find(ctl)
    _slider(ctl, -0.0)
    assert ctl.state.config.geometry.crop_rect == before.crop_rect and not _looks_again(ctl)


@pytest.mark.parametrize("angle", [0.0, 8.0])
@pytest.mark.parametrize("warp", [_tilt, _swing, _keystone_lines])
def test_a_warp_keeps_a_drawn_crop_on_the_photo(ctl, warp, angle):
    drawn = (0.02, 0.02, 0.98, 0.98)
    _set(ctl, crop_rect=drawn)
    _slider(ctl, angle)
    before = ctl.state.config.geometry.crop_rect
    warp(ctl, 8.0)
    after = ctl.state.config.geometry
    assert after.crop_rect == fit_crop_to_photo(drawn, _SHAPE, after) != before
    assert _on_photo(after.crop_rect, after)
    warp(ctl, 0.0)
    assert ctl.state.config.geometry.crop_rect == before


def test_a_saved_crop_past_the_edge_waits_for_a_warp(ctl):
    """An edit of another geometry field changes no crop."""
    _set(ctl, converge_v=10.0)
    ctl.apply_config(replace(ctl.state.config, geometry=replace(ctl.state.config.geometry, autocrop_offset=3)))
    assert ctl.state.config.geometry.crop_rect == _WIDE


def test_a_paste_of_a_tilt_and_a_crop_keeps_the_pasted_crop(ctl):
    pasted = replace(ctl.state.config.geometry, converge_v=10.0, crop_rect=(0.0, 0.0, 1.0, 1.0))
    ctl.apply_config(replace(ctl.state.config, geometry=pasted))
    assert ctl.state.config.geometry.crop_rect == (0.0, 0.0, 1.0, 1.0)


@pytest.mark.parametrize("change", [{"autocrop_rebate_trim": 0.5}, {"autocrop_ratio": "1:1"}, {"autocrop_mode": "film"}], ids=str)
def test_a_found_crop_is_looked_for_again_with_other_settings(ctl, change):
    _find(ctl)
    _slider(ctl, 8.0)
    ctl.set_crop_settings(**change)
    assert _looks_again(ctl)
    again = _find(ctl, (0.2, 0.2, 0.7, 0.7), fine_rotation=8.0, **change)
    _slider(ctl, 0.0)
    assert ctl.state.config.geometry.crop_rect == turned_crop(again, ctl.state.config.geometry, _SHAPE).crop_rect


def test_auto_crop_off_and_on_is_the_new_start(ctl):
    _find(ctl)
    _slider(ctl, 8.0)
    ctl.apply_auto_crop()
    assert _looks_again(ctl)
    again = _find(ctl, (0.2, 0.2, 0.7, 0.7), fine_rotation=8.0)
    _slider(ctl, 3.0)
    assert ctl.state.config.geometry.crop_rect == turned_crop(again, ctl.state.config.geometry, _SHAPE).crop_rect


def test_a_found_crop_that_becomes_a_drawn_one_stays_where_it_is(ctl):
    """A corner taken and let go in place."""
    _find(ctl)
    _slider(ctl, 8.0)
    ctl.state.active_tool = ToolMode.CROP_MANUAL
    ctl.handle_crop_rect_changed(*ctl.state.config.geometry.crop_rect, True)
    drawn = ctl.state.config.geometry
    assert not drawn.crop_from_auto
    _slider(ctl, 0.0)
    assert ctl.state.config.geometry.crop_rect == drawn.crop_rect


def test_a_paste_of_a_turn_and_another_crop_looks_again(ctl):
    before = _find(ctl)
    pasted = replace(before, crop_rect=(0.3, 0.3, 0.6, 0.6), fine_rotation=5.0)
    ctl.apply_config(replace(ctl.state.config, geometry=pasted), persist=True)
    assert ctl.state.config.geometry == pasted and _looks_again(ctl)


def test_square_to_film_looks_for_the_crop_again(ctl):
    _find(ctl)
    _square(ctl, 2.0)
    assert ctl.state.config.geometry.fine_rotation == 2.0 and _looks_again(ctl)


def test_square_first_squares_a_photo_that_is_turned_back(ctl):
    _find(ctl, fine_rotation=2.0, autocrop_square=True)
    _slider(ctl, 5.0)
    assert not _looks_again(ctl)
    _slider(ctl, 0.0)
    assert _looks_again(ctl)


@pytest.mark.parametrize("between", [_undo, _esc, _other_photo, _turned_frame, _flipped])
@pytest.mark.parametrize("live", [False, True], ids=["commit", "drag"])
def test_a_found_crop_grows_back_after(ctl, between, live):
    ctl.state.current_file_hash = "frame"
    straight = _find(ctl)
    _slider(ctl, 10.0)
    between(ctl)
    assert not _looks_again(ctl)
    if between is _turned_frame:
        straight = rotate_geometry_and_analysis(straight, None, 1)[0]
    if between is _flipped:
        straight = toggle_flip(straight, True)
    if live:
        ctl.move_rotation(0.0)
        assert ctl.hand_geometry.crop_rect == pytest.approx(straight.crop_rect)
    _slider(ctl, 0.0)
    assert ctl.state.config.geometry.crop_rect == pytest.approx(straight.crop_rect)


@pytest.mark.parametrize("turned", [0.0, 6.0])
@pytest.mark.parametrize("quarter", [False, True], ids=["", "quarter turn"])
def test_esc_puts_a_found_crop_back_on_a_photo_tilted_meanwhile(ctl, turned, quarter):
    ctl.state.current_file_hash = "frame"
    found = _find(ctl)
    _slider(ctl, turned)
    ctl.set_active_tool(ToolMode.CROP_MANUAL)
    _tilt(ctl, 5.0)
    if quarter:
        _turned_frame(ctl)
        found = rotate_geometry_and_analysis(found, None, 1)[0]
    tilted = ctl.state.config.geometry
    _handle(ctl, -3.0)
    ctl.revert_active_tool()
    assert ctl.state.config.geometry.crop_rect == pytest.approx(tilted.crop_rect, abs=1e-4) and not _looks_again(ctl)
    _slider(ctl, 0.0)
    back = ctl.state.config.geometry
    assert back.crop_rect == pytest.approx(turned_crop(found, back, _SHAPE).crop_rect, abs=2e-4)


def test_esc_with_only_a_tilt_to_keep_is_no_new_step(ctl):
    ctl.state.current_file_hash = "frame"
    _find(ctl)
    ctl.set_active_tool(ToolMode.CROP_MANUAL)
    _tilt(ctl, 5.0)
    ctl.session.update_config.reset_mock()
    ctl.revert_active_tool()
    assert not [c for c in ctl.session.update_config.call_args_list if c.kwargs.get("persist")]


def test_the_hand_and_the_edit_have_the_same_found_crop(ctl):
    """The canvas shows the crop of the hand in a drag, and the crop of the edit after it."""
    _find(ctl)
    for angle in (2.0, 11.0, -7.0, 4.0):
        ctl.move_rotation(angle)
        hand = ctl.hand_geometry
        _slider(ctl, angle, persist=False)
        assert ctl.film_geometry() is hand
        ctl.end_rotation_drag()
        _slider(ctl, angle)
        assert ctl.film_geometry() is ctl.state.config.geometry
        assert ctl.state.config.geometry.crop_rect == hand.crop_rect


def test_a_found_crop_goes_with_a_turn_made_while_the_photo_loads(ctl):
    ctl.state.current_file_hash = "frame"
    before = _find(ctl)
    raw, ctl.state.preview_raw = ctl.state.preview_raw, None
    _slider(ctl, 3.0, persist=False)
    _slider(ctl, 8.0)
    ctl._requested_file_path = "frame.arw"
    ctl._on_preview_loaded("frame.arw", raw, _SHAPE, "", None, "")
    after = ctl.state.config.geometry
    assert after.fine_rotation == 8.0 and not _looks_again(ctl)
    assert after.crop_rect == turned_crop(before, after, _SHAPE).crop_rect


@pytest.mark.parametrize("angle", [0.0, 8.0])
def test_auto_crop_on_all_frames_keeps_each_crop_on_its_photo(qapp, monkeypatch, angle):
    config, rect = _armed(rotation=1), (0.02, 0.25, 0.98, 0.75)
    monkeypatch.setattr(BatchAutoCropWorker, "_decode", lambda *_a: (_positions(), {}))
    monkeypatch.setattr(
        render_workers, "detect_crop_candidate", lambda key, image, **_kw: CropEvidence(key, image.shape[:2], None, angle, 1.0)
    )
    monkeypatch.setattr(render_workers, "resolve_roll_crops", lambda items: [ResolvedCrop(i.key, rect, angle, 1.0, True) for i in items])
    worker, done = BatchAutoCropWorker(MagicMock()), []
    worker.finished.connect(done.append)
    frame = BatchAutoCropInput(file_info={"name": "a", "path": "/a.dng", "hash": "a"}, config=config, fingerprint=())
    worker.process(BatchAutoCropTask(frames=[frame], workspace_color_space="Display P3", generation=0))
    (result,) = done[0]
    assert (result.crop_rect == rect) == (angle == 0.0)
    if angle:
        assert _on_photo(result.crop_rect, replace(config.geometry, fine_rotation=angle))
