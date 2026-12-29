"""Fine Rotation in the real window: the sliders, the crop tool's handle, the render thread and the canvas. Also what
a drag of a print slider repaints there."""

import math
import time
from dataclasses import replace

import numpy as np
import pytest
from conftest import shut_window
from PyQt6 import sip
from PyQt6.QtCore import QEvent, QPointF, QRect, QRectF, Qt, QTimer
from PyQt6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPainterPath, QPolygonF
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QWidget

from negpy.desktop.controller import AppController
from negpy.desktop.session import DesktopSessionManager, ToolMode
from negpy.desktop.view.canvas import overlay as overlay_module
from negpy.desktop.view.canvas.film_view import film_to_texture, film_view, print_film_scale, print_to_texture
from negpy.desktop.view.mac_menu_bar import MacMenuBar
from negpy.desktop.view.main_window import _PANEL_FITS_TABS_KEY, MainWindow
from negpy.desktop.view.sidebar.favourites import mirror_slider
from negpy.desktop.view.sidebar.geometry import GeometrySidebar
from negpy.desktop.view.sidebar.tone import ToneSidebar
from negpy.domain.models import WorkspaceConfig
from negpy.features.exposure.placement import ZonePin
from negpy.features.finish.models import FinishConfig
from negpy.features.geometry.logic import carry_rect, fit_crop_to_photo, frame_to_film_matrix, turned_crop
from negpy.features.geometry.models import GeometryConfig, with_auto_crop
from negpy.features.local.models import LocalAdjustmentsConfig, LocalMask
from negpy.infrastructure.gpu.device import GPUDevice
from negpy.infrastructure.gpu.resources import RgbFrame
from negpy.infrastructure.storage.repository import StorageRepository
from negpy.kernel.system.config import APP_CONFIG
from negpy.services.rendering import gpu_engine, image_processor


def _on_opengl() -> bool:
    adapter = GPUDevice.get().adapter
    return adapter is not None and adapter.info.get("backend_type") == "OpenGL"


pytestmark = [
    pytest.mark.skipif(not GPUDevice.get().is_available, reason="GPU not available"),
    # The canvas draws while the render thread works, and there wgpu aborts when one of them waits a second for the other.
    pytest.mark.skipif(_on_opengl(), reason="wgpu's OpenGL backend is not made for two threads"),
]

_CROP = (0.5, 0.2, 0.9, 0.8)


def _until(done, what: str) -> None:
    end = time.monotonic() + 8.0
    while not done():
        assert time.monotonic() < end, what
        QTest.qWait(2)


class _App:
    def __init__(self, tmp_path):
        repo = StorageRepository(str(tmp_path / "edits.db"), str(tmp_path / "settings.db"))
        repo.initialize()
        self.ctl = AppController(DesktopSessionManager(repo))
        self.state = self.ctl.state
        self.state.gpu_enabled = True
        self.win = MainWindow(self.ctl)
        self.win.resize(1300, 800)
        self.win.show()
        self.canvas, self.overlay = self.win.canvas, self.win.canvas.overlay
        self.sidebar = self.win.findChildren(GeometrySidebar)[0]
        self.slider = self.sidebar.fine_rot_slider
        self.updates: list = []
        self.held: list = []
        canvas_update = self.canvas.update_buffer
        self.canvas.update_buffer = lambda *a, **kw: (self.updates.append(kw.get("film")), canvas_update(*a, **kw))

    def open(self, crop=_CROP, auto=False, border: float = 0.0) -> None:
        """A dark picture on a light frame, off center, so that Auto Crop has edges to find."""
        rng = np.random.default_rng(3)
        raw = np.full((400, 600, 3), 0.9, np.float32)
        raw[60:380, 90:570] = 0.1 + 0.4 * np.kron(rng.random((32, 48, 3)), np.ones((10, 10, 1)))
        st = self.state
        st.uploaded_files = [{"name": "photo.tif", "path": "photo.tif", "hash": "photo"}]
        st.current_file_hash, st.current_file_path, st.original_res = "photo", "photo.tif", (400, 600)
        st.preview_raw, st.preview_proxy = raw, raw[::2, ::2].copy()
        config = WorkspaceConfig(finish=FinishConfig(border_size=border))
        if auto:
            config = with_auto_crop(config, True)
        else:
            config = replace(config, geometry=replace(config.geometry, crop_rect=crop, crop_from_auto=False))
        self.ctl.apply_config(config, persist=False)
        self.ctl._crops_before_turns.clear()  # of the test before, for the same photo
        self.sidebar.sync_ui()
        self.settle()
        self.updates.clear()

    def settle(self) -> None:
        _until(
            lambda: not self.ctl._is_rendering and self.ctl._pending_render_task is None and not self.ctl._render_debounce.isActive(),
            "the renders end",
        )
        QTest.qWait(60)
        if self.ctl._is_rendering:
            self.settle()

    def let_go(self) -> None:
        vars(self.ctl).pop("_emit_render", None)
        if self.held:
            self.ctl._emit_render(self.held.pop())
        self.settle()

    def turn(self, *angles: float) -> None:
        for angle in angles:
            self.slider.slider.setValue(self.slider._to_int(angle))
            QTest.qWait(40)

    def drag(self, *angles: float) -> None:
        """Take the slider, turn it, and wait for the film."""
        self.slider.slider.setSliderDown(True)
        self.turn(*angles)
        _until(lambda: self.canvas.film is not None, "the film arrives")

    def release(self) -> None:
        self.slider.slider.setSliderDown(False)
        self.settle()

    def crop_tool(self) -> None:
        self.ctl.set_active_tool(ToolMode.CROP_MANUAL)
        self.settle()

    def mouse(self, kind: QEvent.Type, pos: QPointF, button=Qt.MouseButton.LeftButton) -> None:
        QTest.qWait(1)
        event = QMouseEvent(kind, pos, pos, button, button, Qt.KeyboardModifier.NoModifier)
        {
            QEvent.Type.MouseButtonPress: self.overlay.mousePressEvent,
            QEvent.Type.MouseMove: self.overlay.mouseMoveEvent,
            QEvent.Type.MouseButtonRelease: self.overlay.mouseReleaseEvent,
            QEvent.Type.MouseButtonDblClick: self.overlay.mouseDoubleClickEvent,
        }[kind](event)


@pytest.fixture(scope="module")
def window(qapp, tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(MainWindow, "_maybe_restore_session", lambda self: None)
        app = _App(tmp_path_factory.mktemp("window"))
        yield app
    shut_window(app.win, app.ctl)


@pytest.fixture
def app(window):
    yield window
    window.slider.slider.setSliderDown(False)
    st = window.state
    if st.compare_mode:
        window.ctl.toggle_compare()
    window.ctl.end_compare_hold()
    window.ctl.toggle_flat_peek(False)
    st.dust_overlay_mode = "off"
    window.overlay._crop_preview_visible = False
    window.ctl.set_active_tool(ToolMode.NONE)
    window.canvas.set_zoom(1.0)
    window.let_go()


def _hold_renders(app, monkeypatch) -> None:
    """Renders asked for from here on wait until `app.let_go`, or the end of the test."""
    monkeypatch.setattr(app.ctl, "_emit_render", app.held.append)


def _shows(film, geometry) -> bool:
    """The canvas turns the film as `geometry` does."""
    return film is not None and np.allclose(film.to_film, frame_to_film_matrix(geometry, 600, 400))


def test_a_drag_of_the_slider_from_the_print_to_the_print(app):
    app.open()
    assert app.canvas.film is None

    app.slider.slider.setSliderDown(True)
    app.slider.slider.setValue(app.slider._to_int(1.0))
    canvas = app.canvas.gpu_widget
    assert canvas._turning and canvas._turn() == pytest.approx(math.radians(-1.0)), "the print turns until the film is there"
    _until(lambda: app.canvas.film is not None, "the film arrives")
    app.updates.clear()
    app.turn(4.0, 8.0)
    geometry = app.state.config.geometry
    assert geometry.fine_rotation == pytest.approx(-8.0) and _shows(app.canvas.film, geometry)
    assert app.canvas.gpu_widget.film is app.canvas.film and app.canvas.film.paper is None
    assert app.updates == [], "one render serves the drag"
    assert app.overlay._rotation_grid_visible

    app.slider.slider.setSliderDown(False)
    assert app.canvas.film.paper is not None and _shows(app.canvas.film, geometry), "the print, ahead of its render"
    assert not app.canvas.gpu_widget._turning and not app.overlay._rotation_grid_visible
    app.settle()
    assert app.canvas.film is None and app.updates == [None]


@pytest.mark.parametrize("tool", [ToolMode.NONE, ToolMode.CROP_MANUAL])
def test_a_drag_with_the_controls_that_read_the_crop_takes_one_render(app, monkeypatch, tool):
    app.open()
    config = app.state.config
    finish = replace(config.finish, vignette_stops=1.5, vignette_size=0.7, vignette_roundness=0.2)
    exposure = replace(config.exposure, contrast_mask_strength=0.5, diffusion=0.5)
    app.ctl.apply_config(replace(config, finish=finish, exposure=exposure), persist=False)
    app.ctl.set_active_tool(tool)
    app.settle()
    tasks = []
    app.ctl.render_requested.connect(tasks.append)

    app.slider.slider.setSliderDown(True)
    app.turn(1.0, 2.0, 4.0, 7.0)
    app.settle()
    assert len(tasks) == (1 if tool == ToolMode.NONE else 0)
    film = app.canvas.film
    assert _shows(film, app.state.config.geometry) and film.vignette == (1.5, 0.7, 0.2)
    dark = app.canvas.get_pixel_rgb(*film.on_film(film.crop[0] + 0.01, film.crop[1] + 0.01))
    app.canvas.show_film(replace(film, vignette=(0.0, 0.7, 0.2)))
    assert sum(dark) < 0.8 * sum(app.canvas.get_pixel_rgb(*film.on_film(film.crop[0] + 0.01, film.crop[1] + 0.01)))

    app.release()
    assert not tasks[-1].hold_meter and tasks[-1].rotation_view == (tool == ToolMode.CROP_MANUAL)


def test_a_large_print_turns_gives_way_to_the_film_and_comes_back(app, monkeypatch):
    """A print from tiles is a frame in a buffer, not a texture."""
    monkeypatch.setattr(gpu_engine, "TILING_THRESHOLD_PX", 100_000)
    app.open()
    app.ctl.request_render()
    app.settle()
    widget = app.canvas.gpu_widget
    assert isinstance(app.state.last_metrics["base_positive"], RgbFrame) and widget.isVisible()
    app.slider.slider.setSliderDown(True)
    app.slider.slider.setValue(app.slider._to_int(4.0))
    assert app.canvas.film is None and widget._turn() == pytest.approx(math.radians(-4.0))
    assert widget._pivot == pytest.approx(((0.5 - 0.5) / 0.4, (0.5 - 0.2) / 0.6))
    _until(lambda: app.canvas.film is not None, "the film arrives")
    assert _shows(app.canvas.film, app.ctl.hand_geometry)
    app.release()
    assert app.canvas.film is None and isinstance(app.state.last_metrics["base_positive"], RgbFrame)
    assert widget._turn() == 0.0 and app.state.config.geometry.fine_rotation == pytest.approx(-4.0)


def test_the_film_in_the_drag_is_the_one_in_the_hand(app):
    """The edit is a step behind when another control renders the film again."""
    app.open()
    app.drag(3.0)
    app.ctl.move_rotation(-5.0)
    app.ctl._film = None
    app.updates.clear()
    app.ctl.request_render(readback_metrics=False)
    _until(lambda: app.updates, "the film again")
    assert _shows(app.updates[-1], replace(app.state.config.geometry, fine_rotation=-5.0))
    app.release()


@pytest.mark.parametrize("handle", ["top", "bottom", "left", "right"])
def test_the_photo_turns_as_far_as_the_hand_on_an_off_center_crop(app, handle):
    app.open()
    app.crop_tool()
    start = app.overlay._crop_rotation_handle_points()[handle]
    app.mouse(QEvent.Type.MouseButtonPress, start)
    assert app.overlay._crop_drag_mode == "rotate"
    center = QPointF(app.overlay._rotate_center)
    dx, dy = start.x() - center.x(), start.y() - center.y()
    for degrees in (2.0, 6.0, 12.0, 25.0):
        c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
        app.mouse(QEvent.Type.MouseMove, QPointF(center.x() + c * dx - s * dy, center.y() + s * dx + c * dy))
        app.settle()
        assert app.state.config.geometry.fine_rotation == pytest.approx(-degrees, abs=0.05)
        assert _shows(app.canvas.film, app.state.config.geometry)
    app.mouse(QEvent.Type.MouseButtonRelease, start)
    app.settle()


@pytest.mark.parametrize("crop", [None, (0.0, 0.0, 1.0, 1.0), (0.02, 0.02, 0.98, 0.98)])
def test_every_rotation_handle_takes_a_press(app, crop):
    app.open(crop=(0.0, 0.0, 1.0, 1.0) if crop is None else crop)
    app.crop_tool()
    for handle, pos in app.overlay._crop_rotation_handle_points().items():
        app.mouse(QEvent.Type.MouseButtonPress, pos)
        assert app.overlay._crop_drag_mode == "rotate", handle
        app.mouse(QEvent.Type.MouseButtonRelease, pos)
    app.settle()


@pytest.mark.parametrize("tool", [ToolMode.NONE, ToolMode.CROP_MANUAL])
def test_an_auto_crop_is_found_once_and_goes_with_its_film(app, monkeypatch, tool):
    app.open(auto=True)
    start = app.state.config.geometry
    assert start.crop_rect is not None and start.crop_from_auto
    app.ctl.set_active_tool(tool)
    app.settle()
    looked: list = []
    monkeypatch.setattr(image_processor, "resolve_autocrop_rect", lambda *a, **kw: looked.append(a))
    app.drag(4.0, 9.0)
    in_hand = app.canvas.film.crop
    assert np.abs(np.subtract(in_hand, start.crop_rect)).max() > 0.01
    app.slider.slider.setSliderDown(False)
    released, edit = app.canvas.film, app.state.config.geometry
    assert (released.paper is not None) == (tool == ToolMode.NONE)
    assert released.crop == in_hand, "the box stays where the hand left it"
    assert edit.crop_rect == turned_crop(start, edit, (400, 600)).crop_rect
    app.settle()
    assert app.state.config.geometry == edit
    if tool == ToolMode.CROP_MANUAL:
        assert app.overlay._crop_rect_norm == edit.crop_rect
    else:
        assert app.state.last_metrics["render_identity"][1].geometry == edit

    app.slider.slider.setSliderDown(True)
    app.turn(0.0)
    app.release()
    assert app.state.config.geometry.crop_rect == start.crop_rect and looked == []


def test_a_slider_without_a_photo_does_nothing(app):
    app.open()
    app.crop_tool()
    assert app.canvas.film is not None
    app.state.preview_raw = app.state.preview_proxy = None
    app.slider.slider.setSliderDown(True)
    app.turn(1.0, 2.0)
    app.slider.slider.setSliderDown(False)

    app.canvas.clear()
    assert app.canvas.film is None and app.canvas.gpu_widget.film is None


@pytest.mark.parametrize("turn", ["mirror", "quarter"])
def test_the_marks_move_with_a_picture_turned_in_place(app, turn):
    app.open()
    app.canvas.set_zoom(1.5)
    app.drag(5.0)
    film = app.canvas.film
    app.canvas.flip_display(True) if turn == "mirror" else app.canvas.rotate_display(1)
    moved = film.flipped(True) if turn == "mirror" else film.rotated(1)
    assert np.allclose(app.canvas.film.to_film, moved.to_film) and app.canvas.film.crop == moved.crop
    rect = app.overlay._view_rect
    assert app.canvas.gpu_widget.film is app.canvas.film
    assert (rect.x(), rect.y(), rect.width(), rect.height()) == pytest.approx(_drawn(app))
    app.release()


@pytest.mark.parametrize("name", ["rotation", "flip_horizontal"])
def test_a_quarter_turn_or_flip_taken_back_reads_the_film_as_it_was_rendered(app, name):
    app.open()
    app.crop_tool()
    turned = replace(app.state.config, geometry=replace(app.state.config.geometry, **{name: 1}))
    app.ctl.apply_config(turned, persist=False)
    app.settle()
    before = app.canvas.film
    assert np.allclose(before.to_texture, np.eye(3))
    held: list = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(app.ctl, "_emit_render", held.append)
        app.ctl.apply_config(replace(turned, geometry=replace(turned.geometry, **{name: 0})), persist=False)
        first = app.canvas.film
        app.ctl.request_render(readback_metrics=False)
        again = app.canvas.film
    for task in held:
        app.ctl._emit_render(task)
    assert first is before, "its render is the first to show it"
    assert np.allclose(again.to_texture, film_to_texture(app.state.config.geometry, turned.geometry))
    assert not np.allclose(again.to_texture, np.eye(3))
    app.settle()
    assert np.allclose(app.canvas.film.to_texture, np.eye(3))


def _drawn(app) -> tuple:
    r = app.overlay._picture_rect(*app.overlay._current_size)
    return r.x(), r.y(), r.width(), r.height()


def test_a_print_that_lands_under_the_hand_is_at_its_angle(app):
    app.open()
    app.drag(1.0)
    app.turn(6.0)
    app.updates.clear()
    app.ctl.request_render()
    _until(lambda: app.updates, "a print")
    widget = app.canvas.gpu_widget
    assert app.canvas.film is None
    assert widget.displayed_angle() == pytest.approx(-6.0)
    app.release()


def test_a_print_that_lands_after_the_slider_is_taken_again_does_not_show(app, monkeypatch):
    app.open()
    app.drag(3.0)
    app.settle()
    emit, held = app.ctl._emit_render, []
    monkeypatch.setattr(app.ctl, "_emit_render", held.append)
    app.slider.slider.setSliderDown(False)
    app.updates.clear()
    app.slider.slider.setSliderDown(True)
    app.turn(5.0)
    monkeypatch.setattr(app.ctl, "_emit_render", emit)
    assert [task.memo_key != "" for task in held] == [True] and app.ctl._pending_render_task.rotation_view
    emit(held[0])
    _until(lambda: app.updates, "the next frame")
    app.settle()
    assert len(app.updates) == 1 and _shows(app.updates[0], app.ctl.hand_geometry)
    app.release()
    assert app.canvas.film is None and app.canvas.gpu_widget.displayed_angle() == pytest.approx(-5.0)


def test_an_auto_crop_goes_on_from_where_the_last_drag_left_it(app, monkeypatch):
    app.open(auto=True)
    geometry = app.state.config.geometry
    app.slider.slider.setSliderDown(True)
    app.turn(6.0)
    monkeypatch.setattr(app.ctl, "request_render", lambda *_a, **_kw: None)
    app.slider.slider.setSliderDown(False)
    app.slider.slider.setSliderDown(True)
    app.turn(7.0)
    hand = app.ctl.hand_geometry
    carried = fit_crop_to_photo(carry_rect(geometry.crop_rect, (400, 600), geometry, hand), (400, 600), hand)
    assert hand.crop_rect == pytest.approx(carried, abs=2e-3)
    monkeypatch.undo()
    app.release()


@pytest.mark.parametrize("tool", [ToolMode.NONE, ToolMode.CROP_MANUAL])
@pytest.mark.parametrize("name", ["fine_rot_slider", "converge_v_slider"])
def test_a_copy_that_is_let_go_after_a_pause_measures_its_last_step(app, name, tool):
    """The sidebar syncs in the pause, and the copy then has nothing to commit."""
    app.open()
    app.ctl.set_active_tool(tool)
    app.settle()
    source = getattr(app.sidebar, name)
    copy = mirror_slider(source)
    copy.slider.setSliderDown(True)
    copy.slider.setValue(copy._to_int(4.0))
    QTest.qWait(30)
    _until(lambda: source.value() == copy.value(), "the copy drives the slider")
    source._last_committed_value = source.value()
    app.settle()
    copy.slider.setSliderDown(False)
    app.settle()
    assert app.state.last_metrics["interactive"] is False and not app.ctl._unsettled
    sip.delete(copy)


@pytest.mark.parametrize("name", ["fine_rot_slider", "converge_v_slider"])
def test_a_wheel_step_in_the_crop_tool_turns_and_measures(app, name):
    app.open()
    app.crop_tool()
    slider = getattr(app.sidebar, name).slider
    app.updates.clear()
    for _ in range(3):
        slider.triggerAction(slider.SliderAction.SliderSingleStepAdd)
        QTest.qWait(40)
    app.settle()
    geometry = app.state.config.geometry
    assert geometry != GeometryConfig(crop_rect=_CROP) and _shows(app.canvas.film, geometry)
    assert app.updates


def test_a_corner_dragged_after_a_turn_stays_where_it_was_dropped(app):
    app.open()
    app.slider.slider.setSliderDown(True)
    app.turn(3.0)
    app.slider.slider.setSliderDown(False)
    app.crop_tool()
    x1, y1, x2, y2 = app.state.config.geometry.crop_rect
    for corner in ((x2 - 0.1, y2 - 0.1), (x2 - 0.2, y2 - 0.2)):
        box = app.overlay._crop_rect_norm
        app.mouse(QEvent.Type.MouseButtonPress, app.overlay._norm_to_screen(box[2], box[3]))
        for _ in range(2):
            app.mouse(QEvent.Type.MouseMove, app.overlay._norm_to_screen(*corner))
        app.mouse(QEvent.Type.MouseButtonRelease, app.overlay._norm_to_screen(*corner))
        app.settle()
        assert app.state.config.geometry.crop_rect == pytest.approx((x1, y1, *corner), abs=0.01)
        assert app.overlay._crop_rect_norm == pytest.approx(app.state.config.geometry.crop_rect)


def test_a_panel_that_hides_under_the_hand_keeps_the_drag(app):
    """Qt sends the moves and the release to the slider all the same."""
    app.open()
    app.win.right_panel.show_tab_by_key("geometry")
    source = app.slider
    source.slider.setSliderDown(True)
    source.slider.setValue(source._to_int(2.0))
    QTest.qWait(40)
    assert source.slider.isVisible()
    app.sidebar.hide()
    try:
        assert source.slider.isSliderDown()
        source.slider.setValue(source._to_int(4.0))
        source.slider.setSliderDown(False)
        app.settle()
    finally:
        app.sidebar.show()
    saved = app.ctl.session.repo.load_file_settings("photo").geometry
    assert saved == app.state.config.geometry and app.state.last_metrics["interactive"] is False


def test_escape_under_the_hand_takes_the_angle_back(app):
    app.open()
    app.crop_tool()
    copy = app.win.toolbar._tool_slider
    copy.slider.setSliderDown(True)
    copy.slider.setValue(copy._to_int(5.0))
    QTest.qWait(40)
    assert app.state.config.geometry.fine_rotation == pytest.approx(-5.0)
    app.ctl.revert_active_tool()
    app.settle()
    saved = app.ctl.session.repo.load_file_settings("photo").geometry
    assert app.state.config.geometry.fine_rotation == saved.fine_rotation == 0.0
    assert app.ctl.hand_geometry is None and not app.ctl._warping


def test_a_zoomed_in_crop_tool_stays_on_its_detail_until_the_canvas_fits(app):
    app.open()
    app.crop_tool()
    app.canvas.set_zoom(4.0)
    before = _drawn(app)
    app.slider.slider.setSliderDown(True)
    for angle in (3.0, 9.0, 14.0):
        app.turn(angle)
        assert _drawn(app) == before and _shows(app.canvas.film, app.ctl.hand_geometry)
    app.release()
    assert _drawn(app) == before

    app.canvas.fit_to_window()
    assert app.canvas.film.placement == film_view(app.state.config.geometry, (400, 600)).placement
    app.canvas.set_zoom(4.0)
    app.ctl.apply_config(replace(app.state.config, geometry=replace(app.state.config.geometry, rotation=1)), persist=False)
    app.settle()
    assert app.canvas.film.placement == film_view(app.state.config.geometry, (400, 600)).placement, "a film that stands another way"


@pytest.mark.parametrize("zoom", [math.nextafter(1.0, 2.0), 0.9], ids=["wheel in and out", "zoomed out"])
def test_a_canvas_next_to_its_fit_shows_all_of_the_film(app, zoom):
    app.open(crop=None)
    app.canvas.set_zoom(zoom)
    app.drag(14.0)
    assert app.canvas.film.placement == film_view(app.ctl.hand_geometry, (400, 600)).placement
    app.release()

    app.crop_tool()
    app.canvas.set_zoom(4.0)
    app.turn(30.0)
    app.settle()
    fitted = film_view(app.state.config.geometry, (400, 600)).placement
    assert app.canvas.film.placement != fitted
    app.canvas.set_zoom(zoom)
    assert app.canvas.film.placement == fitted


def test_a_film_that_lands_while_its_source_loads_again_is_dropped(app):
    app.open()
    app.crop_tool()
    app.updates.clear()
    raw, app.state.preview_raw = app.state.preview_raw, None
    app.win._on_image_updated()
    assert not app.updates
    app.state.preview_raw = raw


def test_a_peek_in_the_crop_tool_is_not_drawn_as_a_film(app):
    app.open()
    app.crop_tool()
    app.updates.clear()
    app.ctl.toggle_negative_peek(True)
    app.ctl.toggle_negative_peek(False)
    app.settle()
    assert app.updates[0] is None and app.updates[-1] is not None


def _draw_level(app) -> None:
    """A line on the canvas along an edge that is off level."""
    app.ctl.set_active_tool(ToolMode.STRAIGHTEN)
    at = app.overlay._content_view_rect().center()
    app.mouse(QEvent.Type.MouseButtonPress, at - QPointF(100.0, -4.0))
    app.mouse(QEvent.Type.MouseMove, at + QPointF(100.0, -4.0))
    app.mouse(QEvent.Type.MouseButtonRelease, at + QPointF(100.0, -4.0))


def _on_canvas(app) -> np.ndarray:
    """The picture that the canvas shows, without the marks over it."""
    picture = app.canvas.gpu_widget.grab().toImage().convertToFormat(QImage.Format.Format_RGB32)
    bits = picture.constBits()
    bits.setsize(picture.sizeInBytes())
    return np.frombuffer(bits, np.uint8).reshape(picture.height(), -1, 4)[:, : picture.width(), :3].astype(float)


def test_a_level_line_turns_the_photo_before_its_print_is_asked_for(app, monkeypatch):
    app.open()
    gpu, order = app.canvas.gpu_widget, []
    draw = gpu._draw_now
    monkeypatch.setattr(gpu, "_draw_now", lambda: (order.append(gpu.film), draw()))
    before, bitmap = app.state.undo_index, gpu._bitmap()
    asked = lambda task: order.append((task.interactive, task.rotation_view, gpu._bitmap() is not bitmap))  # noqa: E731
    app.ctl.render_requested.connect(asked)
    try:
        _draw_level(app)
        turned = app.state.config.geometry.fine_rotation
        assert abs(turned) > 1.0 and app.state.active_tool == ToolMode.NONE and app.state.undo_index == before + 1
        assert order == [app.canvas.film, (False, False, True)], "drawn first, then one render of the print"
        assert app.canvas.film is not None and app.slider.value() == pytest.approx(-turned, abs=0.01) and app.overlay._rotation_grid_visible
        app.settle()
    finally:
        app.ctl.render_requested.disconnect(asked)
    assert app.updates == [None] and app.canvas.film is None and gpu.displayed_angle() == turned


@pytest.mark.parametrize("photo", ["auto crop", "crop at the edge", "no crop", "second line", "zoomed in", "off a slider"])
def test_the_print_after_a_level_line_lands_where_the_photo_already_is(app, monkeypatch, photo):
    """A turned crop can shrink to stay on the photo. The picture must not grow when the print lands."""
    app.open(crop=None if photo == "no crop" else (0.02, 0.03, 0.97, 0.98), auto=photo == "auto crop")
    if photo == "zoomed in":
        app.canvas.set_zoom(1.6)
        app.settle()
    before, rect = _on_canvas(app), app.state.config.geometry.crop_rect
    waiting = []
    with monkeypatch.context() as held:
        held.setattr(app.ctl, "_emit_render", waiting.append)
        _draw_level(app)
        if photo == "second line":
            _draw_level(app)
        if photo == "off a slider":
            app.slider.slider.setSliderDown(True)
            app.slider.slider.setValue(app.slider._to_int(app.slider.value() + 1.5))
            app.slider.slider.setSliderDown(False)
        app.canvas.gpu_widget._draw_now()
        shown, box = _on_canvas(app), app.overlay._film_box()
    assert waiting and app.canvas.film is not None
    app.ctl._emit_render(waiting[0])
    app.settle()
    assert app.canvas.film is None and (rect is None or app.state.config.geometry.crop_rect != rect), "the crop shrinks"
    print_ = app.overlay._content_view_rect()
    assert (box.topLeft() - print_.topLeft()).manhattanLength() < 1.0 and (box.bottomRight() - print_.bottomRight()).manhattanLength() < 1.0
    landed = _on_canvas(app)
    assert np.abs(shown - landed).mean() < 0.25 * np.abs(before - landed).mean()


@pytest.mark.parametrize("why", ["border", "split", "compare held", "no GPU canvas", "strip in its texture", "retouch tool"])
def test_a_level_line_waits_for_the_print_where_the_canvas_cannot_turn_the_old_one(app, monkeypatch, why):
    app.open(border=0.5 if why == "border" else 0.0)
    if why == "split":
        app.ctl.toggle_compare()
    if why == "compare held":
        app.ctl.begin_compare_hold()
    if why == "no GPU canvas":
        monkeypatch.setattr(app.state, "gpu_viewport_failed", "no surface")
        app.ctl.request_render()
    app.settle()
    drawn = []
    monkeypatch.setattr(app.canvas.gpu_widget, "_draw_now", lambda: drawn.append(True))
    if why == "strip in its texture":
        app.ctl._pool_overwrites += 1
        monkeypatch.setattr(app.canvas.gpu_widget, "keep_ready", lambda: drawn.append(True))
    _hold_renders(app, monkeypatch)
    if why == "retouch tool":
        app.ctl.set_active_tool(ToolMode.DUST_PICK)
        app.slider.adjust_by(4.0)
        assert app.overlay._retouch_view_open(), "a click still heals"
    else:
        _draw_level(app)
    held, app.state.compare_hold = app.state.compare_hold, False
    assert held == (why == "compare held")
    assert app.state.config.geometry.fine_rotation != 0.0 and app.canvas.film is None and not drawn


@pytest.mark.parametrize("kind", ["click", "stroke", "scratch, double click", "scratch, Enter", "scratch, button", "exclusion"])
def test_a_repair_on_a_print_that_stands_in_goes_where_it_would_on_the_next_print(app, monkeypatch, kind):
    app.open(crop=(0.1, 0.2, 0.6, 0.9))
    overlay, edit = app.overlay, app.state.config
    app.ctl.session.update_config(replace(edit, retouch=replace(edit.retouch, dust_remove=True)), render=False)
    button = Qt.MouseButton.RightButton if kind == "exclusion" else Qt.MouseButton.LeftButton

    def repair(start: QPointF, end: QPointF) -> list:
        before = app.state.config
        app.mouse(QEvent.Type.MouseButtonPress, start, button)
        if "scratch" in kind:
            app.mouse(QEvent.Type.MouseButtonRelease, start)
            for pos in (end, start + QPointF(0.0, 40.0)):  # Backspace takes the last one away
                app.mouse(QEvent.Type.MouseButtonPress, pos)
            overlay.handle_retouch_backspace()
            if "Enter" in kind:
                overlay.finish_in_progress()
            elif "button" in kind:
                overlay.confirm_scratch()
            else:
                app.mouse(QEvent.Type.MouseButtonDblClick, end)
        else:
            app.mouse(QEvent.Type.MouseMove, end, button)
            app.mouse(QEvent.Type.MouseButtonRelease, end, button)
        assert not overlay.has_scratch_points()
        after = app.state.config.retouch
        app.ctl.session.update_config(before, render=False)
        return [points for points, *_ in (*after.manual_heal_strokes, *after.dust_exclusion_strokes)]

    with monkeypatch.context() as held:
        _hold_renders(app, held)
        app.slider.adjust_by(4.0)
        tools = {"scratch": ToolMode.SCRATCH_PICK, "exclusion": ToolMode.NONE}
        app.ctl.set_active_tool(tools.get(kind.split(",")[0], ToolMode.DUST_PICK))
        box = overlay._film_box()
        spot = box.topLeft() + QPointF(box.width() * 0.3, box.height() * 0.7)
        # A stroke ends at the edge of the crop.
        line = spot, spot + QPointF(*{"click": (0.0, 0.0), "stroke": (-box.width(), -30.0)}.get(kind, (90.0, -30.0)))
        ahead = repair(*line)
        beside = box.topLeft() - QPointF(8.0, -20.0)
        assert app.canvas.film.paper is not None and not repair(beside, beside)
        app.let_go()
    assert app.canvas.film is None
    landed = repair(*line)
    assert len(ahead) == len(landed) == 1 and (len(ahead[0]) > 1) is (kind != "click")
    assert np.allclose(ahead[0], landed[0], atol=0.003)


@pytest.mark.parametrize("end", ["let go", "dropped"])
def test_the_canvas_keeps_drawing_while_a_level_line_is_held(app, monkeypatch, end):
    app.open()
    overlay, drawn, draw = app.overlay, [], app.canvas.gpu_widget._draw_frame
    monkeypatch.setattr(app.canvas.gpu_widget, "_draw_frame", lambda: (drawn.append(overlay._straighten_p1 is not None), draw()))
    monkeypatch.setattr(app.ctl, "request_render", lambda **_kw: None)
    assert overlay_module._KEEP_READY_MS < 800, "macOS puts the memory away after about a second"
    monkeypatch.setattr(overlay_module, "_KEEP_READY_MS", 20)
    app.ctl.set_active_tool(ToolMode.STRAIGHTEN)
    at = overlay._content_view_rect().center()
    asked, keep = [], app.canvas.gpu_widget.keep_ready
    monkeypatch.setattr(app.canvas.gpu_widget, "keep_ready", lambda: (asked.append(True), keep()))
    app.mouse(QEvent.Type.MouseButtonPress, at)
    assert asked, "a short line gets no later chance"
    _until(lambda: drawn.count(True) >= 3, "the canvas draws with the mouse at rest")
    if end == "let go":
        app.mouse(QEvent.Type.MouseMove, at + QPointF(80.0, 5.0))
        app.mouse(QEvent.Type.MouseButtonRelease, at + QPointF(80.0, 5.0))
    else:
        app.ctl.set_active_tool(ToolMode.NONE)
    app.settle()
    rest = len(drawn)
    QTest.qWait(100)
    assert len(drawn) == rest, "nothing is left to wait for"


@pytest.mark.parametrize("print_", ["there", "on its way"])
def test_an_undo_after_a_level_line_shows_the_print_as_it_was(app, monkeypatch, print_):
    app.open(crop=(0.1, 0.1, 0.9, 0.9))
    app.ctl.apply_config(app.state.config, persist=True)
    app.settle()
    before = _on_canvas(app)
    with monkeypatch.context() as held:
        if print_ == "on its way":
            _hold_renders(app, held)
        _draw_level(app)
        if print_ == "there":
            app.settle()
            _hold_renders(app, held)
        leveled = _on_canvas(app)
        app.ctl.session.undo()
        _until(lambda: not app.ctl._render_debounce.isActive(), "a render is asked for")
        early = _on_canvas(app)
        inside = np.s_[early.shape[0] // 4 : -early.shape[0] // 4, early.shape[1] // 4 : -early.shape[1] // 4]
        assert np.abs(early - before)[inside].mean() < 0.3 * np.abs(leveled - before)[inside].mean(), "ahead of any render"
        app.let_go()
    assert app.state.config.geometry.fine_rotation == 0.0 == app.canvas.gpu_widget.displayed_angle() and app.canvas.film is None


@pytest.mark.parametrize("tool", [ToolMode.NONE, ToolMode.CROP_MANUAL])
def test_the_slider_turns_a_print_that_stands_in(app, monkeypatch, tool):
    app.open()
    _hold_renders(app, monkeypatch)
    _draw_level(app)
    app.ctl.set_active_tool(tool)
    shown = app.canvas.film
    app.slider.slider.setSliderDown(True)
    app.slider.slider.setValue(app.slider._to_int(app.slider.value() + 4.0))
    film, hand = app.canvas.film, film_view(app.ctl.hand_geometry, (400, 600))
    # The same print lies under both, so only the turn is between them.
    turn = np.linalg.inv(shown.to_film) @ film.to_film
    leveled = film_view(app.state.config.geometry, (400, 600))
    assert np.allclose(turn, np.linalg.inv(leveled.to_film) @ hand.to_film) and not np.allclose(turn, np.eye(3))


@pytest.mark.parametrize("crop", ["wider", "moved", "narrower", "none, from the whole photo"])
def test_a_turn_with_another_crop_waits_where_the_print_lacks_the_picture(app, monkeypatch, crop):
    """An undo, a paste or a reset can do both. The edge pixels of a small print would fill the canvas."""
    before = None if "none" in crop else (0.3, 0.3, 0.6, 0.7)
    app.open(crop=before)
    _hold_renders(app, monkeypatch)
    after = {"wider": None, "moved": (0.6, 0.3, 0.9, 0.7), "narrower": (0.35, 0.35, 0.55, 0.65)}.get(crop)
    geometry = replace(app.state.config.geometry, crop_rect=after, fine_rotation=40.0 if before is None else 3.0)
    app.ctl.apply_config(replace(app.state.config, geometry=geometry), persist=False)
    assert (app.canvas.film is None) == (crop in ("wider", "moved"))


def test_the_crop_tool_shows_the_part_of_the_film_that_the_print_has(app, monkeypatch):
    """The crop can be anywhere on it."""
    app.open(crop=(0.1, 0.2, 0.3, 0.5))
    _hold_renders(app, monkeypatch)
    app.ctl.apply_config(
        replace(app.state.config, geometry=replace(app.state.config.geometry, crop_rect=(0.6, 0.3, 0.9, 0.7))), persist=False
    )
    app.ctl.set_active_tool(ToolMode.CROP_MANUAL)
    assert app.canvas.film.covers == pytest.approx((0.2, 0.3), abs=0.01)


def _finds_a_crop(monkeypatch) -> dict:
    """Auto Crop with Square First, on a photo without edges: the geometry it finds."""
    found = dict(fine_rotation=2.0, crop_rect=(0.1, 0.1, 0.8, 0.8))
    monkeypatch.setattr(image_processor, "squared_geometry", lambda _img, geometry, _mode: (replace(geometry, fine_rotation=2.0), None))
    monkeypatch.setattr(image_processor, "resolve_autocrop_rect", lambda *_: found["crop_rect"])
    return found


def test_a_print_with_the_crop_it_found_is_not_turned_again(app, monkeypatch):
    """An edit that asks for no render, made meanwhile, leaves the print as it is."""
    app.open(crop=None)
    found = _finds_a_crop(monkeypatch)
    _hold_renders(app, monkeypatch)
    armed = with_auto_crop(replace(app.state.config, geometry=replace(app.state.config.geometry, autocrop_square=True)), True)
    app.ctl.apply_config(armed, persist=False)
    process = replace(app.state.config.process, lock_bounds=True)
    app.ctl.session.update_config(replace(app.state.config, process=process), render=False)
    app.let_go()
    app.settle()
    printed = app.state.last_metrics["render_identity"][1].geometry
    for geometry in (app.state.config.geometry, printed):
        assert geometry.fine_rotation == found["fine_rotation"] and geometry.crop_rect == pytest.approx(found["crop_rect"], abs=0.05)
    assert app.canvas.film is None


def test_a_print_is_named_after_the_edit_with_the_crop_it_found(app, monkeypatch):
    app.open(crop=None)
    _finds_a_crop(monkeypatch)
    app.ctl.apply_config(with_auto_crop(app.state.config, True), persist=False)
    app.settle()
    assert app.state.config.geometry.crop_rect is not None
    assert app.state.last_metrics["render_identity"][1] is app.state.config


@pytest.mark.parametrize("hand", [False, True], ids=["crop tool", "slider down"])
def test_the_crop_that_a_dropped_print_found_is_kept(app, monkeypatch, hand):
    """The crop tool's film is a small proxy, on which Auto Crop can find another one. A drag has its own crop."""
    app.open(crop=None)
    _finds_a_crop(monkeypatch)
    if hand:
        app.slider.slider.setSliderDown(True)
        app.turn(1.0)
        _until(lambda: app.canvas.film is not None, "the film arrives")
        app.settle()
    dropped, kept, keep = [], [], app.ctl._freeze_resolved_auto_crop
    monkeypatch.setattr(app.ctl, "_freeze_resolved_auto_crop", lambda m: (kept.append(bool(m.get("dropped"))), keep(m)))
    monkeypatch.setattr(app.ctl, "_freeze_resolved_meter", lambda m: dropped.append(bool(m.get("dropped"))))
    _hold_renders(app, monkeypatch)
    if hand:
        app.slider.slider.setSliderDown(False)
    app.ctl.apply_config(with_auto_crop(app.state.config, True), persist=False)
    if hand:
        app.slider.slider.setSliderDown(True)
        app.turn(3.0)
    else:
        app.ctl.set_active_tool(ToolMode.CROP_MANUAL)
    app.let_go()
    assert True in dropped and (True in kept) is not hand


@pytest.mark.parametrize("hand", [False, True], ids=["crop tool", "and slider down"])
def test_the_meters_of_a_print_that_lands_under_the_crop_tool_are_kept(app, monkeypatch, hand):
    """The Auto Density and Auto Grade sliders read them, and no other print comes while the tool is open."""
    app.open()
    app.state.auto_meters.clear()
    _hold_renders(app, monkeypatch)
    app.ctl.apply_config(replace(app.state.config, exposure=replace(app.state.config.exposure, density=1.2)), persist=False)
    app.ctl.set_active_tool(ToolMode.CROP_MANUAL)
    if hand:
        app.slider.slider.setSliderDown(True)
        app.turn(1.0)
    app.let_go()
    assert app.canvas.film.covers == (1.0, 1.0) and app.state.auto_meters["photo"]


def test_a_reference_pinned_before_the_film_lands_is_the_print(app, monkeypatch):
    app.open(crop=(0.1, 0.2, 0.6, 0.9))
    print_ = app.overlay.shown_frame()
    _hold_renders(app, monkeypatch)
    app.ctl.set_active_tool(ToolMode.CROP_MANUAL)
    assert app.canvas.film.covers != (1.0, 1.0)
    assert np.array_equal(app.overlay.shown_frame(), print_)


def test_an_edit_that_turns_nothing_leaves_the_print_that_stands_in(app, monkeypatch):
    """Each step of a Print Density drag would draw the canvas again, and wait for it."""
    app.open()
    _hold_renders(app, monkeypatch)
    _draw_level(app)
    film, drawn = app.canvas.film, []
    monkeypatch.setattr(app.canvas.gpu_widget, "_draw_now", lambda: drawn.append(True))
    app.ctl.apply_config(replace(app.state.config, exposure=replace(app.state.config.exposure, density=1.2)), persist=False)
    assert app.canvas.film is film and not drawn


@pytest.mark.parametrize("next_", ["slider", "crop tool", "undo"])
def test_a_photo_that_loads_again_keeps_the_print_that_stands_in(app, monkeypatch, next_):
    """HQ, or a change of photo and back, starts over with no print, while the canvas still shows the last one."""
    app.open()
    _hold_renders(app, monkeypatch)
    _draw_level(app)
    film = app.canvas.film
    app.state.last_metrics.pop("render_identity")
    if next_ == "slider":
        app.slider.slider.setSliderDown(True)
        app.turn(5.0)
    elif next_ == "crop tool":
        app.ctl.set_active_tool(ToolMode.CROP_MANUAL)
    else:
        app.ctl.apply_config(app.state.config, persist=False)
    app.win._place_film()
    assert app.canvas.film is film


def test_a_print_never_lands_in_the_texture_that_stands_in_for_it(app, monkeypatch):
    """A large print has one texture, and the canvas can go on drawing it, turned or in the crop tool."""
    app.open()
    small = replace(APP_CONFIG, preview_render_size=64)
    monkeypatch.setattr(gpu_engine, "APP_CONFIG", small)
    shown = []
    for density in (1.0, 1.1):
        app.ctl.apply_config(replace(app.state.config, exposure=replace(app.state.config.exposure, density=density)), persist=False)
        app.settle()
        shown.append(app.state.last_metrics["base_positive"])
    assert shown[0] is shown[1]
    x1, y1, x2, y2 = app.state.config.geometry.crop_rect
    for change in (dict(fine_rotation=0.5), dict(crop_rect=(x1 - 0.1, y1, x2 - 0.1, y2))):
        last = app.state.last_metrics["base_positive"]
        app.ctl.apply_config(replace(app.state.config, geometry=replace(app.state.config.geometry, **change)), persist=False)
        app.settle()
        assert app.state.last_metrics["base_positive"] is not last, change


@pytest.mark.parametrize("ahead_of", ["the film", "the film with a border", "the print"])
def test_a_navigator_click_before_the_print_lands_goes_to_that_spot(app, monkeypatch, ahead_of):
    app.open(crop=(0.05, 0.3, 0.5, 0.95), border=1.0 if "border" in ahead_of else 0.0)
    app.canvas.set_zoom(3.0)
    app.settle()
    with monkeypatch.context() as held:
        if ahead_of == "the print":
            _hold_renders(app, held)
            _draw_level(app)
        else:
            app.slider.slider.setSliderDown(True)
            app.turn(2.0)
            _until(lambda: app.canvas.film is not None, "the film arrives")
            app.settle()
            _hold_renders(app, held)
            app.slider.slider.setSliderDown(False)
        assert app.canvas.film is not None
        app.canvas.navigator.center_requested.emit(0.25, 0.75)
        app.let_go()
    assert app.canvas.film is None
    view, middle = app.overlay._view_rect, QPointF(app.canvas.width() / 2.0, app.canvas.height() / 2.0)
    at = (middle.x() - view.x()) / view.width(), (middle.y() - view.y()) / view.height()
    assert at == pytest.approx((0.25, 0.75), abs=0.005)


def test_a_navigator_click_in_the_crop_tool_goes_to_that_spot_of_the_film(app):
    app.open(crop=(0.2, 0.3, 0.6, 0.9))
    app.ctl.set_active_tool(ToolMode.CROP_MANUAL)
    app.settle()
    app.canvas.set_zoom(3.0)
    app.canvas.navigator.center_requested.emit(0.4, 0.45)
    middle = QPointF(app.canvas.width() / 2.0, app.canvas.height() / 2.0)
    assert (app.overlay._norm_to_screen(0.4, 0.45) - middle).manhattanLength() < 1.0


@pytest.mark.parametrize("angle", [0.0, 45.0], ids=["level", "at the limit"])
def test_a_level_line_that_turns_nothing_draws_nothing(app, monkeypatch, angle):
    app.open()
    app.ctl.apply_config(replace(app.state.config, geometry=replace(app.state.config.geometry, fine_rotation=angle)), persist=False)
    app.settle()
    drawn = []
    monkeypatch.setattr(app.canvas.gpu_widget, "_draw_now", lambda: drawn.append(True))
    _hold_renders(app, monkeypatch)
    app.ctl.set_active_tool(ToolMode.STRAIGHTEN)
    app.ctl.handle_straighten_completed(angle)
    assert app.state.config.geometry.fine_rotation == angle and app.canvas.film is None and not drawn


def test_maps_and_clicks_go_with_a_print_that_stands_in_and_other_marks_wait(app, monkeypatch):
    app.open(crop=(0.03, 0.04, 0.7, 0.96))
    state, overlay, at = app.state, app.overlay, {}
    mask = LocalMask(vertices=((0.4, 0.4), (0.6, 0.4), (0.6, 0.6)), stops=0.3)
    turned_before = replace(state.config.geometry, fine_rotation=2.0)
    app.ctl.apply_config(replace(state.config, geometry=turned_before, local=replace(state.config.local, masks=(mask,))), persist=False)
    app.settle()
    for name, value in (("clipping_overlay", True), ("printing_notes", True), ("zone_highlight", 5), ("local_masks_shown", True)):
        monkeypatch.setattr(state, name, value)
    pin = ZonePin(0.5, 0.5, (0.5, 0.5, 0.5), 0.5, 5.0)
    monkeypatch.setattr(state, "zone_pins", [pin])
    monkeypatch.setattr(state, "dust_overlay_mode", "marked")
    v = overlay._view_rect
    spot = lambda: overlay._view_rect.topLeft() + QPointF(0.8 * overlay._view_rect.width(), 0.3 * overlay._view_rect.height())  # noqa: E731
    monkeypatch.setattr(state, "grain_focuser", True)
    turning = ("local_masks", "dust_overlay", "clipping_overlay", "zone_spotlight", "zone_map", "notes")
    waiting = ("zone_pins", "grain_loupe")
    monkeypatch.setattr(overlay_module, "paint_map", lambda painter, *_: at.update(notes=painter.transform().map(spot())))
    for name in (name for name in turning + waiting if name != "notes"):
        monkeypatch.setattr(overlay, f"_draw_{name}", lambda painter, *_, name=name: at.update({name: painter.transform().map(spot())}))
    _hold_renders(app, monkeypatch)

    def paint() -> None:
        at.clear()
        for zones in (False, True):
            monkeypatch.setattr(state, "zones_overlay", zones)
            overlay.grab()

    monkeypatch.setattr(overlay, "_mouse_pos", v.center())
    paint()
    assert set(at) == {*turning, *waiting} and overlay._retouch_view_open()
    level = state.config.geometry
    _draw_level(app)
    monkeypatch.setattr(overlay, "_mouse_pos", v.center())
    monkeypatch.setattr(state, "zone_pins", [pin])  # the edit drops them
    paint()

    (x1, y1, x2, y2), coming = film_view(level, (400, 600)).crop, state.config.geometry
    turn = np.linalg.inv(frame_to_film_matrix(coming, 600, 400)) @ frame_to_film_matrix(level, 600, 400)
    u, w, _ = turn @ (x1 + 0.8 * (x2 - x1), y1 + 0.3 * (y2 - y1), 1.0)
    (x1, y1, x2, y2), box = film_view(coming, (400, 600)).crop, overlay._film_box()
    expected = box.topLeft() + QPointF((u - x1) / (x2 - x1) * box.width(), (w - y1) / (y2 - y1) * box.height())
    assert (expected - v.topLeft() - QPointF(0.8 * v.width(), 0.3 * v.height())).manhattanLength() > 5.0
    assert set(at) == set(turning) and all((point - expected).manhattanLength() < 0.01 for point in at.values()), (expected, at)
    assert overlay.image_coords_at(expected) == pytest.approx((0.8, 0.3), abs=1e-5)
    assert overlay._on_shown_picture(expected) == pytest.approx((0.8, 0.3), abs=1e-5)
    assert (overlay._before_turn(expected) - spot()).manhattanLength() < 0.01
    assert not overlay._retouch_view_open(), "and so do heals, clones and lines"


def test_a_mask_handle_waits_for_the_print_after_a_level_line(app, monkeypatch):
    """Its other corners would be saved where the turned print shows them."""
    app.open()
    mask = LocalMask(vertices=((0.4, 0.4), (0.6, 0.4), (0.6, 0.6)), stops=0.3)
    app.ctl.apply_config(replace(app.state.config, local=replace(app.state.config.local, masks=(mask,))), persist=False)
    monkeypatch.setattr(app.state, "local_masks_shown", True)
    monkeypatch.setattr(app.state, "local_selected_mask", 0)
    app.settle()
    _draw_level(app)
    app.slider.slider.setSliderDown(True)
    app.slider.slider.setSliderDown(False)
    assert app.canvas.film is not None, "a click on a slider changes nothing"
    app.overlay.grab()
    corner = QPointF(app.overlay._local_mask_screen_ctrl[0][0])
    monkeypatch.setattr(app.overlay, "_before_turn", lambda pos: corner)
    assert app.overlay._try_start_vertex_edit(corner) and app.overlay._local_drag_vertex is None
    app.settle()
    app.overlay.grab()
    corner = QPointF(app.overlay._local_mask_screen_ctrl[0][0])
    assert app.overlay._try_start_vertex_edit(corner) and app.overlay._local_drag_vertex == 0
    app.overlay._local_drag_vertex = None


def test_a_slider_that_turns_the_print_leaves_its_marks_alone(app, monkeypatch):
    """The Zone Overlay keeps the whole film away, and its map stays up through a drag and the release."""
    app.open()
    _draw_level(app)
    app.settle()
    monkeypatch.setattr(app.state, "zones_overlay", True)
    _hold_renders(app, monkeypatch)
    app.slider.slider.setSliderDown(True)
    app.slider.slider.setValue(app.slider._to_int(app.slider.value() + 4.0))
    painted = []
    monkeypatch.setattr(app.overlay, "_draw_zone_map", lambda painter: painted.append(True))
    for down in (True, False):
        app.slider.slider.setSliderDown(down)
        assert app.canvas.gpu_widget._turn() != 0.0 and (app.canvas.film is None) == down
        painted.clear()
        app.overlay.grab()
        assert painted, down


def test_a_print_that_lands_in_a_drag_without_the_film_leaves_the_turn_to_the_hand(app, monkeypatch):
    app.open()
    monkeypatch.setattr(app.state, "zones_overlay", True)
    app.slider.slider.setSliderDown(True)
    with monkeypatch.context() as held:
        _hold_renders(app, held)
        app.slider.slider.setValue(app.slider._to_int(3.0))
        app.ctl.request_render(readback_metrics=False)
        app.slider.slider.setValue(app.slider._to_int(6.0))
        app.updates.clear()
        vars(app.ctl).pop("_emit_render")
        app.ctl._emit_render(app.held.pop())
        _until(lambda: app.updates, "the print of an earlier step")
    assert app.updates[0] is None and app.canvas.film is None


def test_the_recipe_stays_in_the_corner_of_a_print_that_stands_in(app, monkeypatch):
    app.open(crop=(0.1, 0.2, 0.6, 0.9))
    mask = LocalMask(vertices=((0.4, 0.4), (0.6, 0.4), (0.6, 0.6)), stops=0.3)
    app.ctl.apply_config(replace(app.state.config, local=replace(app.state.config.local, masks=(mask,))), persist=False)
    app.settle()
    monkeypatch.setattr(app.state, "printing_notes", True)
    corners: list[QPointF] = []
    monkeypatch.setattr(overlay_module, "paint_card", lambda _painter, corner, _lines: corners.append(corner))
    _hold_renders(app, monkeypatch)
    _draw_level(app)
    app.overlay.grab()
    early = corners[-1]
    app.let_go()
    app.overlay.grab()
    assert app.canvas.film is None and (early - corners[-1]).manhattanLength() < 1.0


def test_the_dust_bands_and_the_cross_lines_go_with_a_print_that_stands_in(app, monkeypatch):
    app.open(crop=(0.1, 0.2, 0.6, 0.9))
    retouch = replace(app.state.config.retouch, dust_exclusion_strokes=((((0.4, 0.4), (0.5, 0.5)), 20.0),))
    app.ctl.apply_config(replace(app.state.config, retouch=retouch), persist=False)
    app.settle()
    monkeypatch.setattr(app.state, "dust_overlay_mode", "marked")
    turns, overlay = [], app.overlay
    monkeypatch.setattr(overlay, "_fill_brush_band", lambda painter, *_: turns.append(painter.transform().m12()))
    _hold_renders(app, monkeypatch)
    app.ctl.set_active_tool(ToolMode.WB_PICK)
    app.slider.adjust_by(4.0)
    box = overlay._film_box()
    monkeypatch.setattr(overlay, "_mouse_pos", box.center())
    monkeypatch.setattr(overlay, "_exclude_drag_pts", [box.center()])
    image = QImage(overlay.size(), QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    turns.clear()  # a platform may repaint the overlay as soon as the tool changes
    painter = QPainter(image)
    overlay._draw_ui(painter)
    painter.end()
    row = [image.pixelColor(x, round(box.center().y())).alpha() for x in range(image.width())]
    assert any(row[round(box.left()) + 2 : round(box.right()) - 2]) and not any(row[: int(box.left()) - 2] + row[int(box.right()) + 3 :])
    assert len(turns) == 2 and abs(turns[0]) > 0.01 and turns[1] == 0.0, "the one under the mouse stays under it"


def test_a_level_line_places_a_film_that_is_still_up(app, monkeypatch):
    app.open()
    app.slider.slider.setSliderDown(True)
    app.slider.slider.setValue(app.slider._to_int(3.0))
    _until(lambda: app.canvas.film is not None, "the film lands")
    _hold_renders(app, monkeypatch)
    app.slider.slider.setSliderDown(False)
    _draw_level(app)
    assert _shows(app.canvas.film, app.state.config.geometry)


@pytest.mark.parametrize("print_", ["there", "on its way"])
def test_the_crop_tool_opens_on_the_print_and_the_film_comes_in_around_it(app, monkeypatch, print_):
    """The crop tool draws its frame at once. Inside a picture that is cropped already, it would show the crop twice."""
    app.open(crop=(0.1, 0.1, 0.9, 0.9))
    if print_ == "there":
        _draw_level(app)
        app.settle()
    overlay, seen = app.overlay, []
    with monkeypatch.context() as held:
        _hold_renders(app, held)
        if print_ == "on its way":
            _draw_level(app)
        app.ctl.set_active_tool(ToolMode.CROP_MANUAL)
        film, geometry = app.canvas.film, app.state.config.geometry
        assert film.paper is None and film.covers[0] < 1.0 and film.placement == film_view(geometry, (400, 600)).placement
        assert overlay._crop_rect_norm == geometry.crop_rect
        frame, early = overlay._film_box(), _on_canvas(app)
        app.updates.clear()
        app.let_go()
        seen = list(app.updates)
    assert _shows(app.canvas.film, geometry) and app.canvas.film.covers == (1.0, 1.0)
    assert [film.covers for film in seen] == [(1.0, 1.0)], "the print on its way is not shown"
    assert overlay._film_box() == frame
    ratio = early.shape[1] / app.canvas.gpu_widget.width()
    inside = np.s_[
        int((frame.top() + 9) * ratio) : int((frame.bottom() - 9) * ratio),
        int((frame.left() + 9) * ratio) : int((frame.right() - 9) * ratio),
    ]
    late = _on_canvas(app)
    assert np.abs(early - late)[inside].mean() < 0.3 * np.abs(np.roll(early, 12, axis=1) - late)[inside].mean()


def test_the_crop_tool_opens_again_on_the_film_that_is_still_up(app, monkeypatch):
    app.open()
    app.ctl.set_active_tool(ToolMode.CROP_MANUAL)
    app.settle()
    placement = app.canvas.film.placement
    _hold_renders(app, monkeypatch)
    app.ctl.set_active_tool(ToolMode.NONE)
    assert app.canvas.film.paper is not None
    app.ctl.set_active_tool(ToolMode.CROP_MANUAL)
    assert app.canvas.film.paper is None and app.canvas.film.placement == placement


def test_a_print_that_lands_under_the_crop_tool_stands_in_for_the_film(app, monkeypatch):
    """A quarter turn on its way keeps the print from before it out of the film view."""
    app.open()
    with monkeypatch.context() as held:
        held.setattr(MainWindow, "_on_render_starting", lambda _self: None)
        _draw_level(app)
        app.ctl.set_active_tool(ToolMode.CROP_MANUAL)
        app.canvas._set_film(None)
        app.settle()
    assert [film.paper for film in app.updates] == [None, None] and [film.covers[0] < 1.0 for film in app.updates] == [True, False]


@pytest.mark.parametrize("tool", ["none", "zone overlay"])
def test_a_key_turns_the_photo_at_once_and_no_older_angle_comes_back(app, monkeypatch, tool):
    """Each press of a Fine Rotation key asks for renders, which land behind the next presses."""
    app.open(crop=(0.02, 0.03, 0.97, 0.98))
    monkeypatch.setattr(app.state, "zones_overlay", tool == "zone overlay")
    gpu, drawn, order = app.canvas.gpu_widget, [], []
    draw, now = gpu._draw_frame, gpu._draw_now

    def frame() -> None:
        edit = app.state.config.geometry.fine_rotation
        drawn.append(gpu.film is not None or gpu.displayed_angle() == edit)
        draw()

    monkeypatch.setattr(gpu, "_draw_frame", frame)
    monkeypatch.setattr(gpu, "_draw_now", lambda: (order.append("draw"), now()))
    asked = lambda _task: order.append("render")  # noqa: E731
    app.ctl.render_requested.connect(asked)
    try:
        for press in range(8):
            order.clear()
            app.slider.adjust_by(0.7)
            assert app.canvas.film is not None and order[0] == "draw", press
            turned = replace(app.state.config.geometry, fine_rotation=-app.slider.value())
            coming = film_view(turned, (400, 600)).crop
            assert app.canvas.film.crop == pytest.approx(coming) and app.canvas.film.paper is not None
            QTest.qWait(30)
        app.settle()
    finally:
        app.ctl.render_requested.disconnect(asked)
    assert (
        all(drawn) and app.canvas.film is None and gpu.displayed_angle() == app.state.config.geometry.fine_rotation == pytest.approx(-5.6)
    )


def test_the_box_of_the_trimmed_corners_shows_from_the_line_on(app, monkeypatch):
    """Crop Empty Corners shows for a second what it cuts off, around the print that stands in as around the next."""
    app.open(crop=None)
    app.ctl.apply_config(replace(app.state.config, geometry=replace(app.state.config.geometry, crop_to_valid=True)), persist=False)
    app.settle()
    boxes = []
    monkeypatch.setattr(app.overlay, "_draw_crop_preview", lambda _painter, rect: boxes.append(QRectF(rect)))
    _draw_level(app)
    app.overlay.grab()
    assert app.canvas.film is not None and boxes
    first = boxes[-1]
    app.settle()
    app.overlay.grab()
    last = boxes[-1]
    assert app.canvas.film is None and (first.topLeft() - last.topLeft()).manhattanLength() < 1.0
    assert (first.bottomRight() - last.bottomRight()).manhattanLength() < 1.0


def _fills_with_red(app, monkeypatch, layer: str):
    """A layer of marks that would cover the whole canvas, and what is left of it: is this point red?"""
    everywhere = QRectF(-9999.0, -9999.0, 19999.0, 19999.0)
    monkeypatch.setattr(app.overlay, layer, lambda painter, *_: painter.fillRect(everywhere, QColor(255, 0, 0)))
    monkeypatch.setattr(app.state, "local_masks_shown", True)
    monkeypatch.setattr(app.state, "dust_overlay_mode", "marked")

    def red(at: QPointF) -> bool:
        picture = app.overlay.grab().toImage()
        color = picture.pixelColor((at * picture.devicePixelRatio()).toPoint())
        return color.red() > 200 and color.green() < 60

    return red


def test_the_marks_of_a_print_that_stands_in_stay_on_the_print(app, monkeypatch):
    app.open()
    mask = LocalMask(vertices=((0.4, 0.4), (0.6, 0.4), (0.6, 0.6)), stops=0.3)
    app.ctl.apply_config(replace(app.state.config, local=replace(app.state.config.local, masks=(mask,))), persist=False)
    app.settle()
    red = _fills_with_red(app, monkeypatch, "_draw_local_masks")
    _hold_renders(app, monkeypatch)
    _draw_level(app)
    v = app.overlay._film_box()
    assert red(v.center() + QPointF(20.0, 31.0)) and not red(QPointF(v.left() - 6.0, v.center().y()))
    past = [at + QPointF(dx, dy) for at in (v.topLeft(), v.topRight(), v.bottomLeft(), v.bottomRight()) for dx in (-4, 4) for dy in (-4, 4)]
    assert not any(red(point) for point in past if not v.contains(point)), "the clip stays level"


def test_the_marks_change_with_the_picture_as_the_film_lands_in_the_crop_tool(app, monkeypatch):
    """The print that stands in is a part of the film, so its marks have another place on it."""
    app.open()
    _hold_renders(app, monkeypatch)
    app.ctl.set_active_tool(ToolMode.CROP_MANUAL)
    assert app.canvas.film.covers != (1.0, 1.0)
    painted, draw = [], app.overlay._draw_ui

    def paint(painter):
        painted.append((bool(app.state.canvas_value("crop_preview_full")), app.overlay.film))
        draw(painter)

    monkeypatch.setattr(app.overlay, "_draw_ui", paint)
    app.let_go()
    app.overlay.repaint()
    assert painted[-1][0] and all(mapped_by_film == (view.covers == (1.0, 1.0)) for mapped_by_film, view in painted)


def test_the_crop_stays_bright_where_the_picture_ends_at_its_edges(app, monkeypatch):
    """The crop tool opens on the print, whose edges are those of the crop up to a rounding error. An earlier crop can
    share three of them."""
    app.open()
    overlay, random = app.overlay, np.random.default_rng(1)
    image = QImage(overlay.size(), QImage.Format.Format_RGB32)
    for _ in range(40):
        x, y, w, h = random.uniform((50, 0, 100, 100), (100, 50, 200, 200))
        window, area = QRectF(x, y, w, h), QPainterPath()
        corners = np.array([(x - 50, y), (x + w, y), (x + w, y + h), (x - 50, y + h)]) + random.uniform(-1e-12, 1e-12, (4, 2))
        area.addPolygon(QPolygonF([QPointF(*corner) for corner in corners]))
        area.closeSubpath()
        monkeypatch.setattr(overlay, "_shown_area", lambda: area)
        image.fill(Qt.GlobalColor.white)
        painter = QPainter(image)
        overlay._dim_around(painter, window)
        painter.end()
        assert image.pixelColor(window.center().toPoint()).lightness() == 255
        assert image.pixelColor(QPointF(x - 25, y + h / 2).toPoint()).lightness() < 128


def test_a_level_line_in_the_split_waits_for_the_print(app):
    app.open()
    app.ctl.toggle_compare()
    app.settle()
    gpu, state, tasks = app.canvas.gpu_widget, app.state, []
    app.ctl.render_requested.connect(tasks.append)
    _draw_level(app)
    app.settle()
    assert [(task.compare, task.rotation_view) for task in tasks] == [(False, False), (True, False), (False, False)]
    assert abs(state.config.geometry.fine_rotation) > 1.0 and gpu.compare_mode_code == 1 and gpu._turn() == 0.0


@pytest.mark.parametrize("shown", ["a turning print", "the film", "the film as the print"])
def test_the_marks_of_the_edit_stay_on_its_half_of_a_turning_split(app, monkeypatch, shown):
    app.open()
    app.ctl.toggle_compare()
    app.settle()
    everywhere = QRectF(-9999.0, -9999.0, 19999.0, 19999.0)
    monkeypatch.setattr(app.overlay, "_draw_dust_overlay", lambda painter, *_: painter.fillRect(everywhere, QColor(255, 0, 0)))
    monkeypatch.setattr(app.state, "dust_overlay_mode", "marked")

    def color(at: QPointF) -> QColor:
        picture = app.overlay.grab().toImage()
        return picture.pixelColor((at * picture.devicePixelRatio()).toPoint())

    def red(at: QPointF) -> bool:
        return color(at).red() > 200 and color(at).green() < 60

    app.slider.slider.setSliderDown(True)
    app.slider.slider.setValue(app.slider._to_int(5.0))
    if shown != "a turning print":
        _until(lambda: app.canvas.film is not None and app.state.compare_before_film is not None, "both films arrive")
        app.settle()
    if shown == "the film as the print":
        app.slider.slider.setSliderDown(False)
        assert app.canvas.film.paper is not None
    box = app.overlay._split_rect()
    split, y = app.overlay._split_screen_x(), box.center().y() + 31.0
    assert red(QPointF(split + 30.0, y)) and not red(QPointF(split - 30.0, y))
    if shown == "the film":
        after, before = (color(QPointF(split + x, box.top() - 12.0)) for x in (30.0, -30.0))
        assert after.red() > 40 and before.red() < 10, "nor on the film around the crop"
        assert before.alpha() > 100, "both sides are dim there"


@pytest.mark.parametrize("why", ["zone overlay", "no memory for the baseline"])
def test_a_split_without_films_turns_with_its_renders_only(app, monkeypatch, why):
    """The baseline on screen is older than the edit, so a turn on top of it goes back at each render."""
    app.open()
    app.ctl.toggle_compare()
    app.settle()
    if why == "zone overlay":
        monkeypatch.setattr(app.state, "zones_overlay", True)
    else:
        monkeypatch.setattr(app.ctl, "_no_before_film", True)
    _hold_renders(app, monkeypatch)
    app.slider.slider.setSliderDown(True)
    app.slider.slider.setValue(app.slider._to_int(5.0))
    gpu = app.canvas.gpu_widget
    assert gpu.compare_mode_code == 1 and app.canvas.film is None and gpu._turn() == 0.0


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("change", ["undo", "reset", "quarter"])
def test_a_change_under_the_hand_ends_its_drag(app, split, change):
    app.open()
    app.ctl.apply_config(replace(app.state.config, exposure=replace(app.state.config.exposure, density=1.2)), persist=True)
    if split:
        app.ctl.toggle_compare()
    app.settle()
    began = app.state.config.geometry
    app.drag(4.0)
    if change == "undo":
        app.ctl.session.undo()
    elif change == "reset":
        app.ctl.session.reset_settings()
    else:
        app.win.toolbar.rotate(1)
    app.settle()
    gpu, geometry = app.canvas.gpu_widget, app.state.config.geometry
    assert geometry.fine_rotation == (-4.0 if change == "quarter" else began.fine_rotation)
    assert app.canvas.film is None and gpu._turn() == 0.0 and gpu.compare_mode_code == int(split)
    assert gpu.displayed_angle() == pytest.approx(geometry.fine_rotation), "the print is the edit's"

    assert app.slider.slider.isSliderDown() == (change != "undo"), "an undo lets go of the slider"
    app.slider.slider.setSliderDown(True)
    app.slider.slider.setValue(app.slider._to_int(6.0))
    assert app.ctl.hand_geometry.fine_rotation == -6.0 and gpu._turn() != 0.0, "the hand goes on from there"


@pytest.mark.parametrize("split", [False, True])
def test_an_edit_from_a_key_leaves_the_film_under_a_moving_hand(app, split):
    """The slider's edit follows a tick after the hand, which is no undo."""
    app.open()
    if split:
        app.ctl.toggle_compare()
        app.settle()
    app.drag(4.0)
    app.settle()
    app.slider.slider.setValue(app.slider._to_int(5.0))
    config = app.state.config
    assert config.geometry.fine_rotation == -4.0 and app.ctl.hand_geometry.fine_rotation == -5.0
    app.ctl.apply_config(replace(config, exposure=replace(config.exposure, density=1.3)), persist=True)
    assert app.ctl.hand_geometry is not None and app.canvas.film.paper is None
    app.turn(6.0)
    assert app.canvas.film.paper is None and app.state.config.geometry.fine_rotation == -6.0


@pytest.mark.parametrize("change", ["quarter", "flip", "offset", "process"])
def test_a_key_that_changes_the_baseline_leaves_both_films_under_a_moving_hand(app, monkeypatch, change):
    app.open()
    app.ctl.toggle_compare()
    app.settle()
    app.drag(4.0)
    app.settle()
    gpu, state, drawn, draw = app.canvas.gpu_widget, app.state, [], app.canvas.gpu_widget._draw_frame

    def checked() -> None:
        draw()
        film = app.canvas.film
        drawn.append(film is not None and film.paper is None and gpu.compare_mode_code == 1 and gpu.before_film is not None)

    def press() -> None:
        process = state.config.process
        {
            "quarter": lambda: app.win.toolbar.rotate(1),
            "flip": lambda: app.win.toolbar.flip("horizontal"),
            "offset": app.win.shortcut_manager._actions["offset_inc"],
            "process": lambda: app.ctl.apply_config(
                replace(state.config, process=replace(process, white_point_offset=process.white_point_offset + 0.1)), persist=True
            ),
        }[change]()

    monkeypatch.setattr(gpu, "_draw_frame", checked)
    _hold_renders(app, monkeypatch)
    press()
    _until(lambda: app.held, "the print of that edit is asked for")
    assert not app.held[0].compare and not app.held[0].rotation_view
    app.turn(5.0)
    app.let_go()
    assert drawn and all(drawn), "that print never shows"
    assert state.canvas_value("rotation_view") and state.compare_before_key == app.ctl._compare_before_key(film=True)

    drawn.clear()
    press()
    app.settle()
    assert gpu.compare_mode_code == 1
    if change == "process":
        assert drawn and all(drawn) and state.canvas_value("rotation_view"), "nor with the hand at rest"
        app.release()
    assert app.canvas.film is None and gpu.before_film is None and state.canvas_value("render_identity")[1] == state.config


def test_the_compare_key_shows_the_baseline_at_once_in_a_drag_of_the_split(app, monkeypatch):
    app.open()
    app.ctl.toggle_compare()
    app.settle()
    app.drag(4.0)
    app.settle()
    gpu, dimmed = app.canvas.gpu_widget, []
    monkeypatch.setattr(app.overlay, "_dim_around", lambda painter, window: dimmed.append(window))
    _hold_renders(app, monkeypatch)
    app.ctl.begin_compare_hold()
    assert gpu.compare_mode_code == 2 and gpu.before_film is not None and app.held == []
    app.overlay.grab()
    assert dimmed, "dim around the crop, as before the key"
    assert app.overlay._compare_hold_target_rect() == app.overlay._film_box(), "the badge stays in the crop's corner"
    app.turn(5.0)
    assert gpu.compare_mode_code == 2 and app.held == []
    app.ctl.end_compare_hold()
    assert gpu.compare_mode_code == 1

    app.slider.slider.setSliderDown(False)
    app.ctl.begin_compare_hold()
    assert gpu.compare_mode_code == 2, "after the release too"


@pytest.mark.parametrize("opened", ["before the drag", "under the hand"])
def test_the_split_turns_with_the_hand(app, monkeypatch, opened):
    app.open()
    gpu, state = app.canvas.gpu_widget, app.state
    app.ctl.apply_config(replace(state.config, finish=replace(state.config.finish, vignette_stops=1.0)), persist=False)
    app.settle()
    drawn, draw = [], gpu._draw_frame

    def checked() -> None:
        """Every picture has the halves in one place."""
        draw()
        if gpu.compare_mode_code == 1 and gpu.before_film is not None:
            to_before, vignette = gpu.before_film
            expected = np.eye(3)
            if gpu.film is None:
                shown = state.canvas_value("render_identity")[1].geometry
                expected = print_to_texture(shown, state.compare_before_film.geometry, state.preview_raw.shape, (0.0, 0.0, 1.0, 1.0))
            drawn.append(np.allclose(to_before / to_before[2, 2], expected / expected[2, 2]) and vignette[0] == 0.0)

    monkeypatch.setattr(gpu, "_draw_frame", checked)
    if opened == "before the drag":
        app.ctl.toggle_compare()
        app.settle()
        assert gpu.compare_mode_code == 1 and gpu.before_film is None
    app.slider.slider.setSliderDown(True)
    app.slider.slider.setValue(app.slider._to_int(5.0))
    if opened == "before the drag":
        assert gpu._turn() == pytest.approx(math.radians(-5.0)) and gpu.compare_mode_code == 1, "both prints turn at once"
    else:
        app.ctl.toggle_compare()
    _until(lambda: app.canvas.film is not None and state.compare_before_film is not None, "both films arrive")
    app.settle()
    app.updates.clear()
    app.turn(8.0, 12.0)
    assert app.updates == [] and gpu.compare_mode_code == 1 and gpu.before_film is not None
    box = app.overlay._film_box()
    assert app.overlay._split_screen_x() == pytest.approx(box.center().x()) and app.overlay._hit_compare_split(box.center())
    grip = box.center()
    app.mouse(QEvent.Type.MouseButtonPress, grip)
    for share in (0.25, 0.5):
        grip.setX(box.left() + share * box.width())
        app.mouse(QEvent.Type.MouseMove, grip)
        assert state.compare_split == pytest.approx(share)
    app.mouse(QEvent.Type.MouseButtonRelease, grip)

    app.slider.slider.setSliderDown(False)
    assert app.canvas.film.paper is not None and gpu.compare_mode_code == 1 and gpu.before_film is not None
    _until(lambda: app.canvas.film is None, "the print lands")
    assert gpu.compare_mode_code == 1 and (gpu.before_film is None) == (state.compare_before_film is None)
    app.settle()
    assert state.compare_before_film is None and gpu.before_film is None and gpu.compare_mode_code == 1
    assert not any(app.updates) and drawn and all(drawn)


def test_a_baseline_the_overlay_paints_turns_with_the_render(app):
    app.open()
    app.ctl.toggle_compare()
    app.settle()
    app.state.compare_before = np.zeros((200, 300, 3), np.float32)
    app.ctl.move_rotation(5.0)
    assert app.canvas.gpu_widget._turn() == 0.0
    app.ctl.end_rotation_drag()
    app.settle()


@pytest.mark.parametrize("asks_for", ["the split", "a hold", "the flat scan", "film base", "a density drag"])
def test_the_film_of_a_release_stays_laid_out_as_the_print(app, monkeypatch, asks_for):
    app.open()
    app.drag(5.0)
    app.settle()
    _hold_renders(app, monkeypatch)
    app.slider.slider.setSliderDown(False)
    as_print, ctl = app.canvas.film, app.ctl
    assert as_print.paper is not None and app.held
    {
        "the split": ctl.toggle_compare,
        "a hold": ctl.begin_compare_hold,
        "the flat scan": ctl.toggle_flat_peek,
        "film base": lambda: ctl.set_active_tool(ToolMode.FILM_BASE),
        "a density drag": lambda: ctl.request_render(readback_metrics=False),
    }[asks_for]()
    ctl.film_moved.emit()
    assert app.canvas.film.same_as(as_print), "it does not zoom out to the whole film"
    app.let_go()
    assert app.canvas.film is None


@pytest.mark.parametrize("asks_for", ["the split", "film base"])
def test_the_film_of_the_crop_tool_stays_whole(app, monkeypatch, asks_for):
    app.open()
    app.crop_tool()
    app.settle()
    _hold_renders(app, monkeypatch)
    whole = app.canvas.film
    assert whole.paper is None
    {"the split": app.ctl.toggle_compare, "film base": lambda: app.ctl.set_active_tool(ToolMode.FILM_BASE)}[asks_for]()
    assert app.held and app.canvas.film.same_as(whole)
    app.let_go()


@pytest.mark.parametrize("up_for", ["a drag", "the crop tool"])
def test_the_film_waits_for_a_view_that_took_its_place(app, monkeypatch, up_for):
    app.open()
    if up_for == "a drag":
        app.drag(5.0)
    else:
        app.crop_tool()
    app.settle()
    _hold_renders(app, monkeypatch)
    whole = app.canvas.film
    app.ctl.toggle_flat_peek()
    app.slider.slider.setSliderDown(False)
    app.ctl.set_active_tool(ToolMode.NONE)
    assert app.canvas.film.same_as(whole), "the flat scan lands next, not the print of the edit"
    app.let_go()
    assert app.canvas.film is None


def test_the_print_of_a_release_is_shown_before_the_scan_of_a_tool(app, monkeypatch):
    """Its thumbnail comes with it."""
    app.open()
    app.drag(5.0)
    app.settle()
    _hold_renders(app, monkeypatch)
    app.slider.slider.setSliderDown(False)
    printed = app.held.pop()
    app.ctl.set_active_tool(ToolMode.FILM_BASE)
    app.ctl.render_requested.emit(printed)
    _until(lambda: app.held, "the scan is asked for")
    assert app.canvas.film is None and not app.state.last_metrics.get("crop_preview_full")
    app.let_go()


def test_the_crop_tool_closes_on_the_print_after_quick_quarter_turns(app, monkeypatch):
    app.open()
    app.crop_tool()
    app.settle()
    _hold_renders(app, monkeypatch)
    for turns in (1, 2):  # the second one while the film of the first renders
        geometry = replace(app.state.config.geometry, rotation=turns)
        app.ctl.session.update_config(replace(app.state.config, geometry=geometry), persist=False, render=False)
        app.ctl.rotate_active_display(1)
        app.ctl.request_render()
    app.let_go()
    assert app.canvas.film.paper is None
    _hold_renders(app, monkeypatch)
    app.ctl.set_active_tool(ToolMode.NONE)
    assert app.canvas.film.paper is not None
    app.let_go()


@pytest.mark.parametrize("ends", ["the drag", "the crop tool"])
def test_auto_crop_after_a_turn_leaves_the_canvas_until_its_crop_is_found(app, monkeypatch, ends):
    app.open()
    if ends == "the drag":
        app.drag(5.0)
    else:
        app.crop_tool()
    app.settle()
    _finds_a_crop(monkeypatch)
    _hold_renders(app, monkeypatch)
    app.slider.slider.setSliderDown(False)
    app.ctl.set_active_tool(ToolMode.NONE)
    as_print = app.canvas.film
    assert as_print.paper is not None
    app.ctl.apply_config(with_auto_crop(app.state.config, True), persist=False)
    assert app.canvas.film.same_as(as_print), "the whole scan does not flash"
    app.let_go()
    assert app.canvas.film is None


def test_a_zoomed_drag_keeps_the_navigator(app):
    app.open()
    app.canvas.set_zoom(3.0)
    app.settle()
    assert app.canvas.navigator.isVisible()
    app.drag(5.0)
    assert app.canvas.navigator.isVisible()
    app.release()
    assert app.canvas.film is None and app.canvas.navigator.isVisible()
    app.crop_tool()
    assert app.canvas.film is not None and not app.canvas.navigator.isVisible()


def test_the_layer_of_the_whole_film_stays_inside_the_print(app, monkeypatch):
    app.open()
    app.state.dust_overlay_mode = "ir"
    drawn = []

    def note(painter: QPainter) -> None:
        drawn.append(painter.transform().map(painter.clipPath()).boundingRect())

    monkeypatch.setattr(app.overlay, "_draw_dust_overlay", note)
    app.drag(5.0)
    app.slider.slider.setSliderDown(False)
    box = app.overlay._film_box()
    drawn.clear()
    app.overlay.grab()
    assert app.canvas.film.paper is not None and box.width() < app.overlay._view_rect.width()
    assert drawn[-1].getRect() == pytest.approx(box.getRect(), abs=2.0)


def test_the_loupe_of_the_crop_tool_shows_the_turned_picture(app, monkeypatch):
    """At the pointer, the loupe and the canvas have the same film."""
    app.open(crop=(0.2, 0.2, 0.8, 0.8))
    app.crop_tool()
    app.ctl.apply_config(replace(app.state.config, geometry=replace(app.state.config.geometry, fine_rotation=20.0)))
    app.settle()
    frame, at = app.overlay._view_rect, (0.7, 0.3)
    u, v = app.canvas.film.on_film(*at)
    rows, cols = np.mgrid[0:400, 0:600]
    picture = np.dstack([128 + cols - int(u * 600), 128 + rows - int(v * 400), np.full((400, 600), 90)]).clip(0, 255).astype(np.uint8)
    image = QImage(picture.tobytes(), 600, 400, 1800, QImage.Format.Format_RGB888).copy()
    monkeypatch.setattr(app.overlay, "_host_qimage", lambda: image)
    monkeypatch.setattr(app.state, "grain_focuser", True)
    app.overlay._mouse_pos = QPointF(frame.x() + at[0] * frame.width(), frame.y() + at[1] * frame.height())
    canvas = QImage(app.overlay.size(), QImage.Format.Format_RGB888)
    painter = QPainter(canvas)
    app.overlay._draw_grain_loupe(painter)
    painter.end()
    for up in (0, 40):
        x, y = app.canvas.film.on_film(at[0], at[1] - up / overlay_module._LOUPE_PREVIEW_MAG / 400)
        seen = canvas.pixelColor((app.overlay._mouse_pos - QPointF(0, up)).toPoint())
        assert (seen.red(), seen.green(), seen.blue()) == pytest.approx((128 + (x - u) * 600, 128 + (y - v) * 400, 90), abs=2)


class _NoRender:
    def emit(self, *_args) -> None:
        """The render thread is busy."""


def _vignette(app, stops=2.0, size=0.8, roundness=0.0) -> None:
    config = app.state.config
    finish = replace(config.finish, vignette_stops=stops, vignette_size=size, vignette_roundness=roundness)
    app.ctl.apply_config(replace(config, finish=finish), persist=False)
    app.settle()


def _pixels(image: QImage) -> np.ndarray:
    rgb = image.convertToFormat(QImage.Format.Format_RGB888)
    data = np.frombuffer(rgb.constBits().asstring(rgb.sizeInBytes()), np.uint8)
    return data.reshape(rgb.height(), rgb.bytesPerLine())[:, : 3 * rgb.width()].reshape(rgb.height(), rgb.width(), 3).astype(float)


def test_the_loupe_under_the_hand_has_the_vignette_on_screen(app, monkeypatch):
    app.open(crop=(0.1, 0.1, 0.6, 0.9))
    app.ctl.set_active_tool(ToolMode.CROP_MANUAL)
    _vignette(app, size=0.5, roundness=1.0)
    monkeypatch.setattr(app.state, "grain_focuser", True)
    monkeypatch.setattr(overlay_module, "_LOUPE_PREVIEW_MAG", 12.0)  # the glass over a small part of this small film

    def glass() -> np.ndarray:
        canvas = QImage(app.overlay.size(), QImage.Format.Format_RGB888)
        canvas.fill(0)
        painter = QPainter(canvas)
        app.overlay._draw_grain_loupe(painter)
        painter.end()
        return _pixels(canvas)

    glass()
    for angle in (4.0, 9.0, 15.0):
        app.ctl.handle_crop_rotation_changed(angle, False)
        QTest.qWait(20)
    film, frame = app.canvas.film, app.overlay._view_rect
    assert film.vignette == (2.0, 0.5, 1.0)
    for at in ((film.crop[0] + 0.03, 0.5), (film.crop[2] - 0.02, film.crop[3] - 0.02), (0.35, 0.5)):
        app.overlay._mouse_pos = QPointF(frame.x() + at[0] * frame.width(), frame.y() + at[1] * frame.height())
        seen, film_pixels = glass(), app.overlay._host_buffer()
        with monkeypatch.context() as whole:
            baked = film.vignetted_part(film_pixels, 0, 0, (film_pixels.shape[1], film_pixels.shape[0]))
            whole.setattr(app.overlay, "_display_buffer", np.ascontiguousarray(baked))
            whole.setattr(app.overlay, "film", replace(film, vignette=(0.0, 0.0, 0.0)))
            assert seen.max() > 0 and np.abs(seen - glass()).max() <= 1
    app.ctl.handle_crop_rotation_changed(15.0, True)


def test_a_pin_and_the_notes_in_the_crop_tool_have_the_picture_on_screen(app, monkeypatch):
    app.open(crop=(0.2, 0.25, 0.8, 0.75))
    geometry = replace(app.state.config.geometry, fine_rotation=10.0)
    mask = LocalMask(vertices=[(0.4, 0.4), (0.6, 0.4), (0.6, 0.6)], stops=1.0)
    app.ctl.apply_config(replace(app.state.config, geometry=geometry, local=LocalAdjustmentsConfig(masks=(mask,))), persist=False)
    _vignette(app)
    sheets = []
    monkeypatch.setattr(overlay_module, "notes_sheet", lambda image, *a: sheets.append((image, a[2])))

    def taken():
        app.overlay.printing_notes_sheet()
        return _pixels(app.win._reference_snapshot()), _pixels(sheets[-1][0]), sheets[-1][1]

    pin, notes, places = taken()
    app.crop_tool()
    assert app.canvas.film is not None
    for whole, print_ in zip(taken(), (pin, notes, places)):
        h, w = whole.shape[:2]
        x1, y1, x2, y2 = app.canvas.film.crop
        rows = ((y1 + (np.arange(40) + 0.5) / 40 * (y2 - y1)) * h).astype(int)
        cols = ((x1 + (np.arange(40) + 0.5) / 40 * (x2 - x1)) * w).astype(int)
        in_print = [((np.arange(40) + 0.5) / 40 * n).astype(int) for n in print_.shape[:2]]
        apart = np.abs(whole[np.ix_(rows, cols)] - print_[np.ix_(*in_print)])
        assert np.median(apart) <= 0.02 * print_.max(), "the crop of the frame is the print"


def test_a_pin_before_the_print_lands_is_that_print(app, monkeypatch):
    app.open(crop=(0.2, 0.25, 0.8, 0.75), border=1.0)
    _vignette(app)
    app.slider.slider.setSliderDown(True)
    app.turn(3.0, 8.0)
    app.settle()
    assert app.canvas.film.paper is None and app.overlay.printing_notes_sheet() is None
    with monkeypatch.context() as held:
        held.setattr(app.ctl, "render_requested", _NoRender())
        app.slider.slider.setSliderDown(False)
        _until(lambda: app.canvas.film.paper is not None, "the film is laid out as its print")
        early = _pixels(app.win._reference_snapshot())
        assert app.overlay.printing_notes_sheet() is None, "its masks have no place yet"
    app.ctl._is_rendering = False
    app.ctl.request_render()
    app.settle()
    assert app.canvas.film is None
    print_ = _pixels(app.win._reference_snapshot())
    assert early.shape == print_.shape and np.median(np.abs(early - print_)) <= 3.0
    assert app.overlay.printing_notes_sheet() is not None


@pytest.mark.parametrize("auto", [False, True])
def test_the_box_stays_with_the_film_under_the_canvas_handle(app, auto):
    app.open(auto=auto)
    app.crop_tool()
    before = app.overlay._crop_rect_norm
    at = QPointF(app.overlay._crop_rotation_handle_points()["right"])
    app.mouse(QEvent.Type.MouseButtonPress, at)
    for step in range(1, 8):
        app.mouse(QEvent.Type.MouseMove, at + QPointF(0.0, 12.0 * step))
        assert app.overlay._crop_rect_norm == pytest.approx(app.canvas.film.rect)
    assert app.overlay._crop_rect_norm != pytest.approx(before, abs=1e-3), "the turned photo has less room for it"
    app.mouse(QEvent.Type.MouseButtonRelease, at)
    app.settle()


def _release_before_the_print(app, angle: float) -> None:
    app.drag(angle / 2.0, angle)
    app.slider.slider.setSliderDown(False)


@pytest.mark.parametrize("case", ["drawn", "auto", "border"])
def test_a_corner_grabbed_before_the_view_lands_leaves_the_far_one(app, case):
    app.open(auto=case == "auto", border=4.0 if case == "border" else 0.0)
    if case != "border":
        _release_before_the_print(app, 8.0)
    app.ctl.set_active_tool(ToolMode.CROP_MANUAL)
    box = app.overlay._crop_rect_norm
    assert case == "border" or box == pytest.approx(app.canvas.film.rect), "the box opens on the turned photo"
    at = QPointF(app.overlay._crop_corner_screen_points()["tl"])
    app.mouse(QEvent.Type.MouseButtonPress, at)
    app.mouse(QEvent.Type.MouseMove, at + QPointF(12.0, 12.0))
    app.settle()
    app.mouse(QEvent.Type.MouseMove, at + QPointF(13.0, 12.0))
    app.mouse(QEvent.Type.MouseButtonRelease, at + QPointF(13.0, 12.0))
    app.settle()
    assert app.state.config.geometry.crop_rect[2:] == pytest.approx(box[2:], abs=2e-3)


@pytest.mark.parametrize("change", ["reset", "crop", "photo"])
def test_the_crop_tool_opens_on_the_crop_of_the_edit(app, monkeypatch, change):
    """The film on screen can be from before the last edit, or of the last photo."""
    app.open()
    _release_before_the_print(app, 8.0)
    crop = None if change == "reset" else (0.3, 0.3, 0.6, 0.6)
    if change == "photo":
        monkeypatch.setattr(app.state, "current_file_hash", "other")
    config = app.state.config
    app.ctl.apply_config(replace(config, geometry=replace(config.geometry, crop_rect=crop)), persist=False)
    app.state.active_tool = ToolMode.CROP_MANUAL
    app.win._sync_tool_buttons()
    assert app.canvas.film is not None and app.overlay._crop_rect_norm == (crop and pytest.approx(crop))


@pytest.mark.parametrize("tool", [ToolMode.KEYSTONE_LINES, ToolMode.ANALYSIS_DRAW])
def test_a_point_set_before_the_whole_frame_lands_stays_on_the_photo(app, tool):
    app.open()
    app.slider.slider.setSliderDown(True)
    app.turn(5.0)
    app.slider.slider.setSliderDown(False)
    app.crop_tool()
    ov = app.overlay
    app.ctl.set_active_tool(tool)
    rect, at = ov._view_rect, ov._norm_to_screen(0.4, 0.35)
    app.mouse(QEvent.Type.MouseButtonPress, at)
    app.settle()
    assert ov._view_rect != rect, "the frame is fitted another way"
    start = ov._keystone_draw_p1 if tool == ToolMode.KEYSTONE_LINES else ov._analysis_draw_p1
    assert ov._screen_to_norm(start) == pytest.approx((0.4, 0.35), abs=1e-3)
    ov.cancel_in_progress()


@pytest.mark.parametrize("handle", ["slider", "canvas"])
def test_an_undo_of_the_crop_under_the_hand_moves_the_box(app, handle):
    app.open()
    app.ctl.set_active_tool(ToolMode.CROP_MANUAL)
    for box in ((0.1, 0.1, 0.6, 0.9), (0.4, 0.3, 0.9, 0.9)):
        app.ctl.handle_crop_rect_changed(*box, True)
        app.settle()
    at = QPointF(app.overlay._crop_rotation_handle_points()["right"])
    if handle == "slider":
        app.slider.slider.setSliderDown(True)
        app.turn(1.0, 3.0)
    else:
        app.mouse(QEvent.Type.MouseButtonPress, at)
        for step in range(1, 6):
            app.mouse(QEvent.Type.MouseMove, at + QPointF(0.0, 8.0 * step))
        assert app.overlay._crop_drag_mode == "rotate"
    app.settle()
    for _ in range(3):
        app.ctl.session.undo()
        app.settle()
        if app.state.config.geometry.crop_rect == pytest.approx((0.1, 0.1, 0.6, 0.9)):
            break
    assert app.state.config.geometry.crop_rect == pytest.approx((0.1, 0.1, 0.6, 0.9))
    assert app.overlay._crop_rect_norm == pytest.approx((0.1, 0.1, 0.6, 0.9)) and app.canvas.film.crop == pytest.approx(
        (0.1, 0.1, 0.6, 0.9), abs=3e-3
    )
    if handle == "canvas":
        app.mouse(QEvent.Type.MouseButtonRelease, at)
        app.settle()


def test_the_marks_of_the_drag_are_on_the_turned_film(app, monkeypatch):
    app.open()
    masks = LocalAdjustmentsConfig(masks=(LocalMask(vertices=((0.2, 0.2), (0.8, 0.2), (0.5, 0.8)), stops=0.5),))
    app.ctl.apply_config(replace(app.state.config, local=masks))
    app.state.local_masks_shown = True
    app.settle()
    turns = []
    monkeypatch.setattr(app.overlay, "_draw_local_masks", lambda painter: turns.append(painter.transform()))
    app.drag(10.0)
    app.overlay.hide_rotation_guides()
    shot = QImage(app.overlay.size(), QImage.Format.Format_ARGB32_Premultiplied)
    shot.fill(0)
    app.overlay.render(shot, flags=QWidget.RenderFlag(0))

    rect, film = app.overlay._view_rect, app.canvas.film
    u, v = film.on_film(0.7, 0.3)
    on_screen = turns[-1].map(QPointF(rect.x() + u * rect.width(), rect.y() + v * rect.height()))
    assert (on_screen.x(), on_screen.y()) == pytest.approx((rect.x() + 0.7 * rect.width(), rect.y() + 0.3 * rect.height()), abs=0.5)

    box = app.overlay._film_box()
    assert shot.pixelColor(box.center().toPoint()).alpha() == 0
    assert shot.pixelColor((box.topLeft() - QPointF(20, -20)).toPoint()).alpha() > 100, "the film past the crop is dark"


def test_each_zoomed_drag_starts_from_its_own_print(app):
    """The film keeps one size for a drag, and the next drag takes its size from the print before it."""
    sizes = []
    for border in (0.0, 4.0):
        app.open(border=border)
        app.canvas.set_zoom(2.0)
        layout = app.win._print_layout
        app.drag(5.0)
        film = app.canvas.film
        assert film.placement[4] == pytest.approx(600 * print_film_scale(film_view(app.state.config.geometry, (400, 600)), layout))
        sizes.append(film.placement[4])
        app.release()
    assert sizes[1] < sizes[0] - 2.0


def _painted(app, monkeypatch) -> list:
    """The film and the picture's rect that each paint of the marks goes by."""
    seen, draw = [], app.overlay._draw_ui
    monkeypatch.setattr(app.overlay, "_draw_ui", lambda p: (seen.append((app.overlay.film, app.overlay._view_rect)), draw(p)))
    return seen


def test_the_marks_wait_for_the_photo_to_turn(app, monkeypatch):
    """The canvas shows a step only when its bitmap is back from the GPU."""
    app.open()
    app.slider.slider.setSliderDown(True)
    app.turn(1.0, 4.0)
    app.settle()
    gpu, painted = app.canvas.gpu_widget, _painted(app, monkeypatch)
    _until(lambda: gpu.film_on_screen() is app.overlay.film, "the photo is at the last step")
    first, first_rect = app.overlay.film, app.overlay._view_rect
    app.slider.slider.setValue(app.slider._to_int(9.0))
    newest, rect = app.overlay.film, app.overlay._view_rect
    assert newest is not first and rect != first_rect
    for draw in (lambda: None, lambda: gpu.canvas._subwidget._draw_and_present(force_sync=False)):
        draw()
        app.canvas.grab()
        assert painted[-1][0] is first and painted[-1][1] == first_rect
        assert app.overlay.film is newest and app.overlay._view_rect == rect
    _until(lambda: painted[-1][0] is app.overlay.film and painted[-1][1] == rect, "the marks follow the photo")


@pytest.mark.parametrize("handle", ["slider", "canvas"])
def test_the_marks_are_painted_once_for_each_picture(app, monkeypatch, handle):
    app.open()
    gpu, at = app.canvas.gpu_widget, QPointF()
    if handle == "canvas":
        app.crop_tool()
        at = QPointF(app.overlay._crop_rotation_handle_points()["right"])
        app.mouse(QEvent.Type.MouseButtonPress, at)
        app.mouse(QEvent.Type.MouseMove, at + QPointF(0.0, 10.0))
    else:
        app.slider.slider.setSliderDown(True)
        app.turn(1.0)
    app.settle()
    _until(lambda: not gpu.film_coming(), "the last picture is there")
    app.canvas.grab()
    painted, pictures, sub = _painted(app, monkeypatch), [], gpu.canvas._subwidget
    monkeypatch.setattr(app.overlay, "_late_paint", QTimer(interval=60_000, singleShot=True))  # a slow GPU sets it off
    present = sub._rc_present_bitmap
    monkeypatch.setattr(sub, "_rc_present_bitmap", lambda **kw: (pictures.append(len(painted)), present(**kw)))
    for step in range(1, 5):
        if handle == "canvas":
            app.mouse(QEvent.Type.MouseMove, at + QPointF(0.0, 10.0 + 6.0 * step))
        else:
            app.slider.slider.setValue(app.slider._to_int(1.0 + step))
        assert gpu.film_coming()
        _until(lambda: not gpu.film_coming(), "the picture arrives")
        QTest.qWait(1)
    _until(lambda: painted[-1][0] is app.overlay.film, "the last paint is for the last step")
    assert len(pictures) >= 4 and pictures == list(range(len(painted))), "each paint comes right after its picture"
    if handle == "canvas":
        app.mouse(QEvent.Type.MouseButtonRelease, at + QPointF(0.0, 34.0))


def test_the_marks_are_painted_without_the_picture_when_its_draw_fails(app, monkeypatch):
    app.open()
    app.slider.slider.setSliderDown(True)
    app.turn(1.0, 4.0)
    app.settle()
    gpu, painted = app.canvas.gpu_widget, _painted(app, monkeypatch)
    _until(lambda: not gpu.film_coming(), "the last picture is there")
    app.canvas.grab()
    painted.clear()
    monkeypatch.setattr(gpu.canvas, "request_draw", lambda *_: None)
    app.slider.slider.setValue(app.slider._to_int(9.0))
    QTest.qWait(20)
    assert not painted
    _until(lambda: painted, "the marks do not wait forever")
    assert app.overlay._rotation_grid_visible, "and not for the end of the grid, which paints too"


def test_other_paints_do_not_wait(app, monkeypatch):
    """A tool cursor asks for its own small part, and a print has no film to wait for."""
    app.open()
    gpu, painted = app.canvas.gpu_widget, _painted(app, monkeypatch)
    monkeypatch.setattr(gpu, "_draw_asked", True)
    assert app.canvas.film is None and not gpu.film_coming()
    app.slider.slider.setSliderDown(True)
    app.turn(1.0, 4.0)
    app.settle()
    _until(lambda: not gpu.film_coming(), "the last picture is there")
    app.canvas.grab()
    painted.clear()
    monkeypatch.setattr(gpu, "_draw_asked", True)
    app.overlay.update(QRect(10, 10, 40, 40))
    QTest.qWait(30)
    assert painted


def test_the_mac_menus_follow_the_real_window(app):
    """The stub in test_mac_menu_bar cannot notice a rename in the window, the session or the controller."""
    app.open()
    win, session = app.win, app.ctl.session
    bar = win.mac_menus or MacMenuBar(win)
    session.asset_model.refresh()
    win.activateWindow()
    _until(lambda: QApplication.activeWindow() is win, "the window is in front")

    def items(menu) -> dict:
        menu.aboutToShow.emit()
        return {a.text(): a for a in menu.actions() if not a.isSeparator()}

    assert items(bar.file_menu)["Export"].isEnabled() and items(bar.view_menu)["Fit to Window"].isEnabled()
    app.state.clipboard = None
    assert not items(bar.edit_menu)["Paste Settings…"].isEnabled()

    # The key and the menu item are two shortcuts with one key: it runs once, not never or twice.
    copied: list = []
    count = lambda: copied.append(1)  # noqa: E731
    session.settings_copied.connect(count)
    try:
        QTest.keyClick(win, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
        assert copied == [1]
        items(bar.edit_menu)["Copy Settings"].trigger()
        assert copied == [1, 1]
    finally:
        session.settings_copied.disconnect(count)
    assert items(bar.edit_menu)["Paste Settings…"].isEnabled()

    for text, is_on in (
        ("Before / After", lambda: app.state.compare_mode),
        ("Film Strip", win.film_strip_expanded),
        ("Controls", win.drawer.isVisible),
        ("Light Table", win.light_table_active),
        ("Reference View", win.reference_pane.isVisible),
    ):
        before = is_on()
        for expected in (not before, before):
            items(bar.view_menu)[text].trigger()
            assert is_on() is expected, text
            assert items(bar.view_menu)[text].isChecked() is expected, text
    app.settle()

    acts_on_selection = ("Show in Finder", "Move to Trash…")
    session.select_file(0)
    assert all(items(bar.file_menu)[text].isEnabled() for text in acts_on_selection)
    session.asset_model.set_filter("no such frame", False)
    win.file_browser._prune_selection_to_visible()
    assert not any(items(bar.file_menu)[text].isEnabled() for text in (*acts_on_selection, "Contact Sheet…"))
    assert items(bar.file_menu)["Export"].isEnabled() and not items(bar.edit_menu)["Reset Settings"].isEnabled()


@pytest.mark.parametrize("change", ["paper", "to_texture"])
def test_the_marks_do_not_wait_for_a_photo_shown_another_way(app, monkeypatch, change):
    app.open()
    app.slider.slider.setSliderDown(True)
    app.turn(1.0, 4.0)
    _until(lambda: app.overlay.film is not None, "the film arrives")
    painted, film = _painted(app, monkeypatch), app.overlay.film
    old = {"paper": (1.0, 1.0, 1.0), "to_texture": np.diag([-1.0, 1.0, 1.0])}[change]
    monkeypatch.setattr(app.canvas.gpu_widget, "film_on_screen", lambda: replace(film, **{change: old}))
    app.canvas.grab()
    assert painted[-1][0] is film


def test_escape_while_typing_keeps_the_crop_and_drops_a_typed_angle(app):
    app.open()
    app.win.activateWindow()
    _until(lambda: QApplication.activeWindow() is app.win, "the window is in front")
    app.ctl.set_active_tool(ToolMode.CROP_MANUAL)
    search, angle = app.win.file_browser.search_input, app.slider.spin

    app.win.toolbar.set_mode("photo")
    app.win.set_film_strip_expanded(False)
    app.win.focus_search()
    assert search.hasFocus() and app.win.toolbar.mode() == "roll"
    QTest.keyClicks(search, "zzz")
    QTest.keyClick(search, Qt.Key.Key_Escape)
    assert app.win.canvas.overlay.hasFocus()
    assert not search.hasFocus() and app.state.active_tool == ToolMode.CROP_MANUAL
    assert search.text() == "" and app.win.toolbar.mode() == "photo" and not app.win.film_strip_expanded()

    app.win.focus_search()
    app.ctl.library_search_finished.emit(3)
    QTest.keyClick(search, Qt.Key.Key_Escape)
    assert app.win.toolbar.mode() == "roll" and app.win.film_strip_expanded()

    angle.setFocus()
    angle.selectAll()
    QTest.keyClicks(angle, "3")
    QTest.keyClick(angle, Qt.Key.Key_Escape)
    assert not angle.hasFocus() and app.state.active_tool == ToolMode.NONE
    app.settle()
    assert app.state.config.geometry.fine_rotation == 0.0


def test_a_layout_from_before_the_tab_row_grew_opens_with_every_tab_once(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(MainWindow, "_maybe_restore_session", lambda self: None)
    # QTest's double click leaves the button down for the tests after it, and a pressed button reads as a drag of the edge.
    monkeypatch.setattr(QApplication, "mouseButtons", lambda: Qt.MouseButton.NoButton)
    runs = []

    def start() -> MainWindow:
        runs.append(_App(tmp_path))
        QTest.qWait(200)  # Its first events are slow, and the panel gets its width among them.
        return runs[-1].win

    def quit_at(win: MainWindow, width: int) -> None:
        win._panel_needs_fit = False  # As after a drag of the panel's edge.
        win.resizeDocks([win.drawer], [width], Qt.Orientation.Horizontal)
        QTest.qWait(10)
        assert win.drawer.width() == width
        win.close()

    try:
        win = start()
        full = win.right_panel.sizeHint().width()
        quit_at(win, full - 33)
        runs[-1].ctl.session.repo.save_global_setting(_PANEL_FITS_TABS_KEY, None)

        win = start()
        _until(lambda: win.drawer.width() == full, "the panel gets its width")
        assert all(tab.isVisibleTo(win.right_panel.switcher) for tab in win.right_panel.switcher.buttons)
        quit_at(win, full - 20)

        assert start().drawer.width() == full - 20
    finally:
        for run in runs:
            run.win.close()
            shut_window(run.win, run.ctl)


@pytest.fixture
def print_drag(app, monkeypatch):
    """Print Density under the hand, its last picture on screen. Gives a step of the drag."""
    app.open()
    gpu, slider = app.canvas.gpu_widget, app.win.findChildren(ToneSidebar)[0].density_slider
    monkeypatch.setattr(app.overlay, "_late_paint", QTimer(interval=60_000, singleShot=True))  # a slow GPU sets it off
    shown = []
    present = gpu.canvas._subwidget._rc_present_bitmap
    monkeypatch.setattr(gpu.canvas._subwidget, "_rc_present_bitmap", lambda **kw: (present(**kw), shown.append(kw["data"])))

    def step(value: float) -> np.ndarray:
        before = len(shown)
        slider.slider.setValue(slider._to_int(value))
        _until(lambda: len(shown) > before and not gpu.picture_coming(), "the picture arrives")
        app.settle()
        return shown[-1]

    slider.slider.setSliderDown(True)
    for value in (0.9, 0.95):
        step(value)
    step.shown = shown
    yield step
    slider.slider.setSliderDown(False)
    app.settle()


def test_a_print_drag_paints_the_canvas_once_for_each_picture(app, print_drag, monkeypatch):
    painted = _painted(app, monkeypatch)
    app.canvas.grab()
    painted.clear()
    pictures = len(print_drag.shown)
    for value in (1.0, 1.1, 1.2, 1.3):
        print_drag(value)
    assert len(painted) == len(print_drag.shown) - pictures >= 4


def test_the_canvas_reuses_the_memory_of_its_bitmaps(app, print_drag):
    first, second = print_drag(1.0), print_drag(1.1)
    kept = first.copy()
    assert first is not second and (first != second).any()
    assert print_drag(1.2) is first and print_drag(1.3) is second
    np.testing.assert_array_equal(print_drag(1.0), kept)
    assert (kept[..., 3] == 255).all()
    assert not app.canvas.gpu_widget.canvas._subwidget._last_image[0].hasAlphaChannel(), "Qt copies it without blending"


def test_the_canvas_skips_the_backgrounds_under_its_bitmap(app, print_drag, monkeypatch):
    """At a fractional scale the bitmap may not cover the last pixel."""
    gpu = app.canvas.gpu_widget
    opaque = lambda: gpu.canvas._subwidget.testAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)  # noqa: E731
    for scale, covered in ((1.0, True), (1.5, False), (2.0, True)):
        monkeypatch.setattr(gpu, "devicePixelRatioF", lambda: scale)
        gpu._sync_opaque()
        assert opaque() is covered
    monkeypatch.setattr(gpu.canvas._subwidget, "_last_image", None)
    gpu._sync_opaque()
    assert not opaque()


def test_a_new_picture_raises_the_overlay_only_from_below(app, print_drag, monkeypatch):
    raised, up = [], app.overlay.raise_
    monkeypatch.setattr(app.overlay, "raise_", lambda: (raised.append(1), up()))
    print_drag(1.0)
    assert not raised
    app.canvas.gpu_widget.raise_()
    print_drag(1.1)
    assert len(raised) == 1
    assert app.canvas.children()[-3:] == [app.overlay, app.canvas.navigator, app.canvas.analysis_plate]


_MARKS = {
    "local_masks_shown": True,
    "compare_mode": True,
    "dust_overlay_mode": "repairs",
    "zones_overlay": True,
    "zone_highlight": 3,
    "zone_pins": [(0.5, 0.5, 5)],
    "clipping_overlay": True,
    "printing_notes": True,
    "grain_focuser": True,
    "cursor_probe": True,
    "negative_peek": True,
    "embedded_peek": True,
    "flat_peek": True,
    "flatfield_peek": True,
    "export_size_view": True,
    "canvas_outline": True,
}


@pytest.mark.parametrize("mark", [None, "tool", "marks just gone", *_MARKS])
def test_an_edit_repaints_the_canvas_at_once_only_under_marks(app, print_drag, monkeypatch, mark):
    overlay, painted = app.overlay, []
    app.canvas.grab()
    assert not overlay._marks_up() and not overlay._marks_painted
    monkeypatch.setattr(overlay, "update", lambda *_: painted.append(1))
    with monkeypatch.context() as patched:
        if mark == "tool":
            patched.setattr(overlay, "_tool_mode", ToolMode.WB_PICK)
        elif mark == "marks just gone":
            patched.setattr(overlay, "_marks_painted", True)
        elif mark is not None:
            patched.setattr(app.state, mark, _MARKS[mark])
            if mark == "local_masks_shown":
                masks = LocalAdjustmentsConfig(masks=(LocalMask(vertices=((0.1, 0.1), (0.9, 0.1), (0.5, 0.9))),))
                patched.setattr(app.state, "config", replace(app.state.config, local=masks))
        overlay.on_config_updated()
    assert bool(painted) is (mark is not None)
    assert overlay._late_paint.isActive() is (mark is None), "the next picture may not come"
    overlay._late_paint.stop()


def test_without_marks_the_overlay_paints_nothing(app, print_drag):
    assert not app.overlay._marks_up()
    image = QImage(app.overlay.size(), QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(0)
    painter = QPainter(image)
    app.overlay._draw_ui(painter)
    painter.end()
    blank = QImage(image)
    blank.fill(0)
    assert image == blank
