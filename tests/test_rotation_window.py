"""Fine Rotation in the real window: the sliders, the crop tool's handle, the render thread and the canvas."""

import math
import time
from dataclasses import replace

import numpy as np
import pytest
from PyQt6 import sip
from PyQt6.QtCore import QEvent, QPointF, QRect, Qt, QTimer
from PyQt6.QtGui import QImage, QMouseEvent, QPainter
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QWidget

from negpy.desktop.controller import AppController
from negpy.desktop.session import DesktopSessionManager, ToolMode
from negpy.desktop.view.canvas import overlay as overlay_module
from negpy.desktop.view.canvas.film_view import film_to_texture, film_view, print_film_scale
from negpy.desktop.view.mac_menu_bar import MacMenuBar
from negpy.desktop.view.main_window import MainWindow
from negpy.desktop.view.sidebar.favourites import mirror_slider
from negpy.desktop.view.sidebar.geometry import GeometrySidebar
from negpy.domain.models import WorkspaceConfig
from negpy.features.finish.models import FinishConfig
from negpy.features.geometry.logic import carry_rect, fit_crop_to_photo, frame_to_film_matrix, turned_crop
from negpy.features.geometry.models import GeometryConfig, with_auto_crop
from negpy.features.local.models import LocalAdjustmentsConfig, LocalMask
from negpy.infrastructure.gpu.device import GPUDevice
from negpy.infrastructure.gpu.resources import RgbFrame
from negpy.infrastructure.storage.repository import StorageRepository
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

    def turn(self, *angles: float) -> None:
        for angle in angles:
            self.slider.slider.setValue(self.slider._to_int(angle))
            QTest.qWait(40)

    def mouse(self, kind: QEvent.Type, pos: QPointF) -> None:
        button = Qt.MouseButton.LeftButton
        QTest.qWait(1)
        event = QMouseEvent(kind, pos, pos, button, button, Qt.KeyboardModifier.NoModifier)
        {
            QEvent.Type.MouseButtonPress: self.overlay.mousePressEvent,
            QEvent.Type.MouseMove: self.overlay.mouseMoveEvent,
            QEvent.Type.MouseButtonRelease: self.overlay.mouseReleaseEvent,
        }[kind](event)


@pytest.fixture(scope="module")
def window(qapp, tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(MainWindow, "_maybe_restore_session", lambda self: None)
        app = _App(tmp_path_factory.mktemp("window"))
        yield app
    app.win.close()
    # Not `cleanup`, which destroys the GPU device for the tests after this one.
    for name, thread in vars(app.ctl).items():
        if name.endswith("_thread") and thread is not None and thread.isRunning():
            thread.quit()
            thread.wait()
    for owner in (app.ctl, *QApplication.allWidgets()):
        for timer in vars(owner).values():
            if isinstance(timer, QTimer) and not sip.isdeleted(timer):
                timer.stop()
    sip.delete(app.win)


@pytest.fixture
def app(window):
    yield window
    window.slider.slider.setSliderDown(False)
    st = window.state
    if st.compare_mode:
        window.ctl.toggle_compare()
    st.dust_overlay_mode = "off"
    window.ctl.set_active_tool(ToolMode.NONE)
    window.canvas.set_zoom(1.0)
    window.settle()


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

    app.slider.slider.setSliderDown(False)
    app.settle()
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
    app.slider.slider.setSliderDown(False)
    app.settle()
    assert app.canvas.film is None and isinstance(app.state.last_metrics["base_positive"], RgbFrame)
    assert widget._turn() == 0.0 and app.state.config.geometry.fine_rotation == pytest.approx(-4.0)


def test_the_film_in_the_drag_is_the_one_in_the_hand(app):
    """The edit is a step behind when another control renders the film again."""
    app.open()
    app.slider.slider.setSliderDown(True)
    app.turn(3.0)
    _until(lambda: app.canvas.film is not None, "the film arrives")
    app.ctl.move_rotation(-5.0)
    app.ctl._film = None
    app.updates.clear()
    app.ctl.request_render(readback_metrics=False)
    _until(lambda: app.updates, "the film again")
    assert _shows(app.updates[-1], replace(app.state.config.geometry, fine_rotation=-5.0))
    app.slider.slider.setSliderDown(False)
    app.settle()


@pytest.mark.parametrize("handle", ["top", "bottom", "left", "right"])
def test_the_photo_turns_as_far_as_the_hand_on_an_off_center_crop(app, handle):
    app.open()
    app.ctl.set_active_tool(ToolMode.CROP_MANUAL)
    app.settle()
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
    app.ctl.set_active_tool(ToolMode.CROP_MANUAL)
    app.settle()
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
    app.slider.slider.setSliderDown(True)
    app.turn(4.0, 9.0)
    _until(lambda: app.canvas.film is not None, "the film arrives")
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
    app.slider.slider.setSliderDown(False)
    app.settle()
    assert app.state.config.geometry.crop_rect == start.crop_rect and looked == []


def test_a_slider_without_a_photo_does_nothing(app):
    app.open()
    app.ctl.set_active_tool(ToolMode.CROP_MANUAL)
    app.settle()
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
    app.slider.slider.setSliderDown(True)
    app.turn(5.0)
    _until(lambda: app.canvas.film is not None, "the film arrives")
    film = app.canvas.film
    app.canvas.flip_display(True) if turn == "mirror" else app.canvas.rotate_display(1)
    moved = film.flipped(True) if turn == "mirror" else film.rotated(1)
    assert np.allclose(app.canvas.film.to_film, moved.to_film) and app.canvas.film.crop == moved.crop
    rect = app.overlay._view_rect
    assert app.canvas.gpu_widget.film is app.canvas.film
    assert (rect.x(), rect.y(), rect.width(), rect.height()) == pytest.approx(_drawn(app))
    app.slider.slider.setSliderDown(False)
    app.settle()


@pytest.mark.parametrize("name", ["rotation", "flip_horizontal"])
def test_a_quarter_turn_or_flip_taken_back_reads_the_film_as_it_was_rendered(app, name):
    app.open()
    app.ctl.set_active_tool(ToolMode.CROP_MANUAL)
    app.settle()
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
    app.slider.slider.setSliderDown(True)
    app.turn(1.0)
    _until(lambda: app.canvas.film is not None, "the film arrives")
    app.turn(6.0)
    app.updates.clear()
    app.ctl.request_render()
    _until(lambda: app.updates, "a print")
    widget = app.canvas.gpu_widget
    assert app.canvas.film is None
    assert widget.displayed_angle() == pytest.approx(-6.0)
    app.slider.slider.setSliderDown(False)
    app.settle()


def test_a_print_that_lands_after_the_slider_is_taken_again_does_not_show(app, monkeypatch):
    app.open()
    app.slider.slider.setSliderDown(True)
    app.turn(3.0)
    _until(lambda: app.canvas.film is not None, "the film arrives")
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
    app.slider.slider.setSliderDown(False)
    app.settle()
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
    app.slider.slider.setSliderDown(False)
    app.settle()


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
    app.ctl.set_active_tool(ToolMode.CROP_MANUAL)
    app.settle()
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
    app.ctl.set_active_tool(ToolMode.CROP_MANUAL)
    app.settle()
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
    app.ctl.set_active_tool(ToolMode.CROP_MANUAL)
    app.settle()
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
    app.ctl.set_active_tool(ToolMode.CROP_MANUAL)
    app.settle()
    app.canvas.set_zoom(4.0)
    before = _drawn(app)
    app.slider.slider.setSliderDown(True)
    for angle in (3.0, 9.0, 14.0):
        app.turn(angle)
        assert _drawn(app) == before and _shows(app.canvas.film, app.ctl.hand_geometry)
    app.slider.slider.setSliderDown(False)
    app.settle()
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
    app.slider.slider.setSliderDown(True)
    app.turn(14.0)
    _until(lambda: app.canvas.film is not None, "the film arrives")
    assert app.canvas.film.placement == film_view(app.ctl.hand_geometry, (400, 600)).placement
    app.slider.slider.setSliderDown(False)
    app.settle()

    app.ctl.set_active_tool(ToolMode.CROP_MANUAL)
    app.settle()
    app.canvas.set_zoom(4.0)
    app.turn(30.0)
    app.settle()
    fitted = film_view(app.state.config.geometry, (400, 600)).placement
    assert app.canvas.film.placement != fitted
    app.canvas.set_zoom(zoom)
    assert app.canvas.film.placement == fitted


def test_a_film_that_lands_while_its_source_loads_again_is_dropped(app):
    app.open()
    app.ctl.set_active_tool(ToolMode.CROP_MANUAL)
    app.settle()
    app.updates.clear()
    raw, app.state.preview_raw = app.state.preview_raw, None
    app.win._on_image_updated()
    assert not app.updates
    app.state.preview_raw = raw


def test_a_peek_in_the_crop_tool_is_not_drawn_as_a_film(app):
    app.open()
    app.ctl.set_active_tool(ToolMode.CROP_MANUAL)
    app.settle()
    app.updates.clear()
    app.ctl.toggle_negative_peek(True)
    app.ctl.toggle_negative_peek(False)
    app.settle()
    assert app.updates[0] is None and app.updates[-1] is not None


def test_compare_under_the_hand_shows_both_halves_as_rendered(app):
    app.open()
    app.slider.slider.setSliderDown(True)
    app.turn(2.0)
    app.ctl.toggle_compare()
    app.settle()
    app.turn(12.0)
    app.settle()
    assert app.state.compare_mode and app.canvas.gpu_widget._turn() == 0.0


def test_the_split_turns_both_halves_with_the_render(app):
    app.open()
    app.ctl.toggle_compare()
    app.settle()
    app.slider.slider.setSliderDown(True)
    app.slider.slider.setValue(app.slider._to_int(5.0))
    assert not app.canvas.gpu_widget._turning and app.canvas.gpu_widget._turn() == 0.0
    app.slider.slider.setSliderDown(False)
    app.settle()
    assert app.updates and not any(app.updates), "the film would cover the other half"


def test_a_zoomed_drag_keeps_the_navigator(app):
    app.open()
    app.canvas.set_zoom(3.0)
    app.settle()
    assert app.canvas.navigator.isVisible()
    app.slider.slider.setSliderDown(True)
    app.turn(5.0)
    _until(lambda: app.canvas.film is not None, "the film arrives")
    assert app.canvas.navigator.isVisible()
    app.slider.slider.setSliderDown(False)
    app.settle()
    assert app.canvas.film is None and app.canvas.navigator.isVisible()
    app.ctl.set_active_tool(ToolMode.CROP_MANUAL)
    app.settle()
    assert app.canvas.film is not None and not app.canvas.navigator.isVisible()


def test_the_layer_of_the_whole_film_stays_inside_the_print(app, monkeypatch):
    app.open()
    app.state.dust_overlay_mode = "ir"
    drawn = []

    def note(painter: QPainter) -> None:
        drawn.append(painter.transform().map(painter.clipPath()).boundingRect())

    monkeypatch.setattr(app.overlay, "_draw_dust_overlay", note)
    app.slider.slider.setSliderDown(True)
    app.turn(5.0)
    _until(lambda: app.canvas.film is not None, "the film arrives")
    app.slider.slider.setSliderDown(False)
    box = app.overlay._film_box()
    drawn.clear()
    app.overlay.grab()
    assert app.canvas.film.paper is not None and box.width() < app.overlay._view_rect.width()
    assert drawn[-1].getRect() == pytest.approx(box.getRect(), abs=2.0)


def test_the_loupe_of_the_crop_tool_shows_the_turned_picture(app, monkeypatch):
    """At the pointer, the loupe and the canvas have the same film."""
    app.open(crop=(0.2, 0.2, 0.8, 0.8))
    app.ctl.set_active_tool(ToolMode.CROP_MANUAL)
    app.settle()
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
    app.ctl.set_active_tool(ToolMode.CROP_MANUAL)
    app.settle()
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
    app.ctl.set_active_tool(ToolMode.CROP_MANUAL)
    app.settle()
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
    app.slider.slider.setSliderDown(True)
    app.turn(angle / 2.0, angle)
    _until(lambda: app.canvas.film is not None, "the film arrives")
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
    app.ctl.set_active_tool(ToolMode.CROP_MANUAL)
    app.settle()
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
    app.slider.slider.setSliderDown(True)
    app.turn(10.0)
    _until(lambda: app.canvas.film is not None, "the film arrives")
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
        app.slider.slider.setSliderDown(True)
        app.turn(5.0)
        _until(lambda: app.canvas.film is not None, "the film arrives")
        film = app.canvas.film
        assert film.placement[4] == pytest.approx(600 * print_film_scale(film_view(app.state.config.geometry, (400, 600)), layout))
        sizes.append(film.placement[4])
        app.slider.slider.setSliderDown(False)
        app.settle()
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
        app.ctl.set_active_tool(ToolMode.CROP_MANUAL)
        app.settle()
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
    monkeypatch.setattr(gpu, "_film_asked", True)
    assert app.canvas.film is None and not gpu.film_coming()
    app.slider.slider.setSliderDown(True)
    app.turn(1.0, 4.0)
    app.settle()
    _until(lambda: not gpu.film_coming(), "the last picture is there")
    app.canvas.grab()
    painted.clear()
    monkeypatch.setattr(gpu, "_film_asked", True)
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
