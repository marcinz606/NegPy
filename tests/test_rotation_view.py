"""A Fine Rotation drag and the crop tool show the whole film: the canvas zooms out, turns the film and leaves
the crop box upright. One render serves the drag, and the frame after it is the print again."""

import struct
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import wgpu
from PyQt6 import sip
from PyQt6.QtCore import QPointF, QRectF
from PyQt6.QtGui import QImage, QPainter
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QHBoxLayout, QWidget

from negpy.desktop.proof_session import ProofSession
from negpy.features.proof.logic import ProofKind
from negpy.desktop.controller import AppController, baseline_compare_config
from negpy.desktop.session import AppState, DesktopSessionManager, ToolMode
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.styles.templates import bar_inks
from negpy.desktop.view.canvas.film_view import (
    FilmView,
    film_to_texture,
    film_view,
    print_as,
    print_film_scale,
    print_to_texture,
    print_view,
)
from negpy.desktop.view.canvas.gpu_widget import _UNIFORM_FLOATS, GPUCanvasWidget
from negpy.desktop.view.canvas.toolbar import ActionToolbar
from negpy.desktop.view.canvas.widget import ImageCanvas
from negpy.desktop.view.main_window import MainWindow
from negpy.desktop.view.sidebar.favourites import mirror_slider
from negpy.desktop.view.sidebar.geometry import GeometrySidebar
from negpy.desktop.workers.render import _SCOPE_METRICS, RenderTask, RenderWorker
from negpy.domain.models import WorkspaceConfig
from negpy.features.exposure.models import BwFilter
from negpy.features.geometry.logic import (
    apply_fine_rotation,
    apply_geometry_orientation,
    apply_keystone,
    autocrop_detection_key,
    carry_rect,
    crop_roi,
)
from negpy.features.geometry.models import GeometryConfig, with_auto_crop
from negpy.features.local.models import LocalAdjustmentsConfig, LocalMask
from negpy.features.process.models import ProcessMode
from negpy.infrastructure.gpu.device import GPUDevice
from negpy.infrastructure.gpu.resources import GPUTexture, RgbFrame
from negpy.kernel.system.config import render_scale_factor
from negpy.services.rendering import gpu_engine
from negpy.services.rendering.gpu_engine import GPUEngine
from negpy.services.rendering.image_processor import ImageProcessor, MeterBox

needs_gpu = pytest.mark.skipif(not GPUDevice.get().is_available, reason="GPU not available")


def _sub(cfg: WorkspaceConfig, name: str, **kw) -> WorkspaceConfig:
    return replace(cfg, **{name: replace(getattr(cfg, name), **kw)})


def _cropped(**geometry) -> WorkspaceConfig:
    return _sub(WorkspaceConfig(), "geometry", **{"crop_rect": (0.2, 0.2, 0.8, 0.7), "crop_from_auto": False, **geometry})


# --- what the controller asks for ---


@pytest.fixture
def ctl(qapp):
    session = MagicMock(spec=DesktopSessionManager)
    session.state = AppState()
    session.repo = MagicMock()
    with patch("negpy.desktop.controller.RenderWorker"), patch("negpy.desktop.controller.PreviewManager"):
        controller = AppController(session)
    st = controller.state
    st.preview_raw = np.zeros((400, 600, 3), dtype=np.float32)
    st.preview_proxy = np.zeros((200, 300, 3), dtype=np.float32)
    st.gpu_enabled = True
    st.config = _cropped()
    st.last_metrics["base_positive"] = MagicMock(spec=GPUTexture)
    controller.tasks = []
    controller.render_requested.connect(controller.tasks.append)
    yield controller
    for name, thread in vars(controller).items():
        if name.endswith("_thread") and thread is not None and thread.isRunning():
            thread.quit()
            thread.wait()


def _frame(ctl, **kw) -> RenderTask:
    ctl._is_rendering = False
    ctl.request_render(**kw)
    return ctl.tasks[-1]


def _turn_to(ctl, angle: float) -> None:
    """One step of the handle, as the slider sends it: the turn, the edit, then its render."""
    ctl.move_rotation(angle)
    ctl.state.config = _sub(ctl.state.config, "geometry", fine_rotation=angle)
    ctl._is_rendering = False
    ctl.request_render(readback_metrics=False)


def test_a_drag_shows_the_whole_film_and_the_release_the_print(ctl):
    turned, ended = [], []
    ctl.rotation_live.connect(turned.append)
    ctl.rotation_live_ended.connect(lambda: ended.append(True))

    ctl.move_rotation(1.5)
    assert turned == [ctl.hand_geometry] and ctl.hand_geometry == replace(ctl.state.config.geometry, fine_rotation=1.5)
    drag = _frame(ctl, readback_metrics=False)
    assert drag.rotation_view and drag.crop_preview_full and drag.interactive and drag.hold_scopes
    assert not drag.memo_key and not drag.wants_thumbnail

    ctl.end_rotation_drag()
    assert ended == [True] and ctl.hand_geometry is None
    release = _frame(ctl)
    assert not release.rotation_view and not release.crop_preview_full and not release.interactive


def test_one_render_serves_the_whole_drag(ctl):
    for angle in (0.5, 1.0, 7.5):
        _turn_to(ctl, angle)
    assert len(ctl.tasks) == 1

    ctl.state.config = _sub(ctl.state.config, "exposure", density=ctl.state.config.exposure.density + 0.1)
    _turn_to(ctl, 8.0)
    assert len(ctl.tasks) == 2, "another edit changes the film"
    ctl.state.preview_proxy = ctl.state.preview_proxy.copy()
    _turn_to(ctl, 8.5)
    assert len(ctl.tasks) == 3, "other pixels under the same edit"


_READS_THE_CROP = pytest.mark.parametrize(
    "section, value",
    [("finish", {"vignette_stops": 1.5}), ("exposure", {"contrast_mask_strength": 1.0}), ("exposure", {"diffusion": 1.0})],
    ids=["vignette", "contrast mask", "diffusion"],
)


@_READS_THE_CROP
def test_one_render_serves_a_drag_with_a_control_that_reads_the_crop(ctl, section, value):
    ctl.state.config = _sub(ctl.state.config, section, **value)
    for angle in (0.5, 1.0, 7.5):
        _turn_to(ctl, angle)
    assert len(ctl.tasks) == 1
    ctl.end_rotation_drag()
    assert not _frame(ctl).rotation_view


@_READS_THE_CROP
def test_the_crop_tool_holds_a_control_that_reads_the_crop_only_under_the_hand(ctl, section, value):
    ctl.state.config = _sub(ctl.state.config, section, **value)
    ctl.state.active_tool = ToolMode.CROP_MANUAL
    moved = []
    ctl.film_moved.connect(lambda: moved.append(True))
    assert _frame(ctl).rotation_view
    for angle in (0.5, 1.0):
        _turn_to(ctl, angle)
    assert len(ctl.tasks) == 1, "the film at rest serves the drag"

    ctl.end_rotation_drag()
    settled = _frame(ctl)
    assert len(ctl.tasks) == 2 and not settled.hold_meter and not settled.hold_scopes
    assert moved, "the film takes its place before that render lands"


@pytest.mark.parametrize("result", ["cpu", "another frame", "error"])
def test_a_drag_does_not_wait_for_a_film_that_will_not_come(ctl, result):
    _turn_to(ctl, 0.5)
    texture = MagicMock(spec=GPUTexture)
    if result == "error":
        ctl._on_render_error("lost")
    elif result == "cpu":
        ctl._on_render_finished(None, {"base_positive": np.zeros((4, 4, 3), np.float32), "source_hash": "preview"})
        ctl.state.last_metrics["base_positive"] = texture
    else:
        ctl._on_render_finished(None, {"base_positive": texture, "source_hash": "other"})
    _turn_to(ctl, 1.0)
    assert len(ctl.tasks) == 2


def test_an_auto_crop_goes_with_its_film_from_where_the_drag_began(ctl):
    start = replace(with_auto_crop(WorkspaceConfig(), True).geometry, crop_rect=(0.2, 0.2, 0.8, 0.7), fine_rotation=1.0)
    ctl.state.config = replace(ctl.state.config, geometry=start)
    for angle in (2.0, 6.0):
        _turn_to(ctl, angle)
    turned = replace(start, fine_rotation=6.0)
    assert ctl.hand_geometry.crop_rect == carry_rect(start.crop_rect, ctl.state.preview_raw.shape, start, turned)


def test_the_box_shrinks_with_the_hand_and_grows_back(ctl):
    drawn = (0.02, 0.02, 0.98, 0.98)
    ctl.state.config = _cropped(crop_rect=drawn)
    boxes = {}
    for angle in (2.0, 9.0, 2.0, 0.0):
        ctl.move_rotation(angle)
        box = ctl.hand_geometry.crop_rect
        assert boxes.setdefault(angle, box) == box, "the same angle gives the same box"
        ctl.state.config = replace(
            ctl.state.config, geometry=ctl.keep_crop_on_photo(_sub(ctl.state.config, "geometry", fine_rotation=angle).geometry)
        )
        assert ctl.state.config.geometry.crop_rect == pytest.approx(box)
    assert boxes[9.0][0] > boxes[2.0][0] > drawn[0] and boxes[0.0] == drawn

    ctl.move_rotation(9.0)
    ctl.state.config = replace(
        ctl.state.config, geometry=ctl.keep_crop_on_photo(_sub(ctl.state.config, "geometry", fine_rotation=9.0).geometry)
    )
    ctl.end_rotation_drag()
    ctl.move_rotation(0.0)
    assert ctl.hand_geometry.crop_rect == drawn, "a second drag starts from the crop as it was drawn"


def test_the_crop_tool_shows_the_whole_film_at_rest_too(ctl):
    ctl.state.active_tool = ToolMode.CROP_MANUAL
    rest = _frame(ctl)
    assert rest.rotation_view and rest.crop_preview_full and not rest.hold_scopes

    live = []
    ctl.rotation_live.connect(live.append)
    ctl.session.update_config.side_effect = lambda cfg, **_k: setattr(ctl.state, "config", cfg)
    ctl.handle_crop_rotation_changed(3.0, persist=False)
    ctl._is_rendering = False
    sent = len(ctl.tasks)
    ctl.request_render()
    assert [g.fine_rotation for g in live] == [3.0] and len(ctl.tasks) == sent, "the canvas turns the film it has"

    ctl.handle_crop_rotation_changed(3.0, persist=True)
    assert ctl.hand_geometry is None and len(ctl.tasks) == sent + 1 and ctl.tasks[-1].rotation_view


def _open_split(ctl) -> None:
    ctl.state.current_file_hash, ctl.state.compare_mode = "a", True
    ctl.state.config = _sub(_cropped(fine_rotation=1.0), "exposure", density=2.0)
    ctl.state.compare_before, ctl.state.compare_before_key = MagicMock(spec=GPUTexture), ctl._compare_before_key()
    ctl._compare_before_turn = ctl._compare_turn()


def _land(ctl, **metrics) -> None:
    """The last render asked for comes back."""
    task = ctl.tasks[-1]
    echo = {name: getattr(task, name) for name in ("source_hash", "crop_preview_full", "compare", "compare_key", "memo_key", "interactive")}
    film = task.config.geometry if task.rotation_view else None
    texture = MagicMock(spec=GPUTexture, pooled=True)
    texture.clone_gpu.return_value = MagicMock(spec=GPUTexture)
    ctl._on_render_finished(None, {"base_positive": texture, "rotation_view": film, **echo, **metrics})


def test_a_drag_of_the_split_takes_one_film_of_each_half(ctl):
    _open_split(ctl)
    start = ctl.state.config
    kept = []
    ctl.compare_render_starting.connect(lambda clone, keep: kept.append(keep))
    for angle in (2.0, 3.0):
        _turn_to(ctl, angle)
    (before,) = ctl.tasks
    assert before.compare and before.rotation_view and before.config == baseline_compare_config(start), "metered as the baseline on screen"
    assert before.hold_meter and not before.hold_scopes and before.buffer is ctl.state.preview_proxy
    assert kept == [True], "the prints turn until the films are there"

    _land(ctl)
    assert ctl.state.compare_before_film.geometry.fine_rotation == 3.0
    assert len(ctl.tasks) == 2 and ctl.tasks[1].rotation_view and not ctl.tasks[1].compare
    _land(ctl)
    ctl.state.config = _sub(ctl.state.config, "geometry", crop_rect=(0.25, 0.25, 0.75, 0.65))
    _turn_to(ctl, 4.0)
    assert len(ctl.tasks) == 2, "one render of each serves the drag, also where the crop shrinks"

    ctl.end_rotation_drag()
    _frame(ctl)
    _land(ctl)
    assert [(t.compare, t.rotation_view) for t in ctl.tasks[2:]] == [(False, False), (True, False)]
    assert ctl.state.compare_before_film is not None, "it serves the new print until that baseline lands"
    _land(ctl)
    assert ctl.state.compare_before_film is None and ctl.state.compare_before_key == ctl._compare_before_key()


def test_the_film_of_the_baseline_goes_first_when_a_render_is_running(ctl):
    _open_split(ctl)
    ctl._is_rendering = True
    ctl.move_rotation(2.0)
    ctl.request_render(readback_metrics=False)
    assert ctl.tasks == [] and ctl._pending_render_task.compare and ctl._pending_render_task.rotation_view


def test_a_baseline_read_back_from_the_gpu_is_a_print(ctl):
    _open_split(ctl)
    _turn_to(ctl, 2.0)
    _land(ctl)
    ctl.end_rotation_drag()
    _frame(ctl)
    _land(ctl)
    assert ctl.state.compare_before_film is not None
    texture = MagicMock(spec=GPUTexture, pooled=True)
    texture.clone_gpu.side_effect = RuntimeError("out of memory")
    texture.readback.return_value = np.zeros((4, 4, 4), np.float32)
    _land(ctl, base_positive=texture)
    assert isinstance(ctl.state.compare_before, np.ndarray) and ctl.state.compare_before_film is None


def test_the_split_of_a_photo_with_no_turn_and_no_crop_needs_a_film_too(ctl):
    """Without them, the baseline as a print and as a film differ in nothing else."""
    _open_split(ctl)
    ctl.state.config = WorkspaceConfig()
    ctl.state.compare_before_key = ctl._compare_before_key()
    ctl.move_rotation(0.0)
    ctl._is_rendering = False
    ctl.request_render(readback_metrics=False)
    (task,) = ctl.tasks
    assert task.compare and task.rotation_view
    _land(ctl)
    assert ctl.state.compare_before_film is not None and ctl.state.compare_before_key == ctl._compare_before_key()
    ctl.end_rotation_drag()
    _frame(ctl)
    _land(ctl)
    assert ctl.tasks[-1].compare and not ctl.tasks[-1].rotation_view


def test_a_film_of_the_baseline_that_lands_after_the_release_is_kept(ctl):
    _open_split(ctl)
    _turn_to(ctl, 2.0)
    ctl.end_rotation_drag()
    ctl.request_render()
    _land(ctl)
    assert ctl.state.compare_before_film is not None
    assert len(ctl.tasks) == 2 and not ctl.tasks[1].compare and not ctl.tasks[1].rotation_view


def test_a_film_of_the_baseline_that_fails_after_the_release_leaves_the_next_drag_alone(ctl):
    _open_split(ctl)
    _turn_to(ctl, 2.0)
    ctl.end_rotation_drag()
    ctl.request_render()
    texture = MagicMock(spec=GPUTexture, pooled=True)
    texture.clone_gpu.side_effect = RuntimeError("out of memory")
    _land(ctl, base_positive=texture)
    _turn_to(ctl, 3.0)
    assert ctl.tasks[-1].compare and ctl.tasks[-1].rotation_view


def test_a_baseline_print_that_lands_in_the_next_drag_leaves_the_film(ctl):
    """The hand is back at the angle of the release, so the print is of this edit too."""
    _open_split(ctl)
    _turn_to(ctl, 2.0)
    _land(ctl)
    _land(ctl)
    ctl.end_rotation_drag()
    _frame(ctl)
    _land(ctl)
    print_task, film = ctl.tasks[-1], ctl.state.compare_before
    assert print_task.compare and not print_task.rotation_view and ctl.state.compare_before_film is not None
    for angle in (3.0, 2.0):
        ctl.move_rotation(angle)
        ctl.state.config = _sub(ctl.state.config, "geometry", fine_rotation=angle)
        ctl.request_render(readback_metrics=False)
    assert ctl._pending_render_task.rotation_view and print_task.compare_key == ctl._compare_before_key(film=False)
    _land(ctl)
    assert ctl.state.compare_before is film and ctl.state.compare_before_film is not None
    assert ctl.tasks[-1].rotation_view and not ctl.tasks[-1].compare
    _land(ctl)
    ctl.end_rotation_drag()
    _frame(ctl)
    _land(ctl)
    _land(ctl)
    assert ctl.state.compare_before_film is None and ctl.state.compare_before_key == ctl._compare_before_key()


@pytest.mark.parametrize("fails", ["render", "copy"])
def test_a_split_whose_baseline_cannot_turn_renders_each_step(ctl, fails):
    _open_split(ctl)
    _turn_to(ctl, 2.0)
    texture = MagicMock(spec=GPUTexture, pooled=True)
    texture.clone_gpu.side_effect = RuntimeError("out of memory")
    staged = []
    ctl.compare_before_staged.connect(staged.append)
    _land(ctl, base_positive=np.zeros((4, 4, 3), np.float32) if fails == "render" else texture, gpu_fallback=fails == "render")
    assert staged == ([False] if fails == "render" else [True]) and not texture.readback.called
    assert ctl.state.compare_before_film is None and not isinstance(ctl.state.compare_before, np.ndarray)
    sent = len(ctl.tasks)
    for angle in (3.0, 4.0):
        _turn_to(ctl, angle)
        for _ in range(3):  # the edit, its baseline, and the edit again
            _land(ctl)
        assert ctl.state.compare_before_film is None and ctl.state.compare_before_key == ctl._compare_before_key()
    assert [(t.compare, t.rotation_view) for t in ctl.tasks[sent:]] == [(False, False), (True, False), (False, False)] * 2

    if fails == "copy":
        ctl.end_rotation_drag()
        ctl._is_rendering = False
        ctl._request_compare_baseline()
        _land(ctl)
        _turn_to(ctl, 5.0)
        assert ctl.tasks[-1].compare and ctl.tasks[-1].rotation_view, "a later drag tries again"


def test_a_baseline_that_waited_for_a_render_is_the_one_the_split_needs_now(ctl):
    _open_split(ctl)
    ctl._is_rendering = True
    ctl.move_rotation(2.0)
    ctl._request_compare_baseline()
    assert ctl._pending_render_task.rotation_view
    ctl.end_rotation_drag()
    ctl._is_rendering = False
    ctl._dispatch_pending_render()
    (task,) = ctl.tasks
    assert task.compare and not task.rotation_view and task.buffer is ctl.state.preview_raw


def test_a_print_of_the_baseline_never_takes_the_place_of_its_film(ctl):
    _open_split(ctl)
    ctl.state.compare_before_key, before = "old", ctl.state.compare_before
    ctl._request_compare_baseline()
    assert not ctl.tasks[-1].rotation_view
    ctl.move_rotation(2.0)
    _land(ctl)
    assert ctl.state.compare_before is before
    assert ctl.tasks[-1].compare and ctl.tasks[-1].rotation_view


def test_a_film_of_the_baseline_that_comes_late_leaves_the_print(ctl):
    _open_split(ctl)
    before = ctl.state.compare_before
    ctl.move_rotation(2.0)
    assert _frame(ctl, readback_metrics=False).rotation_view
    ctl.end_rotation_drag()
    _land(ctl)
    assert ctl.state.compare_before is before and ctl.state.compare_before_film is None


def test_a_baseline_that_waited_goes_on_under_a_turned_film(ctl):
    """After a quarter turn a baseline waits for the edit's print, which a drag does not show."""
    _open_split(ctl)
    ctl._is_rendering = True
    ctl.move_rotation(2.0)
    ctl.request_render(readback_metrics=False)
    ctl.state.last_metrics["display_orient"] = (1, False)
    ctl._is_rendering = False
    ctl._dispatch_pending_render()
    (task,) = ctl.tasks
    assert task.compare and task.rotation_view


def _print_behind_the_hand(ctl) -> None:
    """A print runs, and the hand moved on: its film waits for that of a new baseline."""
    _open_split(ctl)
    _turn_to(ctl, 2.0)
    _land(ctl)
    _land(ctl)
    ctl.state.config = _sub(ctl.state.config, "process", white_point_offset=0.1)
    ctl._is_rendering = True
    ctl.request_render()
    ctl.move_rotation(3.0)
    ctl.request_render(readback_metrics=False)
    assert not ctl._pending_render_task.compare, "the print is still the one to come"
    ctl._is_rendering = False
    ctl._dispatch_pending_render()
    assert ctl.tasks[-1].memo_key


@pytest.mark.parametrize("orient", [None, (1, False)], ids=["upright", "turned"])
def test_a_print_that_is_dropped_leaves_the_split_its_films(ctl, orient):
    _print_behind_the_hand(ctl)
    ctl.state.last_metrics["display_orient"] = orient
    shown = ctl.state.last_metrics["base_positive"]
    _land(ctl, metered_anchor=0.7)
    assert ctl.state.last_metrics["base_positive"] is shown
    assert "a" not in ctl.state.auto_meters, "the sliders show the readings of the picture on screen"
    assert ctl.tasks[-1].compare and ctl.tasks[-1].rotation_view
    _land(ctl)
    assert not ctl.tasks[-1].compare and ctl.tasks[-1].rotation_view


def test_a_print_that_is_dropped_sends_on_the_baseline_that_waits(ctl):
    _print_behind_the_hand(ctl)
    ctl.request_render(readback_metrics=False)
    sent, waits = len(ctl.tasks), ctl._pending_render_task
    assert waits.compare and waits.rotation_view
    _land(ctl)
    assert len(ctl.tasks) == sent + 1 and ctl._pending_render_task is None


def test_a_print_is_shown_after_an_edit_of_the_geometry_under_a_resting_hand(ctl):
    """The turn of the hand began under another geometry, so the split needs prints until its next move."""
    _print_behind_the_hand(ctl)
    ctl.state.config = _sub(ctl.state.config, "geometry", autocrop_offset=9)
    sent = len(ctl.tasks)
    ctl._is_rendering = True
    ctl.request_render(readback_metrics=False)
    assert len(ctl.tasks) == sent and not ctl._pending_render_task, "no film of this edit beside that of another"
    print_ = _frame(ctl)
    _land(ctl)
    assert ctl.state.last_metrics["memo_key"] == print_.memo_key
    assert ctl.tasks[-1].compare and not ctl.tasks[-1].rotation_view
    _land(ctl)

    sent = len(ctl.tasks)
    ctl.state.config = _sub(ctl.state.config, "exposure", density=1.5)
    ctl.request_render(readback_metrics=False)
    assert len(ctl.tasks) == sent and not ctl._pending_render_task, "nor beside the print of the baseline"


def test_a_print_from_the_cpu_is_shown_in_a_drag_of_the_split(ctl):
    _print_behind_the_hand(ctl)
    pixels = np.zeros((4, 4, 3), np.float32)
    _land(ctl, base_positive=pixels, gpu_fallback=True)
    assert ctl.state.last_metrics["base_positive"] is pixels


@pytest.mark.parametrize("up", ["film", "film as the print", "print"])
def test_the_split_needs_both_halves_in_one_place(qapp, up):
    canvas, film = _canvas(qapp), _film(fine_rotation=4.0)
    canvas.state.compare_mode, canvas.state.compare_before = True, MagicMock(spec=GPUTexture)
    canvas.overlay.film = {"film": film, "film as the print": replace(film, paper=(1.0, 1.0, 1.0)), "print": None}[up]
    assert canvas.overlay.split_aligned() == (up == "print")
    canvas.state.compare_before_film = WorkspaceConfig()
    assert canvas.overlay.split_aligned()


def test_a_film_of_a_work_print_lies_under_the_picture_and_keeps_its_vignette(qapp):
    canvas = _canvas(qapp)
    st = canvas.state
    st.compare_before_film = _sub(_cropped(), "finish", vignette_stops=1.5, vignette_size=0.7, vignette_roundness=0.2)
    st.preview_raw = np.zeros((400, 600, 3), np.float32)
    st.config = _cropped(fine_rotation=5.0)
    canvas._last_buffer, canvas._last_content_rect = _texture(240, 160), (24, 32, 168, 96)
    to_film, vignette = canvas._before_film()
    expected = print_to_texture(st.config.geometry, st.compare_before_film.geometry, (400, 600), (0.1, 0.2, 0.7, 0.6))
    np.testing.assert_allclose(to_film, expected)
    assert vignette == (1.5, 0.7, 0.2)


def test_a_cleared_canvas_has_no_baseline_to_place(qapp):
    canvas = _canvas(qapp)
    canvas.state.compare_before_film, canvas.state.preview_raw = WorkspaceConfig(), np.zeros((400, 600, 3), np.float32)
    canvas.clear()
    assert canvas._before_film() is None


def test_a_hold_in_a_drag_of_the_split_has_the_film_of_the_baseline(ctl):
    _open_split(ctl)
    _turn_to(ctl, 2.0)
    _land(ctl)
    _land(ctl)
    sent, film = len(ctl.tasks), ctl.state.compare_before
    ctl.begin_compare_hold()
    assert ctl.state.compare_hold and ctl.state.compare_before is film and len(ctl.tasks) == sent
    _turn_to(ctl, 3.0)
    assert ctl.state.compare_before is film and len(ctl.tasks) == sent, "the canvas turns it"

    ctl.end_compare_hold()
    ctl.end_rotation_drag()
    ctl._is_rendering = False
    ctl.begin_compare_hold()
    task = ctl.tasks[-1]
    assert ctl.state.compare_before is film and task.compare and not task.rotation_view, "until its print lands"
    _land(ctl)
    assert ctl.state.compare_before is not film and ctl.state.compare_before_film is None


def test_a_hold_without_the_split_drops_the_film_of_a_baseline(ctl):
    """The edit's print lands after the baseline's, so nothing would show the two in one place."""
    _open_split(ctl)
    _turn_to(ctl, 2.0)
    _land(ctl)
    ctl.state.compare_mode, ctl._is_rendering = False, False
    ctl.begin_compare_hold()
    task = ctl.tasks[-1]
    assert ctl.state.compare_hold and ctl.state.compare_before is None and task.compare and not task.rotation_view
    assert task.config.geometry.fine_rotation == 2.0


def test_another_slider_keeps_the_crop(ctl):
    drag = _frame(ctl, readback_metrics=False)
    assert not drag.rotation_view and not drag.crop_preview_full


def test_a_drag_back_to_its_start_asks_for_the_print(ctl):
    ctl.move_rotation(1.5)
    _frame(ctl, readback_metrics=False)
    ctl._is_rendering = False
    sent = len(ctl.tasks)
    ctl.finish_warp_drag()
    assert len(ctl.tasks) == sent + 1 and not ctl.tasks[-1].crop_preview_full

    ctl._is_rendering = False
    ctl.finish_warp_drag()
    assert len(ctl.tasks) == sent + 1, "the print is already on its way"


@pytest.mark.parametrize(
    "state",
    [
        {"gpu_enabled": False},
        {"gpu_viewport_failed": True},
        {"compare_hold": True},
        {"proof": ProofSession(ProofKind.TONE)},
        {"zones_overlay": True},
        {"export_size_view": True},
        {"flat_peek": True},
        {"negative_peek": True},
        {"embedded_peek": True},
        {"active_tool": ToolMode.ANALYSIS_DRAW},
        {"last_metrics": {"gpu_fallback": True}},
    ],
    ids=lambda s: next(iter(s)),
)
def test_a_canvas_laid_out_for_the_print_keeps_the_crop(ctl, state):
    for name, value in state.items():
        setattr(ctl.state, name, value)
    ctl.move_rotation(1.5)
    assert not ctl._shows_film(interactive=True)


def test_a_large_print_from_tiles_gives_way_to_the_film(ctl):
    """Its pixels are in host memory when the GPU cannot hold them."""
    ctl.state.last_metrics["base_positive"] = np.zeros((4, 4, 3), np.float32)
    ctl.move_rotation(1.5)
    assert _frame(ctl, readback_metrics=False).rotation_view


@pytest.mark.parametrize("missing", ["", "hand", "film", "film on screen"])
def test_a_print_is_dropped_only_for_a_film_on_screen_that_the_hand_turns_again(ctl, missing):
    film, a_print = MagicMock(spec=GPUTexture), MagicMock(spec=GPUTexture)
    shown = None if missing == "film on screen" else ctl.state.config.geometry
    ctl.state.last_metrics.update(base_positive=film, rotation_view=shown)
    ctl.hand_geometry = None if missing == "hand" else ctl.state.config.geometry
    ctl._film = None if missing == "film" else (None, None, 0.0)
    metrics = {"base_positive": a_print, "memo_key": "k", "rotation_view": None, "source_hash": ctl.state.current_file_hash}
    ctl._on_render_finished(None, metrics)
    ctl._on_metrics_updated(metrics)
    assert ctl.state.last_metrics["base_positive"] is (a_print if missing else film)
    assert ctl.state.last_metrics["rotation_view"] is (None if missing else shown)


def test_a_dropped_print_leaves_what_it_measured(ctl):
    ctl.state.config = WorkspaceConfig()
    ctl.session.update_config.side_effect = lambda config, **_kw: setattr(ctl.state, "config", config)
    ctl.state.last_metrics.update(base_positive=MagicMock(spec=GPUTexture), rotation_view=ctl.state.config.geometry)
    ctl.hand_geometry, ctl._film, ctl.state.ir_degenerate = ctl.state.config.geometry, (None, None, 0.0), False
    box = MeterBox((0.1, 0.1, 0.9, 0.9), "found", autocrop_detection_key(ctl.state.config.geometry))
    bounds = SimpleNamespace(floors=(-1.5, -1.4, -1.3), ceils=(-0.3, -0.2, -0.1))
    metrics = {"base_positive": MagicMock(spec=GPUTexture), "memo_key": "k", "source_hash": ctl.state.current_file_hash}
    metrics.update(meter_resolved=box, log_bounds=bounds, ir_degenerate=True)
    sent = []
    ctl.metrics_available.connect(sent.append)
    ctl._on_render_finished(None, metrics)
    ctl._on_metrics_updated(metrics)
    process = ctl.state.config.process
    assert (process.meter_rect, process.local_floors, process.local_ceils) == (box.rect, bounds.floors, bounds.ceils)
    assert sent == [] and not ctl.state.ir_degenerate


@pytest.mark.parametrize(
    "flags, other",
    [
        ({}, False),
        ({"crop_preview_full": True, "rotation_view": True}, False),
        ({"config_override": True, "compare": True}, False),
        ({"config_override": True}, True),
        ({"crop_preview_full": True}, True),
    ],
    ids=["the print", "the film", "the split", "the flat scan", "film base"],
)
def test_another_view_lands_only_while_its_render_runs(ctl, flags, other):
    ctl._is_rendering = False
    ctl.request_render()
    ctl._emit_render_task(replace(ctl.tasks[-1], **flags))
    assert ctl.other_view_lands() is other
    ctl._is_rendering = False
    assert not ctl.other_view_lands()


@pytest.mark.parametrize("same", [True, False], ids=["shared texture", "its own texture"])
def test_no_pick_reads_the_picture_on_screen_from_a_dropped_print(ctl, same):
    film, printed = MagicMock(spec=GPUTexture), MagicMock(spec=GPUTexture)
    ctl.state.last_metrics.update(base_positive=film, normalized_log=film, rotation_view=ctl.state.config.geometry)
    ctl.hand_geometry, ctl._film = ctl.state.config.geometry, (None, None, 0.0)
    metrics = {"base_positive": printed, "normalized_log": film if same else printed, "memo_key": "k"}
    ctl._on_render_finished(None, metrics | {"source_hash": ctl.state.current_file_hash})
    assert ("normalized_log" in ctl.state.last_metrics) is not same


def test_a_failed_gpu_frame_counts_until_the_next_good_one(ctl):
    ctl._gpu_fallback_notified = True
    ctl._on_render_finished(None, {"base_positive": np.zeros((4, 4, 3), np.float32), "gpu_fallback": True})
    ctl.move_rotation(1.5)
    assert not ctl._shows_film(interactive=True)
    ctl._on_render_finished(None, {"base_positive": MagicMock(spec=GPUTexture)})
    assert ctl._shows_film(interactive=True)


@pytest.mark.parametrize(
    "before, after, renders",
    [
        (ToolMode.CROP_MANUAL, ToolMode.ANALYSIS_DRAW, True),
        (ToolMode.KEYSTONE_LINES, ToolMode.CROP_MANUAL, True),
        (ToolMode.CROP_MANUAL, ToolMode.CROP_MANUAL, False),
        (ToolMode.CROP_MANUAL, ToolMode.NONE, True),
        (ToolMode.NONE, ToolMode.ANALYSIS_DRAW, True),
        (ToolMode.ANALYSIS_DRAW, ToolMode.KEYSTONE_LINES, False),
        (ToolMode.NONE, ToolMode.WB_PICK, False),
    ],
)
def test_a_tool_that_needs_another_picture_asks_for_it(ctl, before, after, renders):
    ctl.state.active_tool = before
    ctl._is_rendering = False
    ctl.set_active_tool(after)
    assert ctl.state.active_tool == after
    assert [task.rotation_view for task in ctl.tasks] == ([after == ToolMode.CROP_MANUAL] if renders else [])


@pytest.mark.parametrize("tool, renders", [(ToolMode.CROP_MANUAL, 1), (ToolMode.NONE, 0)])
@pytest.mark.parametrize("close", ["toggle_compare", "close_compare"])
def test_the_whole_film_comes_back_when_the_split_closes(ctl, close, tool, renders):
    ctl.state.active_tool, ctl.state.compare_mode = tool, True
    getattr(ctl, close)()
    assert not ctl.state.compare_mode
    assert [t.rotation_view for t in ctl.tasks] == [True] * renders


def test_a_photo_that_loads_again_under_the_hand_is_rendered(ctl):
    st = ctl.state
    st.active_tool, st.preview_proxy = ToolMode.CROP_MANUAL, None
    _turn_to(ctl, 0.5)
    ctl._requested_file_path = "a.dng"
    ctl._is_rendering = False
    ctl._on_preview_loaded("a.dng", st.preview_raw, (8, 8), "", None, "")
    assert len(ctl.tasks) == 2 and ctl.tasks[-1].rotation_view


def test_a_scan_with_two_halves_keeps_its_print(ctl):
    ctl.active_diptych = lambda: ({}, ())
    ctl.move_rotation(1.5)
    assert not ctl._shows_film(interactive=True)


@pytest.mark.parametrize("crop", ["none", "auto", "empty corners"])
def test_every_kind_of_crop_shows_the_film(ctl, crop):
    ctl.state.config = with_auto_crop(WorkspaceConfig(), True) if crop == "auto" else _cropped(crop_rect=None, crop_to_valid=crop != "none")
    ctl.move_rotation(1.5)
    assert _frame(ctl, readback_metrics=False).rotation_view


_MASKED = replace(_cropped(), local=LocalAdjustmentsConfig(masks=(LocalMask(vertices=((0.1, 0.1), (0.4, 0.1), (0.2, 0.4))),)))


@pytest.mark.parametrize(
    "marks",
    [{}, {"active_tool": ToolMode.DUST_PICK}, {"dust_overlay_mode": "detected"}, {"config": _MASKED, "local_masks_shown": True}],
    ids=["plain", "tool", "dust overlay", "masks"],
)
def test_the_metrics_come_back_only_for_marks_that_follow_the_film(ctl, marks):
    for name, value in marks.items():
        setattr(ctl.state, name, value)
    ctl.move_rotation(1.5)
    drag = _frame(ctl, readback_metrics=False)
    assert drag.rotation_view and drag.readback_metrics is bool(marks)


@pytest.mark.parametrize("release", ["commit", "back at the start", "crop tool"])
def test_the_film_gets_its_new_place_when_the_print_follows_it(ctl, release):
    asked = []
    ctl.film_moved.connect(lambda: asked.append(ctl.print_awaited))
    if release == "crop tool":
        ctl.state.active_tool = ToolMode.CROP_MANUAL
        _frame(ctl)
    else:
        _turn_to(ctl, 1.5)
    assert not asked and not ctl.print_awaited

    ctl._is_rendering = False
    if release == "back at the start":
        ctl.finish_warp_drag()
    else:
        ctl.end_rotation_drag()
        ctl.state.active_tool = ToolMode.NONE
        ctl.request_render()
    assert asked == [True]
    _frame(ctl)
    assert asked == [True] and ctl.print_awaited, "the next print does not follow a film"

    _turn_to(ctl, 3.0)
    assert not ctl.print_awaited


@pytest.mark.parametrize("other", ["photo", "peek", "tool", "baseline"])
def test_the_film_is_not_shown_as_a_print_that_is_not_its_own(ctl, other):
    asked = []
    ctl.film_moved.connect(lambda: asked.append(other))
    ctl.state.current_file_hash = "a"
    _turn_to(ctl, 1.5)
    ctl.end_rotation_drag()
    if other == "photo":
        ctl.state.current_file_hash = "b"
        _frame(ctl)
    elif other == "tool":
        ctl.state.active_tool = ToolMode.ANALYSIS_DRAW
        _frame(ctl)
    else:
        _frame(ctl, readback_metrics=False, config_override=_cropped(), compare_capture=other == "baseline")
    assert not asked


# --- the slider ---


@pytest.fixture
def slider(qapp):
    controller = MagicMock()
    controller.state = AppState()
    sidebar = GeometrySidebar(controller)
    calls: list[str] = []
    controller.end_rotation_drag.side_effect = lambda: calls.append("end")
    controller.finish_warp_drag.side_effect = lambda: calls.append("finish")
    sidebar.update_config_section = lambda *_a, persist, **_k: calls.append("commit" if persist else "drag")
    return SimpleNamespace(handle=sidebar.fine_rot_slider.slider, sidebar=sidebar, controller=controller, calls=calls)


def test_the_handle_turns_the_picture_on_each_step(slider):
    slider.handle.setSliderDown(True)
    step = slider.sidebar.fine_rot_slider._to_int(2.0)
    slider.handle.setValue(step)
    # The slider and geometry.fine_rotation have opposite signs.
    assert slider.controller.move_rotation.call_args.args[0] == pytest.approx(-2.0)


def test_a_step_without_a_handle_turns_the_film_of_the_crop_tool(ctl):
    """A key, the wheel, a held arrow or a typed angle: at once, and the render measures it."""
    ctl.state.active_tool = ToolMode.CROP_MANUAL
    _frame(ctl)
    moved = []
    ctl.film_moved.connect(lambda: moved.append(ctl.state.config.geometry.fine_rotation))
    ctl.state.config = _sub(ctl.state.config, "geometry", fine_rotation=2.0)
    sent = len(ctl.tasks)
    _frame(ctl, readback_metrics=False)
    assert moved == [2.0] and len(ctl.tasks) == sent + 1 and not ctl.tasks[-1].hold_meter

    ctl.move_rotation(3.0)
    _frame(ctl, readback_metrics=False)
    assert moved == [2.0] and len(ctl.tasks) == sent + 1, "the hand turns it by itself"


def test_only_the_drag_of_a_warp_holds_the_meter(ctl):
    """Its release measures again, also when nothing is left to commit."""
    ctl.state.config = _sub(ctl.state.config, "geometry", converge_v=2.0)
    assert not _frame(ctl, readback_metrics=False).hold_meter, "a wheel step has no release"
    ctl.begin_warp_drag()
    assert _frame(ctl, readback_metrics=False).hold_meter
    assert not _frame(ctl).hold_meter
    override = _frame(ctl, readback_metrics=False, config_override=ctl.state.config)
    assert not override.hold_meter
    _frame(ctl, readback_metrics=False)
    ctl._is_rendering = False
    sent = len(ctl.tasks)
    ctl.finish_warp_drag()
    assert len(ctl.tasks) == sent + 1 and not ctl.tasks[-1].interactive
    assert not _frame(ctl, readback_metrics=False).hold_meter


@pytest.mark.parametrize("close", [lambda c: c.set_active_tool(ToolMode.NONE), lambda c: c.apply_auto_crop()], ids=["escape", "auto crop"])
def test_a_crop_tool_that_closes_under_the_hand_ends_the_turn(ctl, close):
    ctl.state.active_tool = ToolMode.CROP_MANUAL
    ctl.move_rotation(4.0)
    close(ctl)
    assert ctl.hand_geometry is None
    assert not _frame(ctl, readback_metrics=False).rotation_view, "the next slider shows the print"


@pytest.mark.parametrize(
    "change", [{"rotation": 1}, {"flip_horizontal": True}, {"converge_v": 3.0}, {"crop_rect": (0.1, 0.1, 0.5, 0.5)}, "another photo"]
)
def test_an_edit_that_changes_under_the_hand_is_the_one_that_turns(ctl, change):
    ctl.move_rotation(4.0)
    ctl.state.config = _sub(ctl.state.config, "geometry", fine_rotation=3.5)
    assert ctl.film_geometry() is ctl.hand_geometry
    if change == "another photo":
        ctl.state.current_file_hash = "other"
    else:
        ctl.state.config = _sub(ctl.state.config, "geometry", **change)
    assert ctl.film_geometry() == ctl.state.config.geometry
    ctl.move_rotation(5.0)
    assert ctl.hand_geometry == replace(ctl.state.config.geometry, fine_rotation=5.0)


def test_a_crop_drawn_after_a_turn_is_the_one_on_the_film(ctl):
    ctl.move_rotation(4.0)
    ctl.state.config = _sub(ctl.state.config, "geometry", fine_rotation=4.0)
    ctl.end_rotation_drag()
    ctl.state.config = _sub(ctl.state.config, "geometry", crop_rect=(0.3, 0.3, 0.6, 0.6))
    assert ctl.film_geometry() == ctl.state.config.geometry


def test_the_crop_tool_keeps_the_film_under_the_zone_overlay(ctl):
    """It draws no zones."""
    ctl.state.active_tool, ctl.state.zones_overlay = ToolMode.CROP_MANUAL, True
    assert _frame(ctl).rotation_view


def test_a_peek_that_ends_under_the_hand_gets_the_film_back(ctl):
    ctl.state.active_tool = ToolMode.CROP_MANUAL
    _turn_to(ctl, 1.0)
    sent = len(ctl.tasks)
    ctl.state.peek_frame = {"base_positive": np.zeros((4, 4, 3), np.float32)}
    _turn_to(ctl, 2.0)
    assert len(ctl.tasks) == sent + 1 and ctl.tasks[-1].rotation_view


def test_marks_that_appear_under_the_hand_get_their_metrics(ctl):
    _turn_to(ctl, 1.0)
    assert not ctl.tasks[-1].readback_metrics
    ctl.state.dust_overlay_mode = "all"
    sent = len(ctl.tasks)
    _turn_to(ctl, 2.0)
    assert len(ctl.tasks) == sent + 1 and ctl.tasks[-1].readback_metrics


def test_the_handle_of_the_crop_tool_holds_the_meter(ctl):
    """No slider is down. The film view is off here, so each step renders."""
    ctl.state.active_tool, ctl.state.proof = ToolMode.CROP_MANUAL, ProofSession(ProofKind.TONE)
    _turn_to(ctl, 1.0)
    assert ctl.tasks[-1].hold_meter


def test_the_scopes_held_by_a_settled_film_are_asked_for_on_release(ctl):
    ctl.state.active_tool = ToolMode.CROP_MANUAL
    ctl.begin_warp_drag()
    ctl.move_rotation(1.0)
    assert _frame(ctl).hold_scopes
    ctl._is_rendering = False
    sent = len(ctl.tasks)
    ctl.finish_warp_drag()
    assert len(ctl.tasks) == sent + 1 and not ctl.tasks[-1].hold_scopes


def test_a_step_that_needs_no_render_counts_as_rendered(ctl):
    """A selection or a view preference in the drag must not print over the film."""
    _turn_to(ctl, 1.0)
    _turn_to(ctl, 2.0)
    ctl._render_debounce.stop()
    ctl._render_if_state_moved()
    assert not ctl._render_debounce.isActive()


def test_a_hand_that_stops_before_a_cpu_frame_gets_its_last_angle(ctl):
    ctl.state.active_tool = ToolMode.CROP_MANUAL
    _turn_to(ctl, 1.0)
    ctl.state.config = _sub(ctl.state.config, "geometry", fine_rotation=2.0)
    ctl._render_debounce.stop()
    cpu = {"base_positive": np.zeros((4, 4, 3), np.float32), "source_hash": "preview"}
    ctl._on_render_finished(None, dict(cpu))
    assert ctl._render_debounce.isActive()
    _frame(ctl)
    ctl._on_render_finished(None, dict(cpu))
    assert not ctl._render_debounce.isActive(), "asked once for each angle"


@pytest.mark.parametrize("place", ["favorites", "toolbar"])
def test_a_drag_on_a_copy_of_the_slider_is_a_drag(slider, place):
    source = slider.sidebar.fine_rot_slider
    if place == "favorites":
        copy = mirror_slider(source)
    else:
        row = QWidget()
        layout = QHBoxLayout(row)
        row.show()
        bar = SimpleNamespace(
            _tool_slider=None,
            _tool_slider_index=0,
            _tool_layout=layout,
            _inks=bar_inks(THEME.bg_panel),
            _find_widget=lambda path: source if path == "x" else None,
        )
        ActionToolbar._swap_tool_slider(bar, "x")
        copy = bar._tool_slider
    copy.slider.setSliderDown(True)
    copy.slider.setValue(copy._to_int(2.0))
    QTest.qWait(40)
    assert slider.controller.move_rotation.call_args.args[0] == pytest.approx(-2.0)
    copy.slider.setSliderDown(False)
    assert slider.calls[-3:] == ["end", "commit", "finish"]

    slider.controller.move_rotation.reset_mock()
    copy.adjust_by(0.5)
    slider.controller.move_rotation.assert_not_called()

    if place == "toolbar":
        copy.slider.setSliderDown(True)
        ActionToolbar._swap_tool_slider(bar, "")
        assert slider.calls[-1] == "finish", "the tool closed under the hand"
        sip.delete(row)


def test_the_drag_ends_before_its_release_commits(slider):
    slider.handle.setSliderDown(True)
    slider.handle.setValue(slider.sidebar.fine_rot_slider._to_int(2.0))
    slider.handle.setSliderDown(False)
    calls = [c for c in slider.calls if c != "drag"]
    assert calls == ["end", "commit", "finish"]


def test_a_typed_angle_is_not_a_drag(slider):
    slider.sidebar.fine_rot_slider.spin.setValue(2.0)
    QTest.qWait(60)
    slider.controller.move_rotation.assert_not_called()


# --- the readings of a drag frame ---


def test_a_drag_frame_keeps_the_scopes_of_the_print():
    with patch("negpy.desktop.workers.render.ImageProcessor") as processor:
        readings = {key: object() for key in (*_SCOPE_METRICS, "scan_full_scale")}
        processor.return_value.run_pipeline.side_effect = lambda *_a, **_k: (np.zeros((2, 2, 3), np.float32), dict(readings))
        worker = RenderWorker()
        seen: list[dict] = []
        worker.finished.connect(lambda _r, m: seen.append(dict(m)))
        common = dict(buffer=np.zeros((2, 2, 3), np.float32), config=_cropped(fine_rotation=1.5), source_hash="f", preview_size=512.0)
        worker.process(RenderTask(rotation_view=True, crop_preview_full=True, interactive=True, hold_scopes=True, **common))
        worker.process(RenderTask(rotation_view=True, crop_preview_full=True, **common))
        worker.process(RenderTask(**common))
    drag, tool, print_ = seen
    assert not set(_SCOPE_METRICS) & set(drag)
    assert set(_SCOPE_METRICS) <= set(print_) and set(_SCOPE_METRICS) <= set(tool)
    assert drag["rotation_view"] and tool["rotation_view"]
    assert "scan_full_scale" not in drag, "a histogram keeps its axis"
    assert not print_["rotation_view"]


# --- where the film goes ---


def _film(**geometry) -> FilmView:
    return film_view(GeometryConfig(**geometry), (400, 600))


def _on_canvas(view: FilmView) -> np.ndarray:
    """The film's corners in units of the fitted area."""
    _fw, _fh, x, y, w, h = view.placement
    return view.outline() * (w, h) + (x, y)


@pytest.mark.parametrize(
    "geometry",
    [
        {"fine_rotation": 0.0},
        {"fine_rotation": 2.0},
        {"fine_rotation": -20.0},
        {"fine_rotation": 45.0},
        {"fine_rotation": 6.0, "converge_v": 10.0},
    ],
)
@pytest.mark.parametrize("rotation", [0, 1])
def test_all_corners_of_the_turned_film_are_on_the_canvas(geometry, rotation):
    view = _film(rotation=rotation, **geometry)
    fit = np.array(view.placement[:2])
    corners = _on_canvas(view)
    assert (corners >= -1e-6).all() and (corners <= fit + 1e-6).all()
    x, y, w, h = view.placement[2:]
    assert (w, h) == ((600, 400) if rotation == 0 else (400, 600))
    assert (x + w / 2, y + h / 2) == pytest.approx(tuple(fit / 2)), "the frame's center does not move"


def test_the_box_has_the_crop_margin_of_the_print():
    geometry = _cropped(fine_rotation=2.0, autocrop_offset=20).geometry
    y1, y2, x1, x2 = crop_roi(geometry, (1600, 2400), render_scale_factor((1600, 2400)))
    assert film_view(geometry, (1600, 2400)).crop == pytest.approx((x1 / 2400, y1 / 1600, x2 / 2400, y2 / 1600))
    small = film_view(geometry, (400, 600)).crop
    assert small == pytest.approx(film_view(geometry, (1600, 2400)).crop, abs=0.004), "the proxy has the same box"


def test_the_paper_ahead_of_the_print_has_its_color():
    cfg = _sub(_cropped(), "finish", border_size=1.0, border_color="#204060")
    assert print_view(cfg, (400, 600), 600.0).paper == pytest.approx((0x20 / 255, 0x40 / 255, 0x60 / 255))
    matched = _sub(_sub(cfg, "finish", border_match_paper=True), "toning", highlight_tint_strength=1.0)
    r, g, _b = print_view(matched, (400, 600), 600.0).paper
    assert r > g


def test_the_film_keeps_its_size_through_small_turns_and_shrinks_after():
    fits = [_film(fine_rotation=a).placement[:2] for a in (0.0, 1.0, -3.0, 3.5, 10.0)]
    assert fits[0] == pytest.approx(fits[1]) and fits[0] == pytest.approx(fits[2])
    assert fits[2] < fits[3] < fits[4]


def test_the_outline_is_the_turned_film():
    a = np.radians(10.0)
    corners = (np.array([(0, 0), (600, 0), (600, 400), (0, 400)]) - (300, 200)) @ np.array(
        [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    )
    np.testing.assert_allclose(_film(fine_rotation=10.0).outline() * (600, 400) - (300, 200), corners, atol=1e-6)


@pytest.mark.parametrize("border", [0, 20], ids=["borderless", "print border"])
def test_a_zoomed_in_canvas_keeps_the_crop_where_the_print_has_it(border):
    layout = ((720 + 2 * border, 400 + 2 * border), (border, border, 720, 400))
    geometry = _cropped(fine_rotation=2.0).geometry
    view = film_view(geometry, (400, 600), layout, print_film_scale(film_view(geometry, (400, 600)), layout))
    fw, fh, x, y, w, h = view.placement
    x1, y1, x2, y2 = view.crop
    assert (fw, fh) == layout[0]
    assert (x + x1 * w, y + y1 * h, (x2 - x1) * w, (y2 - y1) * h) == pytest.approx(layout[1])


def test_a_texture_from_before_a_turn_or_flip_is_read_as_it_stands():
    source = np.arange(4 * 6 * 3, dtype=np.float32).reshape(4, 6, 3)
    ways = [GeometryConfig(rotation=r, flip_horizontal=h, flip_vertical=v) for r in range(4) for h in (False, True) for v in (False, True)]
    stood = [apply_geometry_orientation(source, g.rotation, g.flip_horizontal, g.flip_vertical) for g in ways]
    for shown, film in zip(ways, stood):
        h, w = film.shape[:2]
        y, x = np.mgrid[0:h, 0:w]
        points = np.stack([(x + 0.5) / w, (y + 0.5) / h, np.ones_like(x)], axis=-1)
        for rendered, texture in zip(ways, stood):
            u, v, _one = np.moveaxis(points @ film_to_texture(shown, rendered).T, -1, 0)
            read = texture[(v * texture.shape[0]).astype(int), (u * texture.shape[1]).astype(int)]
            np.testing.assert_array_equal(read, film)


def _window(cfg: WorkspaceConfig, **metrics) -> SimpleNamespace:
    state = AppState(config=cfg, preview_raw=np.zeros((400, 600, 3), dtype=np.float32), last_metrics=metrics)
    controller = SimpleNamespace(
        print_awaited=False, hand_geometry=None, preview_long_edge=lambda _raw: 600.0, film_geometry=lambda: cfg.geometry
    )
    canvas = MagicMock(zoom_level=1.0, film=None)
    win = SimpleNamespace(state=state, controller=controller, _print_layout=None, _film_layout=None, canvas=canvas)
    win._zoomed_in = lambda: MainWindow._zoomed_in(win)
    return win


def _size(width: int, height: int) -> SimpleNamespace:
    return SimpleNamespace(width=width, height=height)


def test_a_zoomed_in_film_keeps_its_size_while_its_crop_shrinks():
    win = _window(_cropped())
    win._print_layout, win.canvas.zoom_level = ((720, 400), (0, 0, 720, 400)), 2.5
    first = MainWindow._film_view(win, _cropped(crop_rect=None, crop_to_valid=True, fine_rotation=2.0).geometry)
    second = MainWindow._film_view(win, _cropped(crop_rect=None, crop_to_valid=True, fine_rotation=9.0).geometry)
    assert second.placement[4:] == pytest.approx(first.placement[4:])
    x, y, w, h = first.placement[2:]
    x1, y1, x2, y2 = first.crop
    assert first.placement[:2] == (720, 400) and (x + (x1 + x2) / 2 * w, y + (y1 + y2) / 2 * h) == pytest.approx((360, 200))
    assert second.crop[2] - second.crop[0] < first.crop[2] - first.crop[0]


def test_the_crop_tool_and_a_fitted_canvas_show_all_of_the_film():
    geometry = _cropped(fine_rotation=9.0).geometry
    win = _window(_cropped())
    win._print_layout = ((720, 400), (0, 0, 720, 400))
    fitted = film_view(geometry, (400, 600)).placement
    assert MainWindow._film_view(win, geometry).placement == fitted
    win.canvas.zoom_level, win.state.active_tool = 2.5, ToolMode.CROP_MANUAL
    assert MainWindow._film_view(win, geometry).placement == fitted
    printed = (720, 400, -120, -80, 600, 400)
    win.canvas.film = replace(film_view(geometry, (400, 600)), placement=printed, paper=(1.0, 1.0, 1.0))
    assert MainWindow._film_view(win, geometry).placement == fitted, "the print it was laid out as"
    win.canvas.film = replace(win.canvas.film, paper=None)
    assert MainWindow._film_view(win, geometry).placement == printed
    win.canvas.film = replace(win.canvas.film, placement=(*printed[:4], 600, 404))
    assert MainWindow._film_view(win, geometry).placement == fitted, "another film"


@pytest.mark.parametrize("move", [lambda f: f.flipped(True), lambda f: f.flipped(False), lambda f: f.rotated(1), lambda f: f.rotated(2)])
def test_a_zoomed_in_crop_tool_keeps_its_detail_through_a_turn_or_flip(move):
    geometry = _cropped(fine_rotation=16.0).geometry
    win = _window(_cropped())
    win.canvas.zoom_level, win.state.active_tool = 2.5, ToolMode.CROP_MANUAL
    zoomed = film_view(_cropped().geometry, (400, 600), ((721.3, 401.7), (0, 0, 720, 400)), 1.37)
    fitted = film_view(geometry, (400, 600))
    held = win.canvas.film = move(replace(zoomed, placement=(*zoomed.placement[:4], *fitted.placement[4:])))
    turned = replace(geometry, rotation=1) if held.placement[4] < held.placement[5] else geometry
    assert MainWindow._film_view(win, turned).placement == held.placement


@pytest.mark.parametrize("zoom, turns", [(1.0, 0), (3.0, 0), (3.0, 1)])
def test_a_drag_that_begins_before_the_print_lands_goes_on_from_that_print(zoom, turns):
    cfg = _sub(_cropped(crop_rect=None, crop_to_valid=True), "finish", border_size=1.0)
    first, second = (replace(cfg.geometry, fine_rotation=angle) for angle in (2.0, 9.0))
    win = _window(cfg)
    win._print_layout, win.canvas.zoom_level = ((600, 400), (0, 0, 600, 400)), 3.0
    MainWindow._film_view(win, first)
    win.controller.print_awaited = True
    printed = win.canvas.film = MainWindow._film_view(win, second).rotated(turns)
    second = replace(second, rotation=turns)
    win.controller.hand_geometry, win.canvas.zoom_level = second, zoom
    taken = MainWindow._film_view(win, second)
    if zoom == 1.0:
        assert taken.placement == film_view(second, (400, 600)).placement
    else:
        assert printed.paper is not None and taken.placement == pytest.approx(printed.placement, abs=2.0)


@pytest.mark.parametrize("zoom, then", [(1.0, 2.5), (2.5, 1.0), (1.1, 1.0), (0.5, 1.0)])
def test_a_zoom_in_a_drag_does_not_lay_the_film_out_again(zoom, then):
    geometry = _cropped(fine_rotation=2.0).geometry
    win = _window(_cropped())
    win._print_layout, win.canvas.zoom_level = ((720, 400), (0, 0, 720, 400)), zoom
    first = MainWindow._film_view(win, geometry).placement
    win.canvas.zoom_level = then
    assert MainWindow._film_view(win, geometry).placement == first
    assert (first == film_view(geometry, (400, 600)).placement) == (zoom <= 1.0)


@pytest.mark.parametrize("side", [0, 1, 5, 9, 10, 40])
@pytest.mark.parametrize("paper", ["Original", "4:5"])
def test_a_crop_of_a_few_pixels_has_a_view(side, paper):
    """It runs on the UI thread, where an error ends the app."""
    rect = (0.3, 0.3, 0.3 + (side + 0.01) / 1600, 0.3 + (side + 0.01) / 1066)
    cfg = _sub(_sub(WorkspaceConfig(), "export", paper_aspect_ratio=paper), "geometry", crop_rect=rect, crop_from_auto=False)
    assert np.isfinite(print_view(cfg, (1066, 1600), 1600.0).placement).all()


def test_a_released_film_waits_as_its_print_until_the_hand_is_back():
    cfg = _cropped(fine_rotation=9.0)
    win = _window(cfg, rotation_view=cfg.geometry, source_hash="f")
    win.state.current_file_hash = "f"
    win._film_view = lambda geometry: MainWindow._film_view(win, geometry)
    win._film_now = lambda: MainWindow._film_now(win)
    win.canvas.film = MainWindow._film_view(win, cfg.geometry)
    assert win.canvas.film.paper is None

    win.controller.print_awaited = True
    MainWindow._place_film(win)
    shown = win.canvas.show_film.call_args.args[0]
    assert shown.paper == (1.0, 1.0, 1.0) and shown.placement == print_view(cfg, (400, 600), 600.0).placement

    win.controller.hand_geometry = cfg.geometry
    assert MainWindow._film_view(win, cfg.geometry).paper is None

    win.canvas.show_film.reset_mock()
    win.state.current_file_hash = "another photo"
    MainWindow._place_film(win)
    win.canvas.show_film.assert_not_called()

    win.state.current_file_hash = "f"
    win.canvas = MagicMock(film=None)
    MainWindow._place_film(win)
    win.canvas.show_film.assert_not_called()


def test_a_print_turns_about_the_middle_of_its_film():
    cfg = _cropped(fine_rotation=1.5)
    win = _window(cfg, render_identity=("f", cfg))
    angle, pivot = MainWindow._shown_rotation(win, _size(360, 200), None)
    assert angle == 1.5
    assert pivot == pytest.approx(((300 - 120) / 360, (200 - 80) / 200))
    win = _window(cfg, render_identity=("f", cfg), active_roi=(80, 280, 120, 480), render_long_edge=6000)
    assert MainWindow._shown_rotation(win, _size(3600, 2000), None)[1] == pytest.approx(pivot), "tiles report the crop of their preview"

    turned = _sub(cfg, "geometry", rotation=1)
    win = _window(turned, render_identity=("f", turned))
    assert MainWindow._shown_rotation(win, _size(240, 300), None)[1] == pytest.approx(((200 - 80) / 240, (300 - 120) / 300))

    auto = _sub(cfg, "geometry", crop_from_auto=True)
    win = _window(auto, render_identity=("f", auto))
    assert MainWindow._shown_rotation(win, _size(360, 200), None)[1] == (0.5, 0.5), "an auto crop goes with its film"


@pytest.mark.parametrize("shown", ["print border", "peek", "host pixels"])
def test_a_picture_that_a_turn_does_not_describe_waits_for_its_render(shown):
    cfg = _cropped(fine_rotation=1.5)
    win = _window(cfg, render_identity=None if shown == "peek" else ("f", cfg), active_roi=(80, 280, 120, 480))
    buffer = np.zeros((200, 360, 3), np.float32) if shown == "host pixels" else _size(360, 200)
    content = (20, 20, 320, 160) if shown == "print border" else None
    assert MainWindow._shown_rotation(win, buffer, content)[0] is None


# --- the canvas ---


def _canvas(qapp) -> ImageCanvas:
    state = AppState()
    with (
        patch("negpy.desktop.view.canvas.widget.GPUDevice.get", return_value=MagicMock(is_available=True)),
        patch("negpy.desktop.view.canvas.widget.GPUCanvasWidget.initialize_gpu"),
    ):
        canvas = ImageCanvas(state)
    state.gpu_enabled = True
    canvas.resize(900, 640)
    canvas.overlay.resize(900, 640)
    gpu = canvas.gpu_widget
    gpu.canvas = MagicMock()
    gpu._draw_now = MagicMock()
    return canvas


def _uniforms(canvas: ImageCanvas) -> tuple[float, ...]:
    """The floats that one draw sends to the shader."""
    gpu = canvas.gpu_widget
    dpr = gpu.devicePixelRatioF()
    gpu.device, gpu.render_pipeline, gpu.bind_group_layout, gpu.context = (MagicMock() for _ in range(4))
    gpu.context.get_current_texture.return_value = MagicMock(width=900 * dpr, height=640 * dpr)
    gpu._draw_frame()
    return struct.unpack(f"{_UNIFORM_FLOATS}f", gpu.device.queue.write_buffer.call_args.args[2])


_TEXEL_SCALE, _BEFORE_SCALE, _ORIENT = 8, 11, 20


def _drawn_rect(canvas: ImageCanvas) -> tuple[float, ...]:
    """Where the shader puts its quad, in widget pixels, with its zoom and pan."""
    x, y, w, h, zoom, pan_x, pan_y, *_ = _uniforms(canvas)
    left, top = x * zoom + 2 * pan_x, y * zoom - 2 * pan_y
    return ((left + 1) / 2 * 900, (1 - top) / 2 * 640, w * zoom / 2 * 900, h * zoom / 2 * 640)


def _rect(r: QRectF) -> tuple[float, ...]:
    return (r.x(), r.y(), r.width(), r.height())


def _texture(width: int, height: int) -> SimpleNamespace:
    texture = SimpleNamespace(width=width, height=height, view=MagicMock(), draw_lock=MagicMock(), destroy=lambda: None, pooled=True)
    texture.clone_gpu = lambda: texture
    return texture


@pytest.mark.parametrize("zoom, pan", [(1.0, (0.0, 0.0)), (2.5, (0.1, -0.2))])
def test_the_box_and_the_outline_are_on_the_film_that_the_shader_draws(qapp, zoom, pan):
    canvas = _canvas(qapp)
    overlay = canvas.overlay
    print_, film = _texture(720, 400), _texture(300, 200)
    with patch("negpy.desktop.view.canvas.widget.GPUTexture", SimpleNamespace):
        canvas.gpu_widget.set_transform(zoom, *pan)
        overlay.set_transform(zoom, *pan)
        canvas.state.last_metrics["base_positive"] = print_
        canvas.update_buffer(print_, "Adobe RGB")
        before, fit = _rect(overlay._view_rect), canvas._fit_scale()
        assert _drawn_rect(canvas) == pytest.approx(before, abs=0.01)
        assert overlay._film_box() is None

        layout = ((720, 400), (0, 0, 720, 400))
        canvas.state.last_metrics["base_positive"] = film
        canvas.update_buffer(film, "Adobe RGB", film=film_view(_cropped(fine_rotation=5.0).geometry, (400, 600), layout, 2.0))
        assert _rect(overlay._film_box()) == pytest.approx(before, abs=0.01)
        assert _drawn_rect(canvas) == pytest.approx(_rect(overlay._shown_area().boundingRect()), abs=0.01)
        # The proxy holds fewer pixels across the same film, so each one is that much larger.
        assert canvas._fit_scale() == pytest.approx(fit * 1200 / 300)

        canvas.show_film(film_view(_cropped(fine_rotation=12.0).geometry, (400, 600)))
        assert _drawn_rect(canvas) == pytest.approx(_rect(overlay._shown_area().boundingRect()), abs=0.01)

        canvas.update_buffer(print_, "Adobe RGB")
        assert _rect(overlay._view_rect) == before and overlay._film_box() is None


def test_a_change_between_print_and_film_is_drawn_with_its_marks(qapp):
    """The overlay paints before a requested draw, so its marks would be on the picture before."""
    canvas = _canvas(qapp)
    draws = canvas.gpu_widget._draw_now
    films: list = []
    draws.side_effect = lambda: films.append(canvas.gpu_widget.film)
    cfg = _cropped(fine_rotation=5.0)
    film, turned, ahead = _film(fine_rotation=1.0), _film(fine_rotation=5.0), print_view(cfg, (400, 600), 600.0)
    canvas.gpu_widget.show()
    with patch("negpy.desktop.view.canvas.widget.GPUTexture", SimpleNamespace):
        canvas.update_buffer(_texture(720, 400), "Adobe RGB")
        films.clear()
        canvas.update_buffer(_texture(300, 200), "Adobe RGB", film=film)
        canvas.show_film(turned)
        canvas.update_buffer(_texture(300, 200), "Adobe RGB", film=turned)
        assert films == [film], "a step of the hand waits for the screen"
        canvas.show_film(ahead)
        canvas.show_film(film)
        canvas.update_buffer(_texture(720, 400), "Adobe RGB")
        canvas.update_buffer(_texture(720, 400), "Adobe RGB")
    assert films == [film, ahead, film, None]


@pytest.mark.parametrize("border", [0, 20], ids=["borderless", "print border"])
def test_points_drawn_ahead_of_the_print_stay_on_the_picture(qapp, border):
    canvas = _canvas(qapp)
    overlay = canvas.overlay
    cfg = _sub(_cropped(fine_rotation=5.0), "finish", border_size=1.0 if border else 0.0)
    _w, _h, cw, ch, left, top, _dpi = GPUEngine.layout_dims(cfg, 360, 200, 600.0)
    paper = _texture(_w, _h)
    with patch("negpy.desktop.view.canvas.widget.GPUTexture", SimpleNamespace):
        canvas.update_buffer(paper, "Adobe RGB", content_rect=(left, top, cw, ch))
        at = overlay._content_view_rect().center() + QPointF(60.0, -40.0)
        overlay._lasso_pts, overlay._shape_draw_p1 = [QPointF(at)], QPointF(at)
        canvas.update_buffer(_texture(300, 200), "Adobe RGB", film=film_view(cfg.geometry, (400, 600)))
        moved = overlay._lasso_pts[0]
        canvas.show_film(print_view(cfg, (400, 600), 600.0))
        for point in (overlay._lasso_pts[0], overlay._shape_draw_p1):
            assert (point.x(), point.y()) == pytest.approx((at.x(), at.y()), abs=0.5)
        canvas.update_buffer(paper, "Adobe RGB", content_rect=(left, top, cw, ch))
    assert (moved - at).manhattanLength() > 5, "the film is smaller on screen"
    assert (overlay._lasso_pts[0] - at).manhattanLength() < 0.5


def test_the_handles_of_a_mask_are_where_the_turned_film_has_them(qapp):
    canvas = _canvas(qapp)
    overlay = canvas.overlay
    corners = ((0.3, 0.3), (0.65, 0.32), (0.5, 0.7))
    mask = LocalMask(vertices=corners)
    canvas.state.config = replace(_cropped(fine_rotation=9.0), local=LocalAdjustmentsConfig(masks=(mask,)))
    canvas.state.local_selected_mask = 0
    with patch("negpy.desktop.view.canvas.widget.GPUTexture", SimpleNamespace):
        canvas.update_buffer(_texture(300, 200), "Adobe RGB", film=_film(fine_rotation=9.0))
    v = overlay._view_rect
    before = [QPointF(v.x() + x * v.width(), v.y() + y * v.height()) for x, y in corners]
    overlay._local_mask_screen_ctrl, overlay._local_mask_screen_polys = [before], [before]
    image = QImage(900, 640, QImage.Format.Format_ARGB32)
    painter = QPainter(image)
    with overlay._on_film(painter):
        drawn = [painter.transform().map(p) for p in before]
    painter.end()
    assert min((a - b).manhattanLength() for a, b in zip(drawn, before)) > 12

    deleted, selected = [], []
    overlay.local_vertex_deleted.connect(lambda _mask, vertex: deleted.append(vertex))
    overlay.local_mask_selected.connect(selected.append)
    for at in drawn:
        assert overlay._try_start_vertex_edit(at), "it does not start a new mask on the handle"
        assert overlay.try_delete_local_vertex(at)
    assert not overlay._try_start_vertex_edit(before[1])
    assert overlay._local_edit_verts is None, "the print moves the handles when it lands"
    assert deleted == [0, 1, 2]
    middle = (drawn[0] + drawn[1] + drawn[2]) / 3
    assert all(overlay._try_select_mask_at(at + (middle - at) * 0.03) for at in drawn) and selected == [0, 0, 0]


def test_a_frame_from_the_cpu_is_shown_as_it_is(qapp):
    canvas = _canvas(qapp)
    canvas.update_buffer(np.zeros((200, 300, 3), np.float32), "Adobe RGB", film=film_view(_cropped(fine_rotation=5.0).geometry, (400, 600)))
    assert canvas.film is None and canvas.gpu_widget.film is None


@pytest.mark.parametrize(
    "turn, geometry",
    [
        (lambda c: c.rotate_display(1), {"rotation": 1}),
        (lambda c: c.rotate_display(-1), {"rotation": 3}),
        (lambda c: c.rotate_display(2), {"rotation": 2}),
    ],
    ids=["left", "right", "half"],
)
def test_a_quarter_turn_moves_the_film_as_its_render_will(qapp, turn, geometry):
    canvas = _canvas(qapp)
    start = _film(crop_rect=(0.1, 0.2, 0.7, 0.8), fine_rotation=5.0, converge_v=5.0)
    with patch("negpy.desktop.view.canvas.widget.GPUTexture", SimpleNamespace):
        canvas.update_buffer(_texture(300, 200), "Adobe RGB", film=start)
        turn(canvas)
    turns = geometry["rotation"]
    got = canvas.film
    assert got.sideways == bool(turns % 2)
    spin = np.linalg.matrix_power(np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 1.0], [0.0, 0.0, 1.0]]), turns)
    want = np.column_stack([start.outline(), np.ones(4)]) @ spin.T
    np.testing.assert_allclose(sorted(got.outline().tolist()), sorted(want[:, :2].tolist()), atol=1e-9)
    assert got.placement[:2] == (start.placement[1::-1] if turns % 2 else start.placement[:2])
    x1, y1, x2, y2 = start.crop
    for _ in range(turns):
        x1, y1, x2, y2 = y1, 1 - x2, y2, 1 - x1
    assert got.crop == pytest.approx((x1, y1, x2, y2))
    uniforms = _uniforms(canvas)
    assert canvas.gpu_widget.display_rotation and uniforms[_ORIENT] == 0.0, "the film view turns the texture itself"
    texels = 200 if turns % 2 else 300
    assert uniforms[_TEXEL_SCALE] == pytest.approx(canvas.overlay._view_rect.width() * canvas.devicePixelRatioF() / texels)
    assert _drawn_rect(canvas) == pytest.approx(_rect(canvas.overlay._shown_area().boundingRect()), abs=0.01)


def test_the_box_of_the_crop_tool_goes_with_a_quarter_turn(qapp):
    canvas = _canvas(qapp)
    overlay = canvas.overlay
    overlay._tool_mode = ToolMode.CROP_MANUAL
    with patch("negpy.desktop.view.canvas.widget.GPUTexture", SimpleNamespace):
        canvas.update_buffer(_texture(300, 200), "Adobe RGB", film=_film(crop_rect=(0.1, 0.2, 0.7, 0.8), fine_rotation=5.0))
        canvas.rotate_display(1)
        assert overlay._crop_rect_norm == pytest.approx((0.2, 0.3, 0.8, 0.9))
        overlay._crop_drag_mode, overlay._crop_rect_norm = "br", (0.2, 0.3, 0.5, 0.5)
        canvas.show_film(_film(crop_rect=(0.1, 0.2, 0.7, 0.8), fine_rotation=6.0))
        assert overlay._crop_rect_norm == (0.2, 0.3, 0.5, 0.5), "a corner in the hand stays there"


def test_each_step_asks_for_a_draw(qapp):
    gpu = _canvas(qapp).gpu_widget
    for step in (lambda: gpu.turn_to(2.0), lambda: gpu.show_film(_film(fine_rotation=2.0))):
        gpu.canvas.request_draw.reset_mock()
        step()
        gpu.canvas.request_draw.assert_called_once()


def test_what_the_hand_holds_in_the_crop_tool_goes_with_a_zoom_but_not_with_a_refit(qapp):
    canvas = _canvas(qapp)
    overlay = canvas.overlay
    overlay._tool_mode = ToolMode.CROP_MANUAL
    start = QPointF(500.0, 300.0)
    with patch("negpy.desktop.view.canvas.widget.GPUTexture", SimpleNamespace):
        canvas.update_buffer(_texture(300, 200), "Adobe RGB", film=_film(fine_rotation=1.0))
        overlay._rotate_center, overlay._rotate_press, overlay._crop_anchor_screen = QPointF(start), QPointF(start), QPointF(start)
        canvas.show_film(_film(fine_rotation=1.0, crop_rect=(0.3, 0.1, 0.6, 0.9)))
        assert overlay._crop_anchor_screen == start, "another box on the same film"
        canvas.show_film(_film(fine_rotation=20.0))
        assert overlay._rotate_center == overlay._rotate_press == start
        overlay._crop_anchor_screen = QPointF(start)
        before = _rect(overlay._view_rect)
        overlay.set_transform(2.0, 0.1, -0.1)
    x, y, w, h = _rect(overlay._view_rect)
    want = (x + (500.0 - before[0]) / before[2] * w, y + (300.0 - before[1]) / before[3] * h)
    for point in (overlay._rotate_center, overlay._rotate_press, overlay._crop_anchor_screen):
        assert (point.x(), point.y()) == pytest.approx(want)


def test_a_point_on_the_edge_is_on_the_picture_and_one_past_it_is_not(qapp):
    """A stroke is clamped to the edge, where a division can round past 1."""
    overlay = _canvas(qapp).overlay
    overlay._content_rect = None
    rng = np.random.default_rng(1)
    for x, y, w, h in rng.uniform((0, 0, 300, 300), (400, 400, 1600, 1600), (300, 4)):
        overlay._view_rect = r = QRectF(x, y, w, h)
        middle = r.center()
        for edge, (dx, dy), want in (
            (QPointF(r.left(), middle.y()), (-0.5, 0.0), (0.0, 0.5)),
            (QPointF(r.right(), middle.y()), (0.5, 0.0), (1.0, 0.5)),
            (QPointF(middle.x(), r.top()), (0.0, -0.5), (0.5, 0.0)),
            (QPointF(middle.x(), r.bottom()), (0.0, 0.5), (0.5, 1.0)),
        ):
            on = overlay._map_to_image_coords(edge)
            assert on == pytest.approx(want) and 0.0 <= min(on) and max(on) <= 1.0
            assert overlay._map_to_image_coords(edge + QPointF(dx, dy)) is None


def test_a_released_texture_takes_its_film_view_with_it(qapp):
    canvas = _canvas(qapp)
    with patch("negpy.desktop.view.canvas.widget.GPUTexture", SimpleNamespace):
        canvas.update_buffer(_texture(300, 200), "Adobe RGB", film=_film(fine_rotation=5.0))
        canvas.release_gpu_texture()
    assert canvas.film is None and canvas.gpu_widget.film is None


def test_marks_and_the_cursor_follow_the_turned_film(qapp):
    canvas = _canvas(qapp)
    overlay = canvas.overlay
    with patch("negpy.desktop.view.canvas.widget.GPUTexture", SimpleNamespace):
        canvas.update_buffer(_texture(300, 200), "Adobe RGB", film=_film(fine_rotation=8.0, converge_h=6.0))
    view = overlay._view_rect
    image = QImage(900, 640, QImage.Format.Format_ARGB32)
    painter = QPainter(image)
    for u, v in ((0.1, 0.15), (0.9, 0.2), (0.5, 0.95)):
        with overlay._on_film(painter):
            at = painter.transform().map(QPointF(view.x() + u * view.width(), view.y() + v * view.height()))
        assert overlay._map_to_image_coords(at) == pytest.approx((u, v), abs=1e-6)
        assert overlay._on_shown_picture(at) == pytest.approx((u, v), abs=1e-6)
    painter.end()
    corner = overlay._norm_to_screen(0.005, 0.005)
    assert view.contains(corner) and overlay._map_to_image_coords(corner) is None, "the padding is not film"


@pytest.mark.parametrize("tool", [ToolMode.NONE, ToolMode.CROP_MANUAL])
def test_the_leveling_grid_stays_in_the_box(qapp, tool):
    canvas = _canvas(qapp)
    overlay = canvas.overlay
    with patch("negpy.desktop.view.canvas.widget.GPUTexture", SimpleNamespace):
        canvas.update_buffer(_texture(300, 200), "Adobe RGB", film=_film(crop_rect=(0.2, 0.2, 0.8, 0.7), fine_rotation=5.0))
    overlay._tool_mode, overlay._crop_rect_norm = tool, (0.3, 0.3, 0.6, 0.6) if tool == ToolMode.CROP_MANUAL else None
    overlay._rotation_grid_visible = True
    image = QImage(900, 640, QImage.Format.Format_ARGB32)
    drawn: list[QRectF] = []
    with patch.object(overlay, "_draw_rotation_grid", lambda _painter, rect: drawn.append(rect)):
        overlay.render(image)
    x1, y1, x2, y2 = overlay._crop_rect_norm or (0.2, 0.2, 0.8, 0.7)
    box = QRectF(overlay._norm_to_screen(x1, y1), overlay._norm_to_screen(x2, y2))
    assert _rect(drawn[0]) == pytest.approx(_rect(box), abs=1.0)


def test_only_the_print_is_on_the_canvas_after_the_release(qapp):
    """No dimmed film, no box of the crop, and the leveling grid on the picture."""
    canvas = _canvas(qapp)
    overlay = canvas.overlay
    canvas.state.grain_focuser = overlay._crop_preview_visible = True
    overlay._crop_preview_rect = (0.1, 0.1, 0.9, 0.9)
    cfg = _sub(_cropped(fine_rotation=5.0), "finish", border_size=1.0)
    image = QImage(900, 640, QImage.Format.Format_ARGB32)

    with patch("negpy.desktop.view.canvas.widget.GPUTexture", SimpleNamespace):
        canvas.update_buffer(_texture(300, 200), "Adobe RGB", film=film_view(cfg.geometry, (400, 600)))
    canvas.show_film(print_view(cfg, (400, 600), 600.0))
    paper_w, paper_h, content_w, content_h, left, top, _dpi = GPUEngine.layout_dims(cfg, 360, 200, 600.0)
    paper = overlay._view_rect_for_size(paper_w, paper_h)
    scale = paper.width() / paper_w
    box = (paper.x() + left * scale, paper.y() + top * scale, content_w * scale, content_h * scale)
    assert _rect(overlay._film_box()) == pytest.approx(box, abs=0.01)
    assert _rect(overlay._shown_area().boundingRect()) == pytest.approx(box, abs=0.01)
    assert _drawn_rect(canvas) == pytest.approx(_rect(paper), abs=0.01)
    boxes: list[QRectF] = []
    loupes, trims = [], []
    with (
        patch("negpy.desktop.view.canvas.overlay._draw_dashed_frame", lambda _painter, rect: boxes.append(rect)),
        patch.object(overlay, "_draw_grain_loupe", lambda _painter: loupes.append(1)),
        patch.object(overlay, "_draw_crop_preview", lambda *_a: trims.append(1)),
    ):
        overlay.render(image)
        assert not boxes and not loupes, "the texture under the loupe is not the print yet"
        assert len(trims) == 1
        canvas.show_film(film_view(cfg.geometry, (400, 600)))
        overlay.render(image)
        assert len(boxes) == len(loupes) == 1
    assert len(trims) == 1, "the film view shows what the crop trims"


def test_all_of_the_film_past_the_crop_is_dimmed(qapp):
    canvas = _canvas(qapp)
    overlay = canvas.overlay
    with patch("negpy.desktop.view.canvas.widget.GPUTexture", SimpleNamespace):
        canvas.update_buffer(_texture(300, 200), "Adobe RGB", film=_film(crop_rect=(0.2, 0.2, 0.8, 0.7), fine_rotation=10.0))
    image = QImage(900, 640, QImage.Format.Format_ARGB32)
    overlay.render(image)
    clear = image.pixelColor(2, 2).value()

    def dimmed(x, y):
        return image.pixelColor(overlay._norm_to_screen(x, y).toPoint()).value() < clear

    past_the_frame = max(_film(fine_rotation=10.0).outline().tolist(), key=lambda p: p[0])
    assert past_the_frame[0] > 1.05
    assert dimmed(past_the_frame[0] - 0.02, past_the_frame[1]) and dimmed(0.1, 0.5) and not dimmed(0.5, 0.5)


def test_the_turn_lasts_until_the_released_frame(qapp):
    gpu = _canvas(qapp).gpu_widget
    gpu.set_shown_rotation(1.0, (0.5, 0.5))
    gpu.turn_to(3.0)
    assert gpu._turn() == pytest.approx(np.radians(2.0))
    gpu.set_shown_rotation(2.5, (0.5, 0.5))
    assert gpu._turn() == pytest.approx(np.radians(0.5)), "a drag frame arrives, and the hand is ahead of it"
    gpu.end_turn()
    assert gpu._turn() == pytest.approx(np.radians(0.5)), "the print is not here yet"
    gpu.set_shown_rotation(3.0, (0.5, 0.5))
    assert gpu._turn() == 0.0
    gpu.turn_to(4.0)
    gpu.display_flip_h = True
    assert gpu._turn() == 0.0, "a mirrored texture turns the other way"
    gpu.display_flip_h = False
    assert gpu._turn() == pytest.approx(np.radians(1.0))
    gpu.set_shown_rotation(None, (0.5, 0.5))
    assert gpu._turn() == 0.0


# --- the pixels ---


_PADDING = (0.9, 0.1, 0.7)


def _smooth(h: int, w: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w] / 30.0
    return np.stack([0.5 + 0.4 * np.sin(xx + 0.5 * yy), 0.5 + 0.4 * np.cos(yy), 0.5 + 0.4 * np.sin(xx - yy)], -1).astype(np.float32)


def _packed(picture: np.ndarray) -> RgbFrame:
    """A picture as an HQ frame holds it."""
    frame = RgbFrame(picture.shape[1], picture.shape[0])
    GPUDevice.get().device.queue.write_buffer(frame.view, 0, np.ascontiguousarray(picture, dtype=np.float32))
    return frame


def _draw(
    picture: np.ndarray,
    shown: float = 0.0,
    hand: float = 0.0,
    pivot=(0.5, 0.5),
    film: FilmView | None = None,
    packed: bool = False,
    before: tuple | None = None,
) -> np.ndarray:
    """The canvas shader's output for `picture`, one screen pixel per texel. `before`: the left half of a split, with
    its `before_film` and the rect of its picture."""
    h, w = picture.shape[:2]
    sw, sh = (w, h) if film is None else (int(film.placement[0]), int(film.placement[1]))
    device = GPUDevice.get().device
    texture = GPUTexture(w, h)
    texture.upload(picture)
    try:
        screen = GPUTexture(sw, sh, format="rgba32float", usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC)
    except wgpu.GPUValidationError:
        pytest.skip("wgpu's OpenGL backend cannot draw into 32-bit floats")
    gpu = GPUCanvasWidget()
    gpu.canvas = MagicMock()
    gpu.device, gpu.format = device, "rgba32float"
    gpu.context = MagicMock()
    gpu.context.get_current_texture.return_value = screen.texture
    gpu.uniform_buffer = device.create_buffer(size=4 * _UNIFORM_FLOATS, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
    gpu._dummy_before_view = GPUTexture(1, 1).view
    with patch("negpy.desktop.view.canvas.gpu_widget.get_display_lut", side_effect=RuntimeError):
        gpu._upload_display_lut()
    gpu._create_render_pipeline(gpu.format)
    gpu._bg = _PADDING
    gpu.film = film
    gpu.set_shown_rotation(shown, pivot)
    gpu.turn_to(hand)
    gpu.update_texture(_packed(picture) if packed else texture)
    if before is not None:
        baseline = GPUTexture(before[0].shape[1], before[0].shape[0])
        baseline.upload(before[0])
        gpu.before_film = before[1]
        gpu.set_compare_state(baseline, *before[2:], *(None,) * (4 - len(before)), 0.5, 1)
    gpu._draw_frame()
    return screen.readback()[..., :3].copy()


def test_the_film_on_screen_changes_with_its_picture(qapp):
    """Two pictures can come between two looks, and the memory of the first look's one is free for the second."""
    gpu, sub = GPUCanvasWidget(), SimpleNamespace(_last_image=None)
    gpu.canvas = SimpleNamespace(_subwidget=sub)

    def arrives() -> None:
        sub._last_image = (QImage(4, 4, QImage.Format.Format_RGB32), None)

    arrives()
    for angle in (1.0, 2.0, 3.0):
        film = _film(fine_rotation=angle)
        gpu._film_drawn = film, gpu._bitmap()
        assert gpu.film_on_screen() is not film
        arrives()
        arrives()
        assert gpu.film_on_screen() is film


@needs_gpu
def test_the_turned_picture_is_the_edit_at_the_hands_angle(qapp):
    film = _smooth(240, 360)
    roi = np.s_[40:200, 90:330]
    pivot = ((180 - 90) / 240, (120 - 40) / 160)
    inside = np.s_[20:-20, 20:-20]

    old, new = apply_fine_rotation(film, 1.0)[roi], apply_fine_rotation(film, 4.0)[roi]
    turned = _draw(old, shown=1.0, hand=4.0, pivot=pivot)

    error = np.abs(turned - new)[inside].mean()
    assert error < 0.004
    assert np.abs(old - new)[inside].mean() > 10 * error
    np.testing.assert_allclose(_draw(old, shown=1.0, hand=1.0, pivot=pivot), old, atol=2e-3)
    np.testing.assert_array_equal(_draw(old, shown=1.0, hand=4.0, pivot=pivot, packed=True), turned)


def _at_frame_size(view: FilmView) -> FilmView:
    """The frame at one screen pixel per film pixel, with nothing around it."""
    w, h = view.placement[4:]
    return replace(view, placement=(w, h, 0.0, 0.0, w, h))


@needs_gpu
@pytest.mark.parametrize("rendered", [{}, {"rotation": 1}, {"flip_horizontal": True}], ids=["same", "quarter", "flip"])
def test_each_half_of_the_split_is_its_own_film(qapp, rendered):
    """The baseline can be from before a quarter turn or flip."""
    edit = _smooth(200, 300)
    baseline = 1.0 - edit[::-1] + 0.05 * np.random.default_rng(0).random((200, 300, 3), np.float32)  # grain shows the filter
    geometry = _cropped(fine_rotation=6.0, converge_v=5.0).geometry
    view, dark = _at_frame_size(film_view(geometry, edit.shape)), (1.5, 0.8, 0.0)
    texture = np.ascontiguousarray(apply_geometry_orientation(baseline, rendered.get("rotation", 0), "flip_horizontal" in rendered, False))
    split = _draw(edit, film=view, before=(texture, (film_to_texture(geometry, replace(geometry, **rendered)), dark)))
    x1, _y1, x2, _y2 = view.crop
    middle = round(150 * (x1 + x2))
    np.testing.assert_allclose(split[:, : middle - 1], _draw(baseline, film=replace(view, vignette=dark))[:, : middle - 1], atol=1e-3)
    np.testing.assert_array_equal(split[:, middle + 1 :], _draw(edit, film=view)[:, middle + 1 :])


def test_each_half_of_the_split_has_the_filter_for_its_own_size(qapp):
    canvas = _canvas(qapp)
    gpu, to_same = canvas.gpu_widget, np.eye(3)
    gpu.update_texture(_texture(300, 200))
    gpu.film, gpu.compare_mode_code = film_view(_cropped(fine_rotation=5.0).geometry, (400, 600)), 1
    for size, ratio in (((300, 200), 1.0), ((600, 400), 0.5)):
        gpu.before_texture_view, gpu.before_image_size, gpu.before_film = MagicMock(), size, (to_same, (0.0, 0.0, 0.0))
        drawn = _uniforms(canvas)
        assert drawn[_BEFORE_SCALE] == pytest.approx(drawn[_TEXEL_SCALE] * ratio)


@needs_gpu
@pytest.mark.parametrize("hand", [6.0, 8.0], ids=["still", "turning"])
def test_a_print_beside_a_film_of_the_baseline_has_both_in_place(qapp, hand):
    film, geometry = _smooth(240, 360), _cropped(fine_rotation=6.0).geometry
    x1, y1, x2, y2 = film_view(geometry, film.shape).crop
    crop = np.s_[round(y1 * 240) : round(y2 * 240), round(x1 * 360) : round(x2 * 360)]
    printed = apply_fine_rotation(film, 6.0)[crop]
    pivot = (0.5 - x1) / (x2 - x1), (0.5 - y1) / (y2 - y1)
    to_film = print_to_texture(geometry, geometry, film.shape, (0.0, 0.0, 1.0, 1.0))
    alone = _draw(printed, shown=6.0, hand=hand, pivot=pivot)
    split = _draw(printed, shown=6.0, hand=hand, pivot=pivot, before=(film, (to_film, (0.0, 0.0, 0.0))))
    inside = np.s_[20:-20, 20:-20]
    assert np.abs(split - alone)[inside].mean() < 0.002
    assert np.abs(split - alone)[inside].max() < 0.02
    dark = (1.5, 0.8, 0.0)
    shaded = _draw(printed, shown=6.0, hand=hand, pivot=pivot, before=(film, (to_film, dark)))
    turned = _at_frame_size(film_view(replace(geometry, fine_rotation=hand), film.shape))
    half = np.s_[2:-2, 2 : shaded.shape[1] // 2 - 1]
    assert np.abs(shaded - _draw(film, film=replace(turned, vignette=dark))[crop])[half].mean() < 0.004, "its vignette stays on the crop"
    two_prints = _draw(printed, shown=6.0, hand=hand, pivot=pivot, before=(printed, None))
    np.testing.assert_allclose(two_prints, alone, atol=2e-3)


@needs_gpu
def test_the_border_of_a_work_print_stays_out_of_the_turning_split(qapp):
    edit, printed = _smooth(240, 360), 1.0 - _smooth(240, 360)
    bordered = np.ones((300, 440, 3), np.float32)
    bordered[20:260, 50:410] = printed
    plain, split = (_draw(edit, hand=8.0, before=before) for before in ((printed, None), (bordered, None, (50, 20, 360, 240))))
    assert np.abs(split - plain).mean() < 1e-3, "the filter reaches one pixel into it"


def test_a_print_with_a_border_keeps_its_picture_on_the_film():
    geometry, shape, picture = _cropped(fine_rotation=5.0, rotation=1).geometry, (240, 360), (0.1, 0.2, 0.7, 0.6)
    view = film_view(geometry, shape)
    to_film = print_to_texture(geometry, geometry, shape, picture)
    half_turned = print_to_texture(geometry, replace(geometry, rotation=3), shape, picture)
    for fx, fy in ((0.0, 0.0), (1.0, 0.3), (0.4, 1.0)):
        x, y, w = to_film @ (picture[0] + fx * picture[2], picture[1] + fy * picture[3], 1.0)
        x1, y1, x2, y2 = view.crop
        assert (x / w, y / w) == pytest.approx(view.on_film(x1 + fx * (x2 - x1), y1 + fy * (y2 - y1)))
        turned = half_turned @ (picture[0] + fx * picture[2], picture[1] + fy * picture[3], 1.0)
        assert turned[:2] / turned[2] == pytest.approx((1.0 - x / w, 1.0 - y / w)), "a film from before a half turn"


@pytest.fixture(scope="module")
def processor():
    processor = ImageProcessor()
    yield processor
    processor.cleanup()


@needs_gpu
@pytest.mark.parametrize(
    "geometry",
    [
        {"fine_rotation": 6.0},
        {"fine_rotation": -4.0, "rotation": 1},
        {"fine_rotation": 5.0, "rotation": 2, "flip_horizontal": True},
        {"fine_rotation": 3.0, "converge_v": 8.0, "converge_h": -5.0},
        {"fine_rotation": 7.0, "distortion_k1": 0.05},
        {"fine_rotation": -5.0, "distortion_k1": -0.04, "converge_h": 7.0, "rotation": 3, "flip_vertical": True},
    ],
    ids=["turn", "quarter", "flip", "tilt", "lens", "all"],
)
def test_the_film_on_screen_is_the_frame_that_the_edit_renders(qapp, processor, geometry):
    img = _smooth(200, 300) * 0.5 + 0.1
    cfg = _cropped(**geometry)

    def render(**kw):
        out, _metrics = processor.run_pipeline(img, cfg, "film", render_size_ref=300.0, crop_preview_full=True, **kw)
        return out.readback()[..., :3].copy()

    frame = render()
    view = _at_frame_size(film_view(cfg.geometry, img.shape))
    shown = _draw(render(rotation_view=True), film=view)
    assert shown.shape == frame.shape

    h, w = frame.shape[:2]
    v, u = np.mgrid[0:h, 0:w]
    p = np.stack([(u + 0.5) / w, (v + 0.5) / h, np.ones((h, w))], -1) @ view.to_film.T
    film = p[..., :2] / p[..., 2:]
    edge = np.minimum(film, 1.0 - film).min(-1) * min(w, h)
    # A lens correction can pull film from outside the source, which both repeat the edge of.
    assert np.abs(shown - frame)[edge > 4].mean() < 0.004
    assert np.abs(shown - frame)[edge > 4].max() < 0.05
    np.testing.assert_allclose(shown[edge < -2], np.broadcast_to(_PADDING, shown[edge < -2].shape), atol=1e-4)
    assert (edge < -2).any()


@needs_gpu
def test_the_edge_of_the_turned_film_has_no_steps(qapp):
    white = np.ones((400, 600, 3), np.float32)
    shown = _draw(white, film=_at_frame_size(_film(fine_rotation=6.0)))[..., 1]
    blended = (shown > 0.15) & (shown < 0.95)
    assert blended.sum() > 200


@needs_gpu
@pytest.mark.parametrize("turn", ["left", "right", "half", "mirror", "upside down", "left, mirror"])
def test_a_quarter_turn_or_flip_turns_the_whole_view(qapp, turn):
    """Ahead of its render, so the texture is the one from before."""
    film = _smooth(200, 300)
    view = _film(fine_rotation=8.0, converge_v=6.0)
    fw, fh, *_rest = view.placement
    fit = (round(fw / 2) * 2, round(fh / 2) * 2)
    view = replace(view, placement=(*fit, (fit[0] - 600) / 2, (fit[1] - 400) / 2, 600.0, 400.0))
    before = _draw(film, film=view)
    turns = {"left": 1, "half": 2, "right": 3}.get(turn)
    if turns is not None:
        after, want = view.rotated(turns), np.rot90(before, turns)
    elif turn == "left, mirror":
        after, want = view.rotated(1).flipped(True), np.rot90(before)[:, ::-1]
    else:
        after, want = view.flipped(turn == "mirror"), before[:, ::-1] if turn == "mirror" else before[::-1]
    np.testing.assert_allclose(_draw(film, film=after), want, atol=5e-3)


def _waves() -> np.ndarray:
    yy, xx = np.mgrid[0:200, 0:300] / 9.0
    return (_smooth(200, 300) * 0.5 + 0.1) * (0.55 + 0.4 * np.sin(xx) * np.cos(yy))[..., None].astype(np.float32)


def _vignette(cfg: WorkspaceConfig) -> tuple:
    return cfg.finish.vignette_stops, cfg.finish.vignette_size, cfg.finish.vignette_roundness


@needs_gpu
@pytest.mark.parametrize(
    "section, value",
    [
        ("finish", {"vignette_stops": 1.5}),
        ("finish", {"vignette_stops": -1.0, "vignette_size": 0.8, "vignette_roundness": 1.0}),
        ("exposure", {"contrast_mask_strength": 1.0}),
        ("exposure", {"diffusion": 1.0}),
    ],
    ids=["vignette", "square light vignette", "contrast mask", "diffusion"],
)
def test_a_control_that_reads_the_crop_is_the_same_in_the_box(qapp, processor, section, value):
    img, inside = _waves(), np.s_[4:-4, 4:-4]

    def shown(angle, **edit):
        cfg = _cropped(fine_rotation=angle)
        cfg = _sub(cfg, section, **edit) if edit else cfg
        common = dict(render_size_ref=300.0)
        out, metrics = processor.run_pipeline(img, cfg, "waves", **common)
        print_ = out.readback()[..., :3].copy()
        film, _ = processor.run_pipeline(img, cfg, "waves", crop_preview_full=True, rotation_view=True, **common)
        y1, y2, x1, x2 = metrics["active_roi"]
        view = replace(_at_frame_size(film_view(cfg.geometry, img.shape)), vignette=_vignette(cfg))
        return print_[inside], _draw(film.readback()[..., :3].copy(), film=view)[y1:y2, x1:x2][inside]

    for angle in (6.0, 12.0):
        plain, plain_box = shown(angle)
        print_, box = shown(angle, **value)
        assert np.abs(box - print_).mean() < np.abs(plain - print_).mean() / 8
        if section == "finish":
            assert np.abs(box - print_).max() < np.abs(plain_box - plain).max() * 1.6 + 1e-3, "no further off than without it"


@needs_gpu
def test_the_vignette_of_a_straight_film_is_the_one_of_its_print(qapp, processor):
    """With no turn, both have the same pixels, so only the falloff can differ."""
    img = _waves()
    for finish in (
        dict(vignette_stops=1.5, vignette_roundness=0.4),
        dict(vignette_stops=-0.8, vignette_size=1.0),
        dict(vignette_stops=2.0, vignette_size=0.0),
    ):
        cfg = _sub(_cropped(fine_rotation=0.0), "finish", **finish)
        out, metrics = processor.run_pipeline(img, cfg, "waves", render_size_ref=300.0)
        print_, (y1, y2, x1, x2) = out.readback()[..., :3].copy(), metrics["active_roi"]
        film = processor.run_pipeline(img, cfg, "waves", render_size_ref=300.0, crop_preview_full=True, rotation_view=True)[0]
        view = replace(_at_frame_size(film_view(cfg.geometry, img.shape)), vignette=_vignette(cfg))
        box = np.clip(_draw(film.readback()[..., :3].copy(), film=view), 0.0, 1.0)[y1:y2, x1:x2]
        # Size 0 is a step at the corner, where the GPU's rounding shows most.
        np.testing.assert_allclose(box, print_, atol=5e-3)


@needs_gpu
@pytest.mark.parametrize("geometry", [{}, {"converge_v": 9.0, "rotation": 1}, {"crop_rect": None, "flip_horizontal": True}])
@pytest.mark.parametrize("stops, size, roundness", [(1.5, 0.6, 0.0), (-1.0, 1.0, 1.0)])
def test_what_reads_the_film_has_the_vignette_on_screen(qapp, geometry, stops, size, roundness):
    """The pixel readout, the loupe and the clipping marks take the colors that the canvas draws."""
    film = _smooth(200, 300) if geometry.get("rotation", 0) % 2 == 0 else _smooth(300, 200)
    cfg = _cropped(fine_rotation=7.0, **geometry)
    view = replace(_at_frame_size(film_view(cfg.geometry, (200, 300))), vignette=(stops, size, roundness))
    h, w = film.shape[:2]
    v, u = np.mgrid[0:h, 0:w]
    read = view.vignetted(film.reshape(-1, 3), (u.ravel() + 0.5) / w, (v.ravel() + 0.5) / h).reshape(film.shape)
    want = np.clip(_draw(film, film=view), 0.0, 1.0)
    inside = np.all(want != np.float32(_PADDING), axis=-1)
    drawn = _draw(read, film=replace(view, vignette=(0.0, 0.0, 0.0)))
    assert np.abs(want - _draw(film, film=replace(view, vignette=(0.0, 0.0, 0.0)))).max() > 0.1
    np.testing.assert_allclose(drawn[inside], want[inside], atol=6e-3)
    assert read.max() <= 1.0


@needs_gpu
def test_the_readout_of_a_film_has_its_vignette(qapp):
    film = _smooth(200, 300)
    texture = GPUTexture(300, 200)
    texture.upload(film)
    canvas = _canvas(qapp)
    cfg = _cropped(fine_rotation=5.0)
    view = replace(film_view(cfg.geometry, film.shape), vignette=(1.5, 0.8, 0.0))
    canvas.state.gpu_enabled, canvas.state.gpu_viewport_failed = True, False
    canvas.update_buffer(texture, "Adobe RGB", film=view)
    at = np.array([(20, 30), (150, 100), (290, 190)])
    want = view.vignetted(film[at[:, 1], at[:, 0]], (at[:, 0] + 0.5) / 300, (at[:, 1] + 0.5) / 200)
    for (x, y), color in zip(at, want):
        assert canvas.get_pixel_rgb((x + 0.5) / 300, (y + 0.5) / 200) == pytest.approx(tuple(color), abs=1e-6)
    assert np.abs(want - film[at[:, 1], at[:, 0]]).max() > 0.05

    canvas.show_film(replace(view, vignette=(0.0, 0.8, 0.0)))
    assert canvas.get_pixel_rgb(20.5 / 300, 30.5 / 200) == pytest.approx(tuple(film[30, 20]), abs=1e-6)


@pytest.mark.parametrize("geometry", [{}, {"rotation": 1, "flip_horizontal": True}, {"converge_v": 9.0, "crop_rect": None}])
def test_the_frame_of_a_film_is_the_turned_photo(geometry):
    """What is pinned or saved from the crop tool, against the CPU's own turn of the same pixels."""
    cfg = _cropped(fine_rotation=7.0, **geometry)
    film = _smooth(200, 300) if cfg.geometry.rotation % 2 == 0 else _smooth(300, 200)
    view = replace(film_view(cfg.geometry, (200, 300)), vignette=(1.5, 0.7, 0.0))

    turned = apply_fine_rotation(film, cfg.geometry.fine_rotation)
    turned = apply_keystone(turned, cfg.geometry.converge_v, cfg.geometry.converge_h)
    # The CPU turns in two steps: what the first takes off the frame does not come back in the second.
    inner = np.pad(np.ones((film.shape[0] - 12, film.shape[1] - 12, 3), np.float32), ((6, 6), (6, 6), (0, 0)))
    kept = apply_keystone(apply_fine_rotation(inner, cfg.geometry.fine_rotation) * inner, cfg.geometry.converge_v, cfg.geometry.converge_h)
    seen = np.minimum(view.turned(inner), kept) > 0.999
    assert seen.mean() > 0.6
    np.testing.assert_allclose(view.turned(film)[seen], turned[seen], atol=2e-2)
    np.testing.assert_allclose(replace(view, vignette=(0.0, 0.7, 0.0)).picture(film), view.turned(film))
    h, w = film.shape[:2]
    v, u = np.mgrid[0:h, 0:w]
    whole = view.vignetted(film.reshape(-1, 3), (u.ravel() + 0.5) / w, (v.ravel() + 0.5) / h).reshape(film.shape)
    np.testing.assert_array_equal(view.picture(film), view.turned(whole))
    np.testing.assert_array_equal(view.vignetted_part(film[30:70, 50:120], 50, 30, (w, h)), whole[30:70, 50:120])


def _count_blurs(monkeypatch) -> list:
    calls: list = []
    for name in ("contrast_mask_plane", "diffusion_grid", "_plane_on_film"):
        monkeypatch.setattr(gpu_engine, name, lambda *a, _f=getattr(gpu_engine, name), _n=name, **k: calls.append(_n) or _f(*a, **k))
    return calls


def _blurred(angle: float, **process) -> WorkspaceConfig:
    cfg = _cropped(crop_rect=(0.1, 0.1, 0.5, 0.6), fine_rotation=angle)
    return _sub(_sub(cfg, "exposure", contrast_mask_strength=1.0, diffusion=1.0), "process", **process)


def _render(proc, img, cfg, film=True, hold=False) -> np.ndarray:
    view = dict(crop_preview_full=True, rotation_view=True) if film else {}
    return proc.run_pipeline(img, cfg, "blurs", render_size_ref=300.0, hold_meter=hold, **view)[0].readback()[..., :3].copy()


@needs_gpu
@pytest.mark.parametrize("bounds", [{}, {"local_floors": (-2.0, -2.1, -2.2), "local_ceils": (-0.2, -0.3, -0.4)}], ids=["metered", "locked"])
def test_the_blurs_that_read_the_crop_turn_with_the_film_under_the_hand(processor, monkeypatch, bounds):
    img, calls = _waves(), _count_blurs(monkeypatch)
    _render(processor, img, _blurred(2.0, **bounds), film=False)
    assert sorted(calls) == ["contrast_mask_plane", "diffusion_grid"]
    first = _render(processor, img, _blurred(2.0, **bounds))
    for angle in (3.0, 20.0):
        held = _render(processor, img, _blurred(angle, **bounds), hold=True)
        np.testing.assert_array_equal(held, first, "the hand turns the film, not its colors")
    assert len(calls) == 4, "each built and placed once"

    settled = _render(processor, img, _blurred(20.0, **bounds))
    assert len(calls) == 8 and np.abs(settled - first).max() > 1e-3
    print_ = _render(processor, img, _blurred(20.0, **bounds), film=False)
    fresh = ImageProcessor()
    try:
        assert np.array_equal(settled, _render(fresh, img, _blurred(20.0, **bounds))), "nothing held is left in it"
        assert np.array_equal(print_, _render(fresh, img, _blurred(20.0, **bounds), film=False))
    finally:
        fresh.cleanup()


@needs_gpu
@pytest.mark.parametrize("hold", [True, False])
def test_only_the_hand_holds_a_blur(processor, monkeypatch, hold):
    """Also when the meter reads the same again, and nothing else tells the held blur from the settled one."""
    img = _waves()
    _render(processor, img, _blurred(2.0), film=False)
    calls = _count_blurs(monkeypatch)
    monkeypatch.setattr(gpu_engine, "_same_but_turned", lambda built, wanted: True)
    _render(processor, img, _blurred(20.0), hold=hold)
    built = sorted(name for name in calls if name != "_plane_on_film")
    assert built == ([] if hold else ["contrast_mask_plane", "diffusion_grid"])


@needs_gpu
def test_a_print_under_the_hand_builds_its_own_blurs(processor, monkeypatch):
    """A Tilt drag renders the print on each step, and a blur of another angle does not fit it."""
    img, bounds = _waves(), {"local_floors": (-2.0, -2.1, -2.2), "local_ceils": (-0.2, -0.3, -0.4)}
    _render(processor, img, _blurred(2.0, **bounds), film=False)
    calls = _count_blurs(monkeypatch)
    _render(processor, img, _sub(_blurred(2.0, **bounds), "geometry", converge_v=9.0), film=False, hold=True)
    assert sorted(calls) == ["contrast_mask_plane", "diffusion_grid"]


@needs_gpu
@pytest.mark.parametrize("change, both", [("quarter turn", True), ("lens", True), ("size", True), ("points", True), ("filter", False)])
def test_blurs_of_another_edit_are_not_held(processor, monkeypatch, change, both):
    """The filter comes after the blur of the light for Diffusion, so that one stays."""
    img, cfg = _waves(), _blurred(2.0, local_floors=(-2.0, -2.1, -2.2), local_ceils=(-0.2, -0.3, -0.4))
    cfg = _sub(cfg, "process", process_mode=ProcessMode.BW, source_color=True) if change == "filter" else cfg
    section, fields = {
        "quarter turn": ("geometry", {"rotation": 1}),
        "lens": ("geometry", {"distortion_k1": 0.05}),
        "size": ("geometry", {}),
        "points": ("process", {"local_floors": (-1.8, -2.1, -2.2)}),
        "filter": ("exposure", {"bw_filter": BwFilter.RED_25}),
    }[change]
    _render(processor, img, cfg)
    calls = _count_blurs(monkeypatch)
    pixels = img[::2, ::2].copy() if change == "size" else img
    _render(processor, pixels, _sub(_sub(cfg, section, **fields), "geometry", fine_rotation=6.0), hold=True)
    built = [name for name in calls if name != "_plane_on_film"]
    assert sorted(built) == ["contrast_mask_plane", "diffusion_grid"][: 2 if both else 1]


@needs_gpu
def test_the_crop_tool_places_a_plane_once_for_each_angle(processor, monkeypatch):
    placed = []
    place = gpu_engine._plane_on_film
    monkeypatch.setattr(gpu_engine, "_plane_on_film", lambda *a: placed.append(1) or place(*a))
    img = _smooth(200, 300) * 0.5 + 0.1
    start = _sub(_cropped(fine_rotation=3.0), "exposure", contrast_mask_strength=1.0, diffusion=1.0)

    def shown(cfg, film=True, proc=processor):
        view = dict(crop_preview_full=True, rotation_view=True) if film else {}
        return proc.run_pipeline(img, cfg, "planes", render_size_ref=300.0, **view)[0].readback()[..., :3].copy()

    for _ in range(3):
        shown(start, film=False)
    first = shown(start)
    assert len(placed) == 2
    shown(_sub(start, "exposure", density=1.3))
    assert len(placed) == 2
    turn = _sub(start, "geometry", fine_rotation=9.0)
    turned = shown(turn)
    assert len(placed) == 4

    fresh = ImageProcessor()
    try:
        assert np.array_equal(first, shown(start, proc=fresh)), "not the planes of the print before it"
        fresh.cleanup()
        fresh = ImageProcessor()
        assert np.array_equal(turned, shown(turn, proc=fresh)), "not the planes of the angle before it"
    finally:
        fresh.cleanup()


@needs_gpu
def test_the_print_after_a_film_view_is_the_same_print(processor):
    img = _smooth(200, 300) * 0.5 + 0.1
    cfg = _sub(_cropped(fine_rotation=2.0), "finish", vignette_stops=1.5)
    print_ = lambda: processor.run_pipeline(img, cfg, "film", render_size_ref=300.0)[0].readback().copy()  # noqa: E731
    first = print_()
    processor.run_pipeline(img, cfg, "film", render_size_ref=300.0, crop_preview_full=True, rotation_view=True)
    np.testing.assert_array_equal(print_(), first)


@needs_gpu
@pytest.mark.parametrize(
    "geometry, finish, paper",
    [
        ({}, {}, "Original"),
        ({"crop_rect": None}, {}, "Original"),
        ({"rotation": 1, "converge_v": 6.0}, {}, "Original"),
        ({}, {"border_size": 1.0, "border_color": "#3060a0", "border_bottom_weight": 1.5}, "Original"),
        ({"flip_horizontal": True}, {"border_size": 0.5, "border_color": "#a06030"}, "1:1"),
        ({}, {"border_size": 1.0, "border_color": "#3060a0", "vignette_stops": 1.5, "vignette_size": 0.8}, "Original"),
    ],
    ids=["crop", "no crop", "quarter", "border", "paper", "vignette"],
)
def test_the_film_laid_out_as_its_print_is_the_print(qapp, processor, geometry, finish, paper):
    img = _smooth(200, 300) * 0.5 + 0.1
    cfg = _sub(_sub(_cropped(fine_rotation=5.0, **geometry), "finish", **finish), "export", paper_aspect_ratio=paper)

    def render(**kw):
        return processor.run_pipeline(img, cfg, "film", render_size_ref=300.0, **kw)

    out, metrics = render()
    print_, content = out.readback()[..., :3].copy(), metrics["content_rect"]
    film = render(crop_preview_full=True, rotation_view=True)[0].readback()[..., :3].copy()
    view = replace(print_view(cfg, img.shape, 300.0), vignette=_vignette(cfg))
    shown = _draw(film, film=view)
    pinned = view.picture(film)
    assert shown.shape == pinned.shape == print_.shape

    left, top, w, h = content
    picture = np.zeros(print_.shape[:2], bool)
    picture[top : top + h, left : left + w] = True
    # Without a crop the turned film leaves the corners of the frame, where both repeat its edge.
    for seen in (shown, pinned):
        np.testing.assert_allclose(seen[~picture], print_[~picture], atol=1e-3)
        assert np.abs(seen - print_)[picture].mean() < 0.006
        assert np.percentile(np.abs(seen - print_)[picture], 99) < 0.05


@needs_gpu
@pytest.mark.parametrize(
    "before, after",
    [
        ({}, {"fine_rotation": 5.0}),
        ({"crop_rect": (0.03, 0.04, 0.96, 0.95)}, {"fine_rotation": 4.0, "crop_rect": (0.09, 0.1, 0.9, 0.89)}),
        ({"crop_rect": None}, {"fine_rotation": -4.0}),
        ({"fine_rotation": 2.0, "rotation": 1, "converge_v": 6.0}, {"fine_rotation": -3.0}),
        ({"flip_horizontal": True, "rotation": 3}, {"fine_rotation": 3.0, "converge_h": 5.0}),
    ],
    ids=["same crop", "smaller crop", "no crop", "quarter", "flip"],
)
def test_a_print_that_stands_in_for_the_next_one_has_its_picture_where_the_next_one_has_it(qapp, processor, before, after):
    img = _smooth(200, 300) * 0.5 + 0.1
    bounds = {"local_floors": (-2.0, -2.1, -2.2), "local_ceils": (-0.2, -0.3, -0.4)}
    old, new = (_sub(_cropped(**geometry), "process", **bounds) for geometry in (before, {**before, **after}))
    rendered, coming = _render(processor, img, old, film=False), _render(processor, img, new, film=False, hold=True)
    view = print_as(film_view(old.geometry, img.shape), print_view(new, img.shape, 300.0))
    shown = _draw(rendered, film=view)
    assert shown.shape == coming.shape

    h, w = coming.shape[:2]
    (x1, y1, x2, y2), (v, u) = view.crop, np.mgrid[0:h, 0:w]
    p = np.stack([x1 + (u + 0.5) / w * (x2 - x1), y1 + (v + 0.5) / h * (y2 - y1), np.ones((h, w))], -1) @ view.to_film.T
    at = p[..., :2] / p[..., 2:]
    has_pixels = np.minimum(at, 1.0 - at).min(-1) > 0.02
    assert has_pixels.mean() > 0.8
    off = np.abs(shown - coming)[has_pixels]
    assert off.mean() < 0.004 and np.percentile(off, 99) < 0.03


@pytest.mark.parametrize("quarter_turn", [False, True])
def test_the_zoom_of_a_print_that_stands_in_is_the_one_of_the_next_print(qapp, quarter_turn):
    old, new = _cropped(), _cropped(fine_rotation=5.0, crop_rect=(0.3, 0.3, 0.7, 0.6))
    canvas, scales = _canvas(qapp), []
    stands_in = print_as(film_view(old.geometry, (400, 600)), print_view(new, (400, 600), 600.0))
    with patch("negpy.desktop.view.canvas.widget.GPUTexture", SimpleNamespace):
        for texture, film in ((_texture(360, 200), stands_in), (_texture(600, 300), None)):
            canvas.state.last_metrics["base_positive"] = texture
            canvas.update_buffer(texture, "Adobe RGB", film=film)
            if quarter_turn:
                canvas.rotate_display(1)
            scales.append((canvas._fit_scale(), _uniforms(canvas)[_TEXEL_SCALE]))
    # The coming print has 600 pixels for 0.4 of the frame, and the one on screen 360 for 0.6.
    ratio = (600 / 0.4) / (360 / 0.6)
    assert scales[0] == pytest.approx([ratio * scale for scale in scales[1]], rel=0.01)


@pytest.mark.parametrize("moved", ["quarter turn", "flip", "border", "carrier", "no picture", "source loads again"])
def test_a_print_stands_in_only_where_its_pixels_can(moved):
    cfg = _cropped(crop_rect=(0.2, 0.2, 0.202, 0.202)) if moved == "no picture" else _cropped()
    win = _window(cfg, render_identity=("f", cfg))
    win.canvas.gpu_widget = SimpleNamespace(displayed_angle=lambda: 0.0)
    if moved != "no picture":
        assert MainWindow._print_now(win).paper is not None
    if moved == "quarter turn":
        win.controller.film_geometry = lambda: replace(cfg.geometry, rotation=1)
    if moved == "flip":
        win.controller.film_geometry = lambda: replace(cfg.geometry, flip_horizontal=True)
    if moved == "carrier":
        win.state.config = _sub(cfg, "finish", carrier_width=1.0)
    if moved == "border":
        win.canvas.gpu_widget.displayed_angle = lambda: None
    if moved == "source loads again":
        win.state.last_metrics.pop("render_identity")
    assert MainWindow._print_now(win) is None


def test_a_canvas_with_no_picture_has_nothing_to_keep_ready(qapp, monkeypatch):
    gpu, asked = _canvas(qapp).gpu_widget, []
    monkeypatch.setattr(gpu.canvas, "request_draw", lambda *_: asked.append(True))
    gpu.keep_ready()
    assert not asked
    monkeypatch.setattr(gpu, "current_texture_view", object())
    gpu.keep_ready()
    assert asked == [True]
