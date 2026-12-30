"""The canvas samples the render worker's texture, so the worker must not free it under a draw."""

import gc
import threading
import weakref
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PyQt6 import sip
from PyQt6.QtWidgets import QWidget

from negpy.desktop.session import AppState
from negpy.desktop.view.canvas.gpu_widget import GPUCanvasWidget
from negpy.desktop.view.canvas.widget import ImageCanvas
from negpy.domain.models import WorkspaceConfig
from negpy.infrastructure.gpu.device import GPUDevice
from negpy.infrastructure.gpu.resources import GPUTexture, RgbFrame


def _texture(kind: type[GPUTexture] = GPUTexture) -> GPUTexture:
    device = MagicMock()
    with patch("negpy.infrastructure.gpu.resources.GPUDevice.get", return_value=MagicMock(device=device)):
        return kind(4, 3)


def _drawable_widget() -> GPUCanvasWidget:
    widget = GPUCanvasWidget()
    widget.canvas = MagicMock()
    widget.device = MagicMock()
    widget.context = MagicMock()
    widget.context.get_current_texture.return_value = MagicMock(width=40, height=30)
    widget.render_pipeline = MagicMock()
    widget.bind_group_layout = MagicMock()
    return widget


@pytest.mark.parametrize("kind", [GPUTexture, RgbFrame])
def test_a_destroy_during_a_draw_waits_for_the_submit(qapp, kind):
    widget = _drawable_widget()
    texture = _texture(kind)
    hardware = texture.texture or texture.view
    widget.update_texture(texture)
    worker = threading.Thread(target=texture.destroy)
    freed_at_submit = []

    def bind(**_):
        worker.start()
        worker.join(timeout=0.2)

    widget.device.create_bind_group.side_effect = bind
    widget.device.queue.submit.side_effect = lambda _: freed_at_submit.append(hardware.destroy.called)

    widget._draw_frame()
    worker.join(timeout=30)

    assert freed_at_submit == [False]
    hardware.destroy.assert_called_once()


def test_a_draw_does_not_wait_for_a_readback(qapp):
    widget = _drawable_widget()
    texture = _texture()
    widget.update_texture(texture)

    with texture._lock:
        draw = threading.Thread(target=widget._draw_frame)
        draw.start()
        draw.join(timeout=30)
        assert not draw.is_alive()

    widget.device.queue.submit.assert_called_once()


def test_a_failed_draw_leaves_the_texture_free_to_destroy(qapp):
    widget = _drawable_widget()
    texture = _texture()
    widget.update_texture(texture)
    widget.device.queue.submit.side_effect = RuntimeError("device lost")

    widget._draw_frame()

    widget.device.queue.submit.assert_called_once()
    assert not texture.draw_lock.locked()


def test_a_swapped_copy_is_the_texture_the_draw_locks(qapp):
    widget = _drawable_widget()
    widget.update_texture(_texture())
    copy = _texture()
    held = []
    widget.device.queue.submit.side_effect = lambda _cmds: held.append(copy.draw_lock.locked())

    widget.swap_texture(copy)
    widget._draw_frame()

    assert widget.current_texture_view is copy.view
    assert held == [True]


def _canvas() -> ImageCanvas:
    state = AppState()
    with (
        patch("negpy.desktop.view.canvas.widget.GPUDevice.get", return_value=MagicMock(is_available=True)),
        patch("negpy.desktop.view.canvas.widget.GPUCanvasWidget.initialize_gpu"),
    ):
        canvas = ImageCanvas(state)
    state.gpu_enabled = True
    state.current_file_hash = "photo a"
    canvas.gpu_widget.canvas.request_draw = MagicMock()
    canvas.gpu_widget._draw_now = MagicMock()
    return canvas


def _host_frame(canvas: ImageCanvas) -> None:
    canvas.update_buffer(np.zeros((3, 4, 3), dtype=np.float32), "Adobe RGB")


def test_a_host_frame_releases_the_texture_and_keeps_the_bitmap(qapp):
    canvas = _canvas()
    canvas.update_buffer(_texture(), "Adobe RGB")
    canvas.gpu_widget.canvas.request_draw.reset_mock()

    _host_frame(canvas)

    assert canvas.gpu_widget._current_texture is None
    assert canvas.gpu_widget.current_texture_view is None
    # A draw without a texture would blank the bitmap that the next drag paints first.
    canvas.gpu_widget.canvas.request_draw.assert_not_called()


def test_a_canvas_shown_again_for_another_photo_draws_before_it_paints(qapp):
    canvas = _canvas()
    canvas.update_buffer(_texture(), "Adobe RGB")
    _host_frame(canvas)
    canvas.gpu_widget._draw_now.reset_mock()

    canvas.update_buffer(_texture(), "Adobe RGB")
    canvas.gpu_widget._draw_now.assert_not_called()

    _host_frame(canvas)
    canvas.state.current_file_hash = "photo b"
    texture = _texture()
    drawn = []
    canvas.gpu_widget._draw_now.side_effect = lambda: drawn.append(canvas.gpu_widget._current_texture)
    canvas.update_buffer(texture, "Adobe RGB")
    canvas.update_buffer(texture, "Adobe RGB")  # on screen already: the scheduled draw is enough

    assert drawn == [texture]


@pytest.mark.skipif(not GPUDevice.get().is_available, reason="GPU not available")
def test_a_tiled_preview_keeps_the_frame_on_screen():
    from negpy.services.rendering.gpu_engine import GPUEngine

    img = np.random.default_rng(0).uniform(0.2, 0.6, (120, 200, 3)).astype(np.float32)
    engine = GPUEngine()
    try:
        engine._init_resources()
        shown, metrics = engine.process_to_texture(img, WorkspaceConfig())
        before = shown.readback()

        engine._process_tiled(img, WorkspaceConfig(), scale_factor=1.0, memory_bounded=True)

        assert shown.texture is not None
        np.testing.assert_array_equal(shown.readback(), before)
        assert metrics["normalized_log"].texture is None
    finally:
        engine.destroy_all()


@pytest.mark.skipif(not GPUDevice.get().is_available, reason="GPU not available")
def test_a_tiled_preview_after_a_dropped_render_keeps_the_frame_on_screen():
    from negpy.services.rendering.gpu_engine import GPUEngine

    img = np.random.default_rng(0).uniform(0.2, 0.6, (120, 200, 3)).astype(np.float32)
    engine = GPUEngine()
    try:
        engine._init_resources()
        engine.evict_stale_textures(destroy=False)
        shown, _ = engine.process_to_texture(img, WorkspaceConfig())
        before = shown.readback()
        # Dropped by the controller, as a superseded edit is: the frame on screen is now two renders old.
        engine.evict_stale_textures(destroy=False)
        engine.process_to_texture(img[:100, :160], WorkspaceConfig())

        with patch.object(engine, "requires_tiling", return_value=True):
            engine.process(img, WorkspaceConfig(), memory_bounded=True)

        assert shown.texture is not None
        np.testing.assert_array_equal(shown.readback(), before)
    finally:
        engine.destroy_all()


@pytest.mark.skipif(not GPUDevice.get().is_available, reason="GPU not available")
@pytest.mark.parametrize("after", ["overwritten", "destroyed"])
def test_a_clone_keeps_the_picture_when_its_source_goes_at_once(after):
    rng = np.random.default_rng(0)
    old, new = rng.random((2, 700, 900, 4), dtype=np.float32)
    source = GPUTexture(900, 700)
    source.upload(old)
    clone = source.clone_gpu()
    if after == "overwritten":
        source.upload(new)
    else:
        source.destroy()
    try:
        np.testing.assert_array_equal(clone.readback(), old)
    finally:
        clone.destroy()
        source.destroy()


def test_a_packed_frame_is_not_destroyed_during_a_readback():
    frame = _texture(RgbFrame)
    buffer, device = frame.view, MagicMock()
    destroyed_while_mapped = []
    worker = threading.Thread(target=frame.destroy)

    def map_sync(**_):
        worker.start()
        worker.join(timeout=0.2)
        destroyed_while_mapped.append(buffer.destroy.called)

    staging = device.create_buffer.return_value
    staging.map_sync.side_effect = map_sync
    staging.read_mapped.return_value = np.ones((3, 4, 3), np.float32).tobytes()
    with patch("negpy.infrastructure.gpu.resources.GPUDevice.get", return_value=MagicMock(device=device)):
        assert frame.read_rgb().all()
    worker.join(timeout=30)

    assert destroyed_while_mapped == [False]
    buffer.destroy.assert_called_once()


@pytest.mark.skipif(not GPUDevice.get().is_available, reason="GPU not available")
def test_a_closed_canvas_is_freed_with_its_bitmaps(qapp):
    """Without waiting for the garbage collector, which may run on another thread."""
    gpu, host = GPUDevice.get(), QWidget()
    widget = GPUCanvasWidget(host)
    widget.initialize_gpu(gpu.device, gpu.adapter)
    left = weakref.ref(widget)
    gc.collect()
    gc.disable()
    try:
        widget.canvas.close()
        qapp.processEvents()
        sip.delete(host)
        del widget, host
        qapp.processEvents()
        assert left() is None
    finally:
        gc.enable()
