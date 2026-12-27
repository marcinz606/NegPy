"""The canvas draws a packed RGB frame exactly as it draws a texture with the same pixels."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import wgpu

from negpy.desktop.session import AppState
from negpy.desktop.view.canvas.widget import ImageCanvas
from negpy.infrastructure.gpu.device import GPUDevice
from negpy.infrastructure.gpu.resources import GPUTexture, RgbFrame

pytestmark = pytest.mark.skipif(not GPUDevice.get().is_available, reason="GPU not available")

SIDE = 96


def _pixels(seed, w, h):
    return np.random.default_rng(seed).random((h, w, 3), np.float32)


def _texture(pixels):
    texture = GPUTexture(pixels.shape[1], pixels.shape[0])
    texture.upload(pixels)
    return texture


def _packed(pixels):
    frame = RgbFrame(pixels.shape[1], pixels.shape[0])
    GPUDevice.get().device.queue.write_buffer(frame.view, 0, pixels)
    return frame


@pytest.fixture
def draw(qapp):
    device = GPUDevice.get().device
    with patch("negpy.desktop.view.canvas.widget.GPUDevice") as gpu:
        gpu.get.return_value.is_available = False
        canvas = ImageCanvas(AppState())
    widget = canvas.gpu_widget
    target = device.create_texture(
        size=(SIDE, SIDE, 1),
        format=wgpu.TextureFormat.rgba8unorm,  # not every adapter can draw into a float one
        usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC,
    )
    context = SimpleNamespace(get_current_texture=lambda: target, configure=lambda **_: None, get_preferred_format=lambda _: target.format)
    widget.canvas = SimpleNamespace(get_context=lambda _: context, request_draw=lambda *_: None)
    widget.initialize_gpu(device, None)

    def draw(edit, before, mode, zoom, turn, awaiting=False):
        canvas._compare_awaiting_edit = awaiting
        if edit is None:
            widget.drop_texture()
        else:
            widget.update_texture(edit, (3, 2, 30, 20))
        widget.set_compare_state(before, (1, 4, 24, 16), (3, 2, 30, 20), 0.4, mode, redraw=False)
        widget.set_transform(zoom, 0.03, -0.02)
        widget.display_rotation, widget.display_flip_h = turn % 4, turn >= 4
        widget._draw_frame()
        raw = device.queue.read_texture({"texture": target}, {"bytes_per_row": SIDE * 4, "rows_per_image": SIDE}, (SIDE, SIDE, 1))
        return np.frombuffer(raw, np.uint8).reshape(SIDE, SIDE, 4)

    yield draw
    widget.context = widget.render_pipeline = None
    canvas.close()


@pytest.mark.parametrize("zoom", [0.3, 1.0, 7.0])
@pytest.mark.parametrize(("mode", "turn"), [(0, 0), (0, 5), (1, 0), (1, 3), (2, 6)])
def test_a_packed_frame_draws_like_a_texture(draw, mode, turn, zoom):
    edit, before = _pixels(1, 37, 23), _pixels(2, 31, 27)
    want = draw(_texture(edit), _texture(before), mode, zoom, turn)
    assert np.ptp(want[:, :, 0]) > 80
    for make_edit, make_before in ((_packed, _packed), (_packed, _texture), (_texture, _packed)):
        np.testing.assert_array_equal(draw(make_edit(edit), make_before(before), mode, zoom, turn), want)


@pytest.mark.parametrize("edit", [None, _packed, _texture])
def test_a_held_packed_baseline_draws_like_a_texture_without_its_edit(draw, edit):
    """The baseline then takes the edit's place, geometry included."""
    before = _pixels(2, 31, 27)
    shown = edit and edit(_pixels(1, 37, 23))
    want = draw(shown, _texture(before), 2, 1.0, 1, awaiting=True)
    assert np.ptp(want[:, :, 0]) > 80
    np.testing.assert_array_equal(draw(shown, _packed(before), 2, 1.0, 1, awaiting=True), want)
