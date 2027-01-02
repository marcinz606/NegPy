"""The soft picture of an HQ drag has the place of the sharp one, so the photo stands still when that one lands."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import wgpu

from negpy.desktop.session import AppState
from negpy.desktop.view.canvas.picture_place import PicturePlace, sharp_place
from negpy.desktop.view.canvas.widget import ImageCanvas
from negpy.desktop.view.main_window import MainWindow
from negpy.domain.models import WorkspaceConfig
from negpy.features.geometry.logic import crop_roi
from negpy.infrastructure.gpu.device import GPUDevice
from negpy.infrastructure.gpu.resources import GPUTexture
from negpy.kernel.system.config import render_scale_factor
from negpy.services.rendering.gpu_engine import GPUEngine
from negpy.services.rendering.image_processor import ImageProcessor

needs_gpu = pytest.mark.skipif(not GPUDevice.get().is_available, reason="needs a GPU")

SOFT, SHARP = (1066, 1600, 3), (4094, 6144, 3)
CROP = (0.0713, 0.0537, 0.9331, 0.9127)


def _config(crop=CROP, rotation=0, offset=0, border=0.0, paper=None, carrier=0.0) -> WorkspaceConfig:
    c = WorkspaceConfig()
    return replace(
        c,
        geometry=replace(c.geometry, crop_rect=crop, rotation=rotation, autocrop_offset=offset),
        finish=replace(c.finish, border_size=border, carrier_width=carrier),
        export=c.export if paper is None else replace(c.export, paper_aspect_ratio=paper),
    )


CASES = {
    "crop": _config(),
    "quarter turn": _config(rotation=1),
    "crop margin": _config(offset=7),
    "border": _config(border=0.6),
    "border and paper": _config(border=0.4, paper="5:4"),
    "carrier": _config(carrier=0.15),
}
cases = pytest.mark.parametrize("config", CASES.values(), ids=CASES.keys())


def _render(config, shape):
    """(crop in the turned frame's 0..1 coordinates, size, photo rect) of a picture from a source of `shape`."""
    h, w = shape[:2] if config.geometry.rotation % 2 == 0 else (shape[1], shape[0])
    y1, y2, x1, x2 = crop_roi(config.geometry, (h, w), render_scale_factor((h, w)))
    pw, ph, cw, ch, left, top, _ = GPUEngine.layout_dims(config, x2 - x1, y2 - y1, max(shape[:2]))
    return (x1 / w, y1 / h, x2 / w, y2 / h), (pw, ph), (left, top, cw, ch)


def _place(config, soft=SOFT, sharp=SHARP) -> PicturePlace:
    place = sharp_place(config, (soft, max(soft)), (sharp, max(sharp)), _render(config, soft)[1:])
    assert place is not None
    return place


def _on(rect, crop, point) -> np.ndarray:
    """Where a point of the turned frame lies on a picture that shows `crop` at `rect`."""
    (x, y, w, h), (x1, y1, x2, y2) = rect, crop
    return np.array([x + (point[0] - x1) / (x2 - x1) * w, y + (point[1] - y1) / (y2 - y1) * h])


@cases
def test_every_point_of_the_photo_has_one_place(config):
    rng = np.random.default_rng(4)
    for _ in range(50):
        crop = (*rng.uniform(0.01, 0.2, 2), *rng.uniform(0.8, 0.99, 2))
        config = replace(config, geometry=replace(config.geometry, crop_rect=crop))
        place, k = _place(config), 1600 / 6144
        soft, (sharp, size, rect) = _render(config, SOFT)[0], _render(config, SHARP)
        assert place.size == pytest.approx(np.multiply(size, k))
        assert place.rect == pytest.approx(np.multiply(rect, k))
        for point in ((0.3, 0.3), (0.5, 0.7), (0.79, 0.25)):
            assert _on(place.crop, soft, point) == pytest.approx(_on(rect, sharp, point) * k, abs=1e-6)


def test_a_picture_laid_out_another_way_keeps_its_own_place():
    _, size, rect = _render(CASES["border"], SOFT)
    sources = (SOFT, 1600), (SHARP, 6144)
    assert sharp_place(CASES["border"], *sources, (size, rect)) is not None
    assert sharp_place(CASES["border"], *sources, ((size[0] + 1, size[1]), rect)) is None
    assert sharp_place(CASES["border"], *sources, (size, (0, 0, *size))) is None
    assert sharp_place(_config(crop=(0.5, 0.5, 0.501, 0.501)), *sources, ((10, 10), (0, 0, 10, 10))) is None


@needs_gpu
@cases
def test_the_engine_lays_pictures_out_as_the_place_expects(config):
    soft, sharp = (213, 320, 3), (818, 1229, 3)
    source = np.random.default_rng(1).random(soft, dtype=np.float32) * 0.3 + 0.1
    texture, metrics = ImageProcessor().run_pipeline(source, config, "h", render_size_ref=320.0, readback_metrics=False)
    shown = (texture.width, texture.height), tuple(metrics["content_rect"])
    assert sharp_place(config, (soft, 320.0), (sharp, 1229.0), shown) is not None


def _photo(shape, config) -> np.ndarray:
    """One smooth photo as a render of a source of `shape` lays it out, with a white border."""
    crop, (w, h), (left, top, cw, ch) = _render(config, shape)
    u = crop[0] + (np.arange(cw) + 0.5) / cw * (crop[2] - crop[0])
    v = (crop[1] + (np.arange(ch) + 0.5) / ch * (crop[3] - crop[1]))[:, None]
    out = np.ones((h, w, 4), np.float32)
    for i, waves in enumerate((9.0, 11.0, 14.0)):
        out[top : top + ch, left : left + cw, i] = 0.4 + 0.2 * np.sin(waves * 6.283 * u) * np.cos(waves * 6.283 * v)
    return out


def _inside(picture) -> tuple:
    ys, xs = np.nonzero(picture.max(axis=2) > 20)
    return xs.min(), ys.min(), xs.max(), ys.max()


def _canvas() -> ImageCanvas:
    with patch("negpy.desktop.view.canvas.widget.GPUDevice") as gpu:
        gpu.get.return_value.is_available = False
        return ImageCanvas(AppState())


@needs_gpu
@pytest.mark.parametrize("turn", [0, 1, 6])
@pytest.mark.parametrize("name", ["crop", "border"])
def test_the_soft_picture_is_drawn_where_the_sharp_one_lands(qapp, name, turn):
    config, soft, sharp = CASES[name], (213, 320, 3), (818, 1229, 3)
    device, side = GPUDevice.get().device, 768
    canvas = _canvas()
    gpu = canvas.gpu_widget
    screen = device.create_texture(
        size=(side, side, 1), format="rgba8unorm", usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC
    )
    context = SimpleNamespace(get_current_texture=lambda: screen, configure=lambda **_: None, get_preferred_format=lambda _: "rgba8unorm")
    gpu.canvas = SimpleNamespace(get_context=lambda _: context, request_draw=lambda *_: None)
    gpu.initialize_gpu(device, None)

    def draw(shape, place, hold=False) -> np.ndarray:
        pixels = _photo(shape, config)
        texture = GPUTexture(pixels.shape[1], pixels.shape[0])
        texture.upload(pixels)
        rect = _render(config, shape)[2]
        gpu.update_texture(texture, rect)
        gpu.place = place
        gpu.display_rotation, gpu.display_flip_h = turn % 4, turn >= 4
        gpu.compare_mode_code = 0
        if hold:  # the same photo as the other print, and nothing in the picture itself
            other = GPUTexture(pixels.shape[1], pixels.shape[0])
            other.upload(np.zeros_like(pixels))
            gpu.set_compare_state(texture, rect, rect, 0.5, 2, redraw=False)
            gpu.current_texture_view = other.view
        gpu._draw_frame()
        raw = device.queue.read_texture({"texture": screen}, {"bytes_per_row": side * 4, "rows_per_image": side}, (side, side, 1))
        return np.frombuffer(raw, np.uint8).reshape(side, side, 4)[..., :3].astype(int)

    try:
        want = draw(sharp, None)
        placed, own = (draw(soft, place) for place in (_place(config, soft, sharp), None))
        before = draw(soft, _place(config, soft, sharp), hold=True)
    finally:
        gpu.context = gpu.render_pipeline = None
        canvas.close()
    assert np.ptp(want) > 80
    assert np.array_equal(placed.max(axis=2) > 20, want.max(axis=2) > 20)  # the outline
    # The edge between photo and border is softer in the soft picture, so the last 2% may differ.
    assert np.percentile(np.abs(placed - want), 98) <= 2
    assert np.percentile(np.abs(own - want), 98) > 8
    left, top, right, bottom = _inside(want)
    photo = slice(top + 4, bottom - 4), slice(left + 4, right - 4)
    assert name == "border" or np.percentile(np.abs(before - want)[photo], 98) <= 2, "the other print of a comparison too"


def _shown_canvas(qapp, config, place, shape=SOFT) -> ImageCanvas:
    canvas = _canvas()
    canvas.state.gpu_enabled = True
    canvas.resize(900, 640)
    canvas.overlay.resize(900, 640)
    canvas.gpu_widget.canvas = MagicMock()
    canvas.gpu_widget._draw_now = MagicMock()
    _, (w, h), rect = _render(config, shape)
    texture = SimpleNamespace(width=w, height=h, view=MagicMock(), draw_lock=MagicMock(), destroy=lambda: None, pooled=True)
    with patch("negpy.desktop.view.canvas.widget.GPUTexture", SimpleNamespace):
        canvas.update_buffer(texture, "Adobe RGB", content_rect=rect, place=place)
    return canvas


@cases
def test_marks_stay_on_their_spot_of_the_photo(qapp, config):
    soft, sharp = _shown_canvas(qapp, config, _place(config)), _shown_canvas(qapp, config, None, SHARP)
    a, b = soft.overlay, sharp.overlay
    assert (a._view_rect.x(), a._view_rect.y(), a._view_rect.width()) == pytest.approx(
        (b._view_rect.x(), b._view_rect.y(), b._view_rect.width()), abs=1e-6
    )
    for point in ((0.3, 0.3), (0.5, 0.7), (0.79, 0.25)):
        spots = []
        for overlay, shape in ((a, SOFT), (b, SHARP)):
            r = overlay._content_view_rect()
            spots.append(_on((r.x(), r.y(), r.width(), r.height()), _render(config, shape)[0], point))
        assert spots[0] == pytest.approx(spots[1], abs=1e-6)


@pytest.mark.parametrize("move", [lambda c: c.rotate_display(1), lambda c: c.flip_display(True)])
def test_a_turn_or_flip_goes_back_to_the_pictures_own_layout(qapp, move):
    config = CASES["border"]
    canvas = _shown_canvas(qapp, config, _place(config))
    assert canvas.gpu_widget.place is canvas.overlay.place is not None
    canvas.preserve_gpu_edit = MagicMock()
    with patch("negpy.desktop.view.canvas.widget.GPUTexture", SimpleNamespace):
        move(canvas)
    assert canvas.gpu_widget.place is None and canvas.overlay.place is None


def test_only_the_soft_picture_of_an_hq_drag_gets_a_place():
    config = CASES["border"]
    _, (w, h), rect = _render(config, SOFT)
    metrics = {
        "base_positive": SimpleNamespace(width=w, height=h),
        "content_rect": rect,
        "interactive": True,
        "render_identity": ("h", config),
    }
    state = AppState(uploaded_files=[{"hash": "h"}])
    state.preview_raw, state.preview_proxy = np.empty(SHARP, np.uint8), np.empty(SOFT, np.uint8)
    win = MagicMock(state=state, _shown_rotation=lambda *_: (None, (0.5, 0.5)), _is_outdated=lambda: False)
    win.controller.preview_long_edge = lambda source: float(max(source.shape))
    whole = win.controller.sharp_viewer.whole_shape
    whole.return_value = None
    win.controller.display_transform_params.return_value = ("sRGB", None, None)
    win._sharp_place = lambda *a: MainWindow._sharp_place(win, *a)

    def place(**changes):
        state.last_metrics = {**metrics, **changes}
        MainWindow._on_image_updated(win)
        return win.canvas.update_buffer.call_args.kwargs["place"]

    assert place() == _place(config)
    assert place(interactive=False) is None
    assert place(render_identity=None) is None
    state.preview_proxy = None  # no soft copy
    assert place() is None

    # Every settled print is the soft one: the scan's own pixels go over it.
    state.preview_raw = np.empty(SOFT, np.uint8)
    whole.return_value = SHARP[:2]
    assert place(interactive=False) == _place(config)

    # A drag prints a smaller copy of the preview.
    state.preview_proxy = np.empty((533, 800, 3), np.uint8)
    size, rect = _render(config, (533, 800, 3))[1:]
    proxy = dict(base_positive=SimpleNamespace(width=size[0], height=size[1]), content_rect=rect)
    assert place(**proxy) == _place(config, (533, 800, 3))


@cases
def test_a_zoomed_drag_lays_the_film_out_where_the_print_is(config):
    place = _place(config)
    state = AppState(config=config)
    state.preview_raw = np.empty(SOFT, np.uint8)
    controller = MagicMock(print_awaited=False, hand_geometry=config.geometry)
    controller.sharp_viewer.whole_shape.return_value = SHARP[:2]
    win = SimpleNamespace(state=state, controller=controller, canvas=SimpleNamespace(film=None), _zoomed_in=lambda: True)
    win._print_layout, win._film_layout = (place.size, place.rect), None
    win._print_source = lambda: MainWindow._print_source(win)
    film = MainWindow._film_view(win, config.geometry)
    _w, _h, x, y, w, h = film.placement
    x1, y1, x2, y2 = film.crop
    # A border ends on whole pixels of its own, and the film has one scale for both edges.
    off = 0.3 if config.finish.border_size else 0.05
    assert (x + x1 * w, y + y1 * h, (x2 - x1) * w, (y2 - y1) * h) == pytest.approx(place.rect, abs=off)
    assert (x1, y1, x2 - x1, y2 - y1) == pytest.approx(place.frame_crop), "the crop of the print, not that of the preview"
    assert film.placement[:2] == pytest.approx(place.size)
