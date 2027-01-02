"""The sharp part of the photo in view: the pixels of the whole photo's print, laid over the soft one in its place."""

import gc
import json
import threading
import weakref
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import negpy_core
import numpy as np
import pytest
import tifffile
import wgpu
from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtGui import QShowEvent

from negpy.desktop.controller import AppController
from negpy.desktop.converters import ImageConverter
from negpy.desktop.session import AppState
from negpy.desktop.sharp_viewer import (
    _FIRST_REST_MS,
    _HELD_PIXELS,
    _PAIR_REST_MS,
    _SHRUNK_REST_MS,
    _SPARE,
    _ZOOM_REST_MS,
    SharpViewer,
    _Tiles,
)
from negpy.desktop.view.canvas.gpu_widget import _fits
from negpy.desktop.view.canvas.picture_place import _layout, sharp_place
from negpy.desktop.view.canvas.sharp_layer import SharpLayer, outside, snapped
from negpy.desktop.view.canvas.widget import ImageCanvas
from negpy.desktop.view.main_window import _NOTES_LONG_EDGE, MainWindow
from negpy.desktop.workers.render import PreviewLoadTask, load_preview_task
from negpy.desktop.workers import sharp_view as worker_module
from negpy.desktop.workers.sharp_view import SharpRequest, SharpViewWorker, VersionsRequest
from negpy.domain.interfaces import PipelineContext
from negpy.domain.models import WorkspaceConfig, flat_master_config
from negpy.features.altprocess.models import AltProcess
from negpy.features.exposure import models as exposure_models
from negpy.features.hdr.models import HdrConfig
from negpy.features.geometry.logic import warp_window
from negpy.features.geometry.processor import CropProcessor, GeometryProcessor
from negpy.features.local.logic import compute_local_maps
from negpy.features.local.models import LocalMask, MaskKey, MaskShape
from negpy.features.process.capture_color import lightbox_level, lightbox_view
from negpy.features.process.models import ProcessMode
from negpy.features.retouch.heal import apply_heal_strokes
from negpy.features.retouch.logic import refine_scratch, repairs_between, trace_scratch
from negpy.features.rgbscan.models import RgbScanConfig
from negpy.features.stitch.models import StitchConfig
from negpy.infrastructure.gpu.device import GPUDevice
from negpy.kernel.image.logic import apply_geometry_orientation
from negpy.infrastructure.gpu.resources import GPUTexture, UploadedPicture
from negpy.kernel.system.config import APP_CONFIG
from negpy.services.rendering import sharp_view as sharp_view_module
from negpy.services.rendering.preview_manager import PreviewManager, _preview_dims
from negpy.services.rendering.sharp_view import PhotoPrint, SharpPart, SharpView, Source, _PART_PIXELS, print_times, split
from negpy.services.view.coordinate_mapping import CoordinateMapping

needs_gpu = pytest.mark.skipif(not GPUDevice.get().is_available, reason="GPU not available")
H, W = 800, 1200
CROP = (0.2, 0.15, 0.85, 0.8)
DODGE = LocalMask(vertices=((0.35, 0.3), (0.6, 0.28), (0.62, 0.55), (0.4, 0.5)), stops=1.0, feather=0.02)


@pytest.fixture(scope="module")
def photo() -> np.ndarray:
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    waves = 0.5 + 0.2 * np.sin(x / 37.0) * np.cos(y / 29.0) + 0.2 * np.sin((x + 2 * y) / 90.0)
    light = 0.06 + 0.3 * waves + 0.01 * np.random.default_rng(1).random((H, W), dtype=np.float32)
    return np.stack([light, 0.6 * light, 0.35 * light + 0.01 * waves], axis=2).astype(np.float32)


@pytest.fixture
def sharp():
    view = SharpView()
    yield view
    view.destroy()


def _config(mode=ProcessMode.C41, **parts) -> WorkspaceConfig:
    config = WorkspaceConfig()
    config = replace(config, process=replace(config.process, process_mode=mode))
    for name, fields in parts.items():
        config = replace(config, **{name: replace(getattr(config, name), **fields)})
    return config


def _shown(photo, config) -> PhotoPrint:
    return PhotoPrint("p", config, Source(photo), float(max(photo.shape[:2])))


def _whole(sharp, photo, config) -> np.ndarray:
    result, _ = sharp._processor.run_pipeline(photo, config, "whole", float(max(photo.shape[:2])), readback_metrics=False)
    return result.readback()[..., :3].copy()


@needs_gpu
@pytest.mark.parametrize(
    "config",
    [
        _config(),
        _config(geometry=dict(crop_rect=CROP)),
        _config(geometry=dict(crop_rect=CROP, rotation=1, flip_horizontal=True)),
        _config(geometry=dict(crop_rect=CROP, fine_rotation=2.0, converge_v=0.1)),
        _config(lab=dict(clahe_strength=0.5, sharpen=0.8, sharpen_radius=1.5, chroma_denoise=0.6)),
        _config(lab=dict(glow_amount=0.4, halation_strength=0.4)),
        _config(exposure=dict(contrast_mask_strength=0.8, diffusion=0.8)),
        _config(finish=dict(vignette_stops=1.2), local=dict(masks=(DODGE,))),
        _config(ProcessMode.BW, altproc=dict(alt_process=AltProcess.SABATTIER)),
        _config(ProcessMode.E6),
    ],
    ids=["plain", "crop", "turned", "warped", "lab", "glow", "planes", "vignette+mask", "sabattier", "slide"],
)
def test_the_part_has_the_pixels_of_the_whole_print(sharp, photo, config) -> None:
    whole = _whole(sharp, photo, config)
    for view in ((0.3, 0.3, 0.6, 0.55), (0.0, 0.0, 0.4, 0.4), (0.7, 0.6, 1.0, 1.0)):
        part = sharp.draw(_shown(photo, config), Source(photo), view, 1.0, lambda: False)
        (x, y, w, h), (cx, cy, cw, ch) = part.rect, part.crop
        assert (ch, cw) == whole.shape[:2]
        assert cx <= x and x + w <= cx + cw and cy <= y and y + h <= cy + ch
        pixels = part.texture.readback()[..., :3]
        assert pixels.shape[:2] == (h, w)
        off = np.abs(pixels - whole[y - cy : y - cy + h, x - cx : x - cx + w])
        assert off.max() < 3 / 255 and off.mean() < 0.1 / 255


CAMERA = [[0.8, -0.2, -0.1], [-0.4, 1.2, 0.2], [-0.05, 0.2, 0.6]]
FADED = dict(process_mode=ProcessMode.E6, fade_ratio_r=0.8, fade_ratio_b=0.7, fade_crossover=1.0, fade_white_anchor=True)
BY_CPU = {
    "plain": _config(),
    "turned crop": _config(geometry=dict(crop_rect=CROP, rotation=1, flip_horizontal=True)),
    "warped": _config(geometry=dict(crop_rect=CROP, fine_rotation=2.0, converge_v=0.1)),
    "stored readings": _config(process=dict(local_floors=(-1.4, -1.6, -1.9), local_ceils=(-0.3, -0.5, -0.8))),
    "black and white": _config(ProcessMode.BW),
    "faded slide": _config(process=FADED),
    "hue": _config(process=dict(hue_trim=9.0), exposure=dict(wb_cyan=0.2)),
    "paper and repairs": _config(finish=dict(border_size=1.0), retouch=dict(manual_heal_strokes=[([[0.4, 0.4]], 20.0, 0.0, 0.0)])),
}
VIEWS = ((0.3, 0.3, 0.6, 0.55), (0.0, 0.0, 0.4, 0.4), (0.7, 0.6, 1.0, 1.0))
by_cpu = pytest.mark.parametrize("config", BY_CPU.values(), ids=BY_CPU.keys())


def _negative(photo, config, camera_to_working) -> tuple:
    """The Negative view of all of a photo, and the level of its light."""
    context = PipelineContext(photo.shape[:2], 1.0)
    turned = GeometryProcessor(config.geometry, sharp=True).process(photo, context)
    level = lightbox_level(turned, camera_to_working)
    return lightbox_view(CropProcessor(config.geometry).process(turned, context), camera_to_working, level), level


@needs_gpu
@by_cpu
@pytest.mark.parametrize("camera", (None, CAMERA), ids=("scanner", "camera"))
def test_a_part_of_the_flat_scan_is_cut_from_the_whole_one(sharp, photo, config, camera) -> None:
    flat, gains = flat_master_config(config), None if camera is None else [2.0, 1.0, 1.5]
    whole, _ = sharp._processor.run_pipeline(photo, flat, "whole", float(W), cam_xyz=camera, camera_wb=gains)
    for view in VIEWS:
        part = sharp.draw(PhotoPrint("p", flat, Source(photo), float(W), camera, gains), Source(photo), view, 1.0, lambda: False)
        (x, y, w, h), (cx, cy, cw, ch) = part.rect, part.crop
        assert (ch, cw) == whole.shape[:2] and w * h > 1e4
        assert np.array_equal(part.texture.readback()[..., :3], whole[y - cy : y - cy + h, x - cx : x - cx + w])


@needs_gpu
@by_cpu
def test_a_part_of_the_negative_is_cut_from_the_whole_one(sharp, photo, config) -> None:
    matrix = np.array(CAMERA, dtype=np.float32)
    whole, level = _negative(photo, config, matrix)
    shown = PhotoPrint("p", config, Source(photo), float(W), negative=(matrix, level))
    for view in VIEWS:
        part = sharp.draw(shown, Source(photo), view, 1.0, lambda: False)
        (x, y, w, h), (cx, cy, cw, ch) = part.rect, part.crop
        assert (ch, cw) == whole.shape[:2] and w * h > 1e4
        assert np.array_equal(part.texture.readback()[..., :3], whole[y - cy : y - cy + h, x - cx : x - cx + w])


@needs_gpu
def test_a_part_of_a_cpu_view_has_the_tones_of_its_small_picture(sharp, photo) -> None:
    """They are read from that one, so nothing changes as the part lands."""
    small = negpy_core.resize_area(photo, (W // 4, H // 4))
    flat = flat_master_config(_config())
    soft, _ = sharp._processor.run_pipeline(small, flat, "small", W / 4)
    part = sharp.draw(PhotoPrint("p", flat, Source(small), W / 4), Source(photo), (0.0, 0.0, 1.0, 1.0), 0.25, lambda: False)
    assert np.abs(part.texture.readback()[..., :3] - soft).max() < 2 / 255
    assert sharp.draw_whole(PhotoPrint("p", flat, Source(small), W / 4), Source(photo), 4000).shape == photo.shape, "for saved notes"


@needs_gpu
def test_the_repairs_of_the_print_stay_under_a_cpu_view(sharp, photo) -> None:
    """The next look at the print would wait for them. Nothing stays of the view after it."""
    healed = _config(retouch=dict(manual_heal_strokes=[([[0.4, 0.4]], 20.0, 0.0, 0.0)]))
    view = (0.3, 0.3, 0.6, 0.6)
    sharp.draw(_shown(photo, healed), Source(photo), view, 1.0, lambda: False)
    printed, view_of = sharp._sides[0], lambda: sharp._sides[2]
    repaired = printed.repaired[1]
    for shown in (_shown(photo, flat_master_config(healed)), replace(_shown(photo, healed), negative=(None, 0.9))):
        sharp.keep(before=False, by_cpu=True)
        sharp.draw(shown, Source(photo), view, 0.7, lambda: False)
        assert sharp._sides[0] is printed and printed.repaired[1] is repaired and view_of().frames
    flat = flat_master_config(healed)
    whole, _ = sharp._processor.run_pipeline(photo, flat, "whole", float(W))
    part = sharp.draw(_shown(photo, flat), Source(photo), view, 1.0, lambda: False)
    x, y, w, h = part.rect
    assert not np.array_equal(repaired[y : y + h, x : x + w], photo[y : y + h, x : x + w])
    assert np.array_equal(part.texture.readback()[..., :3], whole[y : y + h, x : x + w]), "Flat Scan has no repairs"
    sharp.keep(before=False, by_cpu=False)
    assert sharp._sides[0] is printed and view_of().repaired is None and not view_of().frames


@needs_gpu
def test_a_part_below_the_scans_size_is_printed_at_the_size_of_the_screen(sharp, photo) -> None:
    part = sharp.draw(_shown(photo, _config(geometry=dict(rotation=1))), Source(photo), (0.0, 0.0, 1.0, 1.0), 0.4, lambda: False)
    assert part.frame == (320, 480)
    assert part.rect == (0, 0, 320, 480)


def test_a_small_view_is_printed_no_smaller_than_the_preview() -> None:
    scan = (9568, 6376)
    assert [print_times(size, scan, 1600) for size in ((4784, 3188), (1600, 1066), (1599, 1066), (800, 533), (250, 167))] == [1, 1, 2, 2, 7]
    assert print_times((1000, 667), (1800, 1200), 1600) == 1, "the scan has no more"
    assert print_times((1000, 667), (2100, 1333), 1600) == 1, "in any direction"


@needs_gpu
@pytest.mark.parametrize("by_cpu", (False, True))
@pytest.mark.parametrize("turned", (dict(), dict(rotation=1, crop_rect=CROP), dict(fine_rotation=2.0)), ids=("plain", "turned", "tilted"))
def test_a_small_view_is_the_average_of_a_larger_print(sharp, photo, turned, by_cpu) -> None:
    """So it has the tones of the preview's print, whose light is averaged less."""
    config = _config(geometry=turned, lab=dict(sharpen=0.8, sharpen_radius=1.5), local=dict(masks=(DODGE,)))
    config = flat_master_config(config) if by_cpu else config
    small = replace(_shown(photo, config), preview=Source(negpy_core.resize_area(photo, (W // 2, H // 2))), size_ref=W / 2)
    view = (0.3, 0.3, 0.7, 0.7)
    part = sharp.draw(small, Source(photo), view, 0.25, lambda: False)
    # The print it is made of. Its sharpening reaches as far on the photo as that of the preview.
    twice = sharp.draw(small, Source(photo), (0.0, 0.0, 1.0, 1.0), 0.5, lambda: False)
    assert [2 * edge for edge in part.frame] == list(twice.frame) and part.scale == pytest.approx(0.25)
    (x, y, w, h), (left, top, _w, _h) = part.rect, twice.rect
    large = twice.texture.readback()[..., :3][2 * y - top : 2 * (y + h) - top, 2 * x - left : 2 * (x + w) - left]
    off = np.abs(part.texture.readback()[..., :3] - large.reshape(h, 2, w, 2, 3).mean(axis=(1, 3)))
    assert off.max() < 3 / 255 and off.mean() < 0.1 / 255


@needs_gpu
def test_the_part_on_screen_is_not_written_into(sharp, photo) -> None:
    parts = [sharp.draw(_shown(photo, _config()), Source(photo), (x, 0.2, x + 0.3, 0.6), 1.0, lambda: False) for x in (0.1, 0.3, 0.5)]
    assert parts[0].texture is not parts[1].texture and parts[1].texture is not parts[2].texture


@needs_gpu
def test_parts_side_by_side_overlap_and_have_one_size(sharp, photo) -> None:
    """Each lands on whole pixels of the screen by itself, and no gap may open between them."""
    boxes = [(0.1 + i * 0.217, 0.2, 0.1 + (i + 1) * 0.217, 0.6) for i in range(3)]
    parts = [sharp.draw(_shown(photo, _config()), Source(photo), box, 1.0, lambda: False) for box in boxes]
    assert len({part.rect[2:] for part in parts}) == 1
    for a, b in zip(parts, parts[1:]):
        assert a.rect[0] + a.rect[2] - a.cut[2] > b.rect[0] + b.cut[0]
    assert parts[1].cut == (2, 2, 2, 2)
    whole = sharp.draw(_shown(photo, _config()), Source(photo), (0.0, 0.0, 1.0, 1.0), 1.0, lambda: False)
    assert whole.cut == (0, 0, 0, 0), "nothing lies past the edge of the photo"


@needs_gpu
def test_an_outdated_request_stops(sharp, photo) -> None:
    assert sharp.draw(_shown(photo, _config()), Source(photo), (0.0, 0.0, 1.0, 1.0), 1.0, lambda: True) is None


def test_the_whole_scan_escapes_the_texture_cap() -> None:
    with patch("negpy.services.rendering.preview_manager.effective_max_texture_size", return_value=6144):
        assert _preview_dims(6376, 9568, True)[1] == 6144
        assert _preview_dims(6376, 9568, True, whole=True) == (None, None)


def test_a_part_of_the_screens_size_goes_on_whole_pixels() -> None:
    middle = (410.0, 296.0)
    assert snapped((10.4, -3.6, 800.3, 600.2), (800, 600), middle) == ((11.0, -4.0, 800.0, 600.0), True)
    assert snapped((10.4, -3.6, 1600.0, 1200.0), (800, 600), middle) == ((10.4, -3.6, 1600.0, 1200.0), False)


def test_parts_side_by_side_stay_so_on_whole_pixels() -> None:
    """Half a pixel rounds up for one and down for the next."""
    for corner in (10.5, 11.5, 10.499999, 0.2):
        first = (corner, corner, 800.0, 600.0)
        placed = first, snapped(first, (800, 600), (0.0, 0.0))[0]
        for columns in (797, 798, 1595, -797):
            (x, y, _w, _h), exact = snapped((corner + columns, corner - columns, 800.0, 600.0), (800, 600), (0.0, 0.0), placed)
            assert exact and (x - placed[1][0], y - placed[1][1]) == (columns, -columns)


def test_a_part_of_another_print_does_not_shift_these() -> None:
    """The print of the whole photo at half size lies below, and at a zoom of 49.97% it has pixels of the screen's size too."""
    middle, below = (1720.0, 1100.0), (-3465.6, -735.1, 1503.1, 1503.1)
    beside = below, snapped(below, (1504, 1504), middle)[0]
    rect = (1500.4, 900.4, 1285.05, 1658.07)
    assert snapped(rect, (1285, 1658), middle, beside) == snapped(rect, (1285, 1658), middle)


def test_a_part_far_outside_the_view_shifts_none_in_it() -> None:
    """At 100% the canvas can lay out 1001 pixels for 1000, and that adds up from part to part."""
    k, middle = 1.0008, (1720.0, 1100.0)
    first = (-9000.0, -6000.0, 800 * k, 600 * k)
    placed = first, snapped(first, (800, 600), middle)[0]
    for column, row in ((12, 10), (13, 11), (14, 12)):
        rect = (first[0] + column * 800 * k, first[1] + row * 600 * k, 800 * k, 600 * k)
        (x, y, w, h), exact = snapped(rect, (800, 600), middle, placed)
        assert (x - placed[1][0], y - placed[1][1]) == (column * 800, row * 600), "side by side"
        assert exact and abs(x + w / 2 - rect[0] - rect[2] / 2) < 2 and abs(y + h / 2 - rect[1] - rect[3] / 2) < 2


@pytest.fixture
def canvas(qapp):
    with patch("negpy.desktop.view.canvas.widget.GPUDevice") as gpu:
        gpu.get.return_value.is_available = False
        canvas = ImageCanvas(AppState())
    canvas.gpu_widget.canvas = SimpleNamespace(get_physical_size=lambda: (1000, 700), request_draw=lambda *_: None)
    canvas.gpu_widget.fit_margin = 0.0
    canvas.gpu_widget.current_texture_view = object()
    config = _config(geometry=dict(crop_rect=CROP))
    _crop, *shown = _layout(config, (1066, 1600, 3), 1600.0)
    canvas.gpu_widget.image_size = shown[0]
    canvas.gpu_widget.place = sharp_place(config, ((1066, 1600, 3), 1600.0), ((6376, 9568), 9568.0), tuple(shown))
    assert canvas.gpu_widget.place is not None
    return canvas


def test_the_part_in_view_and_its_place_undo_each_other(canvas) -> None:
    canvas.gpu_widget.zoom, canvas.gpu_widget.pan_x, canvas.gpu_widget.pan_y = 6.0, 0.13, -0.21
    (left, top, right, bottom), scale = canvas.part_in_view((9568, 6376))
    assert (right - left) * 9568 * scale == pytest.approx(1000) and (bottom - top) * 6376 * scale == pytest.approx(700)

    fw, fh = 9568 * 4, 6376 * 4  # a large frame, so that whole pixels hide nothing
    rect = tuple(round(v) for v in (left * fw, top * fh, (right - left) * fw, (bottom - top) * fh))
    canvas.show_sharp([(SharpPart(SimpleNamespace(width=1, height=1), (fw, fh), rect, (0, 0, fw, fh), 1.0), None)], ("photo", "edit"))
    x, y, w, h = canvas.gpu_widget.picture_on_canvas(1000, 700)
    ((_texture, (ax, ay, aw, ah), _cut, scan),) = canvas.gpu_widget._sharp[0]
    assert (x + ax * w, y + ay * h, aw * w, ah * h) == pytest.approx((0, 0, 1000, 700), abs=0.5)
    assert scan, "printed with a pixel for each of the scan"


def test_the_view_ends_at_the_crop(canvas) -> None:
    (left, top, right, bottom), _scale = canvas.part_in_view((9568, 6376))
    assert (left, top, right, bottom) == pytest.approx(CROP, abs=1e-3)


def test_only_the_same_edit_keeps_its_sharp_part(canvas) -> None:
    part = SharpPart(object(), (100, 100), (10, 10, 20, 20), (0, 0, 100, 100), 1.0)
    canvas.show_sharp([(part, part)] * 2, ("photo", "edit"))
    canvas.drop_sharp(unless=("photo", "edit"))
    assert [len(side) for side in canvas.gpu_widget._sharp] == [2, 2]
    canvas.drop_sharp(unless=("photo", "another"))
    assert [len(side) for side in canvas.gpu_widget._sharp] == [0, 2], "the other print of a comparison is the same one still"


def test_a_repair_opens_only_its_own_place(canvas) -> None:
    """The sharp parts around it stay, or every click on a speck would blur the view."""
    part = SharpPart(object(), (100, 100), (10, 10, 20, 20), (0, 0, 100, 100), 1.0)
    canvas.show_sharp([(part, part)], ("photo", "edit"))
    gpu, (_x, _y, rw, _rh) = canvas.gpu_widget, canvas.gpu_widget.place.rect
    canvas.drop_sharp(unless=("photo", "healed"), repaired=[(0.0, 0.0, 0.5, 0.5)])
    canvas.drop_sharp(unless=("photo", "healed twice"), repaired=[(0.5, 0.5, 0.6, 0.6)])
    assert [len(side) for side in gpu._sharp] == [1, 1] and len(gpu._sharp_open) == 2
    left, top, right, bottom = gpu._sharp_open[0]
    assert (right - left) * gpu.place.size[0] == pytest.approx(0.5 * rw) and bottom > top
    assert canvas.sharp_key() == ("photo", "healed twice")

    canvas.show_sharp([(part, part)], ("photo", "healed twice"))
    assert gpu._sharp_open == [], "the new parts have the repair"
    canvas.drop_sharp(unless=("photo", "healed"), repaired=[(0.0, 0.0, 0.5, 0.5)])
    canvas.drop_sharp(unless=("photo", "another look"))
    assert gpu._sharp == ((), gpu._sharp[1]) and gpu._sharp_open == []


def test_a_repair_taken_back_shows_the_sharp_parts_again(canvas) -> None:
    """No part with the repair was ready yet, so those on the canvas are of this print."""
    part = SharpPart(object(), (100, 100), (10, 10, 20, 20), (0, 0, 100, 100), 1.0)
    canvas.show_sharp([(part, None)], ("photo", "edit"))
    canvas.drop_sharp(unless=("photo", "healed"), repaired=[(0.0, 0.0, 0.5, 0.5)])
    canvas.drop_sharp(unless=("photo", "edit"), repaired=[(0.0, 0.0, 0.5, 0.5)])
    assert canvas.gpu_widget._sharp_open == [] and canvas.sharp_key() == ("photo", "edit")
    canvas.drop_sharp(unless=("photo", "healed"), repaired=[(0.0, 0.0, 0.5, 0.5)])
    assert len(canvas.gpu_widget._sharp_open) == 1, "and once more"


def test_each_side_of_a_comparison_needs_its_sharp_parts(canvas) -> None:
    part, gpu = SharpPart(object(), (100, 100), (10, 10, 20, 20), (0, 0, 100, 100), 1.0), canvas.gpu_widget
    canvas.show_sharp([(part, None)], ("photo", "edit"))
    assert canvas.has_sharp(True, False) and not canvas.has_sharp(True, True) and not canvas.has_sharp(False, True)
    gpu.before_texture_view = object()
    canvas.show_sharp([(part, part)], ("photo", "edit"))
    assert canvas.has_sharp(True, True)
    canvas.drop_sharp(unless=("photo", "another"))
    assert canvas.has_sharp(False, True) and not canvas.has_sharp(True, True)
    canvas.show_sharp([(part, part)], ("photo", "edit"))
    gpu.before_texture_view = object()
    assert canvas.has_sharp(True, False) and not canvas.has_sharp(True, True), "the other print was made again"
    gpu.place = replace(gpu.place, size=(gpu.place.size[0] + 1, gpu.place.size[1]))
    assert not canvas.has_sharp(True, False), "the picture lies elsewhere now"


def test_the_canvas_tells_when_it_is_shown_again(canvas) -> None:
    moved: list = []
    canvas.view_moved.connect(lambda: moved.append(True))
    canvas.showEvent(QShowEvent())
    assert moved == [True]


def test_what_hears_of_a_zoom_finds_the_view_already_planned(canvas) -> None:
    """The hint of Grain Reduction asks whether the preview has enough pixels for this zoom."""
    heard: list = []
    canvas.view_moved.connect(lambda: heard.append("view"))
    canvas.zoom_changed.connect(lambda _zoom: heard.append("zoom"))
    canvas._sync_transform()
    assert heard == ["view", "zoom"]


def test_a_screen_of_another_density_is_a_new_view(canvas, qapp) -> None:
    moved: list = []
    canvas.view_moved.connect(lambda: moved.append(True))
    canvas.event(QEvent(QEvent.Type.DevicePixelRatioChange))
    assert moved == [], "the canvas inside has its old size still"
    qapp.processEvents()
    assert moved == [True]


def test_the_canvas_draws_no_less_often_than_the_screen(canvas) -> None:
    asked = []
    canvas.gpu_widget.canvas.set_update_mode = lambda _mode, max_fps: asked.append(max_fps)
    canvas.gpu_widget.follow_screen(50.0)
    canvas.gpu_widget.follow_screen(75.0)
    assert asked == [60.0, 75.0]


def test_the_rest_of_an_area_around_its_gaps() -> None:
    assert outside([], (0, 0, 9, 7)) == [(0, 0, 9, 7)]
    assert outside([(-5, -5, 20, 20)], (0, 0, 9, 7)) == []
    for gaps in ([(2, 1, 5, 4)], [(-3, 2, 4, 5), (3, 4, 20, 6)], [(1, 1, 3, 3), (1, 1, 3, 3), (8, -2, 9, 30)], [(20, 0, 30, 7)]):
        drawn, wanted = np.zeros((7, 9), dtype=int), np.ones((7, 9), dtype=int)
        for left, top, right, bottom in outside(gaps, (0, 0, 9, 7)):
            drawn[top:bottom, left:right] += 1
        for left, top, right, bottom in gaps:
            wanted[max(top, 0) : max(bottom, 0), max(left, 0) : max(right, 0)] = 0
        assert np.array_equal(drawn, wanted), "each pixel once"


@needs_gpu
def test_far_enlarged_the_pixels_of_the_scan_are_squares() -> None:
    """The small print below it is no scan, and stays smooth."""
    device = GPUDevice.get().device
    checks = GPUTexture(4, 4)
    pixels = np.zeros((4, 4, 4), dtype=np.float32)
    pixels[..., :3] = (np.indices((4, 4)).sum(axis=0) % 2)[..., None]
    checks.upload(pixels)
    blue, green, red = np.indices((2, 2, 2), dtype=np.uint8) * 255
    straight = np.stack([red, green, blue, np.full_like(red, 255)], axis=-1)
    usage = wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST
    lut = device.create_texture(size=(2, 2, 2), dimension="3d", format="rgba8unorm", usage=usage)
    device.queue.write_texture({"texture": lut}, straight.tobytes(), {"bytes_per_row": 8, "rows_per_image": 2}, (2, 2, 2))
    sampler = device.create_sampler(mag_filter="linear", min_filter="linear")
    layer = SharpLayer(device, "rgba8unorm")

    def middle_tones(zoom, scan) -> float:
        size = 4 * zoom
        usage = wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC
        out = device.create_texture(size=(size, size, 1), format="rgba8unorm", usage=usage)
        layer.prepare(
            ([(checks, (0.0, 0.0, size, size), (0, 0, 0, 0), scan)], ()), 0, (size, size), (lut.create_view(dimension="3d"), sampler, 2)
        )
        encoder = device.create_command_encoder()
        target = {"view": out.create_view(), "load_op": "clear", "store_op": "store", "clear_value": (0, 0, 0, 1)}
        render_pass = encoder.begin_render_pass(color_attachments=[target])
        layer.draw(render_pass)
        render_pass.end()
        device.queue.submit([encoder.finish()])
        data = device.queue.read_texture({"texture": out}, {"bytes_per_row": size * 4, "rows_per_image": size}, (size, size, 1))
        tones = np.frombuffer(data, np.uint8).reshape(size, size, 4)[..., 0]
        return float(((tones > 40) & (tones < 215)).mean())

    assert middle_tones(16, True) == 0.0
    assert middle_tones(16, False) > 0.2 and middle_tones(2, True) > 0.2


@pytest.fixture
def drawn(canvas):
    """What the canvas hands to the layer that draws the sharp parts, over a picture of its full width."""
    gpu, calls = canvas.gpu_widget, []
    gpu._sharp_layer = SimpleNamespace(prepare=lambda parts, divider, *_rest: calls.append((parts, divider)))
    gpu.before_texture_view, gpu.compare_split, gpu.image_size = object(), 0.3, (500, 350)
    texture = SimpleNamespace(width=1, height=1)
    part = SharpPart(texture, (100, 100), (20, 15, 65, 65), (20, 15, 65, 65), 1.0)

    def draw(mode, edit=True, before=True):
        gpu.compare_mode_code = mode
        canvas.show_sharp([(part if edit else None, part if before else None)], ("photo", "edit"))
        calls.clear()
        return ([bool(side) for side in calls[0][0]], calls[0][1]) if gpu._prepare_sharp(1000, 700) else None

    return SimpleNamespace(draw=draw, gpu=gpu, texture=texture)


def test_each_side_of_a_comparison_is_sharp_up_to_the_divider(drawn) -> None:
    x, _y, w, _h = drawn.gpu.picture_on_canvas(1000, 700)
    assert drawn.draw(0) == ([True, False], 0)
    both, divider = drawn.draw(1)
    assert both == [True, True] and divider == pytest.approx(x + 0.3 * w, abs=1)
    assert drawn.draw(2) == ([False, True], 1000), "held, the other print covers the whole canvas"


def test_only_a_part_of_its_size_lies_over_a_picture_with_a_pixel_for_each_on_the_screen(drawn) -> None:
    """Such a part is sharper than the picture, which the canvas shrinks. One for another zoom would shimmer."""
    drawn.gpu.image_size = (4000, 2800)
    assert drawn.draw(0) is None
    x, y, w, h = drawn.gpu.picture_on_canvas(1000, 700)
    (_texture, (_x, _y, pw, ph), *_rest), *_others = drawn.gpu._sharp[0]
    for zoom, seen in ((1, True), (2, False), (0.5, False)):
        drawn.texture.width, drawn.texture.height = round(pw * w * zoom), round(ph * h * zoom)
        assert (drawn.draw(0) is not None) == seen


def test_the_part_that_suits_the_zoom_is_drawn_on_top() -> None:
    def part(size, shown):
        return SimpleNamespace(width=size), (0.0, 0.0, shown, shown), None

    half, whole = part(500, 1000.0), part(1000, 1000.0)
    assert sorted([whole, half], key=_fits)[-1] is whole, "enlarged against exact"
    half, whole = part(500, 499.0), part(1000, 499.0)
    assert sorted([half, whole], key=_fits)[-1] is half, "exact against shrunk"
    fit, half = part(250, 1000.0), part(500, 1000.0)
    assert sorted([half, fit], key=_fits)[-1] is half, "both enlarged"


def test_a_sharp_part_is_not_drawn_over_another_picture(drawn) -> None:
    drawn.draw(1)
    drawn.gpu.before_texture_view = object()  # another print came in for the comparison
    drawn.gpu.compare_mode_code = 2
    assert not drawn.gpu._prepare_sharp(1000, 700)
    drawn.draw(0)
    drawn.gpu.place = replace(drawn.gpu.place, size=(1, 1))
    assert not drawn.gpu._prepare_sharp(1000, 700)


class _Signal:
    def __init__(self) -> None:
        self.sent = []

    def emit(self, *args) -> None:
        self.sent.append(args)


BASELINE = _config(exposure=dict(density=0.7))


@pytest.fixture
def viewer(qapp):
    state = AppState()
    state.gpu_enabled = True
    state.current_file_hash = "photo"
    state.preview_raw, state.original_res = np.zeros((1066, 1600, 3), dtype=np.float32), (6376, 9568)
    texture = GPUTexture.__new__(GPUTexture)
    state.last_metrics.update(render_identity=("photo", state.config), base_positive=texture)
    controller = SimpleNamespace(
        state=state,
        active_diptych=lambda: None,
        is_rendering_or_loading=lambda: False,
        _effective_cam_xyz=lambda: (None, None),
        preview_long_edge=lambda _raw: 1600.0,
        film_base=lambda: None,
        _preview_gain_slices=lambda _dip: (),
        shown_baseline=lambda: BASELINE,
        load_whole_pair=lambda: controller.loads.append("pair"),
        _zone_preview_shown=False,
        loads=[],
    )
    viewer = SharpViewer(controller)
    viewer._canvas = SimpleNamespace(
        isVisible=lambda: True,
        part_in_view=lambda _frame: ((0.2, 0.2, 0.5, 0.5), 1.0),
        crop_in_photo=lambda: (0.0, 0.0, 1.0, 1.0),
        shown=[],
    )

    def pixels() -> tuple:  # a canvas that the view fills, unless a test gives it another size
        (left, top, right, bottom), scale = viewer._canvas.part_in_view(None)
        h, w = state.original_res
        return (right - left) * w * scale, (bottom - top) * h * scale

    viewer._canvas.canvas_pixels = pixels
    viewer._canvas.enlargement = lambda: viewer._canvas.part_in_view(None)[1] / (1600 / 9568)
    viewer._canvas.has_sharp = lambda _edit, _before: bool(viewer._canvas.shown)
    viewer._canvas.show_sharp = lambda part, key: viewer._canvas.shown.append((part, key))
    viewer.load_task = viewer._loaded = PreviewLoadTask("a.arw", "Adobe RGB", False)
    viewer._worker, viewer._asked = SimpleNamespace(wanted=None), _Signal()
    yield viewer
    viewer._rest.stop()
    viewer._drag_over.stop()
    viewer._worker = None


class _Clock:
    now = 0.0

    def perf_counter(self) -> float:
        return self.now


@pytest.fixture
def clock():
    with patch("negpy.desktop.sharp_viewer.time", _Clock()) as clock:
        yield clock


def _move(viewer, view) -> None:
    viewer._canvas.part_in_view = lambda _frame: (view, 1.0)
    viewer._on_view_moved()


def _finish(viewer, times=1) -> None:
    for _ in range(times):
        if viewer._running is None:
            return
        viewer._on_finished(viewer._running, ("part", None))


def test_the_view_is_printed_first_and_then_all_around_it(viewer, clock) -> None:
    viewer._canvas.part_in_view = lambda _frame: ((0.4, 0.4, 0.6, 0.6), 1.0)
    viewer._ask()
    first, spare = viewer._running, _SPARE * 0.2
    assert viewer._tiles.start == pytest.approx((0.4 - spare, 0.4 - spare, 0.6 + spare, 0.6 + spare))
    assert first.tile == (0, 0) and first.view == pytest.approx((0.4 - spare, 0.4 - spare, 0.5, 0.6 + spare)), "its left half"
    _finish(viewer, 40)
    assert viewer._canvas.shown[0] == ([("part", None)] * 2, viewer.print_key(first.key[:2]))
    assert set(viewer._tiles.parts) == {(x, y) for x in (-1, 0, 1, 2) for y in (-1, 0, 1)}
    sent = [(request.scale, request.tile) for (request,) in viewer._asked.sent]
    assert {tile for _scale, tile in sent[:2]} == {(0, 0), (1, 0)} and len(set(sent)) == len(sent), "and nothing twice"


@pytest.mark.parametrize("compare", (False, True))
def test_no_part_is_so_large_that_the_canvas_waits_for_it(viewer, clock, compare) -> None:
    """The two share the GPU, and one print of a 5K view would take longer than the canvas has for a frame."""
    viewer._controller.state.compare_mode = compare
    viewer._canvas.canvas_pixels = lambda: (5120, 2880)
    viewer._canvas.part_in_view = lambda _frame: ((0.2, 0.2, 0.2 + 5120 / 9568, 0.2 + 2880 / 6376), 1.0)
    viewer._ask()
    _finish(viewer, 60)
    for (request,) in viewer._asked.sent:
        left, top, right, bottom = request.view
        pixels = (right - left) * 9568 * (bottom - top) * 6376 * request.scale**2
        assert pixels * (1 + compare) <= _PART_PIXELS * 1.001


def test_a_small_view_is_split_by_the_pixels_it_is_printed_with(viewer, clock) -> None:
    viewer._canvas.part_in_view = lambda _frame: ((0.0, 0.0, 1.0, 1.0), 1500 / 9568)
    viewer._ask()
    left, top, right, bottom = viewer._asked.sent[0][0].view
    assert (right - left) * 3000 * (bottom - top) * 2000 <= _PART_PIXELS * 1.001


def test_the_old_picture_stays_until_the_new_parts_fill_the_view(viewer, clock) -> None:
    """Of a view in several parts, or each would leave the rest of it soft for a moment."""
    viewer._ask()
    _finish(viewer, 60)
    before, count = viewer._tiles, len(viewer._canvas.shown)
    viewer._canvas.part_in_view = lambda _frame: ((0.2, 0.2, 0.6, 0.6), 0.75)
    viewer._ask()
    assert viewer._tiles is not before and viewer._tiles._enough > 1
    for landed in range(1, viewer._tiles._enough + 1):
        _finish(viewer)
        assert (len(viewer._canvas.shown) > count) == (landed == viewer._tiles._enough)


def test_the_pixels_of_a_print_are_split_evenly() -> None:
    assert split(1000, 1000) == (1, 1) and split(4370, 2320) == (3, 2) and split(1200, 5000) == (1, 3)


def test_a_half_size_print_of_the_whole_photo_follows(viewer, clock) -> None:
    """Zoomed out quickly, the view reaches past the parts around it."""
    viewer._canvas.part_in_view = lambda _frame: ((0.4, 0.4, 0.6, 0.6), 1.0)
    viewer._ask()
    _finish(viewer, 40)
    assert viewer._below.scale == 0.5 and viewer._running is None and not viewer._rest.isActive()
    boxes = [viewer._below.box(tile) for tile in viewer._below.parts]
    assert min(b[0] for b in boxes) == min(b[1] for b in boxes) == 0.0
    assert max(b[2] for b in boxes) == max(b[3] for b in boxes) == 1.0
    left, top, right, bottom = boxes[0]
    assert (right - left) * 9568 / 2 * (bottom - top) * 6376 / 2 <= _PART_PIXELS
    assert len(viewer._canvas.shown[-1][0]) == len(viewer._tiles.parts) + len(boxes)

    sent, below = len(viewer._asked.sent), viewer._below
    viewer._canvas.part_in_view = lambda _frame: ((0.3, 0.3, 0.7, 0.7), 0.6)
    viewer._ask()
    _finish(viewer, 40)
    assert viewer._below is below and len(viewer._asked.sent) == sent + len(viewer._tiles.parts), "it stays for another zoom"


def test_at_50_percent_the_two_prints_stay_apart(viewer, clock) -> None:
    viewer._canvas.part_in_view = lambda _frame: ((0.4, 0.4, 0.6, 0.6), 0.5)
    viewer._ask()
    _finish(viewer, 40)
    assert not viewer._tiles.below and viewer._below.below and len(viewer._tiles.parts) == 9


def test_no_half_size_print_where_it_would_add_nothing(viewer, clock) -> None:
    viewer._canvas.part_in_view = lambda _frame: ((0.0, 0.0, 1.0, 1.0), 0.6)  # the view has the whole photo, and larger
    viewer._ask()
    _finish(viewer, 40)
    assert viewer._below is None
    viewer._controller.state.compare_mode = True  # two prints would take twice the memory
    viewer._canvas.part_in_view = lambda _frame: ((0.4, 0.4, 0.6, 0.6), 1.0)
    viewer._ask()
    _finish(viewer, 40)
    assert viewer._below is None


def test_a_print_waits_for_the_last_step_of_the_wheel_not_of_its_glide(viewer) -> None:
    viewer._ask()
    _finish(viewer, 40)
    starts = []
    viewer._rest = SimpleNamespace(start=starts.append, stop=lambda: None, isActive=lambda: bool(starts))
    for zoom in (0.9, 0.9, 0.9, 0.8, 0.8):  # where the glide leads, at each of its frames
        viewer._canvas.part_in_view = lambda _frame, zoom=zoom: ((0.2, 0.2, 0.5, 0.5), zoom)
        viewer._on_view_moved()
    assert starts == [_ZOOM_REST_MS] * 2


def test_from_100_percent_on_a_zoom_is_waited_for_too(viewer) -> None:
    """There every part has the scale of the scan. A print at each step made the zoom stutter."""
    viewer._canvas.part_in_view = lambda _frame: ((0.2, 0.2, 0.5, 0.5), 0.9)
    viewer._ask()
    _finish(viewer, 60)
    starts, sent = [], len(viewer._asked.sent)
    viewer._rest = SimpleNamespace(start=starts.append, stop=lambda: None, isActive=lambda: bool(starts))
    for zoom in (1.1, 1.2, 1.3):
        viewer._canvas.part_in_view = lambda _frame, zoom=zoom: ((0.2, 0.2, 0.2 + 0.27 / zoom, 0.2 + 0.27 / zoom), zoom)
        viewer._on_view_moved()
    assert starts == [_ZOOM_REST_MS] * 3 and len(viewer._asked.sent) == sent


def test_a_print_that_ends_during_a_zoom_starts_no_other(viewer) -> None:
    viewer._ask()
    viewer._waiting = True  # one was due when the wheel turned on
    viewer._rest.start(10_000)
    _finish(viewer)
    assert viewer._running is None and len(viewer._asked.sent) == 1


def test_a_print_waits_longer_where_the_one_below_is_sharp(viewer) -> None:
    viewer._ask()
    _finish(viewer, 40)
    starts = []
    viewer._rest = SimpleNamespace(start=starts.append, stop=lambda: None, isActive=lambda: False)
    for zoom in (0.6, 0.45):
        viewer._canvas.part_in_view = lambda _frame, zoom=zoom: ((0.2, 0.2, 0.5, 0.5), zoom)
        viewer._on_view_moved()
    viewer._below.parts.popitem()
    viewer._on_view_moved()
    assert starts == [_ZOOM_REST_MS, _SHRUNK_REST_MS, _ZOOM_REST_MS]


def test_a_zoom_is_no_pan(viewer, clock) -> None:
    for step in range(6):
        clock.now += 0.016
        viewer._canvas.part_in_view = lambda _frame, k=step: ((0.02 * k, 0.0, 0.5 + 0.02 * k, 0.5), 1.0 / (1 + k))
        viewer._on_view_moved()
    assert viewer._pan_speed() == (0.0, 0.0)


def test_a_pan_is_printed_ahead_of(viewer, clock) -> None:
    viewer._ask()
    _finish(viewer, viewer._tiles._enough - 1)
    for step in range(6):
        clock.now += 0.016
        _move(viewer, (0.2 + step * 0.01, 0.2, 0.5 + step * 0.01, 0.5))
    left, right = viewer._tiles.start[0], viewer._tiles.start[2]
    _finish(viewer, 3)
    edges = [viewer._tiles.box(tile) for tile in viewer._tiles.parts]
    assert max(box[2] for box in edges) > right + 0.05 and min(box[0] for box in edges) == pytest.approx(left)


def test_a_view_far_from_every_part_starts_over_around_it(viewer, clock) -> None:
    viewer._ask()
    _finish(viewer, 60)
    clock.now += 1.0
    _move(viewer, (0.69, 0.69, 0.99, 0.99))
    _finish(viewer)
    assert len(viewer._tiles.parts) == 1 and viewer._tiles.start[2:] == (1.0, 1.0), "moved into the photo"


def test_a_view_that_moved_while_its_first_part_was_printed_keeps_that_part(viewer, clock) -> None:
    viewer._ask()
    clock.now += 1.0
    _move(viewer, (0.4, 0.2, 0.7, 0.5))
    assert len(viewer._asked.sent) == 1, "one at a time"
    first = viewer._running.tile
    _finish(viewer)
    assert set(viewer._tiles.parts) == {first} and viewer._running.tile != first and viewer._running.key == viewer._tiles.key


def test_a_sliver_of_the_photo_in_view_gets_parts_of_the_usual_size(viewer, clock) -> None:
    viewer._canvas.canvas_pixels = lambda: (2400, 1600)
    viewer._canvas.part_in_view = lambda _frame: ((0.0, 0.0, 0.01, 0.02), 1.0)
    viewer._ask()
    _finish(viewer, 60)
    assert viewer._tiles.start == pytest.approx((0.0, 0.0, 2400 * 1.08 / 9568, 1600 * 1.08 / 6376))
    assert viewer._tiles.on_canvas and len(viewer._tiles.parts) + len(viewer._below.parts) < 14


def test_a_window_made_larger_starts_over_with_larger_parts(viewer, clock) -> None:
    viewer._canvas.canvas_pixels = lambda: (800, 600)
    viewer._ask()
    _finish(viewer, 60)
    small = viewer._tiles
    viewer._canvas.canvas_pixels = lambda: (2400, 1600)
    viewer.refresh()
    _finish(viewer, 60)
    assert viewer._tiles is not small and viewer._running is None


def test_the_parts_held_have_a_limit(viewer, clock) -> None:
    def held() -> float:
        (left, top, right, bottom), (h, w) = viewer._tiles.box((0, 0)), viewer._controller.state.original_res
        return (right - left) * w * (bottom - top) * h * len(viewer._tiles.parts)

    viewer._controller.state.original_res = (12752, 19136)
    viewer._ask()
    _finish(viewer, 60)
    assert 0.9 * _HELD_PIXELS < held() < 1.2 * _HELD_PIXELS, "no more than that and what is in view"
    viewer._controller.state.original_res = (6376, 9568)
    viewer._tiles = None
    viewer.refresh()
    for step in range(12):
        clock.now += 1.0
        _move(viewer, (step * 0.05, 0.2, 0.3 + step * 0.05, 0.5))
        _finish(viewer, 30)
        assert held() <= _HELD_PIXELS


def test_tiles_fill_the_crop_and_never_leave_it() -> None:
    tiles = _Tiles(("photo",), 1.0, (0.4, 0.3, 0.7, 0.5), CROP)
    boxes = [tiles.box(tile) for tile in tiles.touching((0.0, 0.0, 1.0, 1.0))]
    seen = np.zeros((200, 200), dtype=bool)
    for left, top, right, bottom in boxes:
        assert (right - left, bottom - top) == pytest.approx((0.3, 0.2))
        assert left >= CROP[0] - 1e-9 and top >= CROP[1] - 1e-9 and right <= CROP[2] + 1e-9 and bottom <= CROP[3] + 1e-9
        seen[round(top * 200) : round(bottom * 200), round(left * 200) : round(right * 200)] = True
    assert seen.sum() == 130 * 130


def test_a_part_of_an_older_edit_is_not_shown_and_asked_for_again(viewer) -> None:
    viewer._ask()
    state, old = viewer._controller.state, viewer._running
    state.config = replace(state.config, exposure=replace(state.config.exposure, density=1.3))
    state.last_metrics["render_identity"] = ("photo", state.config)
    viewer._on_finished(old, ("part", None))
    assert viewer._canvas.shown == [] and viewer._rest.isActive()


@pytest.mark.parametrize("change", ["targets", "camera colors", "load"])
def test_another_print_of_the_same_edit_gets_parts_of_its_own(viewer, change) -> None:
    viewer._ask()
    _finish(viewer, 40)
    _parts, shown = viewer._canvas.shown[-1]
    printed = viewer._controller.state.last_metrics["render_identity"]
    assert viewer.print_key(printed) == shown and viewer._request() is None
    with patch.object(exposure_models, "TARGETS_REVISION", exposure_models.TARGETS_REVISION + (change == "targets")):
        if change == "camera colors":
            viewer._controller._effective_cam_xyz = lambda: ([1.0] * 9, None)
        elif change == "load":
            viewer.load_task = replace(viewer.load_task, generation=1)
        assert viewer.print_key(printed) != shown, "so the canvas drops the old ones"
        assert viewer.repaired_since(shown, viewer.print_key(printed)) is None
        viewer._ask()
        assert viewer._running is not None and viewer._running.key[3] == viewer.print_key(printed)[2]


def test_a_part_that_failed_does_not_stop_the_others(viewer) -> None:
    viewer._ask()
    viewer._on_finished(viewer._running, None)
    _finish(viewer, 50)
    asked = [(request.scale, request.tile) for (request,) in viewer._asked.sent]
    assert len(asked) > 2 and len(set(asked)) == len(asked), "each once"
    assert viewer._tiles.failed == {asked[0][1]} and viewer._tiles.on_canvas and viewer.failed


def test_a_scan_that_cannot_be_read_is_not_tried_for_every_part(viewer) -> None:
    viewer._ask()
    while viewer._running is not None and len(viewer._asked.sent) < 50:
        viewer._on_finished(viewer._running, None)
    asked = [(request.scale, request.tile) for (request,) in viewer._asked.sent]
    assert len(asked) == 4, "two of the view, and two of the print below it"
    assert viewer.failed and not viewer._rest.isActive()


def test_parts_that_left_one_side_of_a_comparison_are_printed_again(viewer) -> None:
    viewer._controller.state.compare_mode = True
    viewer._ask()
    _finish(viewer, 50)
    assert viewer._running is None and viewer._request() is None
    sides = []
    viewer._canvas.has_sharp = lambda *asked: sides.append(asked) or False
    assert viewer._request() is not None and sides == [(True, True)]


def test_a_canvas_that_lost_its_parts_gets_the_same_ones_again(viewer) -> None:
    """Another picture covered it for a moment, and the view, the zoom and the edit are what they were."""
    viewer._ask()
    _finish(viewer, 50)
    viewer.refresh()
    assert not viewer._rest.isActive(), "it has all it needs"
    viewer._canvas.shown.clear()
    viewer.refresh()
    assert viewer._rest.isActive()
    viewer._rest.stop()
    viewer._ask()
    assert viewer._running is not None


def test_a_comparison_dropped_before_its_print_leaves_the_edit_sharp() -> None:
    """The print of the edit came in while the comparison waited, and no other follows."""
    asked = []
    busy = SimpleNamespace(
        _pending_render_task=SimpleNamespace(compare=True),
        _is_rendering=False,
        _pool_overwritten=lambda: False,
        state=SimpleNamespace(compare_mode=False, compare_hold=False),
    )
    busy.sharp_viewer = SimpleNamespace(refresh=lambda: asked.append(busy._pending_render_task))
    AppController._dispatch_pending_render(busy)
    assert asked == [None], "once nothing waits any more"


@pytest.mark.parametrize(
    "change",
    [
        dict(retouch=dict(manual_dust_size=9)),
        dict(process=dict(lock_bounds=True)),
        dict(metadata=dict(film_stock_id="a film")),
        dict(process=dict(meter_key="measured since")),
    ],
)
def test_a_setting_that_starts_no_print_leaves_the_view_sharp(viewer, clock, change) -> None:
    """The picture on the canvas is still that of the edit before."""
    viewer._ask()
    _finish(viewer, 50)
    printed = viewer._controller.state.config
    viewer._controller.state.config = _config(**change)
    viewer.refresh()
    assert viewer._running is None and not viewer._rest.isActive(), "nothing is printed again"
    _move(viewer, (0.6, 0.6, 0.9, 0.9))
    viewer._rest.stop()
    viewer._ask()
    assert viewer._running is not None and viewer._running.shown.config is printed
    viewer._running = None
    viewer._whole_asked = _Signal()
    assert viewer.print_whole(6144, lambda _pixels: None), "and so are saved notes"


def test_a_stitch_is_sharp_as_soon_as_its_print_is_enlarged(viewer) -> None:
    """Its preview has more pixels than the canvas gets of it."""
    state = viewer._controller.state
    state.preview_raw, state.original_res = np.zeros((1130, 2824, 3), dtype=np.float32), (2401, 6001)
    viewer._canvas.part_in_view = lambda _frame: ((0.0, 0.0, 1.0, 1.0), 0.39)
    viewer._canvas.enlargement = lambda: 0.39 * 6001 / 1600
    viewer._ask()
    assert viewer._running is not None and viewer.prints_view()


def test_what_the_view_gets_goes_by_the_zoom_of_now(viewer) -> None:
    """Nothing is asked for while another photo renders, and the hint about Grain Reduction reads it then too."""
    viewer._canvas.enlargement = lambda: 0.8
    viewer._ask()
    assert not viewer.prints_view()
    viewer._canvas.enlargement = lambda: 3.0
    assert viewer.prints_view()
    viewer._canvas = None
    assert not viewer.prints_view()


def test_notes_that_wait_when_the_app_quits_are_saved(viewer) -> None:
    viewer._whole_asked, got = _Signal(), []
    assert viewer.print_whole(6144, got.append)
    ((request, _edge),) = viewer._whole_asked.sent
    worker = viewer._worker
    worker.destroy, viewer._thread = lambda: None, MagicMock()
    assert worker.whole is request
    viewer.close()
    viewer.close()
    assert got == [None], "from the canvas, and once"
    assert worker.whole is None, "nobody waits for the print"


@pytest.mark.parametrize("held", (True, False))
def test_a_drag_back_to_where_it_began_is_printed(viewer, held) -> None:
    """No edit changed, so the release asks for nothing."""
    st, renders = viewer._controller.state, []
    viewer._controller.request_render = lambda: renders.append(True)
    viewer.refresh()
    assert not viewer._drag_over.isActive(), "a settled print"
    st.last_metrics["interactive"] = True
    viewer.refresh()
    assert viewer._drag_over.isActive()
    button = Qt.MouseButton.LeftButton if held else Qt.MouseButton.NoButton
    with patch("negpy.desktop.sharp_viewer.QGuiApplication.mouseButtons", return_value=button):
        viewer._drag_over.stop()
        viewer._settle()
    assert (renders, viewer._drag_over.isActive()) == (([], True) if held else ([True], False))

    viewer._drag_over.stop()
    renders.clear()
    del st.last_metrics["interactive"]
    viewer._settle()
    assert renders == [] and not viewer._drag_over.isActive(), "the print of the release has landed"


@pytest.mark.parametrize("view", ("average peek", "zone preview"))
def test_a_view_that_prints_like_a_drag_stays(viewer, view) -> None:
    c = viewer._controller
    c.state.last_metrics["interactive"] = True
    c.state.average_peek, c._zone_preview_shown = view == "average peek", view == "zone preview"
    c.request_render = lambda: pytest.fail("a plain print ends it")
    viewer.refresh()
    assert not viewer._drag_over.isActive()
    viewer._settle()


def _printed(viewer) -> tuple:
    request = viewer._request()
    return None if request is None else tuple(photo and photo.config for photo in (request.shown, request.before))


def test_saved_notes_wait_for_one_larger_print(viewer) -> None:
    sheets, status, answers = [], [], []

    def compose(larger):
        sheets.append(larger)
        return SimpleNamespace(save=lambda path, kind, quality: path != "/full")

    controller = SimpleNamespace(
        sharp_viewer=SimpleNamespace(print_whole=lambda edge, done: answers.append((edge, done)) or True),
        is_rendering_or_loading=lambda: False,
        printing_notes_target_path=lambda taken=None: "/a/notes.jpg",
        set_status=lambda text, _ms, kind="info": status.append((text, kind)),
    )
    window = _notes_window(controller, viewer._controller.state, compose)
    MainWindow._save_printing_notes(window)
    MainWindow._save_printing_notes(window)
    assert [edge for edge, _done in answers] == [_NOTES_LONG_EDGE] and sheets == [], "a second click waits for the first"
    answers[0][1]("pixels")
    assert sheets == ["pixels"] and "notes.jpg" in status[-1][0] and window._notes_on_the_way is None

    controller.sharp_viewer.print_whole = lambda _edge, _done: False  # the canvas has every pixel already
    MainWindow._save_printing_notes(window)
    assert sheets == ["pixels", None]
    controller.printing_notes_target_path = lambda taken=None: "/full"
    MainWindow._save_printing_notes(window)
    assert status[-1] == ("Could not write /full", "error")


def test_notes_of_another_edit_are_written_beside_those_on_their_way(viewer) -> None:
    state, saved, answers, taken = viewer._controller.state, [], [], []

    def target(taken_path=None, taken=taken):
        taken.append(taken_path)
        return "/a/notes_2.jpg" if taken_path else "/a/notes.jpg"

    controller = SimpleNamespace(
        sharp_viewer=SimpleNamespace(print_whole=lambda _edge, done: not answers and (answers.append(done) or True)),
        is_rendering_or_loading=lambda: False,
        printing_notes_target_path=lambda taken=None: target(taken),
        set_status=lambda *_a, **_k: None,
    )
    compose = lambda larger: SimpleNamespace(save=lambda path, *_how: saved.append((path, larger)) or True)  # noqa: E731
    window = _notes_window(controller, state, compose)
    window._save_printing_notes()
    state.config = _config(exposure=dict(density=1.4))
    window._save_printing_notes()
    assert saved == [("/a/notes_2.jpg", None)] and taken == [None, "/a/notes.jpg"]
    answers[0]("larger")
    assert saved[1:] == [("/a/notes.jpg", "larger")] and window._notes_on_the_way is None


def test_notes_that_wait_are_written_before_another_photo_opens(viewer) -> None:
    state, saved, waits = viewer._controller.state, [], []
    controller = SimpleNamespace(
        is_rendering_or_loading=lambda: True,
        sharp_viewer=SimpleNamespace(print_whole=lambda *_: pytest.fail("its photo is gone by then")),
        printing_notes_target_path=lambda taken=None: "/a/notes.jpg",
        set_status=lambda *_a, **_k: None,
    )
    window = _notes_window(controller, state, lambda _larger: SimpleNamespace(save=lambda path, *_how: saved.append(path) or True))
    with patch("negpy.desktop.view.main_window.QTimer.singleShot", lambda _ms, again: waits.append(again)):
        window._save_printing_notes()
        window._save_printing_notes()
        assert len(waits) == 1, "a second click waits with the first"
        MainWindow._write_waiting_notes(window)
        state.current_file_hash = "another photo"
        waits[0]()
    assert saved == ["/a/notes.jpg"]


def _notes_window(controller, state, compose) -> SimpleNamespace:
    overlay = SimpleNamespace(printing_notes=lambda: compose)
    controller.state = state
    window = SimpleNamespace(controller=controller, state=state, canvas=SimpleNamespace(overlay=overlay))
    window._notes_on_the_way, window._notes_photo = None, None
    window._save_printing_notes = lambda photo=None, now=False: MainWindow._save_printing_notes(window, photo, now)
    return window


def test_notes_that_wait_for_a_print_are_saved_from_the_canvas_when_the_app_quits(viewer) -> None:
    saved = []
    controller = SimpleNamespace(
        is_rendering_or_loading=lambda: True,
        sharp_viewer=SimpleNamespace(print_whole=lambda _edge, _done: pytest.fail("the app does not wait for it")),
        printing_notes_target_path=lambda taken=None: "/a/notes.jpg",
        set_status=lambda *_a, **_k: None,
    )
    sheet = SimpleNamespace(save=lambda path, *_how: saved.append(path) or True)
    window = _notes_window(controller, viewer._controller.state, lambda _larger: sheet)
    with patch("negpy.desktop.view.main_window.QTimer.singleShot"):
        window._save_printing_notes()
    assert saved == [] and window._notes_photo == "photo"
    window._save_printing_notes(window._notes_photo, now=True)
    assert saved == ["/a/notes.jpg"] and window._notes_photo is None


@pytest.mark.parametrize("moved_on", (False, True))
def test_saved_notes_wait_for_the_last_edit(viewer, moved_on) -> None:
    waits, status, asked = [], [], []
    controller = SimpleNamespace(
        is_rendering_or_loading=lambda: len(waits) < 2,
        sharp_viewer=SimpleNamespace(print_whole=lambda edge, done: asked.append(edge) or True),
        printing_notes_target_path=lambda taken=None: "/a/notes.jpg",
        set_status=lambda text, _ms, kind="info": status.append(text),
    )
    state = viewer._controller.state
    window = _notes_window(controller, state, lambda larger: None)
    with patch("negpy.desktop.view.main_window.QTimer.singleShot", lambda _ms, again: waits.append(again)):
        window._save_printing_notes()
        waits[0]()
        assert len(waits) == 2 and asked == []
        if moved_on:
            state.current_file_hash = "another photo"
        waits[1]()
    assert (asked, status) == (([], ["Printing notes need a rendered frame"]) if moved_on else ([_NOTES_LONG_EDGE], []))


def test_the_whole_photo_is_printed_only_for_a_settled_preview(viewer) -> None:
    viewer._whole_asked, got = _Signal(), []
    assert viewer.print_whole(6144, got.append)
    assert not viewer.print_whole(6144, got.append), "one is on its way"
    viewer._on_whole("pixels")
    assert got == ["pixels"] and [edge for _request, edge in viewer._whole_asked.sent] == [6144]
    viewer._controller.state.last_metrics["interactive"] = True
    assert not viewer.print_whole(6144, got.append)


def test_a_comparison_asks_for_both_prints(viewer) -> None:
    state = viewer._controller.state
    assert _printed(viewer) == (state.config, None)
    state.compare_mode = True
    assert _printed(viewer) == (state.config, BASELINE)
    state.compare_mode, state.compare_hold = False, True
    assert _printed(viewer) == (None, BASELINE)
    viewer._controller.shown_baseline = lambda: None  # not on the canvas yet
    assert _printed(viewer) is None


@pytest.mark.parametrize(
    "change, known", [({}, True), (dict(metadata=dict(film_stock_id="a film")), True), (dict(geometry=dict(rotation=1)), False)]
)
def test_the_other_print_of_a_comparison_keeps_its_edit(change, known) -> None:
    """A film stock starts no print, so the canvas still has that of the settings before."""
    c = MagicMock()
    c.state = AppState()
    c.state.compare_before, c.state.config = MagicMock(spec=GPUTexture), _config(**change)
    c._compare_before_config = before = _config()
    c._render_memo_key.side_effect = lambda config: repr(config)
    c.state.compare_before_key = repr(before)
    assert (AppController.shown_baseline(c) is before) is known
    c.state.compare_before_key = ""  # it is to be printed anew
    assert AppController.shown_baseline(c) is None


def test_a_peek_at_other_settings_is_sharp_too(viewer) -> None:
    metrics = viewer._controller.state.last_metrics
    metrics.update(render_identity=None, override_identity=("photo", BASELINE))
    assert _printed(viewer) == (BASELINE, None)
    metrics["override_identity"] = ("another photo", BASELINE)
    assert _printed(viewer) is None
    metrics["override_identity"] = ("photo", _config(geometry=dict(rotation=1)))
    assert _printed(viewer) is None, "the canvas is turned ahead of it"


def _flat_scan(state) -> WorkspaceConfig:
    flat = flat_master_config(state.config)
    picture = np.zeros((1066, 1600, 3), dtype=np.float32)
    state.last_metrics.update(render_identity=None, override_identity=("photo", flat), flat_intent=True, base_positive=picture)
    return flat


def _negative_view(state, level=0.9, **changes) -> WorkspaceConfig:
    edit = WorkspaceConfig(geometry=state.config.geometry)
    picture = np.zeros((1066, 1600, 3), dtype=np.float32)
    state.peek_frame = dict(
        dict(base_positive=picture, render_identity=None, override_identity=("photo", edit), negative=(None, level)), **changes
    )
    return edit


def test_flat_scan_and_the_negative_are_sharp_too(viewer) -> None:
    state = viewer._controller.state
    of_the_print = viewer._request()
    edit = _negative_view(state)
    assert viewer.on_cpu_view()
    negative = viewer._request()
    assert negative.shown.config == edit and negative.shown.negative == (None, 0.9) and negative.shown.by_cpu
    state.peek_frame = None
    flat = _flat_scan(state)
    assert viewer.on_cpu_view()
    master = viewer._request()
    assert master.shown.config == flat and master.shown.negative is None and master.shown.by_cpu
    assert len({repr(request.key) for request in (of_the_print, negative, master)}) == 3, "none stands in for another"
    _negative_view(state)
    assert viewer._request().shown.negative is not None, "it covers Flat Scan"


def test_the_negative_stays_sharp_through_an_edit_of_the_look(viewer) -> None:
    state = viewer._controller.state
    _negative_view(state)
    key = viewer._request().key
    state.config = _config(exposure=dict(density=0.4))
    state.last_metrics["render_identity"] = ("photo", state.config)
    _negative_view(state)
    assert viewer._request().key == key
    _negative_view(state, level=0.8)
    assert viewer._request().key != key


@pytest.mark.parametrize("show", (_flat_scan, _negative_view))
def test_a_cpu_view_that_does_not_fit_the_photo_gets_no_parts(viewer, show) -> None:
    state = viewer._controller.state
    show(state)
    assert viewer._request() is not None
    state.config = _config(geometry=dict(rotation=1))  # the canvas is turned ahead
    assert viewer._request() is None
    state.config = _config()
    where = state.last_metrics if state.peek_frame is None else state.peek_frame
    where["override_identity"] = None  # the whole film, for the crop tool
    assert viewer._request() is None and not viewer.on_cpu_view()


@pytest.mark.parametrize("view", ("compare_mode", "compare_hold", "proof", "embedded_peek", "negative_peek", "flat_peek"))
def test_a_pair_loads_larger_only_where_that_ends_no_view(viewer, view) -> None:
    c, state = viewer._controller, viewer._controller.state
    c.active_diptych = lambda: ({}, (state.config, state.config))
    assert viewer.pair_is_soft()
    setattr(state, view, True)
    if view.endswith("d_peek") or view == "negative_peek":
        state.peek_frame = {"base_positive": np.zeros((2, 2, 3), dtype=np.float32)}
    assert viewer.pair_is_soft() == (view in ("negative_peek", "flat_peek"))


def test_a_pair_stays_small_under_a_view_that_its_print_ends_and_after_a_failure(viewer) -> None:
    c, state = viewer._controller, viewer._controller.state
    c.active_diptych = lambda: ({}, (state.config, state.config))
    for owner, name in ((state, "average_peek"), (state, "export_size_view"), (c, "_zone_preview_shown"), (viewer, "pair_failed")):
        setattr(owner, name, True)
        assert not viewer.pair_is_soft(), name
        setattr(owner, name, False)
        assert viewer.pair_is_soft()
    viewer.pair_failed = True
    viewer.leave()
    assert not viewer.pair_failed, "the next photo"


def test_the_parts_around_the_view_follow_a_pan(viewer, clock) -> None:
    viewer._canvas.part_in_view = lambda _frame: ((0.4, 0.4, 0.5, 0.5), 1.0)
    viewer._ask()
    _finish(viewer, 40)
    for step in range(1, 4):
        clock.now += 0.02
        _move(viewer, (0.4 - 0.001 * step, 0.4, 0.5 - 0.001 * step, 0.5))
        _finish(viewer, 40)
    viewer._rest.stop()
    viewer.refresh()
    assert viewer._running is not None or viewer._rest.isActive()
    clock.now += 1.0
    viewer._ask()
    _finish(viewer, 40)
    assert viewer._request() is None and not any(viewer._pan_speed())


@pytest.mark.parametrize("end", ("leave", "release"))
def test_nothing_of_a_print_on_its_way_is_kept(viewer, end) -> None:
    viewer._ask()
    assert viewer._into is not None and viewer._planned is not None
    getattr(viewer, end)()
    assert viewer._into is None and viewer._planned is None


@pytest.mark.parametrize("name", ("embedded_peek", "flatfield_peek"))
def test_another_peek_gets_no_parts(viewer, name) -> None:
    state = viewer._controller.state
    _flat_scan(state)
    setattr(state, name, True)
    state.peek_frame = {"base_positive": np.zeros((2, 2, 3), dtype=np.float32)}
    assert not viewer.on_cpu_view() and viewer._request() is None


@needs_gpu
@pytest.mark.parametrize("show", (_flat_scan, _negative_view))
def test_a_cpu_view_is_drawn_on_the_gpu_for_its_parts(viewer, show) -> None:
    """The histogram and the thumbnail go on reading the pixels themselves."""
    state = viewer._controller.state
    state.uploaded_files = [{"hash": "photo"}]
    state.config = _config(geometry=dict(crop_rect=CROP), finish=dict(border_size=1.0))
    show(state)
    _crop, (w, h), _rect = _layout(state.config, (1066, 1600, 3), 1600.0, True)
    pixels = np.random.default_rng(1).random((h, w, 3), dtype=np.float32)
    where = state.last_metrics if state.peek_frame is None else state.peek_frame
    where["base_positive"] = pixels
    window = MagicMock(state=state, _is_outdated=lambda: False, _shown_rotation=lambda *_: (None, (0.5, 0.5)))
    window.controller = MagicMock(sharp_viewer=viewer, preview_long_edge=lambda source: float(max(source.shape)))
    window.controller.display_transform_params.return_value = ("sRGB", None, None)
    window._sharp_place = lambda *a: MainWindow._sharp_place(window, *a)

    def drawn():
        MainWindow._on_image_updated(window)
        return window.canvas.update_buffer.call_args

    call = drawn()
    assert isinstance(call.args[0], UploadedPicture) and np.array_equal(call.args[0].read_rgb(), pixels)
    place = call.kwargs["place"]
    assert place.frame_crop[:2] == pytest.approx(CROP[:2], abs=1e-3), "without the paper of the print"
    assert place.rect == (0.0, 0.0, *place.size) and state.canvas_value("base_positive") is pixels
    state.original_res = (1066, 1600)  # the small picture is the whole scan
    assert drawn().args[0] is pixels
    state.original_res, state.gpu_enabled = (6376, 9568), False
    assert isinstance(drawn().args[0], np.ndarray)


@needs_gpu
def test_a_cpu_view_stays_up_until_the_next_photo_is_there(canvas) -> None:
    """The engine frees its textures as a photo opens, and this one is none of them."""
    canvas.state.gpu_enabled = True
    canvas._last_buffer = picture = UploadedPicture(np.zeros((4, 6, 3), dtype=np.float32))
    canvas.release_gpu_texture()
    assert canvas._last_buffer is picture and picture.texture is not None
    canvas.release_gpu_texture(for_good=True)
    assert canvas._last_buffer is None, "not once the device goes too"
    canvas._last_buffer = GPUTexture(4, 4)
    canvas.release_gpu_texture()
    assert canvas._last_buffer is None


def test_the_canvas_lets_go_of_everything_before_the_device_goes() -> None:
    c, order = MagicMock(_cleaned_up=False), []
    c.gpu_textures_released.emit = lambda for_good: order.append(for_good)
    with patch("negpy.desktop.controller.GPUDevice") as device:
        device.destroy_singleton = lambda: order.append("device")
        AppController.cleanup(c)
    assert order == [True, "device"]


def test_a_small_window_gets_a_print_of_its_size_and_the_one_below(viewer) -> None:
    """At Fit the small preview has a pixel for each on the screen, and shrunk it is still softer. The print below is for
    a zoom. A photo passed over is not read."""
    starts, viewer._loaded = [], None
    viewer._rest = SimpleNamespace(start=starts.append, stop=lambda: None, isActive=lambda: bool(starts), remainingTime=lambda: starts[-1])
    viewer._canvas.part_in_view = lambda _frame: ((0.0, 0.0, 1.0, 1.0), 0.1)
    viewer.refresh()
    viewer.refresh()
    viewer._canvas.part_in_view = lambda _frame: ((0.2, 0.2, 0.5, 0.5), 0.4)  # zoomed in before that
    viewer.refresh()
    viewer.refresh()
    assert starts == [_FIRST_REST_MS]
    viewer._rest.isActive = lambda: False
    viewer._canvas.part_in_view = lambda _frame: ((0.0, 0.0, 1.0, 1.0), 0.1)
    viewer._ask()
    _finish(viewer, 40)
    whole = 0.0, 0.0, 1.0, 1.0
    assert viewer._tiles.scale == 0.1 and viewer._tiles.on_canvas and viewer._tiles.fill(whole)
    assert viewer._below.fill(whole) and viewer._running is None and not viewer.prints_view()


@pytest.mark.parametrize("change", ["pair", "drag", "busy", "cpu", "older edit", "hidden"])
def test_nothing_is_printed_where_it_would_not_be_seen(viewer, change) -> None:
    state = viewer._controller.state
    if change == "pair":
        viewer._controller.active_diptych = lambda: ({}, (state.config, state.config))
    elif change == "drag":
        state.last_metrics["interactive"] = True
    elif change == "cpu":
        state.last_metrics["base_positive"] = np.zeros((2, 2, 3), dtype=np.float32)
    elif change == "older edit":  # turned, and its print is still to come
        state.config = _config(geometry=dict(rotation=1))
    elif change == "hidden":  # behind the Light Table
        viewer._canvas.isVisible = lambda: False
    else:
        viewer._controller.is_rendering_or_loading = lambda: True
    viewer.refresh()
    assert viewer._running is None and viewer._rest.isActive() == (change == "pair")
    assert not viewer.prints_view() or change not in ("pair", "cpu")


def test_a_pair_gets_its_whole_scan_once_its_view_rests(viewer) -> None:
    c, state = viewer._controller, viewer._controller.state
    state.current_file_path = "pair.arw"
    c.active_diptych = lambda: ({}, (state.config, state.config))
    asked = ["pair"]

    def loads(**changes) -> list:
        c.loads.clear()
        before = {name: getattr(state, name) for name in changes}
        for name, value in changes.items():
            setattr(state, name, value)
        viewer._rest.stop()
        viewer.refresh()
        waits = viewer._rest.isActive()
        assert not waits or viewer._rest.interval() == _PAIR_REST_MS
        viewer._ask()
        for name, value in before.items():
            setattr(state, name, value)
        assert waits == bool(c.loads)
        return list(c.loads)

    assert loads() == asked
    assert loads(preview_full=True) == loads(gpu_enabled=False) == loads(preview_raw=None) == []
    assert loads(preview_raw=np.zeros((6376, 9568, 3), dtype=np.uint8)) == [], "a small scan has no more"
    c.is_rendering_or_loading = lambda: True
    assert loads() == []
    c.is_rendering_or_loading = lambda: False
    viewer._canvas.part_in_view = lambda _frame: ((0.0, 0.0, 1.0, 1.0), 0.1)
    assert loads() == asked, "in a small window too"


@pytest.mark.parametrize("closed", (MainWindow._on_session_emptied, MainWindow._on_load_failed))
def test_a_closed_photo_leaves_no_scan_behind(viewer, closed) -> None:
    viewer._forget = _Signal()
    viewer._ask()
    _finish(viewer, 50)
    assert viewer._holds_scan and viewer._tiles is not None
    closed(MagicMock(controller=SimpleNamespace(sharp_viewer=viewer)))
    assert viewer._forget.sent == [()] and viewer._tiles is viewer._below is None and not viewer._holds_scan


def test_a_part_that_cannot_be_printed_is_told(viewer) -> None:
    told: list = []
    viewer.failed_changed.connect(lambda: told.append(viewer.failed))
    viewer._ask()
    assert viewer.prints_view()
    viewer._worker.wanted = None  # something else is wanted by now
    viewer._on_finished(viewer._running, None)
    assert told == []
    viewer._last = None
    viewer._ask()
    viewer._on_finished(viewer._running, None)
    _finish(viewer)
    assert told == [True] and not viewer.prints_view()
    viewer._tiles = viewer._last = None  # as after an edit
    viewer._ask()
    _finish(viewer)
    assert told == [True, False] and viewer.prints_view()
    viewer._set_failed(True)
    viewer.leave()
    assert not viewer.failed


def test_the_textures_go_once_nothing_is_left_to_print(viewer) -> None:
    viewer._rested, viewer._holds_scan = _Signal(), True
    viewer._ask()
    assert not viewer._quiet.isActive()
    _finish(viewer, 40)
    assert viewer._running is None and viewer._quiet.isActive()
    viewer._canvas.part_in_view = lambda _frame: ((0.7, 0.7, 0.9, 0.9), 1.0)
    viewer._ask()
    assert viewer._running is not None and not viewer._quiet.isActive()
    viewer._quiet.stop()


def test_one_print_of_the_whole_photo_at_a_time(viewer) -> None:
    viewer._whole_asked, got = _Signal(), []
    assert viewer.print_whole(6144, got.append)
    ((request, long_edge),) = viewer._whole_asked.sent
    assert request.view == (0.0, 0.0, 1.0, 1.0) and request.before is None and long_edge == 6144
    assert not viewer.print_whole(6144, got.append)
    viewer._on_whole("pixels")
    assert got == ["pixels"] and viewer.print_whole(6144, got.append)


def test_no_print_of_the_whole_photo_where_the_canvas_has_every_pixel(viewer) -> None:
    viewer._controller.state.original_res = (1066, 1600)
    assert not viewer.print_whole(6144, lambda _pixels: None)


@needs_gpu
def test_the_two_prints_of_a_comparison_keep_their_own_tones(sharp, photo) -> None:
    prints = [_config(exposure=dict(density=density)) for density in (0.8, 1.3)]
    for _ in range(3):  # the canvas shows the last ones while the next are drawn
        parts = [
            sharp.draw(_shown(photo, c), Source(photo), (0.3, 0.3, 0.6, 0.6), 1.0, lambda: False, i == 1) for i, c in enumerate(prints)
        ]
    assert parts[0].texture is not parts[1].texture
    for part, config in zip(parts, prints):
        x, y, w, h = part.rect
        assert np.abs(part.texture.readback()[..., :3] - _whole(sharp, photo, config)[y : y + h, x : x + w]).max() < 3 / 255


VERSIONS = tuple(replace(_config().exposure, density=density) for density in (1.0, 0.8, 1.2))


@needs_gpu
@pytest.mark.parametrize("turned", (dict(), dict(rotation=1), dict(fine_rotation=2.0, converge_v=0.1)), ids=("crop", "turned", "warped"))
def test_a_version_is_the_print_of_the_crop(sharp, photo, turned) -> None:
    config = _config(geometry=dict(crop_rect=CROP, **turned))
    whole = _whole(sharp, photo, config)
    small = _shown(negpy_core.resize_area(photo, (W // 4, H // 4)), config)
    of_the_scan = sharp.draw_version(replace(small, preview=Source(photo)), Source(photo), 4000, lambda: False)
    off = np.abs(of_the_scan.texture.readback()[..., :3] - whole)
    assert off.max() < 3 / 255 and off.mean() < 0.1 / 255, "never larger than the scan"
    part = sharp.draw_version(small, Source(photo), 400, lambda: False)
    assert max(part.rect[2:]) == pytest.approx(400, abs=1) and part.rect == part.crop
    first = _whole(sharp, small.preview.pixels, config)
    assert part.texture.readback()[..., :3].mean(axis=(0, 1)) == pytest.approx(first.mean(axis=(0, 1)), abs=0.01), "its tones"
    assert sharp.draw_version(small, Source(photo), 400, lambda: True) is None
    assert sharp._sides[3].frames
    sharp.rest()
    assert not sharp._sides[3].frames and sharp._sides[3].readings is None, "nothing stays after a round"


def _versions(photo, **display) -> tuple:
    config = _config(geometry=dict(crop_rect=CROP))
    shown = _shown(negpy_core.resize_area(photo, (W // 4, H // 4)), config)
    of = SharpRequest(("p",), shown, None, PreviewLoadTask("a.arw", "Adobe RGB", False), (0.0, 0.0, 1.0, 1.0), 1.0)
    worker, got = SharpViewWorker(), []
    worker._scan, worker._scan_of, worker.wanted = (("sig",), Source(photo)), of.load, of
    worker.version_ready.connect(lambda *a: got.append(a))
    return worker, VersionsRequest(of, VERSIONS, 400, display.get("display", ("Adobe RGB", None, None)), 7), got


@needs_gpu
def test_the_versions_come_one_by_one_in_the_colors_of_the_display(photo) -> None:
    worker, request, got = _versions(photo)
    other, in_srgb, got_srgb = _versions(photo, display=("sRGB", None, None))
    try:
        worker.versions, other.versions = request, in_srgb
        worker.draw_versions(request)
        other.draw_versions(in_srgb)
        assert [(number, exposure) for number, exposure, _ in got] == [(7, exposure) for exposure in VERSIONS]
        for _number, exposure, (picture, half) in got:
            config = replace(request.photo.shown.config, exposure=exposure)
            part = worker._view.draw_version(replace(request.photo.shown, config=config), Source(photo), 400, lambda: False)
            expected = ImageConverter.to_qimage(np.ascontiguousarray(part.texture.readback()[..., :3]), *request.display)
            assert (picture.width(), picture.height()) == part.rect[2:] and half.width() == picture.width() // 2
            for x, y in ((40, 40), (150, 200), (300, 100)):
                assert picture.pixelColor(x, y).getRgb() == pytest.approx(expected.pixelColor(x, y).getRgb(), abs=1)
        assert got[0][2][0].pixelColor(150, 200) != got_srgb[0][2][0].pixelColor(150, 200)
    finally:
        worker.destroy()
        other.destroy()


@needs_gpu
def test_a_newer_round_ends_the_versions_of_the_last(photo) -> None:
    worker, request, got = _versions(photo)
    try:
        worker.draw_versions(request)
        assert not got, "it is not wanted any more"
        worker.versions = request
        worker.version_ready.connect(lambda *_: setattr(worker, "versions", None))
        worker.draw_versions(request)
        assert len(got) == 1
    finally:
        worker.destroy()


def test_versions_are_asked_for_only_where_the_scan_has_more(viewer) -> None:
    viewer._versions_asked, state = _Signal(), viewer._controller.state
    _negative_view(state)  # the proof view covers it
    display = ("sRGB", None, None)
    viewer.print_versions(VERSIONS, 1600, display, 3)
    (request,) = viewer._versions_asked.sent[-1]
    assert viewer._worker.versions is request and viewer._worker.wanted is request.photo
    assert request.photo.shown.config is state.config and request.photo.shown.negative is None
    assert (request.exposures, request.long_edge, request.display, request.number) == (VERSIONS, 1600, display, 3)
    for ends in (viewer.drop_versions, viewer.leave):
        viewer._worker.versions = request
        ends()
        assert viewer._worker.versions is None
    viewer.load_task = request.photo.load
    state.original_res = (1066, 1600)
    viewer.print_versions(VERSIONS, 1600, display, 4)
    assert len(viewer._versions_asked.sent) == 1


@needs_gpu
def test_the_whole_photo_for_a_file(sharp, photo) -> None:
    config = _config(geometry=dict(crop_rect=CROP))
    pixels = sharp.draw_whole(_shown(photo, config), Source(photo), 4000)
    assert np.abs(pixels - _whole(sharp, photo, config)).max() < 3 / 255
    small = sharp.draw_whole(_shown(photo, config), Source(photo), 600)
    assert small.shape[1] == pytest.approx(600 * (CROP[2] - CROP[0]), abs=2)


@needs_gpu
def test_the_print_of_the_whole_photo_can_be_stopped(sharp, photo) -> None:
    config, asked = _config(), []
    with patch.object(sharp_view_module, "_PART_PIXELS", 3e4):
        assert sharp.draw_whole(_shown(photo, config), Source(photo), 4000, lambda: asked.append(1) or len(asked) > 3) is None
    assert len(asked) < 8
    worker, done = SharpViewWorker(), []
    worker.whole_ready.connect(done.append)
    with patch.object(worker, "_source") as read:
        worker.draw_whole(SharpRequest.__new__(SharpRequest), 4000)
    assert done == [None] and not read.called, "nor is the scan read for it"


@needs_gpu
@pytest.mark.parametrize("edge", [4000, 900])
def test_the_whole_photo_is_printed_in_pieces(sharp, photo, edge) -> None:
    """One print of 6144 px takes textures of 7 GB."""
    config = _config(geometry=dict(crop_rect=(0.5, 0.45, 0.95, 0.9), rotation=1), lab=dict(sharpen=0.8, sharpen_auto_masking=True))
    print_whole = lambda: sharp.draw_whole(_shown(photo, config), Source(photo), edge)  # noqa: E731
    one = print_whole()
    drawn: list = []
    draw = sharp.draw
    with patch.object(sharp_view_module, "_PART_PIXELS", 3e4), patch.object(sharp, "draw", lambda *a: drawn.append(draw(*a)) or drawn[-1]):
        pieces = print_whole()
    printed = [part.rect[2] * part.rect[3] for part in drawn if part is not None]
    assert len(printed) > 6 and max(printed) < 1.2 * 3e4 and None in drawn, "none for what the crop leaves out"
    assert np.abs(pieces - one).max() < 3 / 255
    assert not sharp._processor.engine_gpu._tex_cache, "its textures are gone"


@needs_gpu
def test_all_parts_of_a_view_are_printed_in_textures_of_one_size(sharp, photo) -> None:
    shown, sizes = _shown(photo, _config(geometry=dict(crop_rect=CROP))), set()
    engine = sharp._processor.engine_gpu
    print_ = engine.process_to_texture
    with patch.object(engine, "process_to_texture", lambda pixels, *a, **k: sizes.add(pixels.shape) or print_(pixels, *a, **k)):
        sharp._readings(sharp._sides[0], shown)
        sizes.clear()
        for left in (0.0, 0.12, 0.31, 0.5, 0.62, 0.8):
            sharp.draw(shown, Source(photo), (left, left, left + 0.2, left + 0.2), 1.0, lambda: False)
    assert len(sizes) == 1


@needs_gpu
def test_a_scan_that_was_too_large_is_printed_from_a_smaller_copy(sharp, photo) -> None:
    config, view = _config(), (0.3, 0.3, 0.6, 0.6)
    small = Source(negpy_core.resize_area(photo, (900, 600)), shrunk=0.75)
    for scale in (0.5, 0.75, 1.0):
        whole = sharp.draw(_shown(photo, config), Source(photo), view, min(scale, 0.75), lambda: False)
        part = sharp.draw(_shown(photo, config), small, view, scale, lambda: False)
        assert (part.frame, part.rect, part.scale) == (whole.frame, whole.rect, pytest.approx(whole.scale)), "no larger than it is"
        assert np.abs(part.texture.readback()[..., :3] - whole.texture.readback()[..., :3]).mean() < 1 / 255


@pytest.mark.parametrize("memory, edge", [(None, W), (6 * H * W * 12, W), (1.5 * H * W * 12, W / 2)])
def test_a_scan_takes_a_sixth_of_the_memory_at_most(photo, memory, edge) -> None:
    scan = Source(photo, np.ones((H, W), dtype=np.float32))
    with patch.object(worker_module, "total_system_memory_bytes", lambda: memory):
        kept = worker_module._fitting(scan)
    assert (kept.pixels.shape[1], kept.ir.shape) == (edge, kept.pixels.shape[:2]) and kept.shrunk == edge / W
    assert edge < W or kept is scan


@needs_gpu
def test_dust_removal_leaves_no_copy_between_its_steps(sharp, photo) -> None:
    """Each is as large as the scan."""
    spotted = (0.18 * (1.0 + np.random.default_rng(42).normal(0, 0.06, photo.shape))).astype(np.float32)
    spotted[40:43, 40:43] = spotted[320:322, 130:270] = 0.1  # a speck and a hair
    config = _config(retouch=dict(dust_remove=True))
    processor, repairs = sharp._repairs, []
    with patch.object(processor, "_slow_step", repairs.append):
        first, _key = sharp._repaired(sharp._sides[0], _shown(spotted, config), Source(spotted))
        assert processor._hair_cache._entries and not processor._luma_cache._entries
        steps = len(repairs)
        assert steps == 2, "specks and hairs"
        stroke = replace(config, retouch=replace(config.retouch, manual_heal_strokes=[([[0.7, 0.7]], 8.0, 0.0, 0.0)]))
        second, _key = sharp._repaired(sharp._sides[0], _shown(spotted, stroke), Source(spotted))
    assert len(repairs) == steps + 1, "a stroke starts from the last step"
    assert not np.array_equal(first, second)


def _write(path, pixels, ir=None) -> str:
    planes = pixels if ir is None else np.dstack([pixels, ir])
    extra = {} if ir is None else {"extrasamples": ["unspecified"]}
    tifffile.imwrite(path, (np.clip(planes, 0, 1) * 65535).astype(np.uint16), photometric="rgb", **extra)
    return str(path)


def _assembled(kind, photo, folder) -> tuple:
    """(load task, edit) of a photo that is more than one plain decode."""
    if kind == "infrared":
        ir = np.full((H, W), 0.8, dtype=np.float32)
        dusty = photo.copy()
        ir[300:312, 500:512], dusty[300:312, 500:512] = 0.05, 0.9
        return PreviewLoadTask(_write(folder / "ir.tif", dusty, ir), "Adobe RGB", False), dict(retouch=dict(ir_dust_remove=True))
    if kind == "rgb":
        red, green, blue = (_write(folder / f"{name}.tif", photo) for name in "rgb")
        parts = RgbScanConfig(enabled=True, green_path=green, blue_path=blue, align=False)
        return PreviewLoadTask(red, "Adobe RGB", False, rgbscan=parts), dict(rgbscan=vars(parts))
    if kind == "stitch":
        left, right = _write(folder / "a.tif", photo[:, :800]), _write(folder / "b.tif", photo[:, 400:])
        parts = StitchConfig(
            stitch_enabled=True,
            stitch_paths=(right,),
            stitch_transforms=((1.0, 0.0, 0.0, 0.0, 1.0, 0.0), (1.0, 0.0, 400.0, 0.0, 1.0, 0.0)),
            stitch_canvas=(W, H),
            stitch_sizes=((800, H), (800, H)),
        )
        return PreviewLoadTask(left, "Adobe RGB", False, stitch=parts), dict(stitch=vars(parts))
    dark, light = _write(folder / "dark.tif", photo), _write(folder / "light.tif", photo * 2)
    parts = HdrConfig(hdr_enabled=True, hdr_paths=(light,), hdr_ratios=(1.0, 2.0), hdr_align=False)
    return PreviewLoadTask(dark, "Adobe RGB", False, hdr=parts), dict(hdr=vars(parts))


@needs_gpu
@pytest.mark.parametrize("kind", ["infrared", "rgb", "stitch", "hdr"])
def test_an_assembled_photo_is_as_sharp_as_a_plain_one(kind, photo, tmp_path) -> None:
    load, fields = _assembled(kind, photo, tmp_path)
    config = _config(**fields)
    with patch.object(APP_CONFIG, "preview_render_size", 400):
        pixels, _dims, meta = load_preview_task(PreviewManager(), load, lambda: False)
    h, w = pixels.shape[:2]
    assert w <= W / 2
    preview = Source(pixels, meta.get("ir_preview"), meta.get("detect_preview"))
    shown = PhotoPrint("p", config, preview, float(w))
    worker, got = SharpViewWorker(), []
    worker.finished.connect(lambda _request, parts: got.append(parts))
    worker.wanted = request = SharpRequest(("p", config, None), shown, None, load, (0.0, 0.0, 1.0, 1.0), 1.0)
    try:
        worker.draw(request)
        assert got[0] is not None and got[0][0].rect == (0, 0, W, H)
        sharp = got[0][0].texture.readback()[..., :3]
        soft = worker._view._processor.run_pipeline(
            pixels, config, "p", float(w), False, ir_buffer=preview.ir, detect_buffer=preview.detect
        )[0]
        soft = soft.readback()[..., :3].copy()
    finally:
        worker.destroy()
    small = negpy_core.resize_area(np.ascontiguousarray(sharp), (w, h))
    assert np.abs(small - soft).mean() < 1.5 / 255, "the tones and the place of the print it lies on"

    def grain(pixels) -> float:
        return float(np.abs(np.diff(pixels.mean(2), axis=1)).mean())

    assert grain(sharp) > 1.5 * grain(soft) * w / W
    if kind == "infrared":
        assert preview.ir is not None and sharp[300:312, 500:512].min() > 0.2, "dust prints black"


def _loading_worker(loads, **meta) -> SharpViewWorker:
    """A worker whose decodes give a small photo with `meta`, and are listed in `loads`."""
    worker = SharpViewWorker()

    def load(_previews, task, _stale):
        loads.append((task, getattr(threading.current_thread(), "_negpy_background", False)))
        return np.zeros((8, 12, 3), dtype=np.float32), (8, 12), {"ir_preview": np.ones((8, 12), dtype=np.float32), **meta}

    worker._load = patch.object(worker_module, "load_preview_task", load)
    return worker


def _request_for(load) -> SharpRequest:
    return SharpRequest(("p", None, None), None, None, load, (0.0, 0.0, 1.0, 1.0), 1.0)


def test_the_scan_is_decoded_again_only_where_it_is_another(tmp_path) -> None:
    plain = PreviewLoadTask(str(tmp_path / "a.tif"), "Adobe RGB", False, file_hash="1")
    loads: list = []
    worker = _loading_worker(loads)
    others = [
        replace(plain, stitch=StitchConfig(stitch_enabled=True, stitch_paths=("b.tif",))),
        replace(plain, hdr=HdrConfig(hdr_enabled=True, hdr_paths=("b.tif",))),
        replace(plain, flatfield_profile_id="lens"),
        replace(plain, file_hash="2"),
    ]
    in_turn = [load for other in others for load in (other, plain)]
    with worker._load:
        for load in (plain, replace(plain, generation=1), *in_turn):
            worker.wanted = _request_for(load)
            assert worker._source(worker.wanted) is worker._source(worker.wanted)
        assert len(loads) == 1 + len(in_turn), "a second load of the same photo keeps it"
        assert all(background for _task, background in loads), "three shots of one photo decode one by one"
        assert not threading.current_thread()._negpy_background
        with patch.object(worker_module, "camera_ir_token", lambda *_paths: "infrared"):
            worker._source(_request_for(replace(plain, generation=2)))
        assert len(loads) == 2 + len(in_turn), "an infrared shot came with it"


@pytest.mark.parametrize("status", ["", "cleaned", "missing"])
def test_no_infrared_repair_on_top_of_ice(tmp_path, status) -> None:
    worker = _loading_worker([], ice_status=status)
    with worker._load:
        worker.wanted = request = _request_for(PreviewLoadTask(str(tmp_path / "a.tif"), "Adobe RGB", False))
        assert (worker._source(request).ir is None) == bool(status)


@needs_gpu
def test_nothing_of_a_photo_is_kept_once_it_is_forgotten(sharp, photo) -> None:
    repairs = dict(
        manual_heal_strokes=[([(0.3, 0.6)], 10.0, 0.0, 0.0)],
        scratch_lines=[(0.1, 0.5, 0.9, 0.5, 4.0)],
        clone_strokes=[([(0.5, 0.5)], 9.0, 0.1, 0.0, 1.0, 0.5, 1)],
    )
    scan = photo.copy()
    held = weakref.ref(scan)
    assert sharp.draw(
        _shown(photo, _config(retouch=repairs, lab=dict(grain_reduction=0.5))), Source(scan), (0.2, 0.2, 0.5, 0.5), 1.0, lambda: False
    )
    sharp.forget()
    del scan
    gc.collect()
    assert held() is None
    for processor in (sharp._processor, sharp._repairs):
        large = [name for name, value in vars(processor).items() if isinstance(value, np.ndarray) and value.size >= photo.size]
        assert not large
        assert not any(c._entries for c in vars(processor).values() if hasattr(c, "_entries"))


@needs_gpu
@pytest.mark.parametrize("change", ["targets", "camera colors"])
def test_a_print_of_the_same_edit_is_measured_again(sharp, photo, change) -> None:
    shown = replace(
        _shown(photo, _config(ProcessMode.E6)), cam_xyz=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], camera_wb=[1.0, 1.0, 1.0, 0.0]
    )
    side = sharp._sides[0]
    before = sharp._readings(side, shown)
    assert sharp._readings(side, shown) is before
    if change == "targets":
        with patch.object(exposure_models, "TARGETS_REVISION", exposure_models.TARGETS_REVISION + 1):
            assert sharp._readings(side, shown) is not before
    else:
        assert sharp._readings(side, replace(shown, camera_wb=[2.0, 1.0, 1.5, 0.0])) is not before


@needs_gpu
def test_auto_masking_holds_for_the_whole_print(sharp, photo) -> None:
    """Each part has grain of its own, but they are sharpened alike."""
    uneven = photo * (1.0 + 0.5 * np.random.default_rng(2).random((H, W, 1), dtype=np.float32) * (np.arange(W) > W / 2)[None, :, None])
    config = _config(lab=dict(sharpen=1.0, sharpen_auto_masking=True))
    whole = _whole(sharp, uneven, config)
    for view in ((0.05, 0.3, 0.3, 0.55), (0.7, 0.3, 0.95, 0.55)):
        part = sharp.draw(_shown(uneven, config), Source(uneven), view, 1.0, lambda: False)
        x, y, w, h = part.rect
        assert np.abs(part.texture.readback()[..., :3] - whole[y : y + h, x : x + w]).max() < 3 / 255
    (masking,) = sharp._sides[0].maskings.values()
    assert 0.0 < masking < 1.0


def _scratched(rows: dict, seed: int = 4) -> tuple:
    """A scan with scratches three pixels wide, {row: strength}, and its preview."""
    scan = (0.4 + np.random.default_rng(seed).normal(0, 0.01, (1800, 2700, 3))).astype(np.float32)
    for row, strength in rows.items():
        scan[row - 1 : row + 2] *= strength
    return scan, negpy_core.resize_area(np.ascontiguousarray(scan), (450, 300))


def _finder(preview, scan) -> SimpleNamespace:
    """The controller as `find_scratch` needs it. `scan`: what the sharp view holds."""
    state = AppState()
    state.preview_raw, state.original_res = preview, (1800, 2700)
    return SimpleNamespace(state=state, sharp_viewer=SimpleNamespace(scan=lambda: scan))


def test_a_scratch_is_traced_on_the_scan() -> None:
    """A pixel of the preview is six of the scan, and a scratch can have three."""
    row = 1662
    scan, small = _scratched({row: 0.75})
    rough = AppController.find_scratch(_finder(small, None), 0.5, row / 1799)
    assert abs(rough[1] * 1799 - row) < 6, "nothing holds the scan yet"
    for click in (row, row - 45):  # the second is too far off for the scan's own search
        line = AppController.find_scratch(_finder(small, scan), 0.5, click / 1799)
        assert abs(line[1] * 1799 - row) < 1 and abs(line[3] * 1799 - row) < 1
    clean, _ = _scratched({})
    assert AppController.find_scratch(_finder(small, clean), 0.5, row / 1799) == rough, "none there"

    broad = (0.4 + np.random.default_rng(4).normal(0, 0.01, (1800, 2700, 3))).astype(np.float32)
    broad[1662:1668] *= 0.75  # one row of the smaller copy
    _x, y, *_ = trace_scratch(negpy_core.resize_area(broad, (450, 300)), 0.5, 1664.5 / 1799, 0.5, broad.shape[:2])
    assert y * 1799 == pytest.approx(1664.5, abs=0.5)


@pytest.mark.parametrize("gap", (30, 60))
def test_the_scratch_that_was_clicked_is_the_one_found(gap) -> None:
    """On the preview the stronger one beside it is no further away than a careless click."""
    scan, small = _scratched({900: 0.6, 900 + gap: 0.85})
    for row in (900, 900 + gap):
        line = AppController.find_scratch(_finder(small, scan), 0.5, row / 1799)
        assert abs(line[1] * 1799 - row) < 1.5


@pytest.mark.parametrize("off", (-24, -16, 0, 16, 24))
def test_a_click_beside_a_broad_scratch_finds_it(off) -> None:
    """On the scan a line of the other sign runs beside it, and it is closer to the click."""
    scan = (0.4 + np.random.default_rng(4).normal(0, 0.01, (1800, 2700, 3))).astype(np.float32)
    scan[893:909] *= 0.8
    small = negpy_core.resize_area(np.ascontiguousarray(scan), (450, 300))
    line = AppController.find_scratch(_finder(small, scan), 0.5, (900.5 + off) / 1799)
    assert abs(line[1] * 1799 - 900.5) < 8, "in the scratch"


def test_a_strong_scratch_beside_one_of_the_other_sign_is_no_side_line_of_it() -> None:
    line = (0.2, 899.5 / 1799, 0.8, 899.5 / 1799, 4.0)  # what the preview found: the weaker one
    scan, _ = _scratched({900: 0.93, 924: 1.35})
    found = refine_scratch(scan, line, 0.5, 924 / 1799, 0.5, scan.shape[:2], 12.0)
    assert abs(found[1] * 1799 - 924) < 1.5


def test_only_a_click_searches_the_scan_for_what_the_preview_lacks() -> None:
    row = 900
    scan, _ = _scratched({row: 0.75})
    _, clean = _scratched({})
    finder = _finder(clean, scan)
    assert AppController.find_scratch(finder, 0.5, row / 1799) is None, "under the pointer, which rests everywhere"
    assert abs(AppController.find_scratch(finder, 0.5, row / 1799, clicked=True)[1] * 1799 - row) < 1.5


def test_the_scan_is_lent_only_for_the_photo_it_is_of(viewer) -> None:
    pixels, worker = np.zeros((4, 6, 3), np.float32), SharpViewWorker()
    viewer._worker = None
    assert viewer.scan() is None
    viewer._worker = worker
    assert viewer.scan() is None
    worker._scan, worker._scan_of = (("sig",), Source(pixels)), viewer.load_task
    assert viewer.scan() is pixels
    viewer.load_task = replace(viewer.load_task, file_path="b.arw")
    assert viewer.scan() is None
    worker.forget()
    viewer.load_task = None
    assert viewer.scan() is None


def test_a_scan_is_known_by_its_picture(photo) -> None:
    small = negpy_core.resize_area(np.ascontiguousarray(photo), (W // 4, H // 4))
    assert worker_module._alike(small, photo)
    assert worker_module._alike(small[1:-2, 2:-1], photo), "the preview of a half frame can end some pixels off"
    assert worker_module._alike(np.zeros_like(small), np.zeros_like(photo)), "a black frame"
    unlit = np.abs(np.random.default_rng(1).normal(0, 1e-4, (2, 16, 24, 3))).astype(np.float32)
    assert worker_module._alike(*unlit), "a frame without light is only noise"
    assert not worker_module._alike(small, np.ascontiguousarray(photo[:, ::-1])), "another one of the same size"
    assert not worker_module._alike(small, np.ascontiguousarray(photo.transpose(1, 0, 2)))


def test_another_scan_under_the_same_name_is_read_only_once(photo) -> None:
    """The file was scanned again while the photo is open. Every edit would decode it for nothing."""
    worker, read, other = SharpViewWorker(), [], np.ascontiguousarray(photo[:, ::-1])
    config, load = _config(), PreviewLoadTask("a.arw", "Adobe RGB", False)
    request = SharpRequest(("photo", config, None), _shown(photo, config), None, load, (0.0, 0.0, 1.0, 1.0), 1.0)

    def decode(_previews, _load, _stale):
        read.append(True)
        return other, None, {}

    worker.wanted = request
    with patch.object(worker_module, "load_preview_task", decode), patch.object(worker_module, "camera_ir_token", lambda *_: ""):
        for _ in range(3):
            with pytest.raises(ValueError):
                worker._source(request)
        assert len(read) == 1 and worker.scan_of(load) is None
        worker.forget()
        other = photo
        assert worker._source(request) is not None and len(read) == 2, "once the photo is opened again"


def test_a_scan_that_fills_the_memory_is_not_read_for_every_edit(tmp_path) -> None:
    stitch = StitchConfig(stitch_enabled=True, stitch_paths=("b.tif", "c.tif"), stitch_canvas=(20000, 10000))
    load = PreviewLoadTask(str(tmp_path / "a.tif"), "Adobe RGB", False, stitch=stitch)
    loads: list = []
    worker = _loading_worker(loads)
    worker.wanted = _request_for(load)
    for gigabytes, read in ((16, 0), (64, 1)):
        worker.forget()
        with worker._load, patch.object(worker_module, "total_system_memory_bytes", lambda: gigabytes * 2**30):
            if read:
                assert worker._source(worker.wanted) is not None
            else:
                with pytest.raises(ValueError, match="memory"):
                    worker._source(worker.wanted)
        assert len(loads) == read

    worker.wanted = _request_for(PreviewLoadTask(str(tmp_path / "d.tif"), "Adobe RGB", False))
    tries = []

    def decode(*_):
        tries.append(True)
        raise MemoryError

    with patch.object(worker_module, "load_preview_task", decode):
        for error in (MemoryError, ValueError, ValueError):
            with pytest.raises(error):
                worker._source(worker.wanted)
    assert len(tries) == 1


@pytest.mark.parametrize("rotation", range(4))
@pytest.mark.parametrize("flips", ((False, False), (True, False), (False, True), (True, True)))
def test_a_window_is_cut_from_the_photo_before_it_is_turned(rotation, flips) -> None:
    photo = np.random.default_rng(3).random((30, 50, 3), dtype=np.float32)
    g = _config(geometry=dict(rotation=rotation, flip_horizontal=flips[0], flip_vertical=flips[1])).geometry
    turned = apply_geometry_orientation(photo, g.rotation, *flips)
    x, y, w, h = 4, 7, 11, 9
    px, py, pw, ph = sharp_view_module._unturned((x, y, w, h), g, photo.shape[:2])
    part = apply_geometry_orientation(np.ascontiguousarray(photo[py : py + ph, px : px + pw]), g.rotation, *flips)
    assert np.array_equal(part, turned[y : y + h, x : x + w])


@needs_gpu
def test_one_more_stroke_is_repaired_alone(sharp, photo) -> None:
    """The preview is repaired as well, with the same strokes, and must not take the place of the scan's."""
    strokes = [([(0.3 + 0.05 * i, 0.4)], 8.0, 0.0, 0.0, 1) for i in range(4)]
    small = negpy_core.resize_area(np.ascontiguousarray(photo), (W // 2, H // 2))
    seen = []

    def heal(img, todo, **kw):
        seen.append((img.shape[:2], len(todo)))
        return apply_heal_strokes(img, todo, **kw)

    with patch("negpy.services.rendering.image_processor.apply_heal_strokes", heal):
        for count in (3, 4):
            config = _config(retouch=dict(manual_heal_strokes=strokes[:count]))
            assert sharp.draw(_shown(small, config), Source(photo), (0.2, 0.2, 0.6, 0.6), 1.0, lambda: False) is not None
    assert [todo for shape, todo in seen if shape == (H, W)] == [3, 1]


@needs_gpu
def test_a_computer_with_little_memory_keeps_no_steps_of_the_repairs(sharp, photo) -> None:
    config = _config(
        retouch=dict(
            manual_heal_strokes=[([(0.4, 0.4)], 8.0, 0.0, 0.0, 1)],
            clone_strokes=[([(0.5, 0.5)], 12.0, 0.1, 0.0, 1.0, 0.5, True)],
            scratch_lines=[(0.0, 0.5, 1.0, 0.5, 4.0)],
        ),
        lab=dict(grain_reduction=0.5),
    )
    prints = []
    for memory in (None, photo.nbytes):
        sharp.forget()
        with patch.object(sharp_view_module, "total_system_memory_bytes", lambda memory=memory: memory):
            part = sharp.draw(_shown(photo, config), Source(photo), (0.3, 0.3, 0.7, 0.7), 1.0, lambda: False)
        prints.append(part.texture.readback())
        held = vars(sharp._repairs)
        kept = [held[name] for name in ("_manual_inc_out", "_manual_inc_lined", "_clone_out", "_grain_cache") if held[name] is not None]
        kept += [entry for name in ("_hair_cache", "_luma_cache", "_ir_recon_cache", "_manual_cache") for entry in held[name]._entries]
        assert bool(kept) is (memory is None)
    np.testing.assert_array_equal(*prints)


def test_a_repair_is_found_between_two_edits(viewer) -> None:
    """Where the print shows it, on a photo that is turned."""
    st = viewer._controller.state
    grid = CoordinateMapping.create_uv_grid(638, 957, 1, 0.0)
    st.last_metrics["uv_grid"] = grid
    base = _config()
    healed = replace(base, retouch=replace(base.retouch, manual_heal_strokes=[([(0.3, 0.6)], 10.0, 0.0, 0.0, 1)], manual_dust_size=9))
    ((left, top, right, bottom),) = viewer.repaired_since(("photo", base), ("photo", healed))
    x, y = CoordinateMapping.map_raw_to_viewport(0.3, 0.6, grid)
    assert left < x < right and top < y < bottom
    assert (right - left) * 6376 > 10 * 9568 / 1600 and right - left < 0.05, "past its edge, and not much"
    assert viewer.repaired_since(("photo", healed), ("photo", base)) == [(left, top, right, bottom)], "taken back"

    assert viewer.repaired_since(("another", base), ("photo", healed)) is None
    brighter = replace(healed, exposure=replace(healed.exposure, density=0.7))
    assert viewer.repaired_since(("photo", base), ("photo", brighter)) is None
    many = replace(base, retouch=replace(base.retouch, manual_heal_strokes=[([(0.01 * i, 0.5)], 6.0, 0.0, 0.0, 1) for i in range(50)]))
    assert viewer.repaired_since(("photo", base), ("photo", many)) is None
    assert viewer.repaired_since(None, ("photo", base)) is None
    assert viewer.repaired_since(("photo", None), ("photo", base)) is None, "a comparison was held"
    assert viewer.repaired_since(("photo", base), ("photo", None)) is None


def test_the_strokes_between_two_edits() -> None:
    base = _config().retouch
    kinds = {
        "manual_dust_spots": ((0.2, 0.3, 6.0), [(0.2, 0.3)]),
        "manual_heal_strokes": (([(0.1, 0.1), (0.2, 0.1)], 8.0, 0.0, 0.0, 1), [(0.1, 0.1), (0.2, 0.1)]),
        "scratch_lines": ((0.5, 0.0, 0.5, 1.0, 3.0), [(0.5, 0.0), (0.5, 1.0)]),
        "clone_strokes": (([(0.4, 0.4)], 12.0, 0.1, 0.0, 1.0, 0.5, True), [(0.4, 0.4)]),
    }
    for name, (stroke, points) in kinds.items():
        ((found, width),) = repairs_between(base, replace(base, **{name: [stroke]}))
        assert [tuple(p) for p in found] == points and width >= 6.0
        reread = json.loads(json.dumps([stroke]))
        assert repairs_between(replace(base, **{name: [stroke]}), replace(base, **{name: reread})) == [], "lists for tuples"
    assert repairs_between(base, replace(base, dust_remove=not base.dust_remove)) is None
    assert repairs_between(base, replace(base, dust_exclusion_strokes=[([(0.4, 0.4)], 12.0)])) is None


@needs_gpu
@pytest.mark.parametrize("turned", (False, True))
def test_masks_are_as_sharp_as_in_the_whole_print(sharp, turned) -> None:
    """On a photo larger than the maps of a wide feather."""
    h, w = 2200, 3300
    hard, narrow = replace(DODGE, feather=0.0), replace(DODGE, feather=0.003, stops=-0.5, invert=True)
    card = LocalMask(vertices=((0.4, 0.4), (0.44, 0.42)), stops=0.5, shape=MaskShape.GRADIENT)
    warp = dict(fine_rotation=2.0, converge_v=0.1) if turned else {}
    config = _config(geometry=warp, local=dict(masks=(hard, narrow, card, replace(DODGE, feather=0.03, key=MaskKey.SHADOWS))))
    g = config.geometry
    whole = compute_local_maps(config.local, h, w, (h, w), fine_rotation=g.fine_rotation, converge_v=g.converge_v)
    for x, y, tw, th in ((1000, 600, 500, 400), (0, 0, 700, 700), (w - 900, h - 1000, 900, 1000)):
        maps = sharp._masks(SimpleNamespace(maps=None), config, (h, w), (h, w), (x, y, tw, th))
        off = np.abs(maps - whole[y : y + th, x : x + tw])
        assert maps.shape == (th, tw, whole.shape[2]) and (off > 0.02).mean() < 0.002


def test_a_feather_reaches_into_a_part_that_ends_beside_it() -> None:
    h, w = 1100, 1650
    local = _config(local=dict(masks=(replace(DODGE, feather=0.01),))).local
    whole = compute_local_maps(local, h, w, (h, w))
    x = int(np.argmax(whole[450, :, 0] > 0.5)) + 3
    maps = compute_local_maps(local, h, w, (h, w), window=(x, 400, 200, 100))
    assert np.abs(maps - whole[400:500, x : x + 200]).max() < 0.03


def test_a_warp_read_from_a_smaller_photo_has_the_same_place(photo) -> None:
    """A tilted photo is shrunk first, so that the warp reads no more than it needs."""
    geometry = replace(_config().geometry, fine_rotation=3.0, converge_v=0.2, distortion_k1=0.05)
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    blurred = np.stack([np.sin(x / 40.0), np.cos(y / 30.0), np.sin((x + y) / 50.0)], axis=2) * 0.4 + 0.5
    half = blurred.reshape(H // 2, 2, W // 2, 2, 3).mean(axis=(1, 3))
    rect = (300, 200, 700, 500)
    large, small = warp_window(blurred, geometry, rect), warp_window(half, geometry, rect, frame=(H, W))
    assert small.shape == large.shape and np.abs(small - large).mean() < 0.004
    assert np.array_equal(warp_window(photo, geometry, rect, frame=(H, W)), warp_window(photo, geometry, rect))
