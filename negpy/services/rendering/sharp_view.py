"""The visible part of a photo at the pixels of the screen. The canvas shows a print of the small preview, and this
prints the part in view from the whole scan, with the readings of that preview, so its tones match. Flat Scan and the
Negative view get their parts from the CPU, which draws their small pictures too."""

import math
import struct
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, Optional, Tuple

import negpy_core
import numpy as np
import wgpu  # type: ignore

from negpy.domain.models import WorkspaceConfig
from negpy.features.exposure import models as exposure_models
from negpy.features.exposure.models import RenderIntent
from negpy.features.flatfield.logic import flatfield_token
from negpy.features.geometry.logic import apply_geometry_orientation, crop_roi, is_warped, warp_window
from negpy.features.geometry.models import GeometryConfig
from negpy.features.lab.grain import FULL_SIZE_SHARE
from negpy.features.lab.logic import effective_masking, masking_from_histogram
from negpy.features.local.logic import compute_local_maps
from negpy.features.local.models import MaskShape
from negpy.features.process.capture_color import lightbox_view
from negpy.features.process.fade import with_fade_crossover, with_fade_white
from negpy.features.process.path import RenderPath, render_path
from negpy.features.process.sensor import sensor_token
from negpy.features.exposure.bw_filter import printed_local
from negpy.infrastructure.gpu.resources import GPUTexture, UploadedPicture
from negpy.kernel.system.config import APP_CONFIG, render_scale_factor
from negpy.kernel.system.memory import total_system_memory_bytes
from negpy.services.rendering.display_reader import DisplayReader
from negpy.services.rendering.engine import flat_part
from negpy.services.rendering.gpu_engine import TILE_HALO, _effect_reach
from negpy.services.rendering.image_processor import ImageProcessor, _bake_keys, _resolve_armed_autocrop

Rect = Tuple[int, int, int, int]  # x, y, width, height
_MAX_HALO = 512  # as in a tiled export
_SEAM, _CUT = 3, 2  # px
_FRAMES = 2  # sizes of the photo kept: of the view, and of the print below it
_WARP_FROM = 1.2  # times the size of a turned or tilted photo is what it is read from
_SAMPLES, _SAMPLE = 5, 256  # in a row and in a column, and their size in px
_NARROW_FEATHER = 32.0  # px, a mask with less is drawn for each part at its own size
_PART_PIXELS = 2.5e6  # of one part at most: the canvas waits for the GPU while it prints


MEMORY_SHARE = 1 / 6  # of the computer's memory that the scan, with the repaired copies of it, may take


def _holds(scan: "Source", config: WorkspaceConfig, gain_slices: tuple) -> bool:
    """Whether the memory has room for a copy of the scan from every step of its repairs."""
    r, memory = config.retouch, total_system_memory_bytes()
    corrected = gain_slices or flatfield_token(config.flatfield) or sensor_token(config.process)
    steps = corrected, scan.ir is not None, r.dust_remove, r.scratch_lines, r.manual_heal_strokes or r.manual_dust_spots, r.clone_strokes
    copies = 1 + sum(map(bool, (*steps, config.lab.grain_reduction > 0.0)))
    return memory is None or copies * scan.pixels.nbytes <= memory * MEMORY_SHARE


def _unturned(window: Rect, g: GeometryConfig, shape: Tuple[int, int]) -> Rect:
    """Where a `window` of the turned photo lies on the photo of `shape` (h, w)."""
    x, y, w, h = window
    turns = g.rotation % 4
    photo_h, photo_w = shape if turns % 2 == 0 else shape[::-1]
    if g.flip_vertical:
        y = photo_h - y - h
    if g.flip_horizontal:
        x = photo_w - x - w
    for _ in range(turns):  # back from np.rot90
        photo_h, photo_w = photo_w, photo_h
        x, y, w, h = photo_w - y - h, x, h, w
    return x, y, w, h


def split(width: float, height: float) -> Tuple[int, int]:
    """The columns and rows that so many pixels are printed in."""
    columns = rows = 1
    while width * height > _PART_PIXELS * columns * rows:
        if width / columns > height / rows:
            columns += 1
        else:
            rows += 1
    return columns, rows


def print_times(size: Tuple[int, int], scan: Tuple[int, int], preview: int) -> int:
    """How many times its `size` on the screen the photo is printed. A print smaller than that of the `preview`, whose
    long edge this is, has other tones: it averages more of the film's light before the light becomes a tone."""
    return max(1, min(math.ceil(preview / max(size)), scan[0] // size[0], scan[1] // size[1]))


@dataclass(frozen=True)
class Source:
    """One decode of the photo with what a render reads beside it."""

    pixels: np.ndarray
    ir: Optional[np.ndarray] = None
    detect: Optional[np.ndarray] = None
    orientation: int = 1
    shrunk: float = 1.0  # its size over that of the scan, where the memory does not hold all of it


@dataclass(frozen=True)
class PhotoPrint:
    """The settled picture on the canvas: what it was made from, and with which edit."""

    photo: str
    config: WorkspaceConfig
    preview: Source
    size_ref: float
    cam_xyz: Optional[list] = None
    camera_wb: Optional[list] = None
    film_base: Optional[tuple] = None
    gain_slices: tuple = ()
    negative: Optional[tuple] = None  # (matrix, level) of `lightbox_view`, where the canvas shows the Negative view

    @property
    def flat(self) -> bool:
        return self.negative is None and self.config.exposure.render_intent == RenderIntent.FLAT

    @property
    def by_cpu(self) -> bool:
        return self.negative is not None or self.flat


@dataclass(frozen=True)
class SharpPart:
    """A printed part: `rect` in the pixels of the turned photo of `frame` (width, height), cropped to `crop`."""

    texture: Any
    frame: Tuple[int, int]
    rect: Rect
    crop: Rect
    scale: float  # its pixels per scan pixel

    @property
    def cut(self) -> Tuple[int, int, int, int]:
        """The pixels left out at each edge (left, top, right, bottom) where another part goes on: enlarged, the
        outermost ones lack their neighbors."""
        (x, y, w, h), (cx, cy, cw, ch) = self.rect, self.crop
        left, top, right, bottom = x > cx, y > cy, x + w < cx + cw, y + h < cy + ch
        return _CUT * left, _CUT * top, _CUT * right, _CUT * bottom


@dataclass(frozen=True)
class _Readings:
    """What the preview's print measured and the part has to share."""

    settings: WorkspaceConfig
    metrics: dict
    clahe: Optional[np.ndarray] = None
    contrast_mask: Optional[tuple] = None  # plane, centre
    diffusion: Optional[np.ndarray] = None


def _ints(rect: Tuple[int, int, int, int]) -> Rect:
    y1, y2, x1, x2 = rect
    return x1, y1, x2 - x1, y2 - y1


class _Side:
    """What stays between the parts of one picture: the print, the other print of a comparison, the view that the CPU
    draws in place of the print, or the versions for the proof view. The print's repairs stay under that view."""

    def __init__(self) -> None:
        self.readings: Optional[Tuple[tuple, _Readings]] = None
        self.repaired: Optional[Tuple[tuple, np.ndarray]] = None
        self.frames: Dict[tuple, np.ndarray] = {}
        self.maps: Optional[Tuple[tuple, np.ndarray]] = None
        self.maskings: Dict[tuple, float] = {}  # Auto Masking for the whole print of `readings`, by its size


class SharpView:
    """Prints parts of one photo at a time. Not thread-safe: one worker owns it."""

    def __init__(self) -> None:
        self._processor = ImageProcessor()
        # Repairs the scan. One that also repaired the preview would start from the first stroke for every new one.
        self._repairs = ImageProcessor(use_gpu=False)
        self._sides = _Side(), _Side(), _Side(), _Side()

    def forget(self) -> None:
        """Let go of the photo."""
        self._sides = _Side(), _Side(), _Side(), _Side()
        for processor in (self._processor, self._repairs):
            processor.release_photo()
        self._processor.cleanup()

    def rest(self) -> None:
        """Let go of the textures that a print is made in, and of what the versions for the proof view were made from."""
        self._sides = *self._sides[:3], _Side()
        self._processor.cleanup(release_source_cache=False, collect=False)

    def keep(self, before: bool, by_cpu: bool) -> None:
        """Let go of the other print of a comparison, and of the view that the CPU draws, unless they are shown."""
        printed, other, view, version = self._sides
        self._sides = printed, other if before else _Side(), view if by_cpu else _Side(), version

    def destroy(self) -> None:
        self.forget()
        self._processor.destroy_all()

    def draw(
        self,
        shown: PhotoPrint,
        scan: Source,
        view: Tuple[float, float, float, float],
        scale: float,
        cancelled: Callable[[], bool],
        before: bool = False,
    ) -> Optional[SharpPart]:
        """The part `view` (left, top, right, bottom of the turned photo, 0..1) at `scale` pixels per scan pixel, at
        most 1. None when there is nothing to draw, or once `cancelled`. `before`: the other print of a comparison."""
        return self._draw(self._sides[2 if shown.by_cpu else before], shown, scan, view, scale, cancelled)

    def draw_version(self, shown: PhotoPrint, scan: Source, long_edge: int, cancelled: Callable[[], bool]) -> Optional[SharpPart]:
        """All of a print for the proof view, without its paper border and at most `long_edge` long."""
        side = self._sides[3]
        readings = self._readings(side, shown) if self.can_print() else None
        if readings is None:
            return None
        geometry = readings.settings.geometry
        h, w = scan.pixels.shape[:2] if geometry.rotation % 2 == 0 else scan.pixels.shape[1::-1]
        y1, y2, x1, x2 = crop_roi(geometry, (h, w), render_scale_factor((h, w))) or (0, h, 0, w)
        scale = min(1.0, long_edge / max(x2 - x1, y2 - y1)) * scan.shrunk
        return self._draw(side, shown, scan, (x1 / w, y1 / h, x2 / w, y2 / h), scale, cancelled)

    def can_print(self) -> bool:
        engine = self._processor.engine_gpu
        return engine is not None and engine.gpu.is_available

    def reader(self, lut: Optional[np.ndarray]) -> DisplayReader:
        """Reads the parts back in the colors of the display."""
        assert self._processor.engine_gpu is not None
        return DisplayReader(self._processor.engine_gpu, lut)

    def _draw(
        self,
        side: _Side,
        shown: PhotoPrint,
        scan: Source,
        view: Tuple[float, float, float, float],
        scale: float,
        cancelled: Callable[[], bool],
    ) -> Optional[SharpPart]:
        if not self.can_print():
            return None
        if shown.negative is not None:
            readings = _Readings(shown.config, {})
            photo, key = scan.pixels, ("negative", id(scan.pixels))
        else:
            measured = self._readings(side, shown)
            if measured is None or cancelled():
                return None
            readings = measured
            photo, key = self._repaired(side, shown, scan)
            if cancelled():
                return None

        settings = readings.settings
        geometry = settings.geometry
        h, w = photo.shape[:2]
        scale = min(1.0, scale / scan.shrunk)
        size = (max(1, round(w * scale)), max(1, round(h * scale))) if scale < 1.0 else (w, h)
        turned = geometry.rotation % 2 == 1
        frame_w, frame_h = (size[1], size[0]) if turned else size
        crop = crop_roi(geometry, (frame_h, frame_w), render_scale_factor((frame_h, frame_w))) or (0, frame_h, 0, frame_w)
        y1, y2, x1, x2 = crop
        # Neighbors overlap a little: each lands on whole pixels of the screen by itself.
        part_w, part_h = (int(np.ceil((view[i + 2] - view[i]) * edge - 1e-3)) + 1 + 2 * _SEAM for i, edge in enumerate((frame_w, frame_h)))
        at_x, at_y = int(np.floor(view[0] * frame_w)) - _SEAM, int(np.floor(view[1] * frame_h)) - _SEAM
        left, top, right, bottom = max(x1, at_x), max(y1, at_y), min(x2, at_x + part_w), min(y2, at_y + part_h)
        if right - left < 2 or bottom - top < 2:
            return None
        placed, rect = _ints(crop), (left, top, right - left, bottom - top)
        of_scan = frame_w / (h if turned else w) * scan.shrunk

        preview = max(shown.preview.pixels.shape[:2])
        times = print_times(size, (w, h), preview)
        # From here on in pixels of the print. The part is the average of `times` by `times` of them.
        size, frame = (size[0] * times, size[1] * times), (frame_h * times, frame_w * times)

        def in_print(area: Rect) -> Rect:
            x, y, width, height = area
            return x * times, y * times, width * times, height * times

        if shown.by_cpu:
            pixels = self._window(side, photo, key, settings, size, frame, in_print(rect))
            if shown.negative is not None:
                pixels = lightbox_view(pixels, *shown.negative)
            else:
                pixels = flat_part(settings, pixels, readings.metrics, shown.cam_xyz, shown.camera_wb)
            if times > 1:
                pixels = negpy_core.resize_area(np.ascontiguousarray(pixels, dtype=np.float32), rect[2:])
            return SharpPart(UploadedPicture(pixels), (frame_w, frame_h), rect, placed, of_scan)

        if times > 1:  # its radius counts in pixels of the preview
            radius = settings.lab.sharpen_radius * max(size) / preview
            settings = replace(settings, lab=replace(settings.lab, sharpen_radius=radius))
        lab_reach, line_reach, _ = _effect_reach(settings, frame, render_scale_factor(frame))
        halo = min(max(TILE_HALO, lab_reach + line_reach), _MAX_HALO)
        # One size to the pixel for one size of `view`, so that the next part reuses the textures. Moved inwards at an
        # edge of the photo.
        in_w, in_h = min(part_w * times + 2 * halo, frame[1]), min(part_h * times + 2 * halo, frame[0])
        in_x, in_y = min(max(0, left * times - halo), frame[1] - in_w), min(max(0, top * times - halo), frame[0] - in_h)

        def printed(edit: WorkspaceConfig, window: Rect) -> Optional[GPUTexture]:
            pixels = self._window(side, photo, key, edit, size, frame, window)
            maps = self._masks(side, edit, (h, w), frame, window)
            return None if cancelled() else self._print(shown, readings, edit, pixels, maps, frame[::-1], in_print(placed), window)

        if settings.lab.sharpen > 0 and settings.lab.sharpen_auto_masking and rect[2:] != placed[2:]:
            masking = self._masking(side, (key, size), settings, in_print(placed), printed)
            if masking is None:
                return None
            settings = replace(settings, lab=replace(settings.lab, sharpen_auto_masking=False, sharpen_masking=masking))
        drawn = printed(settings, (in_x, in_y, in_w, in_h))
        if drawn is None:
            return None
        texture = self._own_copy(drawn, (left * times - in_x, top * times - in_y), rect[2:], times)
        return SharpPart(texture, (frame_w, frame_h), rect, placed, of_scan)

    def _print(
        self,
        shown: PhotoPrint,
        readings: _Readings,
        settings: WorkspaceConfig,
        pixels: np.ndarray,
        maps: Optional[np.ndarray],
        frame: Tuple[int, int],
        crop: Rect,
        window: Rect,
    ) -> GPUTexture:
        """`window` of the photo of `frame` (width, height), in a texture that the next one is drawn into too."""
        engine, m = self._processor.engine_gpu, readings.metrics
        assert engine is not None
        engine._mask_tex_key = None  # the preview's planes went through the same texture
        engine.evict_stale_textures()
        factor = render_scale_factor(frame[::-1])
        drawn, _ = engine.process_to_texture(
            pixels,
            settings,
            scale_factor=factor,
            tiling_mode=True,
            bounds_override=m["log_bounds"],
            metered_anchor_override=m["metered_anchor"],
            textural_range_override=m["textural_range"],
            neutral_axis_override=m["neutral_axis_refs"],
            shadow_point_override=m["shadow_point"],
            highlight_point_override=m["highlight_point"],
            global_offset=window[:2],
            full_dims=frame,
            clahe_cdf_override=readings.clahe,
            apply_layout=False,
            vignette_full_crop=(crop[2], crop[3], window[0] - crop[0], window[1] - crop[1]),
            local_maps=maps,
            cam_xyz=shown.cam_xyz,
            camera_wb=shown.camera_wb,
            contrast_mask_override=None if readings.contrast_mask is None else (*readings.contrast_mask, crop),
            sabattier_sigma_override=_effect_reach(settings, frame[::-1], factor)[2],
            diffusion_override=None if readings.diffusion is None else (readings.diffusion, crop),
        )
        return drawn

    def _masking(
        self,
        side: _Side,
        key: tuple,
        settings: WorkspaceConfig,
        crop: Rect,
        printed: Callable[[WorkspaceConfig, Rect], Optional[GPUTexture]],
    ) -> Optional[float]:
        """The masking that Auto Masking gives the whole print, so that its parts are sharpened alike. It is read from
        samples all over the `crop`. None once cancelled."""
        if key in side.maskings:
            return side.maskings[key]
        engine, (x, y, w, h) = self._processor.engine_gpu, crop
        assert engine is not None
        sample_w, sample_h = min(w, _SAMPLE), min(h, _SAMPLE)
        columns, rows = (min(_SAMPLES, math.ceil(edge / _SAMPLE)) for edge in (w, h))
        grain = np.zeros(1024, dtype=np.int64)
        for row in range(rows):
            for column in range(columns):
                left, top = x + (w - sample_w) * column // max(columns - 1, 1), y + (h - sample_h) * row // max(rows - 1, 1)
                if printed(settings, (left, top, sample_w, sample_h)) is None:
                    return None
                grain += engine.read_grain_histogram()
        masking = effective_masking(settings.lab, masking_from_histogram(grain))
        while len(side.maskings) >= _FRAMES:
            del side.maskings[next(iter(side.maskings))]
        side.maskings[key] = masking
        return masking

    def draw_whole(
        self, shown: PhotoPrint, scan: Source, long_edge: int, cancelled: Callable[[], bool] = lambda: False
    ) -> Optional[np.ndarray]:
        """The pixels of the whole photo, without its paper border and at most `long_edge` long. None once `cancelled`."""
        size = scan.pixels.shape[:2] if shown.config.geometry.rotation % 2 else scan.pixels.shape[1::-1]
        scale = min(1.0, long_edge / max(size))
        columns, rows = split(*(edge * scale for edge in size))
        pixels = None
        for tile in range(columns * rows):
            row, column = divmod(tile, columns)
            view = column / columns, row / rows, (column + 1) / columns, (row + 1) / rows
            part = self.draw(shown, scan, view, scale * scan.shrunk, cancelled)
            if cancelled():
                return None
            if part is None:
                continue  # all of it is cropped away
            (x, y, w, h), (crop_x, crop_y, crop_w, crop_h) = part.rect, part.crop
            if pixels is None:
                pixels = np.empty((crop_h, crop_w, 3), dtype=np.float32)
            pixels[y - crop_y : y - crop_y + h, x - crop_x : x - crop_x + w] = part.texture.readback()[..., :3]
            part.texture.destroy()
        self.rest()
        return pixels

    def _readings(self, side: _Side, shown: PhotoPrint) -> Optional[_Readings]:
        camera = repr((shown.cam_xyz, shown.camera_wb))
        key = (shown.photo, shown.config, id(shown.preview.pixels), shown.film_base, shown.gain_slices, shown.size_ref)
        key += camera, exposure_models.TARGETS_REVISION
        if side.readings is not None and side.readings[0] == key:
            return side.readings[1]
        side.readings = None
        side.maskings.clear()
        processor, preview = self._processor, shown.preview
        engine = processor.engine_gpu
        assert engine is not None
        settings, _ = _resolve_armed_autocrop(preview.pixels, shown.config)
        _, metrics = processor.run_pipeline(
            preview.pixels,
            settings,
            shown.photo,
            render_size_ref=shown.size_ref,
            readback_metrics=False,
            ir_buffer=preview.ir,
            detect_buffer=preview.detect,
            wants_uv_grid=False,
            cam_xyz=shown.cam_xyz,
            camera_wb=shown.camera_wb,
            gain_slices=shown.gain_slices,
            source_orientation=preview.orientation,
            film_base=shown.film_base,
        )
        if metrics.get("gpu_fallback") or ("final_bounds" if shown.flat else "log_bounds") not in metrics:
            return None
        process = with_fade_crossover(with_fade_white(settings.process, metrics.get("fade_white")), metrics.get("fade_crossover"))
        if shown.flat:
            readings = _Readings(replace(settings, process=process), {"final_bounds": metrics["final_bounds"]})
            side.readings = (key, readings)
            return readings
        prints = render_path(process) is RenderPath.PRINT
        mask = engine._mask_plane if prints and settings.exposure.contrast_mask_strength > 0.0 else None
        diffusion = engine._diffusion_plane if prints and settings.exposure.diffusion > 0.0 else None
        readings = _Readings(
            replace(settings, process=process),
            metrics,
            engine._readback_clahe_cdf() if settings.lab.clahe_strength > 0 else None,
            None if mask is None or mask[1] is None else (mask[1], mask[2]),
            None if diffusion is None else diffusion[1],
        )
        side.readings = (key, readings)
        return readings

    def _repaired(self, side: _Side, shown: PhotoPrint, scan: Source) -> Tuple[np.ndarray, tuple]:
        """The scan flat-fielded and with every repair, as a full-size render bakes them, and its identity."""
        config = shown.config
        base = _bake_keys(shown.photo, config, config.process.demosaic_preview, scan.ir is not None)[2]
        # Flat Scan takes no repairs.
        key = (id(scan.pixels), base, config.lab.grain_reduction, shown.gain_slices, shown.flat)
        if side.repaired is None or side.repaired[0] != key:
            side.repaired = None
            side.frames.clear()
            # The two prints of a comparison mostly share their repairs.
            side.repaired = next((s.repaired for s in self._sides if s.repaired is not None and s.repaired[0] == key), None)
        if side.repaired is None:
            pixels = self._repairs.repaired_source(
                scan.pixels,
                config,
                shown.photo,
                scan.ir,
                scan.detect,
                shown.gain_slices,
                scan.orientation,
                full_size=scan.shrunk >= FULL_SIZE_SHARE,
                keep=_holds(scan, config, shown.gain_slices),
            )
            side.repaired = (key, pixels)
        return side.repaired[1], key

    def _window(
        self,
        side: _Side,
        photo: np.ndarray,
        key: tuple,
        settings: WorkspaceConfig,
        size: Tuple[int, int],
        frame: Tuple[int, int],
        window: Rect,
    ) -> np.ndarray:
        """`window` of the turned and warped photo at `size`."""
        g, (x, y, w, h) = settings.geometry, window
        warped = is_warped(g)
        photo_h, photo_w = photo.shape[:2]
        if size == (photo_w, photo_h):
            if warped:
                turned = apply_geometry_orientation(photo, g.rotation, g.flip_horizontal, g.flip_vertical)
                return warp_window(turned, g, (x, y, x + w, y + h))
            x, y, w, h = _unturned(window, g, (photo_h, photo_w))
            part = np.ascontiguousarray(photo[y : y + h, x : x + w])
            return apply_geometry_orientation(part, g.rotation, g.flip_horizontal, g.flip_vertical)

        frame_key = (key, size, warped, g.rotation, g.flip_horizontal, g.flip_vertical)
        turned = next((s.frames[frame_key] for s in self._sides if frame_key in s.frames), None)
        if turned is None:
            # The warp softens a little, so it reads a larger copy. The scan itself would be too sharp.
            copy = tuple(round(edge * _WARP_FROM) for edge in size) if warped else size
            small = negpy_core.resize_area(np.ascontiguousarray(photo), copy if copy[0] < photo_w else size)
            turned = apply_geometry_orientation(small, g.rotation, g.flip_horizontal, g.flip_vertical)
        side.frames.pop(frame_key, None)
        side.frames[frame_key] = turned
        while len(side.frames) > _FRAMES:
            del side.frames[next(iter(side.frames))]
        if warped:
            return warp_window(turned, g, (x, y, x + w, y + h), frame=frame)
        return np.ascontiguousarray(turned[y : y + h, x : x + w])

    def _masks(
        self, side: _Side, settings: WorkspaceConfig, source: Tuple[int, int], frame: Tuple[int, int], window: Rect
    ) -> Optional[np.ndarray]:
        """The Dodge & Burn maps of `window`. Hard edges, narrow feathers and Cards are drawn at the print's own size.
        Wide feathers come from maps of the whole photo as large as the small preview."""
        if not settings.local.masks:
            return None
        g, (frame_h, frame_w) = settings.geometry, frame
        local = printed_local(settings.process, settings.local)
        geometry = {
            "rotation": g.rotation,
            "fine_rotation": g.fine_rotation,
            "flip_horizontal": g.flip_horizontal,
            "flip_vertical": g.flip_vertical,
            "distortion_k1": g.distortion_k1,
            "converge_v": g.converge_v,
            "converge_h": g.converge_h,
        }
        k = min(1.0, APP_CONFIG.preview_render_size / max(frame))
        wide = frozenset(
            i for i, m in enumerate(local.masks) if m.shape != MaskShape.GRADIENT and m.feather * min(frame) > _NARROW_FEATHER and k < 1.0
        )
        near = compute_local_maps(local, frame_h, frame_w, source, **geometry, window=window, drawn=set(range(len(local.masks))) - wide)
        if not wide:
            return near
        map_h, map_w = max(1, round(frame_h * k)), max(1, round(frame_w * k))
        key = (local, wide, g, source, (map_h, map_w))
        if side.maps is None or side.maps[0] != key:
            side.maps = (key, compute_local_maps(local, map_h, map_w, source, **geometry, drawn=wide))
        maps, (x, y, w, h) = side.maps[1], window
        map_x = np.broadcast_to((np.arange(x, x + w, dtype=np.float32) + 0.5) * (map_w / frame_w) - 0.5, (h, w))
        map_y = np.broadcast_to(((np.arange(y, y + h, dtype=np.float32) + 0.5) * (map_h / frame_h) - 0.5)[:, None], (h, w))
        at = np.ascontiguousarray(map_x, dtype=np.float32), np.ascontiguousarray(map_y, dtype=np.float32)
        planes = [negpy_core.remap(np.ascontiguousarray(maps[..., i]), *at, "linear", "replicate") for i in range(maps.shape[2])]
        return near + np.stack(planes, axis=-1)

    def _own_copy(self, drawn: GPUTexture, origin: Tuple[int, int], size: Tuple[int, int], times: int) -> GPUTexture:
        """The part without its halo, `times` smaller than it was printed, in a texture the canvas can keep."""
        usage = wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST | wgpu.TextureUsage.COPY_SRC
        texture = GPUTexture(*size, usage=usage | wgpu.TextureUsage.STORAGE_BINDING if times > 1 else usage)
        texture.pooled = False
        engine = self._processor.engine_gpu
        assert engine is not None and engine.gpu.device is not None
        encoder = engine.gpu.device.create_command_encoder()
        if times > 1:
            engine.run_uncached(encoder, "shrink", [drawn.view, texture.view], struct.pack("5i12x", *origin, *size, times), size)
        else:
            encoder.copy_texture_to_texture(
                {"texture": drawn.texture, "origin": (*origin, 0)}, {"texture": texture.texture, "origin": (0, 0, 0)}, (*size, 1)
            )
        engine.gpu.device.queue.submit([encoder.finish()])
        return texture
