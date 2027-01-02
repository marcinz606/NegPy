import math
import time
from collections import deque
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Callable, Deque, Dict, List, Optional, Set, Tuple

import numpy as np
from PyQt6.QtCore import QObject, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QGuiApplication

from negpy.desktop.workers.render import PreviewLoadTask
from negpy.desktop.workers.sharp_view import SharpRequest, SharpViewWorker, VersionsRequest
from negpy.domain.models import WorkspaceConfig
from negpy.features.exposure import models as exposure_models
from negpy.features.retouch.logic import repairs_between
from negpy.features.retouch.models import HEAL_SIZE_REF
from negpy.infrastructure.gpu.resources import GPUTexture
from negpy.services.rendering.sharp_view import PhotoPrint, SharpPart, Source, print_times, split
from negpy.services.view.coordinate_mapping import CoordinateMapping

if TYPE_CHECKING:
    from negpy.desktop.controller import AppController

_ZOOM_REST_MS = 120  # every step of a zoom needs a print of its own, so it waits for the last, and for its glide
_SHRUNK_REST_MS = 300  # longer where the print below is no smaller than the view, and shows as much
_PRINT_REST_MS = 5  # a print's readings are written into the edit just after it lands
_FIRST_REST_MS = 150  # a photo passed over on the way to another is not worth its decode
_ENLARGED = 1.001  # a print with a pixel for each of the screen, give or take a rounded size
_DRAG_REST_MS = 250  # after the last frame of a drag that no print followed
_TEXTURE_REST_MS = 1000  # with nothing left to print, before the textures for it go
_PAIR_REST_MS = 600  # a pair is loaded a second time, whole
_SPARE = 0.04  # of the view printed around it on each side
_AROUND = 0.5  # of the view kept sharp around it while it rests, for the next pan
_AHEAD_S = 0.25  # how far ahead of a pan its parts are printed
_PRINT_S = 0.03  # the time of one print
_PAN_S = 0.08  # the stretch a pan's speed is read from
_HELD_PIXELS = 40e6  # of the parts of one print, held in GPU memory
_MOST_REPAIRS = 12  # shown through the sharp parts at a time
_BELOW_SCALE, _BELOW_PIXELS = 0.5, 16e6  # of the print of the whole photo that lies below, for a quick zoom

Box = Tuple[float, float, float, float]  # left, top, right, bottom of the turned photo, 0..1
Tile = Tuple[int, int]  # column and row from the first part


def _overlap(a: Box, b: Box) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


class _Tiles:
    """The sharp parts of one print at one zoom, side by side and all of one size. `grid`, columns and rows, of them
    fill `start`, the view they were started for."""

    def __init__(self, key: tuple, scale: float, start: Box, crop: Box, grid: Tile = (1, 1), below: bool = False) -> None:
        (left, top, right, bottom), (columns, rows) = start, grid
        self.key, self.scale, self.start, self._crop, self.below = key, scale, start, crop, below
        self._first = left, top, left + (right - left) / columns, top + (bottom - top) / rows
        self._enough = columns * rows
        self.on_canvas = below  # the others wait until they fill the view, and what they replace stays until then
        self.parts: Dict[Tile, tuple] = {}
        self.failed: Set[Tile] = set()  # the picture below shows in their place

    def has(self, tile: Tile) -> bool:
        return tile in self.parts or tile in self.failed

    def gave_up(self) -> bool:
        """One part can fail by itself. After a second one the scan or the GPU is at fault."""
        return len(self.failed) > 1

    def fill(self, view: Box) -> bool:
        return self.gave_up() or len(self.parts) >= self._enough or all(map(self.has, self.touching(view)))

    def box(self, tile: Tile) -> Box:
        """Where a tile lies. One that reaches past the crop is moved into it."""
        (left, top, right, bottom), (x0, y0, x1, y1) = self._first, self._crop
        w, h = right - left, bottom - top
        x, y = min(max(left + tile[0] * w, x0), x1 - w), min(max(top + tile[1] * h, y0), y1 - h)
        return x, y, x + w, y + h

    def touching(self, area: Box) -> List[Tile]:
        (left, top, right, bottom), crop = self._first, self._crop
        w, h, tiny = right - left, bottom - top, 1e-9
        x0, y0, x1, y1 = max(area[0], crop[0]), max(area[1], crop[1]), min(area[2], crop[2]), min(area[3], crop[3])
        columns = range(math.floor((x0 - left) / w + tiny), math.ceil((x1 - left) / w - tiny))
        rows = range(math.floor((y0 - top) / h + tiny), math.ceil((y1 - top) / h - tiny))
        return [(column, row) for row in rows for column in columns]


class SharpViewer(QObject):
    """Keeps the part of the photo in view sharp. The canvas shows the print of the small preview immediately, and the
    print of that part from the whole scan is laid over it as soon as it is ready."""

    failed_changed = pyqtSignal()
    version_ready = pyqtSignal(int, object, object)  # round of the proof view, ExposureConfig, the picture and its half
    _asked = pyqtSignal(object)
    _forget = pyqtSignal()
    _rested = pyqtSignal()
    _whole_asked = pyqtSignal(object, int)
    _versions_asked = pyqtSignal(object)

    def __init__(self, controller: "AppController") -> None:
        super().__init__()
        self._controller = controller
        self._canvas: Any = None
        self.load_task: Optional[PreviewLoadTask] = None  # of the photo on the canvas
        self._thread: Optional[QThread] = None
        self._worker: Optional[SharpViewWorker] = None
        self._running: Optional[SharpRequest] = None
        self._last: Optional[SharpRequest] = None
        self._waiting = False  # another one is due once it is done
        self._tiles: Optional[_Tiles] = None  # on the canvas, or started by the part on its way
        self._below: Optional[_Tiles] = None  # of the whole photo, at a smaller size
        self._planned: Optional[_Tiles] = None  # those of the last request made
        self._into: Optional[_Tiles] = None  # those of the part on its way
        self._zoomed_to = self._scale = 0.0  # of the zoom waited for, and of the last look at the view
        self._path: Deque[Tuple[float, float, float]] = deque()  # when the view moved, and its center
        self._holds_scan = False
        self.failed = False  # a part in view could not be printed
        self.pair_failed = False  # the whole scan of the open pair could not be loaded
        self._loaded: Optional[PreviewLoadTask] = None  # the photo of the last request
        self._whole_done: Optional[Callable[[Optional[np.ndarray]], None]] = None
        self._rest = QTimer(self)
        self._rest.setSingleShot(True)
        self._rest.timeout.connect(self._ask)
        self._drag_over = QTimer(self)
        self._drag_over.setSingleShot(True)
        self._drag_over.timeout.connect(self._settle)
        self._quiet = QTimer(self)
        self._quiet.setSingleShot(True)
        self._quiet.timeout.connect(self._rested.emit)

    def attach(self, canvas: Any) -> None:
        self._canvas = canvas
        canvas.view_moved.connect(self._on_view_moved)

    def whole_shape(self) -> Optional[Tuple[int, int]]:
        """(height, width) of the open photo's scan, where the preview on the canvas is a smaller copy of it."""
        c, st = self._controller, self._controller.state
        if not st.gpu_enabled or st.gpu_viewport_failed or st.preview_raw is None or c.active_diptych() is not None:
            return None
        h, w = st.original_res
        return (h, w) if max(h, w) > max(st.preview_raw.shape[:2]) else None

    def prints_view(self) -> bool:
        """Whether the view gets more pixels than the small preview has."""
        on_gpu = isinstance(self._controller.state.last_metrics.get("base_positive"), GPUTexture)
        if self._canvas is None or not on_gpu or self.whole_shape() is None:
            return False
        return self._canvas.enlargement() > _ENLARGED and not self.failed

    def pair_is_soft(self) -> bool:
        """The canvas shows the small preview of a half-frame pair, which has no sharp parts: two photos make one print."""
        c, st = self._controller, self._controller.state
        if (
            self.pair_failed
            or st.preview_full
            or st.preview_raw is None
            or not st.gpu_enabled
            or st.gpu_viewport_failed
            or self._canvas is None
        ):
            return False
        # The render that sharpens it would end these.
        other_peek = st.average_peek or st.export_size_view or c._zone_preview_shown or (st.peek_frame is not None and not st.negative_peek)
        if not self._canvas.isVisible() or st.compare_mode or st.compare_hold or st.proof is not None or other_peek:
            return False
        if c.is_rendering_or_loading() or c.active_diptych() is None:
            return False
        return max(st.original_res) > max(st.preview_raw.shape[:2])

    def on_cpu_view(self) -> bool:
        """Whether the canvas shows a view that the CPU draws and that gets sharp parts: Flat Scan or the Negative view."""
        st = self._controller.state
        flat = st.peek_frame is None and bool(st.last_metrics.get("flat_intent"))
        # The uncropped scan of a tool has no identity.
        return (flat or st.canvas_value("negative") is not None) and bool(st.canvas_value("override_identity"))

    def _edits_shown(self) -> Tuple[Optional[WorkspaceConfig], Optional[WorkspaceConfig]]:
        """The edit of the settled print on the canvas, and of the other one of a comparison. (None, None) where the
        canvas shows something else, or a print is on its way that replaces it. The photo's settings can differ from that
        edit: a brush size or a film stock starts no print."""
        c, st = self._controller, self._controller.state
        shown, by_cpu = st.canvas_value, self.on_cpu_view()
        printed = shown("render_identity")
        photo, edit = printed or shown("override_identity") or (None, None)
        if (
            edit is None
            or photo != st.current_file_hash
            or c.is_rendering_or_loading()
            or edit.geometry != st.config.geometry  # the canvas is turned ahead of its print
            or not (by_cpu or isinstance(shown("base_positive"), GPUTexture))
            or any(map(shown, ("interactive", "splash")))
            or (st.peek_frame is not None and not by_cpu)
            or st.proof is not None
        ):
            return None, None
        before = c.shown_baseline() if st.compare_mode or st.compare_hold else None
        return None if st.compare_hold else edit, before

    def _beside_the_edit(self) -> tuple:
        """What else shapes a print: the load of the photo, the print targets, the camera's colors, and those of the
        Negative view."""
        c, load = self._controller, self.load_task
        negative = c.state.canvas_value("negative")
        return load and load.generation, exposure_models.TARGETS_REVISION, repr((c._effective_cam_xyz(), negative))

    def _key(self, edit: Optional[WorkspaceConfig], before: Optional[WorkspaceConfig]) -> tuple:
        return self._controller.state.current_file_hash, edit, before, self._beside_the_edit()

    def print_key(self, shown: Optional[tuple]) -> Optional[tuple]:
        """What the sharp parts of a print, (photo, edit), are filed under on the canvas. Two prints of one edit can
        look different."""
        return None if shown is None else (*shown, self._beside_the_edit())

    def _in_view(self) -> Optional[Tuple[Box, float]]:
        """The part of the photo on the canvas, and its screen pixels per pixel of the scan."""
        whole = self.whole_shape()
        if whole is None:
            return None
        h, w = whole if self._controller.state.config.geometry.rotation % 2 == 0 else whole[::-1]
        return self._canvas.part_in_view((w, h))

    def _request(self) -> Optional[SharpRequest]:
        whole, st = self.whole_shape(), self._controller.state
        if whole is None or self._canvas is None or self.load_task is None or not self._canvas.isVisible():
            return None
        edit, before = self._edits_shown()
        if edit is None and before is None:
            return None
        seen = self._in_view()
        if seen is None:
            return None
        view, zoom = seen
        h, w = whole if st.config.geometry.rotation % 2 == 0 else whole[::-1]
        # From 100% on the parts are the scan's own pixels, and the canvas places them on the screen's.
        scale = 1.0 if zoom > 0.998 else zoom
        key = self._key(edit, before)
        prints = 1 if edit is None or before is None else 2
        enlargement = self._canvas.enlargement()
        # Where the small preview has a pixel for each on the screen, a print of the screen's own size is still sharper:
        # the canvas has to shrink the small one.
        planned = self._next_tile(view, (w * scale, h * scale), key, scale, prints)
        if planned is None and prints == 1:
            planned = self._next_below(key, scale, (w, h), zoom / enlargement)
        if planned is None:
            return None
        self._planned, tile = planned
        return self._made(self.load_task, edit, before, self._planned.box(tile), self._planned.scale, tile, zoom)

    def _next_tile(self, view: Box, size: Tuple[float, float], key: tuple, scale: float, prints: int) -> Optional[Tuple[_Tiles, Tile]]:
        """The part to print next for `view`, or None while the canvas has all it needs. `size`: of the whole photo, in
        pixels of its parts."""
        (left, top, right, bottom), tiles = view, self._tiles
        # The canvas in photos. The view can be a sliver of it.
        w, h = (canvas / photo for canvas, photo in zip(self._canvas.canvas_pixels(), size))
        vx, vy = self._pan_speed()
        dx, dy = vx * _AHEAD_S, vy * _AHEAD_S
        if tiles is not None and (tiles.key, tiles.scale) != (key, scale):
            tiles = None
        elif tiles is not None and tiles.on_canvas and tiles.parts and not self._canvas.has_sharp(*(edit is not None for edit in key[1:3])):
            tiles = self._last = None  # the same parts are due again
        crop = self._canvas.crop_in_photo()
        fw, fh = min(w * (1 + 2 * _SPARE), crop[2] - crop[0]), min(h * (1 + 2 * _SPARE), crop[3] - crop[1])
        if tiles is not None:
            x0, y0, x1, y1 = tiles.start
            if (
                x1 - x0 < 0.7 * fw
                or y1 - y0 < 0.7 * fh
                or not any(_overlap(tiles.box(tile), view) for tile in (*tiles.parts, *tiles.failed))
            ):
                tiles = None
        if tiles is None:
            # Nothing in view is sharp yet, or the window grew.
            x = min(max((left + right - fw) / 2 + vx * _PRINT_S, crop[0]), crop[2] - fw)
            y = min(max((top + bottom - fh) / 2 + vy * _PRINT_S, crop[1]), crop[3] - fh)
            photo, st = (max(1, round(size[0])), max(1, round(size[1]))), self._controller.state
            whole = st.original_res if st.config.geometry.rotation % 2 else st.original_res[::-1]
            times = print_times(photo, whole, max(st.preview_raw.shape[:2]))
            grid = split(fw * photo[0] * times * prints, fh * photo[1] * times)
            tiles = _Tiles(key, scale, (x, y, x + fw, y + fh), crop, grid)
        x0, y0, x1, y1 = tiles.box((0, 0))
        room = int(_HELD_PIXELS / ((x1 - x0) * size[0] * (y1 - y0) * size[1] * prints))
        room = max(room, len(tiles.touching(view)))
        if dx or dy:
            area = left + min(dx, 0.0), top + min(dy, 0.0), right + max(dx, 0.0), bottom + max(dy, 0.0)
        else:
            area = left - _AROUND * w, top - _AROUND * h, right + _AROUND * w, bottom + _AROUND * h
        # What is in view first, then what the pan reaches first.
        at = (left + right) / 2 + min(max(dx, -w), w), (top + bottom) / 2 + min(max(dy, -h), h)

        def urgency(tile: Tile) -> Tuple[float, float]:
            x0, y0, x1, y1 = box = tiles.box(tile)
            return -_overlap(box, view), math.hypot(((x0 + x1) / 2 - at[0]) / w, ((y0 + y1) / 2 - at[1]) / h)

        wanted = sorted(tiles.touching(area), key=urgency)[:room]
        missing = [tile for tile in wanted if not tiles.has(tile)]
        if not missing or tiles.gave_up():
            return None
        others = sorted((tile for tile in tiles.parts if tile not in wanted), key=urgency)
        for tile in others[max(0, room - len(wanted)) :]:
            del tiles.parts[tile]
        return tiles, missing[0]

    def _next_below(self, key: tuple, scale: float, scan: Tuple[int, int], preview: float) -> Optional[Tuple[_Tiles, Tile]]:
        """The next part of the print below the view, or None once it is whole. `scan`: the size of the photo.
        `preview`: the scale of the print it replaces."""
        tiles, below = self._tiles, self._below
        crop = self._canvas.crop_in_photo()
        cw, ch = crop[2] - crop[0], crop[3] - crop[1]
        cropped = scan[0] * cw, scan[1] * ch
        below_scale = min(_BELOW_SCALE, math.sqrt(_BELOW_PIXELS / (cropped[0] * cropped[1])))
        if below_scale < 1.5 * preview:
            return None
        if below is None or below.key != key:
            if tiles is not None and scale >= below_scale and _overlap(tiles.start, crop) > 0.999 * cw * ch:
                return None  # the view is the whole photo
            below = _Tiles(key, below_scale, crop, crop, split(cropped[0] * below_scale, cropped[1] * below_scale), below=True)
        missing = [tile for tile in below.touching(crop) if not below.has(tile)]
        return (below, missing[0]) if missing and not below.gave_up() else None

    def _below_covers(self, request: SharpRequest) -> bool:
        below = self._below
        if below is None or below.key != request.key or request.zoom > below.scale:
            return False
        return all(tile in below.parts for tile in below.touching(self._canvas.crop_in_photo()))

    def repaired_since(self, old: Optional[tuple], new: Optional[tuple]) -> Optional[List[Box]]:
        """Where two prints, a `print_key` each, look different (left, top, right, bottom of the print, 0..1), or None
        where more than a few repairs lies between them."""
        st = self._controller.state
        grid = st.last_metrics.get("uv_grid")
        if old is None or new is None or grid is None or (old[0], *old[2:]) != (new[0], *new[2:]):
            return None
        if old[1] is None or new[1] is None:  # the parts were those of a held comparison
            return None
        if replace(old[1], retouch=new[1].retouch) != new[1]:
            return None
        strokes = repairs_between(old[1].retouch, new[1].retouch)
        if strokes is None or len(strokes) > _MOST_REPAIRS:
            return None
        h, w = st.original_res
        boxes = []
        for points, size in strokes:
            reach = (0.75 * size + 4.0) / HEAL_SIZE_REF * max(h, w)  # a little past the stroke
            xs, ys = [p[0] for p in points], [p[1] for p in points]
            corners = [(x, y) for x in (min(xs) - reach / w, max(xs) + reach / w) for y in (min(ys) - reach / h, max(ys) + reach / h)]
            us, vs = zip(*(CoordinateMapping.map_raw_to_viewport(x, y, grid) for x, y in corners))
            boxes.append((min(us), min(vs), max(us), max(vs)))
        return boxes

    def _pan_speed(self) -> Tuple[float, float]:
        """Of the view, in photos a second."""
        now = time.perf_counter()
        while self._path and now - self._path[0][0] > _PAN_S:
            self._path.popleft()
        if len(self._path) < 2 or self._path[-1][0] - self._path[0][0] < 0.01:
            return 0.0, 0.0
        (t0, x0, y0), (t1, x1, y1) = self._path[0], self._path[-1]
        return (x1 - x0) / (t1 - t0), (y1 - y0) / (t1 - t0)

    def _on_view_moved(self) -> None:
        seen = self._in_view()
        if seen is not None:
            (left, top, right, bottom), scale = seen
            if scale != self._scale:
                self._path.clear()  # a zoom moves the view too, and is no pan
            self._scale = scale
            self._path.append((time.perf_counter(), (left + right) / 2, (top + bottom) / 2))
        self.refresh()

    def _made(
        self,
        load: PreviewLoadTask,
        edit: Optional[WorkspaceConfig],
        before: Optional[WorkspaceConfig],
        view: Box,
        scale: float,
        tile: Tile = (0, 0),
        zoom: float = 1.0,
    ) -> SharpRequest:
        c, st = self._controller, self._controller.state
        assert st.preview_raw is not None
        cam_xyz, camera_wb = c._effective_cam_xyz()
        preview = Source(st.preview_raw, None if st.ice_status else st.preview_ir, st.preview_detect, st.preview_orientation)
        photo, size_ref = st.current_file_hash or "preview", c.preview_long_edge(st.preview_raw)
        beside = cam_xyz, camera_wb, c.film_base(), c._preview_gain_slices(None), st.canvas_value("negative")

        def printed(config: Optional[WorkspaceConfig]) -> Optional[PhotoPrint]:
            return None if config is None else PhotoPrint(photo, config, preview, size_ref, *beside)

        return SharpRequest(self._key(edit, before), printed(edit), printed(before), load, view, scale, tile, zoom)

    def _on_a_drag(self) -> bool:
        """The canvas shows a frame of a drag, and no print is on its way."""
        shown = self._controller.state.last_metrics
        plain = bool(shown.get("interactive")) and not shown.get("crop_preview_full")
        # These two print like a drag, and a plain render would end them.
        if self._controller.state.average_peek or self._controller._zone_preview_shown:
            return False
        return plain and self.whole_shape() is not None and not self._controller.is_rendering_or_loading()

    def _settle(self) -> None:
        """A drag back to where it began changes no edit, so nothing else asks for its print."""
        if not self._on_a_drag():
            return
        if QGuiApplication.mouseButtons() == Qt.MouseButton.NoButton:
            self._controller.request_render()
        else:
            self._drag_over.start(_DRAG_REST_MS)

    def refresh(self) -> None:
        """The view moved, or the canvas has a new picture."""
        request = self._request()
        if self._on_a_drag():
            self._drag_over.start(_DRAG_REST_MS)
        if request is None:
            self._rest.stop()
            if self._holds_scan and (self.whole_shape() is None and self._controller.state.preview_raw is not None):
                self.release()
            if self.pair_is_soft():
                self._rest.start(_PAIR_REST_MS)
            elif any(self._pan_speed()):
                self._rest.start(round(1000 * _PAN_S))  # the parts around the view are due once the pan has ended
            elif self._holds_scan and self._running is None:
                self._quiet.start(_TEXTURE_REST_MS)
            return
        last = self._last
        if last is not None and (last.key, last.view, last.scale, last.zoom) == (request.key, request.view, request.scale, request.zoom):
            return
        if self._loaded is not request.load:
            if not self._rest.isActive():  # a zoom does not put its decode off
                self._rest.start(_FIRST_REST_MS)
        elif last is None:
            self._rest.start(_PRINT_REST_MS)
        elif last.zoom != request.zoom:
            if not self._rest.isActive() or self._zoomed_to != request.zoom:  # a glide comes by many times
                self._rest.start(_SHRUNK_REST_MS if self._below_covers(request) else _ZOOM_REST_MS)
            self._zoomed_to = request.zoom
        elif last.key != request.key:
            self._rest.start(_PRINT_REST_MS)
        elif not self._rest.isActive():
            self._ask()

    def _ask(self) -> None:
        request = self._request()
        if request is None:
            if self.pair_is_soft():
                self._controller.load_whole_pair()
            else:
                self.refresh()
            return
        self._quiet.stop()
        self._started().wanted = request
        if self._running is not None:
            self._waiting = True
            return
        self._last, self._loaded, self._into = request, request.load, self._planned
        if self._into is not None and self._into.below:
            self._below = self._into
        else:
            self._tiles = self._into
        self._running, self._holds_scan = request, True
        self._asked.emit(request)

    def _started(self) -> SharpViewWorker:
        if self._worker is None:
            self._thread, self._worker = QThread(), SharpViewWorker()
            self._worker.moveToThread(self._thread)
            self._thread.started.connect(self._worker.begin)
            self._asked.connect(self._worker.draw)
            self._whole_asked.connect(self._worker.draw_whole)
            self._versions_asked.connect(self._worker.draw_versions)
            self._forget.connect(self._worker.forget)
            self._rested.connect(self._worker.rest)
            self._worker.finished.connect(self._on_finished)
            self._worker.whole_ready.connect(self._on_whole)
            self._worker.version_ready.connect(self.version_ready)
            self._thread.start()
        return self._worker

    def print_whole(self, long_edge: int, done: Callable[[Optional[np.ndarray]], None]) -> bool:
        """Print the whole photo on the canvas, at most `long_edge` long, and hand its pixels to `done`, or None. False
        where the canvas has every pixel already or shows no settled print, and while another one is on its way."""
        edit = self._edits_shown()[0]
        if self._whole_done is not None or self.whole_shape() is None or self.load_task is None or edit is None:
            return False
        request = self._made(self.load_task, edit, None, (0.0, 0.0, 1.0, 1.0), 1.0)
        worker = self._started()
        if worker.wanted is None:
            worker.wanted = request
        worker.whole = request
        self._whole_done, self._holds_scan = done, True
        self._whole_asked.emit(request, long_edge)
        return True

    def _on_whole(self, pixels: Optional[np.ndarray]) -> None:
        done, self._whole_done = self._whole_done, None
        if done is not None:
            done(pixels)

    def print_versions(self, exposures: tuple, long_edge: int, display: tuple, number: int) -> None:
        """Print the edit with each of the `exposures` from the whole scan, for the proof view."""
        if self.whole_shape() is None or self.load_task is None:
            return
        photo = self._made(self.load_task, self._controller.state.config, None, (0.0, 0.0, 1.0, 1.0), 1.0)
        assert photo.shown is not None
        photo = replace(photo, shown=replace(photo.shown, negative=None))
        worker = self._started()
        if worker.wanted is None:
            worker.wanted = photo
        worker.versions = request = VersionsRequest(photo, exposures, long_edge, display, number)
        self._holds_scan = True
        self._versions_asked.emit(request)

    def drop_versions(self) -> None:
        """Another round of the proof view takes the place of the last, or the view closed."""
        if self._worker is not None:
            self._worker.versions = None

    def scan(self) -> Optional[np.ndarray]:
        """The whole scan of the open photo, only to read, or None while the worker does not hold it."""
        return None if self._worker is None or self.load_task is None else self._worker.scan_of(self.load_task)

    def _on_finished(self, request: SharpRequest, parts: Optional[Tuple[Optional[SharpPart], Optional[SharpPart]]]) -> None:
        self._running, waiting, self._waiting = None, self._waiting, False
        failed = parts is None and self._worker is not None and self._worker.wanted is request
        if request.key != self._key(*self._edits_shown()):
            self._last = None  # the edit moved on under it, so the next look at the canvas asks again
        elif self._into is not None and (failed or parts is not None):
            if parts is None:
                self._into.failed.add(request.tile)
            else:
                self._into.parts[request.tile] = parts
            self._set_failed(self._tiles is not None and bool(self._tiles.failed))
            seen = self._in_view()
            if not self._into.on_canvas and seen is not None:
                self._into.on_canvas = self._into.fill(seen[0])
            if self._into.on_canvas:
                shown = [
                    part
                    for tiles in (self._below, self._tiles)
                    if tiles is not None and tiles.key == request.key
                    for part in tiles.parts.values()
                ]
                self._canvas.show_sharp(shown, self.print_key(request.key[:2]))
        if waiting and not self._rest.isActive():
            self._ask()
        else:
            self.refresh()

    def _set_failed(self, failed: bool) -> None:
        if failed != self.failed:
            self.failed = failed
            self.failed_changed.emit()

    def leave(self) -> None:
        """Another photo opens."""
        self._rest.stop()
        self._set_failed(False)
        self._last = self.load_task = self._tiles = self._below = self._planned = self._into = None
        self.pair_failed = False
        self._waiting = False
        self._path.clear()
        self.drop_versions()
        if self._worker is not None:
            self._worker.wanted = None

    def release(self) -> None:
        """Let go of the scan."""
        self._rest.stop()
        self._holds_scan, self._last = False, None
        self._tiles = self._below = self._planned = self._into = None
        self.drop_versions()
        if self._worker is not None:
            self._worker.wanted = None
            self._forget.emit()

    def close(self) -> None:
        self._rest.stop()
        self._quiet.stop()
        self._drag_over.stop()
        self._on_whole(None)  # a file that waits for it is written without it
        if self._worker is None or self._thread is None:
            return
        self._worker.wanted = self._worker.versions = self._worker.whole = None
        self._thread.quit()
        self._thread.wait()
        self._worker.destroy()
        self._worker = self._thread = None
