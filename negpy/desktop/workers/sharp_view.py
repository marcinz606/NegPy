import math
import threading
from collections import deque
from dataclasses import dataclass, replace
from typing import Any, Optional

import negpy_core
import numpy as np
from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot

from negpy.desktop.converters import ImageConverter
from negpy.desktop.workers.render import _DECODE_MEMORY_GATE, PreviewLoadTask, _task_decode_paths, _task_decode_sig, load_preview_task
from negpy.features.retouch.logic import downsample_ir
from negpy.features.stitch.models import stitch_active
from negpy.infrastructure.display.color_mgmt import get_display_lut
from negpy.kernel.system.logging import get_logger
from negpy.kernel.system.memory import total_system_memory_bytes
from negpy.services.rendering.camera_ir import camera_ir_token
from negpy.services.rendering.preview_manager import PreviewManager
from negpy.services.rendering.sharp_view import MEMORY_SHARE, PhotoPrint, SharpView, Source

logger = get_logger(__name__)

_REPLACED = "another scan has taken the place of the one shown"
_TOO_LARGE = "the whole scan takes too much memory"
_STITCH_SHARE = 1 / 2  # of the computer's memory that putting a stitch together may take


@dataclass(frozen=True)
class SharpRequest:
    key: tuple  # (photo, edit, edit of the other print, what shapes a print beside them) as the canvas shows them
    shown: Optional[PhotoPrint]  # None while a comparison covers it
    before: Optional[PhotoPrint]  # the other print of a comparison
    load: PreviewLoadTask  # of their preview
    view: tuple[float, float, float, float]
    scale: float
    tile: tuple[int, int] = (0, 0)  # which of the parts that lie side by side
    zoom: float = 1.0  # `scale` of the view, which a part of the print below it does not have


@dataclass(frozen=True)
class VersionsRequest:
    """The versions on the proof view: `photo.shown` with each of the `exposures`, in the colors of the `display`."""

    photo: SharpRequest
    exposures: tuple
    long_edge: int
    display: tuple  # AppController.display_transform_params
    number: int  # of the round


def _in_background(on: bool) -> None:
    negpy_core.set_background_thread(on)
    setattr(threading.current_thread(), "_negpy_background", on)  # its triplets decode one after another


def _fitting(scan: Source) -> Source:
    """`scan`, or a smaller copy of one that takes too much of the computer's memory, such as a large stitch."""
    memory, pixels = total_system_memory_bytes(), scan.pixels
    if memory is None or pixels.nbytes <= memory * MEMORY_SHARE:
        return scan
    h, w = pixels.shape[:2]
    shrunk = math.sqrt(memory * MEMORY_SHARE / pixels.nbytes)
    size = max(1, int(w * shrunk)), max(1, int(h * shrunk))
    ir = scan.ir if scan.ir is None else downsample_ir(scan.ir, max(size), dims=size)
    return replace(scan, pixels=negpy_core.resize_area(np.ascontiguousarray(pixels), size), ir=ir, shrunk=size[0] / w)


def _too_large(load: PreviewLoadTask) -> bool:
    """Whether the whole stitch, which is put together from its parts at full size, would fill the memory."""
    memory, stitch = total_system_memory_bytes(), load.stitch
    if memory is None or not stitch_active(stitch):
        return False
    w, h = stitch.stitch_canvas
    planes = len(stitch.stitch_paths) + 5  # each part on the canvas, and the steps of the blend
    return planes * w * h * 12 > memory * _STITCH_SHARE


_ALIKE = 0.05  # of the mean light, between a preview and its own scan
_UNLIT = 0.002  # A scan darker than this is mostly noise, which differs more.


def _alike(preview: np.ndarray, scan: np.ndarray) -> bool:
    """Whether the preview shows the scan. The file can be another one by now, with the same name and size."""
    small, large = (negpy_core.resize_area(np.ascontiguousarray(pixels), (24, 16)) for pixels in (preview, scan))
    return float(np.abs(small - large).mean()) <= _ALIKE * max(float(large.mean()), _UNLIT)


class SharpViewWorker(QObject):
    """Prints the part of the photo in view at the pixels of the screen, on a thread and an engine of its own, so an
    edit never waits for it. It keeps the whole scan of one photo."""

    finished = pyqtSignal(object, object)  # request, its two parts, or None where it failed or was outdated
    whole_ready = pyqtSignal(object)  # pixels, or None where it failed or another photo opened
    version_ready = pyqtSignal(int, object, object)  # round, ExposureConfig, the picture and its half

    def __init__(self) -> None:
        super().__init__()
        self._previews = PreviewManager(whole=True)
        self._view: Optional[SharpView] = None
        self._scan: Optional[tuple[tuple, Source]] = None
        self._scan_of: Optional[PreviewLoadTask] = None  # the load that asked for it last
        self._refused: Optional[tuple[tuple, str]] = None  # what `_scan` would have been, and why it is not
        # Written by the UI thread. Work for anything else stops at its next step.
        self.wanted: Optional[SharpRequest] = None
        self.versions: Optional[VersionsRequest] = None
        self.whole: Optional[SharpRequest] = None

    @pyqtSlot()
    def begin(self) -> None:
        """On its own thread, before anything else: a repair of the whole scan must not hold up the app."""
        negpy_core.set_beside_thread(True)

    def _loads_another(self, request: SharpRequest) -> bool:
        return self.wanted is None or _task_decode_sig(self.wanted.load) != _task_decode_sig(request.load)

    def _outdated(self, request: SharpRequest) -> bool:
        return self.wanted is None or self.wanted.key != request.key

    @pyqtSlot(object)
    def draw(self, request: SharpRequest) -> None:
        parts: Any = None
        try:
            scan = self._source(request)
            if scan is not None and not self._outdated(request):
                if self._view is None:
                    self._view = SharpView()
                self._view.keep(before=request.before is not None, by_cpu=request.shown is not None and request.shown.by_cpu)
                parts = self._parts(self._view, request, scan)
        except InterruptedError:
            pass
        except Exception:
            logger.exception("The sharp view failed for %s", request.load.file_path)
        self.finished.emit(request, parts)

    @pyqtSlot(object, int)
    def draw_whole(self, request: SharpRequest, long_edge: int) -> None:
        """The whole photo of `request`, for a file."""
        pixels = None
        try:
            scan = None if self.whole is not request else self._source(request)
            if scan is not None and request.shown is not None:
                if self._view is None:
                    self._view = SharpView()
                pixels = self._view.draw_whole(request.shown, scan, long_edge, lambda: self.whole is not request)
        except InterruptedError:
            pass
        except Exception:
            logger.exception("The print of the whole photo failed for %s", request.load.file_path)
        self.whole_ready.emit(pixels)

    @pyqtSlot(object)
    def draw_versions(self, request: VersionsRequest) -> None:
        """Hand over each version as soon as it is printed."""
        shown, reader = request.photo.shown, None
        coming: deque = deque()  # in the reader, oldest first

        def outdated() -> bool:
            return self.versions is not request

        try:
            scan = None if outdated() else self._source(request.photo)
            if scan is None or shown is None:
                return
            if self._view is None:
                self._view = SharpView()
            for i, exposure in enumerate(request.exposures, 1):
                version = replace(shown, config=replace(shown.config, exposure=exposure))
                part = self._view.draw_version(version, scan, request.long_edge, outdated)
                if part is None:
                    return
                reader = reader or self._view.reader(get_display_lut(*request.display))
                reader.start(part.texture, (0, 0, *part.rect[2:]))
                part.texture.destroy()
                coming.append(exposure)
                # Each is read back while the GPU prints the next.
                while len(coming) > (i < len(request.exposures)):
                    with reader.take() as levels:
                        pictures = [ImageConverter.from_rgb32(level) for level in levels]
                    self.version_ready.emit(request.number, coming.popleft(), pictures)
        except InterruptedError:
            pass
        except Exception:
            logger.exception("The versions for the proof view failed for %s", request.photo.load.file_path)
        finally:
            if reader is not None:
                reader.close()
            self.rest()

    def scan_of(self, load: PreviewLoadTask) -> Optional[np.ndarray]:
        """The pixels of `load`, for the UI thread to read, or None. `_scan_of` is written last."""
        held = self._scan if self._scan_of is load else None
        return None if held is None else held[1].pixels

    def _parts(self, view: SharpView, request: SharpRequest, scan: Source) -> Optional[tuple]:
        parts = []
        for photo, before in ((request.shown, False), (request.before, True)):
            part = None
            if photo is not None:
                part = view.draw(photo, scan, request.view, request.scale, lambda: self._outdated(request), before)
                if part is None:
                    return None
            parts.append(part)
        return tuple(parts)

    def _source(self, request: SharpRequest) -> Optional[Source]:
        if self._scan is not None and self._scan_of is request.load:
            return self._scan[1]
        # Its own loads share no cache, so the file's hash stays out of it.
        load = replace(request.load, full_resolution=True, use_splash=False, file_hash=None)
        paths = _task_decode_paths(load)
        # The file, or the infrared shot beside it, can be another one under the same name.
        sig = request.load.file_hash, camera_ir_token(*paths), _task_decode_sig(load)
        if self._scan is not None and self._scan[0] == sig:
            self._scan_of = request.load
            return self._scan[1]
        if self._refused is not None and sig == self._refused[0]:
            raise ValueError(self._refused[1])
        self.forget()
        if _too_large(load):
            self._refused = sig, _TOO_LARGE
            raise ValueError(_TOO_LARGE)

        def stale() -> bool:
            return self._loads_another(request)

        with _DECODE_MEMORY_GATE.hold("prefetch", paths, abandoned=stale) as entered:
            if not entered or stale():
                return None
            # On every core it would hold up a zoom or a pan.
            _in_background(True)
            try:
                pixels, _dims, metadata = load_preview_task(self._previews, load, stale)
            except MemoryError:
                self._refused = sig, _TOO_LARGE  # or every edit would decode it again
                raise
            finally:
                _in_background(False)
        shown = request.shown or request.before
        if shown is not None and not _alike(shown.preview.pixels, pixels):
            self._refused = sig, _REPLACED
            raise ValueError(_REPLACED)
        # No other render uses it with ICE.
        ir = None if metadata.get("ice_status") else metadata.get("ir_preview")
        source = _fitting(Source(pixels, ir, metadata.get("detect_preview"), int(metadata.get("orientation") or 1)))
        self._scan, self._scan_of = (sig, source), request.load
        return source

    @pyqtSlot()
    def rest(self) -> None:
        """Nothing is left to print for now."""
        if self._view is not None:
            self._view.rest()

    @pyqtSlot()
    def forget(self) -> None:
        self._scan = self._scan_of = self._refused = None
        if self._view is not None:
            self._view.forget()

    @pyqtSlot()
    def destroy(self) -> None:
        self._scan = self._scan_of = None
        if self._view is not None:
            self._view.destroy()
            self._view = None
