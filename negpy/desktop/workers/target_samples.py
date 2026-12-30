"""Prints of a few frames for the targets page, made again at each change of a target, on the GPU like the proof
view's (`RenderWorker.build_proof`), in a thread and with an ImageProcessor of their own."""

from __future__ import annotations

import threading
from collections import deque
from contextlib import suppress
from dataclasses import replace
from typing import Any, NamedTuple, Optional

import numpy as np
from PyQt6.QtCore import QObject, QSizeF, QThread, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QImage
from PyQt6.QtWidgets import QApplication

from negpy.desktop.converters import ImageConverter
from negpy.domain.models import WorkspaceConfig
from negpy.infrastructure.display.color_mgmt import get_display_lut
from negpy.infrastructure.gpu.resources import GPUTexture, RgbFrame
from negpy.kernel.system.config import APP_CONFIG
from negpy.kernel.system.logging import get_logger
from negpy.services.rendering.display_reader import DisplayReader
from negpy.services.rendering.image_processor import ImageProcessor

logger = get_logger(__name__)

#: The long edge of a print, at most. The meters read the print's own size, so it is the canvas's own unless Preview
#: size is set higher: eight of those would make every drag wait.
SAMPLE_PX = 1600


def _print_px() -> float:
    return float(min(SAMPLE_PX, APP_CONFIG.preview_render_size))


def prints_with_auto(config: WorkspaceConfig) -> bool:
    """Whether the targets move this one's print."""
    return config.exposure.auto_exposure or config.exposure.auto_normalize_contrast


class SampleFrame(NamedTuple):
    """One frame the page shows."""

    name: str  # Bright, Normal, Flat or Dark; "" for one the user chose
    info: dict
    config: WorkspaceConfig
    stand_in: QImage  # its thumbnail, until the first print; null when that has another crop
    shape: QSizeF = QSizeF()  # what its print will have, as far as known

    @property
    def auto(self) -> bool:
        return prints_with_auto(self.config)


class SampleSetup(NamedTuple):
    """What the prints of every sample share."""

    preview_service: Any
    live_preview_service: Any  # read for a frame that is decoded already, never written
    color_space: str
    icc_input: bool
    gpu_enabled: bool


class _Source(NamedTuple):
    """What each print of one frame starts from."""

    pixels: np.ndarray
    name: str
    config: WorkspaceConfig
    extra: dict


class _Order(NamedTuple):
    """What the newest request asks for."""

    request: int = 0
    auto: bool = True
    display: tuple = ()  # as `AppController.display_transform_params`


class _SampleWorker(QObject):
    """Reads each frame once and prints it for the newest order. The targets are global, so a print made while they
    change is followed by one for the order that came with the change. A frame has one print on the way at a time:
    the next one waits until the window has taken it, so a busy window skips prints instead of falling behind."""

    ready = pyqtSignal(int)  # `take` has a print of this frame
    failed = pyqtSignal(int)

    def __init__(self, frames: list[SampleFrame], setup: SampleSetup) -> None:
        super().__init__()
        self._frames = dict(enumerate(frames))
        self._setup = setup
        self._lock = threading.Lock()
        self._order = _Order()
        self._stopped = False
        self._sources: dict[int, _Source] = {}
        self._unread = sorted(self._frames, key=lambda i: not frames[i].stand_in.isNull())  # empty places first
        self._resting: set[int] = set()  # kept, but not printed
        self._printed_for: dict[int, int] = {}  # the request of each frame's last print
        self._under_way: set[int] = set()  # frames with a print that `take` has not handed over
        self._done: dict[int, tuple[int, list[QImage]]] = {}
        self._gpu = setup.gpu_enabled
        self._processor: Optional[ImageProcessor] = None
        # What the meters read from each frame: the engine keeps one frame's at a time.
        self._readings: dict[int, tuple] = {}
        self._reader: Optional[DisplayReader] = None
        self._reader_display: tuple = ()
        self._coming: deque[tuple[int, int]] = deque()  # (frame, request) of the prints in the reader

    def want(self, auto: bool, display: tuple) -> int:
        """Thread-safe: print every frame again, in place of what still waits."""
        with self._lock:
            self._order = _Order(self._order.request + 1, auto, display)
            return self._order.request

    def take(self, i: int) -> Optional[tuple[int, list[QImage]]]:
        """Thread-safe: (request, the print and its half) of frame `i`, once for each `ready`. None once it is dropped."""
        with self._lock:
            self._under_way.discard(i)
            return self._done.pop(i, None) if i in self._frames else None

    def add(self, i: int, frame: SampleFrame) -> None:
        """Thread-safe: print this one too, and read it before the others that wait."""
        with self._lock:
            self._frames[i] = frame
            self._unread.insert(0, i)

    def drop(self, i: int) -> None:
        """Thread-safe: no more prints of this one."""
        with self._lock:
            self._frames.pop(i, None)

    def rest(self, i: int, resting: bool) -> None:
        """Thread-safe: keep what was read of this one, and print it again only once it no longer rests."""
        with self._lock:
            (self._resting.add if resting else self._resting.discard)(i)

    def _forget_dropped(self) -> None:
        with self._lock:
            for kept in (self._sources, self._readings, self._printed_for, self._done):
                for i in kept.keys() - self._frames.keys():
                    del kept[i]
            self._under_way &= self._frames.keys()
            self._resting &= self._frames.keys()
            self._unread = [i for i in self._unread if i in self._frames]

    def stop(self) -> None:
        self._stopped = True

    def _due(self) -> Optional[tuple[int, _Order]]:
        """The next print: of the frame whose picture is the oldest, so a long drag moves all."""
        with self._lock:
            last = {i: self._printed_for.get(i, 0) for i in self._sources if i not in self._under_way | self._resting}
            behind = [i for i, request in last.items() if request < self._order.request]
            return (min(behind, key=last.__getitem__), self._order) if behind else None

    def _next_unread(self) -> Optional[int]:
        with self._lock:
            i = next((i for i in self._unread if i not in self._resting), None)
            if i is not None:
                self._unread.remove(i)
            return i

    @pyqtSlot()
    def run(self) -> None:
        while not self._stopped:
            self._forget_dropped()
            due = self._due()
            if due is not None:
                self._print(*due)
                self._hand_over(behind=1)  # it is read back while the GPU prints the next one
            elif self._coming:
                self._hand_over(behind=0)
            elif (i := self._next_unread()) is not None:
                self._read(i)
            else:
                break

    @pyqtSlot()
    def close(self) -> None:
        """Free the GPU memory and end the thread."""
        if self._reader is not None:
            self._reader.close()
            self._reader = None
        if self._processor is not None:
            self._processor.destroy_all()
        thread = self.thread()
        if thread is not None:
            thread.quit()

    def _fail(self, i: int, doing: str) -> None:
        frame = self._frames.get(i)
        logger.exception("The targets page could not %s %s", doing, frame and frame.info.get("name"))
        self._sources.pop(i, None)
        self.failed.emit(i)

    def _read(self, i: int) -> None:
        frame = self._frames.get(i)
        if frame is None:
            return
        try:
            self._sources[i] = self._source(frame)
        except Exception:
            self._fail(i, "read")

    def _source(self, frame: SampleFrame) -> _Source:
        from negpy.desktop.workers.render import _decode_asset_preview_with_meta, _peek_asset_preview_with_meta, gain_slices_for_asset
        from negpy.features.process.capture_color import wb_only_cam_xyz
        from negpy.services.assets.half_frame import asset_slice, is_composite

        info, config, setup = frame.info, frame.config, self._setup
        half = None if is_composite(info) else asset_slice(info)
        if self._processor is None:
            self._processor = ImageProcessor(use_gpu=self._gpu)
        read = _peek_asset_preview_with_meta(setup.live_preview_service, info, config, setup.color_space, half_slice=half)
        if read is None:
            read = _decode_asset_preview_with_meta(
                setup.preview_service, info, config, setup.color_space, cache_for_navigation=False, half_slice=half
            )
        pixels, meta = read
        cam_xyz = meta.get("cam_xyz")
        small = self._processor.proof_source(
            pixels,
            config,
            info["hash"],
            _print_px(),
            ir_buffer=None if meta.get("ice_status") else meta.get("ir_preview"),
            detect_buffer=meta.get("detect_preview"),
            gain_slices=gain_slices_for_asset(info),
            source_orientation=meta.get("orientation", 1),
            always=True,  # or each print of a small photo would make its repairs again
        )
        self._processor.release_source_cache()
        assert small is not None
        extra = {
            "cam_xyz": wb_only_cam_xyz(cam_xyz) if setup.icc_input else cam_xyz,
            "camera_wb": meta.get("camera_wb"),
            "skip_flatfield": True,
            "source_baked": True,
            "window": small.window,
        }
        return _Source(small.pixels, small.name, small.settings, extra)

    def _print(self, i: int, order: _Order) -> None:
        source, processor = self._sources[i], self._processor
        assert processor is not None
        config = source.config
        if not order.auto:
            config = replace(config, exposure=replace(config.exposure, auto_exposure=False, auto_normalize_contrast=False))
        self._printed_for[i] = order.request
        with self._lock:
            self._under_way.add(i)
        if i in self._readings:
            processor.hold_readings(self._readings[i])
        try:
            result, metrics = processor.run_pipeline(
                source.pixels,
                config,
                source.name,
                render_size_ref=_print_px(),
                prefer_gpu=self._gpu,
                readback_metrics=False,
                wants_uv_grid=False,
                **source.extra,
            )
        except Exception:
            self._fail(i, "print")
            return
        self._readings[i] = processor.held_readings()
        rect = metrics.get("content_rect")
        if isinstance(result, GPUTexture) and not isinstance(result, RgbFrame):
            try:
                reader = self._reader_for(order.display)
                self._coming.append((i, order.request))
                reader.start(result, rect or (0, 0, result.width, result.height))
            except Exception:
                self._leave_gpu(i)
            return
        if isinstance(result, GPUTexture):
            result = result.read_rgb()
        x, y, w, h = rect or (0, 0, result.shape[1], result.shape[0])
        # A CPU frame can carry alpha, and ImageConverter.to_qimage takes RGB.
        picture = np.ascontiguousarray(result[y : y + h, x : x + w, :3])
        self._deliver(i, order.request, [ImageConverter.to_qimage(picture, *order.display)])

    def _reader_for(self, display: tuple) -> DisplayReader:
        """The reader that gives the colors of `display`."""
        if self._reader is not None and display != self._reader_display:
            self._hand_over(behind=0)
            if self._reader is not None:
                self._reader.close()
                self._reader = None
        if self._reader is None:
            assert self._processor is not None and self._processor.engine_gpu is not None
            self._reader, self._reader_display = DisplayReader(self._processor.engine_gpu, get_display_lut(*display)), display
        return self._reader

    def _hand_over(self, behind: int) -> None:
        """Read back all but the last `behind` prints."""
        while self._reader is not None and len(self._coming) > behind and not self._stopped:
            try:
                with self._reader.take() as levels:
                    pictures = [ImageConverter.from_rgb32(level) for level in levels]
            except Exception:
                self._leave_gpu()
                return
            i, request = self._coming.popleft()
            self._deliver(i, request, pictures)

    def _deliver(self, i: int, request: int, pictures: list[QImage]) -> None:
        with self._lock:
            self._done[i] = (request, pictures)
        self.ready.emit(i)

    def _leave_gpu(self, *more: int) -> None:
        """The GPU is gone, or has no room for the picture: the CPU makes the prints that did not come back, and the rest."""
        logger.warning("A print for the targets page did not come back from the GPU; the CPU prints the rest", exc_info=True)
        self._gpu = False
        lost = {i for i, _ in self._coming} | set(more)
        self._coming.clear()
        for i in lost:
            self._printed_for[i] = 0
        with self._lock:
            self._under_way -= lost


# A closed page's thread ends its read by itself, and a QThread destroyed before that takes the process down.
_RUNNING: list["TargetSamples"] = []
_quit_hooked = False


def end_all_samples() -> None:
    for samples in list(_RUNNING):
        samples.stop(wait=True)


class TargetSamples(QObject):
    """GUI-thread handle. `request` prints every frame at the targets as they are now; `printed(frame, request, levels)`
    comes for each, and a new request replaces the prints that still wait."""

    printed = pyqtSignal(int, int, list)
    failed = pyqtSignal(int)
    _kick = pyqtSignal()
    _close = pyqtSignal()

    def __init__(self, frames: list[SampleFrame], setup: SampleSetup) -> None:
        super().__init__()
        self.frames = frames
        self._next = len(frames)  # the number of the next one added
        self._stopped = False
        self._thread = QThread()
        self._worker = _SampleWorker(frames, setup)
        self._worker.moveToThread(self._thread)
        self._kick.connect(self._worker.run)
        self._close.connect(self._worker.close)
        self._worker.ready.connect(self._on_ready)
        self._worker.failed.connect(self.failed)
        self._thread.finished.connect(self._ended)

    def request(self, auto: bool, display: tuple) -> int:
        number = self._worker.want(auto, display)
        if not self._thread.isRunning():
            self._start()
        self._kick.emit()
        return number

    def add(self, frame: SampleFrame) -> int:
        """Print this one too, from the last request on. Its prints come under the returned number."""
        i = self._next
        self._next += 1
        self._worker.add(i, frame)
        self._kick.emit()
        return i

    def drop(self, i: int) -> None:
        self._worker.drop(i)
        self._kick.emit()  # frees what it held

    def rest(self, i: int) -> None:
        """No prints of this one until `wake`, which then needs no second read."""
        self._worker.rest(i, True)

    def wake(self, i: int) -> None:
        self._worker.rest(i, False)
        self._kick.emit()

    def _start(self) -> None:
        global _quit_hooked

        _RUNNING.append(self)
        app = QApplication.instance()
        if app is not None and not _quit_hooked:
            _quit_hooked = True
            app.aboutToQuit.connect(end_all_samples)
        self._thread.start()

    def _on_ready(self, i: int) -> None:
        taken = self._worker.take(i)
        if self._stopped or taken is None:
            return
        self._kick.emit()  # its next print waited for this
        self.printed.emit(i, *taken)

    def stop(self, wait: bool = False) -> None:
        """No more prints. The thread ends once the frame it reads is done."""
        self._stopped = True
        self._worker.stop()
        self._close.emit()
        if wait:
            self._thread.wait()
            self._ended()

    def _ended(self) -> None:
        with suppress(ValueError):
            _RUNNING.remove(self)
