"""Estimate from Roll: reads the roll's negatives and works out one Flat Field from their clear border."""

import os
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Optional

from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot

from negpy.desktop.workers.render import _DECODE_WORKERS, _PREVIEW_BATCH_SLOT_BYTES, _scaled_worker_limit
from negpy.features.flatfield.from_roll import FrameLevels, RollFlatField, estimate_roll_flat, read_levels
from negpy.features.flatfield.logic import to_sensor_layout
from negpy.kernel.system.config import APP_CONFIG
from negpy.kernel.system.logging import get_logger
from negpy.kernel.system.memory import available_system_memory_bytes

logger = get_logger(__name__)


@dataclass(frozen=True)
class FlatFieldRollTask:
    """The files to read, in the order of the roll."""

    files: tuple[str, ...]


class FlatFieldRollWorker(QObject):
    progress = pyqtSignal(int, int, str)
    finished = pyqtSignal(object, int, int)  # RollFlatField, frames read, frames not read
    cancelled = pyqtSignal()
    error = pyqtSignal(str)

    def __init__(self, preview_service) -> None:
        super().__init__()
        self._preview_service = preview_service
        self._cancel = threading.Event()

    @pyqtSlot()
    def cancel(self) -> None:
        self._cancel.set()

    def arm(self) -> None:
        self._cancel.clear()

    @pyqtSlot(FlatFieldRollTask)
    def process(self, task: FlatFieldRollTask) -> None:
        try:
            frames = self._read_all(task)
            read = len(frames)
            # The light's shape is in sensor position, so frames of another size cannot join.
            sizes = Counter(f.spread.shape for f in frames)
            frames = [f for f in frames if f.spread.shape == sizes.most_common(1)[0][0]]
            result = None if self._cancel.is_set() else estimate_roll_flat(frames)
        except Exception as e:
            logger.exception("Estimate from Roll failed")
            self.error.emit(str(e))
            return
        if result is None or self._cancel.is_set():
            self.cancelled.emit()
        else:
            self._log(result, read)
            self.finished.emit(result, read, len(task.files) - read)

    def _read(self, path: str) -> Optional[FrameLevels]:
        """One frame as a Flat Field reference decodes: linear, no white balance, sensor layout."""
        if self._cancel.is_set():
            return None
        try:
            raw, _, meta = self._preview_service.load_linear_preview(path, use_camera_wb=False, full_resolution=False)
            return read_levels(to_sensor_layout(raw, meta.get("orientation", 1)))
        except Exception:
            logger.exception("Estimate from Roll could not read %s", path)
            return None

    def _read_all(self, task: FlatFieldRollTask) -> list[FrameLevels]:
        total = len(task.files)
        found: list[Optional[FrameLevels]] = [None] * total
        cap = _scaled_worker_limit(
            available_system_memory_bytes(), _PREVIEW_BATCH_SLOT_BYTES, min(8, APP_CONFIG.max_workers), _DECODE_WORKERS
        )
        with ThreadPoolExecutor(max_workers=max(1, min(cap, total))) as pool:
            waiting = {pool.submit(self._read, path): i for i, path in enumerate(task.files)}
            for done, future in enumerate(as_completed(waiting), 1):
                index = waiting[future]
                found[index] = future.result()
                self.progress.emit(done, total, os.path.basename(task.files[index]))
        return [f for f in found if f is not None]

    @staticmethod
    def _log(result: RollFlatField, read: int) -> None:
        logger.info(
            "Estimate from Roll: %s, %d of %d frames, halves differ by %.4f, falloff %.1f%%",
            result.reason or "ok",
            result.used,
            read,
            result.halves,
            100.0 * result.falloff,
        )
