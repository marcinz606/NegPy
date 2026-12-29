"""Small photos of a roll that is not open, read off the UI thread."""

from __future__ import annotations

import os
import threading
from typing import Any, Iterable

from PIL import Image
from PyQt6.QtCore import QObject, QRunnable, pyqtSignal
from PyQt6.QtGui import QImage

from negpy.kernel.image.logic import calculate_file_hash
from negpy.services.assets.half_frame import half_hash
from negpy.services.assets.rolls import roll_edit_hash
from negpy.services.assets.thumbnails import get_thumbnail_worker, thumbnail_cache_key

# A preview reads at most this many files, however long the roll is.
MAX_PHOTOS = 6


def spread(paths: Iterable[str], limit: int = MAX_PHOTOS) -> list[str]:
    """At most *limit* of the paths, evenly spaced through the roll in name order."""
    ordered = sorted(paths)
    count = min(limit, len(ordered))
    return [ordered[i * len(ordered) // count] for i in range(count)]


def roll_photo(path: str, roll_id: str, store: Any, process_mode: str = "") -> QImage:
    """The photo's cached thumbnail, else the preview inside the file; null when it has neither.
    Never a full RAW decode, and never a cache write: the Film Strip owns what is cached."""
    if not os.path.isfile(path):
        return QImage()
    file_hash = calculate_file_hash(path)
    keys = [thumbnail_cache_key(file_hash, True)]
    keys += [thumbnail_cache_key(h, False) for h in (roll_edit_hash(file_hash, roll_id), file_hash, half_hash(file_hash, 1))]
    image = next((found for key in keys if isinstance(found := store.get_thumbnail(key), Image.Image)), None)
    if image is None:
        image = get_thumbnail_worker(path, file_hash, process_mode=process_mode, fast_only=True)
    if image is None:
        return QImage()
    rgb = image.convert("RGB")
    return QImage(rgb.tobytes(), rgb.width, rgb.height, 3 * rgb.width, QImage.Format.Format_RGB888).copy()


class RollPhotosSignals(QObject):
    loaded = pyqtSignal(int, QImage)  # the photo's place in the list


class RollPhotosJob(QRunnable):
    """Reads the photos one at a time, and stops before the next one once cancelled.
    Keeps QRunnable's auto-delete, so a started job outlives a card that goes away first."""

    def __init__(self, paths: list[str], roll_id: str, store: Any, process_mode: str) -> None:
        super().__init__()
        self.signals = RollPhotosSignals()
        self._args = (roll_id, store, process_mode)
        self._paths = paths
        self._cancelled = threading.Event()

    def cancel(self) -> None:
        self._cancelled.set()

    def run(self) -> None:
        for place, path in enumerate(self._paths):
            if self._cancelled.is_set():
                return
            image = roll_photo(path, *self._args)
            if not self._cancelled.is_set():
                self.signals.loaded.emit(place, image)
