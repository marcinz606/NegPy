"""Album cover thumbnails: a small preview per frame, decoded off the UI thread.

The album page shows a strip of frames per card. Those previews are not the Film
Strip's thumbnails: a cover is drawn before the roll is ever opened, so it comes
from the source file's own small preview, not from a render of a roll that has no
settings yet.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Optional

from PIL import Image
from PyQt6.QtCore import QObject, QThread, pyqtSignal, pyqtSlot

from negpy.kernel.image.logic import prepare_thumbnail
from negpy.kernel.system.config import APP_CONFIG
from negpy.kernel.system.logging import get_logger
from negpy.services.assets.thumbnails import decode_bounded_source_preview, preview_positive

logger = get_logger(__name__)

# The cover strips are small; a preview bigger than this is wasted work.
COVER_EDGE = 256


@dataclass(frozen=True)
class AlbumCoverTask:
    """One frame's cover preview."""

    roll_id: str
    path: str


class AlbumCoverWorker(QObject):
    """Decodes cover previews one file at a time, off the GUI thread."""

    cover_ready = pyqtSignal(str, str, object)  # roll id, path, PIL image or None

    def __init__(self) -> None:
        super().__init__()
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    @pyqtSlot(object)
    def generate(self, task: AlbumCoverTask) -> None:
        try:
            image = self._cover(task.path)
        except Exception:
            logger.exception("Album cover failed")
            image = None
        if self._cancel.is_set():
            return
        self.cover_ready.emit(task.roll_id, task.path, image)

    def _cover(self, path: str) -> Optional[Image.Image]:
        """The frame's small preview, inverted like a print so the card reads as a picture."""
        preview = decode_bounded_source_preview(path, max_edge=COVER_EDGE, fast_only=True)
        if preview is None:
            return None
        preview.thumbnail((COVER_EDGE, COVER_EDGE), Image.Resampling.LANCZOS)
        return prepare_thumbnail(preview_positive(preview), APP_CONFIG.thumbnail_size)


class AlbumCoverPreview(QObject):
    """GUI-thread handle on the cover worker."""

    cover_ready = pyqtSignal(str, str, object)
    _request = pyqtSignal(object)

    def __init__(self, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        # Started on first use: a running QThread aborts if destroyed without quit().
        self._thread = QThread()
        self._worker = AlbumCoverWorker()
        self._worker.moveToThread(self._thread)
        self._request.connect(self._worker.generate)
        self._worker.cover_ready.connect(self.cover_ready)

    def request(self, roll_id: str, path: str) -> None:
        if not self._thread.isRunning():
            self._thread.start()
        self._request.emit(AlbumCoverTask(roll_id, path))

    def request_many(self, tasks: list[AlbumCoverTask]) -> None:
        for task in tasks:
            self.request(task.roll_id, task.path)

    def shutdown(self) -> None:
        self._worker.cancel()
        if self._thread.isRunning():
            self._thread.quit()
            self._thread.wait()
