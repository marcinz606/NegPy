"""AI dust search of the open frame, off the render thread: a full decode, then the model."""

import threading
from dataclasses import dataclass, field

from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot

from negpy.desktop.workers.render import _DECODE_MEMORY_GATE
from negpy.domain.models import WorkspaceConfig
from negpy.features.process.path import is_mono
from negpy.kernel.system.logging import get_logger
from negpy.services.assets import dust_model
from negpy.services.rendering.image_processor import ImageProcessor

logger = get_logger(__name__)


@dataclass(frozen=True, eq=False)
class DustSearchTask:
    key: str  # dust_model.dust_map_key of the frame
    file_path: str
    config: WorkspaceConfig
    slices: tuple = ()
    stop: threading.Event = field(default_factory=threading.Event)


class DustSearchWorker(QObject):
    progress = pyqtSignal(object, int)  # task, percent
    finished = pyqtSignal(object)
    failed = pyqtSignal(object, str)

    def __init__(self) -> None:
        super().__init__()
        self._processor = ImageProcessor(use_gpu=False)

    @pyqtSlot(object)
    def run(self, task: DustSearchTask) -> None:
        """A stopped task ends without a signal: the controller forgot it when it set ``stop``."""
        try:
            # A prefetch: a click on another frame decodes beside it.
            with _DECODE_MEMORY_GATE.hold("prefetch", task.file_path, abandoned=task.stop.is_set) as entered:
                if not entered or task.stop.is_set():
                    return
                rgb, pooled = self._processor.load_dust_planes(task.file_path, task.config, task.slices)
            found = dust_model.find_dust(
                rgb,
                pooled,
                is_mono(task.config.process),
                on_progress=lambda percent: self.progress.emit(task, percent),
                is_cancelled=task.stop.is_set,
            )
            dust_model.store_map(task.key, found)
        except dust_model.DustSearchCancelled:
            return
        except Exception as error:
            logger.exception("Dust search failed for %s", task.file_path)
            self.failed.emit(task, str(error))
        else:
            self.finished.emit(task)
