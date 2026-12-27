from negpy.kernel.system.i18n import tr
import gc
import os
import threading
from dataclasses import dataclass
from typing import List

from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot

from negpy.domain.models import TiffCompression, WorkspaceConfig
from negpy.kernel.image.logic import calculate_file_hash
from negpy.kernel.system.paths import safe_unlink
from negpy.services.export.frame_merge import MergeCancelled, decode_params, merged_ir_path, write_merged_frame, write_merged_ir
from negpy.services.rendering.image_processor import ImageProcessor


@dataclass(frozen=True)
class FrameMergeTask:
    """``asset`` is a copy of the Film Strip entry."""

    asset: dict
    params: WorkspaceConfig
    out_path: str
    compression: TiffCompression
    kind: str


@dataclass(frozen=True)
class FrameMergeResult:
    asset: dict
    out_path: str
    kind: str = ""
    new_hash: str = ""
    error: str = ""


class FrameMergeWorker(QObject):
    """Writes and verifies each merged TIFF. It deletes nothing; the controller trashes the sources."""

    progress = pyqtSignal(int, int, str)  # current, total, label
    finished = pyqtSignal(list, bool)  # [FrameMergeResult], aborted

    def __init__(self) -> None:
        super().__init__()
        self._processor = ImageProcessor()
        self._cancel = threading.Event()

    @pyqtSlot()
    def cancel(self) -> None:
        self._cancel.set()

    def arm(self) -> None:
        """Clears a Stop left from an earlier run. Called on the GUI thread before dispatch,
        so a Stop pressed before the queued run starts is kept."""
        self._cancel.clear()

    @pyqtSlot(list)
    def run(self, tasks: List[FrameMergeTask]) -> None:
        results: List[FrameMergeResult] = []
        aborted = False
        try:
            for i, task in enumerate(tasks):
                if self._cancel.is_set():
                    aborted = True
                    break
                self.progress.emit(i + 1, len(tasks), os.path.basename(task.out_path))
                try:
                    # _load_source_f32, not _decode_oriented_f32: only it assembles a stitch.
                    params = decode_params(task.params, task.kind)
                    f32, ir, _cs = self._processor._load_source_f32(task.asset["path"], params)
                    # The decode cannot stop, so an Abort during it is honored here, before any write.
                    if self._cancel.is_set():
                        raise MergeCancelled(os.path.basename(task.out_path))
                    if ir is not None:
                        write_merged_ir(ir, task.asset["path"], task.out_path, task.compression)
                    try:
                        write_merged_frame(f32, task.asset["path"], task.out_path, params, task.compression, self._cancel.is_set)
                    except BaseException:
                        if ir is not None:
                            safe_unlink(merged_ir_path(task.out_path))
                        raise
                    del f32, ir
                    new_hash = calculate_file_hash(task.out_path)
                    if new_hash.startswith("err_"):
                        raise OSError(tr("Could not read {value} back", value=os.path.basename(task.out_path)))
                    results.append(FrameMergeResult(task.asset, task.out_path, kind=task.kind, new_hash=new_hash))
                except MergeCancelled:
                    # No result: the controller trashes sources only for a result it was handed.
                    aborted = True
                    self._processor.release_source_cache()
                    break
                except Exception as e:
                    results.append(FrameMergeResult(task.asset, task.out_path, kind=task.kind, error=str(e)))
                # A stitch canvas in the single-slot source cache is the largest buffer in the app.
                self._processor.release_source_cache()
                gc.collect()
        finally:
            self.finished.emit(results, aborted)
