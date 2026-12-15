"""The AI analysis, run off the GUI thread.

The segmentation is an ONNX inference on the whole frame, which takes long enough
to freeze the interface. The scene recognition adds a CLIP pass on top. Both run
here so the canvas keeps painting.
"""

from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot

from negpy.kernel.system.logging import get_logger

logger = get_logger(__name__)


class AiAnalysisWorker(QObject):
    """Runs the picture analysis on one frame."""

    # The finished analysis, or the reason it could not run.
    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        self._cancelled = False

    def cancel(self) -> None:
        """Stops the run before it starts. A run already under way finishes."""
        self._cancelled = True

    def arm(self) -> None:
        """Clears a cancel left from an earlier run."""
        self._cancelled = False

    @pyqtSlot(object)
    def analyze(self, image: object) -> None:
        """Analyzes one frame given as an HxWx3 float32 array."""
        if self._cancelled:
            return
        try:
            from negpy.services.ai.analysis import analyze

            result = analyze(image)
        except Exception as error:
            logger.error(f"AI analysis failure: {error}")
            self.error.emit(str(error))
            return
        if self._cancelled:
            return
        self.finished.emit(result)
