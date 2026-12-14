"""First-run ML optical defect model download: opt-in, cancellable, and built on
semantic_download_dialog.py's DownloadWorker idiom.
"""

from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import QDialog, QHBoxLayout, QLabel, QProgressBar, QVBoxLayout, QWidget

from negpy.desktop.view.styles.templates import hint_label, labeled_action, pin_dialog_default
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.dialog_geometry import remember_dialog_geometry
from negpy.desktop.view.widgets.update_dialog import _own
from negpy.features.retouch.defect_model import DefectDownloadError, download_defect_model
from negpy.kernel.system.i18n import tr
from negpy.kernel.system.logging import get_logger

logger = get_logger(__name__)


def _mb(value: int) -> str:
    return f"{value / 1_048_576:.0f} MB"


class DefectDownloadWorker(QThread):
    """Stream the optical defect ONNX model files, reporting bytes as they land."""

    progress = pyqtSignal(int, int)
    ready = pyqtSignal()
    failed = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        try:
            download_defect_model(
                on_progress=lambda done, total: self.progress.emit(done, total),
                is_cancelled=lambda: self._cancelled,
            )
        except DefectDownloadError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:
            logger.exception("Optical defect model download failed")
            self.failed.emit(tr("Download failed: {exc}", exc=exc))
        else:
            self.ready.emit()


class DefectDownloadDialog(QDialog):
    """Accept once the model is on disk; reject on Cancel or window close."""

    def __init__(self, parent: Optional[QWidget] = None, *, repo=None) -> None:
        super().__init__(parent)
        self._worker: Optional[DefectDownloadWorker] = None

        self.setWindowTitle(tr("Optical Removal"))
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.WindowCloseButtonHint)
        self.setModal(True)
        self.resize(420, 180)

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(THEME.space_xl)

        heading = QLabel(tr("Download the Model"))
        heading.setStyleSheet(f"color: {THEME.text_primary}; font-size: {THEME.font_size_title}px; font-weight: bold;")
        root.addWidget(heading)

        self.subtitle = QLabel(tr("A one-time download (about 110 MB) enables neural dust and scratch detection."))
        self.subtitle.setWordWrap(True)
        self.subtitle.setStyleSheet(f"color: {THEME.text_secondary}; font-size: {THEME.font_size_base}px;")
        root.addWidget(self.subtitle)

        self.status = hint_label()
        self.status.setVisible(False)
        root.addWidget(self.status)

        self.bar = QProgressBar()
        self.bar.setFixedHeight(6)
        self.bar.setTextVisible(False)
        self.bar.setRange(0, 0)
        self.bar.setVisible(False)
        root.addWidget(self.bar)

        actions = QHBoxLayout()
        actions.addStretch()
        self.cancel_button = labeled_action("", tr("Cancel"), tr("Stop the download and keep Standard detection."))
        self.cancel_button.clicked.connect(self.reject)
        actions.addWidget(self.cancel_button)
        self.download_button = labeled_action(
            "",
            tr("Download"),
            tr("Fetch the model once; it is cached for every later scan."),
            primary=True,
        )
        self.download_button.clicked.connect(self._on_download)
        actions.addWidget(self.download_button)
        pin_dialog_default(self.download_button, self.cancel_button)
        root.addLayout(actions)
        remember_dialog_geometry(self, repo, "defect_download")

    def _on_download(self) -> None:
        self.download_button.setEnabled(False)
        self.bar.setVisible(True)
        self._set_status(tr("Downloading…"))

        self._worker = DefectDownloadWorker()
        self._worker.progress.connect(self._on_progress)
        self._worker.ready.connect(self._on_ready)
        self._worker.failed.connect(self._on_failed)
        _own(self._worker)
        self._worker.start()

    def _set_status(self, text: str) -> None:
        self.status.setText(text)
        self.status.setVisible(True)

    def _on_progress(self, done: int, total: int) -> None:
        if total > 0:
            if self.bar.maximum() != total:
                self.bar.setRange(0, total)
            self.bar.setValue(done)
            self._set_status(tr("Downloading: {value} of {value1}", value=_mb(done), value1=_mb(total)))

    def _on_ready(self) -> None:
        self.accept()

    def _on_failed(self, message: str) -> None:
        self.bar.setVisible(False)
        self._set_status(message)
        self.download_button.setEnabled(True)

    def reject(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
        super().reject()
