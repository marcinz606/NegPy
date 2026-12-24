"""The first-use download of an opt-in model: Search by Meaning and AI dust detection."""

from __future__ import annotations

from negpy.kernel.system.i18n import tr

from typing import Callable, Optional

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import QDialog, QHBoxLayout, QLabel, QProgressBar, QPushButton, QVBoxLayout, QWidget

from negpy.desktop.view.styles.templates import hint_label, pin_dialog_default, wrap_tooltip
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.dialog_geometry import remember_dialog_geometry
from negpy.desktop.view.widgets.update_dialog import _own
from negpy.kernel.system.logging import get_logger
from negpy.services.assets import dust_model, semantic_model
from negpy.services.assets.model_download import ModelDownloadError

logger = get_logger(__name__)


def _mb(value: int) -> str:
    return f"{value / 1_048_576:.0f} MB"


class ModelDownloadWorker(QThread):
    """Runs *download*, reporting bytes as they land."""

    progress = pyqtSignal(int, int)
    ready = pyqtSignal()
    failed = pyqtSignal(str)

    def __init__(self, download: Callable[..., None]) -> None:
        super().__init__()
        self._download = download
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        try:
            self._download(
                on_progress=lambda done, total: self.progress.emit(done, total),
                is_cancelled=lambda: self._cancelled,
            )
        except ModelDownloadError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:
            logger.exception("Model download failed")
            self.failed.emit(tr("Download failed: {exc}", exc=exc))
        else:
            self.ready.emit()


class ModelDownloadDialog(QDialog):
    """accept() once the model is on disk; reject() on Cancel or a closed window --
    the caller only turns its feature on after accept()."""

    def __init__(self, title: str, text: str, download: Callable[..., None], parent: Optional[QWidget] = None, *, repo=None) -> None:
        super().__init__(parent)
        self._download = download
        self._worker: Optional[ModelDownloadWorker] = None

        self.setWindowTitle(title)
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.WindowCloseButtonHint)
        self.setModal(True)
        self.resize(420, 180)

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(THEME.space_xl)

        heading = QLabel(tr("Download the Model"))
        heading.setStyleSheet(f"color: {THEME.text_primary}; font-size: {THEME.font_size_title}px; font-weight: bold;")
        root.addWidget(heading)

        self.subtitle = QLabel(text)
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
        self.bar.setStyleSheet(f"""
            QProgressBar {{ background-color: {THEME.border_primary}; border: none; border-radius: {THEME.radius_sm}px; }}
            QProgressBar::chunk {{ background-color: {THEME.status_success}; border-radius: {THEME.radius_sm}px; }}
        """)
        root.addWidget(self.bar)

        actions = QHBoxLayout()
        actions.addStretch()
        self.cancel_button = QPushButton(tr("Cancel"))
        self.cancel_button.setToolTip(wrap_tooltip(tr("Stop the download and leave this feature off.")))
        self.cancel_button.clicked.connect(self.reject)
        actions.addWidget(self.cancel_button)
        self.download_button = QPushButton(tr("Download"))
        self.download_button.setToolTip(wrap_tooltip(tr("Fetch the model once; it stays on this computer.")))
        self.download_button.clicked.connect(self._on_download)
        actions.addWidget(self.download_button)
        pin_dialog_default(self.download_button, self.cancel_button)
        root.addLayout(actions)
        remember_dialog_geometry(self, repo, "model_download")

    def _on_download(self) -> None:
        self.download_button.setEnabled(False)
        self.bar.setVisible(True)
        self._set_status(tr("Downloading…"))

        self._worker = ModelDownloadWorker(self._download)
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
        # The worker outlives this window (see _own in update_dialog.py), so closing
        # need not block on a socket read. It stops at the next chunk and drops the
        # part file.
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
        super().reject()


def clip_download_dialog(parent: Optional[QWidget], repo) -> ModelDownloadDialog:
    text = tr(
        "A one-time download ({MODEL_DOWNLOAD_SIZE}) lets the Film Strip search by plain-language description.",
        MODEL_DOWNLOAD_SIZE=semantic_model.MODEL_DOWNLOAD_SIZE,
    )
    return ModelDownloadDialog(tr("Search by Meaning"), text, semantic_model.download_clip_model, parent, repo=repo)


def dust_download_dialog(parent: Optional[QWidget], repo) -> ModelDownloadDialog:
    text = tr(
        "A one-time download ({MODEL_DOWNLOAD_SIZE}) from Hugging Face finds dust with an AI model. "
        "It runs on this computer, and no picture is sent.",
        MODEL_DOWNLOAD_SIZE=dust_model.MODEL_DOWNLOAD_SIZE,
    )
    return ModelDownloadDialog(tr("AI Dust Detection"), text, dust_model.download_model, parent, repo=repo)
