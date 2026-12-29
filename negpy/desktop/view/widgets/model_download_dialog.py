"""First-run download of an optional model: opt-in, cancellable, and built on update_dialog.py's
DownloadWorker idiom rather than the release-specific code around it.
"""

from __future__ import annotations

from negpy.kernel.system.i18n import tr

from functools import partial
from pathlib import Path
from typing import Callable, Optional

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import QDialog, QHBoxLayout, QLabel, QProgressBar, QPushButton, QTextBrowser, QVBoxLayout, QWidget
from photo_upright import MODELS

from negpy.desktop.view.styles.templates import hint_label, pin_dialog_default, wrap_tooltip
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.dialog_geometry import remember_dialog_geometry
from negpy.desktop.view.widgets.update_dialog import _own
from negpy.kernel.system.config import APP_CONFIG
from negpy.kernel.system.logging import get_logger
from negpy.kernel.system.paths import get_resource_path
from negpy.services.assets import white_model
from negpy.services.assets.model_download import ModelDownloadError
from negpy.services.assets.orient_model import download_orient_model
from negpy.services.assets.semantic_model import MODEL_DOWNLOAD_SIZE, download_clip_model

logger = get_logger(__name__)


def megabytes(value: int) -> str:
    return f"{value / 1_048_576:.0f} MB"


class ModelDownloadWorker(QThread):
    """Runs one model's download, reporting bytes as they land."""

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


class _ModelDownload:
    """The body of a download dialog. accept() once the model is on disk; reject() on Cancel or a
    closed window -- the caller only turns the setting on after accept()."""

    def _build(
        self, download: Callable[..., None], *, title: str, subtitle: str, cancel_tip: str, size: tuple[int, int], license_path: str = ""
    ) -> None:
        self._download = download
        self._worker: Optional[ModelDownloadWorker] = None

        self.setWindowTitle(title)
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.WindowCloseButtonHint)
        self.setModal(True)
        self.resize(*size)

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(THEME.space_xl)

        heading = QLabel(tr("Download the Model"))
        heading.setStyleSheet(f"color: {THEME.text_primary}; font-size: {THEME.font_size_title}px; font-weight: bold;")
        root.addWidget(heading)

        self.subtitle = QLabel(subtitle)
        self.subtitle.setWordWrap(True)
        self.subtitle.setStyleSheet(f"color: {THEME.text_secondary}; font-size: {THEME.font_size_base}px;")
        root.addWidget(self.subtitle)

        if license_path:
            self.license = QTextBrowser()
            self.license.setOpenExternalLinks(True)
            self.license.setMarkdown(Path(get_resource_path(license_path)).read_text(encoding="utf-8"))
            root.addWidget(self.license, 1)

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
        self.cancel_button.setToolTip(wrap_tooltip(cancel_tip))
        self.cancel_button.clicked.connect(self.reject)
        actions.addWidget(self.cancel_button)
        self.download_button = QPushButton(tr("Accept and Download") if license_path else tr("Download"))
        self.download_button.setToolTip(wrap_tooltip(tr("Fetch the model once; NegPy keeps it on this computer.")))
        self.download_button.clicked.connect(self._on_download)
        actions.addWidget(self.download_button)
        pin_dialog_default(self.download_button, self.cancel_button)
        root.addLayout(actions)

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
            self._set_status(tr("Downloading: {value} of {value1}", value=megabytes(done), value1=megabytes(total)))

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


class ClipDownloadDialog(_ModelDownload, QDialog):
    def __init__(self, parent: Optional[QWidget] = None, *, repo=None) -> None:
        super().__init__(parent)
        self._build(
            download_clip_model,
            title=tr("Search by Meaning"),
            subtitle=tr(
                "A one-time download ({MODEL_DOWNLOAD_SIZE}) lets the Film Strip search by plain-language description.",
                MODEL_DOWNLOAD_SIZE=MODEL_DOWNLOAD_SIZE,
            ),
            cancel_tip=tr("Stop the download and keep search by meaning off."),
            size=(420, 180),
        )
        remember_dialog_geometry(self, repo, "clip_download")


class OrientDownloadDialog(_ModelDownload, QDialog):
    """Fetches *model*, by default the one in use."""

    def __init__(self, parent: Optional[QWidget] = None, *, repo=None, model: Optional[str] = None) -> None:
        super().__init__(parent)
        model = model or APP_CONFIG.orient_model
        self._build(
            partial(download_orient_model, model),
            title=tr("Auto Orient"),
            subtitle=tr(
                "A one-time download ({size}) lets NegPy see which way up a photo is and turn it upright.",
                size=megabytes(MODELS[model].bytes),
            ),
            cancel_tip=tr("Close without downloading the model."),
            size=(420, 180),
        )
        remember_dialog_geometry(self, repo, "orient_download")


class WhiteDownloadDialog(_ModelDownload, QDialog):
    def __init__(self, parent: Optional[QWidget] = None, *, repo=None) -> None:
        super().__init__(parent)
        self._build(
            white_model.download_white_model,
            title=tr("ML AWB"),
            subtitle=tr(
                "A one-time download ({size}) of CACM, a model that reads the color of the light. "
                "It is built on Meta's DINOv3, so its license applies to you:",
                size=megabytes(white_model.MODEL_BYTES),
            ),
            cancel_tip=tr("Stop the download and keep ML AWB off."),
            size=(560, 520),
            license_path=white_model.MODEL_LICENSE,
        )
        remember_dialog_geometry(self, repo, "white_download")
