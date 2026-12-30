# SPDX-License-Identifier: GPL-3.0-or-later
"""Modal: run a Plustek Prescan, set a crop window, return TA-normalized scan_window."""

from __future__ import annotations

from negpy.kernel.system.i18n import tr

import negpy_core
import numpy as np
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QPushButton,
    QVBoxLayout,
)

from negpy.desktop.converters import ImageConverter
from negpy.desktop.view.styles.templates import StatusStrip, field_row, labeled_action, pin_dialog_default
from negpy.desktop.view.widgets.dialog_geometry import remember_dialog_geometry
from negpy.desktop.view.widgets.scan_window_label import ScanWindowLabel
from negpy.desktop.workers.scan_worker import PrescanRequest
from negpy.infrastructure.scanners.base import ScannerDevice
from negpy.infrastructure.scanners.params import FilmType, crop_to_scan_window, film_reads_positive
from negpy.infrastructure.scanners.result import ScanResult


def _preview_u8(rgb: np.ndarray, *, invert: bool = False) -> np.ndarray:
    """Scale scan RGB to uint8 for the crop widget (per-channel percentile stretch), inverted for a negative."""
    a = np.ascontiguousarray(rgb, dtype=np.float32)
    if a.ndim == 2:
        a = a[:, :, None]
    return negpy_core.stretch_preview(a, "negative" if invert else "prescan")


class PrescanCropDialog(QDialog):
    """Acquire a low-dpi full-window preview and let the user set the scan crop."""

    def __init__(
        self,
        controller,
        device: ScannerDevice,
        *,
        initial_window: tuple[float, float, float, float] | None = None,
        film_type: str = FilmType.NEGATIVE.value,
        parent=None,
        repo=None,
    ) -> None:
        super().__init__(parent)
        self._controller = controller
        self._device = device
        caps = device.capabilities
        # TA / backend space (what ScanParams.window stores).
        self._scan_window: tuple[float, float, float, float] | None = initial_window
        self._prescan_mirror_x = bool(caps.prescan_mirror_x)
        self._invert = not film_reads_positive(film_type)
        self._dpi = int(caps.prescan_dpi)
        self._progress_format = tr("Prescanning at {dpi} dpi… %p%", dpi=self._dpi)
        self._busy = False
        self._scan_now = False  # set when the user chooses Scan over Apply crop

        self.setWindowTitle(tr("Prescan — Set Crop"))
        self.setModal(True)
        self.resize(720, 560)

        root = QVBoxLayout(self)

        # Acquisition sits at the top, as in the other two preview dialogs; the footer is for
        # leaving. The strip reserves one row: the pass that is running, or the message it left behind.
        self._strip = StatusStrip(lines=1)
        self._retry_btn = labeled_action("", tr("Rescan"), tr("Run the preview pass again"))
        self._retry_btn.setEnabled(False)
        root.addLayout(field_row(tr("Prescan"), self._strip, self._retry_btn))

        self._label = ScanWindowLabel()
        root.addWidget(self._label, 1)

        row = QHBoxLayout()
        self._clear_btn = QPushButton(tr("Clear Crop"))
        self._clear_btn.setToolTip(tr("Scan the full window instead of a crop"))
        self._clear_btn.setEnabled(False)
        self._cancel_btn = QPushButton(tr("Cancel"))
        self._ok_btn = QPushButton(tr("Apply Crop"))
        self._ok_btn.setToolTip(tr("Keep this crop and return to the Scan panel"))
        self._ok_btn.setEnabled(False)
        self._scan_btn = QPushButton(tr("Scan Frame"))
        self._scan_btn.setToolTip(tr("Scan now with the current settings"))
        self._scan_btn.setEnabled(False)
        row.addWidget(self._clear_btn)
        row.addStretch()
        row.addWidget(self._cancel_btn)
        row.addWidget(self._ok_btn)
        row.addWidget(self._scan_btn)
        pin_dialog_default(self._scan_btn, self._clear_btn, self._cancel_btn, self._ok_btn)
        root.addLayout(row)

        self._retry_btn.clicked.connect(self._start_prescan)
        self._clear_btn.clicked.connect(self._on_clear_crop)
        self._cancel_btn.clicked.connect(self._on_cancel)
        self._ok_btn.clicked.connect(self.accept)
        self._scan_btn.clicked.connect(self._on_scan_clicked)
        self._label.windowChanged.connect(self._on_window_changed)

        self._controller.scan_prescan_ready.connect(self._on_prescan_ready)
        self._controller.scan_prescan_error.connect(self._on_prescan_error)
        self._controller.scan_progress.connect(self._on_progress)
        self._controller.scan_cancelled.connect(self._on_prescan_cancelled)

        self._start_prescan()
        remember_dialog_geometry(self, repo, "prescan_crop")

    def scan_window(self) -> tuple[float, float, float, float] | None:
        """TA-normalized window for ScanParams, or None for full frame."""
        return self._scan_window

    def scan_requested(self) -> bool:
        """True when the dialog was accepted via Scan (start now), not Apply crop."""
        return self._scan_now

    def _on_scan_clicked(self) -> None:
        self._scan_now = True
        self.accept()

    def _start_prescan(self) -> None:
        if self._busy:
            return
        self._busy = True
        self._strip.set_message(tr("Scanning preview at {dpi} dpi…", dpi=self._dpi))
        self._strip.start_progress(self._progress_format)
        self._retry_btn.setEnabled(False)
        self._ok_btn.setEnabled(False)
        self._scan_btn.setEnabled(False)
        self._clear_btn.setEnabled(False)
        self._label.set_frame(QPixmap())
        try:
            self._controller.start_prescan(
                PrescanRequest(
                    device_id=self._device.id,
                    prescan_dpi=self._device.capabilities.prescan_dpi,
                )
            )
        except Exception as exc:
            self._busy = False
            self._strip.set_message(str(exc))
            self._retry_btn.setEnabled(True)

    def _on_progress(self, value: float) -> None:
        if not self._busy:
            return
        self._strip.set_progress(self._progress_format, float(value))

    def _on_prescan_ready(self, result: object) -> None:
        if not self._busy:
            return
        self._busy = False
        self._strip.stop_progress()
        self._retry_btn.setEnabled(True)
        self._clear_btn.setEnabled(True)
        if not isinstance(result, ScanResult):
            self._strip.set_message(tr("Prescan returned no image"))
            return
        u8 = _preview_u8(result.rgb, invert=self._invert)
        qimg = ImageConverter.to_qimage(u8)
        self._label.set_frame(QPixmap.fromImage(qimg))
        if self._scan_window is None:
            default_crop = self._device.capabilities.prescan_default_crop
            if default_crop is not None:
                self._scan_window = default_crop
        if self._scan_window is not None:
            image_rect = crop_to_scan_window(self._scan_window, mirror_x=self._prescan_mirror_x)
            self._label.set_window(image_rect)
        self._ok_btn.setEnabled(True)
        self._scan_btn.setEnabled(True)
        self._strip.set_message(tr("Drag the rectangle to set the scan crop"))

    def _on_prescan_error(self, message: str) -> None:
        if not self._busy:
            return
        self._busy = False
        self._strip.stop_progress()
        self._retry_btn.setEnabled(True)
        self._strip.set_message(message or tr("Prescan failed"))

    def _on_prescan_cancelled(self) -> None:
        if not self._busy:
            return
        self._busy = False
        self._strip.stop_progress()
        self._retry_btn.setEnabled(True)
        self._strip.set_message(tr("Prescan canceled"))

    def _on_window_changed(self, rect: object) -> None:
        if rect is None:
            self._scan_window = None
            return
        self._scan_window = crop_to_scan_window(tuple(rect), mirror_x=self._prescan_mirror_x)  # type: ignore[arg-type]

    def _on_clear_crop(self) -> None:
        self._scan_window = None
        self._label.clear_window()
        self._ok_btn.setEnabled(True)

    def _on_cancel(self) -> None:
        if self._busy:
            self._controller.cancel_scan()
        self.reject()

    def reject(self) -> None:
        self._disconnect_controller()
        super().reject()

    def accept(self) -> None:
        # Sync from widget in case the last drag did not emit.
        rect = self._label.scan_rect()
        if rect is not None:
            self._scan_window = crop_to_scan_window(rect, mirror_x=self._prescan_mirror_x)
        self._disconnect_controller()
        super().accept()

    def _disconnect_controller(self) -> None:
        for signal, slot in (
            (self._controller.scan_prescan_ready, self._on_prescan_ready),
            (self._controller.scan_prescan_error, self._on_prescan_error),
            (self._controller.scan_progress, self._on_progress),
            (self._controller.scan_cancelled, self._on_prescan_cancelled),
        ):
            try:
                signal.disconnect(slot)
            except TypeError:
                pass

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._busy:
            self._controller.cancel_scan()
        self._disconnect_controller()
        super().closeEvent(event)
