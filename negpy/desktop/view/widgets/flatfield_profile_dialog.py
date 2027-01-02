"""Save a flat-field profile from the bare light: one exposure, or the red, green and blue ones of a
Trichrome light, each picked on its own row."""

import os

from PyQt6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from negpy.desktop.view.styles.templates import field_row, hint_label, pin_dialog_default
from negpy.desktop.view.widgets.dialog_geometry import remember_dialog_geometry
from negpy.desktop.view.widgets.file_dialogs import pick_start_dir
from negpy.desktop.view.widgets.segmented_choice import SegmentedChoice
from negpy.infrastructure.loaders.helpers import get_supported_raw_wildcards
from negpy.kernel.system.i18n import tr

_SINGLE = "single"
_BANDS = (("R", tr("Red")), ("G", tr("Green")), ("B", tr("Blue")))
_FILE_FILTER = tr("Reference images ({wildcards});;All files (*)", wildcards=get_supported_raw_wildcards())
_HINTS = {
    False: tr("Choose one exposure of the bare light, with no film in the holder and the light and camera settings you scan with."),
    True: tr(
        "Choose three exposures of the bare light: red only, green only and blue only. Use no film and the light and camera settings you scan with."
    ),
}


class FlatFieldProfileDialog(QDialog):
    """Stays open on a failed save, so that only the wrong file is picked again."""

    def __init__(self, parent, controller, start_dir: str = "", trichrome: bool = False, *, repo=None) -> None:
        super().__init__(parent)
        self._controller = controller
        self._start_dir = start_dir
        self._paths = {_SINGLE: "", "R": "", "G": "", "B": ""}
        self._path_edits: dict[str, QLineEdit] = {}
        self.setWindowTitle(tr("Add Flat Field Profile"))
        self.resize(560, 320)
        self._init_ui(trichrome)
        remember_dialog_geometry(self, repo, "flatfield_profile")

    def _init_ui(self, trichrome: bool) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(10)

        self.mode = SegmentedChoice(
            (("", tr("Single Exposure")), ("", tr("Trichrome"))),
            tr("How you scan: one exposure per frame, or one each under red, green and blue light."),
            data=(False, True),
        )
        root.addWidget(self.mode)
        self.hint = hint_label()
        root.addWidget(self.hint)

        self.single_rows = self._rows(((_SINGLE, tr("Bare light")),), tr("The exposure of the light with no film in the holder."))
        self.band_rows = self._rows(_BANDS, tr("The exposure shot with this color of light alone and no film in the holder."))
        root.addWidget(self.single_rows)
        root.addWidget(self.band_rows)

        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText(tr("e.g. X-T30 + Scanlight v4"))
        self.name_edit.setToolTip(tr("The name in the Flat Field Profile list: name the camera and the light."))
        self.name_edit.textChanged.connect(self._refresh)
        root.addLayout(field_row(tr("Name"), self.name_edit))

        self.error_label = hint_label(kind="error")
        self.error_label.setVisible(False)
        root.addWidget(self.error_label)
        root.addStretch()

        buttons = QHBoxLayout()
        buttons.addStretch()
        self.cancel_btn = QPushButton(tr("Cancel"))
        self.cancel_btn.clicked.connect(self.reject)
        self.save_btn = QPushButton(tr("Save"))
        self.save_btn.setToolTip(tr("Save the profile and use it on this roll."))
        self.save_btn.clicked.connect(self._save)
        buttons.addWidget(self.cancel_btn)
        buttons.addWidget(self.save_btn)
        pin_dialog_default(self.save_btn, self.cancel_btn)
        root.addLayout(buttons)

        self.mode.setCurrentIndex(self.mode.findData(trichrome))
        self.mode.currentChanged.connect(self._refresh)
        self._refresh()

    def _rows(self, slots, tooltip: str) -> QWidget:
        box = QWidget()
        layout = QVBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        for slot, label in slots:
            edit = QLineEdit()
            edit.setReadOnly(True)
            edit.setPlaceholderText(tr("Choose a capture…"))
            edit.setToolTip(tooltip)
            browse = QPushButton(tr("Browse…"))
            browse.setToolTip(tr("Choose the exposure file for this row."))
            browse.clicked.connect(lambda _c=False, s=slot, name=label: self._browse(s, name))
            layout.addLayout(field_row(label, edit, browse))
            self._path_edits[slot] = edit
        return box

    def _slots(self) -> tuple[str, ...]:
        return tuple(band for band, _ in _BANDS) if self.mode.currentData() else (_SINGLE,)

    def _browse(self, slot: str, label: str) -> None:
        # The exposures are shot in one go, so an empty row starts where the picked ones are.
        start = pick_start_dir(self._paths[slot], *self._paths.values(), self._start_dir)
        title = tr("Select Flat Field Reference") if slot == _SINGLE else tr("Select the {band} bare-light exposure", band=label)
        path, _ = QFileDialog.getOpenFileName(self, title, start, _FILE_FILTER)
        if not path:
            return
        self._paths[slot] = path
        self._path_edits[slot].setText(path)
        if slot == _SINGLE and not self.name_edit.text().strip():
            self.name_edit.setText(os.path.splitext(os.path.basename(path))[0])
        self._refresh()

    def _refresh(self, *_args) -> None:
        trichrome = self.mode.currentData()
        self.hint.setText(_HINTS[trichrome])
        self.single_rows.setVisible(not trichrome)
        self.band_rows.setVisible(trichrome)
        self.error_label.setVisible(False)
        self.save_btn.setEnabled(bool(self.name_edit.text().strip()) and all(self._paths[s] for s in self._slots()))

    def _save(self) -> None:
        paths = tuple(self._paths[slot] for slot in self._slots())
        # The button shows the busy state: an override cursor inside a modal dialog can crash Qt on macOS.
        self.save_btn.setEnabled(False)
        self.save_btn.setText(tr("Saving…"))
        self.save_btn.repaint()
        try:
            error = self._controller.save_flatfield_profile(self.name_edit.text().strip(), paths if len(paths) > 1 else paths[0])
        finally:
            self.save_btn.setText(tr("Save"))
            self._refresh()
        if error:
            self.error_label.setText(error)
            self.error_label.setVisible(True)
            return
        self.accept()
