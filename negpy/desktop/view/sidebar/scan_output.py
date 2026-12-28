"""The output folder and roll that both scanners share."""

from negpy.kernel.system.i18n import tr

import os
from dataclasses import asdict, dataclass, fields, replace
from typing import Optional

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QFileDialog, QVBoxLayout, QWidget

from negpy.desktop.view.styles.templates import field_row, hint_label, icon_button, set_hint_kind, wrap_tooltip
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.saved_line_edit import SavedLineEdit
from negpy.desktop.view.widgets.segmented_choice import SegmentedChoice
from negpy.services.assets.rolls import folder_roll_id_for_path, next_roll_name, roll_folder_name

SETTINGS_KEY = "scan_output_settings"
UNSAFE_ROLL_NAME = tr('Roll name must be a single safe name (not "." or "..", and no path separators).')

_SCANS_ARE_TIP = tr("Keep the scans as separate photos, or open them as one roll in the Library whose frames share roll settings")
_NEW_ROLL_TIP = tr("Start the next roll: step the Roll name to the next one with no subfolder yet")


@dataclass(frozen=True)
class ScanOutputSettings:
    output_folder: str = ""
    roll_name: str = ""  # blank: the output folder itself is the roll
    scan_as_roll: bool = True


def _from_folder_toggle(data: dict) -> ScanOutputSettings:
    """Settings that hold `roll_is_folder`, read so that the next scan lands in the same folder."""
    folder = str(data.get("output_folder") or "")
    name = "" if data["roll_is_folder"] else str(data.get("roll_name") or "Roll001")
    if data.get("scan_as_roll", True):
        return ScanOutputSettings(folder, name)
    subfolder = os.path.join(folder, name)
    return ScanOutputSettings(subfolder if folder and name and os.path.isdir(subfolder) else folder, scan_as_roll=False)


def load_scan_output_settings(repo) -> ScanOutputSettings:
    """The saved output; on first run, seeded from the folder each scanner kept."""
    data = repo.get_global_setting(SETTINGS_KEY, default=None)
    if isinstance(data, dict) and "roll_is_folder" not in data:
        known = {f.name for f in fields(ScanOutputSettings)}
        return ScanOutputSettings(**{k: v for k, v in data.items() if k in known})
    if isinstance(data, dict):
        settings = _from_folder_toggle(data)
    else:
        camera = repo.get_global_setting("scanlight_settings", default={}) or {}
        scanner = repo.get_global_setting("scanner_settings", default={}) or {}
        settings = ScanOutputSettings(output_folder=str(camera.get("output_folder") or scanner.get("output_folder") or ""))
    # Saved at once: the scanners' next save drops the keys this was read from.
    repo.save_global_setting(SETTINGS_KEY, asdict(settings))
    return settings


class ScanOutputPanel(QWidget):
    changed = pyqtSignal()

    def __init__(self, repo) -> None:
        super().__init__()
        self._repo = repo
        self._settings = load_scan_output_settings(repo)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(THEME.space_md)

        self.folder_edit = SavedLineEdit(self._settings.output_folder)
        self.folder_edit.setPlaceholderText(tr("Output folder…"))
        self.folder_edit.setToolTip(wrap_tooltip(tr("Where scanned frames are written")))
        self.browse_btn = icon_button("fa5s.folder-open", tr("Choose the output folder"))
        layout.addLayout(field_row(tr("Folder"), self.folder_edit, self.browse_btn))

        self.scans_are_btn = SegmentedChoice(
            (("fa5s.images", tr("Separate Photos")), ("fa5s.film", tr("One Roll"))), _SCANS_ARE_TIP, data=(False, True)
        )
        self.scans_are_btn.setCurrentIndex(self.scans_are_btn.findData(self._settings.scan_as_roll))
        layout.addLayout(field_row(tr("Scans are"), self.scans_are_btn))

        self.roll_edit = SavedLineEdit(self._settings.roll_name)
        self.roll_edit.setPlaceholderText(tr("Named after the folder"))
        self.roll_edit.setToolTip(
            wrap_tooltip(tr("The roll's name and subfolder; leave it empty to make the output folder itself the roll"))
        )
        self.new_roll_btn = icon_button("fa5s.plus", _NEW_ROLL_TIP)
        roll_row = field_row(tr("Roll"), self.roll_edit, self.new_roll_btn)
        self._roll_widgets = [roll_row.itemAt(i).widget() for i in range(roll_row.count())]
        layout.addLayout(roll_row)

        self.destination_hint = hint_label()
        self.destination_hint.setMinimumWidth(1)  # a long folder name must not widen the panel
        layout.addWidget(self.destination_hint)
        self._sync()

        self.browse_btn.clicked.connect(self.browse)
        self.folder_edit.textChanged.connect(self._sync_destination)
        self.roll_edit.textChanged.connect(self._sync_destination)
        self.folder_edit.editingFinished.connect(self.commit)
        self.roll_edit.editingFinished.connect(self.commit)
        self.folder_edit.typing_canceled.connect(lambda: self.folder_edit.setText(self._settings.output_folder))
        self.roll_edit.typing_canceled.connect(lambda: self.roll_edit.setText(self._settings.roll_name))
        self.new_roll_btn.clicked.connect(self.start_next_roll)
        self.scans_are_btn.currentChanged.connect(self._on_scans_are_changed)

    def folder(self) -> str:
        return self.folder_edit.text().strip()

    def as_roll(self) -> bool:
        return bool(self.scans_are_btn.currentData())

    def set_as_roll(self, on: bool) -> None:
        self.scans_are_btn.setCurrentIndex(self.scans_are_btn.findData(on))

    def _uses_subfolder(self) -> bool:
        return self.as_roll() and bool(self.roll_edit.text().strip())

    def roll_name(self) -> Optional[str]:
        """The Roll field, else the output folder's own name, which also starts each camera frame's
        file name. None when the Roll field holds no safe folder name."""
        if self._uses_subfolder():
            return roll_folder_name(self.roll_edit.text())
        return roll_folder_name(os.path.basename(os.path.normpath(self.folder()))) or "Roll001"

    def target_folder(self) -> Optional[str]:
        """The folder the next frames are written to, or None for an unsafe Roll name."""
        if not self._uses_subfolder():
            return self.folder()
        roll = self.roll_name()
        return os.path.join(self.folder(), roll) if roll is not None else None

    def start_next_roll(self) -> None:
        """Step to the first name of the series with no subfolder: a name no scan has used stays."""
        current = roll_folder_name(self.roll_edit.text())
        if current is None:
            return
        folder = self.folder()

        def taken(name: str) -> bool:
            return bool(folder) and os.path.exists(os.path.join(folder, name))

        self.roll_edit.setText(next_roll_name(current, taken) if taken(current) else current)
        self.commit()

    def browse(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, tr("Select Output Folder"), self.folder())
        if folder:
            self.folder_edit.setText(folder)
            self.commit()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._sync_destination()  # the Library can change while the panel is out of view

    def _on_scans_are_changed(self) -> None:
        self._sync()
        self.commit()

    def _sync(self) -> None:
        for widget in self._roll_widgets:
            widget.setVisible(self.as_roll())
        # The New Roll shortcut clicks the button, which a hidden one still answers.
        self.new_roll_btn.setEnabled(self.as_roll())
        self._sync_destination()

    def _sync_destination(self) -> None:
        folder, target = self.folder(), self.target_folder()
        self.destination_hint.setVisible(bool(folder))
        self.destination_hint.setToolTip(wrap_tooltip(target or ""))
        if target is None:
            self.destination_hint.setText(UNSAFE_ROLL_NAME)
            set_hint_kind(self.destination_hint, "error")
            return
        shown = os.path.basename(os.path.normpath(folder)) or folder
        if self._uses_subfolder():
            shown = os.path.join(shown, os.path.basename(target))
        text, kind = tr("Saves to {folder}", folder=shown), "muted"
        if folder and not self.as_roll() and folder_roll_id_for_path(self._repo, folder) is not None:
            text = tr(
                "{folder} is already a roll. Scans into this folder inherit its settings. Pick another folder to keep them separate.",
                folder=shown,
            )
            kind = "warning"
        self.destination_hint.setText(text)
        set_hint_kind(self.destination_hint, kind)

    def commit(self) -> None:
        """Save the fields as they read now, a name still being typed included."""
        name = self.roll_edit.text().strip()
        if self.roll_edit.text() != name:
            self.roll_edit.setText(name)
        updated = replace(self._settings, output_folder=self.folder(), roll_name=name, scan_as_roll=self.as_roll())
        if updated != self._settings:
            self._settings = updated
            self._repo.save_global_setting(SETTINGS_KEY, asdict(updated))
        self.changed.emit()
