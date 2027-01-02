"""The output folder and roll that both scanners share."""

from negpy.kernel.system.i18n import tr

import os
from dataclasses import asdict, dataclass, fields, replace
from typing import Optional

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QFileDialog, QHBoxLayout, QVBoxLayout, QWidget

from negpy.desktop import new_roll
from negpy.desktop.view.styles.templates import field_row, hint_label, icon_button, labeled_action, set_hint_kind, wrap_tooltip
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.saved_line_edit import SavedLineEdit
from negpy.desktop.view.widgets.segmented_choice import SegmentedChoice
from negpy.services.assets.rolls import folder_roll_id_for_path, next_roll_name, roll_folder_name

SETTINGS_KEY = "scan_output_settings"
UNSAFE_ROLL_NAME = tr('Roll name must be a single safe name (not "." or "..", and no path separators).')

_SCANS_ARE_TIP = tr("Keep the scans as separate photos, or open them as one roll in the Library whose frames share roll settings")
_NEXT_NAME_TIP = tr("Step the Roll name to the next one with no subfolder yet. It changes only the name.")
NEW_ROLL_TIP = tr("Scan New Roll: choose the film, metadata, orientation, crop and look that the next roll starts with.")
_FILM_LABELS = {new_roll.COLOR: tr("Color"), new_roll.BW: tr("B&W"), new_roll.SLIDE: tr("Slide")}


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
    new_roll_requested = pyqtSignal()
    plan_edit_requested = pyqtSignal()
    plan_drop_requested = pyqtSignal()
    scanning_changed = pyqtSignal(bool)

    def __init__(self, repo) -> None:
        super().__init__()
        self._repo = repo
        self._scanning: set[str] = set()
        self._settings = load_scan_output_settings(repo)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(THEME.space_md)

        self.folder_edit = SavedLineEdit(self._settings.output_folder)
        self.folder_edit.setPlaceholderText(tr("Output folder…"))
        self.folder_edit.setToolTip(wrap_tooltip(tr("Where scanned frames are written")))
        self.browse_btn = icon_button("ph.folder-open", tr("Choose the output folder"))
        layout.addLayout(field_row(tr("Folder"), self.folder_edit, self.browse_btn))

        self.scans_are_btn = SegmentedChoice(
            (("np.images", tr("Separate Photos")), ("np.film-strip", tr("One Roll"))), _SCANS_ARE_TIP, data=(False, True)
        )
        self.scans_are_btn.setCurrentIndex(self.scans_are_btn.findData(self._settings.scan_as_roll))
        layout.addLayout(field_row(tr("Scans are"), self.scans_are_btn))

        self.roll_edit = SavedLineEdit(self._settings.roll_name)
        self.roll_edit.setPlaceholderText(tr("Named after the folder"))
        self.roll_edit.setToolTip(
            wrap_tooltip(tr("The roll's name and subfolder; leave it empty to make the output folder itself the roll"))
        )
        self.new_roll_btn = icon_button("ph.plus", _NEXT_NAME_TIP)
        self.new_roll_window_btn = labeled_action("", tr("New Roll…"), NEW_ROLL_TIP)
        roll_row = field_row(tr("Roll"), self.roll_edit, self.new_roll_btn, self.new_roll_window_btn)
        self._roll_widgets = [roll_row.itemAt(i).widget() for i in range(roll_row.count())]
        layout.addLayout(roll_row)

        self.destination_hint = hint_label()
        self.destination_hint.setMinimumWidth(1)  # a long folder name must not widen the panel
        layout.addWidget(self.destination_hint)
        self.plan_line = hint_label("")
        self.plan_edit_btn = icon_button("ph.pencil-simple", tr("Change what the roll starts with"))
        self.plan_drop_btn = icon_button("ph.x", tr("Drop the plan, so the next roll starts without it"))
        self.plan_row = QWidget()
        plan = QHBoxLayout(self.plan_row)
        plan.setContentsMargins(0, 0, 0, 0)
        plan.addWidget(self.plan_line, 1)
        plan.addWidget(self.plan_edit_btn)
        plan.addWidget(self.plan_drop_btn)
        layout.addWidget(self.plan_row)
        self.changed.connect(self.sync_plan)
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
        self.new_roll_window_btn.clicked.connect(lambda: self.new_roll_requested.emit())
        self.plan_edit_btn.clicked.connect(lambda: self.plan_edit_requested.emit())
        self.plan_drop_btn.clicked.connect(lambda: self.plan_drop_requested.emit())
        self.sync_plan()

    def set_scanning(self, scanner: str, active: bool) -> None:
        """A running scan writes into this roll, so New Roll waits for its end. *scanner* names the panel
        that reports, because one panel's end says nothing about the other's scan."""
        (self._scanning.add if active else self._scanning.discard)(scanner)
        busy = self.is_scanning()
        for btn in (self.new_roll_window_btn, self.plan_edit_btn, self.plan_drop_btn):
            btn.setEnabled(not busy)
        self.scanning_changed.emit(busy)

    def is_scanning(self) -> bool:
        return bool(self._scanning)

    def started_roll(self) -> Optional[str]:
        """The roll the next scan goes into, when New Roll started it and no newer plan waits."""
        folder = self.target_folder()
        if not folder or not self.as_roll() or new_roll.load_plan(self._repo) is not None:
            return None
        roll_id = folder_roll_id_for_path(self._repo, folder)
        return roll_id if new_roll.started_plan(self._repo, roll_id) is not None else None

    def sync_plan(self) -> None:
        """The line that says what the next roll, or the roll being scanned, starts with."""
        waiting = new_roll.load_plan(self._repo) if self.as_roll() else None
        roll_id = self.started_roll()
        plan = waiting or new_roll.started_plan(self._repo, roll_id)
        self.plan_row.setVisible(plan is not None)
        if plan is None:
            return
        folder, name = self.target_folder(), self.roll_name() or ""
        known = waiting is not None and bool(folder) and folder_roll_id_for_path(self._repo, folder) is not None
        parts = ["" if known else name, _FILM_LABELS[plan.settings.film]]
        if plan.settings.look == new_roll.LOOK_PRESET:
            parts.append(tr("preset {name}", name=plan.settings.edit_preset))
        elif plan.settings.look == new_roll.LOOK_DEFAULTS:
            parts.append(tr("NegPy Defaults"))
        value = ", ".join(p for p in parts if p)
        if known:
            text = tr("{name} is already a roll and keeps its own settings. The plan waits for a new roll: {value}", name=name, value=value)
        else:
            text = tr("Next roll: {value}", value=value) if waiting else tr("This roll: {value}", value=value)
        self.plan_line.setText(text)
        set_hint_kind(self.plan_line, "warning" if known else "muted")
        self.plan_drop_btn.setVisible(waiting is not None)

    def start_roll(self, folder: str, name: str) -> None:
        """Write the next frames to the *name* subfolder of *folder*, as a roll of its own."""
        blocked = self.scans_are_btn.blockSignals(True)
        self.set_as_roll(True)
        self.scans_are_btn.blockSignals(blocked)
        self.folder_edit.setText(folder)
        self.roll_edit.setText(name)
        self._sync()
        self.commit()

    def next_roll(self) -> tuple[str, str]:
        """(folder, name) New Roll offers: the Roll name when it is free, else the next free one. An
        output folder that is itself a roll gives a sibling folder."""
        folder, name = self.folder(), roll_folder_name(self.roll_edit.text()) or "Roll001"
        if folder and not self._uses_subfolder() and folder_roll_id_for_path(self._repo, folder) is not None:
            folder, name = os.path.split(os.path.normpath(folder))

        def taken(candidate: str) -> bool:
            return new_roll.name_taken(self._repo, folder, candidate)

        return folder, next_roll_name(name, taken) if taken(name) else name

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
