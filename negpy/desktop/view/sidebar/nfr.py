import os
from typing import Callable

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QFileDialog, QHBoxLayout, QVBoxLayout, QWidget

from negpy.desktop.controller import AppController
from negpy.desktop.view.confirm import confirm_action
from negpy.desktop.view.shortcut_registry import tooltip_with_shortcut
from negpy.desktop.view.styles.templates import field_row, hint_label, labeled_action, labeled_toggle
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.phone_preview import PhonePreview
from negpy.desktop.view.widgets.segmented_choice import SegmentedChoice
from negpy.desktop.view.widgets.step_combo import StepCombo
from negpy.kernel.system.i18n import tr
from negpy.services.assets import nfr


def prompt_nfr_archive(parent: QWidget, controller: AppController) -> None:
    """Pick an NFR or .negativicer file for the loaded scans of the open roll."""
    files = controller.session.state.uploaded_files
    if not files:
        controller.set_status(tr("Load the scans of the roll first"), 4000)
        return
    path, _ = QFileDialog.getOpenFileName(
        parent, tr("Import Roll Notes"), os.path.dirname(files[0]["path"]), tr("Film Roll (*.nfr *.nfr.json *.negativicer)")
    )
    if path:
        controller.import_nfr_roll(path)


class NfrRollPanel(QWidget):
    """The Roll tab card: the open roll's NFR archive and how its scans pair with the frames."""

    def __init__(self, controller: AppController, prompt_import: Callable[[], None]):
        super().__init__()
        self.controller = controller
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(THEME.space_sm)

        self.status = hint_label()
        layout.addWidget(self.status)

        buttons = QHBoxLayout()
        self.import_btn = labeled_action(
            "np.file-import",
            tr("Import…"),
            tooltip_with_shortcut(tr("Link this roll to an NFR roll and fill the Metadata of its frames"), "import_nfr"),
        )
        self.import_btn.clicked.connect(prompt_import)
        self.remove_btn = labeled_action("ph.link-break", tr("Remove Notes…"), tr("Unlink the NFR roll and clear the values it filled"))
        self.remove_btn.clicked.connect(self._confirm_remove)
        buttons.addWidget(self.import_btn)
        buttons.addWidget(self.remove_btn)
        buttons.addStretch(1)
        layout.addLayout(buttons)

        self.options = QWidget()
        options = QVBoxLayout(self.options)
        options.setContentsMargins(0, 0, 0, 0)
        options.setSpacing(THEME.space_sm)
        self.match_choice = SegmentedChoice(
            (("ph.magic-wand", tr("Automatic")), ("ph.hash", tr("File Number")), ("ph.sort-ascending", tr("Order"))),
            tr("How a scan finds its NFR frame: by the number its file name ends in, or by the order of the file names"),
            data=nfr.MATCH_MODES,
        )
        self.match_choice.currentChanged.connect(lambda _i: self.controller.set_nfr_options(match=self.match_choice.currentData()))
        options.addLayout(field_row(tr("Match by"), self.match_choice))
        self.first_frame = StepCombo.of([], tr("The NFR frame of the first scan, when the scans pair by order"))
        self.first_frame.activated.connect(lambda _i: self.controller.set_nfr_options(first_frame=int(self.first_frame.currentData())))
        options.addLayout(field_row(tr("First frame"), self.first_frame))
        self.measured_toggle = labeled_toggle(
            "ph.timer", tr("Measured Shutter Speeds"), False, tr("Add the camera's measured shutter speed to each exposure")
        )
        self.measured_toggle.toggled.connect(lambda on: self.controller.set_nfr_options(measured_shutter=on))
        options.addWidget(self.measured_toggle, 0, Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.options)

        controller.nfr_changed.connect(self.refresh)
        controller.session.file_selected.connect(lambda _path: self.refresh())
        self.refresh()

    def _confirm_remove(self) -> None:
        if confirm_action(
            self,
            tr("Roll Notes"),
            tr("Remove the NFR notes of this roll?"),
            tr("Remove"),
            tr("Metadata values that you typed stay."),
        ):
            self.controller.remove_nfr_notes()

    def refresh(self) -> None:
        link = self.controller.nfr_link()
        link = link if isinstance(link, nfr.RollLink) else None
        self.remove_btn.setEnabled(link is not None)
        self.options.setEnabled(link is not None)
        if link is None:
            self.status.setText(tr("No NFR roll is linked to this roll."))
            return
        matched, total = self.controller.nfr_match_count()
        self.status.setText(
            tr("{name}: {matched} of {total} scans matched", name=os.path.basename(link.archive), matched=matched, total=total)
        )
        blocked = self.match_choice.blockSignals(True)
        self.match_choice.setCurrentIndex(self.match_choice.findData(link.match))
        self.match_choice.blockSignals(blocked)
        frames = self.controller.nfr_frames()
        self.first_frame.set_choices([str(n) for n in frames], frames)
        self.first_frame.setCurrentIndex(max(0, self.first_frame.findData(link.first_frame)))
        self.first_frame.setEnabled(link.match != nfr.MATCH_NUMBER)
        blocked = self.measured_toggle.blockSignals(True)
        self.measured_toggle.setChecked(link.measured_shutter)
        self.measured_toggle.blockSignals(blocked)
        self.measured_toggle.setEnabled(self.controller.nfr_has_measurements())


class NfrFramePanel(QWidget):
    """The Basic tab card, shown while the roll is linked to an NFR roll: the open scan's NFR frame, its exposure, metered spots and phone picture."""

    def __init__(self, controller: AppController):
        super().__init__()
        self.controller = controller
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(THEME.space_sm)

        self.frame_combo = StepCombo.of([], tr("The NFR frame this scan shows"))
        self.frame_combo.activated.connect(lambda _i: self.controller.assign_nfr_frame(int(self.frame_combo.currentData())))
        layout.addLayout(field_row(tr("Frame"), self.frame_combo))
        self.exposure = hint_label()
        layout.addWidget(self.exposure)
        self.metering_btn = labeled_action(
            "ph.map-pin",
            tr("Load Metering Points"),
            tooltip_with_shortcut(tr("Pin the spots you metered on the zones they were exposed for"), "place_metering_zones"),
        )
        self.metering_btn.clicked.connect(self.controller.place_metering_zones)
        layout.addWidget(self.metering_btn, 0, Qt.AlignmentFlag.AlignLeft)
        self.preview = PhonePreview()
        layout.addWidget(self.preview)

    def has_link(self) -> bool:
        return isinstance(self.controller.nfr_link(), nfr.RollLink)

    def refresh(self) -> None:
        notes = self.controller.current_nfr_notes()
        frames = self.controller.nfr_frames()
        self.frame_combo.set_choices([tr("None")] + [str(n) for n in frames], [0, *frames])
        self.frame_combo.setCurrentIndex(max(0, self.frame_combo.findData(int((notes or {}).get("frame") or 0))))
        self.frame_combo.setEnabled(bool(self.controller.state.current_file_hash))
        exposure = ((notes or {}).get("metadata") or {}).get("exposure_override", "")
        self.exposure.setText(exposure)
        self.exposure.setVisible(bool(exposure))
        self.preview.set_preview(self.controller.phone_preview(), self.controller.metering_points())
        self.preview.setVisible(self.preview.has_preview())
        self.sync_metering_btn()

    def sync_metering_btn(self) -> None:
        controller = self.controller
        ready = not controller.state.zone_pins and controller.zone_placement_available() and bool(controller.metering_points())
        # Qt passes the focus of a button that disables to the next card, and the page scrolls there.
        if not ready and self.metering_btn.hasFocus():
            self.setFocus(Qt.FocusReason.OtherFocusReason)
        self.metering_btn.setEnabled(ready)
        self.metering_btn.setVisible(bool(controller.metering_points()))
