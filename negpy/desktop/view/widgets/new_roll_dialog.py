"""New Roll: the choices the next scanned roll starts with, filled in from the last one."""

import html
import os
from dataclasses import asdict, replace
from typing import Any, Dict

from PyQt6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from negpy.desktop import new_roll
from negpy.desktop.new_roll import LOOK_DEFAULTS, LOOK_LAST, LOOK_PRESET, NewRollPlan, NewRollSettings
from negpy.desktop.view.confirm import confirm_delete_named
from negpy.desktop.view.styles.templates import (
    FieldLabel,
    add_choice_items,
    field_row,
    hint_label,
    icon_button,
    labeled_action,
    labeled_toggle,
    pin_dialog_default,
    section_subheader,
    set_hint_kind,
    wrap_tooltip,
)
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.dialog_geometry import remember_dialog_geometry
from negpy.desktop.view.widgets.fold import group_fold
from negpy.desktop.view.widgets.metadata_fields import MetadataFields
from negpy.desktop.view.widgets.model_download_dialog import OrientDownloadDialog
from negpy.desktop.view.widgets.searchable_gear_combo import SearchableGearCombo
from negpy.desktop.view.widgets.segmented_choice import SegmentedChoice
from negpy.desktop.view.widgets.step_combo import StepCombo
from negpy.features.geometry.models import CROP_RATIO_CHOICES, canonical_crop_ratio
from negpy.features.geometry.orient import orient_model_available
from negpy.features.metadata.gear_models import GearLibrary
from negpy.features.metadata.models import MetadataConfig
from negpy.kernel.system.i18n import tr
from negpy.services.assets import scan_setup as scan_setups
from negpy.services.assets.presets import MetadataPresets, Presets, RollPresets, is_valid_preset_name
from negpy.services.assets.rolls import next_roll_name, roll_folder_name

_THEN_SCAN = tr("Click Scan. The first scan creates the roll.")
_NEXT_STEPS = {
    "scanner": (
        tr("Device: load the film and check that the scanner shows."),
        tr("Film & Quality: check the resolution, and the infrared setting for dust removal."),
        tr("Framing: preview the strip and pick the frames. Meter again, because a new roll clears the exposure lock."),
        _THEN_SCAN,
    ),
    "camera": (
        tr("Camera: check that it is connected, and turn on your light."),
        tr("Preset: with a Scanlight, pick the light preset for this film, or add one with +."),
        tr("Live View: frame the film, focus, and click Meter, unless the Scanlight preset has its own exposure."),
        _THEN_SCAN,
    ),
}


def _numbered(title: str, steps: tuple[str, ...]) -> str:
    """A table, not <ol>: a wrapped line hangs under its own text, and the numbers stay flush left."""
    rows = "".join(f"<tr><td>{i}.&nbsp;</td><td>{html.escape(step)}</td></tr>" for i, step in enumerate(steps, 1))
    return f'<b>{html.escape(title)}</b><table cellspacing="0" cellpadding="0">{rows}</table>'


class NewRollDialog(MetadataFields, QDialog):
    """With *started*, the window changes a roll that already has scans: the name, folder, scanner and
    Half Frame are fixed, because the first scan used them."""

    def __init__(
        self,
        parent,
        plan: NewRollPlan,
        gear_library: GearLibrary,
        *,
        folder: str,
        name: str,
        started: bool = False,
        repo=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("Roll Start Settings") if started else tr("Scan New Roll"))
        self.resize(900, 720)
        self._repo = repo
        self._library = gear_library
        self._started = started
        self._meta = MetadataConfig(**{**plan.settings.metadata, **plan.once})
        self._roll_preset = ""  # the preset the choices came from, edited since or not
        self._filling = False

        root = QVBoxLayout(self)
        root.setContentsMargins(THEME.space_2xl, THEME.space_2xl, THEME.space_2xl, THEME.space_2xl)
        root.setSpacing(THEME.space_lg)
        self._hint_rows: list[QHBoxLayout] = []
        root.addLayout(self._build_preset_row())

        body = QWidget()
        col = QVBoxLayout(body)
        col.setContentsMargins(0, 0, THEME.space_md, 0)
        col.setSpacing(THEME.space_lg)
        col.addLayout(self._columns(self._build_roll_column(folder, name), self._build_metadata_column()))
        col.addWidget(section_subheader(tr("Each frame starts with")))
        col.addLayout(self._columns(self._build_orientation(), self._build_look()))
        col.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(body)
        root.addWidget(scroll, 1)

        self.next_steps = hint_label("")
        root.addWidget(self.next_steps)
        root.addLayout(self._build_footer())

        captions = self.findChildren(FieldLabel)
        width = max(c.sizeHint().width() for c in captions)
        for caption in captions:
            caption.setFixedWidth(width)
        for row in self._hint_rows:
            row.setContentsMargins(width + THEME.space_md, 0, 0, 0)

        self._show_settings(plan.settings)
        self._set_rotate_tooltip(self.auto_orient_btn.isChecked())
        for widget in (self.name_edit, self.next_name_btn, self.folder_edit, self.browse_btn, self.source_btn, self.half_frame_btn):
            widget.setEnabled(not started)
        self._connect_signals()
        self._list_roll_presets(plan.settings.roll_preset)
        self._validate()
        self._sync_next_steps()
        pin_dialog_default(self.start_btn, scope=self)
        self.name_edit.setFocus()
        self.name_edit.selectAll()
        remember_dialog_geometry(self, repo, "new_roll")

    # ── layout ──────────────────────────────────────────────────────────

    @staticmethod
    def _column(*items: QWidget | QLayout) -> QVBoxLayout:
        col = QVBoxLayout()
        col.setSpacing(THEME.space_md)
        for item in items:
            if isinstance(item, QLayout):
                col.addLayout(item)
            else:
                col.addWidget(item)
        col.addStretch()
        return col

    @staticmethod
    def _columns(left: QLayout, right: QLayout) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(THEME.space_2xl)
        row.addLayout(left, 1)
        row.addLayout(right, 1)
        return row

    def _under_field(self, hint: QLabel) -> QHBoxLayout:
        """A row whose inset puts the hint under the field. A hint sets its own margins for its icon, so the row holds the inset."""
        row = QHBoxLayout()
        row.addWidget(hint)
        self._hint_rows.append(row)
        return row

    def _build_preset_row(self) -> QHBoxLayout:
        self.preset_combo = StepCombo()
        self.preset_combo.setToolTip(wrap_tooltip(tr("Roll preset: fills in this window from a saved set of choices.")))
        self.save_preset_btn = labeled_action(
            "ph.floppy-disk", tr("Save Preset…"), tr("Save these choices as a roll preset, without the name, folder, date and place.")
        )
        self.delete_preset_btn = labeled_action("ph.trash", tr("Delete…"), tr("Delete the roll preset that is picked"))
        return field_row(tr("Roll preset"), self.preset_combo, self.save_preset_btn, self.delete_preset_btn)

    def _build_roll_column(self, folder: str, name: str) -> QVBoxLayout:
        self.name_edit = QLineEdit(name)
        self.name_edit.setToolTip(wrap_tooltip(tr("The roll's name in the Library, and the subfolder its scans go into.")))
        self.next_name_btn = icon_button("ph.plus", tr("Step to the next roll name that is free"))
        self.folder_edit = QLineEdit(folder)
        self.folder_edit.setPlaceholderText(tr("Output folder…"))
        self.folder_edit.setToolTip(wrap_tooltip(tr("The folder that holds your rolls. The roll becomes a subfolder of it.")))
        self.browse_btn = icon_button("ph.folder-open", tr("Choose the output folder"))
        self.target_hint = hint_label("")

        self.film_btn = SegmentedChoice(
            (("ph.palette", tr("Color")), ("ph.circle-half", tr("B&W")), ("ph.image", tr("Slide"))),
            tr("Film: what the film is, a color negative, a black-and-white negative or a slide"),
            data=(new_roll.COLOR, new_roll.BW, new_roll.SLIDE),
        )
        self.source_btn = SegmentedChoice(
            (("ph.camera", tr("Camera")), ("np.scanner", tr("Film Scanner"))),
            tr("Scan with a film scanner or a camera on a copy stand"),
            data=(scan_setups.CAMERA, scan_setups.SCANNER),
        )
        self.light_btn = SegmentedChoice(
            (("ph.lightbulb", tr("White Light")), ("np.led", tr("Narrowband Light"))),
            tr("The light behind the negative"),
            data=(scan_setups.WHITE, scan_setups.NARROWBAND),
        )
        self.light_row = QWidget()
        light_row = field_row(tr("Light"), self.light_btn)
        light_row.setContentsMargins(0, 0, 0, 0)
        self.light_row.setLayout(light_row)
        self.light_hint = hint_label(tr("A connected Scanlight sets this itself."))
        self.half_frame_btn = labeled_toggle(
            "np.frame-split", tr("Half Frame"), False, tr("Split each scan into two frames, for half-frame cameras.")
        )
        return self._column(
            section_subheader(tr("Roll")),
            field_row(tr("Name"), self.name_edit, self.next_name_btn),
            field_row(tr("Folder"), self.folder_edit, self.browse_btn),
            self._under_field(self.target_hint),
            section_subheader(tr("Setup")),
            field_row(tr("Film"), self.film_btn),
            field_row(tr("Scanned with"), self.source_btn),
            self.light_row,
            self._under_field(self.light_hint),
            field_row("", self.half_frame_btn),
        )

    def _build_metadata_column(self) -> QVBoxLayout:
        self._make_gear_fields()
        self._make_capture_fields()
        self._make_process_fields()
        self._make_scanning_fields()
        self.metadata_preset_combo = SearchableGearCombo(placeholder=tr("Load from a metadata preset…"))
        self.metadata_preset_combo.setToolTip(wrap_tooltip(tr("Click and type to search the saved sets of metadata values.")))
        self.metadata_preset_combo.set_labeled_items([(n, n) for n in sorted(MetadataPresets.list_presets())], "")
        header, self.more_fold = group_fold(
            "new_roll_metadata",
            tr("More"),
            field_row(tr("Date"), self.capture_date_edit),
            field_row(tr("Place"), self.place_edit, self.map_btn),
            field_row(tr("Saved process"), self.process_combo),
            field_row(tr("Developer"), self.developer_edit),
            field_row(tr("Dilution"), self.dilution_edit),
            field_row(tr("Push / Pull"), self.push_pull_combo),
            field_row(tr("Time"), self.dev_time_edit),
            field_row(tr("Temperature (°C)"), self.dev_temp_edit),
            field_row(tr("Saved setup"), self.scan_setup_combo),
            field_row(tr("Scanning"), self.scanning_edit),
        )
        self.more_fold.content.layout().setSpacing(THEME.space_md)
        if self._repo is not None:
            self.more_fold.bind(self._repo)
        return self._column(
            section_subheader(tr("Metadata")),
            field_row(tr("Load from"), self.metadata_preset_combo),
            field_row(tr("Film stock"), self.film_stock_combo),
            field_row(tr("Camera"), self.camera_combo),
            field_row(tr("Lens"), self.lens_combo),
            field_row(tr("Film format"), self.format_combo, self.format_other_edit),
            header,
            self.more_fold,
        )

    def _build_orientation(self) -> QVBoxLayout:
        self.rotate_btn = SegmentedChoice(
            (("", tr("None")), ("", "90° ↺"), ("", "180°"), ("", "90° ↻")),
            tr("Rotate: turn every frame of the roll, counter-clockwise or clockwise."),
            data=(0, 1, 2, 3),
        )
        self.flip_h_btn = labeled_toggle(
            "np.flip-horizontal", tr("Flip Horizontal"), False, tr("Flip every frame left to right, for film scanned from the wrong side.")
        )
        self.flip_v_btn = labeled_toggle("np.flip-vertical", tr("Flip Vertical"), False, tr("Flip every frame top to bottom."))
        self.auto_orient_btn = labeled_toggle(
            "ph.compass",
            tr("Auto Orient"),
            False,
            tr("Turn each photo of the roll upright once. Rotate turns the photos that Auto Orient is not sure about."),
        )
        flips = QWidget()
        row = QHBoxLayout(flips)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.flip_h_btn, 1)
        row.addWidget(self.flip_v_btn, 1)
        return self._column(field_row(tr("Rotate"), self.rotate_btn), field_row(tr("Flip"), flips), field_row("", self.auto_orient_btn))

    def _set_rotate_tooltip(self, auto_orient: bool) -> None:
        """Under Auto Orient, the 90° choices drop their own tips, which would hide what Rotate then does."""
        self.rotate_btn.set_choice_tooltip(1, "" if auto_orient else tr("Rotate 90° counter-clockwise."))
        self.rotate_btn.set_choice_tooltip(3, "" if auto_orient else tr("Rotate 90° clockwise."))
        every = tr("Rotate: turn every frame of the roll, counter-clockwise or clockwise.")
        unsure = tr("Rotate: turn the photos that Auto Orient is not sure about.")
        self.rotate_btn.setToolTip(wrap_tooltip(unsure if auto_orient else every))

    def _build_look(self) -> QVBoxLayout:
        self.auto_crop_btn = labeled_toggle(
            "ph.magic-wand", tr("Auto Crop"), False, tr("Auto Crop: find the edges of the picture and crop to them.")
        )
        self.square_btn = labeled_toggle(
            "np.angle",
            tr("Square First"),
            False,
            tr("Square First: straighten the frame to its film edges before Auto Crop crops it."),
        )
        self.ratio_combo = StepCombo()
        self.ratio_combo.setToolTip(wrap_tooltip(tr("Shape of the crop, for Auto Crop and the crop tool.")))
        add_choice_items(self.ratio_combo, [r.value for r in CROP_RATIO_CHOICES])
        crop = QWidget()
        row = QHBoxLayout(crop)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.auto_crop_btn, 1)
        row.addWidget(self.square_btn, 1)
        self.look_combo = StepCombo()
        self.look_combo.setToolTip(wrap_tooltip(tr("Edit preset: the look every new frame of the roll starts with.")))
        self.look_combo.set_choices([tr("Same as Last Edit"), tr("NegPy Defaults")], [f"{LOOK_LAST}:", f"{LOOK_DEFAULTS}:"])
        names = sorted(Presets.list_presets(), key=str.casefold)
        if names:
            self.look_combo.insertSeparator(self.look_combo.count())
        for name in names:
            self.look_combo.addItem(name, f"{LOOK_PRESET}:{name}")
        self.look_hint = hint_label("", "warning")
        self.look_hint.setVisible(False)
        return self._column(
            field_row(tr("Crop"), crop),
            field_row(tr("Ratio"), self.ratio_combo),
            field_row(tr("Edit preset"), self.look_combo),
            self._under_field(self.look_hint),
        )

    def _build_footer(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.addStretch()
        cancel_btn = QPushButton(tr("Cancel"))
        cancel_btn.clicked.connect(self.reject)
        self.start_btn = QPushButton(tr("Apply") if self._started else tr("Start Roll"))
        self.start_btn.clicked.connect(self.accept)
        row.addWidget(cancel_btn)
        row.addWidget(self.start_btn)
        return row

    def _connect_signals(self) -> None:
        self.preset_combo.currentIndexChanged.connect(lambda _i: self._on_roll_preset_picked())
        self.save_preset_btn.clicked.connect(self._on_save_preset)
        self.delete_preset_btn.clicked.connect(self._on_delete_preset)
        self.name_edit.textChanged.connect(lambda _t: self._validate())
        self.folder_edit.textChanged.connect(lambda _t: self._validate())
        self.next_name_btn.clicked.connect(self._on_next_name)
        self.browse_btn.clicked.connect(self._on_browse)
        self.film_btn.currentChanged.connect(lambda _i: self._sync_light())
        self.source_btn.currentChanged.connect(lambda _i: self._sync_light())
        self.source_btn.currentChanged.connect(lambda _i: self._sync_next_steps())
        self.auto_orient_btn.toggled.connect(self._set_rotate_tooltip)
        self.auto_orient_btn.clicked.connect(lambda on: on and self._get_orient_model())
        self.auto_crop_btn.toggled.connect(self.square_btn.setEnabled)
        self.look_combo.currentIndexChanged.connect(lambda _i: self.look_hint.setVisible(False))
        self.metadata_preset_combo.selection_changed.connect(self._on_metadata_preset)
        for choice in (self.film_btn, self.source_btn, self.light_btn, self.rotate_btn):
            choice.currentChanged.connect(lambda _i: self._sync_roll_preset())
        for combo in (self.ratio_combo, self.look_combo):
            combo.currentIndexChanged.connect(lambda _i: self._sync_roll_preset())
        for toggle in (
            self.half_frame_btn,
            self.flip_h_btn,
            self.flip_v_btn,
            self.auto_orient_btn,
            self.auto_crop_btn,
            self.square_btn,
        ):
            toggle.toggled.connect(lambda _on: self._sync_roll_preset())

    def _touch(self, group: str) -> None:
        self._sync_roll_preset()

    # ── roll name and folder ────────────────────────────────────────────

    def folder(self) -> str:
        return self.folder_edit.text().strip()

    def roll_name(self) -> str:
        return roll_folder_name(self.name_edit.text()) or ""

    def _on_next_name(self) -> None:
        current = self.roll_name()
        if current:
            folder = self.folder()
            self.name_edit.setText(next_roll_name(current, lambda name: new_roll.name_taken(self._repo, folder, name)))

    def _on_browse(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, tr("Select Output Folder"), self.folder())
        if folder:
            self.folder_edit.setText(folder)

    def _validate(self) -> None:
        folder, name = self.folder(), self.roll_name()
        problem = ""
        if not self._started:
            if not folder:
                problem = tr("Choose the folder that holds your rolls.")
            elif not os.path.isdir(folder):
                problem = tr("This folder does not exist. Choose another one.")
            elif not name:
                problem = tr("A roll name cannot contain a slash. Type another name.")
            elif new_roll.name_refused(folder, name):
                problem = tr("NegPy cannot use this name in this folder. Type another name, or choose another folder.")
            elif new_roll.name_taken(self._repo, folder, name):
                problem = tr("“{name}” is already used in this folder. Click + for the next free name.", name=name)
        self.target_hint.setText(problem or tr("Scans go to {path}", path=os.path.join(folder, name)))
        set_hint_kind(self.target_hint, "warning" if problem else "muted")
        self.start_btn.setEnabled(not problem)

    def _get_orient_model(self) -> bool:
        """Offer the download that Auto Orient needs; without it the choice goes off."""
        if orient_model_available() or OrientDownloadDialog(self, repo=self._repo).exec() == QDialog.DialogCode.Accepted:
            return True
        self.auto_orient_btn.setChecked(False)
        return False

    def accept(self) -> None:
        if not self.auto_orient_btn.isChecked() or self._get_orient_model():
            super().accept()

    def _on_gear_changed(self, field: str, combo: SearchableGearCombo) -> None:
        super()._on_gear_changed(field, combo)
        if field == "film_stock_id" and not combo.selected_id():
            self._meta = replace(self._meta, film="")  # the window has no field that shows the bare name

    # ── choices ─────────────────────────────────────────────────────────

    def _show_settings(self, settings: NewRollSettings) -> None:
        """Every choice but the name, folder, date and place; on a started roll the fixed ones stay."""
        pairs: list[tuple[Any, Any]] = [
            (self.film_btn, settings.film),
            (self.light_btn, settings.light),
            (self.rotate_btn, settings.rotation),
            (self.source_btn, settings.source),
        ]
        for btn, value in pairs:
            btn.setCurrentIndex(btn.findData(value))
        self.half_frame_btn.setChecked(settings.half_frame)
        self.flip_h_btn.setChecked(settings.flip_horizontal)
        self.flip_v_btn.setChecked(settings.flip_vertical)
        self.auto_orient_btn.setChecked(settings.auto_orient)
        self.auto_crop_btn.setChecked(settings.auto_crop)
        self.square_btn.setChecked(settings.square_first)
        self.square_btn.setEnabled(settings.auto_crop)
        self.ratio_combo.setCurrentIndex(max(0, self.ratio_combo.findData(canonical_crop_ratio(settings.crop_ratio))))
        look = self.look_combo.findData(f"{settings.look}:{settings.edit_preset if settings.look == LOOK_PRESET else ''}")
        self.look_combo.setCurrentIndex(max(0, look))
        if look < 0:
            self.look_hint.setText(
                tr("The edit preset “{name}” no longer exists. Same as Last Edit takes its place.", name=settings.edit_preset)
            )
        self.look_hint.setVisible(look < 0)
        self._sync_light()

    def _sync_light(self) -> None:
        """Hidden where the choice does nothing: a B&W negative prints the same under either light. It shows
        with or without a Scanlight, which can connect or drop out after this window closes."""
        lit = self.film_btn.currentData() != new_roll.BW
        self.light_row.setVisible(lit)
        self.light_hint.setVisible(lit and self.source_btn.currentData() == scan_setups.CAMERA)

    def _sync_next_steps(self) -> None:
        if self._started:
            self.next_steps.setText(
                tr(
                    "Film and metadata change every frame that follows the roll. Rotation, flips, Auto Orient, crop and edit preset "
                    "change new frames and the frames you have not opened yet."
                )
            )
            return
        source = self.source_btn.currentData()
        self.next_steps.setText(_numbered(tr("After Start Roll, on the Scan tab:"), _NEXT_STEPS[source]))

    def plan(self) -> NewRollPlan:
        meta = self._metadata_from_fields()
        blank = MetadataConfig()

        def filled(names) -> Dict[str, Any]:
            return {n: getattr(meta, n) for n in names if getattr(meta, n) != getattr(blank, n)}

        look, _sep, edit_preset = str(self.look_combo.currentData()).partition(":")
        settings = NewRollSettings(
            film=self.film_btn.currentData(),
            source=self.source_btn.currentData(),
            light=self.light_btn.currentData(),
            half_frame=self.half_frame_btn.isChecked(),
            rotation=self.rotate_btn.currentData(),
            flip_horizontal=self.flip_h_btn.isChecked(),
            flip_vertical=self.flip_v_btn.isChecked(),
            auto_orient=self.auto_orient_btn.isChecked(),
            auto_crop=self.auto_crop_btn.isChecked(),
            square_first=self.square_btn.isChecked(),
            crop_ratio=str(self.ratio_combo.currentData()),
            look=look,
            edit_preset=edit_preset,
            roll_preset=self._roll_preset,
            metadata=filled(new_roll.METADATA_FIELDS),
        )
        return NewRollPlan(settings, filled(new_roll.ONCE_FIELDS))

    def _on_metadata_preset(self, name: str) -> None:
        if self._load_metadata_preset(name) and any(getattr(self._meta, f) for f in new_roll.ONCE_FIELDS):
            # The preset filled a date or a place, which belong to one roll: show them.
            self.more_fold.set_open(True)
        self._sync_roll_preset()

    # ── roll presets ────────────────────────────────────────────────────

    def _list_roll_presets(self, current: str = "") -> None:
        names = sorted(RollPresets.list_presets(), key=str.casefold)
        blocked = self.preset_combo.blockSignals(True)
        self.preset_combo.set_choices([tr("None"), *names], ["", *names])
        self.preset_combo.blockSignals(blocked)
        self._set_roll_preset(current if current in names else "")

    def _set_roll_preset(self, name: str) -> None:
        self._roll_preset = name
        data = RollPresets.load_preset(name) if name else None
        self._preset_settings = None if data is None else NewRollSettings.from_dict(data)
        self.delete_preset_btn.setEnabled(bool(name))
        self._sync_roll_preset()

    def _is_edited(self) -> bool:
        """Whether a choice that shows differs from the roll preset; on a started roll the fixed ones do not count."""
        if self._preset_settings is None:
            return False
        now = replace(self.plan().settings, roll_preset="")
        preset = replace(self._preset_settings, roll_preset="", crop_ratio=canonical_crop_ratio(self._preset_settings.crop_ratio))
        if self.light_row.isHidden():
            preset = replace(preset, light=now.light)
        if self._started:
            preset = replace(preset, source=now.source, half_frame=now.half_frame)
        return now != preset

    def _sync_roll_preset(self) -> None:
        """Show the preset as edited once a choice differs from it. The saved one stays in the list, to go back to."""
        if self._filling:
            return
        name, mark = self._roll_preset, f"{self._roll_preset}:"  # no preset name holds a colon
        edited = self._is_edited()
        combo = self.preset_combo
        blocked = combo.blockSignals(True)
        for i in reversed(range(combo.count())):
            if str(combo.itemData(i)).endswith(":"):
                combo.removeItem(i)
        at = max(0, combo.findData(name))
        if edited:
            at += 1
            combo.insertItem(at, tr("{name} (edited)", name=name), mark)
        combo.setCurrentIndex(at)
        combo.blockSignals(blocked)

    def _on_roll_preset_picked(self) -> None:
        name = str(self.preset_combo.currentData() or "")
        data = RollPresets.load_preset(name) if name else None
        if data is not None:
            settings = NewRollSettings.from_dict(data)
            if self._started:
                settings = replace(settings, source=self.source_btn.currentData(), half_frame=self.half_frame_btn.isChecked())
            once = {f: getattr(self._metadata_from_fields(), f) for f in new_roll.ONCE_FIELDS}
            self._meta = MetadataConfig(**{**settings.metadata, **once})
            self._filling = True
            try:
                self._show_metadata()
                self._show_settings(settings)
            finally:
                self._filling = False
        self._set_roll_preset(name)

    def _on_save_preset(self) -> None:
        name, ok = QInputDialog.getText(self, tr("Save Preset"), tr("Name:"), text=self._roll_preset)
        name = name.strip()
        if not ok or not name:
            return
        if not is_valid_preset_name(name):
            QMessageBox.warning(self, tr("Preset Name"), tr('A preset name cannot contain / \\ : * ? " < > | or start or end with a dot.'))
            return
        if RollPresets.exists(name) and (
            QMessageBox.question(self, tr("Replace Preset"), tr("A preset named '{name}' already exists. Replace it?", name=name))
            != QMessageBox.StandardButton.Yes
        ):
            return
        data = asdict(self.plan().settings)
        data.pop("roll_preset")
        try:
            RollPresets.save_preset(name, data)
        except OSError as e:
            QMessageBox.warning(self, tr("Save Preset"), tr("Could not save the preset: {error}", error=e))
            return
        self._list_roll_presets(name)

    def _on_delete_preset(self) -> None:
        name = self._roll_preset
        if name and confirm_delete_named(self, tr("Preset"), name):
            RollPresets.delete_preset(name)
            self._list_roll_presets()
