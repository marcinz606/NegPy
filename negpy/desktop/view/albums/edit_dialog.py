"""Edit Album: the name and the gear of an album that already exists.

An album's name, film, camera, lens and capture date are roll-wide facts, so they
live in the roll's own defaults. The dialog edits those values and leaves the
frames themselves alone.
"""

from __future__ import annotations

from typing import Any, Optional

from PyQt6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLineEdit,
    QVBoxLayout,
    QWidget,
)

from negpy.desktop.view.styles.templates import (
    field_label,
    hint_label,
    labeled_action,
    labeled_toggle,
    pin_dialog_default,
    section_subheader,
    wrap_tooltip,
)
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.dialog_geometry import remember_dialog_geometry
from negpy.desktop.view.widgets.searchable_gear_combo import SearchableGearCombo
from negpy.features.metadata.capture import parse_capture_date
from negpy.features.metadata.gear_logic import metadata_from_gear
from negpy.features.metadata.models import MetadataConfig
from negpy.kernel.system.i18n import tr


class EditAlbumDialog(QDialog):
    """Edits the name and the gear of an album.

    The film, camera and lens come from the gear library, and the free-text fields
    take what the user typed. Every frame of the album keeps its own edit; only the
    album-wide facts change.
    """

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        repo=None,
        library: Any = None,
        name: str = "",
        defaults: Optional[dict] = None,
        ai_recognition: bool = False,
        ai_metering: bool = False,
        ai_face_priority: bool = False,
        black_compensation: bool = False,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("Edit Album"))
        self.setMinimumWidth(520)
        self._library = library
        self._defaults = dict(defaults or {})

        root = QVBoxLayout(self)
        root.setContentsMargins(THEME.space_2xl, THEME.space_2xl, THEME.space_2xl, THEME.space_2xl)
        root.setSpacing(THEME.space_lg)

        root.addWidget(hint_label(tr("The album's name, film, camera and lens. Every frame of the album keeps its own edit.")))

        root.addWidget(field_label(tr("Name")))
        self.name_edit = QLineEdit(name)
        self.name_edit.setToolTip(wrap_tooltip(tr("The album's name in the library")))
        root.addWidget(self.name_edit)

        root.addWidget(field_label(tr("Film stock")))
        self.film_combo = SearchableGearCombo(placeholder=tr("Search film stocks…"))
        self.film_combo.setToolTip(wrap_tooltip(tr("The film the album was shot on")))
        if library is not None:
            self.film_combo.set_gear_items(library.film_stocks, "", lambda x: x.resolved_display_name)
        self.film_combo.set_selected_id(str(self._defaults.get("film_stock_id") or ""))
        root.addWidget(self.film_combo)

        gear = QHBoxLayout()
        gear.setSpacing(THEME.space_lg)
        for label, key, placeholder, tip in (
            (tr("Camera"), "camera_combo", tr("Search cameras…"), tr("The camera the film was shot with.")),
            (tr("Lens"), "lens_combo", tr("Search lenses…"), tr("The lens the film was shot with.")),
        ):
            column = QVBoxLayout()
            column.setSpacing(THEME.space_xs)
            column.addWidget(field_label(label))
            combo = SearchableGearCombo(placeholder=placeholder)
            combo.setToolTip(wrap_tooltip(tip))
            setattr(self, key, combo)
            column.addWidget(combo)
            gear.addLayout(column, 1)
        if library is not None:
            self.camera_combo.set_gear_items(library.cameras, "", lambda c: c.resolved_display_name)
            self.lens_combo.set_gear_items(library.lenses, "", lambda x: x.resolved_display_name)
        self.camera_combo.set_selected_id(str(self._defaults.get("camera_id") or ""))
        self.lens_combo.set_selected_id(str(self._defaults.get("lens_id") or ""))
        root.addLayout(gear)

        root.addWidget(field_label(tr("Capture date")))
        self.capture_date_edit = QLineEdit(str(self._defaults.get("capture_date") or ""))
        self.capture_date_edit.setPlaceholderText(tr("YYYY-MM-DD"))
        self.capture_date_edit.setToolTip(wrap_tooltip(tr("When the frames were taken: a year, a month, a date, or a date and time.")))
        root.addWidget(self.capture_date_edit)

        root.addWidget(section_subheader(tr("AI RECOGNITION")))
        self.ai_recognition_toggle = labeled_toggle(
            "fa5s.robot",
            tr("AI Recognition"),
            ai_recognition,
            tr("Recognize every frame of the album in the background."),
        )
        root.addWidget(self.ai_recognition_toggle)
        self.ai_metering_toggle = labeled_toggle(
            "fa5s.magic",
            tr("AI Metering Region"),
            ai_metering,
            tr("Measure the area around the subject the AI found, instead of the whole picture."),
        )
        root.addWidget(self.ai_metering_toggle)
        self.ai_face_toggle = labeled_toggle(
            "fa5s.user",
            tr("Face Priority"),
            ai_face_priority,
            tr("Let the faces the AI found weigh in on the reading, for every frame of the album."),
        )
        root.addWidget(self.ai_face_toggle)
        self.ai_recognition_toggle.toggled.connect(self._sync_ai_metering)
        self._sync_ai_metering(ai_recognition)

        root.addWidget(section_subheader(tr("PRINT")))
        self.black_compensation_toggle = labeled_toggle(
            "fa5s.adjust",
            tr("Black Compensation"),
            black_compensation,
            tr("Print the film base as the paper's black, for every frame of the album."),
        )
        root.addWidget(self.black_compensation_toggle)

        self.status_label = hint_label("")
        root.addWidget(self.status_label)

        footer = QHBoxLayout()
        footer.setSpacing(THEME.space_md)
        self.cancel_btn = labeled_action("", tr("Cancel"), tr("Close without changing the album"))
        self.cancel_btn.clicked.connect(self.reject)
        self.save_btn = labeled_action("fa5s.check", tr("Save"), tr("Save the album's new name and gear"))
        self.save_btn.clicked.connect(self._on_save)
        footer.addStretch(1)
        footer.addWidget(self.cancel_btn)
        footer.addWidget(self.save_btn)
        root.addLayout(footer)
        pin_dialog_default(self.save_btn, self.cancel_btn, scope=self)

        self.name_edit.setFocus()
        remember_dialog_geometry(self, repo, "edit_album")

    def _on_save(self) -> None:
        """The album needs a name and a readable date, so the dialog stays open until it has both."""
        if not self.album_name():
            self.status_label.setText(tr("The album needs a name"))
            return
        if self.capture_date_edit.text().strip() and not parse_capture_date(self.capture_date_edit.text().strip()):
            self.status_label.setText(tr("The capture date is not a date. Use YYYY-MM-DD."))
            return
        self.accept()

    def _sync_ai_metering(self, recognized: bool) -> None:
        """The metering region needs a subject, so it waits on the recognition."""
        self.ai_metering_toggle.setEnabled(recognized)
        self.ai_face_toggle.setEnabled(recognized)

    def album_name(self) -> str:
        return self.name_edit.text().strip()

    def album_metadata(self) -> dict:
        """The album's gear and capture date, as roll defaults."""
        meta = MetadataConfig()
        if self._library is not None:
            meta = metadata_from_gear(
                meta,
                self._library,
                camera_id=self.camera_combo.selected_id(),
                lens_id=self.lens_combo.selected_id(),
                film_stock_id=self.film_combo.selected_id(),
            )
        defaults = {
            "camera_id": meta.camera_id,
            "lens_id": meta.lens_id,
            "film_stock_id": meta.film_stock_id,
            "camera_make": meta.camera_make,
            "camera_model": meta.camera_model,
            "lens_make": meta.lens_make,
            "lens_model": meta.lens_model,
            "focal_length_mm": meta.focal_length_mm,
            "max_aperture": meta.max_aperture,
            "film": meta.film,
            "film_manufacturer": meta.film_manufacturer,
            "film_iso": meta.film_iso,
            "film_color_type": meta.film_color_type,
            "format": meta.format,
            "format_other": meta.format_other,
        }
        date_text = self.capture_date_edit.text().strip()
        if date_text:
            parsed = parse_capture_date(date_text)
            defaults["capture_date"] = parsed.xmp_text()
        return defaults

    def ai_recognition_enabled(self) -> bool:
        return self.ai_recognition_toggle.isChecked()

    def ai_metering_enabled(self) -> bool:
        return self.ai_metering_toggle.isChecked()

    def ai_face_priority_enabled(self) -> bool:
        return self.ai_face_toggle.isChecked()

    def black_compensation_enabled(self) -> bool:
        return self.black_compensation_toggle.isChecked()
