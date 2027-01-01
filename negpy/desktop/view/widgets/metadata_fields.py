"""The metadata fields that Roll Settings and New Roll share: each edits one scratch MetadataConfig the
way the Metadata panel edits its own. A dialog mixes this in, lays the fields out and overrides `_touch`."""

from dataclasses import replace

from PyQt6.QtWidgets import QLineEdit

from negpy.desktop.settings_catalog import SettingRow, preset_config, rows_for_keys
from negpy.desktop.view.styles.templates import add_choice_items, icon_button, wrap_tooltip
from negpy.desktop.view.widgets.location_picker_dialog import LocationPickerDialog
from negpy.desktop.view.widgets.searchable_gear_combo import SearchableGearCombo
from negpy.desktop.view.widgets.step_combo import StepCombo
from negpy.features.metadata.capture import (
    CAPTURE_DATE_HINT,
    DEV_TIME_HINT,
    format_dev_time,
    format_temperature,
    parse_capture_date,
    parse_coords,
    parse_dev_time,
    parse_temperature,
    place_summary,
)
from negpy.features.metadata.gear_logic import metadata_from_gear, metadata_from_process, metadata_from_scan_setup
from negpy.features.metadata.gear_models import GearLibrary
from negpy.features.metadata.models import FORMAT_OPTIONS, MetadataConfig, PUSH_PULL_LABELS, PUSH_PULL_VALUES, format_label, format_value
from negpy.kernel.system.i18n import tr
from negpy.services.assets.presets import MetadataPresets


def _push_pull_index(value: int) -> int:
    return PUSH_PULL_VALUES.index(value if value in PUSH_PULL_VALUES else 0)


class MetadataFields:
    _meta: MetadataConfig
    _library: GearLibrary
    _repo = None

    def _touch(self, group: str) -> None:
        """A field of *group*, a Metadata row label of settings_catalog.CATALOG, changed by hand."""

    def _set_meta(self, group: str, **kwargs) -> None:
        self._meta = replace(self._meta, **kwargs)
        self._touch(group)

    # ── gear ────────────────────────────────────────────────────────────

    def _make_gear_fields(self) -> None:
        self.camera_combo = SearchableGearCombo(placeholder=tr("Search cameras…"))
        self.camera_combo.setToolTip(wrap_tooltip(tr("Click and type to search for the original film camera body.")))
        self.camera_combo.set_gear_items(self._library.cameras, self._meta.camera_id or "", lambda c: c.resolved_display_name)
        self.camera_combo.selection_changed.connect(lambda _id: self._on_gear_changed("camera_id", self.camera_combo))

        self.lens_combo = SearchableGearCombo(placeholder=tr("Search lenses…"))
        self.lens_combo.setToolTip(wrap_tooltip(tr("Click and type to search for the lens used on the film camera.")))
        self.lens_combo.set_gear_items(self._library.lenses, self._meta.lens_id or "", lambda x: x.resolved_display_name)
        self.lens_combo.selection_changed.connect(lambda _id: self._on_gear_changed("lens_id", self.lens_combo))

        self.film_stock_combo = SearchableGearCombo(placeholder=tr("Search film stocks…"))
        self.film_stock_combo.setToolTip(wrap_tooltip(tr("Click and type to search for the film stock of the original capture.")))
        self.film_stock_combo.set_gear_items(self._library.film_stocks, self._meta.film_stock_id or "", lambda x: x.resolved_display_name)
        self.film_stock_combo.selection_changed.connect(lambda _id: self._on_gear_changed("film_stock_id", self.film_stock_combo))

        self.format_combo = StepCombo()
        self.format_combo.setToolTip(wrap_tooltip(tr("Film format written to the frame's metadata")))
        add_choice_items(self.format_combo, FORMAT_OPTIONS)
        self.format_combo.setCurrentIndex(max(0, self.format_combo.findData(format_label(self._meta.format))))
        self.format_combo.currentTextChanged.connect(self._on_format_changed)

        self.format_other_edit = QLineEdit()
        self.format_other_edit.setPlaceholderText(tr("e.g. 6×7"))
        self.format_other_edit.setToolTip(wrap_tooltip(tr("A format the list does not carry, written as you type it")))
        self.format_other_edit.setText(self._meta.format_other)
        self.format_other_edit.setVisible(self._meta.format == "Other")
        self.format_other_edit.textEdited.connect(lambda t: self._set_meta("Film and Gear", format_other=t.strip()))

    def _on_gear_changed(self, field: str, combo: SearchableGearCombo) -> None:
        self._meta = metadata_from_gear(self._meta, self._library, **{field: combo.selected_id()})
        self.format_combo.setCurrentIndex(max(0, self.format_combo.findData(format_label(self._meta.format))))
        self.format_other_edit.setText(self._meta.format_other)
        self.format_other_edit.setVisible(self._meta.format == "Other")
        self._touch("Film and Gear")

    def _on_format_changed(self, _text: str) -> None:
        value = format_value(self.format_combo.currentData())
        self.format_other_edit.setVisible(value == "Other")
        self._set_meta("Film and Gear", format=value)

    # ── date and place ──────────────────────────────────────────────────

    def _make_capture_fields(self) -> None:
        self.capture_date_edit = QLineEdit()
        self.capture_date_edit.setPlaceholderText(tr(CAPTURE_DATE_HINT))
        self.capture_date_edit.setText(self._meta.capture_date)
        self.capture_date_edit.setToolTip(wrap_tooltip(tr("When the frames were taken: a year, a month, a date, or a date and time.")))
        self.capture_date_edit.textEdited.connect(lambda _t: self._touch("Capture Date"))

        self.place_edit = QLineEdit()
        self.place_edit.setPlaceholderText(tr("Pick on a map, or paste coordinates"))
        self.place_edit.setText(self._place_text())
        self.place_edit.setToolTip(
            wrap_tooltip(tr("Paste a coordinate pair or a map link for the capture place, or pick one with the map button."))
        )
        self.place_edit.editingFinished.connect(self._on_place_edited)
        self.map_btn = icon_button("ph.map-pin", tr("Pick the capture place on a map (contacts OpenStreetMap)"))
        self.map_btn.clicked.connect(self._open_location_picker)

    def _place_text(self) -> str:
        m = self._meta
        return place_summary(m.location_city, m.location_state, m.location_country, m.gps_latitude, m.gps_longitude)

    def _typed_place(self) -> dict:
        """What the Place text changes: blank clears the place, coordinates replace it, a place name is only shown."""
        text = self.place_edit.text().strip()
        coords = parse_coords(text) if text else (None, None)
        if coords is None or text == self._place_text():
            return {}
        return {
            "gps_latitude": coords[0],
            "gps_longitude": coords[1],
            **dict.fromkeys(("location_city", "location_state", "location_country"), ""),
        }

    def _on_place_edited(self) -> None:
        if typed := self._typed_place():
            self._set_meta("Place", **typed)

    def _open_location_picker(self) -> None:
        dlg = LocationPickerDialog(
            self._meta.gps_latitude,
            self._meta.gps_longitude,
            self._meta.location_city,
            self._meta.location_state,
            self._meta.location_country,
            parent=self,
            repo=self._repo,
        )
        if dlg.exec() != dlg.DialogCode.Accepted:
            return
        lat, lon, city, state, country = dlg.location()
        self._set_meta("Place", gps_latitude=lat, gps_longitude=lon, location_city=city, location_state=state, location_country=country)
        self.place_edit.setText(self._place_text())

    # ── development ─────────────────────────────────────────────────────

    def _make_process_fields(self) -> None:
        self.process_combo = SearchableGearCombo(placeholder=tr("Search processes…"))
        self.process_combo.setToolTip(wrap_tooltip(tr("A saved development recipe that fills Developer and Push / Pull.")))
        self.process_combo.set_gear_items(self._library.processes, self._meta.process_id or "", lambda p: p.resolved_display_name)
        self.process_combo.selection_changed.connect(lambda _id: self._on_process_selected())

        self.developer_edit = QLineEdit()
        self.developer_edit.setPlaceholderText(tr("e.g. D-76"))
        self.developer_edit.setToolTip(wrap_tooltip(tr("Developer the film was processed in.")))
        self.dilution_edit = QLineEdit()
        self.dilution_edit.setPlaceholderText(tr("e.g. 1+50"))
        self.dilution_edit.setToolTip(wrap_tooltip(tr("Working strength, for example 1+1, 1+50 or stock.")))
        self.push_pull_combo = StepCombo()
        self.push_pull_combo.setToolTip(wrap_tooltip(tr("Stops the film was pushed or pulled in development.")))
        add_choice_items(self.push_pull_combo, [PUSH_PULL_LABELS[v] for v in PUSH_PULL_VALUES])
        self.dev_time_edit = QLineEdit()
        self.dev_time_edit.setPlaceholderText(tr(DEV_TIME_HINT))
        self.dev_time_edit.setToolTip(wrap_tooltip(tr("Development time, as mm:ss or plain minutes.")))
        self.dev_temp_edit = QLineEdit()
        self.dev_temp_edit.setPlaceholderText(tr("e.g. 20"))
        self.dev_temp_edit.setToolTip(wrap_tooltip(tr("Development temperature, in °C.")))

        self._show_process()
        for edit in (self.developer_edit, self.dilution_edit, self.dev_time_edit, self.dev_temp_edit):
            edit.textEdited.connect(lambda _t: self._touch("Development"))
        self.push_pull_combo.currentIndexChanged.connect(lambda _i: self._touch("Development"))

    def _show_process(self) -> None:
        self.developer_edit.setText(self._meta.developer)
        self.dilution_edit.setText(self._meta.process_dilution)
        self.push_pull_combo.setCurrentIndex(_push_pull_index(self._meta.push_pull))
        self.dev_time_edit.setText(format_dev_time(self._meta.process_time_seconds))
        self.dev_temp_edit.setText(format_temperature(self._meta.process_temperature_c))

    def _on_process_selected(self) -> None:
        self._meta = metadata_from_process(self._meta, self._library, self.process_combo.selected_id())
        self._show_process()
        self._touch("Development")

    # ── scanning ────────────────────────────────────────────────────────

    def _make_scanning_fields(self) -> None:
        self.scan_setup_combo = SearchableGearCombo(placeholder=tr("Search scan setups…"))
        self.scan_setup_combo.setToolTip(wrap_tooltip(tr("A saved digitizing setup that fills Scanning.")))
        self.scan_setup_combo.set_gear_items(self._library.scan_setups, self._meta.scanning_id or "", lambda s: s.resolved_display_name)
        self.scan_setup_combo.selection_changed.connect(lambda _id: self._on_scan_setup_selected())
        self.scanning_edit = QLineEdit()
        self.scanning_edit.setPlaceholderText(tr("e.g. DSLR copy-stand scan"))
        self.scanning_edit.setToolTip(wrap_tooltip(tr("How the film was digitized.")))
        self.scanning_edit.setText(self._meta.scanning)
        self.scanning_edit.textEdited.connect(lambda _t: self._touch("Scanning"))

    def _on_scan_setup_selected(self) -> None:
        self._meta = metadata_from_scan_setup(self._meta, self._library, self.scan_setup_combo.selected_id())
        self.scanning_edit.setText(self._meta.scanning)
        self._touch("Scanning")

    # ── all of them ─────────────────────────────────────────────────────

    def _load_metadata_preset(self, name: str) -> list[SettingRow]:
        """Take the metadata preset *name* into the fields; returns the rows it stores."""
        data = MetadataPresets.load_preset(name) if name else None
        if not data:
            return []
        stored = preset_config(data).metadata
        rows = rows_for_keys(data, "metadata")
        self._meta = replace(self._metadata_from_fields(), **{f: getattr(stored, f) for row in rows for f in row.fields})
        self._show_metadata()
        return rows

    def _show_metadata(self) -> None:
        m = self._meta
        self.camera_combo.set_selected_id(m.camera_id or "")
        self.lens_combo.set_selected_id(m.lens_id or "")
        self.film_stock_combo.set_selected_id(m.film_stock_id or "")
        self.format_combo.setCurrentIndex(max(0, self.format_combo.findData(format_label(m.format))))
        self.format_other_edit.setText(m.format_other)
        self.format_other_edit.setVisible(m.format == "Other")
        self.capture_date_edit.setText(m.capture_date)
        self.place_edit.setText(self._place_text())
        self.process_combo.set_selected_id(m.process_id or "")
        self._show_process()
        self.scan_setup_combo.set_selected_id(m.scanning_id or "")
        self.scanning_edit.setText(m.scanning)

    def _metadata_from_fields(self) -> MetadataConfig:
        """The scratch metadata with the free-text fields parsed the way the Metadata panel does at
        persist time: unreadable text keeps the stored value, blank clears it."""
        date_text = self.capture_date_edit.text().strip()
        parsed_date = parse_capture_date(date_text)
        capture_date = parsed_date.xmp_text() if parsed_date else ("" if not date_text else self._meta.capture_date)

        time_text = self.dev_time_edit.text().strip()
        process_time_seconds = None
        if time_text:
            parsed_time = parse_dev_time(time_text)
            process_time_seconds = self._meta.process_time_seconds if parsed_time is None else parsed_time

        temp_text = self.dev_temp_edit.text().strip()
        process_temperature_c = None
        if temp_text:
            parsed_temp = parse_temperature(temp_text)
            process_temperature_c = self._meta.process_temperature_c if parsed_temp is None else parsed_temp

        return replace(
            self._meta,
            capture_date=capture_date,
            **self._typed_place(),
            developer=self.developer_edit.text().strip(),
            process_dilution=self.dilution_edit.text().strip(),
            push_pull=PUSH_PULL_VALUES[self.push_pull_combo.currentIndex()],
            process_time_seconds=process_time_seconds,
            process_temperature_c=process_temperature_c,
            scanning=self.scanning_edit.text().strip(),
            format_other=self.format_other_edit.text().strip() if self._meta.format == "Other" else "",
        )
