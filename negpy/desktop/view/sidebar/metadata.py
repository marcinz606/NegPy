from negpy.desktop.view.styles.templates import add_choice_items
from negpy.kernel.system.i18n import tr
from dataclasses import asdict, replace
from typing import Optional
from PyQt6.QtCore import QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLineEdit,
    QVBoxLayout,
    QWidget,
)

from negpy.desktop.settings_catalog import (
    apply_selected_fields,
    preset_config,
    rows_for_keys,
)
from negpy.desktop.view.shortcut_registry import tooltip_with_shortcut
from negpy.desktop.view.sidebar.base import BaseSidebar
from negpy.desktop.view.styles.templates import (
    FIELD_LABEL_WIDTH,
    field_label,
    field_row,
    wrap_tooltip,
)
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.controller import AppController
from negpy.desktop.view.widgets.collapsible import (
    NO_ROLL_SCOPE_HINT,
    CollapsibleSection,
    headless_card,
    make_section,
)
from negpy.desktop.view.widgets.section_help_dialog import SectionHelpDialog
from negpy.desktop.view.widgets.step_combo import StepCombo
from negpy.services.assets.rolls import card_fields
from negpy.desktop.view.widgets.sub_tabs import SubTabs, above_pages, tab_page
from negpy.desktop.view.widgets.tab_header import TabHeader
from negpy.desktop.view.widgets.assign_capture_times_dialog import open_assign_capture_times_dialog
from negpy.desktop.view.widgets.granular_settings_dialog import open_sequential_frame_dialog
from negpy.desktop.view.widgets.description_fields_dialog import DescriptionFieldsDialog
from negpy.desktop.view.widgets.gear_catalog_dialog import resolve_other_gear_pick
from negpy.desktop.view.widgets.location_picker_dialog import LocationPickerDialog
from negpy.desktop.view.widgets.metadata_caption import MetadataCaption
from negpy.desktop.view.widgets.saved_line_edit import SavedLineEdit
from negpy.desktop.view.widgets.searchable_gear_combo import SearchableGearCombo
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
from negpy.features.metadata.exif_read import extract_scan_from_exif
from negpy.features.metadata.timezone import capture_zone, is_zone, zone_names
from negpy.features.metadata.gear_logic import (
    OTHER_ID,
    metadata_from_gear,
    metadata_from_process,
    metadata_from_scan_setup,
    own_gear_entries,
)
from negpy.features.metadata.gear_models import GearLibrary
from negpy.features.metadata.models import (
    DEFAULT_DESCRIPTION_FIELDS,
    FORMAT_OPTIONS,
    GEAR_FIELDS,
    PROCESS_FIELDS,
    PUSH_PULL_LABELS,
    PUSH_PULL_VALUES,
    SCANNING_FIELDS,
    MetadataConfig,
    format_label,
    format_value,
)
from negpy.features.metadata.payload import build_metadata_payload
from negpy.services.assets.gear import GearProfiles
from negpy.services.assets.gear_match import folder_name_for_active_context, match_gear_for_folder
from negpy.services.assets.presets import MetadataPresets

PUSH_PULL_OPTIONS = [PUSH_PULL_LABELS[v] for v in PUSH_PULL_VALUES]
_TAB_ICONS = {
    "fields": "mdi6.tag-outline",
    "presets": "mdi6.tag-multiple-outline",
    "gear": "mdi6.toolbox-outline",
}
_SEQUENCE_TOOLTIP = tr("Assign sequential capture frame numbers to the selected frames or the whole roll")
_CAPTURE_TIMES_TOOLTIP = tr("Give the selected frames or the whole roll a day, a time in film order, a time zone and a place")

# What each clear shortcut empties: what the card's own picks fill, so a roll name and a film format stay.
_CLEARED_FIELDS = {
    "metadata_clear_gear": tuple(f for f in GEAR_FIELDS if f not in ("format", "format_other")),
    "metadata_clear_process": PROCESS_FIELDS,
    "metadata_clear_scanning": SCANNING_FIELDS,
}
# One row on a card can hold several fields; the card counts the row once, under this name.
_ROW_OF_FIELD = {
    **dict.fromkeys(("camera_id", "camera_make", "camera_model"), "camera"),
    **dict.fromkeys(("lens_id", "lens_make", "lens_model", "focal_length_mm", "max_aperture"), "lens"),
    **dict.fromkeys(("film_stock_id", "film", "film_manufacturer", "film_iso", "film_color_type"), "film_stock"),
    **dict.fromkeys(("format", "format_other"), "format"),
    **dict.fromkeys(("gps_latitude", "gps_longitude", "location_city", "location_state", "location_country"), "place"),
}


class MetadataSidebar(BaseSidebar):
    """Panel for analog gear metadata written to exported files."""

    gear_library_saved = pyqtSignal()

    def _init_ui(self) -> None:
        self.layout.setContentsMargins(0, 0, 0, 0)
        self.layout.setSpacing(0)
        conf = self.state.config.metadata
        self._gear_library: GearLibrary = GearProfiles.load_library()

        self.update_timer = QTimer()
        self.update_timer.setSingleShot(True)
        self.update_timer.setInterval(500)
        self.update_timer.timeout.connect(self._persist_all_metadata_settings)

        self.preview_timer = QTimer()
        self.preview_timer.setSingleShot(True)
        self.preview_timer.setInterval(100)
        self.preview_timer.timeout.connect(self._update_preview)

        self._dirty = False
        self._description_fields: tuple[str, ...] = conf.description_fields or DEFAULT_DESCRIPTION_FIELDS

        gear_body, gear = self._card_body()
        self.camera_combo = SearchableGearCombo(placeholder=tr("Search cameras…"))
        self.camera_combo.setToolTip(tr("Click and type to search for the original film camera body."))
        gear.addLayout(field_row(tr("Camera"), self.camera_combo))

        self.lens_combo = SearchableGearCombo(placeholder=tr("Search lenses…"))
        self.lens_combo.setToolTip(tr("Click and type to search for the lens used on the film camera."))
        gear.addLayout(field_row(tr("Lens"), self.lens_combo))

        self.film_stock_combo = SearchableGearCombo(placeholder=tr("Search film stocks…"))
        self.film_stock_combo.setToolTip(tr("Click and type to search for the film stock of the original capture."))
        gear.addLayout(field_row(tr("Film stock"), self.film_stock_combo))

        self.format_combo = StepCombo()
        self.format_combo.setToolTip(wrap_tooltip(tr("Film format written to the frame's metadata")))
        add_choice_items(self.format_combo, FORMAT_OPTIONS)
        self.format_combo.setCurrentIndex(max(0, self.format_combo.findData(format_label(conf.format))))
        gear.addLayout(field_row(tr("Film format"), self.format_combo))

        self.format_other_edit = QLineEdit()
        self.format_other_edit.setPlaceholderText(tr("e.g. 6×7"))
        self.format_other_edit.setText(conf.format_other)
        self.format_other_edit.setToolTip(tr("The film format, when the list does not have it."))
        self.format_other_edit.setVisible(conf.format == "Other")
        gear.addWidget(self.format_other_edit)
        self.gear_section = self._card(tr("Film and Gear"), "gear", gear_body, "fa5s.camera-retro")

        cap_body, cap = self._card_body()
        self.capture_frame_edit = QLineEdit()
        self.capture_frame_edit.setPlaceholderText(tr("e.g. 12"))
        if conf.capture_frame is not None:
            self.capture_frame_edit.setText(str(conf.capture_frame))
        self.capture_frame_edit.setToolTip(tr("The scan capture frame number, used in export filename templates as {{ frame }}."))
        self.frame_sequence_btn = self._labeled_action("", tr("Sequence…"), _SEQUENCE_TOOLTIP)
        cap.addLayout(field_row(tr("Frame"), self.capture_frame_edit, self.frame_sequence_btn))

        self.capture_date_edit = QLineEdit()
        self.capture_date_edit.setPlaceholderText(tr(CAPTURE_DATE_HINT))
        self.capture_date_edit.setText(conf.capture_date)
        self.capture_date_edit.setToolTip(tr("When the picture was taken: a year, a month, a date, or a date and time."))
        self.capture_times_btn = self._icon_action("fa5s.clock", _CAPTURE_TIMES_TOOLTIP)
        cap.addLayout(field_row(tr("Date"), self.capture_date_edit, self.capture_times_btn))

        place_row = QHBoxLayout()
        place_row.setSpacing(THEME.space_md)
        place_row.addWidget(field_label(tr("Place"), FIELD_LABEL_WIDTH))
        self.place_edit = SavedLineEdit()
        self.place_edit.setPlaceholderText(tr("Pick on a map, or paste coordinates"))
        self.place_edit.setToolTip(tr("Where the picture was taken: paste coordinates or a map link, or pick a place on the map."))
        place_row.addWidget(self.place_edit, 1)
        self.place_map_btn = self._icon_action("fa5s.map-marked-alt", tr("Pick the capture place on a map (contacts OpenStreetMap)"))
        place_row.addWidget(self.place_map_btn)
        self.place_clear_btn = self._icon_action("fa5s.times", tr("Clear the capture place"))
        place_row.addWidget(self.place_clear_btn)
        cap.addLayout(place_row)

        self.timezone_combo = SearchableGearCombo(placeholder=tr("Pick a place, or type a time zone"))
        self.timezone_combo.set_labeled_items([(name, name) for name in zone_names()], _zone_or_empty(conf.capture_timezone))
        self.timezone_combo.setToolTip(
            tr("The time zone of the capture: empty takes the zone of the place, or type to choose another zone.")
        )
        cap.addLayout(field_row(tr("Time zone"), self.timezone_combo))

        self.exposure_edit = QLineEdit()
        self.exposure_edit.setPlaceholderText(tr("e.g. 1/125s f/2.8 ISO 400"))
        self.exposure_edit.setText(conf.exposure_override)
        self.exposure_edit.setToolTip(tr("The exposure of the original shot, as text such as 1/125s f/2.8 ISO 400 -1/3ev."))
        cap.addLayout(field_row(tr("Exposure"), self.exposure_edit))
        self.capture_section = self._card(tr("Shot"), "capture", cap_body, "fa5s.clock")

        proc_body, proc = self._card_body()
        self.process_combo = SearchableGearCombo(placeholder=tr("Search processes…"))
        self.process_combo.setToolTip(tr("A saved development recipe, which fills Developer and Push / Pull."))
        proc.addLayout(field_row(tr("Saved process"), self.process_combo))

        self.developer_edit = QLineEdit()
        self.developer_edit.setPlaceholderText(tr("e.g. D-76"))
        self.developer_edit.setText(conf.developer)
        self.developer_edit.setToolTip(tr("The developer that the film was processed in."))
        proc.addLayout(field_row(tr("Developer"), self.developer_edit))
        self.dilution_edit = QLineEdit()
        self.dilution_edit.setPlaceholderText(tr("e.g. 1+50"))
        self.dilution_edit.setText(conf.process_dilution)
        self.dilution_edit.setToolTip(tr("Working strength, for example 1+1, 1+50 or stock."))
        proc.addLayout(field_row(tr("Dilution"), self.dilution_edit))

        self.push_pull_combo = StepCombo()
        add_choice_items(self.push_pull_combo, PUSH_PULL_OPTIONS)
        idx = PUSH_PULL_VALUES.index(conf.push_pull) if conf.push_pull in PUSH_PULL_VALUES else 3
        self.push_pull_combo.setCurrentIndex(idx)
        self.push_pull_combo.setToolTip(tr("How many stops the film was pushed or pulled in development."))
        proc.addLayout(field_row(tr("Push / Pull"), self.push_pull_combo))

        self.dev_time_edit = QLineEdit()
        self.dev_time_edit.setPlaceholderText(tr(DEV_TIME_HINT))
        self.dev_time_edit.setText(format_dev_time(conf.process_time_seconds))
        self.dev_time_edit.setToolTip(tr("Development time, as mm:ss or plain minutes."))
        proc.addLayout(field_row(tr("Time"), self.dev_time_edit))
        self.dev_temp_edit = QLineEdit()
        self.dev_temp_edit.setPlaceholderText(tr("e.g. 20 °C"))
        self.dev_temp_edit.setText(_temperature_text(conf.process_temperature_c))
        self.dev_temp_edit.setToolTip(tr("The developer temperature, in degrees Celsius."))
        proc.addLayout(field_row(tr("Temperature"), self.dev_temp_edit))

        self.process_section = self._card(tr("Development"), "process", proc_body, "fa5s.flask", expanded=False)

        scan_body, scan = self._card_body()
        self.scan_setup_combo = SearchableGearCombo(placeholder=tr("Search scan setups…"))
        self.scan_setup_combo.setToolTip(tr("A saved digitizing setup, which fills Scanning."))
        scan.addLayout(field_row(tr("Saved setup"), self.scan_setup_combo))

        self.scanning_edit = QLineEdit()
        self.scanning_edit.setPlaceholderText(tr("e.g. DSLR copy-stand scan"))
        self.scanning_edit.setText(conf.scanning)
        self.scanning_edit.setToolTip(tr("A note on how the film was digitized."))
        scan.addLayout(field_row(tr("Scanning"), self.scanning_edit))

        self.capture_roll_edit = QLineEdit()
        self.capture_roll_edit.setPlaceholderText(tr("e.g. Roll001"))
        self.capture_roll_edit.setText(conf.capture_roll)
        self.capture_roll_edit.setToolTip(tr("The scan capture roll name, used in export filename templates as {{ roll }}."))
        scan.addLayout(field_row(tr("Roll"), self.capture_roll_edit))
        self.scanning_section = self._card(tr("Scanning"), "scanning", scan_body, "mdi6.scanner", expanded=False)

        self._gear_combo_category = {
            id(self.camera_combo): "cameras",
            id(self.lens_combo): "lenses",
            id(self.film_stock_combo): "film_stocks",
            id(self.process_combo): "processes",
            id(self.scan_setup_combo): "scan_setups",
        }
        self._refresh_gear_combos()

        repo = self.controller.session.repo
        self.caption = MetadataCaption(show_fields=repo.get_global_setting("metadata_all_fields") is True)
        self.caption.set_protected(conf.protect_original_metadata)
        self.layout.addWidget(above_pages(headless_card(self.caption)))

        sections = tuple(section for _keys, section in self._scope_sections())
        self.tab_header = TabHeader(tr("Metadata"), linked=True)
        self.tab_header.bind(sections)
        self.tab_header.apply_requested.connect(lambda: self.controller.set_card_scope(self._card_keys(), "roll"))
        self.tab_header.roll_revert_requested.connect(lambda: self.controller.revert_to_roll(self._card_keys()))
        pages = [("fields", tr("Fields"), _TAB_ICONS["fields"], tab_page(self.tab_header, *sections))]
        self._gear_pages: dict[str, QVBoxLayout] = {}
        for key, title in (("presets", tr("Presets")), ("gear", tr("My Gear"))):
            page = tab_page()
            self._gear_pages[key] = page.layout()
            pages.append((key, title, _TAB_ICONS[key], page))
        self._gear_panel = None
        self.tabs = SubTabs(repo, "metadata_tab", pages)
        self.tabs.current_changed.connect(self._on_tab_changed)
        self.layout.addWidget(self.tabs, 1)

        for keys, section in self._scope_sections():
            section.scope_selected.connect(lambda scope, k=keys: self._on_scope_selected(k, scope))
            section.reset_requested.connect(lambda k=keys: self._reset_card(k))
            section.roll_revert_requested.connect(lambda k=keys: self.controller.revert_to_roll(k))

        # After every card: the tooltips it fills in span all of them.
        self.apply_shortcut_tooltips()
        self._set_metadata_controls_enabled(not conf.protect_original_metadata)

    def _on_tab_changed(self, key: str) -> None:
        if key == "presets" and self._gear_panel is not None:
            self._gear_panel.presets.on_activated()

    def show_tab(self, key: str) -> None:
        self.tabs.show_tab(key)

    def active_tab_header(self) -> Optional[TabHeader]:
        return self.tab_header if self.tabs.current_key() == "fields" else None

    def _scope_sections(self) -> tuple:
        """Every card with the ROLL_DEFAULT_FIELDS keys it drives: Shot drives two."""
        return (
            (("metadata_gear",), self.gear_section),
            (("metadata_capture", "metadata_exposure"), self.capture_section),
            (("metadata_process",), self.process_section),
            (("metadata_scanning",), self.scanning_section),
        )

    def _card_keys(self) -> tuple[str, ...]:
        return tuple(key for keys, _section in self._scope_sections() for key in keys)

    def _apply_roll_facts(self) -> None:
        """Gives the roll the cards that describe a whole roll. Shot describes one photo, so it goes only from its own card."""
        keys = tuple(key for keys, section in self._scope_sections() for key in keys if section is not self.capture_section)
        self.controller.set_card_scope(keys, "roll")

    def _on_scope_selected(self, card_keys: tuple[str, ...], scope: str) -> None:
        self.controller.set_card_scope(card_keys, scope)
        self._sync_scope_buttons()

    def _reset_card(self, card_keys: tuple[str, ...]) -> None:
        """Clears just this card's fields, then lets the roll fill them again on the cards
        still following it -- the same scoped reset every Roll-tab card has."""
        default = MetadataConfig()
        before = self.state.config
        self.update_config_section(
            "metadata",
            persist=True,
            render=False,
            readback_metrics=False,
            **{f: getattr(default, f) for key in card_keys for f in card_fields(key)},
        )
        self.controller.sync_metadata_card_locks(before)
        self.sync_ui()

    def _sync_scope_buttons(self) -> None:
        """Each card's Frame/Roll pair, Reset to Roll and edit count. Metadata is roll-wide by
        default -- one camera, one stock, one development -- so a card reads Roll until
        this frame is given something of its own. Frames that are not one roll have no
        shared camera or stock to read, so they are the frame's own with Roll disabled."""
        has_roll = self.state.active_roll_id is not None
        conf = self.state.config.metadata
        default = MetadataConfig()
        roll_facts = []
        locked_cards = self.controller.locked_roll_cards()
        revertible = self.controller.roll_revert_cards(self._card_keys())
        for card_keys, section in self._scope_sections():
            changed = {f for key in card_keys for f in card_fields(key) if getattr(conf, f) != getattr(default, f)}
            section.set_modified(len({_ROW_OF_FIELD.get(f, f) for f in changed}))
            locked = not locked_cards.isdisjoint(card_keys)
            label = AppController._ROLL_CARD_LABELS[card_keys[0]]
            section.set_scope_buttons(
                True,
                "frame" if locked or not has_roll else "roll",
                roll_tooltip=(
                    tr("{value} follows the roll: click to give the roll this frame's value", value=label)
                    if has_roll
                    else NO_ROLL_SCOPE_HINT
                ),
                frame_tooltip=tr("{value} is this frame's own", value=label),
                roll_enabled=has_roll,
            )
            section.set_roll_revert(not revertible.isdisjoint(card_keys))
            if locked and section is not self.capture_section:
                roll_facts.append(label)

        self.tab_header.refresh()
        self.tabs.button("fields").set_edits(sum(section.modified_count for _keys, section in self._scope_sections()))
        self.caption.offer_to_roll(roll_facts if has_roll else [])

    def _card_body(self) -> tuple[QWidget, QVBoxLayout]:
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(THEME.space_md)
        return body, layout

    def _card(self, title: str, key: str, content: QWidget, icon_name: str, expanded: bool = True) -> CollapsibleSection:
        return make_section(
            self.controller.session.repo,
            title,
            f"metadata_{key}",
            content,
            icon_name,
            default_expanded=expanded,
        )

    def _set_metadata_controls_enabled(self, enabled: bool) -> None:
        for _key, section in self._scope_sections():
            section.setEnabled(enabled)
        self.caption.set_protected(not enabled)
        if self._gear_panel is not None:
            self._gear_panel.presets.set_apply_allowed(enabled)

    def _on_protect_toggled(self, checked: bool) -> None:
        self._set_metadata_controls_enabled(not checked)
        self.update_config_section("metadata", persist=True, render=False, readback_metrics=False, protect_original_metadata=checked)
        self.preview_timer.start()

    def _connect_signals(self) -> None:
        self.caption.protect_toggled.connect(self._on_protect_toggled)
        self.caption.description_requested.connect(self._open_description_fields)
        self.caption.apply_requested.connect(self._apply_roll_facts)
        self.caption.infer_requested.connect(self._on_gear_infer_from_folder)
        self.caption.guide_requested.connect(self._open_preview_guide)
        self.caption.fields_toggled.connect(lambda on: self.controller.session.repo.save_global_setting("metadata_all_fields", on))
        self.frame_sequence_btn.clicked.connect(self._open_sequence_dialog)
        self.capture_times_btn.clicked.connect(self._open_capture_times_dialog)
        self.camera_combo.selection_changed.connect(self._on_gear_changed)
        self.lens_combo.selection_changed.connect(self._on_gear_changed)
        self.film_stock_combo.selection_changed.connect(self._on_gear_changed)

        self.capture_date_edit.textChanged.connect(self._on_capture_date_changed)
        self.place_edit.editingFinished.connect(self._on_place_edited)
        self.place_edit.typing_canceled.connect(self._set_place_text_quiet)
        self.place_map_btn.clicked.connect(self._open_location_picker)
        self.place_clear_btn.clicked.connect(self._on_place_clear)
        self.timezone_combo.selection_changed.connect(self._on_timezone_changed)

        self.format_combo.currentTextChanged.connect(self._on_format_changed)
        self.format_other_edit.textChanged.connect(self._mark_dirty)
        self.process_combo.selection_changed.connect(self._on_process_selected)
        self.scan_setup_combo.selection_changed.connect(self._on_scan_setup_selected)
        self.developer_edit.textChanged.connect(self._on_process_edited)
        self.dilution_edit.textChanged.connect(self._on_process_edited)
        self.push_pull_combo.currentIndexChanged.connect(self._on_process_edited)
        self.dev_time_edit.textChanged.connect(self._on_dev_time_changed)
        self.dev_temp_edit.textChanged.connect(self._on_dev_temp_changed)
        self.scanning_edit.textChanged.connect(self._on_scanning_edited)
        self.capture_roll_edit.textChanged.connect(self._mark_dirty)
        self.capture_frame_edit.textChanged.connect(self._mark_dirty)
        self.exposure_edit.textChanged.connect(self._mark_dirty)

        self.controller.session.file_selected.connect(self._on_file_selected)

    def _open_preview_guide(self) -> None:
        SectionHelpDialog("metadata_preview", tr("Metadata Preview"), self, repo=self.controller.session.repo).exec()

    def _open_description_fields(self) -> None:
        dlg = DescriptionFieldsDialog(self._description_fields, self, repo=self.controller.session.repo)
        if dlg.exec() != dlg.DialogCode.Accepted:
            return
        self._description_fields = dlg.selected_fields()
        self.update_config_section(
            "metadata",
            persist=True,
            render=False,
            readback_metrics=False,
            description_fields=self._description_fields,
        )
        # Sticky is updated only here, not on every metadata save, so the last Description confirm
        # wins for unset frames on the roll.
        self.controller.session.repo.save_global_setting(
            "last_description_fields",
            list(self._description_fields),
        )
        self._schedule_preview()

    def _refresh_gear_combos(self, *, force: bool = False) -> None:
        conf = self.state.config.metadata
        self._gear_library = GearProfiles.load_library()
        library = self._gear_library

        # Rebuilding five combo models per file switch is the panel's main sync cost, so a combo
        # is only reloaded when the library or its selection changed.
        seen = self.__dict__.setdefault("_gear_combo_keys", {})

        def should_refresh(combo: SearchableGearCombo) -> bool:
            if not force and combo.is_editing():
                return False
            key = (id(library), self._gear_selected_id(combo, conf))
            if not force and seen.get(id(combo)) == key:
                return False
            seen[id(combo)] = key
            return True

        combos = (
            (self.camera_combo, library.cameras, conf.camera_id or ""),
            (self.lens_combo, library.lenses, conf.lens_id or ""),
            (self.film_stock_combo, library.film_stocks, conf.film_stock_id or ""),
            (self.process_combo, library.processes, conf.process_id or ""),
            (self.scan_setup_combo, library.scan_setups, conf.scanning_id or ""),
        )
        for combo, items, selected_id in combos:
            if should_refresh(combo):
                self._set_own_gear_items(combo, items, selected_id)

    def _set_own_gear_items(self, combo: SearchableGearCombo, items, selected_id: str) -> None:
        """Personal gear only, plus the currently selected item even if it is a bundled
        catalog pick made before this filter existed. Other… is the escape hatch back to
        the full catalog, so the default search never returns gear the user doesn't own."""
        entries, search_text = own_gear_entries(items, selected_id)
        combo.set_labeled_items(
            entries,
            selected_id,
            search_fn=lambda label, item_id: search_text.get(item_id, label.casefold()),
        )

    def _gear_selected_id(self, combo: SearchableGearCombo, conf) -> str:
        return {
            id(self.camera_combo): conf.camera_id,
            id(self.lens_combo): conf.lens_id,
            id(self.film_stock_combo): conf.film_stock_id,
            id(self.process_combo): conf.process_id,
            id(self.scan_setup_combo): conf.scanning_id,
        }.get(id(combo)) or ""

    def _on_process_selected(self, *_args) -> None:
        self._resolve_other_pick(self.process_combo)
        self._dirty = False
        self._apply_metadata_config(metadata_from_process(self.state.config.metadata, self._gear_library, self.process_combo.selected_id()))

    def _on_scan_setup_selected(self, *_args) -> None:
        self._resolve_other_pick(self.scan_setup_combo)
        self._dirty = False
        self._apply_metadata_config(
            metadata_from_scan_setup(self.state.config.metadata, self._gear_library, self.scan_setup_combo.selected_id())
        )

    def _resolve_other_pick(self, combo: SearchableGearCombo) -> None:
        """Other… resolves to a real personal item before the caller applies the
        selection: picking a catalog model clones it into the user's own gear, Add
        Custom starts a blank one, cancelling reverts to what was selected before."""
        if combo.selected_id() != OTHER_ID:
            return
        previous = self._gear_selected_id(combo, self.state.config.metadata)
        category = self._gear_combo_category[id(combo)]
        library = self._gear_library
        picked = resolve_other_gear_pick(self, category, library, repo=self.controller.session.repo)
        if picked is None:
            combo.set_selected_id(previous)
            return
        new_item, blank = picked
        setattr(library, category, [*getattr(library, category), new_item])
        GearProfiles.save_library(library)
        self.gear_library_saved.emit()
        self._refresh_gear_combos(force=True)
        combo.set_selected_id(new_item.id)
        if blank:
            QTimer.singleShot(0, lambda: self._edit_gear_item(category, new_item.id))

    def _on_dev_time_changed(self, text: str) -> None:
        self._flag_invalid(self.dev_time_edit, bool(text.strip()) and parse_dev_time(text) is None)
        self._on_process_edited()

    def _on_dev_temp_changed(self, text: str) -> None:
        self._flag_invalid(self.dev_temp_edit, bool(text.strip()) and parse_temperature(text) is None)
        self._on_process_edited()

    def _flag_invalid(self, edit: QLineEdit, invalid: bool) -> None:
        edit.setStyleSheet(f"border: 1px solid {THEME.error};" if invalid else "")

    def _dev_time_value(self) -> Optional[int]:
        """Unreadable text keeps what is stored; blank clears. Same rule as Capture Date."""
        text = self.dev_time_edit.text().strip()
        if not text:
            return None
        parsed = parse_dev_time(text)
        return self.state.config.metadata.process_time_seconds if parsed is None else parsed

    def _dev_temp_value(self) -> Optional[float]:
        text = self.dev_temp_edit.text().strip()
        if not text:
            return None
        parsed = parse_temperature(text)
        return self.state.config.metadata.process_temperature_c if parsed is None else parsed

    def _on_process_edited(self, *_args) -> None:
        """Typing over a saved value unlinks it, so the picker never names a value that is gone."""
        self._clear_combo(self.process_combo)
        self._mark_dirty()

    def _on_scanning_edited(self, *_args) -> None:
        self._clear_combo(self.scan_setup_combo)
        self._mark_dirty()

    def _clear_combo(self, combo: SearchableGearCombo) -> None:
        combo.blockSignals(True)
        combo.set_selected_id("")
        combo.blockSignals(False)

    def _on_gear_infer_from_folder(self) -> None:
        """Matches the active roll's folder name (or the current frame's own folder,
        with no roll active) against your gear -- fills whichever of camera, film
        stock, film ISO and capture date is not already set, same match Roll
        Settings offers on import."""
        folder_name = folder_name_for_active_context(self.state, self.controller.session.repo)
        if not folder_name:
            self.controller.set_status(tr("No folder to infer gear from"), 2000, kind="warning")
            return
        detected = match_gear_for_folder(folder_name, self._gear_library)
        meta = self.state.config.metadata
        kwargs = {}
        if not meta.camera_id and detected.camera_id:
            kwargs["camera_id"] = detected.camera_id
        if not meta.film_stock_id and detected.film_stock_id:
            kwargs["film_stock_id"] = detected.film_stock_id
        updated = metadata_from_gear(meta, self._gear_library, **kwargs) if kwargs else meta
        if not updated.film_iso and detected.iso:
            updated = replace(updated, film_iso=detected.iso)
        if not updated.capture_date and detected.capture_date:
            updated = replace(updated, capture_date=detected.capture_date)
        if updated == meta:
            self.controller.set_status(
                tr("Nothing in “{folder_name}” matches your gear, ISO or date", folder_name=folder_name), 2000, kind="warning"
            )
            return
        self._apply_metadata_config(updated)

    def clear_card(self, action_id: str) -> None:
        """Empties what one card's picks fill (the metadata_clear_* shortcuts)."""
        if self.state.config.metadata.protect_original_metadata:
            return
        defaults = MetadataConfig()
        self._dirty = False
        self._apply_metadata_config(replace(self.state.config.metadata, **{f: getattr(defaults, f) for f in _CLEARED_FIELDS[action_id]}))

    def _open_sequence_dialog(self) -> None:
        result = open_sequential_frame_dialog(self, self.controller.session)
        if result is None:
            return
        self.controller.session.assign_sequential_frame_numbers(*result)
        self._dirty = False
        self.sync_ui()

    def _open_capture_times_dialog(self) -> None:
        self._persist_all_metadata_settings()
        if open_assign_capture_times_dialog(self, self.controller.session):
            self._dirty = False
            self.sync_ui()

    def _on_gear_changed(self, *_args) -> None:
        sender = self.sender()
        if sender is self.camera_combo:
            combo, field = self.camera_combo, "camera_id"
        elif sender is self.lens_combo:
            combo, field = self.lens_combo, "lens_id"
        elif sender is self.film_stock_combo:
            combo, field = self.film_stock_combo, "film_stock_id"
        else:
            return
        self._resolve_other_pick(combo)
        kwargs: dict = {field: combo.selected_id()}

        new_meta = metadata_from_gear(
            self.state.config.metadata,
            self._gear_library,
            **kwargs,
        )
        self._apply_metadata_config(new_meta, refresh_combos=False)

    def _apply_metadata_config(self, new_meta, *, refresh_combos: bool = True) -> None:
        before = self.state.config
        self.update_config_section(
            "metadata",
            persist=True,
            render=False,
            readback_metrics=False,
            **asdict(new_meta),
        )
        self.controller.sync_metadata_card_locks(before)
        if refresh_combos:
            self._refresh_gear_combos(force=True)
        self.sync_ui()
        self._schedule_preview()

    def apply_shortcut_tooltips(self) -> None:
        """Re-read the binding: tooltips are built before saved overrides load, and again
        whenever the shortcut editor writes a new one."""
        for btn, key in zip(self.tabs.buttons, self.tabs.keys):
            tab_action = {"presets": "tab_gear_presets", "gear": "tab_gear_items"}.get(key, "")
            btn.setToolTip(tooltip_with_shortcut(btn.text(), tab_action) if tab_action else btn.text())
        self.frame_sequence_btn.setToolTip(tooltip_with_shortcut(_SEQUENCE_TOOLTIP, "assign_sequential_frame"))
        self.capture_times_btn.setToolTip(tooltip_with_shortcut(_CAPTURE_TIMES_TOOLTIP, "assign_capture_times"))

    def _apply_preset(self, name: str) -> None:
        data = MetadataPresets.load_preset(name) if name else None
        if not data:
            return
        # The form may hold edits the debounce has not written yet; the preset wins over them.
        self._dirty = False
        rows = rows_for_keys(data, "metadata")
        merged = apply_selected_fields(preset_config(data), self.state.config, rows)
        self._apply_metadata_config(merged.metadata)

    def _on_library_changed(self) -> None:
        self._gear_library = GearProfiles.load_library()
        self._refresh_gear_combos()
        self._schedule_preview()

    def _mark_dirty(self) -> None:
        self._dirty = True
        self.update_timer.start()
        self._schedule_preview()

    def _schedule_preview(self) -> None:
        self.preview_timer.start()

    def _on_capture_date_changed(self, text: str) -> None:
        valid = not text.strip() or parse_capture_date(text) is not None
        self.capture_date_edit.setStyleSheet("" if valid else f"border: 1px solid {THEME.error};")
        self._mark_dirty()

    def _source_exif(self) -> Optional[dict]:
        current_hash = self.state.current_file_hash
        if current_hash and current_hash in self.state.source_exif:
            return self.state.source_exif[current_hash]
        return None

    def _place_text(self) -> str:
        conf = self.state.config.metadata
        return place_summary(
            conf.location_city,
            conf.location_state,
            conf.location_country,
            conf.gps_latitude,
            conf.gps_longitude,
        )

    def _apply_location(self, lat, lon, city: str, state: str, country: str) -> None:
        before = self.state.config
        self.update_config_section(
            "metadata",
            persist=True,
            render=False,
            readback_metrics=False,
            gps_latitude=lat,
            gps_longitude=lon,
            location_city=city,
            location_state=state,
            location_country=country,
        )
        self.controller.sync_metadata_card_locks(before)
        self._sync_scope_buttons()
        self._set_place_text_quiet()
        self._refresh_zone_hint()
        self._schedule_preview()

    def _on_timezone_changed(self, zone: str) -> None:
        before = self.state.config
        self.update_config_section("metadata", persist=True, render=False, readback_metrics=False, capture_timezone=zone)
        self.controller.sync_metadata_card_locks(before)
        self._sync_scope_buttons()
        self._refresh_zone_hint()
        self._schedule_preview()

    def _refresh_zone_hint(self) -> None:
        """The empty Time zone field shows the zone that the place gives."""
        conf = self.state.config.metadata
        zone = capture_zone("", conf.gps_latitude, conf.gps_longitude)
        if not zone:
            hint = tr("Pick a place, or type a time zone")
        else:
            captured = parse_capture_date(conf.capture_date)
            offset = captured.in_zone(zone).tz_offset if captured is not None else ""
            hint = (
                tr("From the place: {zone}, UTC{offset}", zone=zone, offset=offset) if offset else tr("From the place: {zone}", zone=zone)
            )
        self.timezone_combo.line_edit().setPlaceholderText(hint)

    def _set_place_text_quiet(self) -> None:
        self.place_edit.blockSignals(True)
        try:
            self.place_edit.setText(self._place_text())
        finally:
            self.place_edit.blockSignals(False)

    def _on_place_edited(self) -> None:
        """Typed text is only ever coordinates; place names come from the picker."""
        text = self.place_edit.text().strip()
        if not text:
            self._on_place_clear()
            return
        coords = parse_coords(text)
        if coords is None:
            self._set_place_text_quiet()
            return
        conf = self.state.config.metadata
        self._apply_location(coords[0], coords[1], conf.location_city, conf.location_state, conf.location_country)

    def _on_place_clear(self) -> None:
        self._apply_location(None, None, "", "", "")

    def _open_location_picker(self) -> None:
        conf = self.state.config.metadata
        center = None
        if conf.gps_latitude is None or conf.gps_longitude is None:
            scan = extract_scan_from_exif(self._source_exif())
            if scan.gps_latitude is not None and scan.gps_longitude is not None:
                center = (scan.gps_latitude, scan.gps_longitude)
        dlg = LocationPickerDialog(
            conf.gps_latitude,
            conf.gps_longitude,
            conf.location_city,
            conf.location_state,
            conf.location_country,
            center=center,
            parent=self,
            repo=self.controller.session.repo,
        )
        if dlg.exec() != dlg.DialogCode.Accepted:
            return
        self._apply_location(*dlg.location())

    def _on_format_changed(self, text: str) -> None:
        self.format_other_edit.setVisible(self.format_combo.currentData() == "Other")
        self._mark_dirty()

    def _persist_all_metadata_settings(self) -> None:
        if not self._dirty:
            return
        self._dirty = False

        fmt = format_value(self.format_combo.currentData())
        pp_idx = self.push_pull_combo.currentIndex()

        frame_text = self.capture_frame_edit.text().strip()
        capture_frame = None
        if frame_text:
            try:
                capture_frame = int(frame_text)
            except ValueError:
                capture_frame = self.state.config.metadata.capture_frame

        date_text = self.capture_date_edit.text().strip()
        parsed_date = parse_capture_date(date_text)
        capture_date = parsed_date.xmp_text() if parsed_date else ("" if not date_text else self.state.config.metadata.capture_date)

        before = self.state.config
        self.update_config_section(
            "metadata",
            persist=True,
            render=False,
            readback_metrics=False,
            capture_date=capture_date,
            camera_id=self.camera_combo.selected_id(),
            lens_id=self.lens_combo.selected_id(),
            film_stock_id=self.film_stock_combo.selected_id(),
            format=fmt,
            format_other=self.format_other_edit.text().strip() if fmt == "Other" else "",
            process_id=self.process_combo.selected_id(),
            developer=self.developer_edit.text().strip(),
            process_dilution=self.dilution_edit.text().strip(),
            push_pull=PUSH_PULL_VALUES[pp_idx] if 0 <= pp_idx < len(PUSH_PULL_VALUES) else 0,
            process_time_seconds=self._dev_time_value(),
            process_temperature_c=self._dev_temp_value(),
            scanning_id=self.scan_setup_combo.selected_id(),
            scanning=self.scanning_edit.text().strip(),
            capture_roll=self.capture_roll_edit.text().strip(),
            capture_frame=capture_frame,
            exposure_override=self.exposure_edit.text().strip(),
        )
        self.controller.sync_metadata_card_locks(before)
        self._sync_scope_buttons()

    def sync_ui(self) -> None:
        # Before the dirty guard: a card's scope can change while an edit is uncommitted.
        self._sync_scope_buttons()
        if self._dirty:
            return

        conf = self.state.config.metadata

        self.block_signals(True)
        try:
            self._set_metadata_controls_enabled(not conf.protect_original_metadata)
            self._refresh_gear_combos()

            self.format_combo.setCurrentIndex(max(0, self.format_combo.findData(format_label(conf.format))))
            self.format_other_edit.setText(conf.format_other)
            self.format_other_edit.setVisible(conf.format == "Other")
            self.capture_date_edit.setText(conf.capture_date)
            self.capture_date_edit.setStyleSheet("")
            self.place_edit.setText(self._place_text())
            self.timezone_combo.set_selected_id(_zone_or_empty(conf.capture_timezone))
            self._refresh_zone_hint()
            self.developer_edit.setText(conf.developer)
            self.dilution_edit.setText(conf.process_dilution)
            idx = PUSH_PULL_VALUES.index(conf.push_pull) if conf.push_pull in PUSH_PULL_VALUES else 3
            self.push_pull_combo.setCurrentIndex(idx)
            self.dev_time_edit.setText(format_dev_time(conf.process_time_seconds))
            self.dev_temp_edit.setText(_temperature_text(conf.process_temperature_c))
            self._flag_invalid(self.dev_time_edit, False)
            self._flag_invalid(self.dev_temp_edit, False)
            self.scanning_edit.setText(conf.scanning)
            self.capture_roll_edit.setText(conf.capture_roll)
            self.capture_frame_edit.setText("" if conf.capture_frame is None else str(conf.capture_frame))
            self._description_fields = conf.description_fields or DEFAULT_DESCRIPTION_FIELDS

            self.exposure_edit.setText(conf.exposure_override)
        finally:
            self.block_signals(False)

        self._schedule_preview()

    def _on_file_selected(self, _path: str) -> None:
        self._dirty = False
        self.sync_ui()

    def _preview_metadata_config(self):
        """MetadataConfig from the live form so preview tracks edits before debounce persist."""
        conf = self.state.config.metadata
        fmt = format_value(self.format_combo.currentData())
        pp_idx = self.push_pull_combo.currentIndex()
        parsed_date = parse_capture_date(self.capture_date_edit.text())

        return replace(
            conf,
            capture_date=parsed_date.xmp_text() if parsed_date else "",
            camera_id=self.camera_combo.selected_id(),
            lens_id=self.lens_combo.selected_id(),
            film_stock_id=self.film_stock_combo.selected_id(),
            format=fmt,
            format_other=self.format_other_edit.text().strip() if fmt == "Other" else "",
            process_id=self.process_combo.selected_id(),
            developer=self.developer_edit.text().strip(),
            process_dilution=self.dilution_edit.text().strip(),
            push_pull=PUSH_PULL_VALUES[pp_idx] if 0 <= pp_idx < len(PUSH_PULL_VALUES) else 0,
            process_time_seconds=self._dev_time_value(),
            process_temperature_c=self._dev_temp_value(),
            scanning_id=self.scan_setup_combo.selected_id(),
            scanning=self.scanning_edit.text().strip(),
            exposure_override=self.exposure_edit.text().strip(),
            description_fields=self._description_fields,
        )

    def _update_preview(self) -> None:
        if self.state.config.metadata.protect_original_metadata:
            self.caption.show_protected()
            return
        self.caption.show_payload(build_metadata_payload(self._preview_metadata_config(), self._gear_library, self._source_exif()))

    def attach_gear_panel(self, panel) -> None:
        """My Gear and Presets as the last two tabs, and their library and preset signals."""
        self._gear_panel = panel
        for key, section_key in (("presets", "presets"), ("gear", "items")):
            self._gear_pages[key].insertWidget(0, panel.sections[section_key])
        panel.library_changed.connect(self._on_library_changed)
        panel.presets.apply_requested.connect(self._apply_preset)
        panel.edit_requested.connect(self._edit_gear_item)
        self.gear_library_saved.connect(panel.reload_library)
        panel.presets.set_apply_allowed(not self.state.config.metadata.protect_original_metadata)

    def _edit_gear_item(self, category: str, item_id: str) -> None:
        if self._gear_panel is None:
            return
        self.tabs.show_tab("gear")
        self._gear_panel.items.edit_item(category, item_id)

    def block_signals(self, blocked: bool) -> None:
        gear = tuple(self._gear_panel.sections.values()) if self._gear_panel is not None else ()
        for w in self.findChildren(QWidget):
            if not any(w is section or section.isAncestorOf(w) for section in gear):
                w.blockSignals(blocked)


def _zone_or_empty(name: str) -> str:
    return name if is_zone(name) else ""


def _temperature_text(celsius: Optional[float]) -> str:
    return f"{format_temperature(celsius)} °C" if celsius is not None else ""
