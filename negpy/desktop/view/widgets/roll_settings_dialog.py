"""Batch metadata tagging: edit gear, capture and process fields once, then apply
them to the current frame, a selection, or the whole roll."""

from negpy.kernel.system.i18n import tr

from dataclasses import replace

from PyQt6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from negpy.desktop.settings_catalog import CATALOG, SettingRow
from negpy.desktop.view.styles.templates import (
    field_label,
    hint_label,
    labeled_action,
    pin_dialog_default,
    tool_toggle,
    wrap_tooltip,
)
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.segmented_choice import SegmentedChoice
from negpy.desktop.view.widgets.dialog_geometry import remember_dialog_geometry
from negpy.desktop.view.widgets.granular_settings_dialog import build_scope_row
from negpy.desktop.view.widgets.metadata_fields import MetadataFields
from negpy.desktop.view.widgets.searchable_gear_combo import SearchableGearCombo
from negpy.domain.models import WorkspaceConfig
from negpy.features.metadata.gear_logic import metadata_from_gear
from negpy.features.metadata.gear_models import GearLibrary
from negpy.features.metadata.models import MetadataConfig
from negpy.services.assets.presets import MetadataPresets

_METADATA_ROWS: dict[str, SettingRow] = {row.label: row for title, rows in CATALOG if title == "Metadata" for row in rows}
_SIMPLE_GROUPS = ("Exposure", "Protect Original Metadata", "Description Fields")


def _fmt(value) -> str:
    if isinstance(value, bool):
        return tr("On") if value else tr("Off")
    if isinstance(value, (tuple, list)):
        return ", ".join(str(v) for v in value) if value else "—"
    return str(value) if value else "—"


def _side_by_side(*fields: tuple[str, QWidget, int]) -> QHBoxLayout:
    """(label, field, stretch) columns, each label over its field."""
    row = QHBoxLayout()
    row.setSpacing(THEME.space_sm)
    for label, widget, stretch in fields:
        column = QVBoxLayout()
        column.setSpacing(THEME.space_md)
        column.addWidget(field_label(label))
        column.addWidget(widget)
        row.addLayout(column, stretch)
    return row


class RollSettingsDialog(MetadataFields, QDialog):
    """Groups mirror the Metadata section of settings_catalog.CATALOG, so the rows this
    hands to apply_preset_fields are the catalog's own -- no separate grouping rule to
    keep in sync. Editable groups hold real field widgets, kept in a scratch MetadataConfig
    updated the same way the Metadata panel updates its own (metadata_from_gear and friends);
    the rest carry the active frame's own value, turned on or off like Apply Settings."""

    def __init__(
        self,
        parent,
        source_config: WorkspaceConfig,
        gear_library: GearLibrary,
        *,
        sel_count: int,
        roll_count: int,
        repo=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("Roll Settings"))
        self.resize(440, 640)
        self._library = gear_library
        self._repo = repo
        self._meta = source_config.metadata
        self._checks: dict[str, QPushButton] = {}
        self._simple_labels: dict[str, QLabel] = {}
        self._scope_choice: SegmentedChoice

        root = QVBoxLayout(self)
        root.setContentsMargins(THEME.space_2xl, THEME.space_2xl, THEME.space_2xl, THEME.space_2xl)
        root.setSpacing(THEME.space_xl)

        root.addWidget(
            hint_label(tr("Set values once, then apply the groups that are on to the current frame, a selection or the whole roll."))
        )
        root.addLayout(self._build_preset_row())

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        body = QWidget()
        col = QVBoxLayout(body)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(THEME.space_lg)
        col.addWidget(self._build_gear_group())
        col.addWidget(self._build_capture_date_group())
        col.addWidget(self._build_place_group())
        col.addWidget(self._build_process_group())
        col.addWidget(self._build_scanning_group())
        col.addWidget(self._build_roll_group())
        for label in _SIMPLE_GROUPS:
            col.addWidget(self._build_simple_group(label))
        col.addStretch()
        scroll.setWidget(body)
        root.addWidget(scroll, 1)

        scope_row, self._scope_choice = build_scope_row(sel_count, roll_count, show_current=True)
        # A roll-wide tag is the common case; current-frame-only is the exception a
        # user reaches for by hand, not the other way around.
        if roll_count > 0:
            self._scope_choice.setCurrentIndex(self._scope_choice.findData("roll"))
        root.addLayout(scope_row)
        root.addLayout(self._build_footer())
        pin_dialog_default(self.apply_btn, scope=self)
        remember_dialog_geometry(self, self._repo, "roll_settings")

    # ── group scaffolding ───────────────────────────────────────────────

    def _group(self, label: str, content: QWidget) -> QWidget:
        row = _METADATA_ROWS[label]
        default = MetadataConfig()
        edited = any(getattr(self._meta, f) != getattr(default, f) for f in row.fields)
        box = tool_toggle("", tr(label), tr("Apply the {value} values below", value=tr(label)), align_left=True)
        box.setChecked(edited)
        self._checks[label] = box
        wrapper = QWidget()
        col = QVBoxLayout(wrapper)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(THEME.space_sm)
        col.addWidget(box)
        inset = QWidget()
        inset_layout = QVBoxLayout(inset)
        inset_layout.setContentsMargins(THEME.space_xl, 0, 0, 0)
        inset_layout.addWidget(content)
        col.addWidget(inset)
        return wrapper

    def _touch(self, group: str) -> None:
        self._checks[group].setChecked(True)

    def _build_simple_group(self, label: str) -> QWidget:
        row = _METADATA_ROWS[label]
        value = _fmt(getattr(self._meta, row.fields[0]) if len(row.fields) == 1 else tuple(getattr(self._meta, f) for f in row.fields))
        lbl = hint_label(value)
        self._simple_labels[label] = lbl
        return self._group(label, lbl)

    # ── editable groups ─────────────────────────────────────────────────

    def _build_gear_group(self) -> QWidget:
        body = QWidget()
        col = QVBoxLayout(body)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(THEME.space_md)

        self._make_gear_fields()
        # The stock carries the film's format, so Format lives in the Gear row, matching
        # GEAR_FIELDS (settings_catalog applies it as a unit with camera/lens/film stock).
        for label, widget in (
            (tr("Camera"), self.camera_combo),
            (tr("Lens"), self.lens_combo),
            (tr("Film stock"), self.film_stock_combo),
            (tr("Film format"), self.format_combo),
        ):
            col.addWidget(field_label(label))
            col.addWidget(widget)
        col.addWidget(self.format_other_edit)

        return self._group("Film and Gear", body)

    def apply_detected_gear(self, **gear_ids: str) -> None:
        """Pre-fill Gear from a folder-name match, turned on like any other edit: Cancel
        discards it, Apply writes it, same as filling the fields by hand."""
        gear_ids = {k: v for k, v in gear_ids.items() if v}
        if not gear_ids:
            return
        self._meta = metadata_from_gear(self._meta, self._library, **gear_ids)
        self._checks["Film and Gear"].setChecked(True)
        self._reload_widgets()

    def _build_capture_date_group(self) -> QWidget:
        self._make_capture_fields()
        return self._group("Capture Date", self.capture_date_edit)

    def _build_place_group(self) -> QWidget:
        body = QWidget()
        row = QHBoxLayout(body)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(THEME.space_sm)
        row.addWidget(self.place_edit, 1)
        row.addWidget(self.map_btn)
        return self._group("Place", body)

    def _build_process_group(self) -> QWidget:
        body = QWidget()
        col = QVBoxLayout(body)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(THEME.space_md)

        self._make_process_fields()
        col.addWidget(field_label(tr("Saved process")))
        col.addWidget(self.process_combo)
        col.addLayout(_side_by_side((tr("Developer"), self.developer_edit, 2), (tr("Dilution"), self.dilution_edit, 1)))
        col.addWidget(field_label(tr("Push / Pull")))
        col.addWidget(self.push_pull_combo)
        col.addLayout(_side_by_side((tr("Time"), self.dev_time_edit, 1), (tr("Temperature (°C)"), self.dev_temp_edit, 1)))
        return self._group("Development", body)

    def _build_scanning_group(self) -> QWidget:
        body = QWidget()
        col = QVBoxLayout(body)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(THEME.space_md)
        self._make_scanning_fields()
        col.addWidget(field_label(tr("Saved setup")))
        col.addWidget(self.scan_setup_combo)
        col.addWidget(field_label(tr("Scanning")))
        col.addWidget(self.scanning_edit)
        return self._group("Scanning", body)

    def _build_roll_group(self) -> QWidget:
        self.capture_roll_edit = QLineEdit()
        self.capture_roll_edit.setPlaceholderText(tr("e.g. Roll001"))
        self.capture_roll_edit.setText(self._meta.capture_roll)
        self.capture_roll_edit.setToolTip(wrap_tooltip(tr("The roll name that export file name templates use as {{ roll }}.")))
        self.capture_roll_edit.textEdited.connect(lambda _t: self._checks["Roll"].setChecked(True))
        return self._group("Roll", self.capture_roll_edit)

    # ── preset shortcut ─────────────────────────────────────────────────

    def _build_preset_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(THEME.space_sm)
        self.preset_combo = SearchableGearCombo(placeholder=tr("Load from a metadata preset…"))
        self.preset_combo.setToolTip(wrap_tooltip(tr("Click and type to search the saved sets of metadata values.")))
        self.preset_combo.set_labeled_items([(n, n) for n in sorted(MetadataPresets.list_presets())], "")
        row.addWidget(self.preset_combo, 1)
        load_btn = labeled_action(
            "ph.download-simple", tr("Load"), tr("Fill these fields from the preset, and turn on the groups it stores")
        )
        load_btn.clicked.connect(self._on_load_preset)
        row.addWidget(load_btn)
        return row

    def _on_load_preset(self) -> None:
        rows = self._load_metadata_preset(self.preset_combo.selected_id())
        for row in rows:
            if row.label in self._checks:
                self._checks[row.label].setChecked(True)
        if rows:
            self._reload_widgets()

    def _reload_widgets(self) -> None:
        m = self._meta
        self._show_metadata()
        self.capture_roll_edit.setText(m.capture_roll)
        for label, lbl in self._simple_labels.items():
            row = _METADATA_ROWS[label]
            value = getattr(m, row.fields[0]) if len(row.fields) == 1 else tuple(getattr(m, f) for f in row.fields)
            lbl.setText(_fmt(value))

    # ── footer / result ─────────────────────────────────────────────────

    def _build_footer(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.addStretch()
        cancel_btn = QPushButton(tr("Cancel"))
        cancel_btn.clicked.connect(self.reject)
        self.apply_btn = QPushButton(tr("Apply"))
        self.apply_btn.clicked.connect(self.accept)
        row.addWidget(cancel_btn)
        row.addWidget(self.apply_btn)
        return row

    def selected_rows(self) -> list[SettingRow]:
        return [_METADATA_ROWS[label] for label, box in self._checks.items() if box.isChecked()]

    def selected_config(self) -> WorkspaceConfig:
        """A config carrying the fields' metadata, for apply_preset_fields."""
        meta = replace(self._metadata_from_fields(), capture_roll=self.capture_roll_edit.text().strip())
        return replace(WorkspaceConfig(), metadata=meta)

    def scope(self) -> str:
        return self._scope_choice.currentData()
