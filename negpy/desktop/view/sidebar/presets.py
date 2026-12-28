from negpy.kernel.system.i18n import tr
from PyQt6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QSizePolicy,
)
from negpy.desktop.settings_catalog import (
    CATALOG,
    WHITE_BALANCE_ROW_ID,
    preset_config,
    preset_summary,
    catalog_sections,
    selected_flat_dict,
)
from negpy.desktop.view.confirm import confirm_delete_named
from negpy.desktop.view.sidebar.base import BaseSidebar
from negpy.desktop.view.styles.templates import hint_label, wrap_tooltip
from negpy.desktop.view.widgets.granular_settings_dialog import GranularSettingsDialog
from negpy.desktop.view.widgets.wheel_glide import WheelGlide
from negpy.domain.models import WorkspaceConfig
from negpy.services.assets.presets import Presets, is_valid_preset_name

# Raw Decode belongs to the rig: a preset applied on top would change the decode of every frame.
_PRESET_EXCLUDED_SECTIONS = frozenset({"Straighten", "Raw Decode"})
# The Crop and Optics cards hold the roll's format and the scanning rig; the crop rectangle is one frame's.
_PRESET_ROW_IDS = frozenset(r.id for _title, rows in CATALOG for r in rows) - {"geometry.crop_rect", WHITE_BALANCE_ROW_ID}

# "Replace edits" resets only the look sections. Per-frame geometry, the rig's decode, frame
# metadata and export prefs stay; a reset decode mode would force a re-decode.
_REPLACE_KEPT_SECTIONS = frozenset({"Crop", "Straighten", "Optics", "Raw Decode", "Metadata", "Export"})
_LOOK_ROWS = tuple(r for title, rows in CATALOG if title not in _REPLACE_KEPT_SECTIONS for r in rows if r.id != WHITE_BALANCE_ROW_ID)
# The rows an Apply dialog can offer; Description carries on its own key, never from a preset.
_PRESET_OFFERED_IDS = (
    frozenset(
        r.id for title, rows in CATALOG if title not in _PRESET_EXCLUDED_SECTIONS for r in rows if "description_fields" not in r.fields
    )
    & _PRESET_ROW_IDS
)


def _unique(rows) -> list:
    return list({r.id: r for r in rows}.values())


class PresetsSidebar(BaseSidebar):
    """
    Panel for saving and applying editing presets.
    """

    def _init_ui(self) -> None:
        self.preset_list = QListWidget()
        self.preset_list.setObjectName("preset_list")
        # As high as its rows, up to the maximum.
        self.preset_list.setSizeAdjustPolicy(QListWidget.SizeAdjustPolicy.AdjustToContents)
        self.preset_list.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.preset_list.setMaximumHeight(180)
        WheelGlide(self.preset_list)
        self.layout.addWidget(self.preset_list)
        self.empty_hint = hint_label(tr("No presets yet. Click Save… to keep the current settings under a name."))
        self.layout.addWidget(self.empty_hint)

        row = QHBoxLayout()
        self.apply_btn = self._labeled_action(
            "ph.check", tr("Apply…"), tr("Apply the selected preset to the current image (or double-click a preset)")
        )
        self.save_btn = self._labeled_action(
            "ph.floppy-disk", tr("Save…"), tr("Pick which of the current settings to store as a new preset")
        )

        self.edit_btn = self._icon_action("ph.pencil-simple", tr("Edit the selected preset: rename it or change which settings it stores"))
        self.delete_btn = self._icon_action("ph.trash", tr("Delete the selected preset"))

        row.addWidget(self.apply_btn, stretch=1)
        row.addWidget(self.save_btn, stretch=1)
        row.addWidget(self.edit_btn)
        row.addWidget(self.delete_btn)
        self.layout.addLayout(row)

        self.layout.addStretch()
        self._refresh_presets(force=True)

    def _connect_signals(self) -> None:
        self.preset_list.itemDoubleClicked.connect(self._apply_preset)
        self.preset_list.currentItemChanged.connect(self._sync_buttons)
        self.apply_btn.clicked.connect(self._apply_preset)
        self.save_btn.clicked.connect(self._on_save_clicked)
        self.edit_btn.clicked.connect(self._on_edit_clicked)
        self.delete_btn.clicked.connect(self._on_delete_clicked)

    def _sync_buttons(self, *_) -> None:
        for btn in (self.apply_btn, self.edit_btn, self.delete_btn):
            btn.setEnabled(bool(self._current_name()))

    def _current_name(self) -> str:
        item = self.preset_list.currentItem()
        return item.text() if item is not None else ""

    def _apply_preset(self) -> None:
        name = self._current_name()
        if not name:
            return
        if not self.state.current_file_hash:
            self._apply_preset_to_carried(name)
            return
        preset_cfg = self._preset_config(name)
        if preset_cfg is None:
            return

        visible = self.controller.session.asset_model.visible_actual_indices()
        sel_count = len([i for i in set(self.state.selected_indices) if i in visible])
        dlg = GranularSettingsDialog(
            self,
            preset_cfg,
            name,
            show_scope=True,
            show_current=True,
            show_apply_mode=True,
            sel_count=sel_count,
            roll_count=len(visible),
            exclude_sections=_PRESET_EXCLUDED_SECTIONS,
            repo=self.controller.session.repo,
        )
        dlg.limit_to_rows(_PRESET_ROW_IDS)
        dlg.setWindowTitle(tr("Apply Preset"))
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        rows = dlg.selected()
        if dlg.apply_mode() == "replace":
            rows = _unique(list(_LOOK_ROWS) + rows)
        if self.controller.session.apply_preset_fields(preset_cfg, rows, dlg.scope()):
            self.controller.request_render()

    def _apply_preset_to_carried(self, name: str) -> None:
        """With no frame open, a preset sets the carried settings: only rows that carry reach the next file."""
        data = Presets.load_preset(name)
        if not data:
            return
        session = self.controller.session
        if not session.state.sticky_settings_enabled:
            QMessageBox.information(
                self,
                tr("Presets"),
                tr(
                    "Carry Settings Between Frames is off, so Apply needs an open frame. Turn it on in Preferences to apply a preset to the next file."
                ),
            )
            return
        carried = {r.id for r in session.carried_rows()} & _PRESET_ROW_IDS
        dlg = GranularSettingsDialog(
            self,
            preset_config(data),
            name,
            show_apply_mode=True,
            exclude_sections=_PRESET_EXCLUDED_SECTIONS,
            repo=session.repo,
        )
        dlg.limit_to_rows(carried)
        dlg.setWindowTitle(tr("Apply Preset"))
        shown = {row.id for _title, rows in catalog_sections(preset_config(data)) for row, _value, edited in rows if edited}
        if (shown & _PRESET_OFFERED_IDS) - carried:
            dlg.set_hint(
                tr(
                    "With no frame open, Apply sets only the settings that carry onto the next file you open. "
                    "Persistent Settings in Preferences chooses which settings carry."
                )
            )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        rows = dlg.selected()
        if dlg.apply_mode() == "replace":
            rows = _unique([r for r in _LOOK_ROWS if r.id in carried] + rows)
        session.apply_preset_to_carried(preset_config(data), rows)

    def _preset_config(self, name: str) -> WorkspaceConfig | None:
        data = Presets.load_preset(name)
        return preset_config(data) if data else None

    def _on_save_clicked(self) -> None:
        dlg = GranularSettingsDialog(
            self,
            self.state.config,
            tr("current settings"),
            ask_name=True,
            exclude_sections=_PRESET_EXCLUDED_SECTIONS,
            repo=self.controller.session.repo,
        )
        dlg.limit_to_rows(_PRESET_ROW_IDS)
        if dlg.exec() == QDialog.DialogCode.Accepted and self._name_is_usable(dlg.name()):
            Presets.save_preset(dlg.name().strip(), selected_flat_dict(self.state.config, dlg.selected()))
            self._refresh_presets(force=True)

    def _on_edit_clicked(self) -> None:
        name = self._current_name()
        cfg = self._preset_config(name) if name else None
        if cfg is None:
            return
        dlg = GranularSettingsDialog(
            self, cfg, name, ask_name=True, exclude_sections=_PRESET_EXCLUDED_SECTIONS, repo=self.controller.session.repo
        )
        dlg.limit_to_rows(_PRESET_ROW_IDS)
        dlg.setWindowTitle(tr("Edit Preset"))
        dlg.set_name(name)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        new_name = dlg.name().strip()
        if not self._name_is_usable(new_name, replacing=name):
            return
        Presets.save_preset(name, selected_flat_dict(cfg, dlg.selected()))
        if new_name != name:
            Presets.rename_preset(name, new_name)
        self._refresh_presets(force=True)

    def _name_is_usable(self, name: str, replacing: str = "") -> bool:
        if not is_valid_preset_name(name):
            QMessageBox.warning(self, tr("Preset Name"), tr('A preset name cannot contain / \\ : * ? " < > | or start or end with a dot.'))
            return False
        if name.casefold() == replacing.casefold() or not replacing or not Presets.exists(name):
            return True
        return (
            QMessageBox.question(self, tr("Replace Preset"), tr("A preset named '{name}' already exists. Replace it?", name=name))
            == QMessageBox.StandardButton.Yes
        )

    def _on_delete_clicked(self) -> None:
        name = self._current_name()
        if not name:
            return
        if confirm_delete_named(self, tr("Preset"), name):
            Presets.delete_preset(name)
            self._refresh_presets(force=True)

    def _refresh_presets(self, force: bool = False) -> None:
        # sync_ui fires on every state sync, so skip the rebuild and its N file reads unless the
        # name set actually changed. force covers same-name overwrites.
        names = sorted(Presets.list_presets())
        if not force and names == [self.preset_list.item(i).text() for i in range(self.preset_list.count())]:
            return
        self.preset_list.clear()
        for name in names:
            item = QListWidgetItem(name)
            data = Presets.load_preset(name)
            if data:
                item.setToolTip(wrap_tooltip(preset_summary(data)))
            self.preset_list.addItem(item)
        self.preset_list.setVisible(bool(names))
        self.empty_hint.setVisible(not names)
        self._sync_buttons()

    def sync_ui(self) -> None:
        self._refresh_presets()
