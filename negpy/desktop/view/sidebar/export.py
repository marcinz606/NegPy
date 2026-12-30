from negpy.kernel.system.i18n import tr
import os
from dataclasses import replace
from html import escape
from pathlib import Path
from types import SimpleNamespace

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QActionGroup
from PyQt6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QInputDialog,
    QMenu,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from negpy.desktop.view.widgets.segmented_choice import SegmentedChoice
from negpy.desktop.controller import ROLL_ANALYSIS_NEEDS_A_ROLL
from negpy.desktop.view.sidebar.base import BaseSidebar
from negpy.desktop.view.styles.templates import (
    choice_label,
    field_label,
    field_row,
    FIELD_LABEL_WIDTH,
    hint_label,
    icon_button,
    icon_text,
    labeled_action,
    section_subheader,
    set_hint_kind,
    wrap_tooltip,
)
from negpy.desktop.view.shortcut_registry import tooltip_with_shortcut
from negpy.services.assets.flatfield import FlatFieldProfiles
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.collapsible import headless_card, make_section
from negpy.desktop.view.widgets.sliders import CompactSlider, SliderGroup, align_slider_columns
from negpy.desktop.view.widgets.export_settings_form import ExportSettingsForm, constrain_combo
from negpy.desktop.view.widgets.split_button import make_split_button
from negpy.desktop.view.widgets.step_combo import StepCombo
from negpy.desktop.view.widgets.sub_tabs import SubTabs, above_pages, tab_page
from negpy.domain.models import (
    PROOF_INTENT_LABELS,
    ColorSpace,
    ExportFormat,
    ExportPresetOutputMode,
    ExportResolutionMode,
    ProofIntent,
    export_blocked,
    flat_export_config,
    preset_display_name,
)
from negpy.features.hdr.models import hdr_active
from negpy.features.stitch.models import stitch_active
from negpy.desktop.workers.export import is_unset_output_path, resolve_output_dir
from negpy.kernel.system.text import count_of
from negpy.services.export.launch_recipe import GROUP_INTENT, recipe_groups, recipe_intent
from negpy.infrastructure.display.color_spaces import ColorSpaceRegistry

# The built-in baseline in the proof-preset combo. Empty rather than None so a saved preset
# can never collide with it: a name is required and cannot be blank.
_PROOF_PRESET_NONE = ""


_FLAT_ROLL_WARNING = tr("For consistent masters across a roll, lock one baseline for every frame.")


class ExportSidebar(BaseSidebar):
    """
    Panel for export settings, presets and batch processing.
    """

    def _init_ui(self) -> None:
        self.update_timer = QTimer()
        self.update_timer.setSingleShot(True)
        self.update_timer.setInterval(500)
        self.update_timer.timeout.connect(self._persist_all_export_settings)

        # The output intent reframes the whole form, so it comes first.
        body = QWidget()
        body.setProperty("fields_to_edge", True)
        self._body = QVBoxLayout(body)
        self._body.setContentsMargins(0, 0, 0, 0)
        self._body.setSpacing(THEME.space_lg)
        self._add_flat_master_section()

        # Shared FORMAT / SIZE / COLOR / DESTINATION rows.
        self.form = ExportSettingsForm()
        self.export_size_btn = self._tool_toggle(
            "np.resize",
            tr("Preview Export Size"),
            tr("Show the frame at the export size, to judge sharpening and grain (does not change your edit)"),
            align_left=True,
        )
        self.export_size_btn.setChecked(self.state.export_size_view)
        self.form.add_size_row(self.export_size_btn)
        self.form.load(self._config_to_form_values())
        self._body.addWidget(self.form)
        self._add_proof_controls()
        self._body.addStretch()

        self._add_presets_section()
        self._add_soft_proof_section()
        self._add_alongside_section()
        self.tabs = SubTabs(
            self.controller.session.repo,
            "export_tab",
            (
                ("file", tr("File"), "np.file-image", tab_page(headless_card(body))),
                ("proof", tr("Proof"), "ph.printer", tab_page(self._soft_proof_section)),
                ("presets", tr("Presets"), "ph.cards", tab_page(self._presets_section)),
                ("alongside", tr("Alongside Exports"), "ph.puzzle-piece", tab_page(self.alongside_section)),
            ),
            icon_only=("presets", "alongside"),
        )
        self.layout.setContentsMargins(0, THEME.space_xs, 0, 0)
        # Above the sub-tabs, because it exports whichever of them is in front.
        self._add_export_section()
        self.layout.addWidget(self.tabs, 1)
        self._sync_flat_enabled()

        self._rebuild_preset_rows()
        self._sync_launch_recipe()
        align_slider_columns(body)

    def _connect_signals(self) -> None:
        self.controller.flush_export_settings = self._flush_export_settings

        self.form.changed.connect(self.update_timer.start)
        self.form.changed.connect(self._refresh_proof_mismatch_warning)
        self.form.changed.connect(self._refresh_export_enabled)
        self.form.profile_picked.connect(self._on_profile_picked)

        self.soft_proof_btn.toggled.connect(self.controller.set_soft_proof)
        self.soft_proof_btn.toggled.connect(lambda _: self._sync_proof_controls())
        self.proof_profile_combo.currentIndexChanged.connect(self._on_proof_profile_changed)
        self.proof_intent_combo.currentIndexChanged.connect(
            lambda: self.controller.set_proof_field("proof_intent", self.proof_intent_combo.currentData())
        )
        self.proof_bpc_btn.toggled.connect(lambda v: self.controller.set_proof_field("proof_black_point", v))
        self.proof_paper_white_btn.toggled.connect(lambda v: self.controller.set_proof_field("proof_paper_white", v))
        self.proof_ink_black_btn.toggled.connect(lambda v: self.controller.set_proof_field("proof_ink_black", v))
        self.proof_gamut_btn.toggled.connect(lambda v: self.controller.set_proof_field("proof_gamut_warning", v))
        self.proof_scopes_btn.toggled.connect(lambda v: self.controller.set_proof_field("proof_scopes", v))
        self.proof_save_btn.clicked.connect(self._on_save_proof_condition)
        self.proof_delete_btn.clicked.connect(self._on_delete_proof_condition)
        self.proof_condition_combo.currentIndexChanged.connect(self._on_proof_condition_selected)
        self.display_combo.currentIndexChanged.connect(self._on_display_changed)
        self.controller.monitor_profile_changed.connect(self._refresh_display_info)

        self.manage_presets_btn.clicked.connect(self._open_presets_dialog)
        self.export_presets_btn.clicked.connect(self._on_export_presets_clicked)
        self.export_main_btn.clicked.connect(self._on_export_clicked)
        self.linear_format_combo.currentIndexChanged.connect(lambda _: self._refresh_export_summary())
        self.controller.session.session_emptied.connect(self._refresh_export_enabled)
        self.controller.session.asset_model.layoutChanged.connect(lambda *_: self._refresh_export_summary())

        self.intent_btn.currentChanged.connect(self._on_flat_output_toggled)
        self.flat_peek_btn.toggled.connect(lambda checked: self.controller.toggle_flat_peek(force=checked))
        self.flat_bake_btn.clicked.connect(self.controller.request_batch_normalization)
        self.controller.flat_output_changed.connect(self._on_flat_output_changed)
        self.controller.linear_output_changed.connect(self._on_linear_output_changed)
        self.controller.launch_recipe_changed.connect(self._sync_launch_recipe)
        self.controller.flat_peek_changed.connect(self._on_flat_peek_changed)
        self.export_size_btn.toggled.connect(self._on_export_size_clicked)
        self.controller.export_size_view_changed.connect(self._on_export_size_view_changed)

        self.contact_sheet_action.triggered.connect(lambda _checked=False: self.controller.request_contact_sheet())
        self.printing_notes_btn.clicked.connect(self.controller.request_printing_notes_export)
        self.printing_notes_preview_btn.toggled.connect(lambda checked: self.controller.toggle_printing_notes(force=checked))
        self.controller.printing_notes_changed.connect(self._on_printing_notes_changed)

        self.sidecars_enabled_btn.toggled.connect(lambda _: self.update_timer.start())
        self.export_sidecars_btn.clicked.connect(self._on_export_sidecars)

        self.bake_on_export_btn.toggled.connect(lambda checked: self.controller.set_bake_on_export(checked))
        self.controller.bake_on_export_changed.connect(self._on_bake_on_export_changed)
        self.bake_to_roll_btn.clicked.connect(self._on_bake_to_roll)

    def _on_export_sidecars(self) -> None:
        """One DB read plus one small write per visible frame, on the GUI thread — short,
        but long enough on a full roll to look frozen without a cursor."""
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.controller.export_edit_sidecars()
        finally:
            QApplication.restoreOverrideCursor()

    def _on_bake_to_roll(self) -> None:
        """Freeze Auto Density/Grade for every visible frame now. The bake runs on the GUI
        thread, so a wait cursor shows it is working while it loops the roll."""
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.controller.bake_auto_density_grade_to_roll()
        finally:
            QApplication.restoreOverrideCursor()

    def _add_presets_section(self) -> None:
        """The presets to export with, their manager, and their own Export Presets action."""
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(THEME.space_md)

        self._presets_inner = QVBoxLayout()
        self._presets_inner.setContentsMargins(0, 0, 0, 0)
        self._presets_inner.setSpacing(THEME.space_xs)
        content_layout.addLayout(self._presets_inner)

        self._no_presets_label = hint_label(tr("No presets yet. Click Manage to add one."))
        content_layout.addWidget(self._no_presets_label)
        self._preset_toggles: list[QPushButton] = []

        preset_btn_row = QHBoxLayout()
        self.manage_presets_btn = labeled_action("np.sliders", tr("Manage"), tr("Add, edit and remove export presets"))
        self.manage_presets_btn.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        preset_menu, self._preset_scope_actions = self._build_scope_menu(self._PRESET_SCOPES, self._set_preset_scope)
        self._export_presets_menu = preset_menu

        self.export_presets_group, self.export_presets_btn, self.export_presets_menu_btn = make_split_button(
            tr("Export Presets"), "ph.cards", preset_menu
        )
        self.export_presets_menu_btn.setToolTip(tr("Choose what the Export Presets button does"))

        saved = self.controller.session.repo.get_global_setting("preset_export_scope", "current")
        self._set_preset_scope(saved if saved in self._PRESET_SCOPES else "current", persist=False)
        preset_btn_row.addWidget(self.manage_presets_btn, 0)
        preset_btn_row.addWidget(self.export_presets_group, 1)
        content_layout.addLayout(preset_btn_row)
        self.presets_linear_hint = hint_label(tr("Presets are off while the output intent is Linear."))
        content_layout.addWidget(self.presets_linear_hint)
        self.presets_recipe_hint = hint_label(tr("Presets are off for a frame opened from the command line."))
        self.presets_recipe_hint.setVisible(False)
        content_layout.addWidget(self.presets_recipe_hint)

        self._presets_section = make_section(
            self.controller.session.repo, tr("Presets"), "export_presets", content, "ph.cards", collapsible=False
        )

    def _add_printing_notes_row(self) -> QHBoxLayout:
        """The canvas preview toggle + the export."""
        self.printing_notes_preview_btn = self._tool_toggle(
            "ph.eye",
            tr("Preview"),
            tr("Show the printing notes over the frame: the masks with their values, and the print settings."),
        )
        self.printing_notes_preview_btn.setChecked(self.state.printing_notes)

        self.printing_notes_btn = labeled_action(
            "np.list-pencil",
            tr("Export Notes"),
            tr("Save the printing notes as a JPEG in the export folder, at full resolution when HQ is on."),
        )

        btn_row = QHBoxLayout()
        btn_row.addWidget(self.printing_notes_preview_btn, 1)
        btn_row.addWidget(self.printing_notes_btn, 1)
        return btn_row

    def _add_alongside_section(self) -> None:
        """Printing notes, the Auto Density/Grade bake and edit sidecars in one card: each a
        toggle on the left and a one-shot action on the right."""
        content = QWidget()
        col = QVBoxLayout(content)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(THEME.space_md)
        col.addWidget(section_subheader(tr("PRINTING NOTES")))
        col.addLayout(self._add_printing_notes_row())
        bake_header = section_subheader(tr("AUTO DENSITY / GRADE"))
        col.addWidget(bake_header)
        col.addLayout(self._add_bake_row())
        sidecars_header = section_subheader(tr("EDIT SIDECARS"))
        col.addWidget(sidecars_header)
        col.addLayout(self._add_sidecars_row())
        # Linear writes neither a print to bake nor an edit to keep beside it.
        self._not_linear = (
            bake_header,
            self.bake_on_export_btn,
            self.bake_to_roll_btn,
            sidecars_header,
            self.sidecars_enabled_btn,
            self.export_sidecars_btn,
        )
        self.alongside_section = make_section(
            self.controller.session.repo,
            tr("Alongside Exports"),
            "export_alongside",
            content,
            "ph.puzzle-piece",
            collapsible=False,
        )

    def _on_printing_notes_changed(self, active: bool) -> None:
        self.printing_notes_preview_btn.blockSignals(True)
        self.printing_notes_preview_btn.setChecked(active)
        self.printing_notes_preview_btn.blockSignals(False)

    def _on_bake_on_export_changed(self, active: bool) -> None:
        self.bake_on_export_btn.blockSignals(True)
        self.bake_on_export_btn.setChecked(active)
        self.bake_on_export_btn.blockSignals(False)

    def apply_shortcut_tooltips(self) -> None:
        for btn, action in (
            (self.soft_proof_btn, "toggle_soft_proof"),
            (self.proof_scopes_btn, "toggle_proof_scopes"),
        ):
            btn.setToolTip(wrap_tooltip(tooltip_with_shortcut(btn.plain_tooltip, action)))
        self.contact_sheet_action.setToolTip(wrap_tooltip(tooltip_with_shortcut(self._CONTACT_SHEET_TIP, "contact_sheet")))

    def _add_flat_master_section(self) -> None:
        """Output-intent override: Print (default) or Flat digital intermediate."""
        self.recipe_hint = hint_label("")
        self.recipe_hint.setVisible(False)
        self._body.addWidget(self.recipe_hint)
        # It opens its card, whose own padding is room enough.
        self._intent_header = section_subheader(tr("OUTPUT INTENT"), top=1)
        self._body.addWidget(self._intent_header)

        # What Flat and Linear turn on rides a rail under the choice; Print has none.
        rail_body = QWidget()
        box = QVBoxLayout(rail_body)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(THEME.space_md)

        self.intent_btn = SegmentedChoice(
            (("ph.image", tr("Print")), ("np.log", tr("Flat")), ("np.film-strip-fill", tr("Linear"))),
            tr("Export the picture as you see it, a flat master for editing in another app, or the raw scan data."),
        )
        self.intent_btn.setCurrentIndex(self._state_intent())
        self._body.addWidget(self.intent_btn)

        self.flat_scan_mismatch_hint = hint_label(
            tr("The canvas shows the flat master, but the export does not. Choose Flat in Output Intent to export it."), kind="warning"
        )
        self._body.addWidget(self.flat_scan_mismatch_hint)

        peek_bake_row = QHBoxLayout()
        peek_bake_row.setSpacing(THEME.space_sm)
        self.flat_peek_btn = self._tool_toggle(
            "ph.eye", tr("Preview Flat"), tr("Show the flat master in the canvas (does not change your edit)")
        )
        self.flat_peek_btn.setChecked(self.state.flat_peek)
        self.flat_bake_btn = labeled_action(
            "ph.magnifying-glass",
            tr("Roll Analysis"),
            tr("Measure all visible frames and use their average, so the flat masters of a roll match."),
        )
        peek_bake_row.addWidget(self.flat_peek_btn)
        peek_bake_row.addWidget(self.flat_bake_btn)
        box.addLayout(peek_bake_row)

        self.flat_hint_label = hint_label(tr("Exports a flat 16-bit master at full size. Pick Print or Pixels below to make it smaller."))
        box.addWidget(self.flat_hint_label)

        # Roll-consistency nudge: a flat master is identical across frames only once the roll
        # shares one normalization baseline (locked bounds). Until then, per-frame auto bounds
        # make each frame's tones drift.
        self.flat_roll_warning = hint_label(_FLAT_ROLL_WARNING, kind="warning")
        box.addWidget(self.flat_roll_warning)

        self.linear_hint_label = hint_label(
            tr("Exports the raw scan data as a 16-bit file, before NegPy's processing and color management.")
        )
        box.addWidget(self.linear_hint_label)

        fmt_row = QHBoxLayout()
        fmt_row.setSpacing(THEME.space_md)
        fmt_row.setContentsMargins(0, 0, 0, 0)
        fmt_row.addWidget(field_label(tr("Format"), FIELD_LABEL_WIDTH))
        self.linear_format_combo = StepCombo()
        self.linear_format_combo.setToolTip(tr("The file type of the linear export."))
        self.linear_format_combo.addItem(tr("TIFF"), "tiff")
        self.linear_format_combo.addItem(tr("JPEG XL (lossless)"), "jxl")
        idx = self.linear_format_combo.findData(self.state.linear_format)
        if idx >= 0:
            self.linear_format_combo.setCurrentIndex(idx)
        self.linear_format_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        fmt_row.addWidget(self.linear_format_combo)
        self.linear_format_row = QWidget()
        self.linear_format_row.setLayout(fmt_row)
        self.linear_format_row.setVisible(False)
        box.addWidget(self.linear_format_row)
        self.linear_format_combo.currentIndexChanged.connect(self._on_linear_format_changed)

        self.linear_jxl_effort_slider = CompactSlider(tr("Effort"), 1, 9, 7, step=1, precision=1)
        self.linear_jxl_effort_slider.label.setToolTip(tr("Encoder effort: higher = slower, smaller file"))
        self.linear_jxl_effort_slider.setValue(self.state.linear_jxl_effort)
        self.linear_jxl_effort_slider.setVisible(False)
        self.linear_jxl_effort_slider.valueChanged.connect(self._on_linear_jxl_effort_changed)
        box.addWidget(self.linear_jxl_effort_slider)

        expansion_row = QHBoxLayout()
        expansion_row.setSpacing(THEME.space_md)
        expansion_row.setContentsMargins(0, 0, 0, 0)
        self.linear_expansion_label = field_label(tr("Expansion"), FIELD_LABEL_WIDTH)
        expansion_row.addWidget(self.linear_expansion_label)
        self.linear_expansion_combo = StepCombo()
        self.linear_expansion_combo.setToolTip(tr("Multiply the scan values so that they fill more of the file's 16-bit range."))
        self.linear_expansion_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        expansion_row.addWidget(self.linear_expansion_combo)
        self.linear_expansion_row = QWidget()
        self.linear_expansion_row.setLayout(expansion_row)
        self.linear_expansion_row.setVisible(False)
        box.addWidget(self.linear_expansion_row)
        self.linear_expansion_hint = hint_label(tr("Leave at the default unless you know why you need to change it."))
        self.linear_expansion_hint.setVisible(False)
        box.addWidget(self.linear_expansion_hint)
        self.linear_expansion_combo.currentIndexChanged.connect(self._on_linear_expansion_changed)

        self.linear_corrections_label = section_subheader(tr("Corrections"))
        self.linear_corrections_label.setVisible(False)
        box.addWidget(self.linear_corrections_label)

        self.linear_wb_btn = self._small_toggle(
            "ph.palette",
            tr("White Balance"),
            self.state.linear_apply_wb,
            tr("Multiply by the as-shot WB gains before writing"),
            align_left=True,
        )
        self.linear_wb_btn.setVisible(False)
        self.linear_wb_btn.toggled.connect(self._on_linear_correction_changed)
        box.addWidget(self.linear_wb_btn)

        self.linear_flatfield_btn = self._small_toggle(
            "np.vignette", tr("Flat Field"), self.state.linear_apply_flatfield, tr("Apply the Flat Field gain correction"), align_left=True
        )
        self.linear_flatfield_btn.setVisible(False)
        self.linear_flatfield_btn.toggled.connect(self._on_linear_correction_changed)
        box.addWidget(self.linear_flatfield_btn)

        self.linear_sensor_btn = self._small_toggle(
            "ph.swatches",
            tr("Sensor Correction"),
            self.state.linear_apply_sensor,
            tr("Apply the sensor crosstalk unmixing matrix"),
            align_left=True,
        )
        self.linear_sensor_btn.setVisible(False)
        self.linear_sensor_btn.toggled.connect(self._on_linear_correction_changed)
        box.addWidget(self.linear_sensor_btn)

        self.linear_lens_btn = self._small_toggle(
            "np.lens", tr("Lens Correction"), self.state.linear_apply_lens, self._LINEAR_LENS_TOOLTIP, align_left=True
        )
        self.linear_lens_btn.setVisible(False)
        self.linear_lens_btn.toggled.connect(self._on_linear_correction_changed)
        box.addWidget(self.linear_lens_btn)

        self.linear_ice_btn = self._small_toggle(
            "np.broom",
            tr("IR Dust Removal"),
            self.state.linear_apply_ice,
            tr("Apply IR-based dust and scratch correction"),
            align_left=True,
        )
        self.linear_ice_btn.setVisible(False)
        self.linear_ice_btn.toggled.connect(self._on_linear_correction_changed)
        box.addWidget(self.linear_ice_btn)

        gamma_row = QHBoxLayout()
        gamma_row.setSpacing(THEME.space_md)
        gamma_row.setContentsMargins(0, 0, 0, 0)
        self.linear_gamma_label = field_label(tr("Input gamma"), FIELD_LABEL_WIDTH)
        gamma_row.addWidget(self.linear_gamma_label)
        self.linear_gamma_combo = StepCombo()
        self.linear_gamma_combo.setToolTip(tr("The tone curve that the input TIFF was saved with, so that the export can undo it."))
        self.linear_gamma_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        gamma_row.addWidget(self.linear_gamma_combo)
        self.linear_gamma_row = QWidget()
        self.linear_gamma_row.setLayout(gamma_row)
        self.linear_gamma_row.setVisible(False)
        box.addWidget(self.linear_gamma_row)
        self.linear_gamma_hint = hint_label(tr("Select the gamma encoding of the input TIFF so it can be linearized before export."))
        self.linear_gamma_hint.setVisible(False)
        box.addWidget(self.linear_gamma_hint)
        self.linear_gamma_combo.currentIndexChanged.connect(self._on_linear_gamma_changed)

        self.linear_corrections_hint = hint_label(
            tr("These corrections become part of the exported file. Export again from the original to get the data without them.")
        )
        self.linear_corrections_hint.setVisible(False)
        box.addWidget(self.linear_corrections_hint)

        self.intent_rail = SliderGroup(rail_body)
        self._body.addWidget(self.intent_rail)

    def _sync_flat_enabled(self) -> None:
        flat_on = self.intent_btn.currentIndex() == 1
        linear_on = self.intent_btn.currentIndex() == 2
        if hasattr(self, "form"):
            self.form.set_flat_mode(flat_on)
            # Linear keeps DESTINATION and drops the rest; set_flat_mode reruns the format
            # rows, so the linear pass has to come second or FORMAT reappears.
            self.form.set_linear_mode(linear_on)
        self.intent_rail.setVisible(flat_on or linear_on)
        self.flat_hint_label.setVisible(flat_on)
        self.flat_peek_btn.setVisible(flat_on)
        self._sync_flat_scan_mismatch()
        self.linear_hint_label.setVisible(linear_on)
        if hasattr(self, "linear_format_row"):
            self.linear_format_row.setVisible(linear_on)
        if hasattr(self, "linear_jxl_effort_slider"):
            self.linear_jxl_effort_slider.setVisible(linear_on and self.state.linear_format == "jxl")
        if hasattr(self, "linear_expansion_row"):
            self.linear_expansion_row.setVisible(linear_on)
            self.linear_expansion_hint.setVisible(linear_on)
            if linear_on:
                self._refresh_linear_expansion_combo()
        if hasattr(self, "linear_gamma_row") and not linear_on:
            self.linear_gamma_row.setVisible(False)
            self.linear_gamma_hint.setVisible(False)
        if hasattr(self, "linear_corrections_label") and not linear_on:
            self.linear_corrections_label.setVisible(False)
            self.linear_wb_btn.setVisible(False)
            self.linear_flatfield_btn.setVisible(False)
            self.linear_sensor_btn.setVisible(False)
            self.linear_lens_btn.setVisible(False)
            self.linear_ice_btn.setVisible(False)
            self.linear_corrections_hint.setVisible(False)
        if hasattr(self, "_presets_section"):
            self._sync_presets_enabled()
        if hasattr(self, "alongside_section"):
            for widget in self._not_linear:
                widget.setVisible(not linear_on)
        self._sync_flat_roll_warning()
        if hasattr(self, "form"):
            self._refresh_export_enabled()

    def _launch_recipe(self):
        """The open frame's ``(recipe, preset)`` from a command-line launch, or None."""
        found = self.controller.current_launch_recipe()
        return found if isinstance(found, tuple) else None

    def _sync_presets_enabled(self) -> None:
        """Presets are off in Linear and for a frame a command-line launch opened."""
        linear_on = self.intent_btn.currentIndex() == 2
        recipe_on = self._launch_recipe() is not None
        for widget in (self.manage_presets_btn, self.export_presets_group, *self._preset_toggles):
            widget.setEnabled(not linear_on and not recipe_on)
        self.presets_linear_hint.setVisible(linear_on and not recipe_on)
        self.presets_recipe_hint.setVisible(recipe_on)

    def _sync_launch_recipe(self) -> None:
        """Hide what the open frame's command-line recipe sets, and say what it sets."""
        found = self._launch_recipe()
        groups = recipe_groups(*found) if found else frozenset()
        self.form.set_hidden_groups(groups - {GROUP_INTENT})
        self._intent_header.setVisible(GROUP_INTENT not in groups)
        self.intent_btn.setVisible(GROUP_INTENT not in groups)
        summary = self._recipe_summary(found, groups) if found else ""
        self.recipe_hint.setText(summary)
        self.recipe_hint.setVisible(bool(summary))
        self._sync_presets_enabled()
        self._refresh_export_enabled()

    def _recipe_summary(self, found, groups) -> str:
        """One line per value the recipe sets, under a line that names where it comes from."""
        recipe, preset = found
        conf = self.controller.recipe_export_config()
        lines = []
        if preset is not None:
            lines.append(tr("Preset: {name}", name=preset_display_name(preset)))
        if GROUP_INTENT in groups:
            lines.append({"print": tr("Print"), "flat": tr("Flat"), "linear": tr("Linear")}[recipe_intent(recipe, preset) or "print"])
        if "format" in groups:
            fmt = ExportFormat(conf.export_fmt)
            detail = {
                ExportFormat.JPEG: tr("quality {value}", value=conf.jpeg_quality),
                ExportFormat.WEBP: tr("quality {value}", value=conf.webp_quality),
            }.get(fmt, f"{conf.export_bit_depth}-bit")
            lines.append(f"{fmt.value}, {detail}")
        if "size" in groups:
            mode = conf.export_resolution_mode
            if mode == ExportResolutionMode.TARGET_PX.value:
                lines.append(f"{conf.export_target_long_edge_px} px")
            elif mode == ExportResolutionMode.PRINT.value:
                lines.append(f"{conf.export_print_size:g} cm, {conf.export_dpi} DPI")
            else:
                lines.append(tr("Original"))
            if str(conf.paper_aspect_ratio) != "Original":
                lines.append(str(conf.paper_aspect_ratio))
        if "color" in groups:
            lines.append(os.path.basename(conf.icc_output_path) if conf.icc_output_path else str(conf.export_color_space))
        if "destination" in groups:
            lines.append(conf.export_path)
            lines.append(conf.filename_pattern)
        return "\n".join([tr("Set by the command that opened this frame:"), *lines])

    def _sync_flat_roll_warning(self) -> None:
        """Show the roll-baseline nudge only when flat output is on and the roll
        doesn't yet share a locked normalization baseline."""
        on = self.intent_btn.currentIndex() == 1
        proc = self.state.config.process
        # Flat-master roll consistency needs both axes baselined across the roll.
        locked = proc.use_luma_average and proc.use_color_average and proc.is_locked_initialized
        show = on and not locked
        has_roll = bool(self.controller.state.active_roll_id)
        self.flat_roll_warning.setText(_FLAT_ROLL_WARNING if has_roll else ROLL_ANALYSIS_NEEDS_A_ROLL)
        self.flat_roll_warning.setVisible(show)
        self.flat_bake_btn.setVisible(show)
        self.flat_bake_btn.setEnabled(has_roll)

    def _state_intent(self) -> int:
        """Print 0, Flat 1, Linear 2, from the session; Linear wins over Flat."""
        return 2 if self.state.linear_output else 1 if self.state.flat_output else 0

    def _on_flat_output_toggled(self, btn_id: int) -> None:
        if btn_id == 2:
            self.controller.set_linear_output(True)
        else:
            self.controller.set_linear_output(False)
            self.controller.set_flat_output(btn_id == 1)
        self._sync_flat_enabled()

    def _on_flat_output_changed(self, _enabled: bool) -> None:
        self.intent_btn.blockSignals(True)
        self.intent_btn.setCurrentIndex(self._state_intent())
        self.intent_btn.blockSignals(False)
        self._sync_flat_enabled()

    _on_linear_output_changed = _on_flat_output_changed

    _EXPANSION_OPTIONS: dict[str, list[tuple[str, float | None]]] = {
        "pakon": [(tr("4× (default)"), None), ("2×", 2.0), (tr("Off"), 1.0)],
        "pakon_f335": [(tr("Off (default)"), None), ("2×", 2.0), ("4×", 4.0)],
        "dng": [(tr("Off (default)"), None), ("2×", 2.0), ("4×", 4.0)],
        "nef": [],
        "fff": [],
        "noritsu": [(tr("16× (default)"), None), ("8×", 8.0), (tr("Off"), 1.0)],
        "camera": [],
        "tiff": [(tr("Off (default)"), None), ("2×", 2.0), ("4×", 4.0)],
        "unsupported": [],
    }

    def _refresh_linear_expansion_combo(self) -> None:
        from negpy.services.export.linear_output import GAMMA_SOURCE_TYPES, linear_output_source_type, wb_bake_block_reason

        path = self.state.current_file_path or ""
        source_type = linear_output_source_type(path) if path else "unsupported"
        options = self._EXPANSION_OPTIONS.get(source_type, [])

        combo = self.linear_expansion_combo
        combo.blockSignals(True)
        combo.clear()
        if not options:
            combo.addItem(tr("N/A"))
            combo.setEnabled(False)
        else:
            for label, _val in options:
                combo.addItem(label)
            combo.setEnabled(True)
            current = self.state.linear_expansion
            for i, (_label, val) in enumerate(options):
                if val == current:
                    combo.setCurrentIndex(i)
                    break
            else:
                combo.setCurrentIndex(0)
        combo.blockSignals(False)
        self._current_expansion_source_type = source_type

        needs_gamma = source_type in GAMMA_SOURCE_TYPES
        self.linear_gamma_row.setVisible(needs_gamma)
        self.linear_gamma_hint.setVisible(needs_gamma)
        if needs_gamma:
            self._refresh_linear_gamma_combo()

        is_camera = source_type == "camera"
        # A stitch or an HDR merge writes no infrared plane.
        has_ir = self.state.has_ir and not stitch_active(self.state.config.stitch) and not hdr_active(self.state.config.hdr)
        lens_visible, has_lens = self._linear_lens_state(path, is_camera)
        show_corrections = is_camera or has_ir or lens_visible
        self.linear_corrections_label.setVisible(show_corrections)
        self.linear_lens_btn.setVisible(lens_visible)
        self.linear_lens_btn.setEnabled(has_lens)
        self.linear_lens_btn.setToolTip(wrap_tooltip(self._LINEAR_LENS_TOOLTIP if has_lens else tr("Distortion and CA are off in Optics")))
        self.linear_wb_btn.setVisible(is_camera)
        self.linear_flatfield_btn.setVisible(is_camera)
        self.linear_sensor_btn.setVisible(is_camera)
        self.linear_ice_btn.setVisible(has_ir)
        self.linear_ice_btn.setEnabled(has_ir)
        if not has_ir:
            self.linear_ice_btn.setToolTip(tr("Source has no IR channel"))
        else:
            self.linear_ice_btn.setToolTip(tr("Apply IR-based dust and scratch correction"))

        wb_reason = wb_bake_block_reason(self.state.config.rgbscan, self.state.config.process)
        wb_available = not wb_reason
        self.linear_wb_btn.setEnabled(wb_available)
        if wb_reason == "trichrome":
            self.linear_wb_btn.setToolTip(
                tr("No practical use: each Trichrome channel is its own narrowband exposure, not a broadband as-shot gain")
            )
        elif wb_reason == "narrowband":
            self.linear_wb_btn.setToolTip(tr("No practical use: as-shot WB gains do not correct a narrowband capture"))
        else:
            self.linear_wb_btn.setToolTip(tr("Multiply by the as-shot WB gains before writing"))

        ff = self.state.config.flatfield
        has_flatfield = bool(ff.apply and ff.profile_id and FlatFieldProfiles.get(ff.profile_id))
        self.linear_flatfield_btn.setEnabled(has_flatfield)
        if not has_flatfield:
            self.linear_flatfield_btn.setToolTip(tr("No Flat Field profile configured"))
        else:
            self.linear_flatfield_btn.setToolTip(tr("Apply the Flat Field gain correction"))

        has_matrix = self.state.config.process.sensor_matrix is not None
        self.linear_sensor_btn.setEnabled(has_matrix)
        if not has_matrix:
            self.linear_sensor_btn.setToolTip(tr("No sensor correction matrix configured"))
        else:
            self.linear_sensor_btn.setToolTip(tr("Apply the sensor crosstalk unmixing matrix"))

        any_on = (
            (self.state.linear_apply_wb and wb_available)
            or (self.state.linear_apply_flatfield and has_flatfield)
            or (self.state.linear_apply_sensor and has_matrix)
            or (self.state.linear_apply_lens and has_lens)
            or (self.state.linear_apply_ice and has_ir)
        )
        self.linear_corrections_hint.setVisible(show_corrections and any_on)

    _LINEAR_LENS_TOOLTIP = tr("Apply the lens correction set in Optics: embedded Distortion and CA, and Distortion Correction")

    def _linear_lens_state(self, path: str, is_camera: bool) -> tuple[bool, bool]:
        """(visible, enabled): visible for an embedded profile or a nonzero k1, enabled when Optics has one on."""
        from negpy.features.lens.models import LensMetadata
        from negpy.infrastructure.loaders.constants import camera_ir_path
        from negpy.infrastructure.loaders.lens_metadata import read_lens_metadata
        from negpy.services.rendering.lens import metadata_lens_corrections

        config = self.state.config
        geometry = config.geometry
        requested = replace(config, geometry=replace(geometry, lens_distortion_from_metadata=True, lens_ca_from_metadata=True))
        own_ir = self.state.has_ir and not camera_ir_path(path)
        single = bool(path) and is_camera and not own_ir and bool(metadata_lens_corrections(requested))
        embedded = read_lens_metadata(path) if single else LensMetadata()
        on = metadata_lens_corrections(config)
        embedded_on = on.distortion and embedded.distortion or on.ca and embedded.ca
        has_profile = embedded.available
        has_k1 = geometry.distortion_k1 != 0.0
        return has_profile or has_k1, bool(embedded_on or has_k1)

    def _on_linear_expansion_changed(self, index: int) -> None:
        source_type = getattr(self, "_current_expansion_source_type", "unsupported")
        options = self._EXPANSION_OPTIONS.get(source_type, [])
        if 0 <= index < len(options):
            self.state.linear_expansion = options[index][1]

    def _refresh_linear_gamma_combo(self) -> None:
        from negpy.services.export.linear_output import TIFF_GAMMA_OPTIONS

        combo = self.linear_gamma_combo
        combo.blockSignals(True)
        combo.clear()
        for key, label in TIFF_GAMMA_OPTIONS:
            combo.addItem(tr(label), key)
        current = self.state.linear_gamma_key
        for i, (key, _label) in enumerate(TIFF_GAMMA_OPTIONS):
            if key == current:
                combo.setCurrentIndex(i)
                break
        else:
            combo.setCurrentIndex(0)
        combo.blockSignals(False)

    def _on_linear_format_changed(self, index: int) -> None:
        fmt = self.linear_format_combo.itemData(index)
        if fmt:
            self.state.linear_format = str(fmt)
            self.controller.session.save_flat_output_prefs()
        if hasattr(self, "linear_jxl_effort_slider"):
            self.linear_jxl_effort_slider.setVisible(self.state.linear_format == "jxl")

    def _on_linear_jxl_effort_changed(self, value: float) -> None:
        self.state.linear_jxl_effort = int(value)
        self.controller.session.save_flat_output_prefs()

    def _on_linear_gamma_changed(self, index: int) -> None:
        from negpy.services.export.linear_output import TIFF_GAMMA_OPTIONS

        if 0 <= index < len(TIFF_GAMMA_OPTIONS):
            self.state.linear_gamma_key = TIFF_GAMMA_OPTIONS[index][0]
            self.controller.session.save_flat_output_prefs()

    def _on_linear_correction_changed(self, _checked: bool) -> None:
        self.state.linear_apply_wb = self.linear_wb_btn.isChecked()
        self.state.linear_apply_flatfield = self.linear_flatfield_btn.isChecked()
        self.state.linear_apply_sensor = self.linear_sensor_btn.isChecked()
        self.state.linear_apply_lens = self.linear_lens_btn.isChecked()
        self.state.linear_apply_ice = self.linear_ice_btn.isChecked()
        self.controller.session.save_flat_output_prefs()
        any_on = (
            self.state.linear_apply_wb
            or self.state.linear_apply_flatfield
            or self.state.linear_apply_sensor
            or self.state.linear_apply_lens
            or self.state.linear_apply_ice
        )
        self.linear_corrections_hint.setVisible(any_on)

    def _on_export_size_clicked(self, checked: bool) -> None:
        # The controller refuses with no frame open and sends no signal then.
        self.controller.toggle_export_size_view(force=checked)
        self._on_export_size_view_changed(self.state.export_size_view)

    def _on_export_size_view_changed(self, active: bool) -> None:
        self.export_size_btn.blockSignals(True)
        self.export_size_btn.setChecked(active)
        self.export_size_btn.blockSignals(False)

    def _on_flat_peek_changed(self, active: bool) -> None:
        self.flat_peek_btn.blockSignals(True)
        self.flat_peek_btn.setChecked(active)
        self.flat_peek_btn.blockSignals(False)
        self._sync_flat_scan_mismatch()

    def _sync_flat_scan_mismatch(self) -> None:
        self.flat_scan_mismatch_hint.setVisible(self.state.flat_peek and not self.state.flat_output)

    def _add_proof_controls(self) -> None:
        """The proof mismatch warning, beside the Export profile it describes.

        It has to sit here rather than in the collapsed Soft Proof section: it explains a
        preview that does not match the export, and a collapsed hint cannot.
        """
        self.proof_mismatch_label = hint_label(
            tr("Soft proof is off, so the preview does not show the export's color clipping"), kind="warning"
        )
        self.form.add_color_widget(self.proof_mismatch_label)

    def _add_soft_proof_section(self) -> None:
        """Everything the proof simulates, in one place: what it prints on, how the colors
        are fitted, which of the paper's limits are shown, and the screen it is judged on."""
        content = QWidget()
        col = QVBoxLayout(content)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(THEME.space_md)

        self.soft_proof_btn = self._small_toggle(
            "ph.printer",
            tr("Proof on Screen"),
            self.state.soft_proof_enabled,
            tr("Show on screen how the picture will print, without a change to the export."),
            align_left=True,
        )
        col.addWidget(self.soft_proof_btn)

        # Saved printer x paper conditions.
        self.proof_condition_combo = StepCombo()
        constrain_combo(self.proof_condition_combo)
        self.proof_condition_combo.setToolTip(
            tr("A saved printer and paper setup, where None shows the export target without paper simulation.")
        )
        self.proof_save_btn = icon_button("ph.floppy-disk", tr("Save the current proof set-up as a named preset"))
        self.proof_delete_btn = icon_button("ph.trash", tr("Delete the selected preset"))
        cond_row = field_row(tr("Preset"), self.proof_condition_combo)
        cond_row.addWidget(self.proof_save_btn)
        cond_row.addWidget(self.proof_delete_btn)

        # Proof profile: defaults to the export target, so the proof answers "what will the
        # file look like" until a print is named.
        self.proof_profile_combo = StepCombo()
        constrain_combo(self.proof_profile_combo)
        self.proof_profile_combo.setToolTip(
            tr("The printer or paper profile to preview, which follows the Export profile until you pick one.")
        )

        self.proof_intent_combo = StepCombo()
        constrain_combo(self.proof_intent_combo)
        for value, label in PROOF_INTENT_LABELS.items():
            self.proof_intent_combo.addItem(tr(label), value)
        self.proof_intent_combo.setToolTip(
            tr(
                "How to handle colors the paper cannot print: Relative Colorimetric clips them, and Perceptual compresses all colors to keep their relations."
            )
        )

        self.proof_bpc_btn = self._tool_toggle(
            "np.black-point",
            tr("Black Point Compensation"),
            tr("Map the darkest tone to the paper's darkest black, in place of clipping."),
            align_left=True,
        )
        self.proof_paper_white_btn = self._tool_toggle(
            "ph.file",
            tr("Simulate Paper White"),
            tr("Show the paper's own white and tint, so the picture gets dimmer, as the print will be."),
            align_left=True,
        )
        self.proof_ink_black_btn = self._tool_toggle(
            "ph.drop-half",
            tr("Simulate Ink Black"),
            tr("Show the paper's real black, so shadows look lighter, as on the print."),
            align_left=True,
        )
        self.proof_gamut_btn = self._tool_toggle(
            "ph.warning",
            tr("Gamut Warning"),
            tr("Show colors the printer cannot print as gray."),
            align_left=True,
        )
        self.proof_scopes_btn = self._tool_toggle(
            "ph.chart-bar",
            tr("Proof Scopes"),
            tr("Show the print as proofed in the Analysis charts, with clipping measured at the paper's own black and white."),
            align_left=True,
        )
        col.addWidget(
            SliderGroup(
                cond_row,
                field_row(tr("Profile"), self.proof_profile_combo),
                field_row(tr("Intent"), self.proof_intent_combo),
                self.proof_bpc_btn,
                self.proof_paper_white_btn,
                self.proof_ink_black_btn,
                self.proof_gamut_btn,
                self.proof_scopes_btn,
            )
        )

        # The monitor is the other half of the proof chain: a proof judged on an unknown
        # screen is not a proof.
        self.display_spaces = [
            ColorSpace.SRGB.value,
            ColorSpace.P3_D65.value,
            ColorSpace.ADOBE_RGB.value,
            ColorSpace.REC2020.value,
            ColorSpace.PROPHOTO.value,
        ]
        self.display_map = [None] + self.display_spaces
        self.display_combo = StepCombo()
        self.display_combo.addItems([tr("As detected")] + self.display_spaces)
        constrain_combo(self.display_combo)
        self.display_combo.setToolTip(tr("Monitor profile the preview is displayed on (affects preview only, not export)"))
        override = self.state.monitor_profile_override
        self.display_combo.setCurrentText(override if override in self.display_spaces else tr("As detected"))
        col.addLayout(field_row(tr("Display"), self.display_combo))

        self.display_detected_label = hint_label("")
        col.addWidget(self.display_detected_label)
        self._refresh_display_info()

        self._soft_proof_section = make_section(
            self.controller.session.repo, tr("Soft Proof"), "soft_proof", content, "ph.printer", collapsible=False
        )

        self._reload_proof_profiles()
        self._reload_proof_conditions()
        self._sync_proof_controls()

    def _reload_proof_profiles(self) -> None:
        """Imported ICC profiles only: proofing through a working-space profile answers no
        question the unproofed preview does not already answer."""
        from negpy.infrastructure.display.color_mgmt import ColorService

        current = self.state.proof_icc_path
        self.proof_profile_combo.blockSignals(True)
        self.proof_profile_combo.clear()
        self.proof_profile_combo.addItem(tr("Use Export profile"), None)
        mapped = {ColorSpaceRegistry.get_icc_path(cs.value) for cs in ColorSpace}
        for path in ColorService.get_available_profiles():
            if path not in mapped:
                self.proof_profile_combo.addItem(os.path.basename(path), path)
        idx = self.proof_profile_combo.findData(current)
        self.proof_profile_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.proof_profile_combo.blockSignals(False)

    def _reload_proof_conditions(self) -> None:
        self.proof_condition_combo.blockSignals(True)
        self.proof_condition_combo.clear()
        self.proof_condition_combo.addItem(tr("None"), _PROOF_PRESET_NONE)
        for cond in self.state.proof_conditions:
            self.proof_condition_combo.addItem(cond["name"], cond["name"])
        self.proof_condition_combo.blockSignals(False)
        self.proof_delete_btn.setEnabled(bool(self.state.proof_conditions))
        self._select_matching_preset()

    def _select_matching_preset(self) -> None:
        """Point the combo at whichever preset the current settings are, so it cannot claim
        a set-up that has since been edited. Blank when they match none of them."""
        st = self.state
        current = (st.proof_icc_path, st.proof_intent, st.proof_black_point, st.proof_paper_white, st.proof_ink_black)
        match = _PROOF_PRESET_NONE if current == (None, ProofIntent.RELATIVE_COLORIMETRIC.value, False, False, False) else None
        for cond in st.proof_conditions:
            saved = (
                cond.get("icc"),
                cond.get("intent"),
                bool(cond.get("black_point", False)),
                bool(cond.get("paper_white", False)),
                bool(cond.get("ink_black", False)),
            )
            if saved == current:
                match = cond["name"]
                break
        self.proof_condition_combo.blockSignals(True)
        self.proof_condition_combo.setCurrentIndex(self.proof_condition_combo.findData(match) if match is not None else -1)
        self.proof_condition_combo.blockSignals(False)

    def _sync_proof_controls(self) -> None:
        st = self.state
        for widget, value in (
            (self.soft_proof_btn, st.soft_proof_enabled),
            (self.proof_bpc_btn, st.proof_black_point),
            (self.proof_paper_white_btn, st.proof_paper_white),
            (self.proof_ink_black_btn, st.proof_ink_black),
            (self.proof_gamut_btn, st.proof_gamut_warning),
            (self.proof_scopes_btn, st.proof_scopes),
        ):
            widget.blockSignals(True)
            widget.setChecked(bool(value))
            widget.blockSignals(False)
        self.proof_intent_combo.blockSignals(True)
        idx = self.proof_intent_combo.findData(st.proof_intent)
        self.proof_intent_combo.setCurrentIndex(max(0, idx))
        self.proof_intent_combo.blockSignals(False)

        # Everything below the toggle describes a simulation that is not running.
        for w in (
            self.proof_profile_combo,
            self.proof_intent_combo,
            self.proof_bpc_btn,
            self.proof_paper_white_btn,
            self.proof_ink_black_btn,
            self.proof_gamut_btn,
            self.proof_scopes_btn,
        ):
            w.setEnabled(st.soft_proof_enabled)
        self._select_matching_preset()
        self._refresh_proof_mismatch_warning()

    def _on_proof_profile_changed(self) -> None:
        self.controller.set_proof_field("proof_icc_path", self.proof_profile_combo.currentData())
        self._refresh_proof_mismatch_warning()

    def _on_save_proof_condition(self) -> None:
        name, ok = QInputDialog.getText(self, tr("Save Proof Preset"), tr("Name (printer and paper):"))
        name = name.strip()
        if not (ok and name):
            return
        self.controller.save_proof_condition(name)
        # The reload re-points the combo by value, and the preset just saved is the current
        # settings by construction, so it lands on the new entry without a second signal.
        self._reload_proof_conditions()

    def _on_delete_proof_condition(self) -> None:
        name = self.proof_condition_combo.currentData()
        if not name:
            return
        self.controller.delete_proof_condition(name)
        self._reload_proof_conditions()

    def _on_proof_condition_selected(self) -> None:
        """None is a preset like any other, not an empty selection: it proofs the export
        target and simulates nothing."""
        name = self.proof_condition_combo.currentData()
        if name == _PROOF_PRESET_NONE:
            self.controller.reset_proof_condition()
        else:
            self.controller.apply_proof_condition(name)
        self._reload_proof_profiles()
        self._sync_proof_controls()

    def _add_sidecars_row(self) -> QHBoxLayout:
        """The on-export toggle + the manual export, side by side."""
        conf = self.state.config.export
        btn_row = QHBoxLayout()
        self.sidecars_enabled_btn = self._small_toggle(
            "ph.file-arrow-up",
            tr("Save on Export"),
            conf.export_sidecars_enabled,
            tr("Also write a .negpy edit file beside each source on export."),
        )
        btn_row.addWidget(self.sidecars_enabled_btn)

        self.export_sidecars_btn = labeled_action(
            "np.file-code", tr("Export Sidecars"), tr("Write edit sidecars for all visible frames now")
        )
        btn_row.addWidget(self.export_sidecars_btn)
        return btn_row

    def _add_bake_row(self) -> QHBoxLayout:
        """The on-export toggle + the manual bake, side by side."""
        btn_row = QHBoxLayout()
        self.bake_on_export_btn = self._small_toggle(
            "ph.flame",
            tr("Bake on Export"),
            self.state.bake_on_export,
            tr("Fix Auto Density and Auto Grade of each exported frame, so they do not change later."),
        )
        btn_row.addWidget(self.bake_on_export_btn)

        self.bake_to_roll_btn = labeled_action(
            "ph.magic-wand",
            tr("Bake to Roll"),
            tr("Freeze Auto Density and Auto Grade into fixed values for every visible frame now"),
        )
        btn_row.addWidget(self.bake_to_roll_btn)
        return btn_row

    # Sticky scopes: the chevron menu picks what a split button does, and only the button
    # itself triggers an export. key -> (menu label, button label, tooltip)
    _EXPORT_SCOPES = {
        "current": (
            tr("Frame"),
            tr("Export Frame"),
            tr("Export the current frame with the settings below"),
        ),
        "selected": (
            tr("Selected"),
            tr("Export Selected"),
            tr("Export the selected filmstrip frames using the settings below"),
        ),
        "all": (
            tr("Roll"),
            tr("Export Roll"),
            tr("Export every visible frame using the settings below"),
        ),
    }

    _CONTACT_SHEET_TIP = tr("Lay every visible frame out as film strips on photographic paper, then export the sheet")

    # Only the current-frame scope has a binding; the others fall through to the plain tooltip.
    _EXPORT_SCOPE_SHORTCUTS = {"current": "export"}

    # The two "all visible" scopes, current against saved per-frame settings, collapsed into
    # one when per-frame export settings were retired.
    _RETIRED_EXPORT_SCOPES = {"all_current": "all", "all_saved": "all"}

    _PRESET_SCOPES = {
        "current": (
            tr("Frame"),
            tr("Export Presets"),
            tr("Export the current frame with every enabled preset"),
        ),
        "selected": (
            tr("Selected"),
            tr("Export Presets (Selected)"),
            tr("Export the selected filmstrip frames with every enabled preset"),
        ),
        "all": (
            tr("Roll"),
            tr("Export Presets (Roll)"),
            tr("Export every visible frame with every enabled preset"),
        ),
    }

    def _build_scope_menu(self, scopes: dict, on_select) -> tuple[QMenu, dict]:
        """Checkable, exclusive scope menu for a sticky split button."""
        menu = QMenu(self)
        group = QActionGroup(menu)
        group.setExclusive(True)
        actions = {}
        for key, (label, _btn_label, tooltip) in scopes.items():
            act = menu.addAction(label)
            act.setCheckable(True)
            act.setToolTip(tooltip)
            act.triggered.connect(lambda _checked=False, k=key: on_select(k))
            group.addAction(act)
            actions[key] = act
        return menu, actions

    def _add_export_section(self) -> None:
        """Primary Export action beside what it will write: the menu arrow selects the sticky scope."""
        menu, self._export_scope_actions = self._build_scope_menu(self._EXPORT_SCOPES, self._set_export_scope)
        # An action, not a scope: it opens its dialog and leaves the button's scope as it is.
        menu.addSeparator()
        self.contact_sheet_action = menu.addAction(tr("Contact Sheet…"))
        self.contact_sheet_action.setToolTip(wrap_tooltip(self._CONTACT_SHEET_TIP))
        menu.setToolTipsVisible(True)
        self._export_menu = menu

        container, self.export_main_btn, self.export_menu_btn = make_split_button(tr("Export"), "ph.export", menu, primary=True)
        self.export_menu_btn.setToolTip(tr("Choose what the Export button does, or make a contact sheet"))
        self.export_summary = hint_label("")
        self.export_summary.tip_as_written = True  # it names a folder
        # A long folder name must not set the panel's least width.
        self.export_summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        content = QWidget()
        content.setObjectName("collapsible_content_body")
        row = QHBoxLayout(content)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(THEME.space_xl)
        row.addWidget(self.export_summary, 1)
        row.addWidget(container, 1)
        self.layout.addWidget(above_pages(headless_card(content)))

        saved = self.controller.session.repo.get_global_setting("export_scope", "current")
        saved = self._RETIRED_EXPORT_SCOPES.get(saved, saved)
        self._set_export_scope(saved if saved in self._EXPORT_SCOPES else "current", persist=False)

    def _set_export_scope(self, key: str, persist: bool = True) -> None:
        self._export_scope = key
        _label, btn_label, tooltip = self._EXPORT_SCOPES[key]
        self._export_scope_actions[key].setChecked(True)
        self.export_main_btn.setText(icon_text(btn_label))
        self.export_main_btn.setToolTip(tooltip_with_shortcut(tooltip, self._EXPORT_SCOPE_SHORTCUTS.get(key)))
        if persist:
            self.controller.session.repo.save_global_setting("export_scope", key)
            self._refresh_export_summary()

    def _scope_files(self) -> list[dict]:
        """The frames the Export button writes in the current scope."""
        files = self.state.uploaded_files
        if self._export_scope == "current":
            current = [f for f in files if f.get("hash") == self.state.current_file_hash][:1]
            return current or [{"path": self.state.current_file_path}]
        if self._export_scope == "selected":
            indices = [i for i in self.state.selected_indices if 0 <= i < len(files)]
        else:
            indices = self.controller.session.asset_model.visible_actual_indices_ordered()
        return [files[i] for i in indices if not files[i].get("excluded")]

    def _refresh_export_summary(self) -> None:
        """What a click on Export writes: how many frames, in which file type and color space, and where."""
        if not self.state.current_file_path:
            self.export_summary.setText(tr("Open a frame to export it."))
            self.export_summary.setToolTip("")
            return
        if self._export_scope == "current":
            conf = self.controller.recipe_export_config()
        else:
            conf = replace(self.state.config.export, icc_output_path=self.state.icc_output_path)
        files = self._scope_files()
        parts = [f'<span style="color: {THEME.text_primary}">{count_of(len(files), "frame")}</span>']
        if self.state.linear_output:
            parts += [tr("Linear"), choice_label(ExportFormat.JXL if self.state.linear_format == "jxl" else ExportFormat.TIFF)]
        else:
            if self.state.flat_output:
                parts.append(tr("Flat"))
                conf = flat_export_config(conf)
            quality = f" {conf.jpeg_quality}" if conf.export_fmt == ExportFormat.JPEG else ""
            parts.append(choice_label(conf.export_fmt) + quality)
            profile = conf.icc_output_path
            parts.append(escape(os.path.splitext(os.path.basename(profile))[0]) if profile else choice_label(conf.export_color_space))
        lines = ["  ·  ".join(parts)]
        rule = SimpleNamespace(output_mode=conf.output_mode, output_subfolder=conf.output_subfolder, output_path=conf.export_path)
        # Export asks for a folder when an absolute path names none.
        asks = conf.output_mode == ExportPresetOutputMode.ABSOLUTE and is_unset_output_path(conf.export_path)
        folders = [] if asks else sorted({resolve_output_dir(f["path"], rule) for f in files})
        if folders:
            where = os.path.join(*Path(folders[0]).parts[-2:]) if len(folders) == 1 else count_of(len(folders), "folder")
            lines.append(tr("Saves to {folder}", folder=f'<span style="color: {THEME.text_primary}">{escape(where)}</span>'))
        self.export_summary.setText("<br>".join(lines))
        self.export_summary.setToolTip("\n".join(folders))

    def _on_profile_picked(self) -> None:
        """The photo on screen follows the profile, so it skips the pause meant for typing."""
        if self.update_timer.isActive():
            self._flush_export_settings()

    def _flush_export_settings(self) -> None:
        """Stop the debounce timer and write the form into state immediately."""
        self.update_timer.stop()
        self._persist_all_export_settings()

    def _on_export_clicked(self) -> None:
        self._flush_export_settings()
        if self.state.linear_output:
            if self._export_scope == "current":
                self.controller.request_linear_output_export()
            else:
                self.controller.request_linear_output_export(files=self._scope_files())
            return
        scope = self._export_scope
        if scope == "selected":
            self.controller.request_export_selected()
        elif scope == "all":
            self.controller.request_batch_export()
        else:
            self.controller.request_export()

    def _set_preset_scope(self, key: str, persist: bool = True) -> None:
        self._preset_scope = key
        _label, btn_label, tooltip = self._PRESET_SCOPES[key]
        self._preset_scope_actions[key].setChecked(True)
        self.export_presets_btn.setText(icon_text(btn_label))
        self.export_presets_btn.setToolTip(tooltip)
        if persist:
            self.controller.session.repo.save_global_setting("preset_export_scope", key)

    def _on_export_presets_clicked(self) -> None:
        self._flush_export_settings()
        scope = self._preset_scope
        if scope == "selected":
            self.controller.request_preset_export_selected()
        elif scope == "all":
            self.controller.request_preset_batch_export()
        else:
            self.controller.request_preset_export()

    def _rebuild_preset_rows(self) -> None:
        for btn in self._preset_toggles:
            self._presets_inner.removeWidget(btn)
            btn.deleteLater()
        self._preset_toggles.clear()

        presets = self.state.export_presets
        self._no_presets_label.setVisible(not presets)

        for i, preset in enumerate(presets):
            btn = self._small_toggle(
                "ph.cards", preset_display_name(preset), preset.enabled, tr("Export with this preset"), align_left=True
            )
            btn.toggled.connect(lambda checked, idx=i: self._on_preset_toggled(idx, checked))
            btn.setEnabled(not self.state.linear_output)
            self._presets_inner.addWidget(btn)
            self._preset_toggles.append(btn)

    def _on_preset_toggled(self, idx: int, checked: bool) -> None:
        presets = self.state.export_presets
        if 0 <= idx < len(presets):
            presets[idx].enabled = checked
            self.controller.session.save_export_presets()

    def _open_presets_dialog(self) -> None:
        from negpy.desktop.view.widgets.export_presets_dialog import ExportPresetsDialog

        dlg = ExportPresetsDialog(self.state.export_presets, parent=self, repo=self.controller.session.repo)
        dlg.presets_changed.connect(self._on_presets_changed)
        dlg.exec()

    def _on_presets_changed(self, presets: list) -> None:
        self.state.export_presets = presets
        self.controller.session.save_export_presets()
        self._rebuild_preset_rows()

    def _config_to_form_values(self) -> dict:
        """Build the form's value dict from the export config + ICC AppState."""
        conf = self.state.config.export
        return {
            "export_fmt": conf.export_fmt,
            "export_bit_depth": conf.export_bit_depth,
            "jpeg_quality": conf.jpeg_quality,
            "jpeg_progressive": conf.jpeg_progressive,
            "tiff_compression": conf.tiff_compression,
            "png_compress_level": conf.png_compress_level,
            "jxl_lossless": conf.jxl_lossless,
            "jxl_distance": conf.jxl_distance,
            "jxl_effort": conf.jxl_effort,
            "webp_quality": conf.webp_quality,
            "webp_lossless": conf.webp_lossless,
            "webp_method": conf.webp_method,
            "export_resolution_mode": conf.export_resolution_mode,
            "paper_aspect_ratio": conf.paper_aspect_ratio,
            "export_print_size": conf.export_print_size,
            "export_dpi": conf.export_dpi,
            "export_target_long_edge_px": conf.export_target_long_edge_px,
            "output_mode": conf.output_mode,
            "output_subfolder": conf.output_subfolder,
            "output_path": conf.export_path,
            "filename_pattern": conf.filename_pattern,
            "overwrite": conf.overwrite,
            "export_color_space": conf.export_color_space,
            "icc_input_path": self.state.icc_input_path,
            "icc_output_path": self.state.icc_output_path,
        }

    def _persist_all_export_settings(self) -> None:
        """Collects all UI values and performs a single debounced config update."""
        vals = self.form.values()
        proof_before = self.controller.proof_profiles()
        input_before = self.state.icc_input_path

        # ICC paths live in AppState (injected at export time), not the config.
        self.state.icc_input_path = vals["icc_input_path"]
        self.state.icc_output_path = vals["icc_output_path"]
        self.controller.session.save_icc_prefs()

        self.update_config_section(
            "export",
            persist=True,
            render=True,
            export_fmt=vals["export_fmt"],
            export_bit_depth=vals["export_bit_depth"],
            jpeg_quality=vals["jpeg_quality"],
            jpeg_progressive=vals["jpeg_progressive"],
            tiff_compression=vals["tiff_compression"],
            png_compress_level=vals["png_compress_level"],
            jxl_lossless=vals["jxl_lossless"],
            jxl_distance=vals["jxl_distance"],
            jxl_effort=vals["jxl_effort"],
            webp_quality=vals["webp_quality"],
            webp_lossless=vals["webp_lossless"],
            webp_method=vals["webp_method"],
            export_color_space=vals["export_color_space"],
            paper_aspect_ratio=vals["paper_aspect_ratio"],
            export_resolution_mode=vals["export_resolution_mode"],
            export_print_size=vals["export_print_size"],
            export_dpi=vals["export_dpi"],
            export_target_long_edge_px=vals["export_target_long_edge_px"],
            output_mode=vals["output_mode"],
            output_subfolder=vals["output_subfolder"],
            export_path=vals["output_path"],
            filename_pattern=vals["filename_pattern"],
            overwrite=vals["overwrite"],
            export_sidecars_enabled=self.sidecars_enabled_btn.isChecked(),
        )
        # Until a proof profile is picked, the proof follows the export profile. An Input ICC
        # also moves the rendered pixels, so a change to it waits for the render.
        if self.state.icc_input_path == input_before and self.controller.proof_profiles() != proof_before:
            self.controller.repaint_display()

    def _on_display_changed(self, index: int) -> None:
        self.controller.set_monitor_override(self.display_map[index])

    def _refresh_display_info(self) -> None:
        """Update the 'As detected' label with the live detected monitor profile.

        When detection fails (no profile), warn in red prompting a manual pick.
        """
        from negpy.infrastructure.display.color_mgmt import profile_description

        detected = self.state.monitor_icc_detected_bytes
        desc = profile_description(detected)
        self.display_combo.setItemText(0, tr("As detected ({profile})", profile=desc))
        if detected is None:
            self.display_detected_label.setText(tr("Auto-detection failed. Select your monitor's color space above."))
            set_hint_kind(self.display_detected_label, "error")
        else:
            self.display_detected_label.setText(tr("Detected: {desc}", desc=desc))
            set_hint_kind(self.display_detected_label, "muted")

    def _refresh_proof_mismatch_warning(self) -> None:
        """Show a hint when the preview cannot be trusted to predict the exported colors:
        either nothing is being proofed, or the proof is aimed at a different profile than
        the export writes, which is a deliberate set-up rather than a mistake."""
        from negpy.infrastructure.display.color_spaces import WORKING_COLOR_SPACE

        vals = self.form.values()
        export_cs = vals["export_color_space"]
        retargets = bool(vals["icc_output_path"]) or export_cs not in (ColorSpace.SAME_AS_SOURCE.value, WORKING_COLOR_SPACE)
        if not self.soft_proof_btn.isChecked():
            self.proof_mismatch_label.setText(tr("Soft proof is off, so the preview does not show the export's color clipping"))
            self.proof_mismatch_label.setVisible(retargets)
            return
        detached = bool(self.state.proof_icc_path)
        self.proof_mismatch_label.setText(tr("Proofing a different profile than the export writes"))
        self.proof_mismatch_label.setVisible(detached)

    def _refresh_export_enabled(self) -> None:
        """Disable the Export action with no photo open, or when the current format/color-space
        pairing can't be encoded (JPEG XL only tags a subset of color spaces)."""
        self._refresh_export_summary()
        has_photo = bool(self.state.current_file_path)
        # The menu also opens Contact Sheet, which a format that blocks Export does not touch.
        self.export_menu_btn.setEnabled(has_photo)
        linear_on = self.state.linear_output
        if linear_on:
            from negpy.services.export.linear_output import is_linear_output_supported

            path = self.state.current_file_path or ""
            supported = bool(path) and is_linear_output_supported(path)
            self.export_main_btn.setEnabled(supported)
            if hasattr(self, "linear_expansion_row"):
                self._refresh_linear_expansion_combo()
        else:
            blocked = self.form.is_export_blocked()
            if self._launch_recipe() is not None:
                conf = self.controller.recipe_export_config()
                blocked = not self.state.flat_output and export_blocked(conf.export_fmt, conf.export_color_space)
            self.export_main_btn.setEnabled(has_photo and not blocked)

    def sync_ui(self) -> None:
        conf = self.state.config.export
        self.block_signals(True)
        try:
            # A pending debounce means the form is newer than the config; the persist re-syncs.
            if not self.update_timer.isActive():
                self.form.load(self._config_to_form_values())
            self.form.set_source_space(self.state.source_cs)
            self._sync_proof_controls()
            override = self.state.monitor_profile_override
            self.display_combo.setCurrentText(override if override in self.display_spaces else tr("As detected"))
            self._refresh_display_info()
            self.sidecars_enabled_btn.setChecked(conf.export_sidecars_enabled)
            self.bake_on_export_btn.setChecked(self.state.bake_on_export)
            self.printing_notes_preview_btn.setChecked(self.state.printing_notes)
            self.intent_btn.setCurrentIndex(self._state_intent())
            self.flat_peek_btn.setChecked(self.state.flat_peek)
            self.linear_wb_btn.setChecked(self.state.linear_apply_wb)
            self.linear_flatfield_btn.setChecked(self.state.linear_apply_flatfield)
            self.linear_sensor_btn.setChecked(self.state.linear_apply_sensor)
            self.linear_lens_btn.setChecked(self.state.linear_apply_lens)
            self.linear_ice_btn.setChecked(self.state.linear_apply_ice)
            self._refresh_linear_gamma_combo()
        finally:
            self.block_signals(False)

        self._sync_flat_enabled()

        self._refresh_proof_mismatch_warning()
        self._refresh_export_enabled()
        self._rebuild_preset_rows()

    def block_signals(self, blocked: bool) -> None:
        widgets = [
            self.soft_proof_btn,
            self.proof_condition_combo,
            self.proof_profile_combo,
            self.proof_intent_combo,
            self.proof_bpc_btn,
            self.proof_paper_white_btn,
            self.proof_ink_black_btn,
            self.proof_gamut_btn,
            self.proof_scopes_btn,
            self.display_combo,
            self.sidecars_enabled_btn,
            self.bake_on_export_btn,
            self.flat_peek_btn,
            self.printing_notes_preview_btn,
            self.linear_wb_btn,
            self.linear_flatfield_btn,
            self.linear_sensor_btn,
            self.linear_lens_btn,
            self.linear_ice_btn,
            self.linear_gamma_combo,
        ]
        for w in widgets:
            w.blockSignals(blocked)
        self.intent_btn.blockSignals(blocked)
