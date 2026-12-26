"""Quick Process: one-click looks and the condensed editing controls for the current frame.

The cards hold the most-used controls from Crop, Exposure, Correct and Finish. Film-stock cards
are a look layer: they replace the tone/paper/filtration/lab/toning rows and leave Film Mode,
decode, crop, metering flags and sharpening alone. Saved Quick Process presets carry the same
look rows plus the crop, metering and finishing controls the cards expose.
"""

from __future__ import annotations

import os

from PyQt6.QtCore import Qt, QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QDialog,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from negpy.desktop.controller import AppController
from negpy.desktop.session import ToolMode
from negpy.desktop.settings_catalog import (
    CATALOG,
    QUICK_LOOK_ROWS,
    QUICK_RECIPE_ROWS,
    preset_config,
    preset_summary,
    rows_for_keys,
    selected_flat_dict,
)
from negpy.desktop.view.sidebar.base import BaseSidebar
from negpy.desktop.view.styles.templates import (
    add_choice_items,
    box_toggle,
    clearable_tool_toggle,
    field_row,
    header_row,
    hint_label,
    labeled_action,
    section_subheader,
    select_choice,
    wrap_tooltip,
)
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.collapsible import make_section
from negpy.desktop.view.widgets.crop_templates import instagram_crop_button
from negpy.desktop.view.widgets.granular_settings_dialog import GranularSettingsDialog
from negpy.desktop.view.widgets.sliders import CompactSlider, SliderGroup, align_slider_columns, clone_slider
from negpy.desktop.view.widgets.step_combo import StepCombo
from negpy.domain.models import CROP_RATIO_CHOICES, canonical_crop_ratio
from negpy.features.exposure.papers import DEFAULT_PROFILE_KEY, profiles_for_mode
from negpy.features.geometry.logic import has_manual_crop
from negpy.features.hdr.models import hdr_active
from negpy.features.process.models import ProcessMode
from negpy.features.process.path import is_mono
from negpy.kernel.system.config import DEFAULT_WORKSPACE_CONFIG
from negpy.kernel.system.i18n import tr
from negpy.services.assets.film_looks import FILM_LOOKS, FilmLook, build_look_config
from negpy.services.assets.presets import Presets, is_valid_preset_name
from negpy.services.assets.resolve_roundtrip import (
    receive_denoised,
    roundtrip_dir,
    roundtrip_input_path,
    roundtrip_root,
)

_QUICK_RECIPE_IDS = frozenset(row.id for row in QUICK_RECIPE_ROWS)

_CARD_QSS = f"""
QPushButton#quickLookCard {{
    background-color: {THEME.bg_card};
    border: 1px solid {THEME.border_input};
    border-radius: {THEME.radius_md}px;
    padding: 0px;
    text-align: left;
}}
QPushButton#quickLookCard:hover {{
    background-color: {THEME.bg_hover};
    border: 1px solid {THEME.border_hover};
}}
QPushButton#quickLookCard:pressed {{
    background-color: {THEME.bg_selected};
}}
QPushButton#quickLookCard:focus {{
    border: 1px solid {THEME.border_focus};
}}
"""


class _LookCard(QPushButton):
    """A two-line clickable card. The labels are mouse-transparent so the button owns the click."""

    def __init__(self, title: str, subtitle: str, tooltip: str, parent=None):
        super().__init__(parent)
        self.setObjectName("quickLookCard")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName(title)
        self.setToolTip(wrap_tooltip(tooltip))
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.setMinimumHeight(64)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(THEME.space_lg, THEME.space_lg, THEME.space_lg, THEME.space_lg)
        layout.setSpacing(THEME.space_xs)
        self.title_label = QLabel(title, self)
        self.title_label.setWordWrap(True)
        self.title_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.title_label.setStyleSheet(
            f"color: {THEME.text_primary}; font-size: {THEME.font_size_base}px; font-weight: {THEME.weight_semibold};"
        )
        layout.addWidget(self.title_label)
        if subtitle:
            self.subtitle_label = QLabel(subtitle, self)
            self.subtitle_label.setWordWrap(True)
            self.subtitle_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            self.subtitle_label.setStyleSheet(f"color: {THEME.text_hint}; font-size: {THEME.font_size_small}px;")
            layout.addWidget(self.subtitle_label)


class QuickProcessSidebar(BaseSidebar):
    """Condensed editing controls, saved recipes and film looks for the current frame."""

    def __init__(self, controller: AppController, controls):
        self.controls = controls
        self._quick_sliders: list[tuple[CompactSlider, object]] = []
        self.quick_cards = []
        self._resolve_status_hash = ""
        super().__init__(controller)
        self._apply_cards()

    def _init_ui(self) -> None:
        self.setObjectName("quickProcessPage")
        self.layout.setContentsMargins(THEME.space_lg, THEME.space_lg, THEME.space_lg, THEME.space_2xl)
        self.layout.setSpacing(THEME.space_xl)

        title = QLabel(tr("Quick Process"))
        title.setWordWrap(True)
        title.setStyleSheet(f"font-size: {THEME.font_size_title}px; font-weight: {THEME.weight_semibold}; color: {THEME.text_primary};")
        self.layout.addWidget(title)
        self.layout.addWidget(hint_label(tr("Crop, expose, correct and finish here, or start from a saved preset or film look.")))

        self._build_quick_controls()

        self.save_btn = labeled_action("fa5s.save", tr("Save…"), tr("Save the current settings as a preset"))
        self.save_btn.clicked.connect(self._save_current)
        self.layout.addLayout(header_row(section_subheader(tr("Presets")), self.save_btn))

        self.presets_grid = QGridLayout()
        self.presets_grid.setContentsMargins(0, 0, 0, 0)
        self.presets_grid.setHorizontalSpacing(THEME.space_md)
        self.presets_grid.setVerticalSpacing(THEME.space_md)
        self.presets_grid.setColumnStretch(0, 1)
        self.presets_grid.setColumnStretch(1, 1)
        self.layout.addLayout(self.presets_grid)
        self.presets_empty = hint_label(tr("No saved presets. Save the current settings to create one."))
        self.presets_empty.setVisible(False)
        self.layout.addWidget(self.presets_empty)

        self.layout.addWidget(section_subheader(tr("Film Looks")))
        self.layout.addWidget(hint_label(tr("Approximate film stock looks.")))
        self.looks_grid = QGridLayout()
        self.looks_grid.setContentsMargins(0, 0, 0, 0)
        self.looks_grid.setHorizontalSpacing(THEME.space_md)
        self.looks_grid.setVerticalSpacing(THEME.space_md)
        self.looks_grid.setColumnStretch(0, 1)
        self.looks_grid.setColumnStretch(1, 1)
        self.layout.addLayout(self.looks_grid)

        for index, look in enumerate(FILM_LOOKS):
            card = _LookCard(look.name, look.subtitle, f"{look.name}: {look.subtitle}")
            card.clicked.connect(lambda _checked=False, chosen=look: self._apply_look(chosen))
            self.looks_grid.addWidget(card, index // 2, index % 2)

        self.layout.addStretch(1)
        self.sync_ui()

    def _connect_signals(self) -> None:
        preview_loaded = getattr(self.controller, "preview_loaded", None)
        if preview_loaded is not None:
            preview_loaded.connect(self._sync_save_enabled)
        load_failed = getattr(self.controller, "load_failed", None)
        if load_failed is not None:
            load_failed.connect(self._sync_save_enabled)
        tool_sync = getattr(self.controller, "tool_sync_requested", None)
        if tool_sync is not None:
            tool_sync.connect(self.sync_ui)
        image_updated = getattr(self.controller, "image_updated", None)
        if image_updated is not None:
            image_updated.connect(self.sync_ui)
        if self.controls is not None:
            self.controls.modified_synced.connect(self.sync_ui)

    def _apply_cards(self) -> None:
        self.setStyleSheet(_CARD_QSS)

    def _sync_save_enabled(self, *_args) -> None:
        self.save_btn.setEnabled(bool(self.state.current_file_hash))
        self._sync_resolve_buttons()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.refresh()
        self.sync_ui()

    def refresh(self) -> None:
        """Reload saved presets (they are files) and the current frame's action state."""
        self.save_btn.setEnabled(bool(self.state.current_file_hash))
        self._sync_resolve_buttons()
        self._refresh_presets()

    # ------------------------------------------------------------------ quick controls

    def _build_quick_controls(self) -> None:
        self._add_quick_card(tr("Crop"), "quick_crop", "fa5s.crop-alt", self._crop_content())
        self._add_quick_card(tr("Exposure"), "quick_exposure", "mdi6.brightness-6", self._exposure_content())
        self._add_quick_card(tr("Correct"), "quick_correct", "fa5s.palette", self._correct_content())
        self._add_quick_card(tr("Finish"), "quick_finish", "fa5s.paint-brush", self._finish_content())
        self._add_quick_card(tr("Resolve AI"), "quick_resolve", "fa5s.film", self._resolve_content())

    def _add_quick_card(self, title: str, key: str, icon_name: str, content: QWidget) -> None:
        section = make_section(self.controller.session.repo, title, key, content, icon_name, default_expanded=True)
        self.layout.addWidget(section)
        self.quick_cards.append(section)

    @staticmethod
    def _content() -> tuple[QWidget, QVBoxLayout]:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(THEME.space_sm)
        return widget, layout

    def _mirror(self, source, label: str | None = None):
        clone = clone_slider(source)
        if label:
            clone.label.setText(label)
        clone.valueChanged.connect(lambda v, src=source: src.mirror_value(v, commit=False))
        clone.valueCommitted.connect(lambda v, src=source: src.mirror_value(v, commit=True))
        self._quick_sliders.append((clone, source))
        return clone

    def _crop_content(self) -> QWidget:
        widget, layout = self._content()
        conf = self.state.config.geometry

        self.draw_btn = clearable_tool_toggle(
            "fa5s.crop-alt",
            tr("Draw"),
            tr("Draw the crop on the picture."),
            tr("Clear the crop you drew."),
        )
        self.auto_crop_btn = self._small_toggle(
            "fa5s.magic",
            tr("Auto Crop"),
            conf.crop_from_auto,
            tr("Auto Crop: find the edges of the picture and crop to them."),
        )
        self.draw_btn.toggled.connect(self._on_draw_toggled)
        self.draw_btn.clear_btn.clicked.connect(self.controller.reset_crop)
        self.auto_crop_btn.toggled.connect(self._on_auto_crop_toggled)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(THEME.space_md)
        row.addWidget(self.draw_btn, 1)
        row.addWidget(self.auto_crop_btn, 1)
        layout.addLayout(row)

        self.ratio_combo = StepCombo()
        add_choice_items(self.ratio_combo, [ratio.value for ratio in CROP_RATIO_CHOICES])
        select_choice(self.ratio_combo, canonical_crop_ratio(conf.autocrop_ratio))
        self.ratio_combo.setPlaceholderText(tr("Select Ratio…"))
        self.ratio_combo.setToolTip(wrap_tooltip(tr("Shape of the crop, for Auto Crop and the crop tool.")))
        self.ratio_combo.currentIndexChanged.connect(self._on_crop_ratio_changed)
        self.detect_ratio_btn = self._icon_action("fa5s.crosshairs", tr("Detect closest aspect ratio from the film frame"))
        self.detect_ratio_btn.clicked.connect(self.controller.detect_aspect_ratio)
        layout.addLayout(field_row(tr("Ratio"), self.ratio_combo, self.detect_ratio_btn))
        self.instagram_btn = instagram_crop_button(self.controller)
        layout.addWidget(self.instagram_btn)

        self.crop_offset_slider = self._mirror(self.controls.autocrop_sidebar.offset_slider)
        self.fine_rot_slider = self._mirror(self.controls.geometry_sidebar.fine_rot_slider)
        layout.addWidget(self.crop_offset_slider)
        layout.addWidget(self.fine_rot_slider)
        align_slider_columns(widget)
        return widget

    def _exposure_content(self) -> QWidget:
        widget, layout = self._content()
        conf = self.state.config.exposure

        self.auto_density_btn = box_toggle(
            tr("Auto Density"),
            conf.auto_exposure,
            tr("Sets the brightness of each frame for you, so the frames of a roll print alike."),
        )
        self.auto_grade_btn = box_toggle(
            tr("Auto Grade"),
            conf.auto_normalize_contrast,
            tr("Sets the contrast of each frame for you, so contrasty and flat negatives both print well."),
        )
        self.auto_density_btn.toggled.connect(self._on_auto_density_toggled)
        self.auto_grade_btn.toggled.connect(self._on_auto_grade_toggled)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(THEME.space_xl)
        row.addWidget(self.auto_density_btn)
        row.addWidget(self.auto_grade_btn)
        row.addStretch(1)
        layout.addLayout(row)

        self.density_slider = self._mirror(self.controls.tone_sidebar.density_slider)
        self.grade_slider = self._mirror(self.controls.tone_sidebar.grade_slider)
        self.shadow_density_slider = self._mirror(self.controls.tone_sidebar.shadow_density_slider)
        self.highlight_density_slider = self._mirror(self.controls.tone_sidebar.highlight_density_slider)
        layout.addWidget(self.density_slider)
        layout.addWidget(self.grade_slider)
        layout.addWidget(self.shadow_density_slider)
        layout.addWidget(self.highlight_density_slider)
        align_slider_columns(widget)
        return widget

    def _correct_content(self) -> QWidget:
        widget, layout = self._content()
        conf = self.state.config.exposure
        default = DEFAULT_WORKSPACE_CONFIG.exposure

        self.paper_combo = StepCombo()
        self.paper_combo.setToolTip(
            wrap_tooltip(tr("The paper the picture prints on, which sets the contrast curve and, on color paper, the colors."))
        )
        self.paper_combo.currentIndexChanged.connect(self._on_paper_changed)
        paper_row = field_row(tr("Print Stock"), self.paper_combo)
        self.paper_label = paper_row.itemAt(0).widget()
        layout.addLayout(paper_row)

        self.cast_removal_slider = self._mirror(self.controls.color_sidebar.cast_removal_slider)
        self.chroma_slider = self._mirror(self.controls.lab_sidebar.saturation_slider)
        layout.addWidget(self.cast_removal_slider)
        layout.addWidget(self.chroma_slider)

        self.cyan_slider = CompactSlider(tr("Cyan"), -1.0, 1.0, default.wb_cyan, value=conf.wb_cyan, has_neutral=True)
        self.magenta_slider = CompactSlider(tr("Magenta"), -1.0, 1.0, default.wb_magenta, value=conf.wb_magenta, has_neutral=True)
        self.yellow_slider = CompactSlider(tr("Yellow"), -1.0, 1.0, default.wb_yellow, value=conf.wb_yellow, has_neutral=True)
        for slider, field in (
            (self.cyan_slider, "wb_cyan"),
            (self.magenta_slider, "wb_magenta"),
            (self.yellow_slider, "wb_yellow"),
        ):
            slider.valueChanged.connect(
                lambda v, f=field: self.update_config_section("exposure", render=True, persist=False, readback_metrics=False, **{f: v})
            )
            slider.valueCommitted.connect(
                lambda v, f=field: self.update_config_section("exposure", render=True, persist=True, readback_metrics=True, **{f: v})
            )
        self.cmy_group = SliderGroup(self.cyan_slider, self.magenta_slider, self.yellow_slider)
        layout.addWidget(self.cmy_group)
        align_slider_columns(widget)
        return widget

    def _finish_content(self) -> QWidget:
        widget, layout = self._content()
        self.vignette_burn_slider = self._mirror(self.controls.finish_sidebar.vignette_burn_slider, tr("Vignette Burn"))
        self.vignette_size_slider = self._mirror(self.controls.finish_sidebar.vignette_size_slider, tr("Vignette Size"))
        self.vignette_roundness_slider = self._mirror(self.controls.finish_sidebar.vignette_roundness_slider, tr("Vignette Roundness"))
        self.border_width_slider = self._mirror(self.controls.finish_sidebar.border_slider, tr("Border Width"))
        layout.addWidget(self.vignette_burn_slider)
        layout.addWidget(self.vignette_size_slider)
        layout.addWidget(self.vignette_roundness_slider)
        layout.addWidget(self.border_width_slider)
        align_slider_columns(widget)
        return widget

    def _resolve_content(self) -> QWidget:
        widget, layout = self._content()
        layout.addWidget(
            hint_label(
                tr("Send a full-resolution TIFF to Resolve for AI UltraNR, then bring the exported TIFF back. Requires Resolve Studio.")
            )
        )
        self.resolve_send_btn = self._labeled_action(
            "fa5s.paper-plane",
            tr("Send to Resolve"),
            tr("Render this frame and add it to the current Resolve project."),
        )
        self.resolve_receive_btn = self._labeled_action(
            "fa5s.file-download",
            tr("Bring Back…"),
            tr("Copy the TIFF exported from Resolve."),
        )
        self.resolve_folder_btn = self._icon_action("fa5s.folder-open", tr("Show the round-trip folder"))
        self.resolve_send_btn.clicked.connect(self.controller.request_resolve_roundtrip)
        self.resolve_receive_btn.clicked.connect(self._bring_back_from_resolve)
        self.resolve_folder_btn.clicked.connect(self._open_roundtrip_folder)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(THEME.space_sm)
        row.addWidget(self.resolve_send_btn, 1)
        row.addWidget(self.resolve_receive_btn, 1)
        row.addWidget(self.resolve_folder_btn, 0)
        layout.addLayout(row)
        self.resolve_status = hint_label("")
        self.resolve_status.setVisible(False)
        layout.addWidget(self.resolve_status)
        return widget

    def _sync_resolve_buttons(self) -> None:
        has_frame = bool(self.state.current_file_hash and self.state.current_file_path)
        self.resolve_send_btn.setEnabled(has_frame)
        self.resolve_receive_btn.setEnabled(has_frame)
        self.resolve_folder_btn.setEnabled(has_frame)
        if self._resolve_status_hash != (self.state.current_file_hash or ""):
            self._resolve_status_hash = self.state.current_file_hash or ""
            self.resolve_status.setText("")
            self.resolve_status.setVisible(False)

    def _bring_back_from_resolve(self) -> None:
        if not self.state.current_file_hash or not self.state.current_file_path:
            return
        folder = roundtrip_dir(self.state.current_file_hash)
        start = folder if os.path.isdir(folder) else roundtrip_root()
        if not os.path.isdir(start):
            start = os.path.dirname(self.state.current_file_path) or os.path.expanduser("~")
        selected, _ = QFileDialog.getOpenFileName(
            self,
            tr("Bring Back from Resolve"),
            start,
            tr("TIFF (*.tif *.tiff);;All files (*)"),
        )
        if not selected:
            return
        source = self.state.current_file_path
        if os.path.abspath(selected) in (
            os.path.abspath(source),
            os.path.abspath(roundtrip_input_path(self.state.current_file_hash, source)),
        ):
            QMessageBox.warning(
                self,
                tr("Resolve AI"),
                tr("Choose the Resolve-exported TIFF, not the NegPy input."),
            )
            return
        try:
            target = receive_denoised(selected, self.state.current_file_hash, source)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, tr("Resolve AI"), tr("Could not bring back the TIFF: {error}", error=exc))
            return
        name = os.path.basename(target)
        self.resolve_status.setText(tr("Brought back: {name}", name=name))
        self.resolve_status.setToolTip(target)
        self.resolve_status.setVisible(True)
        self.controller.set_status(tr("Brought back: {name}", name=name), 8000, kind="info")

    def _open_roundtrip_folder(self) -> None:
        if not self.state.current_file_hash:
            return
        folder = roundtrip_dir(self.state.current_file_hash)
        if not os.path.isdir(folder):
            folder = roundtrip_root()
        if not os.path.isdir(folder):
            self.resolve_status.setText(tr("No round-trip folder yet. Send this frame to Resolve first."))
            self.resolve_status.setVisible(True)
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(folder))

    def _on_draw_toggled(self, checked: bool) -> None:
        self.controller.set_active_tool(ToolMode.CROP_MANUAL if checked else ToolMode.NONE)

    def _on_auto_crop_toggled(self, checked: bool) -> None:
        if checked:
            self.controller.apply_auto_crop()
        else:
            self.controller.reset_crop()

    def _on_crop_ratio_changed(self, _index: int) -> None:
        self.controller.set_crop_ratio(self.ratio_combo.currentData())

    def _on_auto_density_toggled(self, checked: bool) -> None:
        self.update_config_section("exposure", render=True, persist=True, readback_metrics=True, auto_exposure=checked)

    def _on_auto_grade_toggled(self, checked: bool) -> None:
        self.update_config_section("exposure", render=True, persist=True, readback_metrics=True, auto_normalize_contrast=checked)

    def _on_paper_changed(self, _index: int) -> None:
        key = self.paper_combo.currentData()
        if key is None:
            return
        self.update_config_section("exposure", render=True, persist=True, readback_metrics=True, paper_profile=key)

    def _populate_paper_combo(self, mode: str) -> None:
        entries = [(tr(profile.label), key) for key, profile in profiles_for_mode(mode)]
        current = [(self.paper_combo.itemText(index), self.paper_combo.itemData(index)) for index in range(self.paper_combo.count())]
        if entries == current:
            return
        blocked = self.paper_combo.blockSignals(True)
        self.paper_combo.clear()
        for label, key in entries:
            self.paper_combo.addItem(label, key)
        self.paper_combo.blockSignals(blocked)

    def _sync_quick_controls(self) -> None:
        geo = self.state.config.geometry
        exp = self.state.config.exposure
        mode = self.state.config.process.process_mode
        blocked = (
            self.draw_btn,
            self.auto_crop_btn,
            self.ratio_combo,
            self.auto_density_btn,
            self.auto_grade_btn,
            self.paper_combo,
            self.cyan_slider,
            self.magenta_slider,
            self.yellow_slider,
        )
        for widget in blocked:
            widget.blockSignals(True)
        try:
            self.draw_btn.setChecked(self.state.active_tool == ToolMode.CROP_MANUAL)
            self.draw_btn.clear_btn.setVisible(has_manual_crop(geo))
            select_choice(self.ratio_combo, canonical_crop_ratio(geo.autocrop_ratio))
            self.auto_crop_btn.setChecked(geo.crop_from_auto)
            self.auto_crop_btn.edited_dot.set_active(geo.crop_from_auto)
            self.auto_density_btn.setChecked(exp.auto_exposure)
            self.auto_grade_btn.setChecked(exp.auto_normalize_contrast)
            self._populate_paper_combo(mode)
            index = self.paper_combo.findData(exp.paper_profile)
            if index < 0:
                index = self.paper_combo.findData(DEFAULT_PROFILE_KEY)
            self.paper_combo.setCurrentIndex(max(0, index))
            self.cyan_slider.setValue(exp.wb_cyan)
            self.magenta_slider.setValue(exp.wb_magenta)
            self.yellow_slider.setValue(exp.wb_yellow)
        finally:
            for widget in blocked:
                widget.blockSignals(False)

        merged = hdr_active(self.state.config.hdr)
        self.auto_density_btn.setEnabled(not merged)
        self.auto_grade_btn.setEnabled(not merged)
        paper_visible = mode != ProcessMode.E6
        self.paper_combo.setVisible(paper_visible)
        self.paper_label.setVisible(paper_visible)
        mono = is_mono(self.state.config.process)
        self.cast_removal_slider.setVisible(not mono)
        self.chroma_slider.setVisible(not mono)
        self.cmy_group.setVisible(not mono)

    def sync_ui(self) -> None:
        for clone, source in self._quick_sliders:
            if clone.default_value() != source.default_value():
                clone.set_default(source.default_value())
            clone.setValue(source.value())
            clone.setVisible(True)
            clone.setEnabled(source.isEnabled())
        self._sync_quick_controls()
        self._sync_resolve_buttons()

    # ------------------------------------------------------------------ presets and looks

    def _refresh_presets(self) -> None:
        while self.presets_grid.count():
            item = self.presets_grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        cards = []
        for name in sorted(Presets.list_presets()):
            data = Presets.load_preset(name)
            if not data:
                continue
            rows = self._rows_for_preset(data)
            if not rows:
                continue
            card = _LookCard(name, self._preset_sections(rows), preset_summary(data))
            card.clicked.connect(lambda _checked=False, preset=name: self._apply_preset(preset))
            cards.append(card)

        for index, card in enumerate(cards):
            self.presets_grid.addWidget(card, index // 2, index % 2)
        self.presets_empty.setVisible(not cards)

    def _rows_for_preset(self, data):
        return [row for row in rows_for_keys(data) if row.id in _QUICK_RECIPE_IDS]

    @staticmethod
    def _preset_sections(rows) -> str:
        selected_ids = {row.id for row in rows}
        titles = [title for title, catalog_rows in CATALOG if any(row.id in selected_ids for row in catalog_rows)]
        if len(titles) > 3:
            return " · ".join(tr(title) for title in titles[:3]) + "…"
        return " · ".join(tr(title) for title in titles)

    def _apply_preset(self, name: str) -> None:
        if not self.state.current_file_hash:
            return
        data = Presets.load_preset(name)
        if not data:
            return
        rows = self._rows_for_preset(data)
        if not rows:
            return
        if self.controller.session.apply_preset_fields(preset_config(data), rows, scope="current"):
            self.controller.request_render()

    def _apply_look(self, look: FilmLook) -> None:
        if not self.state.current_file_hash:
            return
        if self.controller.session.apply_preset_fields(build_look_config(look), QUICK_LOOK_ROWS, scope="current"):
            self.controller.request_render()

    def _save_current(self) -> None:
        if not self.state.current_file_hash:
            return
        dialog = GranularSettingsDialog(self, self.state.config, tr("current settings"), ask_name=True, repo=self.controller.session.repo)
        dialog.limit_to_rows(QUICK_RECIPE_ROWS)
        dialog.setWindowTitle(tr("Save Preset"))
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        name = dialog.name().strip()
        if not is_valid_preset_name(name):
            QMessageBox.warning(self, tr("Preset Name"), tr('A preset name cannot contain / \\ : * ? " < > | or start or end with a dot.'))
            return
        if Presets.exists(name):
            if (
                QMessageBox.question(self, tr("Replace Preset"), tr("A preset named '{name}' already exists. Replace it?", name=name))
                != QMessageBox.StandardButton.Yes
            ):
                return
        rows = dialog.selected()
        if not rows:
            return
        Presets.save_preset(name, selected_flat_dict(self.state.config, rows))
        self.refresh()
