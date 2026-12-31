from negpy.kernel.system.i18n import DARKROOM, LANGUAGES, tr
import os
from dataclasses import dataclass, fields

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QIcon, QPainter, QPixmap
from PyQt6.QtWidgets import (
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)
from photo_upright import MODELS

from negpy.desktop.controller import AppController
from negpy.desktop.view.styles.color_vision import PALETTES
from negpy.desktop.view.styles.templates import (
    field_label,
    hint_label,
    labeled_action,
    labeled_toggle,
    pin_dialog_default,
    section_subheader,
    set_hint_kind,
)
from negpy.desktop.view.styles.theme import DEFAULT_SCHEME, SCHEMES, THEME, ThemeConfig
from negpy.desktop.view.widgets.collapsible import CollapsibleSection
from negpy.desktop.view.widgets.control_names_dialog import names_choice, names_example
from negpy.desktop.view.widgets.dialog_geometry import remember_dialog_geometry
from negpy.desktop.view.widgets.model_download_dialog import ClipDownloadDialog, OrientDownloadDialog, WhiteDownloadDialog, megabytes
from negpy.desktop.view.widgets.step_combo import StepCombo
from negpy.domain.types import AppConfig
from negpy.infrastructure.gpu.device import GPUDevice
from negpy.kernel.system.config import APP_CONFIG
from negpy.kernel.system.memory import total_system_memory_bytes
from negpy.kernel.system.override import (
    PREVIEW_SIZE_DEFAULT,
    PREVIEW_SIZE_MAX,
    PREVIEW_SIZE_MIN,
    Machine,
    cache_entry_limit,
    load_or_create,
    toml_pinned_keys,
)
from negpy.features.geometry.orient import orient_model_available
from negpy.services.assets import semantic_model, white_model

UI_SCALES: tuple[int, ...] = (80, 90, 100, 110, 120, 150, 200)
SCHEME_LABELS: dict[str, str] = {DEFAULT_SCHEME: tr("Dark"), "gray": tr("Gray")}


@dataclass(frozen=True)
class NumberRow:
    key: str
    label: str
    minimum: int
    maximum: int
    step: int
    suffix: str
    hint: str
    tooltip: str
    # Stored in bytes, shown in MB. Nothing else needs a unit conversion.
    scale: int = 1


def row_recommendation(spec: "NumberRow", machine: Machine) -> int | None:
    """The safe setting for this machine in the row's shown units; None when unknown."""
    limit = cache_entry_limit(spec.key, machine, spec.scale)
    return None if limit is None else max(spec.minimum, limit)


def row_ceiling(spec: "NumberRow", machine: Machine) -> int:
    """The spin box maximum: what the whole of RAM holds, never below the row's static maximum."""
    limit = cache_entry_limit(spec.key, machine, spec.scale, share=1.0)
    return spec.maximum if limit is None else max(spec.maximum, limit)


# The GPU row first; the rest are the Preview group.
NUMBER_ROWS: tuple[NumberRow, ...] = (
    NumberRow(
        "max_texture_size",
        tr("GPU texture cap"),
        0,
        65536,
        1024,
        " px",
        tr("Largest image size the GPU loads at once. 0 uses this machine's default."),
        tr("The largest image size the GPU loads at once."),
    ),
    NumberRow(
        "preview_render_size",
        tr("Preview size"),
        PREVIEW_SIZE_MIN,
        PREVIEW_SIZE_MAX,
        128,
        " px",
        tr("Long edge of the small preview, which an edit shows first. Higher is slower and uses more VRAM."),
        tr("The long edge of the preview on the canvas."),
    ),
    NumberRow(
        "preview_cache_max_entries",
        tr("Preview cache"),
        1,
        64,
        1,
        tr(" photos"),
        tr("How many recently-viewed photos stay decoded in memory for instant navigation."),
        tr("How many recent photos stay decoded in memory."),
    ),
    NumberRow(
        "preview_cache_max_bytes",
        tr("Preview cache limit"),
        128,
        32768,
        128,
        " MB",
        tr("Memory ceiling for that cache."),
        tr("The most memory the preview cache can use."),
        scale=1024 * 1024,
    ),
    NumberRow(
        "preview_cache_max_full_res_entries",
        tr("Full-size buffers"),
        1,
        16,
        1,
        tr(" photos"),
        tr(
            "Full-size previews kept in memory; keeping the last one makes going back instant. The recommendation counts frames the size of the open one."
        ),
        tr("How many full-size previews stay in memory."),
    ),
    NumberRow(
        "render_memo_max_entries",
        tr("Rendered frames"),
        1,
        64,
        1,
        tr(" frames"),
        tr("Rendered frames held for navigating back with no re-render."),
        tr("How many rendered frames stay in memory for going back."),
    ),
)


def default_for(key: str) -> int:
    """The build's own value for a performance key, before any override or preference."""
    if key == "preview_render_size":
        return PREVIEW_SIZE_DEFAULT
    for f in fields(AppConfig):
        if f.name == key:
            return 0 if f.default is None else int(f.default)
    return 0


class PreferencesDialog(QDialog):
    """Every application-wide setting in one place.

    Each row writes as it changes. A row read at startup lights the restart hint instead.
    """

    def __init__(self, controller: AppController, parent=None, pinned_keys: set[str] | None = None):
        super().__init__(parent)
        self.controller = controller
        self.session = controller.session
        self.repo = self.session.repo
        self._window = parent
        self._gpu_available = GPUDevice.get().is_available
        self._pinned = _pinned_keys() if pinned_keys is None else pinned_keys
        self._spins: dict[str, QSpinBox] = {}
        self._hints: dict[str, QLabel] = {}
        self._total_ram = total_system_memory_bytes()
        w, h = self.session.state.original_res or (0, 0)
        self._frame_px = int(w) * int(h)

        self.setWindowTitle(tr("Preferences"))
        self.resize(700, 720)
        self._init_ui()
        remember_dialog_geometry(self, self.repo, "preferences")

    def _init_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(THEME.space_xl)

        intro = QLabel(tr("Settings for the whole application. Changes apply as you make them, except where a row says otherwise."))
        intro.setWordWrap(True)
        root.addWidget(intro)

        self._restart_hint = hint_label("", "warning")
        self._restart_hint.hide()
        root.addWidget(self._restart_hint)

        divider = QFrame()
        divider.setFrameShape(QFrame.Shape.HLine)
        divider.setStyleSheet(f"color: {THEME.border_color};")
        root.addWidget(divider)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        container = QWidget()
        sections = QVBoxLayout(container)
        sections.setContentsMargins(0, 0, 0, 0)
        sections.setSpacing(THEME.space_sm)

        for title, builder in (
            (tr("Interface"), self._build_interface),
            (tr("Canvas & Film Strip"), self._build_canvas),
            (tr("Frames & Edits"), self._build_frames),
            (tr("Performance"), self._build_performance),
            (tr("ML Models"), self._build_models),
        ):
            section = CollapsibleSection(title)
            section.set_content(builder())
            sections.addWidget(section)

        sections.addStretch()
        scroll.setWidget(container)
        root.addWidget(scroll, stretch=1)

        footer = QHBoxLayout()
        footer.addStretch()
        close_btn = QPushButton(tr("Close"))
        close_btn.clicked.connect(self.accept)
        footer.addWidget(close_btn)
        root.addLayout(footer)
        pin_dialog_default(close_btn, scope=self)

    def _grid(self) -> tuple[QWidget, QGridLayout]:
        host = QWidget()
        grid = QGridLayout(host)
        grid.setContentsMargins(THEME.space_xl, THEME.space_md, THEME.space_xl, THEME.space_md)
        grid.setHorizontalSpacing(THEME.space_xl)
        grid.setVerticalSpacing(THEME.space_md)
        grid.setColumnStretch(1, 1)
        return host, grid

    @staticmethod
    def _add_toggles(grid: QGridLayout, row: int, *toggles: QPushButton) -> None:
        """Toggles side by side across the row, two to a row."""
        line = QHBoxLayout()
        line.setSpacing(THEME.space_md)
        for toggle in toggles:
            line.addWidget(toggle, 1)
        grid.addLayout(line, row, 0, 1, 2)

    def _build_interface(self) -> QWidget:
        host, grid = self._grid()
        state = self.session.state
        row = 0

        self.language_combo = StepCombo.of(
            [tr(label) for _, label in LANGUAGES],
            tr("The language of the interface, applied when NegPy starts again."),
            [key for key, _ in LANGUAGES],
        )
        saved_language = self.repo.get_global_setting("ui_language", "system")
        self.language_combo.setCurrentIndex(max(0, self.language_combo.findData(saved_language)))
        self.language_combo.currentIndexChanged.connect(self._on_language_changed)
        grid.addWidget(field_label(tr("Language")), row, 0)
        grid.addWidget(self.language_combo, row, 1)
        row += 1

        self.names_choice = names_choice()
        self.names_choice.setCurrentIndex(max(0, self.names_choice.findData(self.repo.get_global_setting("ui_names", DARKROOM))))
        self.names_choice.currentChanged.connect(self._on_names_changed)
        grid.addWidget(field_label(tr("Control names")), row, 0)
        grid.addWidget(self.names_choice, row, 1)
        row += 1
        self.names_hint = hint_label(names_example(self.names_choice.currentData()))
        grid.addWidget(self.names_hint, row, 0, 1, 2)
        row += 1

        grid.addWidget(field_label(tr("UI scale")), row, 0)
        self.scale_combo = StepCombo()
        for pct in UI_SCALES:
            self.scale_combo.addItem(tr("{value}%", value=pct), pct / 100.0)
        current = float(self.repo.get_global_setting("ui_scale", 1.0) or 1.0)
        self.scale_combo.setCurrentIndex(min(range(len(UI_SCALES)), key=lambda i: abs(UI_SCALES[i] / 100.0 - current)))
        self.scale_combo.currentIndexChanged.connect(self._on_ui_scale_changed)
        self.scale_combo.setToolTip(tr("Scale the whole interface"))
        grid.addWidget(self.scale_combo, row, 1)
        row += 1

        grid.addWidget(field_label(tr("Color scheme")), row, 0)
        self.scheme_combo = StepCombo()
        for key, tokens in SCHEMES.items():
            face, edge = (tokens.get(name, getattr(ThemeConfig, name)) for name in ("bg_panel", "border_color"))
            self.scheme_combo.addItem(_swatch((face, edge, edge, face)), SCHEME_LABELS[key], key)
        self.scheme_combo.setCurrentIndex(
            max(self.scheme_combo.findData(self.repo.get_global_setting("ui_color_scheme", DEFAULT_SCHEME)), 0)
        )
        self.scheme_combo.setToolTip(tr("The colors of the panels and dialogs, applied when NegPy starts again."))
        self.scheme_combo.currentIndexChanged.connect(self._on_color_scheme_changed)
        grid.addWidget(self.scheme_combo, row, 1)
        row += 1

        grid.addWidget(field_label(tr("Color vision")), row, 0)
        self.vision_combo = StepCombo()
        for palette in PALETTES:
            self.vision_combo.addItem(_swatch((*palette.pair, *palette.dodge_burn)), palette.label, palette.key)
        self.vision_combo.setCurrentIndex(max(self.vision_combo.findData(self.session.state.color_vision), 0))
        self.vision_combo.setToolTip(tr("Marks told apart by color alone use colors this vision keeps"))
        self.vision_combo.currentIndexChanged.connect(lambda i: self.session.set_color_vision(self.vision_combo.itemData(i)))
        grid.addWidget(self.vision_combo, row, 1)
        row += 1
        grid.addWidget(
            hint_label(
                tr(
                    "Colors for the dust overlay, the Dodge & Burn masks and Printing Notes. The color-blind choices use the Okabe–Ito palette."
                )
            ),
            row,
            0,
            1,
            2,
        )
        row += 1

        self.shortcut_hints_box = labeled_toggle(
            "ph.keyboard",
            tr("Shortcut Hints"),
            state.shortcut_hints,
            tr("After you use a control with the mouse, show its keyboard shortcut once per session"),
        )
        self.shortcut_hints_box.toggled.connect(self.session.set_shortcut_hints)
        self.analysis_below_box = labeled_toggle(
            "ph.chart-bar",
            tr("Analysis Below Controls"),
            state.analysis_below,
            tr("Show the Analysis card under the controls, instead of above them"),
        )
        self.analysis_below_box.toggled.connect(self.session.set_analysis_below)
        shortcuts, toolbar, layout = _buttons(
            (
                (tr("Customize Shortcuts…"), "ph.keyboard", tr("Change the keys for each action"), self._open_shortcut_editor),
                (tr("Edit Toolbar…"), "ph.wrench", tr("Choose the buttons on the canvas bar"), self._open_toolbar_editor),
                (tr("Reset Panel Layout"), "ph.push-pin", tr("Move every panel back to its default place"), self._reset_panel_layout),
            )
        )
        self._add_toggles(grid, row, self.shortcut_hints_box, self.analysis_below_box)
        self._add_toggles(grid, row + 1, shortcuts, toolbar)
        self._add_toggles(grid, row + 2, layout)
        return host

    def _build_canvas(self) -> QWidget:
        host, grid = self._grid()
        state = self.session.state
        row = 0

        grid.addWidget(field_label(tr("Canvas background")), row, 0)
        self.canvas_combo = StepCombo()
        # Darkest to lightest; the item data is the saved index, which is not in that order.
        for idx, (hex_color, _, label) in sorted(enumerate(_canvas_colors()), key=lambda pair: QColor(pair[1][0]).lightness()):
            self.canvas_combo.addItem(_swatch((hex_color,) * 4), label, idx)
        self.canvas_combo.setCurrentIndex(max(self.canvas_combo.findData(state.canvas_bg_index), 0))
        self.canvas_combo.setToolTip(tr("The color around the photo on the canvas"))
        self.canvas_combo.currentIndexChanged.connect(lambda i: self._on_canvas_bg_changed(self.canvas_combo.itemData(i)))
        grid.addWidget(self.canvas_combo, row, 1)
        row += 1

        self.canvas_outline_box = labeled_toggle(
            "np.outline", tr("Photo Outline"), state.canvas_outline, tr("Draw a thin line around the photo on the canvas")
        )
        self.canvas_outline_box.toggled.connect(self.session.set_canvas_outline)
        self.strip_scrollbar_box = labeled_toggle(
            "ph.arrows-left-right",
            tr("Film Strip Scroll Bar"),
            state.film_strip_scrollbar,
            tr("Show the scroll bar under the Film Strip; the wheel scrolls the strip without it"),
        )
        self.strip_scrollbar_box.toggled.connect(self.session.set_film_strip_scrollbar)
        self._add_toggles(grid, row, self.canvas_outline_box, self.strip_scrollbar_box)
        row += 1

        self.sticky_zoom_box = labeled_toggle(
            "ph.magnifying-glass-plus",
            tr("Sticky Zoom"),
            state.sticky_zoom,
            tr("Keep the zoom level when switching images, instead of resetting to fit"),
        )
        self.sticky_zoom_box.toggled.connect(self.session.set_sticky_zoom)
        self.invert_zoom_box = labeled_toggle(
            "ph.arrows-down-up", tr("Reverse Scroll Zoom"), state.invert_zoom_scroll, tr("Scroll up zooms out instead of in")
        )
        self.invert_zoom_box.toggled.connect(self.session.set_invert_zoom_scroll)
        self._add_toggles(grid, row, self.sticky_zoom_box, self.invert_zoom_box)
        return host

    def _build_frames(self) -> QWidget:
        host, grid = self._grid()
        state = self.session.state

        self.sticky_settings_box = labeled_toggle(
            "ph.push-pin",
            tr("Carry Settings Between Frames"),
            state.sticky_settings_enabled,
            tr("Apply Persistent Settings to a file with no saved edit, instead of starting at default settings"),
        )
        self.sticky_settings_box.toggled.connect(self._on_sticky_settings_changed)

        self._persistent_settings_button, database = _buttons(
            (
                (
                    tr("Persistent Settings…"),
                    "ph.push-pin",
                    tr("Choose which edits carry onto the next file you open"),
                    self._open_sticky_dialog,
                ),
                (tr("Manage Database…"), "ph.database", tr("See and clear the data that NegPy stores"), self._open_database_dialog),
            )
        )
        self._persistent_settings_button.setEnabled(state.sticky_settings_enabled)
        self._add_toggles(grid, 0, self.sticky_settings_box, self._persistent_settings_button)
        grid.addWidget(hint_label(tr("Persistent Settings chooses which edits carry onto the next file you open.")), 1, 0, 1, 2)

        self.auto_thumbnails_box = labeled_toggle(
            "np.image-sync",
            tr("Update Thumbnails Automatically"),
            self.session.state.auto_thumbnail_refresh,
            tr("Render thumbnails of new frames, and out-of-date ones, in the background"),
        )
        self.auto_thumbnails_box.toggled.connect(self.session.set_auto_thumbnail_refresh)
        self.auto_roll_average_box = labeled_toggle(
            "np.film-strip-fill",
            tr("Measure Roll Average Automatically"),
            self.session.state.auto_roll_average,
            tr("Measure the roll average in the background when a frame is new or its crop or Metering changed"),
        )
        self.auto_roll_average_box.toggled.connect(self.session.set_auto_roll_average)
        self._add_toggles(grid, 2, self.auto_thumbnails_box, self.auto_roll_average_box)

        self._add_toggles(grid, 3, database)
        return host

    def _build_performance(self) -> QWidget:
        host, grid = self._grid()
        row = 0

        def hint(widget_or_text, kind: str = "muted") -> None:
            nonlocal row
            grid.addWidget(hint_label(widget_or_text, kind), row, 0, 1, 2)
            row += 1

        def subheader(text: str) -> None:
            nonlocal row
            grid.addWidget(section_subheader(text, THEME.space_sm), row, 0, 1, 2)
            row += 1

        def number(spec: NumberRow) -> None:
            nonlocal row
            grid.addWidget(field_label(spec.label), row, 0)
            spin = QSpinBox()
            stored = self._stored_number(spec)
            # The stored value always shows, even above the ceiling this machine would offer.
            spin.setRange(spec.minimum, max(row_ceiling(spec, self._machine()), stored))
            spin.setSingleStep(spec.step)
            spin.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
            spin.setSuffix(spec.suffix)
            spin.setValue(stored)
            if spec.key in self._pinned:
                spin.setEnabled(False)
                spin.setToolTip(tr("Set in override.toml, which wins over this dialog"))
            else:
                spin.setToolTip(spec.tooltip)
                spin.valueChanged.connect(lambda value, s=spec: self._on_number_changed(s, value))
            self._spins[spec.key] = spin
            grid.addWidget(spin, row, 1)
            row += 1
            self._hints[spec.key] = hint_label()
            self._refresh_hint(spec)
            grid.addWidget(self._hints[spec.key], row, 0, 1, 2)
            row += 1

        subheader(tr("GPU"))
        self.gpu_box = labeled_toggle(
            "ph.cpu",
            tr("GPU Acceleration"),
            self.session.state.gpu_enabled and self._gpu_available,
            tr("Render the pipeline on the GPU"),
        )
        self._add_toggles(grid, row, self.gpu_box)
        row += 1
        if self._gpu_available:
            self.gpu_box.toggled.connect(self._on_gpu_changed)
            hint(tr("Active backend: {value}", value=self._backend_name()))
            if self.session.state.gpu_viewport_failed:
                hint(
                    tr(
                        "GPU viewport failed to start ({gpu_viewport_failed}); the display runs on the CPU.",
                        gpu_viewport_failed=self.session.state.gpu_viewport_failed,
                    ),
                    "warning",
                )
        else:
            self.gpu_box.setEnabled(False)
            hint(tr("No GPU available on this hardware. NegPy uses the CPU."))
        number(NUMBER_ROWS[0])
        self.low_vram_tiling_box = labeled_toggle(
            "np.memory",
            tr("Reduce Export Memory Use"),
            APP_CONFIG.low_vram_export_tiling,
            tr("Export in smaller pieces, which is slower but stops export crashes on a GPU with little memory."),
        )
        if "low_vram_export_tiling" in self._pinned:
            self.low_vram_tiling_box.setEnabled(False)
            self.low_vram_tiling_box.setToolTip(tr("Set in override.toml, which wins over this dialog"))
        else:
            self.low_vram_tiling_box.toggled.connect(self._on_low_vram_tiling_changed)
        self._add_toggles(grid, row, self.low_vram_tiling_box)
        row += 1
        hint(
            tr("Reduce Export Memory Use applies to the next export started, no restart needed.")
            + (tr(" Set in override.toml.") if "low_vram_export_tiling" in self._pinned else "")
        )

        subheader(tr("Preview"))
        for spec in NUMBER_ROWS[1:]:
            number(spec)
        return host

    def _build_models(self) -> QWidget:
        """The features that need a model NegPy downloads, each with its size below it until the model is here. Auto
        Orient has its choice of model on the next row."""
        host, grid = self._grid()
        grid.setHorizontalSpacing(THEME.space_md)
        grid.setColumnStretch(0, 1)
        self.semantic_box = labeled_toggle(
            "np.image-search",
            tr("Search by Meaning"),
            self.session.state.semantic_search_enabled,
            tr("Type a plain-language description in the Film Strip search box to find frames, instead of field:value terms"),
        )
        self.semantic_box.toggled.connect(self._on_semantic_search_changed)
        self.auto_orient_box = labeled_toggle(
            "ph.compass",
            tr("Auto Orient New Photos"),
            self.session.state.auto_orient_new,
            tr("Turn each photo upright once, when you first load it. A photo you edited or turned stays as it is."),
        )
        self.auto_orient_box.toggled.connect(self._on_auto_orient_changed)
        self.auto_wb_box = labeled_toggle(
            "ph.magic-wand",
            tr("ML AWB New Photos"),
            self.session.state.auto_wb_new,
            tr("Auto white balance by a downloaded model, once for each photo when you first load it. A photo you edited stays as it is."),
        )
        self.auto_wb_box.toggled.connect(self._on_auto_wb_changed)
        self._semantic_hint = hint_label(tr("Downloads a small model ({size}) once.", size=semantic_model.MODEL_DOWNLOAD_SIZE))
        self._semantic_hint.setHidden(semantic_model.clip_model_ready())
        self._orient_hint = hint_label()
        self._refresh_orient_hint()
        self._white_hint = hint_label(tr("Downloads a model ({size}) once.", size=megabytes(white_model.MODEL_BYTES)))
        self._white_hint.setHidden(white_model.white_model_ready())
        for row, column, span, box, hint in (
            (0, 0, 1, self.semantic_box, self._semantic_hint),
            (0, 1, 1, self.auto_wb_box, self._white_hint),
            (2, 0, 2, self.auto_orient_box, self._orient_hint),
        ):
            hint.setContentsMargins(0, 0, 0, THEME.space_md)  # nearer to its own toggle than to the next row
            grid.addWidget(box, row, column, 1, span)
            grid.addWidget(hint, row + 1, column, 1, span, Qt.AlignmentFlag.AlignTop)

        self.orient_model_combo = StepCombo.of(
            [tr("Full (more accurate)"), tr("Lite (faster)")],
            tr(
                "Full is sure about a few more photos. Lite is a smaller download ({lite} instead of {full}) and faster on most computers.",
                lite=megabytes(MODELS["lite"].bytes),
                full=megabytes(MODELS["full"].bytes),
            ),
            ["full", "lite"],
        )
        self.orient_model_combo.setCurrentIndex(self.orient_model_combo.findData(APP_CONFIG.orient_model))
        self.orient_model_combo.currentIndexChanged.connect(self._on_orient_model_changed)
        choice = QHBoxLayout()
        choice.setSpacing(THEME.space_xl)
        choice.addWidget(field_label(tr("Auto Orient Model")))
        choice.addWidget(self.orient_model_combo, 1)
        grid.addLayout(choice, 4, 0, 1, 2)
        return host

    def _refresh_orient_hint(self) -> None:
        self._orient_hint.setText(tr("Downloads a small model ({size}) once.", size=megabytes(MODELS[APP_CONFIG.orient_model].bytes)))
        self._orient_hint.setHidden(orient_model_available())

    def _backend_name(self) -> str:
        try:
            return str(self.controller.render_worker.processor.backend_name)
        except Exception:
            return "GPU"

    def _stored_number(self, spec: NumberRow) -> int:
        """What the spin box shows: the live value, which is already the resolved one."""
        live = getattr(APP_CONFIG, spec.key, None)
        value = default_for(spec.key) if live is None else int(live)
        return max(spec.minimum, value // spec.scale)

    def _mark_restart(self) -> None:
        self._restart_hint.setText(tr("Restart NegPy to apply the changed startup settings."))
        self._restart_hint.show()

    def _machine(self) -> Machine:
        """The machine as the dialog's own Preview size describes it, so every row agrees with it."""
        spin = self._spins.get("preview_render_size")
        preview_px = spin.value() if spin is not None else int(APP_CONFIG.preview_render_size)
        return Machine(self._total_ram, self._frame_px, preview_px)

    def _refresh_hint(self, spec: NumberRow) -> None:
        note = spec.hint + (tr(" Set in override.toml.") if spec.key in self._pinned else "")
        machine = self._machine()
        recommended = row_recommendation(spec, machine)
        if spec.key == "preview_cache_max_full_res_entries" and machine.total_ram_bytes and not machine.frame_px:
            note += tr(" Open a frame to size the recommendation to it.")
        above = recommended is not None and self._spins[spec.key].value() > recommended
        if above:
            note += tr(
                " Above the recommended {value}{unit} for this machine. NegPy may run out of memory.", value=recommended, unit=spec.suffix
            )
        elif recommended is not None:
            note += tr(" Recommended up to {value}{unit} on this machine.", value=recommended, unit=spec.suffix)
        self._hints[spec.key].setText(note)
        set_hint_kind(self._hints[spec.key], "warning" if above else "muted")

    def _on_number_changed(self, spec: NumberRow, value: int) -> None:
        self.repo.save_global_setting(spec.key, int(value) * spec.scale)
        for row in NUMBER_ROWS:
            self._refresh_hint(row)
        self._mark_restart()

    def _on_ui_scale_changed(self, index: int) -> None:
        self.repo.save_global_setting("ui_scale", float(self.scale_combo.itemData(index)))
        self._mark_restart()

    def _on_color_scheme_changed(self, index: int) -> None:
        self.repo.save_global_setting("ui_color_scheme", self.scheme_combo.itemData(index))
        self._mark_restart()

    def _on_language_changed(self, index: int) -> None:
        self.repo.save_global_setting("ui_language", self.language_combo.currentData())
        self._mark_restart()

    def _on_names_changed(self, index: int) -> None:
        self.repo.save_global_setting("ui_names", self.names_choice.currentData())
        self.names_hint.setText(names_example(self.names_choice.currentData()))
        self._mark_restart()

    def _on_sticky_settings_changed(self, checked: bool) -> None:
        self.session.set_sticky_settings_enabled(checked)
        self._persistent_settings_button.setEnabled(checked)

    def _on_canvas_bg_changed(self, index: int) -> None:
        self.session.set_canvas_bg(index)
        canvas = getattr(self.controller, "canvas", None)
        if canvas is not None:
            _, (r, g, b), _ = _canvas_colors()[index]
            canvas.set_background_color(r, g, b)

    def _on_gpu_changed(self, checked: bool) -> None:
        if checked != self.session.state.gpu_enabled:
            self.session.set_gpu_enabled(checked)

    def _on_semantic_search_changed(self, checked: bool) -> None:
        if checked and not semantic_model.clip_model_ready():
            if ClipDownloadDialog(self, repo=self.repo).exec() != QDialog.DialogCode.Accepted:
                self.semantic_box.setChecked(False)  # cancelled or failed -- stays off
                return
        if checked != self.session.state.semantic_search_enabled:
            self.session.set_semantic_search_enabled(checked)

    def _on_auto_orient_changed(self, checked: bool) -> None:
        if checked and not orient_model_available():
            if OrientDownloadDialog(self, repo=self.repo).exec() != QDialog.DialogCode.Accepted:
                self.auto_orient_box.setChecked(False)  # cancelled or failed -- stays off
                return
            self._refresh_orient_hint()
        self.session.set_auto_orient_new(checked)

    def _on_auto_wb_changed(self, checked: bool) -> None:
        if checked and not white_model.white_model_ready():
            accepted = WhiteDownloadDialog(self, repo=self.repo).exec() == QDialog.DialogCode.Accepted
            if accepted or white_model.white_model_ready():
                self._white_hint.hide()
                self.controller.white_model_arrived()
            if not accepted:
                self.auto_wb_box.setChecked(False)  # cancelled or failed -- stays off
                return
        self.session.set_auto_wb_new(checked)

    def _on_orient_model_changed(self, _index: int) -> None:
        model = self.orient_model_combo.currentData()
        if model == APP_CONFIG.orient_model:
            return
        if not orient_model_available(model):
            if OrientDownloadDialog(self, repo=self.repo, model=model).exec() != QDialog.DialogCode.Accepted:
                self.orient_model_combo.setCurrentIndex(self.orient_model_combo.findData(APP_CONFIG.orient_model))
                return
        APP_CONFIG.orient_model = model
        self.repo.save_global_setting("orient_model", model)
        self._refresh_orient_hint()

    def _on_low_vram_tiling_changed(self, checked: bool) -> None:
        APP_CONFIG.low_vram_export_tiling = bool(checked)
        self.repo.save_global_setting("low_vram_export_tiling", bool(checked))

    def _open_shortcut_editor(self) -> None:
        manager = getattr(self._window, "shortcut_manager", None)
        if manager is not None:
            manager.open_editor(self)

    def _open_toolbar_editor(self) -> None:
        toolbar = getattr(self._window, "toolbar", None)
        if toolbar is not None:
            toolbar.open_toolbar_editor()

    def _reset_panel_layout(self) -> None:
        window = self._window
        if window is not None and hasattr(window, "reset_panel_layout"):
            window.reset_panel_layout()

    def _open_sticky_dialog(self) -> None:
        from negpy.desktop.view.widgets.granular_settings_dialog import open_sticky_dialog

        open_sticky_dialog(self, self.controller)

    def _open_database_dialog(self) -> None:
        from negpy.desktop.view.widgets.database_dialog import DatabaseDialog

        DatabaseDialog(self.repo, self.controller, self).exec()


def _swatch(colors: tuple[str, ...]) -> QIcon:
    """Four colors in the quadrants of a framed square, for a combo item."""
    pixmap = QPixmap(16, 16)
    painter = QPainter(pixmap)
    for x, y, color in zip((0, 8, 0, 8), (0, 0, 8, 8), colors):
        painter.fillRect(x, y, 8, 8, QColor(color))
    painter.setPen(QColor(THEME.border_color))
    painter.drawRect(0, 0, 15, 15)
    painter.end()
    return QIcon(pixmap)


def _buttons(items) -> list[QPushButton]:
    buttons = []
    for label, icon, tooltip, handler in items:
        btn = labeled_action(icon, label, tooltip)
        btn.clicked.connect(handler)
        buttons.append(btn)
    return buttons


def _pinned_keys() -> set[str]:
    """Which performance keys override.toml has taken over, so their rows stand down."""
    path = APP_CONFIG.override_toml_path
    if not path or not os.path.exists(path):
        return set()
    cfg = load_or_create(path)
    pinned = toml_pinned_keys(cfg)
    if cfg.low_vram_export_tiling is not None:
        pinned = pinned | {"low_vram_export_tiling"}
    return pinned


def _canvas_colors():
    # Deferred: the toolbar reaches this dialog through the shortcut action map.
    from negpy.desktop.view.canvas.toolbar import CANVAS_COLORS

    return CANVAS_COLORS


def open_preferences(parent, controller: AppController) -> None:
    PreferencesDialog(controller, parent).exec()
