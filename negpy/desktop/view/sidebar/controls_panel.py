from negpy.kernel.system.i18n import tr
from typing import Optional

import qtawesome as qta
from PyQt6.QtWidgets import (
    QMenu,
    QWidget,
    QVBoxLayout,
)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal

from negpy.desktop.controller import AppController
from negpy.desktop.session import found_rotation, turned_by_hand
from negpy.desktop.view.shortcut_registry import label_with_shortcut, tooltip_with_shortcut
from negpy.desktop.view.styles.color_vision import palette_for
from negpy.desktop.view.styles.templates import (
    CARD_RAIL,
    gradient_icon,
    header_actions,
    hint_label,
    labeled_action,
    section_subheader,
    wrap_tooltip,
)
from negpy.desktop.view.widgets.collapsible import FLAT_SCAN_HINT, CollapsibleSection, header_icon, make_section
from negpy.desktop.view.widgets.charts import MiniCurveWidget, MiniHistogramWidget, MiniRGBHistogramWidget
from negpy.desktop.view.styles.theme import THEME
from negpy.domain.models import reaches_flat_master
from negpy.features.lab.models import LabConfig
from negpy.features.altprocess.models import AltProcessConfig
from negpy.features.toning.models import ToningConfig
from negpy.features.proof.logic import ProofKind
from negpy.features.geometry.logic import has_manual_crop
from negpy.features.process.models import FADE_METER_FIELDS, ProcessMode, auto_meter_for_mode, cast_removal_for_mode
from negpy.features.process.path import RenderPath, render_path
from negpy.features.exposure.auto_wb import with_auto_wb
from negpy.features.finish.models import FinishConfig
from negpy.features.flatfield.models import FlatFieldConfig
from negpy.kernel.system.config import DEFAULT_WORKSPACE_CONFIG
from negpy.domain.models import WorkspaceConfig
from negpy.services.assets.rolls import ROLL_DEFAULT_FIELDS
from negpy.desktop.settings_catalog import (
    AUTO_WB_FIELDS,
    COLOR_FIELDS,
    CROP_FIELDS,
    FRAME_CARD_FIELDS,
    GEOMETRY_FIELDS,
    PAPER_FIELDS,
    POINT_FIELDS,
    TONE_FIELDS,
    frame_card_rows,
    roll_card_rows,
    unused_in_mode,
)
from negpy.desktop.view.widgets.granular_settings_dialog import open_apply_dialog
from negpy.desktop.view.widgets.fold import group_fold
from negpy.desktop.view.widgets.sliders import BaseSlider
from negpy.desktop.view.widgets.sub_tabs import held_page, tab_page
from negpy.desktop.view.widgets.tab_header import TabHeader

# Sidebar Components
from negpy.desktop.view.sidebar.presets import PresetsSidebar
from negpy.desktop.view.sidebar.flatfield import FlatFieldSidebar
from negpy.desktop.view.sidebar.process import ProcessSidebar
from negpy.desktop.view.sidebar.roll import RollAnalysisSidebar
from negpy.desktop.view.sidebar.demosaic import DemosaicSidebar
from negpy.desktop.view.sidebar.scan_setup import ScanSetupSidebar, resolved_rig
from negpy.desktop.view.sidebar.sensor import SensorSidebar
from negpy.desktop.view.sidebar.fade import FadeSidebar
from negpy.desktop.view.sidebar.color import ColorSidebar
from negpy.desktop.view.sidebar.tone import ToneSidebar
from negpy.desktop.view.sidebar.paper import PaperSidebar
from negpy.desktop.view.sidebar.geometry import GeometrySidebar
from negpy.desktop.view.sidebar.autocrop import AutocropSidebar
from negpy.desktop.view.sidebar.trichrome import TrichromeSidebar
from negpy.desktop.view.sidebar.half_frame import HalfFrameSidebar
from negpy.desktop.view.sidebar.lens import LensSidebar
from negpy.desktop.view.sidebar.lab import LabSidebar
from negpy.desktop.view.sidebar.altprocess import AltProcessSidebar
from negpy.desktop.view.sidebar.toning import ToningSidebar
from negpy.desktop.view.sidebar.retouch import RetouchSidebar
from negpy.features.retouch.models import IR_ICE
from negpy.desktop.view.sidebar.local import LocalSidebar
from negpy.desktop.view.sidebar.finish import FinishSidebar

_DEMOSAIC_FIELDS = ("highlight_reconstruction",)
# GeometryConfig is split across three cards: Crop and Geometry are this frame's own,
# and how the scanning lens bends is the roll's (Optics).
_LENS_FIELDS = (
    "distortion_k1",
    "lens_distortion_from_metadata",
    "lens_ca_from_metadata",
)
_SENSOR_FIELDS = (
    "sensor_profile",
    "sensor_matrix",
    "sensor_unmix",
    "crosstalk_profile",
    "crosstalk_strength",
    "crosstalk_matrix",
    "crosstalk_process",
    "hue_trim",
)
_FADE_FIELDS = (*FADE_METER_FIELDS, "fade_auto_red", "fade_red_trim", "fade_neutrals_mix")
# ProcessConfig is split across five cards. Each tuple is both the card's reset scope and
# its modified count, so a field is resettable from the one card that counts it.
# Linear RAW and the two demosaic choices are in none: they come from the scan's Setup and the
# demosaic preferences, which no card or frame reset changes (_with_scan_setup).
# locked_floors/locked_ceils/locked_neutral_axis are in none: they are Roll Analysis's measured result.
_FILM_FIELDS = (
    "process_mode",
    "positive_source",
    "slide_bw",
)
_METERING_FIELDS = (
    "analysis_buffer",
    "analysis_rect",
    "manual_dmin",
    "manual_dmax",
    "manual_dmin_at",
    "manual_dmax_at",
    "lock_bounds",
    "luma_range_clip",
    "color_range_clip",
)
_BASELINE_FIELDS = (
    "use_luma_average",
    "use_color_average",
    "use_cast_average",
)

# Constant frozen-dataclass defaults, built once rather than per resync. Exposure/process/
# geometry/config come from DEFAULT_WORKSPACE_CONFIG, not their own bare dataclass default:
# the autocrop fields hold the shipped values only there, as an untouched or reset file does.
_DEFAULT_EXPOSURE = DEFAULT_WORKSPACE_CONFIG.exposure
_DEFAULT_LAB = LabConfig()
_DEFAULT_TONING = ToningConfig()
_DEFAULT_ALTPROC = AltProcessConfig()
_DEFAULT_GEOMETRY = DEFAULT_WORKSPACE_CONFIG.geometry
_DEFAULT_PROCESS = DEFAULT_WORKSPACE_CONFIG.process
_DEFAULT_FINISH = FinishConfig()
_DEFAULT_RETOUCH = DEFAULT_WORKSPACE_CONFIG.retouch
_DEFAULT_FLATFIELD = FlatFieldConfig()
_DEFAULT_CONFIG = DEFAULT_WORKSPACE_CONFIG

_AUTO_METER_FIELDS = ("auto_exposure", "auto_normalize_contrast")

# Roll-tab sections that drive more than one roll card, keyed by section key.
_SECTION_CARDS: dict[str, tuple[str, ...]] = {
    "optics": ("lens", "flatfield"),
}


# Cards whose whole body only changes the print, and the config section each one owns.
# The mixed cards (Tone, Filtration, Paper Response) gate their own controls.
_PRINT_ONLY_CARDS: dict[str, str] = {
    "local_section": "local",
    "lab_section": "lab",
    "altproc_section": "altproc",
    "toning_section": "toning",
    "retouch_section": "retouch",
    "finish_section": "finish",
}


def _open_asset(state) -> dict:
    index, files = state.selected_file_idx, state.uploaded_files
    return files[index] if 0 <= index < len(files) else {}


def _default_exposure_field(field: str, process_mode: str):
    """The value *field* defaults to on this frame. Auto Density/Auto Grade
    (auto_meter_for_mode) and Cast Removal (cast_removal_for_mode) default per mode;
    every other ExposureConfig field has one flat default."""
    default = getattr(_DEFAULT_EXPOSURE, field)
    if field in _AUTO_METER_FIELDS:
        return auto_meter_for_mode(process_mode, default)
    if field == "cast_removal_strength":
        return cast_removal_for_mode(process_mode, default)
    return default


class ControlsPanel(QWidget):
    """
    Right sidebar panel aggregating all tool controls (Exposure, Geometry, etc.).
    """

    modified_synced = pyqtSignal()
    synced = pyqtSignal()  # the cards show the edit as it is now, and gray out what it cannot use

    def __init__(self, controller: AppController):
        super().__init__()
        self.controller = controller
        self._last_histogram_buf = None
        self._read_only = False
        self._synced_config = None  # the edit the cards last read

        self._init_ui()
        self._connect_signals()

    def _init_ui(self) -> None:
        self.presets_sidebar = PresetsSidebar(self.controller)
        self.presets_section = self._make_section(
            tr("Presets"),
            "presets",
            self.presets_sidebar,
            icon_name="ph.cards",
        )

        self.geometry_sidebar = GeometrySidebar(self.controller)
        self.geometry_section = self._make_section(
            tr("Straighten"),
            "geometry",
            self.geometry_sidebar,
            icon_name="ph.ruler",
        )

        self.autocrop_sidebar = AutocropSidebar(self.controller)
        # The persisted "autocrop" section key stays.
        self.autocrop_section = self._make_section(
            tr("Crop"),
            "autocrop",
            self.autocrop_sidebar,
            icon_name="ph.crop",
        )

        # The scanning optics: lens warp and light falloff. One card, still two roll cards
        # (_SECTION_CARDS), since each lives on its own config section.
        self.lens_sidebar = LensSidebar(self.controller)
        self.flatfield_sidebar = FlatFieldSidebar(self.controller)
        optics_body = QWidget()
        optics_layout = QVBoxLayout(optics_body)
        optics_layout.setContentsMargins(0, 0, 0, 0)
        optics_layout.setSpacing(THEME.space_sm)
        optics_body.setProperty("fields_to_edge", True)
        optics_layout.addWidget(section_subheader(tr("LENS CORRECTION"), top=0))
        optics_layout.addWidget(self.lens_sidebar)
        optics_layout.addLayout(
            header_actions(
                section_subheader(tr("FLAT FIELD CORRECTION")), self.flatfield_sidebar.add_btn, self.flatfield_sidebar.delete_btn
            )
        )
        optics_layout.addWidget(self.flatfield_sidebar)
        self.optics_section = self._make_section(
            tr("Optics"),
            "optics",
            optics_body,
            icon_name="np.lens",
        )

        self.scan_setup_sidebar = ScanSetupSidebar(self.controller)
        self.process_sidebar = ProcessSidebar(self.controller)
        # Always expanded (no chevron): the first choices of every edit, and the ones
        # every other Roll-tab card's fields assume are already settled. The roll shares
        # the film mode; the scanning setup is each scan's own, and its fold's row sums it up.
        setup_body = QWidget()
        setup_layout = QVBoxLayout(setup_body)
        setup_layout.setContentsMargins(0, 0, 0, 0)
        setup_layout.setSpacing(THEME.space_sm)
        setup_layout.addWidget(self.process_sidebar.mode_bar)
        scan_row, scan_fold = group_fold("scan_setup", tr("Scanned With"), self.scan_setup_sidebar)
        # The summary elides before the fold's name does.
        scan_fold.button.setMinimumWidth(scan_fold.button.sizeHint().width())
        scan_fold.button.toggled.connect(lambda opened: self.scan_setup_sidebar.summary.setVisible(not opened))
        scan_row.addWidget(self.scan_setup_sidebar.summary)
        setup_layout.addLayout(scan_row)
        setup_layout.addWidget(scan_fold)
        self.orient_roll_btn = labeled_action(
            "ph.compass",
            tr("Auto Orient Roll"),
            tr("Auto Orient Roll: turn every frame upright. A frame with no clear way up stays as it is."),
        )
        self.orient_roll_btn.clicked.connect(lambda: self.controller.request_batch_auto_orient())
        setup_layout.addWidget(self.orient_roll_btn)
        self.auto_wb_roll_btn = labeled_action(
            "ph.magic-wand",
            tr("ML AWB Roll"),
            tr("ML AWB Roll: auto white balance for every photo by a downloaded model, and Temperature goes back to neutral."),
        )
        self.auto_wb_roll_btn.clicked.connect(lambda: self.controller.request_batch_auto_wb())
        setup_layout.addWidget(self.auto_wb_roll_btn)
        self.film_section = self._make_section(
            tr("Setup"),
            "film",
            setup_body,
            icon_name="np.film-roll",
            collapsible=False,
        )
        # Each roll keeps its own Trichrome and Half Frame state, so neither has a scope pair.
        self.trichrome_sidebar = TrichromeSidebar(self.controller)
        self.half_frame_sidebar = HalfFrameSidebar(self.controller)
        assembly_body = QWidget()
        assembly_layout = QVBoxLayout(assembly_body)
        assembly_layout.setContentsMargins(0, 0, 0, 0)
        assembly_layout.setSpacing(THEME.space_lg)
        assembly_layout.addWidget(self.trichrome_sidebar)
        assembly_layout.addWidget(self.half_frame_sidebar)
        self.assembly_section = self._make_section(
            tr("Frame Assembly"),
            "assembly",
            assembly_body,
            icon_name="np.frame-split",
        )

        # Where this frame's bounds come from: the Use Luma/Color Average switches, then the
        # roll and scene baselines they read.
        self.roll_sidebar = RollAnalysisSidebar(self.controller)
        baseline_body = QWidget()
        baseline_layout = QVBoxLayout(baseline_body)
        baseline_layout.setContentsMargins(0, 0, 0, 0)
        baseline_layout.setSpacing(THEME.space_sm)
        self.baseline_slide_hint = hint_label(tr("A slide is not measured against the roll, so this card has no effect on it."))
        baseline_layout.addWidget(self.baseline_slide_hint)
        baseline_layout.addWidget(self.roll_sidebar.no_roll_hint)
        baseline_layout.addWidget(self.process_sidebar.baseline_bar)
        baseline_layout.addWidget(self.roll_sidebar)
        self.baseline_section = self._make_section(
            tr("Roll Analysis"),
            "baseline",
            baseline_body,
            icon_name="np.film-strip-fill",
        )

        # How this frame measures its own bounds, and what nudges the result. The persisted
        # "process" section key stays.
        metering_body = QWidget()
        metering_layout = QVBoxLayout(metering_body)
        metering_layout.setContentsMargins(0, 0, 0, 0)
        metering_layout.setSpacing(THEME.space_sm)
        metering_layout.addWidget(self.process_sidebar)
        metering_layout.addWidget(self.process_sidebar.analysis_bar)
        self.metering_histogram = MiniHistogramWidget(clip_strips=False)  # the Clipping line below is the card's one clip readout
        self.process_section = self._make_section(
            tr("Metering"),
            "process",
            metering_body,
            icon_name="ph.gauge",
            header_chart=self.metering_histogram,
        )

        self.sensor_sidebar = SensorSidebar(self.controller)
        self.sensor_sidebar.setProperty("fields_to_edge", True)
        self.sensor_section = self._make_section(
            # Bare name: it holds the crosstalk matrix and Hue Trim as well as the sensor unmix. The
            # persisted "sensor" section key stays.
            tr("Calibration"),
            "sensor",
            self.sensor_sidebar,
            icon_name="ph.swatches",
        )

        self.fade_sidebar = FadeSidebar(self.controller)
        self.fade_section = self._make_section(
            tr("Fade Restoration"),
            "fade",
            self.fade_sidebar,
            icon_name="np.image-fade",
        )

        self.demosaic_sidebar = DemosaicSidebar(self.controller)
        # The persisted "demosaic" section key stays.
        self.demosaic_section = self._make_section(
            tr("Raw Decode"),
            "demosaic",
            self.demosaic_sidebar,
            icon_name="np.grid-nine",
        )

        # The Roll tab's own copy of the Flat Scan hint, placed by RightPanel.
        self.roll_flat_scan_hint = hint_label(FLAT_SCAN_HINT)
        self.roll_flat_scan_hint.setContentsMargins(CARD_RAIL, 0, CARD_RAIL, 0)
        self.roll_flat_scan_hint.setVisible(False)

        self.color_sidebar = ColorSidebar(self.controller)
        self.color_histogram = MiniRGBHistogramWidget()
        # Titled "Filtration"; the persisted "color" section key stays.
        self.color_section = self._make_section(
            tr("Filtration"),
            "color",
            self.color_sidebar,
            icon_name="ph.palette",
            header_chart=self.color_histogram,
        )

        self.tone_sidebar = ToneSidebar(self.controller)
        self.tone_histogram = MiniHistogramWidget()
        self.tone_section = self._make_section(
            tr("Tone"),
            "tone",
            self.tone_sidebar,
            icon_name="ph.circle-half",
            header_chart=self.tone_histogram,
        )

        self.paper_sidebar = PaperSidebar(self.controller)
        self.paper_curve = MiniCurveWidget()
        self.paper_section = self._make_section(
            tr("Paper Response"),
            "paper",
            self.paper_sidebar,
            icon_name="np.scroll",
            header_chart=self.paper_curve,
        )

        self.lab_sidebar = LabSidebar(self.controller)
        self.lab_section = self._make_section(
            tr("Lab"),
            "lab",
            self.lab_sidebar,
            icon_name="ph.flask",
        )

        self.altproc_sidebar = AltProcessSidebar(self.controller)
        self.altproc_section = self._make_section(
            tr("Alternative Processes"),
            "altproc",
            self.altproc_sidebar,
            icon_name="ph.flame",
        )

        self.toning_sidebar = ToningSidebar(self.controller)
        self.toning_section = self._make_section(
            tr("Toning"),
            "toning",
            self.toning_sidebar,
            icon_name="ph.drop",
        )

        self.retouch_sidebar = RetouchSidebar(self.controller)
        self.retouch_section = self._make_section(
            tr("Retouch"),
            "retouch",
            self.retouch_sidebar,
            icon_name="np.bandage",
        )

        self.local_sidebar = LocalSidebar(self.controller)
        self.local_section = self._make_section(
            tr("Dodge & Burn"),
            "local",
            self.local_sidebar,
            icon_name="np.dodge",
        )

        self.finish_sidebar = FinishSidebar(self.controller)
        self.finish_section = self._make_section(
            tr("Finishing"),
            "finish",
            self.finish_sidebar,
            icon_name="ph.paint-brush",
        )

        # Group the sections into workflow pages (each becomes a tab in RightPanel). Calibration,
        # Demosaic, Roll Analysis and Normalization are roll-wide facts, not per-frame edits --
        # RightPanel builds them into its own top-level Roll tab instead of a page here, and
        # places Presets on its Basic tab.
        groups = [
            (
                "geometry",
                tr("Geometry"),
                tr("Geometry"),
                [self.autocrop_section, self.geometry_section],
                ["autocrop_section", "geometry_section"],
            ),
            (
                "tone",
                tr("Exposure: Tone, Filtration, Paper Response, Dodge & Burn"),
                tr("Exposure"),
                [self.tone_section, self.color_section, self.paper_section, self.local_section],
                ["tone_section", "color_section", "paper_section", "local_section"],
            ),
            (
                "color",
                tr("Look: Lab, Alternative Processes, Toning"),
                tr("Look"),
                [self.lab_section, self.altproc_section, self.toning_section],
                ["lab_section", "altproc_section", "toning_section"],
            ),
            (
                "finish",
                tr("Finish: Retouch, Finishing"),
                tr("Finish"),
                [self.retouch_section, self.finish_section],
                ["retouch_section", "finish_section"],
            ),
        ]

        self.pages = []
        self.flat_scan_hints: dict[str, QWidget] = {}
        self.tab_headers: list[TabHeader] = []
        for key, tooltip, title, sections, section_attrs in groups:
            above: list[QWidget] = []
            # A one-card tab has no header: that card's own is already the whole tab's.
            header = (
                self._make_tab_header(title, sections, [a.removesuffix("_section") for a in section_attrs]) if len(sections) > 1 else None
            )
            if header is not None:
                above.append(header)
            if any(a in _PRINT_ONLY_CARDS for a in section_attrs):
                hint = hint_label(FLAT_SCAN_HINT)
                hint.setContentsMargins(CARD_RAIL, 0, CARD_RAIL, 0)
                hint.setVisible(False)
                above.append(hint)
                self.flat_scan_hints[key] = hint
            if header is not None:
                if key == "tone":
                    self._add_pick_better(header)
                    self._add_auto_mirror(header)
                elif key == "geometry":
                    self.auto_crop_mirror_btn = header.add_mirror(self.autocrop_sidebar.auto_frame_btn, header_icon("ph.magic-wand"))
                    self.square_to_film_mirror_btn = header.add_mirror(
                        self.geometry_sidebar.auto_skew_btn,
                        qta.icon("np.angle-bold", color=THEME.text_hint, color_disabled=THEME.text_muted),
                    )
                elif key == "color":
                    self.auto_masking_mirror_btn = header.add_mirror(self.lab_sidebar.auto_masking_btn, header_icon("ph.magic-wand"))
                elif key == "finish":
                    self.optical_removal_mirror_btn = header.add_mirror(self.retouch_sidebar.auto_dust_btn, header_icon("ph.eraser"))
                    self.ir_removal_mirror_btn = header.add_mirror(self.retouch_sidebar.ir_dust_btn, header_icon("np.heat-waves"))
            self.pages.append(
                {
                    "key": key,
                    "label": title,
                    "tooltip": tooltip,
                    "widget": held_page(tab_page(*sections), *above),
                    "sections": section_attrs,
                    "header": header,
                }
            )

    def _make_tab_header(self, title: str, sections: list, card_keys: list[str]) -> TabHeader:
        """One tab's header bar: how many of the cards below it are edited, and the reset
        and apply that reach all of them."""
        header = TabHeader(title)
        header.bind(sections)
        header.apply_requested.connect(lambda keys=tuple(card_keys): self._apply_tab(keys))
        self.tab_headers.append(header)
        return header

    def _add_pick_better(self, header: TabHeader) -> None:
        """Pick Better tunes Filtration, Tone and Paper Response, so it sits on the Exposure tab's header."""
        self.pick_better_btn = header.add_lead_toggle(gradient_icon("ph.scales-bold"), self._pick_better_tooltip())
        self.pick_better_btn.clicked.connect(lambda checked: self.controller.toggle_pick_better(force=checked))
        # Session state, not config, so the button follows the controller rather than sync_ui.
        self.controller.proof_changed.connect(self._sync_pick_better_btn)

    def _add_auto_mirror(self, header: TabHeader) -> None:
        """The Tone card's Auto button again on the tab's header: the one menu, so both stay in step."""
        auto = self.tone_sidebar.auto_btn
        icon = qta.icon("ph.magic-wand-bold", color=THEME.text_hint, color_on=THEME.text_primary, color_disabled=THEME.text_muted)
        self.auto_mirror_btn = header.add_lead_toggle(icon, auto.plain_tooltip)
        self.auto_mirror_btn.setMenu(auto.choice_menu)
        self.auto_mirror_btn.setChecked(auto.isChecked())
        auto.mirror_right_click(self.auto_mirror_btn)
        auto.toggled.connect(self.auto_mirror_btn.setChecked)

    @staticmethod
    def _pick_better_tooltip() -> str:
        return tooltip_with_shortcut(
            tr("Pick Better: shows two versions beside your edit, and each click on the better one tunes one control."),
            "toggle_pick_better",
        )

    def _sync_pick_better_btn(self) -> None:
        state = self.controller.state
        self.pick_better_btn.setChecked(state.proof is not None and state.proof.kind is ProofKind.PICK)
        self.pick_better_btn.setEnabled(not state.flat_peek)

    def _apply_tab(self, card_keys: tuple) -> None:
        """Every card on the tab in one picker: a one-time copy to other frames."""
        live = [k for k in card_keys if not getattr(self, f"{k}_section").isHidden()]
        rows = list(dict.fromkeys(r for k in live for r in frame_card_rows(k)))
        if rows:
            open_apply_dialog(self, self.controller.session, rows=rows)

    def _make_section(
        self,
        title: str,
        key: str,
        widget: QWidget,
        icon_name: str,
        header_chart=None,
        collapsible: bool = True,
    ) -> CollapsibleSection:
        return make_section(
            self.controller.session.repo,
            title,
            key,
            widget,
            icon_name,
            default_expanded=THEME.sidebar_expanded_defaults.get(key, False),
            header_chart=header_chart,
            collapsible=collapsible,
        )

    def _connect_signals(self) -> None:
        self._sync_debounce = QTimer()
        self._sync_debounce.setSingleShot(True)
        self._sync_debounce.setInterval(150)
        self._sync_debounce.timeout.connect(self._sync_all_sidebars)
        self.controller.config_updated.connect(self._on_config_updated)
        self.controller.session.slider_values_due.connect(BaseSlider.end_gesture)
        self.controller.flat_peek_changed.connect(lambda _on: self._sync_all_sidebars())
        self.controller.tool_sync_requested.connect(self._sync_tool_buttons)
        # The histogram only changes on render completion, so refresh there, not on every resync.
        self.controller.image_updated.connect(self._update_histogram)
        self._sync_clip_colors()
        self.controller.session.color_vision_changed.connect(self._sync_clip_colors)

        self.color_section.reset_requested.connect(self._reset_color_fields)
        self.tone_section.reset_requested.connect(self._reset_tone_fields)
        self.paper_section.reset_requested.connect(lambda: self._reset_exposure_fields(PAPER_FIELDS))
        self.lab_section.reset_requested.connect(lambda: self.controller.session.reset_section("lab"))
        self.altproc_section.reset_requested.connect(lambda: self.controller.session.reset_section("altproc"))
        self.toning_section.reset_requested.connect(lambda: self.controller.session.reset_section("toning"))
        self.geometry_section.reset_requested.connect(self._reset_geometry_fields)
        self.autocrop_section.reset_requested.connect(self._reset_crop_card)
        self.optics_section.reset_requested.connect(self._reset_optics)
        self.process_section.reset_requested.connect(lambda: self._reset_process_fields(_METERING_FIELDS, ("process",)))
        self.baseline_section.reset_requested.connect(lambda: self._reset_process_fields(_BASELINE_FIELDS, ("baseline",)))
        self.retouch_section.reset_requested.connect(lambda: self.controller.session.reset_section("retouch"))
        self.local_section.reset_requested.connect(lambda: self.controller.session.reset_section("local"))
        self.finish_section.reset_requested.connect(lambda: self.controller.session.reset_section("finish"))
        self.film_section.reset_requested.connect(self._reset_film_fields)
        self.sensor_section.reset_requested.connect(lambda: self._reset_process_fields(_SENSOR_FIELDS, ("sensor",)))
        self.fade_section.reset_requested.connect(lambda: self._reset_process_fields(_FADE_FIELDS, ("fade",)))
        self.demosaic_section.reset_requested.connect(lambda: self._reset_process_fields(_DEMOSAIC_FIELDS, ("demosaic",)))

        for key, section in self._compare_sections():
            eye = section.add_compare_button(tr("Hold to see the frame without {title}", title=section._title_text))
            eye.pressed.connect(
                lambda k=key, s=section: self.controller.begin_card_compare(
                    self._card_off_config(k), tr("WITHOUT {title}", title=s._title_text.upper())
                )
            )
            eye.released.connect(self.controller.end_card_compare)

        self.controller.half_frame_mode_changed.connect(lambda _on: self._sync_card_status())
        self.controller.rgb_scan_mode_changed.connect(lambda _on: self._sync_card_status())
        self.controller.batch_started.connect(lambda *_: self._sync_crop_block())
        self.controller.batch_finished.connect(self._sync_crop_block)

        for key, section in self._roll_sections():
            section.scope_selected.connect(lambda scope, k=key: self._on_scope_selected(k, scope))
            section.roll_revert_requested.connect(lambda k=key: self.controller.revert_to_roll(_SECTION_CARDS.get(k, (k,))))
        for key, section in self._frame_sections():
            apply_btn = section.add_header_button(
                "ph.copy-simple", tr("Apply to Frames: copy this card to the selected frames or the whole roll…")
            )
            apply_btn.clicked.connect(lambda _=False, k=key: open_apply_dialog(self, self.controller.session, rows=frame_card_rows(k)))
        for key, section in self._roll_sections() + self._frame_sections():
            section.toggle_button.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            section.toggle_button.customContextMenuRequested.connect(lambda pos, k=key, s=section: self._show_card_menu(k, s, pos))

    def _on_config_updated(self) -> None:
        # The debounce outlasts a slider's steps. After a change from elsewhere, one that waits or follows would
        # put the old value back over a reset or a preset, or on the next photo.
        if BaseSlider.ahead_of_panels():
            self._sync_all_sidebars()
        self._sync_debounce.start()

    def finish_sync(self) -> None:
        """Show the edit as it is now. A change that decodes the source again says so only when the load ends."""
        if self._sync_debounce.isActive() or self._synced_config is not self.controller.state.config:
            self._sync_debounce.stop()
            self._sync_all_sidebars()

    def _show_card_menu(self, key: str, section: CollapsibleSection, pos) -> None:
        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        cards = _SECTION_CARDS.get(key, (key,))
        roll_card = key in dict(self._roll_sections())
        rows = roll_card_rows(*cards) if roll_card else frame_card_rows(key)
        copy = menu.addAction(tr("Copy Card Settings"))
        copy.setToolTip(tr("Copy this card alone; Paste then offers only its settings"))
        copy.setEnabled(bool(rows))
        copy.triggered.connect(lambda: self.controller.session.copy_card_settings(rows, whole_card=roll_card))
        if not roll_card:
            apply = menu.addAction(tr("Apply to Frames…"))
            apply.setToolTip(tr("Apply to Frames: copy this card to the selected frames or the whole roll…"))
            apply.triggered.connect(lambda: open_apply_dialog(self, self.controller.session, rows=rows))
        undo = menu.addAction(label_with_shortcut(tr("Undo Change to Several Frames"), "undo_roll_push"))
        undo.setToolTip(tr("Put back every frame and roll value the last Apply, Paste, Reset or Roll push changed"))
        undo.setEnabled(self.controller.can_undo_batch())
        undo.triggered.connect(self.controller.undo_last_batch)
        menu.exec(section.toggle_button.mapToGlobal(pos))

    def apply_shortcut_tooltips(self) -> None:
        """Single source for every shortcut-bearing widget tooltip — re-run on each
        rebind to re-render the key chips. Don't set these locally in the sidebars:
        this pass overwrites them."""
        col = self.color_sidebar
        for btn, action_id in (
            (self.retouch_sidebar.auto_dust_btn, "toggle_optical_removal"),
            (self.retouch_sidebar.right_click_btn, "toggle_right_click_excludes"),
            (self.retouch_sidebar.ir_dust_btn, "toggle_ir_removal"),
            (self.optical_removal_mirror_btn, "toggle_optical_removal"),
            (self.ir_removal_mirror_btn, "toggle_ir_removal"),
            (self.auto_crop_mirror_btn, "auto_crop"),
            (self.lab_sidebar.auto_masking_btn, "toggle_auto_masking"),
            (self.auto_masking_mirror_btn, "toggle_auto_masking"),
            (self.flatfield_sidebar.enable_btn, "toggle_flat_field"),
            (self.flatfield_sidebar.check_btn, "toggle_flatfield_peek"),
            (self.autocrop_sidebar.auto_frame_btn, "auto_crop"),
            (self.autocrop_sidebar.square_btn, "auto_crop_square"),
            (self.autocrop_sidebar.orient_btn, "auto_crop_orient"),
            (self.autocrop_sidebar.auto_crop_all_btn, "batch_autocrop"),
            (self.orient_roll_btn, "batch_orient"),
            (self.auto_wb_roll_btn, "batch_auto_wb"),
            (self.tone_sidebar.auto_density_action, "toggle_auto_density"),
            (self.tone_sidebar.auto_grade_action, "toggle_auto_grade"),
            (self.tone_sidebar.auto_both_action, "toggle_auto_both"),
            (self.tone_sidebar.hold_black_action, "toggle_hold_black"),
            (self.presets_sidebar.apply_btn, "preset_apply"),
            (self.presets_sidebar.save_btn, "preset_save"),
            (self.trichrome_sidebar.merge_btn, "triplet_merge"),
            (self.trichrome_sidebar.split_btn, "triplet_split"),
            (self.trichrome_sidebar.edit_btn, "triplet_edit"),
        ):
            btn.setToolTip(wrap_tooltip(tooltip_with_shortcut(btn.plain_tooltip, action_id)))
        exp = self.tone_sidebar
        paper = self.paper_sidebar
        geo = self.geometry_sidebar
        crop = self.autocrop_sidebar
        lens = self.lens_sidebar
        lab = self.lab_sidebar
        proc = self.process_sidebar
        sen = self.sensor_sidebar
        ret = self.retouch_sidebar
        ton = self.toning_sidebar
        fin = self.finish_sidebar
        lens.metadata_distortion_btn.setToolTip(
            tooltip_with_shortcut(
                tr("Use the file's own lens distortion correction, in place of the slider."),
                "lens_distortion_from_metadata",
            )
        )
        lens.metadata_ca_btn.setToolTip(
            tooltip_with_shortcut(
                tr("Use the file's own correction for color fringes."),
                "lens_ca_from_metadata",
            )
        )

        col.pick_wb_btn.setToolTip(
            tooltip_with_shortcut(
                tr("Click something in the picture that should be gray, and the color is corrected to make it gray."),
                "pick_wb",
            )
        )
        col.temp_slider.setToolTip(
            tooltip_with_shortcut(
                tr("Makes the picture warmer or cooler."),
                ["temp_warm", "temp_cool"],
            )
        )
        col.cyan_slider.setToolTip(
            tooltip_with_shortcut(
                tr("Shifts the color between cyan and red."),
                ["cyan_inc", "cyan_dec"],
            )
        )
        col.magenta_slider.setToolTip(
            tooltip_with_shortcut(
                tr("Shifts the color between magenta and green."),
                ["magenta_up", "magenta_down"],
            )
        )
        col.yellow_slider.setToolTip(
            tooltip_with_shortcut(
                tr("Shifts the color between yellow and blue."),
                ["yellow_up", "yellow_down"],
            )
        )
        exp.density_slider.setToolTip(
            tooltip_with_shortcut(
                tr("How light or dark the print is, where lower is lighter."),
                ["density_up", "density_down"],
            )
        )
        exp.grade_slider.setToolTip(
            tooltip_with_shortcut(
                tr("Contrast: a lower number gives more contrast, and about 110 is a normal print."),
                ["grade_up", "grade_down"],
            )
        )
        paper.toe_slider.setToolTip(
            tooltip_with_shortcut(
                tr("Shapes how the shadows reach black: positive makes the change softer, and negative makes it harder."),
                ["toe_inc", "toe_dec"],
            )
        )
        paper.sh_slider.setToolTip(
            tooltip_with_shortcut(
                tr("Shapes how the highlights reach white: positive makes the change softer, and negative makes it harder."),
                ["shoulder_inc", "shoulder_dec"],
            )
        )
        paper.midtone_gamma_slider.setToolTip(
            tooltip_with_shortcut(
                tr("Midtone contrast, with no change to the deepest black and the paper white."),
                ["snap_inc", "snap_dec"],
            )
        )
        exp.shadow_density_slider.setToolTip(
            tooltip_with_shortcut(
                tr("Darkens (positive) or lightens (negative) only the shadows, and Auto Grade can set it too."),
                ["shadow_density_inc", "shadow_density_dec"],
            )
        )
        exp.highlight_density_slider.setToolTip(
            tooltip_with_shortcut(
                tr("Darkens (positive) or lightens (negative) only the highlights, and Auto Grade can set it too."),
                ["highlight_density_inc", "highlight_density_dec"],
            )
        )
        exp.shadow_grade_slider.setToolTip(
            tooltip_with_shortcut(
                tr("Contrast in the shadows only."),
                ["shadow_grade_inc", "shadow_grade_dec"],
            )
        )
        exp.highlight_grade_slider.setToolTip(
            tooltip_with_shortcut(
                tr("Contrast in the highlights only."),
                ["highlight_grade_inc", "highlight_grade_dec"],
            )
        )

        crop.manual_crop_btn.setToolTip(
            tooltip_with_shortcut(
                tr("Draw: drag a crop on the picture."),
                "manual_crop",
            )
        )
        geo.auto_skew_btn.setToolTip(
            tooltip_with_shortcut(
                tr("Square to Film: line the picture up with the edges of the film."),
                "auto_skew",
            )
        )
        geo.straighten_btn.setToolTip(
            tooltip_with_shortcut(
                tr("Level: draw a line along the horizon or a vertical edge, and the picture turns to level it."),
                "straighten",
            )
        )
        for btn, text, action_id in (
            (geo.rot_l_btn, tr("Rotate 90° counter-clockwise."), "rotate_ccw"),
            (geo.rot_r_btn, tr("Rotate 90° clockwise."), "rotate_cw"),
            (geo.auto_orient_btn, tr("Auto Orient: turn the picture upright."), "auto_orient"),
            (geo.flip_h_btn, tr("Flip the picture left to right."), "flip_h"),
            (geo.flip_v_btn, tr("Flip the picture top to bottom."), "flip_v"),
        ):
            btn.setToolTip(tooltip_with_shortcut(text, action_id))
        self.color_sidebar.auto_wb_btn.setToolTip(
            tooltip_with_shortcut(
                tr("ML AWB: auto white balance by a downloaded model, which reads the color of the light in this photo."),
                "auto_wb_frame",
            )
        )
        self.color_sidebar.auto_wb_strength_slider.setToolTip(
            tooltip_with_shortcut(
                tr("How far white moves from NegPy's own measurement to the model's."),
                ["auto_wb_strength_inc", "auto_wb_strength_dec"],
            )
        )
        geo.keystone_lines_btn.setToolTip(
            tooltip_with_shortcut(
                tr("Draw a line along each edge of the film, and Tilt and Swing make them square."),
                "keystone_lines",
            )
        )
        crop.offset_slider.setToolTip(
            tooltip_with_shortcut(
                tr("Moves the crop inside (positive) or outside (negative) the found edge."),
                ["offset_inc", "offset_dec"],
            )
        )
        geo.fine_rot_slider.setToolTip(
            tooltip_with_shortcut(
                tr("Turns the picture by small amounts, clockwise for a positive value."),
                ["fine_rot_inc", "fine_rot_dec"],
            )
        )

        proc.slide_bw_btn.setToolTip(
            tooltip_with_shortcut(
                tr("B&W Slide: render the slide in black and white, for B&W reversal film or a color slide."),
                "toggle_slide_bw",
            )
        )
        proc.lock_bounds_btn.setToolTip(
            tooltip_with_shortcut(
                tr("Lock Bounds: keep this frame's measured black and white points, even when the crop or Roll Analysis changes."),
                "lock_bounds_toggle",
            )
        )
        proc.use_cast_avg_btn.setToolTip(
            tooltip_with_shortcut(
                tr("Color negatives only: use the roll's gray balance for Cast Removal, so frames under one light match."),
                "cast_average_toggle",
            )
        )
        self.fade_sidebar.fade_white_anchor_btn.setToolTip(
            tooltip_with_shortcut(
                tr("Remove Stain: makes the clear areas white again, for a faded slide whose highlights turned yellow."),
                "fade_white_anchor_toggle",
            )
        )
        self.fade_sidebar.fade_auto_red_btn.setToolTip(
            tooltip_with_shortcut(
                tr(
                    "Restore Range: sets Red Survival from the frame's range and keeps it through each Estimate; off gives Estimate's Red back."
                ),
                "fade_auto_red",
            )
        )
        proc.analysis_buffer_slider.setToolTip(
            tooltip_with_shortcut(
                tr("Ignores a border around the frame when measuring, so film edges and holders do not count."),
                ["analysis_buffer_inc", "analysis_buffer_dec"],
            )
        )
        proc.luma_range_clip_slider.setToolTip(
            tooltip_with_shortcut(
                tr(
                    "How tightly black and white are set: positive gives more contrast, and negative keeps more shadow and highlight detail."
                ),
                ["luma_range_clip_inc", "luma_range_clip_dec"],
            )
        )
        proc.color_range_clip_slider.setToolTip(
            tooltip_with_shortcut(
                tr("How tightly the color balance is set: positive balances more strongly, and negative is gentler."),
                ["color_range_clip_inc", "color_range_clip_dec"],
            )
        )
        exp.white_point_slider.setToolTip(
            tooltip_with_shortcut(
                tr(
                    "White Point: how early the highlights reach white, as a printer sets with exposure; higher is brighter, lower brings back detail."
                ),
                ["white_point_inc", "white_point_dec"],
            )
        )
        exp.black_point_slider.setToolTip(
            tooltip_with_shortcut(
                tr("Black Point: how early the shadows reach maximum black; higher lifts the blacks, lower makes them deeper."),
                ["black_point_inc", "black_point_dec"],
            )
        )

        sen.crosstalk_strength_slider.setToolTip(
            tooltip_with_shortcut(
                tr("How much crosstalk correction to apply; run Roll Analysis again after a change."),
                ["separation_inc", "separation_dec"],
            )
        )
        lab.chroma_denoise_slider.setToolTip(
            tooltip_with_shortcut(
                tr("Removes colored speckles and keeps the film grain."),
                ["chroma_denoise_inc", "chroma_denoise_dec"],
            )
        )
        lab.saturation_slider.setToolTip(
            tooltip_with_shortcut(
                tr("Color strength. 1 is unchanged, 0 is black and white."),
                ["saturation_inc", "saturation_dec"],
            )
        )
        lab.skin_protection_slider.setToolTip(tr("Keeps skin tones from getting too strong in color. 0 is off."))
        paper.dye_separation_slider.setToolTip(
            tooltip_with_shortcut(
                tr("Color strength in the print, through the paper's dyes. 1 is unchanged."),
                ["dye_separation_inc", "dye_separation_dec"],
            )
        )
        paper.separation_damping_slider.setToolTip(
            tooltip_with_shortcut(
                tr("Puts more of the Dye Separation change on dull colors and less on strong ones."),
                ["separation_damping_inc", "separation_damping_dec"],
            )
        )
        exp.preflash_slider.setToolTip(
            tooltip_with_shortcut(
                tr("Preflash: brings back detail in the brightest areas, and also lowers contrast a little."),
                ["preflash_inc", "preflash_dec"],
            )
        )
        lab.clahe_slider.setToolTip(
            tooltip_with_shortcut(
                tr("Adds local contrast to bring out detail, but strong values can look unnatural."),
                ["clahe_inc", "clahe_dec"],
            )
        )
        lab.sharpen_slider.setToolTip(
            tooltip_with_shortcut(
                tr("Sharpens detail without colored edges."),
                ["sharpen_inc", "sharpen_dec"],
            )
        )
        lab.sharpen_method_combo.setToolTip(
            tr("Unsharp Mask makes edges crisper, and Deconvolution undoes the scanner's blur when Radius is the blur size.")
        )
        lab.sharpen_radius_slider.setToolTip(tr("Size of the detail to sharpen, in pixels: small for fine grain, larger for soft scans."))
        lab.sharpen_masking_slider.setToolTip(tr("Sharpens only edges, so sky, skin and grain stay smooth."))
        lab.grain_slider.setToolTip(tr("Smooths the film grain and keeps edges sharp, at the full size of the scan."))
        lab.glow_slider.setToolTip(
            tooltip_with_shortcut(
                tr("A soft glow around bright areas, like the soft focus of a minilab scanner."),
                ["glow_inc", "glow_dec"],
            )
        )
        lab.halation_slider.setToolTip(
            tooltip_with_shortcut(
                tr("A red glow around bright areas, as some films give."),
                ["halation_inc", "halation_dec"],
            )
        )

        ret.pick_dust_btn.setToolTip(
            tooltip_with_shortcut(
                tr("Heal: click or paint over a defect, and NegPy rebuilds it from matching film nearby."),
                "pick_dust",
            )
        )
        ret.clone_btn.setToolTip(
            tooltip_with_shortcut(
                tr("Clone: Alt-click to pick an area, then copy its film over a defect."),
                "clone_tool",
            )
        )
        ret.threshold_slider.setToolTip(
            tooltip_with_shortcut(
                tr("How easily dust specks are found: lower finds more but can remove real detail, and 1 is off."),
                ["threshold_inc", "threshold_dec"],
            )
        )
        ret.hair_threshold_slider.setToolTip(
            tooltip_with_shortcut(
                tr("How easily hairs are found: lower finds more, and 1 is off."),
                ["hair_threshold_inc", "hair_threshold_dec"],
            )
        )
        ret.auto_size_slider.setToolTip(
            tooltip_with_shortcut(
                tr("Largest dust size to remove, where larger values can remove real detail."),
                ["auto_size_inc", "auto_size_dec"],
            )
        )
        ret.manual_size_slider.setToolTip(
            tooltip_with_shortcut(
                tr("Radius of the manual heal brush"),
                ["manual_size_inc", "manual_size_dec"],
            )
        )

        ton.selenium_slider.setToolTip(
            tooltip_with_shortcut(
                tr("Selenium toner, B&W negatives only: deeper, cooler blacks."),
                ["selenium_inc", "selenium_dec"],
            )
        )
        ton.sepia_slider.setToolTip(
            tooltip_with_shortcut(
                tr("Sepia toner, B&W negatives only: warm brown tones, from the highlights down."),
                ["sepia_inc", "sepia_dec"],
            )
        )
        ton.shadow_hue_slider.setToolTip(
            tooltip_with_shortcut(
                tr("Color added to the shadows."),
                ["shadow_hue_inc", "shadow_hue_dec"],
            )
        )
        ton.shadow_str_slider.setToolTip(
            tooltip_with_shortcut(
                tr("How much color is added to the shadows."),
                ["shadow_strength_inc", "shadow_strength_dec"],
            )
        )
        ton.highlight_hue_slider.setToolTip(
            tooltip_with_shortcut(
                tr("Color added to the highlights."),
                ["highlight_hue_inc", "highlight_hue_dec"],
            )
        )
        ton.highlight_str_slider.setToolTip(
            tooltip_with_shortcut(
                tr("How much color is added to the highlights."),
                ["highlight_strength_inc", "highlight_strength_dec"],
            )
        )

        fin.vignette_burn_slider.setToolTip(
            tooltip_with_shortcut(
                tr("Darkens (positive) or lightens (negative) the edges of the print. 0 is off."),
                ["vignette_str_inc", "vignette_str_dec"],
            )
        )
        fin.vignette_size_slider.setToolTip(
            tooltip_with_shortcut(
                tr("How far the effect reaches into the picture."),
                ["vignette_size_inc", "vignette_size_dec"],
            )
        )
        fin.vignette_roundness_slider.setToolTip(tr("Shape: 0 is round, like a lens; 1 follows the edges of the print."))
        fin.border_slider.setToolTip(
            tooltip_with_shortcut(
                tr("Border width. 0 is no border."),
                ["border_size_inc", "border_size_dec"],
            )
        )

    _DIPTYCH_HINT = tr("Diptych: the edits belong to the halves. Turn Half Frame Mode on to edit either one.")

    def _set_read_only(self, read_only: bool) -> None:
        """A diptych renders from the two halves' own configs, so this panel drives nothing.

        Announced on the transition rather than as a tooltip: Qt gives no tooltip to a
        disabled widget.
        """
        if read_only == self._read_only:
            return
        self._read_only = read_only
        for page in self.pages:
            page["widget"].setEnabled(not read_only)
        if read_only:
            self.controller.set_status(self._DIPTYCH_HINT, 6000)

    def _sync_all_sidebars(self) -> None:
        """Force all sidebar panels to update their widgets from current AppState."""
        BaseSlider.stepped = False
        from negpy.features.process.path import is_mono

        self._set_read_only(self.controller.active_diptych() is not None)
        self._synced_config = self.controller.state.config
        process = self.controller.state.config.process
        self.color_section.setVisible(not is_mono(process) or bool(process.source_color))
        color_negative = process.process_mode == ProcessMode.C41
        self.auto_wb_roll_btn.setVisible(color_negative)
        self.auto_wb_roll_btn.setEnabled(color_negative)  # a hidden button still answers its key
        self.altproc_section.setVisible(process.process_mode == ProcessMode.BW)
        self.process_sidebar.sync_ui()
        self.roll_sidebar.sync_ui()
        self.color_sidebar.sync_ui()
        self.tone_sidebar.sync_ui()
        self.paper_sidebar.sync_ui()
        self.geometry_sidebar.sync_ui()
        self.lab_sidebar.sync_ui()
        self.altproc_sidebar.sync_ui()
        self.toning_sidebar.sync_ui()
        self.retouch_sidebar.sync_ui()
        self.local_sidebar.sync_ui()
        self.finish_sidebar.sync_ui()
        self.presets_sidebar.sync_ui()
        self.flatfield_sidebar.sync_ui()
        self.autocrop_sidebar.sync_ui()
        self.lens_sidebar.sync_ui()
        self.trichrome_sidebar.sync_ui()
        self.half_frame_sidebar.sync_ui()
        self.sensor_sidebar.sync_ui()
        self.fade_sidebar.sync_ui()
        self.demosaic_sidebar.sync_ui()
        self.scan_setup_sidebar.sync_ui()
        self._sync_scan_setup()
        self._sync_card_status()
        # Scope first: the tab headers refresh at the end of the modified pass and read
        # each card's Reset to Roll state.
        self._sync_scope_buttons()
        self._sync_modified_dots()
        self._sync_flat_scan()
        self.synced.emit()

    def _sync_flat_scan(self) -> None:
        """Gray the body of each print-only card and show the hint on its tab while Flat Scan is on.

        The header stays live, and a diptych's page-level disable layers over this.
        """
        flat = self.controller.state.flat_peek
        blocked = set()
        for attr, section in _PRINT_ONLY_CARDS.items():
            card_blocked = flat and not reaches_flat_master(section)
            getattr(self, attr).content_area.setEnabled(not card_blocked)
            if card_blocked:
                blocked.add(attr)
        self._sync_pick_better_btn()
        self.roll_flat_scan_hint.setVisible(flat and not self.process_sidebar.use_cast_avg_btn.isHidden())
        self.auto_mirror_btn.setEnabled(not self.tone_sidebar.flat_blocked("exposure", *TONE_FIELDS))
        for page in self.pages:
            hint = self.flat_scan_hints.get(page["key"])
            if hint is not None:
                hint.setVisible(any(a in blocked for a in page["sections"]))

    _raw_decode_held_by: Optional[str] = None
    _optics_held_by: Optional[str] = None

    def _sync_scan_setup(self) -> None:
        """The scanning setup decides which rig cards show: Raw Decode and Optics are a camera's,
        Trichrome a narrowband camera's. A card or row that holds a setting stays in view."""
        state = self.controller.state
        capture, light = resolved_rig(self.controller.session)
        camera = capture == "camera"
        cfg = state.config
        self.trichrome_sidebar.setVisible(
            (camera and light == "narrowband") or bool(self.controller.rgb_scan_mode_for_roll(state.active_roll_id))
        )
        self.sensor_section.setVisible(self.sensor_sidebar.has_controls())
        slide = render_path(cfg.process) is not RenderPath.PRINT
        self.fade_section.setVisible(slide)
        self.baseline_slide_hint.setVisible(slide)
        self.process_sidebar.baseline_bar.setVisible(not slide)
        self.roll_sidebar.setVisible(not slide)
        self.roll_sidebar.no_roll_hint.setVisible(not slide and not state.active_roll_id)
        raw_decode_edited = cfg.process.highlight_reconstruction != _DEFAULT_PROCESS.highlight_reconstruction
        locked_cards = self.controller.locked_roll_cards()
        optics_edited = (
            any(getattr(cfg.geometry, f) != getattr(_DEFAULT_GEOMETRY, f) for f in _LENS_FIELDS)
            or cfg.flatfield.apply
            or any(card in locked_cards for card in _SECTION_CARDS["optics"])
        )
        file_hash = state.current_file_hash
        if raw_decode_edited:
            self._raw_decode_held_by = file_hash
        if optics_edited:
            self._optics_held_by = file_hash
        # A setting turned off stays in reach until another frame opens.
        self.demosaic_section.setVisible(camera or raw_decode_edited or (bool(file_hash) and file_hash == self._raw_decode_held_by))
        self.optics_section.setVisible(camera or optics_edited or (bool(file_hash) and file_hash == self._optics_held_by))

    def _roll_sections(self) -> tuple:
        return (
            ("film", self.film_section),
            ("demosaic", self.demosaic_section),
            ("optics", self.optics_section),
            ("sensor", self.sensor_section),
            ("fade", self.fade_section),
            ("process", self.process_section),
            ("baseline", self.baseline_section),
        )

    def _sync_scope_buttons(self) -> None:
        """Each card's Frame | Roll choice, from each Roll-tab card's lock.

        Frames that are not one roll (a library search's results, several folders at once)
        read Frame with Roll disabled: every value there is the frame's own, since no roll
        spans them to hold a shared one. Saving them as a roll gives them one."""
        has_roll = self.controller.state.active_roll_id is not None
        locked_cards = self.controller.locked_roll_cards()
        roll_sections = self._roll_sections()
        revertible = self.controller.roll_revert_cards([card for key, _ in roll_sections for card in _SECTION_CARDS.get(key, (key,))])
        for section_key, section in roll_sections:
            cards = _SECTION_CARDS.get(section_key, (section_key,))
            locked = any(card in locked_cards for card in cards)
            section.set_scope_buttons(True, "frame" if locked or not has_roll else "roll", roll_enabled=has_roll)
            section.set_roll_revert(any(card in revertible for card in cards))

    def _sync_card_status(self) -> None:
        """What each closed rig card holds, on its header."""
        state = self.controller.state
        cfg = state.config
        assembly = [
            name
            for name, on in (
                (tr("Trichrome"), self.controller.rgb_scan_mode_for_roll(state.active_roll_id)),
                (tr("Half Frame"), self.controller.half_frame_mode_for_roll(state.active_roll_id)),
            )
            if on
        ]
        optics = [
            name
            for name, on in (
                (tr("Lens"), any(getattr(cfg.geometry, f) != getattr(_DEFAULT_GEOMETRY, f) for f in _LENS_FIELDS)),
                (tr("Flat Field"), cfg.flatfield.apply),
            )
            if on
        ]
        self.assembly_section.set_status(" · ".join(assembly) or tr("Off"))
        self.optics_section.set_status(" · ".join(optics) or tr("Off"))
        self.demosaic_section.set_status(self.demosaic_sidebar.summary())
        self.sensor_section.set_status(self.sensor_sidebar.summary())

    def revert_cards_to_roll(self, section_keys) -> None:
        """Every live card among *section_keys* back to the roll, as one undo step. A card
        the film mode has retired stays as it is."""
        live = [k for k in section_keys if not getattr(self, f"{k}_section").isHidden()]
        self.controller.revert_to_roll([card for k in live for card in _SECTION_CARDS.get(k, (k,))])

    def _frame_sections(self) -> tuple:
        return tuple((key, getattr(self, f"{key}_section")) for key in FRAME_CARD_FIELDS)

    def push_roll_cards(self) -> None:
        """The Roll tab bar's Apply: the roll takes every card this frame changed."""
        live = [key for key, section in self._roll_sections() if not section.isHidden()]
        self.controller.set_card_scope(tuple(card for key in live for card in _SECTION_CARDS.get(key, (key,))), "roll")
        self._sync_scope_buttons()

    def _on_scope_selected(self, key: str, scope: str) -> None:
        """Roll pushes the card out to the roll; Frame locks it here."""
        self.controller.set_card_scope(_SECTION_CARDS.get(key, key), scope)
        self._sync_scope_buttons()

    def _sync_clip_colors(self) -> None:
        self.tone_histogram.set_clip_colors(*palette_for(self.controller.state.color_vision).pair)

    def _update_histogram(self) -> None:
        """Repaint only when the render produced a new buffer."""
        buf = self.controller.state.last_metrics.get("histogram_raw")
        if buf is self._last_histogram_buf:
            return
        self._last_histogram_buf = buf
        from negpy.features.exposure.analysis import paper_limits

        # Under Proof Scopes the bins are the proofed print's, so the clip strips read its paper.
        self.tone_histogram.update_data(buf, paper_limits(self.controller.state.last_metrics.get("scope_lut")))
        self.color_histogram.update_data(buf)
        self.metering_histogram.update_data(buf)

    def _compare_sections(self) -> list[tuple[str, CollapsibleSection]]:
        """The creative cards a held eye turns off. The others change the framing or the scan reading."""
        return [
            ("color", self.color_section),
            ("tone", self.tone_section),
            ("paper", self.paper_section),
            ("lab", self.lab_section),
            ("altproc", self.altproc_section),
            ("toning", self.toning_section),
            ("local", self.local_section),
            ("finish", self.finish_section),
            ("retouch", self.retouch_section),
        ]

    def _card_off_config(self, key: str) -> WorkspaceConfig:
        """The edit with card *key* at the defaults its Reset gives."""
        from dataclasses import replace

        cfg = self.controller.state.config
        fields = {"color": COLOR_FIELDS, "tone": TONE_FIELDS, "paper": PAPER_FIELDS}.get(key)
        if fields is not None:
            mode = cfg.process.process_mode
            cfg = replace(cfg, exposure=replace(cfg.exposure, **{f: _default_exposure_field(f, mode) for f in fields}))
            if key == "tone":
                cfg = replace(cfg, exposure=replace(cfg.exposure, tone_version=_DEFAULT_EXPOSURE.tone_version))
                cfg = replace(cfg, process=replace(cfg.process, **{f: getattr(_DEFAULT_PROCESS, f) for f in POINT_FIELDS}))
            elif key == "color" and cfg.process.auto_wb:
                off = with_auto_wb(cfg.process, False)
                cfg = replace(cfg, process=replace(off, **{f: getattr(_DEFAULT_PROCESS, f) for f in AUTO_WB_FIELDS}))
            return cfg
        return replace(cfg, **{key: getattr(_DEFAULT_CONFIG, key)})

    def _reset_film_fields(self) -> None:
        """Film Mode and Positive both carry side effects their plain fields do not
        describe (a decode, the auto-meter defaults, the card's roll lock), so the reset
        goes through the same controller calls the two controls use."""
        proc = self.controller.state.config.process
        if proc.positive_source != _DEFAULT_PROCESS.positive_source:
            self.controller.set_positive_source(_DEFAULT_PROCESS.positive_source)
        if proc.slide_bw != _DEFAULT_PROCESS.slide_bw:
            self.controller.set_slide_bw(_DEFAULT_PROCESS.slide_bw)
        if proc.process_mode != _DEFAULT_PROCESS.process_mode:
            self.controller.set_process_mode(_DEFAULT_PROCESS.process_mode)

    def _reset_color_fields(self) -> None:
        self.controller.session.update_config(self._card_off_config("color"), persist=True)

    def _reset_tone_fields(self) -> None:
        self.controller.session.update_config(self._card_off_config("tone"), persist=True)

    def _reset_process_fields(self, fields, cards=()) -> None:
        """Calibration, Demosaic and Normalization all live on ProcessConfig, so each
        reset is scoped to its own fields -- a plain session.reset_section("process")
        would reset all three cards (and Film Mode, and Positive) at once. apply_config,
        not update_config: some of these fields are a decode or a source bake. *cards* lock
        as an edit by hand would, or the roll's value returns on the next load."""
        from dataclasses import replace

        cfg = self.controller.state.config
        new_proc = replace(cfg.process, **{f: getattr(_DEFAULT_PROCESS, f) for f in fields})
        self.controller.apply_config(replace(cfg, process=new_proc), persist=True)
        self.controller.sync_roll_card_locks(cards, cfg)

    def _reset_optics(self) -> None:
        self._reset_card_fields("lens")
        self._reset_card_fields("flatfield")

    def _sync_crop_block(self) -> None:
        """Crop controls are disabled while Auto-crop all frames runs (controller.crop_edits_blocked)."""
        enabled = not self.controller.crop_edits_blocked()
        for widget in (self.autocrop_sidebar, self.autocrop_section.reset_btn):
            widget.setEnabled(enabled)
        self.synced.emit()

    def _reset_geometry_fields(self) -> None:
        """Geometry's own fields alone: a plain session.reset_section("geometry") would
        take Crop and Lens Correction with it. A photo that Auto Orient turned stays upright."""
        from dataclasses import replace

        cfg = self.controller.state.config
        defaults = {f: getattr(_DEFAULT_GEOMETRY, f) for f in GEOMETRY_FIELDS} | {
            "rotation": found_rotation(_open_asset(self.controller.state))
        }
        new_geo = replace(cfg.geometry, rotated_by_hand=False, **defaults)
        new_geo = self.controller.keep_crop_on_photo(new_geo)
        self.controller.apply_config(replace(cfg, geometry=new_geo), persist=True)

    def _reset_crop_card(self) -> None:
        self.controller.reset_crop(**{f: getattr(_DEFAULT_GEOMETRY, f) for f in CROP_FIELDS if f.startswith("autocrop_")})

    def _reset_card_fields(self, card_key: str) -> None:
        """Reset one roll card through set_roll_default, so the reset follows the roll
        or locks away from it exactly as an edit by hand would."""
        section, fields = ROLL_DEFAULT_FIELDS[card_key]
        default = getattr(_DEFAULT_CONFIG, section)
        self.controller.set_roll_default(card_key, **{f: getattr(default, f) for f in fields})

    def _reset_exposure_fields(self, fields) -> None:
        """Reset only the given ExposureConfig fields to defaults (scoped section reset).
        A reset means the value the frame's own defaulting rules would carry, not the
        flat ExposureConfig default (_default_exposure_field)."""
        from dataclasses import replace

        cfg = self.controller.state.config
        exp = cfg.exposure
        defaults = {f: _default_exposure_field(f, cfg.process.process_mode) for f in fields}
        new_exp = replace(exp, **defaults)
        new_config = replace(cfg, exposure=new_exp)
        self.controller.session.update_config(new_config, persist=True)

    def _sync_modified_dots(self) -> None:
        """Update modified-indicator dots on collapsible section headers."""
        from negpy.features.process.path import is_mono

        cfg = self.controller.state.config
        _exp = _DEFAULT_EXPOSURE
        _lab = _DEFAULT_LAB
        _alt = _DEFAULT_ALTPROC
        _ton = _DEFAULT_TONING
        _geo = _DEFAULT_GEOMETRY
        _proc = _DEFAULT_PROCESS

        exp = cfg.exposure
        mode = cfg.process.process_mode
        # The card shows only the Filter in B&W, and the Filter only there.
        shown_color = ("bw_filter",) if is_mono(cfg.process) else tuple(f for f in COLOR_FIELDS if f != "bw_filter")
        color_count = sum(getattr(exp, f) != _default_exposure_field(f, mode) for f in shown_color)
        if mode == ProcessMode.C41 and cfg.process.auto_wb:
            color_count += 1 + (cfg.process.auto_wb_strength != _DEFAULT_PROCESS.auto_wb_strength)
        tone_count = sum(getattr(exp, f) != _default_exposure_field(f, mode) for f in TONE_FIELDS)
        tone_count += sum(getattr(cfg.process, f) != getattr(_proc, f) for f in POINT_FIELDS)
        paper_count = sum(
            getattr(exp, f) != _default_exposure_field(f, mode) and not unused_in_mode("exposure", f, cfg) for f in PAPER_FIELDS
        )

        lab = cfg.lab
        lab_count = sum(
            [
                lab.saturation != _lab.saturation and not unused_in_mode("lab", "saturation", cfg),
                # Skin Protection only steers a Chroma change, and Radius a sharpen.
                lab.skin_protection != _lab.skin_protection
                and lab.saturation != _lab.saturation
                and not unused_in_mode("lab", "skin_protection", cfg),
                lab.sharpen_radius != _lab.sharpen_radius and lab.sharpen > 0,
                lab.clahe_strength != _lab.clahe_strength,
                lab.sharpen != _lab.sharpen,
                lab.chroma_denoise != _lab.chroma_denoise and not unused_in_mode("lab", "chroma_denoise", cfg),
                lab.grain_reduction != _lab.grain_reduction,
                lab.glow_amount != _lab.glow_amount,
                lab.halation_strength != _lab.halation_strength,
            ]
        )

        alt = cfg.altproc
        altproc_count = sum(
            [
                alt.alt_process != _alt.alt_process,
                alt.lith_exposure != _alt.lith_exposure,
                alt.lith_snatch != _alt.lith_snatch,
                alt.lith_abruptness != _alt.lith_abruptness,
                alt.cyano_sensitizer != _alt.cyano_sensitizer,
                alt.cyano_exposure != _alt.cyano_exposure,
                alt.cyano_scale != _alt.cyano_scale,
                alt.cyano_bleach != _alt.cyano_bleach,
                alt.cyano_tannin != _alt.cyano_tannin,
                alt.sabattier_strength != _alt.sabattier_strength,
                alt.sabattier_reexposure != _alt.sabattier_reexposure,
                alt.sabattier_agitation != _alt.sabattier_agitation,
            ]
        )

        ton = cfg.toning
        toning_count = sum(
            [
                ton.selenium_strength != _ton.selenium_strength,
                ton.sepia_strength != _ton.sepia_strength,
                ton.gold_strength != _ton.gold_strength,
                ton.blue_strength != _ton.blue_strength,
                ton.copper_strength != _ton.copper_strength,
                ton.vanadium_strength != _ton.vanadium_strength,
                ton.shadow_tint_hue != _ton.shadow_tint_hue,
                ton.shadow_tint_strength != _ton.shadow_tint_strength,
                ton.highlight_tint_hue != _ton.highlight_tint_hue,
                ton.highlight_tint_strength != _ton.highlight_tint_strength,
            ]
        )

        geo = cfg.geometry
        geometry_count = sum(getattr(geo, f) != getattr(_geo, f) for f in GEOMETRY_FIELDS if f != "rotation")
        geometry_count += turned_by_hand(geo, _open_asset(self.controller.state))
        # A rect counts once, as a hand-drawn crop; an auto rect is Auto Crop's result.
        autocrop_count = sum(getattr(geo, f) != getattr(_geo, f) for f in CROP_FIELDS if f not in ("crop_rect", "crop_detect_key"))
        autocrop_count += has_manual_crop(geo)
        lens_count = sum(getattr(geo, f) != getattr(_geo, f) for f in _LENS_FIELDS)

        proc = cfg.process
        film_count = sum(getattr(proc, f) != getattr(_proc, f) for f in _FILM_FIELDS)
        process_count = sum(getattr(proc, f) != getattr(_proc, f) for f in _METERING_FIELDS if not f.endswith("_at"))
        demosaic_count = sum(getattr(proc, f) != getattr(_proc, f) for f in _DEMOSAIC_FIELDS)
        sensor_count = sum(getattr(proc, f) != getattr(_proc, f) for f in _SENSOR_FIELDS)
        fade_count = sum(getattr(proc, f) != getattr(_proc, f) for f in _FADE_FIELDS)

        ff = cfg.flatfield
        _ff = _DEFAULT_FLATFIELD
        flatfield_count = sum(
            [
                ff.apply != _ff.apply,
                ff.profile_id != _ff.profile_id,
            ]
        )

        ret = cfg.retouch
        _ret = _DEFAULT_RETOUCH
        # Every repair that reaches the pixels, and each setting while it steers one. The Clone
        # brush settings only set the next stroke, which keeps its own copy.
        ir_on = ret.ir_dust_remove and self.controller.state.has_ir
        ice_on = ir_on and self.controller.state.ice_readable and ret.ir_engine == IR_ICE
        retouch_count = sum(
            [
                ret.dust_remove,
                ir_on,
                len(ret.manual_dust_spots),
                len(ret.manual_heal_strokes),
                len(ret.scratch_lines),
                len(ret.dust_exclusion_strokes),
                len(ret.clone_strokes),
                *(
                    (getattr(ret, f) != getattr(_ret, f) for f in ("dust_threshold", "dust_hair_threshold", "dust_size"))
                    if ret.dust_remove
                    else ()
                ),
                ir_on and not ice_on and ret.ir_threshold != _ret.ir_threshold,
                ice_on and ret.ice_threshold != _ret.ice_threshold,
                ice_on and ret.ice_fine,
                bool(ret.scratch_lines) and ret.scratch_threshold != _ret.scratch_threshold,
            ]
        )

        _fin = _DEFAULT_FINISH
        fin = cfg.finish
        finish_count = sum(
            [
                fin.vignette_stops != _fin.vignette_stops,
                fin.vignette_size != _fin.vignette_size,
                fin.vignette_roundness != _fin.vignette_roundness,
                fin.carrier_width != _fin.carrier_width,
                fin.carrier_rough != _fin.carrier_rough,
                fin.carrier_flare != _fin.carrier_flare,
                fin.carrier_corner != _fin.carrier_corner,
                fin.border_size != _fin.border_size,
                fin.border_color != _fin.border_color,
                fin.border_bottom_weight != _fin.border_bottom_weight,
                fin.border_match_paper != _fin.border_match_paper,
            ]
        )

        self.film_section.set_modified(film_count)
        self.color_section.set_modified(color_count)
        older_tone = render_path(cfg.process) is RenderPath.PRINT and exp.tone_version != _exp.tone_version
        self.tone_section.set_modified(tone_count, older_tone)
        self.paper_section.set_modified(paper_count)
        self.lab_section.set_modified(lab_count)
        self.altproc_section.set_modified(altproc_count)
        self.toning_section.set_modified(toning_count)
        self.geometry_section.set_modified(geometry_count)
        self.autocrop_section.set_modified(autocrop_count)
        self.optics_section.set_modified(lens_count + flatfield_count)
        self.process_section.set_modified(process_count)
        # The picked roll counts against Roll Analysis, the card it sits on.
        self.baseline_section.set_modified(
            sum(getattr(proc, f) != getattr(_proc, f) for f in _BASELINE_FIELDS) + (proc.roll_name is not None)
        )
        self.retouch_section.set_modified(retouch_count)
        # Presets and the two Scan sections stay out: they own no WorkspaceConfig fields.
        self.sensor_section.set_modified(sensor_count)
        self.fade_section.set_modified(fade_count)
        self.demosaic_section.set_modified(demosaic_count)
        self.local_section.set_modified(len(cfg.local.masks))
        self.finish_section.set_modified(finish_count)
        for header in self.tab_headers:
            header.refresh()
        self.modified_synced.emit()

    def _sync_tool_buttons(self) -> None:
        """Updates toggle button states to match active_tool."""
        self.geometry_sidebar.sync_ui()
        self.local_sidebar.sync_ui()
        self.process_sidebar.sync_ui()
        # Retouch's heal and scratch toggles and the color sidebar's WB picker follow active_tool too.
        self.retouch_sidebar.sync_ui()
        self.color_sidebar.sync_ui()
