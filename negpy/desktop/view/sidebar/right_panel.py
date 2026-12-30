from negpy.kernel.system.i18n import tr
from typing import Any, Dict, Optional

import numpy as np
from PyQt6.QtCore import QPoint, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
    QHBoxLayout,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from negpy.desktop import new_roll
from negpy.desktop.controller import AppController
from negpy.desktop.session import RETOUCH_TOOLS, ToolMode
from negpy.desktop.view.shortcut_registry import tooltip_with_shortcut
from negpy.desktop.view.sidebar.basic import BasicSidebar
from negpy.desktop.view.sidebar.controls_panel import ControlsPanel
from negpy.desktop.view.sidebar.export import ExportSidebar
from negpy.desktop.view.sidebar.favourites import FavouritesSidebar
from negpy.desktop.view.sidebar.history import HistoryPanel
from negpy.desktop.view.sidebar.library_tree import LibraryTree
from negpy.desktop.view.sidebar.metadata import MetadataSidebar
from negpy.desktop.view.sidebar.nfr import NfrFramePanel, NfrRollPanel, prompt_nfr_archive
from negpy.desktop.view.styles.color_vision import palette_for
from negpy.desktop.view.styles.templates import (
    CARD_RAIL,
    wrap_tooltip,
)
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.segmented_choice import CompactToggle, SegmentedChoice
from negpy.desktop.view.widgets.sliders import align_slider_columns
from negpy.desktop.view.widgets.charts import (
    CURVE_VIEWS,
    ZONE_STRIP_WIDTH,
    ChartWell,
    PhotometricCurveWidget,
    ScopeRow,
    StepWedgeWidget,
    VectorscopeWidget,
    WaveformWidget,
    ZoneStripWidget,
)
from negpy.desktop.view.widgets.collapsible import (
    PANE_GAP,
    PANE_GAP_FOLDED,
    CollapsibleSection,
    fit_pane,
    make_section,
)
from negpy.desktop.view.widgets.fold import Fold, FoldButton
from negpy.desktop.view.widgets.gear_library_panel import GearLibraryPanel
from negpy.desktop.view.widgets.sub_tabs import PageScroll, PageStack, above_pages, held_page, tab_page
from negpy.desktop.view.widgets.tab_header import TabHeader, tab_caption
from negpy.features.process.path import is_mono
from negpy.desktop.view.widgets.stats import FactsLine, NegativeStatsWidget, ZonePlacementRows
from negpy.desktop.view.widgets.new_roll_dialog import NewRollDialog
from negpy.services.assets.gear import GearProfiles
from negpy.desktop.view.widgets.overflow_bar import OverflowBar
from negpy.desktop.view.widgets.panel_tab import PanelTab

_FILM_BASE_TIP = tr(
    "Film Base: click the clear film between frames to set the base these readouts measure from, for the open roll or this frame."
)
_SCAN_BASE_TIP = tr("Base Relative: line up each channel at its film base, so the channels compare at one height.")

# The section that hosts each canvas tool that works only while its tab shows.
_TOOL_SECTIONS = {
    **dict.fromkeys(RETOUCH_TOOLS, "retouch_section"),
    **dict.fromkeys((ToolMode.LOCAL_DRAW, ToolMode.LOCAL_OVAL, ToolMode.LOCAL_GRADIENT), "local_section"),
}

# ControlsPanel sections built into the Roll tab (_build_roll_page): reveal_section routes them to the Roll group.
_ROLL_SECTION_ATTRS = frozenset(
    {
        "assembly_section",
        "sensor_section",
        "fade_section",
        "demosaic_section",
        "baseline_section",
        "process_section",
        "optics_section",
    }
)


_TAB_ICONS = {
    "library": "np.bookshelf",
    "roll": "np.film-strip-fill",
    "frame": "ph.image",
    "metadata": "ph.tag",
    "export": "ph.export",
    "scan": "np.scanner",
    "basic": "np.sliders",
    "geometry": "ph.crop",
    "tone": "np.sun-half",
    "color": "ph.palette",
    "finish": "ph.magic-wand",
    "history": "ph.clock-counter-clockwise",
}

# Frame tabs that show only their icon, after the workflow tabs.
_ICON_TABS = ("history",)

# A tab saved as an index, in this tab order.
_INDEXED_GROUPS = ("roll", "frame", "metadata", "gear", "export", "scan")
_INDEXED_FRAME_TABS = ("geometry", "tone", "color", "finish", "favourites", "history")

# On a shorter screen Analysis starts closed, so the first card's sliders fit under the tabs.
_ANALYSIS_MIN_SCREEN = 1000
# Constant horizontal hints so switching tabs or hiding Analysis never resizes the dock or canvas.
_PANEL_MIN_WIDTH = 340
_PANEL_DEFAULT_WIDTH = 508


def _scoped_rgb(scope_lut: Any, rgb: Any) -> Any:
    """A hovered pixel's encoded R, G, B as the scopes binned it: through the proof under Proof Scopes."""
    if not isinstance(scope_lut, np.ndarray):
        return rgb
    from negpy.infrastructure.display.icc_lut import apply_lut_f32

    px = np.clip(np.asarray(rgb, dtype=np.float32)[:3], 0.0, 1.0).reshape(1, 1, 3)
    return tuple(float(v) for v in apply_lut_f32(px, scope_lut)[0, 0])


def saved_group_key(saved: object, keys: list[str]) -> str:
    """The tab to open from the saved setting: a tab key, or an index; Gear is part of Metadata."""
    if isinstance(saved, int) and not isinstance(saved, bool):
        saved = _INDEXED_GROUPS[saved] if 0 <= saved < len(_INDEXED_GROUPS) else ""
    if saved == "gear":
        saved = "metadata"
    return saved if isinstance(saved, str) and saved in keys else ("roll" if "roll" in keys else keys[0])


def saved_frame_tab(saved: object, keys: list[str]) -> int:
    """The Frame tab to open from the saved setting: a tab key, or an index."""
    if isinstance(saved, int) and not isinstance(saved, bool):
        saved = _INDEXED_FRAME_TABS[saved] if 0 <= saved < len(_INDEXED_FRAME_TABS) else ""
    return keys.index(saved) if isinstance(saved, str) and saved in keys else 0


def analysis_starts_open(screen) -> bool:
    return screen is None or screen.availableGeometry().height() >= _ANALYSIS_MIN_SCREEN


def default_analysis_split(screen) -> list[int]:
    height = screen.availableGeometry().height() if screen is not None else 1080
    top = min(320, height * 3 // 10)
    return [top, max(600, height - top)]


class RightPanel(QWidget):
    """Right sidebar panel: a flat tab switcher across Library / Roll / Frame / Metadata / Export /
    Scan, in the order an edit moves through them. Analysis is pinned above or below Roll and Frame. Metadata
    pins its Preview above its own sub-tabs, and Export and Scan pin the card with their button on top."""

    analysis_overlay_changed = pyqtSignal()

    def __init__(self, controller: AppController, library_tree: Optional[LibraryTree] = None):
        super().__init__()
        self.controller = controller
        self.library_tree = library_tree or LibraryTree(controller)
        # Canvas tool suspended by leaving its tab; restored on return.
        self._suspended_tool = None
        self._defer_tool_sync = False
        self._group_keys: list[str] = []
        self._default_width = _PANEL_DEFAULT_WIDTH
        self._min_width = _PANEL_MIN_WIDTH
        # (histogram_color, (workspace space, proof), fraction) of the last gamut read-out.
        self._gamut_frac_cache: Optional[tuple] = None

        self._init_ui()
        self._default_width = max(
            _PANEL_DEFAULT_WIDTH,
            self.group_switcher.sizeHint().width(),
            self.switcher.sizeHint().width(),
        )
        # The widest page or the chart row sets the least width: a translation can need more than the constant.
        chart_row = self._chart_tools.minimumSize().width() + 4 * CARD_RAIL
        self._min_width = max(_PANEL_MIN_WIDTH, chart_row, *(s.least_width() for s in self.findChildren(PageScroll)))
        self._connect_signals()

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(self._min_width, super().minimumSizeHint().height())

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(self._default_width, super().sizeHint().height())

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        frame_page = self._build_frame_page()
        roll_page = self._build_roll_page()

        self.export_sidebar = ExportSidebar(self.controller)
        self.metadata_sidebar = MetadataSidebar(self.controller)
        self.gear_panel = GearLibraryPanel(current_config_fn=lambda: self.controller.state.config, repo=self.controller.session.repo)
        self.metadata_sidebar.attach_gear_panel(self.gear_panel)

        from negpy.desktop.view.sidebar.scan import ScanSidebar
        from negpy.desktop.view.sidebar.scan_output import ScanOutputPanel
        from negpy.desktop.view.sidebar.scanlight import ScanlightSidebar

        self.scan_output = ScanOutputPanel(self.controller.session.repo)
        self.scan_sidebar = ScanSidebar(self.controller, self.scan_output)
        self.scanlight_sidebar = ScanlightSidebar(self.controller, self.scan_output)
        self.scan_page = self._build_scan_page()

        library_page = make_section(
            self.controller.session.repo, tr("Library"), "library", self.library_tree, "np.bookshelf", header=False, pane=True
        )
        self.library_tree.add_toolbar_button(library_page.info_btn)

        # (key, label, content_widget)
        group_specs = [
            ("library", tr("Library"), library_page),
            ("roll", tr("Roll"), roll_page),
            ("frame", tr("Frame"), frame_page),
            ("metadata", tr("Metadata"), self.metadata_sidebar),
            ("export", tr("Export"), self.export_sidebar),
            ("scan", tr("Scan"), self.scan_page),
        ]

        # Spills into a » menu when the panel is narrowed.
        self.group_switcher = OverflowBar(
            height=58,
            min_item=PanelTab.min_width([spec[1] for spec in group_specs], stacked=True),
            inset=CARD_RAIL - THEME.space_xs,
        )
        self.group_stack = PageStack()

        self._group_buttons: list[PanelTab] = []
        self._group_tooltips: list[str] = []
        self._active_group = 0
        self._scan_group_index = -1

        for i, (key, tooltip, content) in enumerate(group_specs):
            btn = PanelTab(_TAB_ICONS[key], tooltip, stacked=True)
            btn.setToolTip(tooltip)
            btn.clicked.connect(lambda _checked=False, idx=i: self._switch_group(idx))
            self.group_switcher.add_button(btn, tooltip)

            # These pages scroll inside, beside a pinned part; every other page scrolls whole.
            page = content if key in ("library", "roll", "frame", "metadata", "export", "scan") else PageScroll(content)
            self.group_stack.addWidget(page)
            self._group_buttons.append(btn)
            self._group_keys.append(key)
            self._group_tooltips.append(tooltip)
            if key == "scan":
                self._scan_group_index = i

        # Vertical splitter lets the user resize Analysis vs. the tabs
        self.splitter = QSplitter(Qt.Orientation.Vertical)
        self.splitter.setObjectName("panel_vsplitter")
        self.splitter.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        self.splitter.addWidget(self.analysis_section)
        self.splitter.addWidget(self._build_phone_preview_split())
        analysis_open = self.analysis_section.toggle_button.isChecked()
        self.splitter.setHandleWidth(PANE_GAP if analysis_open else PANE_GAP_FOLDED)
        self.splitter.handle(1).setEnabled(analysis_open)
        self.splitter.setCollapsible(0, False)
        self.splitter.setCollapsible(1, False)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)

        repo = self.controller.session.repo
        saved_sizes = repo.get_global_setting("analysis_splitter_sizes")
        if isinstance(saved_sizes, list) and len(saved_sizes) == 2:
            sizes = [int(s) for s in saved_sizes]
        else:
            sizes = default_analysis_split(QApplication.primaryScreen())
        self.splitter.setSizes(sizes)
        self.splitter.splitterMoved.connect(self._on_analysis_splitter_moved)

        # Collapsing the Analysis section hands its splitter space back to the tabs and pins
        # the header at the edge, instead of leaving a large empty pane.
        self._analysis_expanded_size = sizes[0]
        self._analysis_split_shown = False
        self.analysis_section.expanded_changed.connect(self._resize_splitter_for_analysis)
        self._place_analysis(self.controller.session.state.analysis_below)

        layout.addWidget(self.group_switcher)
        layout.addWidget(self.splitter, 1)

        self.apply_shortcut_tooltips()

        self._switch_group(self._group_keys.index(saved_group_key(repo.get_global_setting("right_panel_group", "roll"), self._group_keys)))

    def _build_frame_page(self) -> QWidget:
        """The Analysis section, and a second, inner tab switcher for the per-image
        workflow control groups and History -- everything that changes what
        the canvas shows for the one loaded frame."""
        page = QWidget()
        page_layout = QVBoxLayout(page)
        page_layout.setContentsMargins(0, THEME.space_xs, 0, 0)
        page_layout.setSpacing(THEME.space_sm)

        analysis_content = QWidget()
        analysis_layout = QVBoxLayout(analysis_content)
        analysis_layout.setContentsMargins(0, 0, 0, 0)
        analysis_layout.setSpacing(THEME.space_sm)

        self.curve_widget = PhotometricCurveWidget()
        self.waveform_widget = WaveformWidget()
        self.parade_widget = WaveformWidget(parade=True)
        self.vectorscope_widget = VectorscopeWidget()
        self.step_wedge = StepWedgeWidget()
        self.zone_strip = ZoneStripWidget()
        self.zone_placement = ZonePlacementRows()
        self.stats_widget = NegativeStatsWidget()
        self._clip_fracs: tuple = (None, None)
        self._usable_span: tuple[int, int] | None = None
        self._scope_lut: Any = None
        self._hover_x: float | None = None
        self._scan_bounds: Any = None
        self._scan_full_scale: Any = None
        self._scan_base_density: Any = None
        self._scan_base_source = ""

        repo = self.controller.session.repo
        self.scale_btn = CompactToggle(
            "np.log", tr("Log Scale: shows small areas, such as clipped ends, that the linear scale hides"), icon_size=18
        )
        self.scale_btn.setChecked(bool(repo.get_global_setting("histogram_log_scale")))
        self.curve_widget.set_log_scale(self.scale_btn.isChecked())
        self.waveform_widget.set_log_scale(self.scale_btn.isChecked())
        self.parade_widget.set_log_scale(self.scale_btn.isChecked())
        self.scale_btn.toggled.connect(self._on_histogram_scale)

        self.chart_stack = QStackedWidget()
        self.chart_stack.addWidget(self.curve_widget)
        self.chart_stack.addWidget(self.waveform_widget)
        self.chart_stack.addWidget(self.parade_widget)
        self.chart_stack.addWidget(self.vectorscope_widget)
        self.view_btn = SegmentedChoice(
            (
                ("np.curve-s", tr("Curve")),
                ("ph.activity", tr("Waveform")),
                ("ph.columns", tr("Parade")),
                ("ph.crosshair", tr("Vectorscope")),
            ),
            tr("Analysis chart"),
            data=("curve", "waveform", "parade", "vectorscope"),
            icon_only=(0, 1, 2, 3),
            compact=True,
        )
        self.view_btn.set_choice_tooltip(
            0, tr("Curve: the paper curve, from the negative's tones along the bottom to the print's up the side")
        )
        self.view_btn.set_choice_tooltip(1, tr("Waveform: the print's tones across the frame, column by column, on the zone scale"))
        self.view_btn.set_choice_tooltip(
            2,
            tr("Parade: red, green and blue side by side, where a gray subject sits at one height in all three."),
        )
        self.view_btn.set_choice_tooltip(
            3, tr("Vectorscope: the print's colors on the a*b* plane, where a cast, a toner or a split tone shows")
        )
        for i in range(self.view_btn.count()):
            self.chart_stack.widget(i).setAccessibleName(self.view_btn.choice_text(i))
        # Restored before the handler connects: it reaches widgets built further down.
        saved_view = self.view_btn.findData(repo.get_global_setting("analysis_view", "curve"))
        self.view_btn.setCurrentIndex(max(0, saved_view))
        self.controller.state.active_analysis_view = str(self.view_btn.currentData() or "curve")
        self.view_btn.currentChanged.connect(self._on_analysis_view)
        self.chart_stack.setCurrentIndex(self.view_btn.currentIndex())
        self._sync_scale_btn()

        self.curve_view_btn = SegmentedChoice(
            (("np.film-strip-fill", tr("Negative")), ("ph.image", tr("Print")), ("np.square-split-horizontal", tr("Both"))),
            tr("Curve view"),
            data=CURVE_VIEWS,
            icon_only=(0, 1, 2),
            compact=True,
        )
        self.curve_view_btn.set_choice_tooltip(0, tr("Negative: the scan's tones on the curve, over the step wedge"))
        self.curve_view_btn.set_choice_tooltip(1, tr("Print: the print's red, green and blue tones, over the zone strip"))
        self.curve_view_btn.set_choice_tooltip(2, tr("Both: the curve with the scan's and the print's tones on one plot"))
        self.curve_view_btn.setCurrentIndex(max(0, self.curve_view_btn.findData(repo.get_global_setting("analysis_curve_view", "both"))))
        self.curve_view_btn.currentChanged.connect(self._on_curve_view)

        self._wedge_available = False
        self._zones_available = False

        self.parade_overlay_btn = CompactToggle("ph.stack", tr("Parade Overlay: R, G and B on one plot, white where they agree"))
        self.parade_overlay_btn.setChecked(bool(repo.get_global_setting("parade_overlay", False)))
        self.parade_overlay_btn.toggled.connect(self._on_parade_overlay)
        self.scan_base_btn = CompactToggle("ph.ruler", _SCAN_BASE_TIP)
        self.scan_base_btn.setChecked(bool(repo.get_global_setting("scan_parade_base_relative", False)))
        self.scan_base_btn.toggled.connect(self._on_scan_base)
        self.parade_widget.set_base_relative(self.scan_base_btn.isChecked())
        self._sync_parade_overlay()
        self.controller.session.color_vision_changed.connect(self._sync_parade_overlay)
        self._sync_parade_tools()

        self._chart_tools = tool_row = QHBoxLayout()
        tool_row.setContentsMargins(0, 0, 0, 0)
        tool_row.addWidget(self.view_btn)
        tool_row.addStretch(1)
        tool_row.addWidget(self.curve_view_btn)
        tool_row.addWidget(self.scan_base_btn)
        tool_row.addWidget(self.parade_overlay_btn)
        tool_row.addWidget(self.scale_btn)

        analysis_layout.addLayout(tool_row)
        self.chart_row = ScopeRow(self.chart_stack, self.zone_strip)
        self.chart_well = ChartWell(self.chart_row, self.step_wedge)
        analysis_layout.addWidget(self.chart_well, 1)
        self._sync_strips()
        analysis_layout.addWidget(self.zone_placement, 0)
        self.facts_line = FactsLine()
        fold_btn = FoldButton()
        self.readouts_fold = Fold("analysis_readouts", self.stats_widget, fold_btn, names=tr("Clipping, Scan clip, Repair and Gamut"))
        self.stats_widget.warning_changed.connect(self.readouts_fold.set_warning)
        facts_row = QHBoxLayout()
        facts_row.setContentsMargins(0, THEME.space_xs, 0, 0)
        facts_row.addWidget(self.facts_line, 1)
        facts_row.addWidget(fold_btn)
        analysis_layout.addLayout(facts_row)
        analysis_layout.addWidget(self.readouts_fold, 0)

        repo = self.controller.session.repo
        # Roll and Frame each keep their own expanded state; _switch_group restores it.
        self.analysis_section = make_section(repo, tr("Analysis"), "analysis", analysis_content, "ph.chart-bar", persist=False)
        # Off the panel's edges, in line with the cards of the tabs.
        self.analysis_section.main_layout.setContentsMargins(CARD_RAIL, THEME.space_sm, CARD_RAIL, THEME.space_lg)
        self.analysis_section.expanded_changed.connect(lambda checked: repo.save_global_setting(self._analysis_expanded_setting(), checked))
        # First in the row, so the others keep their place when these two hide.
        self.clear_film_base_btn = self.analysis_section.add_header_button(
            "ph.x", tr("Clear Film Base: forget the film base this frame uses.")
        )
        self.film_base_btn = self.analysis_section.add_header_toggle("ph.eyedropper", _FILM_BASE_TIP)
        self.film_base_btn.plain_tooltip = _FILM_BASE_TIP
        self.clipping_btn = self.analysis_section.add_header_toggle("np.zebra", tr("Clipping Overlay"))
        self._sync_chart_colors()
        self.controller.session.color_vision_changed.connect(self._sync_chart_colors)
        self.clipping_btn.setChecked(self.controller.state.clipping_overlay)
        self.clipping_btn.toggled.connect(self.controller.toggle_clipping_overlay)
        self.zone_highlight_btn = self.analysis_section.add_header_toggle("np.highlighter", tr("Zone Highlight"))
        self.zone_highlight_btn.setChecked(self.controller.state.zone_hover_highlight)
        self.zone_highlight_btn.toggled.connect(self.controller.toggle_zone_hover_highlight)
        self.analysis_overlay_btn = self.analysis_section.add_header_toggle("ph.picture-in-picture", tr("Analysis Overlay"))
        self.analysis_overlay_btn.setChecked(bool(repo.get_global_setting("analysis_overlay", False)))
        self.analysis_overlay_btn.toggled.connect(self._on_analysis_overlay)
        self.header_facts = FactsLine()
        self.analysis_section.add_after_title(self.header_facts)
        self.analysis_section.expanded_changed.connect(lambda _on: self._sync_header_facts())
        self._sync_header_facts()
        self.analysis_section.expanded_changed.connect(lambda _on: self.analysis_overlay_changed.emit())
        self._refresh_zone_strip_hint()

        # Tab content widgets
        self.controls_panel = ControlsPanel(self.controller)
        self.basic_sidebar = BasicSidebar(self.controller, self.controls_panel)
        self.favourites_sidebar = FavouritesSidebar(self.controller, self.controls_panel)
        self.history_panel = HistoryPanel(self.controller)

        basic = make_section(repo, tr("Basic"), "basic", self.basic_sidebar, _TAB_ICONS["basic"], header=False)
        favourites = make_section(repo, tr("Favorites"), "favourites", self.favourites_sidebar, "ph.star", True)
        edit_btn = favourites.add_header_button("np.sliders", tr("Edit Favorites…: choose which sliders appear here, and in what order."))
        edit_btn.clicked.connect(self.favourites_sidebar.open_editor)
        basic_page = held_page(
            tab_page(basic, favourites, self.controls_panel.presets_section),
            tab_caption(tr("The controls most frames need"), basic.info_btn),
        )
        self.favourites_sidebar.rebuilt.connect(lambda: align_slider_columns(basic_page))

        # Tab descriptors: Basic, the workflow control-group pages, then History.
        # (key, label, tooltip, content_widget, [section_attrs])
        tab_specs = [("basic", tr("Basic"), tr("Basic: the controls most frames need"), basic_page, ["presets_section"])]
        tab_specs += [(page["key"], page["label"], page["tooltip"], page["widget"], page["sections"]) for page in self.controls_panel.pages]
        self._frame_tab_headers = {page["key"]: page["header"] for page in self.controls_panel.pages if page["header"]}
        tab_specs += [
            ("history", tr("History"), tr("History"), PageScroll(tab_page(self.history_panel)), []),
        ]

        # Spills into a » menu when the panel is narrowed
        labels = [spec[1] for spec in tab_specs if spec[0] not in _ICON_TABS]
        self.switcher = OverflowBar(
            height=38,
            min_item=PanelTab.min_width(labels, stacked=False),
            inset=CARD_RAIL + THEME.space_xs,
            track=True,
        )

        self.stack = PageStack()

        self._tab_buttons: list[PanelTab] = []
        self._tab_keys: list[str] = []
        self._tab_tooltips: list[str] = []
        self._section_tab_index: dict[str, int] = {}
        self._tab_sections: dict[int, list[str]] = {}
        self._tab_edits: list[int] = []
        self._active_index = 0

        for i, (key, label, tooltip, content, section_attrs) in enumerate(tab_specs):
            btn = PanelTab(_TAB_ICONS[key], label, icon_only=key in _ICON_TABS, divider=key == _ICON_TABS[0])
            btn.setToolTip(tooltip)
            btn.clicked.connect(lambda _checked=False, idx=i: self._switch_tab(idx))
            self.switcher.add_button(btn, tooltip, 0 if key in _ICON_TABS else PanelTab.min_width([label], stacked=False))

            # One label column across the tab's cards, so every slider track starts at the same x.
            align_slider_columns(content)
            self.stack.addWidget(content)
            self._tab_buttons.append(btn)
            self._tab_keys.append(key)
            self._tab_tooltips.append(tooltip)
            self._tab_edits.append(0)
            if section_attrs:
                self._tab_sections[i] = section_attrs
            for attr in section_attrs:
                self._section_tab_index[attr] = i

        page_layout.addWidget(self.switcher)
        page_layout.addWidget(self.stack, 1)

        self._switch_tab(saved_frame_tab(repo.get_global_setting("right_panel_tab"), self._tab_keys))

        return page

    def _build_roll_page(self) -> QWidget:
        """The cards for facts the whole roll shares, not one frame's own edit. Setup leads, since it
        decides which of the others apply, then Frame Assembly, since it decides what a frame is; the
        cards of every roll come next, the ones set once per scanning rig last."""
        cp = self.controls_panel
        self.nfr_roll = NfrRollPanel(self.controller, lambda: prompt_nfr_archive(self, self.controller))
        self.nfr_roll_section = make_section(self.controller.session.repo, tr("Roll Notes"), "nfr_roll", self.nfr_roll, "ph.device-mobile")
        self.roll_tab_header = TabHeader(tr("Roll"), linked=True)
        self.roll_tab_header.bind(
            (
                cp.film_section,
                cp.baseline_section,
                cp.process_section,
                cp.fade_section,
                cp.demosaic_section,
                cp.optics_section,
                cp.sensor_section,
            )
        )
        self.roll_tab_header.apply_requested.connect(cp.push_roll_cards)
        self.roll_tab_header.roll_revert_requested.connect(lambda: cp.revert_cards_to_roll(tuple(key for key, _ in cp._roll_sections())))
        self.controls_panel.modified_synced.connect(self.roll_tab_header.refresh)
        cards = tab_page(
            cp.roll_flat_scan_hint,
            cp.film_section,
            cp.assembly_section,
            cp.baseline_section,
            cp.process_section,
            cp.fade_section,
            cp.demosaic_section,
            cp.optics_section,
            cp.sensor_section,
            self.nfr_roll_section,
        )
        return held_page(cards, self.roll_tab_header)

    def active_tab_header(self):
        """The header bar of whatever tab is in front, or None on a tab that owns no
        settings (Library, Export, Scan, Basic, History)."""
        group = self._group_keys[self._active_group]
        if group == "roll":
            return self.roll_tab_header
        if group == "metadata":
            return self.metadata_sidebar.active_tab_header()
        if group == "frame":
            return self._frame_tab_headers.get(self._tab_keys[self._active_index])
        return None

    def _build_scan_page(self) -> QWidget:
        """The scanner choice and the active scanner's Scan button in a pinned card, over the cards in a scroll area."""
        repo = self.controller.session.repo
        scan, cam = self.scan_sidebar, self.scanlight_sidebar

        self.scan_source_btn = SegmentedChoice(
            (("np.scanner", tr("Film Scanner")), ("ph.camera", tr("Camera"))),
            tr("Scan with a film scanner or a camera on a copy stand"),
            data=("film", "camera"),
        )
        self.scan_source_btn.setCurrentIndex(max(self.scan_source_btn.findData(repo.get_global_setting("scan_source", "camera")), 0))
        action_body = QWidget()
        action_layout = QVBoxLayout(action_body)
        action_layout.setContentsMargins(0, 0, 0, 0)
        action_layout.setSpacing(THEME.space_lg)
        source_row = QHBoxLayout()
        source_row.addWidget(self.scan_source_btn, 1)
        action_layout.addLayout(source_row)
        action_layout.addWidget(scan.action_row)
        action_layout.addWidget(cam.action_row)
        self.scan_source_section = make_section(repo, tr("Scanner"), "scan_source", action_body, "np.scanner", header=False)
        source_row.addWidget(self.scan_source_section.info_btn)
        self.scan_device_section = make_section(repo, tr("Device"), "scan_device", scan.device_body, "np.plug", True)
        self.scan_quality_section = make_section(repo, tr("Film & Quality"), "scan_quality", scan.quality_body, "np.sliders", True)
        self.scan_framing_section = make_section(repo, tr("Framing"), "scan_framing", scan.framing_body, "ph.crop", True)
        self.scan_camera_section = make_section(repo, tr("Camera"), "scan_camera", cam.camera_body, "ph.camera", True)
        self.scan_light_section = make_section(repo, tr("Preset"), "scan_light", cam.light_body, "ph.lightbulb", True)
        output_body = QWidget()
        output_layout = QVBoxLayout(output_body)
        output_layout.setContentsMargins(0, 0, 0, 0)
        output_layout.setSpacing(THEME.space_md)
        output_layout.addWidget(self.scan_output)
        output_layout.addWidget(scan.output_body)
        self.scan_output_section = make_section(repo, tr("Output"), "scan_output", output_body, "ph.folder-open", True)

        cards = tab_page(
            self.scan_device_section,
            self.scan_quality_section,
            self.scan_framing_section,
            self.scan_camera_section,
            self.scan_light_section,
            self.scan_output_section,
        )

        page = QWidget()
        page_layout = QVBoxLayout(page)
        page_layout.setContentsMargins(0, 0, 0, 0)
        page_layout.setSpacing(0)
        page_layout.addWidget(above_pages(self.scan_source_section))
        page_layout.addWidget(PageScroll(cards), 1)

        self.scan_source_btn.currentChanged.connect(self._on_scan_source_changed)
        self.scan_output.new_roll_requested.connect(self.open_new_roll)
        self.scan_output.plan_edit_requested.connect(self.edit_roll_plan)
        self.scan_output.plan_drop_requested.connect(self.controller.drop_new_roll_plan)
        self.scan_output.scanning_changed.connect(self.library_tree.new_roll_btn.setDisabled)
        self.library_tree.new_roll_requested.connect(self.open_new_roll)
        self.controller.new_roll_changed.connect(self.scan_output.sync_plan)
        self.controller.library_cleared.connect(self.scan_output.sync_plan)
        self.controls_panel.scan_setup_sidebar.capture_picked.connect(self._follow_scan_setup)
        scan.cards_changed.connect(self._sync_scan_cards)
        cam.cards_changed.connect(self._sync_scan_cards)
        self._sync_scan_cards()
        return page

    def open_new_roll(self) -> None:
        """The New Roll window for the next roll, filled in from the last one, or from the plan that
        still waits for its first scan."""
        if self.scan_output.is_scanning():
            self.controller.set_status(tr("Scan New Roll waits until the scan ends."), 3000)
            return
        repo = self.controller.session.repo
        settings = new_roll.load_settings(repo, self.controller.session.carried_config)
        waiting = new_roll.load_plan(repo)
        folder, name = self.scan_output.next_roll()
        plan = new_roll.NewRollPlan(settings, waiting.once if waiting is not None else {})
        dlg = self._new_roll_dialog(plan, folder, name)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        plan = dlg.plan()
        self.scan_output.start_roll(dlg.folder(), dlg.roll_name())
        self.scan_sidebar.reset_for_new_roll(plan.settings.film)
        self.controller.start_new_roll(plan)
        self._follow_scan_setup(plan.settings.source)
        self.show_tab_by_key("scan")

    def edit_roll_plan(self) -> None:
        """The pen on the Output card: the waiting plan, or the roll being scanned."""
        roll_id = self.scan_output.started_roll()
        plan = new_roll.current_plan(self.controller.session.repo, roll_id) if roll_id is not None else None
        if roll_id is None or plan is None:
            self.open_new_roll()
            return
        dlg = self._new_roll_dialog(plan, self.scan_output.folder(), self.scan_output.roll_name() or "", started=True)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            changed = dlg.plan()
            self.controller.update_started_roll(roll_id, changed)
            if changed.settings.film != plan.settings.film:
                self.scan_sidebar.set_film(changed.settings.film)

    def _new_roll_dialog(self, plan, folder: str, name: str, started: bool = False) -> NewRollDialog:
        return NewRollDialog(
            self.window(),
            plan,
            GearProfiles.load_library(),
            folder=folder,
            name=name,
            started=started,
            repo=self.controller.session.repo,
        )

    def _scan_film(self) -> bool:
        return self.scan_source_btn.currentData() == "film"

    def _active_scan_sidebar(self):
        return self.scan_sidebar if self._scan_film() else self.scanlight_sidebar

    def _follow_scan_setup(self, capture: str) -> None:
        self.show_scan_source("camera" if capture == "camera" else "film")

    def show_scan_source(self, source: str) -> None:
        """Switch the Scan tab to "film" or "camera"."""
        self.scan_source_btn.setCurrentIndex(self.scan_source_btn.findData(source))

    def _on_scan_source_changed(self, _index: int) -> None:
        self.controller.session.repo.save_global_setting("scan_source", self.scan_source_btn.currentData())
        if not self.controller.state.current_file_hash:
            # With no frame open, the Setup card and the cards it decides describe the next scan.
            self.controller.config_updated.emit()
        self._sync_scan_cards()
        if self._active_group == self._scan_group_index:
            self._active_scan_sidebar().on_activated()

    def _sync_scan_cards(self) -> None:
        film = self._scan_film()
        scan, cam = self.scan_sidebar, self.scanlight_sidebar
        for section, body, owned in (
            (self.scan_device_section, scan.device_body, film),
            (self.scan_quality_section, scan.quality_body, film),
            (self.scan_framing_section, scan.framing_body, film),
            (self.scan_camera_section, cam.camera_body, not film),
            (self.scan_light_section, cam.light_body, not film),
        ):
            section.setVisible(owned and not body.isHidden())
        scan.output_body.setVisible(film)
        scan.action_row.setVisible(film)
        cam.action_row.setVisible(not film)

    def _build_phone_preview_split(self) -> QSplitter:
        """The tabs over the NFR pane, which shows only on the Frame tab of a roll linked to an NFR roll."""
        repo = self.controller.session.repo
        self.nfr_frame = NfrFramePanel(self.controller)
        self.phone_preview_section = make_section(repo, tr("Roll Notes"), "phone_preview", self.nfr_frame, "ph.device-mobile", True)
        self.phone_preview_section.main_layout.setContentsMargins(CARD_RAIL, THEME.space_sm, CARD_RAIL, THEME.space_lg)
        self.phone_preview_section.setVisible(False)
        self.preview_splitter = QSplitter(Qt.Orientation.Vertical)
        self.preview_splitter.setHandleWidth(PANE_GAP)
        self.preview_splitter.addWidget(self.group_stack)
        self.preview_splitter.addWidget(self.phone_preview_section)
        self.preview_splitter.setCollapsible(0, False)
        self.preview_splitter.setCollapsible(1, False)
        self.preview_splitter.setStretchFactor(0, 1)
        self.preview_splitter.setStretchFactor(1, 0)
        saved = repo.get_global_setting("phone_preview_height")
        self._phone_preview_height = int(saved) if isinstance(saved, (int, float)) and saved > 0 else 260
        self.preview_splitter.splitterMoved.connect(self._on_phone_preview_moved)
        self.phone_preview_section.expanded_changed.connect(lambda _on: self._fit_phone_preview())
        self.controller.session.file_selected.connect(lambda _path: self._sync_phone_preview())
        self.controller.nfr_changed.connect(self._sync_phone_preview)
        return self.preview_splitter

    def _sync_phone_preview(self) -> None:
        on_frame_tab = bool(getattr(self, "_group_keys", None)) and self._group_keys[self._active_group] == "frame"
        shown = on_frame_tab and self.nfr_frame.has_link()
        if shown:
            self.nfr_frame.refresh()
        if shown != self.phone_preview_section.isVisible():
            self.phone_preview_section.setVisible(shown)
            if shown:
                self._fit_phone_preview()

    def _fit_phone_preview(self) -> None:
        header = max(1, self.phone_preview_section.sizeHint().height())
        fit_pane(self.preview_splitter, 1, self.phone_preview_section.toggle_button.isChecked(), self._phone_preview_height, header, 120)

    def _on_phone_preview_moved(self, *_) -> None:
        if self.phone_preview_section.isVisible() and self.phone_preview_section.toggle_button.isChecked():
            self._phone_preview_height = self.preview_splitter.sizes()[1]
            self.controller.session.repo.save_global_setting("phone_preview_height", self._phone_preview_height)

    def show_analysis_help(self) -> None:
        from negpy.desktop.view.widgets.section_help_dialog import SectionHelpDialog

        SectionHelpDialog("analysis", tr("Analysis"), self, repo=self.controller.session.repo).exec()

    def _analysis_expanded_setting(self) -> str:
        return "section_expanded_analysis_roll" if self._group_keys[self._active_group] == "roll" else "section_expanded_analysis"

    def showEvent(self, event) -> None:
        super().showEvent(event)
        # Before the first show the splitter has no real height, so a split set then is rescaled.
        if not self._analysis_split_shown:
            self._analysis_split_shown = True
            QTimer.singleShot(0, lambda: self._resize_splitter_for_analysis(self.analysis_section.toggle_button.isChecked()))

    def _on_analysis_splitter_moved(self, *_) -> None:
        if not self.analysis_section.toggle_button.isChecked():
            return
        sizes = self.splitter.sizes()
        # Saved as (Analysis, tabs) in either position.
        if self.splitter.indexOf(self.analysis_section) == 1:
            sizes.reverse()
        self._analysis_expanded_size = sizes[0]
        self.controller.session.repo.save_global_setting("analysis_splitter_sizes", sizes)

    def _place_analysis(self, below: bool) -> None:
        self.splitter.insertWidget(int(below), self.analysis_section)
        self._resize_splitter_for_analysis(self.analysis_section.toggle_button.isChecked())

    def _resize_splitter_for_analysis(self, expanded: bool) -> None:
        self.splitter.setHandleWidth(PANE_GAP if expanded else PANE_GAP_FOLDED)
        self.splitter.handle(1).setEnabled(expanded)
        header = max(1, self.analysis_section.sizeHint().height())
        pane = self.splitter.indexOf(self.analysis_section)
        fit_pane(self.splitter, pane, expanded, self._analysis_expanded_size, header, 120, resize=self._analysis_split_shown)

    def apply_shortcut_tooltips(self) -> None:
        """Append the current keyboard shortcut (action id `tab_<key>`) to each tab tooltip,
        and pass the call on to the panel that owns bound controls of its own."""
        for btn, key, base in zip(self._tab_buttons, self._tab_keys, self._tab_tooltips):
            btn.setToolTip(tooltip_with_shortcut(base, f"tab_{key}"))
        for btn, key, base in zip(self._group_buttons, self._group_keys, self._group_tooltips):
            btn.setToolTip(tooltip_with_shortcut(base, "show_library" if key == "library" else f"tab_{key}"))
        self._refresh_zone_strip_hint()
        self._sync_parade_overlay()
        self.scan_base_btn.setToolTip(tooltip_with_shortcut(_SCAN_BASE_TIP, "toggle_scan_parade_base"))
        self.curve_view_btn.setToolTip(wrap_tooltip(tooltip_with_shortcut(self.curve_view_btn.plain_tooltip, "cycle_curve_view")))
        self.basic_sidebar.sync_ui()
        self.library_tree.apply_shortcut_tooltips()
        self.metadata_sidebar.apply_shortcut_tooltips()
        self.export_sidebar.apply_shortcut_tooltips()
        self.gear_panel.apply_shortcut_tooltips()
        self.scanlight_sidebar.lv_window.apply_shortcut_tooltips()

    def _sync_flat_overlay_btns(self, flat: bool) -> None:
        """The flat view draws neither overlay, so their toggles wait for the print."""
        self.clipping_btn.setEnabled(not flat)
        self.zone_highlight_btn.setEnabled(not flat)

    def _sync_clipping_btn(self, on: bool) -> None:
        self.clipping_btn.blockSignals(True)
        self.clipping_btn.setChecked(on)
        self.clipping_btn.blockSignals(False)

    def _sync_zone_highlight_btn(self, on: bool) -> None:
        self.zone_highlight_btn.blockSignals(True)
        self.zone_highlight_btn.setChecked(on)
        self.zone_highlight_btn.blockSignals(False)

    def _on_pixel_rgb(self, rgb255: Any) -> None:
        if rgb255 is None:
            self.curve_widget.set_marker(None)
            return
        scoped = _scoped_rgb(self._scope_lut, [v / 255.0 for v in rgb255])
        self.curve_widget.set_marker(tuple(int(round(v * 255)) for v in scoped))

    def _on_pixel_readout(self, readout) -> None:
        """Marks the hovered pixel on the waveform and parade (its column and tones) and the vectorscope (its a*b*).
        In Peek Negative the parade marks the scan density instead, from the densitometer reading that follows."""
        if readout is None:
            self._hover_x = None
            self.waveform_widget.set_marker(None)
            self.parade_widget.set_marker(None)
            self.vectorscope_widget.set_marker(None)
            return
        from negpy.features.exposure.analysis import scope_point

        nx, _ny, rgb = readout
        rgb = _scoped_rgb(self._scope_lut, rgb)
        luma, a, b = scope_point(rgb)
        x = min(max(nx, 0.0), 1.0)
        self._hover_x = x
        self.waveform_widget.set_marker((x, luma))
        if not self.controller.state.negative_peek:
            self.parade_widget.set_marker((x, *(min(max(float(c), 0.0), 1.0) for c in rgb[:3])))
        self.vectorscope_widget.set_marker((a, b))

    def _on_analysis_view(self, index: int) -> None:
        self.chart_stack.setCurrentIndex(index)
        view_key = str(self.view_btn.currentData() or "curve")
        self.controller.state.active_analysis_view = view_key
        self.controller.session.repo.save_global_setting("analysis_view", self.view_btn.currentData())
        self._sync_parade_tools()
        self._sync_scale_btn()
        self._sync_strips()
        self.controller.refresh_analysis_scopes()

    def _on_curve_view(self, _index: int) -> None:
        self.controller.session.repo.save_global_setting("analysis_curve_view", self.curve_view_btn.currentData())
        self._sync_strips()

    def _sync_strips(self) -> None:
        """Each strip shows beside a chart that has its axis: the wedge under a curve, the zones
        beside every chart that draws print tones up its height and under the one that draws them across."""
        chart, picked = self.view_btn.currentData(), self.curve_view_btn.currentData()
        on_curve = chart == "curve"
        self.curve_view_btn.setVisible(on_curve)
        self.curve_widget.set_view(picked)
        # Without a print the chart draws the negative's view, whatever the choice.
        drawn = self.curve_widget.view() if on_curve else None
        zones = self._zones_available and chart != "vectorscope" and drawn != "negative"
        self.chart_row.set_strip_under(drawn == "print")
        self.zone_strip.setVisible(zones)
        self.step_wedge.setVisible(self._wedge_available and drawn in ("negative", "both"))
        # The wedge keeps clear of the strip, so its steps stay under the chart's axis.
        self.step_wedge.setContentsMargins(0, 0, ZONE_STRIP_WIDTH + 1 if zones else 0, 0)
        no_strip = chart == "vectorscope" or (on_curve and picked == "negative")
        if no_strip and self.controller.state.zone_arm_target is not None:
            # A zone picked on the strip waits for a canvas click; with the strip gone it cannot be seen.
            self.controller.disarm_zone_target()

    def _sync_header_facts(self) -> None:
        """The folded card keeps its Black and White warnings beside the title."""
        warnings = [row for row in self.facts_line.rows() if row.warn]
        self.header_facts.set_rows(warnings)
        self.header_facts.setVisible(bool(warnings) and not self.analysis_section.toggle_button.isChecked())

    def _set_strips_available(self, wedge: bool | None = None, zones: bool | None = None) -> None:
        if wedge is not None:
            self._wedge_available = wedge
        if zones is not None:
            self._zones_available = zones
        self._sync_strips()

    def cycle_curve_view(self) -> None:
        """Next of Negative, Print and Both; from another chart, show the Curve chart first."""
        if self.view_btn.currentData() != "curve":
            self.set_analysis_view("curve")
            return
        self.curve_view_btn.setCurrentIndex((self.curve_view_btn.currentIndex() + 1) % self.curve_view_btn.count())

    def cycle_analysis_view(self) -> None:
        self.view_btn.setCurrentIndex((self.view_btn.currentIndex() + 1) % self.view_btn.count())

    def _on_analysis_overlay(self, on: bool) -> None:
        self.controller.session.repo.save_global_setting("analysis_overlay", on)
        self.analysis_overlay_changed.emit()

    def analysis_overlay_wanted(self) -> bool:
        """The canvas shows the chart only while this panel does not."""
        card_open = not self.analysis_section.isHidden() and self.analysis_section.toggle_button.isChecked()
        return self.analysis_overlay_btn.isChecked() and not card_open

    def _on_parade_overlay(self, on: bool) -> None:
        self.controller.session.repo.save_global_setting("parade_overlay", on)
        self._sync_parade_overlay()

    def _sync_parade_tools(self) -> None:
        parade = self.view_btn.currentData() == "parade"
        self.parade_overlay_btn.setVisible(parade)
        self.scan_base_btn.setVisible(parade and bool(self.controller.state.negative_peek))

    def _on_scan_base(self, on: bool) -> None:
        self.controller.session.repo.save_global_setting("scan_parade_base_relative", on)
        self.parade_widget.set_base_relative(on)
        if self.controller.state.negative_peek:
            self._push_scan_domain(True)
        self._sync_parade_overlay()

    def _sync_parade_overlay(self) -> None:
        """The overlay reads by hue alone (fringes of the primaries), so only Standard color vision gets it.
        On the scan the mask keeps the channels apart, so it needs the base-relative view."""
        standard = self.controller.state.color_vision == "standard"
        apart = bool(self.controller.state.negative_peek) and not self.scan_base_btn.isChecked()
        self.parade_overlay_btn.setEnabled(standard and not apart)
        tip = tr("Parade Overlay: R, G and B on one plot, white where they agree")
        if not standard:
            tip = tr(
                "Parade Overlay: R, G and B on one plot, off under this Color vision because its fringes tell the channels apart by hue alone"
            )
        elif apart:
            tip = tr("Parade Overlay: R, G and B on one plot, which needs Base Relative on the scan")
        self.parade_overlay_btn.setToolTip(tooltip_with_shortcut(tip, "toggle_parade_overlay"))
        self.parade_widget.set_overlay(standard and self.parade_overlay_btn.isChecked())

    def _scope_scale_key(self) -> str:
        bw = is_mono(self.controller.state.config.process)
        return "vectorscope_log_bw" if bw else "vectorscope_log_color"

    def _scope_log(self) -> bool:
        # Toned B&W sits within a few units of neutral, color frames spread far past it.
        key = self._scope_scale_key()
        return bool(self.controller.session.repo.get_global_setting(key, key == "vectorscope_log_bw"))

    def _scan_parade_log(self) -> bool:
        # The scan's thin and dense ends are small areas that a linear count scale hides.
        return bool(self.controller.session.repo.get_global_setting("scan_parade_log", True))

    def _sync_scale_btn(self) -> None:
        """Log shows the visible chart's own scale: the histograms' one, the vectorscope's for
        this film mode, or the scan parade's in Peek Negative."""
        scope_log = self._scope_log()
        self.vectorscope_widget.set_log_scale(scope_log)
        hist_log = bool(self.controller.session.repo.get_global_setting("histogram_log_scale"))
        scan = self.controller.state.negative_peek
        parade_log = self._scan_parade_log() if scan else hist_log
        self.parade_widget.set_log_scale(parade_log)
        view = self.view_btn.currentData()
        if view == "vectorscope":
            log = scope_log
        elif view == "parade":
            log = parade_log
        else:
            log = hist_log
        self.scale_btn.blockSignals(True)
        self.scale_btn.setChecked(log)
        self.scale_btn.blockSignals(False)

    def set_analysis_view(self, key: str) -> None:
        self.view_btn.setCurrentIndex(max(0, self.view_btn.findData(key)))

    def _on_histogram_scale(self, log: bool) -> None:
        if self.view_btn.currentData() == "vectorscope":
            self.vectorscope_widget.set_log_scale(log)
            self.controller.session.repo.save_global_setting(self._scope_scale_key(), log)
            return
        if self.view_btn.currentData() == "parade" and self.controller.state.negative_peek:
            self.parade_widget.set_log_scale(log)
            self.controller.session.repo.save_global_setting("scan_parade_log", log)
            return
        self.curve_widget.set_log_scale(log)
        self.waveform_widget.set_log_scale(log)
        if not self.controller.state.negative_peek:
            self.parade_widget.set_log_scale(log)
        self.controller.session.repo.save_global_setting("histogram_log_scale", log)

    def _sync_chart_colors(self) -> None:
        palette = palette_for(self.controller.state.color_vision)
        self.curve_widget.set_zone_colors(*palette.dodge_burn)
        self.curve_widget.set_clip_colors(*palette.pair)
        self.waveform_widget.set_clip_colors(*palette.pair)
        self.parade_widget.set_clip_colors(*palette.pair)
        self.zone_strip.set_clip_colors(*palette.pair)

    def _refresh_zone_strip_hint(self) -> None:
        self.zone_strip.set_overlay_hint(tooltip_with_shortcut(tr("Double-click: Zone Overlay on or off"), "toggle_zones"))
        self.clipping_btn.setToolTip(
            tooltip_with_shortcut(
                tr("Clipping Overlay: mark the parts of the picture that print pure black or pure white."),
                "toggle_clipping_overlay",
            )
        )
        self.zone_highlight_btn.setToolTip(
            tooltip_with_shortcut(
                tr("Zone Highlight: hover a zone strip cell to show that zone alone on the frame"), "toggle_zone_hover_highlight"
            )
        )
        self.analysis_overlay_btn.setToolTip(
            tooltip_with_shortcut(
                tr("Analysis Overlay: show the chart in a corner of the picture while this card is closed"), "toggle_analysis_overlay"
            )
        )
        self.film_base_btn.setToolTip(tooltip_with_shortcut(_FILM_BASE_TIP, "film_base"))

    def _connect_signals(self) -> None:
        self.controller.image_updated.connect(self._update_analysis)
        self.controller.session.analysis_below_changed.connect(self._place_analysis)
        self.controller.pixel_readout_rgb.connect(self._on_pixel_rgb)
        self.controller.pixel_readout.connect(self._on_pixel_readout)
        self.controller.densitometer_readout.connect(self._on_densitometer)
        self.controller.zone_pins_changed.connect(self._refresh_zone_placement)
        self.controller.nfr_changed.connect(self._sync_metering_btn)
        self.zone_strip.zone_clicked.connect(lambda zone: self.controller.arm_zone_target(float(zone)))
        self.controller.zone_arm_changed.connect(lambda zone: self.zone_strip.set_armed(None if zone is None else int(zone)))
        self.zone_strip.zone_double_clicked.connect(self.controller.toggle_zones_overlay)
        self.zone_strip.zone_hovered.connect(self.controller.set_zone_highlight)
        self.curve_widget.zone_traced.connect(self.zone_strip.set_traced)
        self.controller.flat_peek_changed.connect(self._sync_flat_overlay_btns)
        self.controller.clipping_overlay_changed.connect(self._sync_clipping_btn)
        self.controller.zone_hover_highlight_changed.connect(self._sync_zone_highlight_btn)
        self.zone_placement.target_changed.connect(self.controller.set_zone_pin_target)
        self.zone_placement.apply_clicked.connect(self.controller.apply_zone_placement)
        self.zone_placement.remove_clicked.connect(self.controller.remove_zone_pin)
        self.controller.tone_drag_changed.connect(self.curve_widget.set_active_param)
        self.controls_panel.modified_synced.connect(self._sync_tab_edits)

        # The sync_ui calls scan gear/template files; never per drag tick.
        self._sync_debounce = QTimer()
        self._sync_debounce.setSingleShot(True)
        self._sync_debounce.setInterval(150)
        self._sync_debounce.timeout.connect(self.export_sidebar.sync_ui)
        self._sync_debounce.timeout.connect(self.metadata_sidebar.sync_ui)
        self.controller.config_updated.connect(self._sync_debounce.start)

        from negpy.desktop.session import ToolMode

        self.film_base_btn.toggled.connect(lambda on: self.controller.set_active_tool(ToolMode.FILM_BASE if on else ToolMode.NONE))
        self.clear_film_base_btn.clicked.connect(self.controller.clear_film_base)
        self.controller.config_updated.connect(self._sync_film_base)
        self.controls_panel.synced.connect(self._sync_film_base)
        self.controller.tool_sync_requested.connect(self._sync_film_base)
        self.controller.tool_sync_requested.connect(self._on_tool_synced)
        self._sync_film_base()

    def _sync_film_base(self) -> None:
        """Film Base on the card's header: armed state, the × for a picked base, and none on a slide."""
        from negpy.desktop.session import ToolMode
        from negpy.features.process.path import RenderPath, render_path

        state = self.controller.state
        negative = render_path(state.config.process) is RenderPath.PRINT
        has_base = negative and self.controller.clearable_film_base()
        self.film_base_btn.blockSignals(True)
        self.film_base_btn.setChecked(state.active_tool == ToolMode.FILM_BASE)
        self.film_base_btn.blockSignals(False)
        self.film_base_btn.setVisible(negative)
        self.clear_film_base_btn.setVisible(has_base)

    def _sync_tab_edits(self) -> None:
        """Count the edits of each control-group tab's sections on the tab."""
        for i, attrs in self._tab_sections.items():
            self._tab_edits[i] = sum(getattr(getattr(self.controls_panel, a), "modified_count", 0) for a in attrs)
            self._tab_buttons[i].set_edits(self._tab_edits[i])

    def _switch_tab(self, index: int) -> None:
        self._active_index = index
        self.controller.session.repo.save_global_setting("right_panel_tab", self._tab_keys[index])
        self.stack.setCurrentIndex(index)
        for i, btn in enumerate(self._tab_buttons):
            btn.setChecked(i == index)
        self.switcher.set_pinned(index)
        self._sync_local_masks()
        self._sync_suspended_tool()

    def _switch_group(self, index: int) -> None:
        self._active_group = index
        self.controller.session.repo.save_global_setting("right_panel_group", self._group_keys[index])
        analysis_shown = self._group_keys[index] in ("roll", "frame")
        # Before the page turns: a section that hides passes its focus on, which the stack then takes.
        self.analysis_section.setVisible(analysis_shown)
        self.group_stack.setCurrentIndex(index)
        if analysis_shown:
            saved = self.controller.session.repo.get_global_setting(self._analysis_expanded_setting())
            self.analysis_section.set_expanded(analysis_starts_open(QApplication.primaryScreen()) if saved is None else bool(saved))
        for i, btn in enumerate(self._group_buttons):
            btn.setChecked(i == index)
        self.group_switcher.set_pinned(index)
        self._sync_local_masks()
        self._sync_suspended_tool()
        self._sync_phone_preview()
        self.analysis_overlay_changed.emit()

        if index == self._scan_group_index:
            self._active_scan_sidebar().on_activated()

    def active_group_key(self) -> str:
        return self._group_keys[self._active_group] if self._group_keys else ""

    def _tool_tab_shows(self, tool: ToolMode) -> bool:
        return self._group_keys[self._active_group] == "frame" and self._active_index == self._section_tab_index.get(_TOOL_SECTIONS[tool])

    def _on_light_table(self) -> bool:
        win = self.window() if isinstance(self, QWidget) else None
        return isinstance(win, QWidget) and getattr(win, "light_table_active", lambda: False)() is True

    def _on_tool_synced(self) -> None:
        tool = self.controller.session.state.active_tool
        if tool != ToolMode.NONE:
            self._suspended_tool = None
        if tool in RETOUCH_TOOLS and self._group_keys:
            if not self._tool_tab_shows(tool) and not self._on_light_table():
                self.reveal_section("retouch_section")

    def _sync_suspended_tool(self) -> None:
        """Suspend an active retouch or Dodge & Burn tool while its tab is hidden and restore it on return."""
        if not self._group_keys or self._defer_tool_sync:
            return
        state = self.controller.session.state
        suspended = self._suspended_tool
        if state.active_tool in _TOOL_SECTIONS and not self._tool_tab_shows(state.active_tool):
            self._suspended_tool = state.active_tool
            self.controller.cancel_active_tool()
        elif suspended is not None and self._tool_tab_shows(suspended):
            if (
                state.active_tool == ToolMode.NONE
                and not self._on_light_table()
                and not isinstance(self.controller.active_diptych(), tuple)
            ):
                self.controller.set_active_tool(suspended)
            self._suspended_tool = None

    def _sync_local_masks(self) -> None:
        """Mask outlines show only while the Dodge & Burn tab shows."""
        # The frame page switches its first tab while it is built, before the groups exist.
        if not getattr(self, "_group_keys", None):
            return
        shown = self._group_keys[self._active_group] == "frame" and self._active_index == self._section_tab_index.get("local_section")
        state = self.controller.session.state
        if state.local_masks_shown != shown:
            state.local_masks_shown = shown
            self.controller.config_updated.emit()

    def reveal_section(self, section_attr: str) -> None:
        """Switch to the tab containing the given ControlsPanel section."""
        if section_attr in _ROLL_SECTION_ATTRS:
            self._switch_group(self._group_keys.index("roll"))
            return
        idx = self._section_tab_index.get(section_attr)
        if idx is not None:
            self._defer_tool_sync = True
            try:
                self._switch_group(self._group_keys.index("frame"))
            finally:
                self._defer_tool_sync = False
            self._switch_tab(idx)

    def show_tab_by_key(self, key: str) -> None:
        if key in self._group_keys:
            self._switch_group(self._group_keys.index(key))
            return
        if key in self._tab_keys:
            self._defer_tool_sync = True
            try:
                self._switch_group(self._group_keys.index("frame"))
            finally:
                self._defer_tool_sync = False
            self._switch_tab(self._tab_keys.index(key))

    def show_gear_section_by_key(self, key: str) -> None:
        self._switch_group(self._group_keys.index("metadata"))
        self.metadata_sidebar.show_tab("presets" if key == "presets" else "gear")

    def _stacks(self) -> tuple:
        """Each tab stack with its switch and its tab names, outermost first."""
        return (
            (self.group_stack, self._switch_group, self._group_tooltips),
            (self.stack, self._switch_tab, [btn.text() for btn in self._tab_buttons]),
            *(
                (tabs.stack, tabs.switch, [btn.text() for btn in tabs.buttons])
                for tabs in (self.metadata_sidebar.tabs, self.export_sidebar.tabs)
            ),
        )

    def _pages_holding(self, widget: QWidget) -> list[tuple[Any, int, str]]:
        found = []
        for stack, switch, names in self._stacks():
            for i in range(stack.count()):
                if stack.widget(i).isAncestorOf(widget):
                    found.append((switch, i, names[i]))
        return found

    def tab_path(self, widget: QWidget) -> list[str]:
        return [name for _switch, _i, name in self._pages_holding(widget)]

    def reveal_widget(self, widget: QWidget) -> None:
        pages = self._pages_holding(widget)
        for step, (switch, i, _name) in enumerate(pages):
            self._defer_tool_sync = step + 1 < len(pages) and pages[step + 1][0] == self._switch_tab
            try:
                switch(i)
            finally:
                self._defer_tool_sync = False
        parent = widget
        while parent is not None:
            if isinstance(parent, CollapsibleSection):
                parent.expand()
            elif isinstance(parent, Fold):
                parent.set_open(True)
            parent = parent.parentWidget()
        # A card just opened has no geometry until the next layout pass.
        QTimer.singleShot(0, lambda: self.scroll_to(widget, centered=True))

    def scroll_to(self, widget: QWidget, centered: bool = False) -> None:
        """Ensure *widget* is visible within its enclosing scroll area; centered puts it a third
        of the way down, or higher so a tall one fits, which ensureWidgetVisible never does for a
        widget already in view."""
        parent = widget.parent()
        while parent is not None:
            if isinstance(parent, QScrollArea):
                if centered and parent.widget() is not None:
                    bar = parent.verticalScrollBar()
                    y = widget.mapTo(parent.widget(), QPoint(0, 0)).y()
                    vh = parent.viewport().height()
                    bar.setValue(max(0, min(bar.maximum(), y - max(0, min(vh // 3, vh - widget.height())))))
                else:
                    parent.ensureWidgetVisible(widget)
                return
            parent = parent.parent()

    def _on_densitometer(self, reading: Any) -> None:
        self.curve_widget.set_tracking_point(None if reading is None else reading.val_luma)
        self.zone_strip.set_traced(None if reading is None else int(reading.zone + 0.5))
        if self.controller.state.negative_peek:
            from negpy.features.exposure.analysis import scan_density_axis, scan_density_of_val

            val = None if reading is None else reading.val_rgb
            if val is None or self._hover_x is None or self._scan_bounds is None:
                self.parade_widget.set_marker(None)
            else:
                tones = scan_density_axis(scan_density_of_val(val, self._scan_bounds))
                self.parade_widget.set_marker((self._hover_x, *(min(max(float(t), 0.0), 1.0) for t in tones)))

    def _scan_marks_and_caption(self) -> tuple:
        """The scan parade's per-channel stretch ends (0..1 up the panel) and its caption, which
        names the unmix when the parade reads unmixed density."""
        from negpy.features.exposure.analysis import scan_density_axis
        from negpy.features.exposure.normalization import effective_crosstalk_matrix
        from negpy.features.process.fade import fade_matrix

        config = self.controller.state.config
        mode = config.process.process_mode
        unmixed = effective_crosstalk_matrix(config.process, mode) is not None
        restored = not unmixed and fade_matrix(config.process) is not None
        caption = tr("Scan density")
        if self.scan_base_btn.isChecked():
            if self._scan_base_density is None:
                caption = tr("Scan density above thin end")
            else:
                caption = tr("Scan density above film base") if self._scan_base_source == "picked" else tr("Scan density above rebate base")
        if unmixed:
            caption = tr("{caption}, unmixed", caption=caption)
        elif restored:
            caption = tr("{caption}, restored", caption=caption)
        bounds = self._scan_bounds
        if bounds is None:
            return None, caption
        ends = np.stack([-np.asarray(bounds.floors, dtype=float)[:3], -np.asarray(bounds.ceils, dtype=float)[:3]], axis=-1)
        return scan_density_axis(ends), caption

    def _push_scan_domain(self, negative: bool) -> None:
        from negpy.features.exposure.analysis import scan_density_axis

        marks, caption = self._scan_marks_and_caption()
        base = None if self._scan_base_density is None else scan_density_axis(self._scan_base_density)
        self.parade_widget.set_scan_domain(negative, marks, caption, full_scale=self._scan_full_scale, base=base)

    def _update_histograms(self, metrics: Dict[str, Any]) -> None:
        """Feed the merged chart's two distributions, the zone strip and the clip stats."""
        from negpy.features.exposure.analysis import (
            output_clip_fractions,
            output_histogram,
            paper_limits,
            zone_occupancy,
            zone_warnings,
        )

        self.curve_widget.set_density_histogram(metrics.get("histogram_density"))
        # A peek renders without metrics, so the last print's waveform would describe the wrong image.
        # Peek Negative shows the scan the last print was made from, so the parade reads that scan.
        negative = self.controller.state.negative_peek
        peeking = negative or self.controller.state.flat_peek
        self.waveform_widget.set_data(None if peeking else metrics.get("waveform"), metrics.get("waveform_color"))
        self._scan_bounds = metrics.get("final_bounds") if negative else None
        self._scan_full_scale = metrics.get("scan_full_scale") if negative else None
        self._scan_base_density = metrics.get("film_base_density") if negative else None
        self._scan_base_source = metrics.get("base_source", "")
        self._push_scan_domain(negative)
        self._sync_parade_tools()
        self._sync_parade_overlay()
        # Proof Scopes: the print-side bins came through this proof, so they clip at its paper.
        # Bins from the analysis buffer or an ndarray frame are the render's; with no bins at all
        # the chart keeps the last ones, and the proof they came through with them.
        if peeking:
            self._scope_lut = None
        elif metrics.get("histogram_raw") is not None:
            self._scope_lut = metrics.get("scope_lut")
        elif metrics.get("analysis_buffer") is not None or isinstance(metrics.get("base_positive"), np.ndarray):
            self._scope_lut = None
        limits = paper_limits(self._scope_lut)
        self.waveform_widget.set_clip_limits(limits)
        self.parade_widget.set_clip_limits(None if negative else limits)
        if negative:
            self.parade_widget.set_data(metrics.get("density_parade"))
        else:
            self.parade_widget.set_data(None if peeking else metrics.get("waveform_parade"))
        self.vectorscope_widget.set_data(None if peeking else metrics.get("vectorscope"))

        # Peek Negative applied no curve, so the print histogram, curve and zone strip
        # would describe a print that was never made. Density is unaffected: it reads
        # the scan itself, before the curve, and splits into channels since there is no
        # print histogram here to carry color information.
        if self.controller.state.negative_peek:
            self.curve_widget.set_output_histogram(None)
            self.curve_widget.set_show_print(False)
            self.curve_widget.set_channel_density(True)
            self._clip_fracs = (None, None)
            self.controls_panel.process_sidebar.set_clipping(None, None)
            self._set_strips_available(zones=False)
            return
        self.curve_widget.set_show_print(True)
        self.curve_widget.set_channel_density(False)

        source = metrics.get("histogram_raw")
        if source is None:
            source = metrics.get("analysis_buffer")
        if source is None:
            # A GPU texture cannot be binned here without a full readback on the UI thread, so keep
            # the last histogram rather than blanking the chart.
            candidate = metrics.get("base_positive")
            source = candidate if isinstance(candidate, np.ndarray) else None
        if source is None:
            return
        bins = output_histogram(source)

        self.curve_widget.set_output_histogram(bins, limits)
        self._clip_fracs = output_clip_fractions(bins, limits) if bins is not None else (None, None)
        # The Metering card's line, one computation.
        self.controls_panel.process_sidebar.set_clipping(*self._clip_fracs, proofed=limits is not None)

        # A flat log master has no print zones, so hide them rather than mislead.
        if bins is None or self.controller.state.flat_peek:
            self._set_strips_available(zones=False)
        else:
            occ = zone_occupancy(bins[3])
            self._set_strips_available(zones=True)
            self.zone_strip.update_data(occ, zone_warnings(occ))

    def _refresh_zone_placement(self) -> None:
        # readouts() first: it is what refreshes the cached solution the caption reads.
        self.zone_placement.refresh(self.controller.zone_pin_readouts(), self.controller.zone_solve_caption())
        self._sync_metering_btn()

    def _sync_metering_btn(self) -> None:
        self.nfr_frame.sync_metering_btn()

    def _update_analysis(self) -> None:
        metrics = self.controller.session.state.last_metrics
        prints = self.controller.zone_placement_available()
        self.zone_strip.set_placement_enabled(prints)
        self.curve_widget.set_traceable(prints)
        self._sync_metering_btn()
        # The film mode picks the vectorscope's scale, and it can change with the frame.
        self._sync_scale_btn()

        # The only histogram refresh: a peek paint emits image_updated without
        # metrics_available, so this path must cover it.
        self._update_histograms(metrics)
        # Measured zones read through the current config, so they track every render.
        self._refresh_zone_placement()

        from negpy.features.exposure.logic import (
            auto_highlight_from_metrics,
            auto_shadow_from_metrics,
            curve_params_from_metrics,
            filtration_offsets,
        )

        from negpy.features.exposure.bw_filter import printed_exposure

        config = printed_exposure(self.controller.session.state.config.process, self.controller.session.state.config.exposure)
        process_mode = self.controller.session.state.config.process.process_mode

        # While peeking the flat master, plot the flat curve so the chart matches what the canvas
        # is showing.
        if self.controller.state.flat_peek:
            from negpy.domain.models import flat_master_config
            from negpy.features.exposure.logic import flat_curve_params

            flat_cfg = flat_master_config(self.controller.session.state.config).exposure
            gain, lift = flat_curve_params()
            self.curve_widget.update_curve(flat_cfg, slope=gain, pivot=lift, flat=True)
            # A flat master has no print curve, so there is no wedge to print through it.
            self._set_strips_available(wedge=False)
            self._usable_span = None
            self.curve_widget.set_usable_span(None, 0)
        elif self.controller.state.negative_peek:
            # No curve ran, so there is nothing to plot or to print the wedge through;
            # the chart itself already suppressed the curve in _update_histograms.
            self._set_strips_available(wedge=False)
            self._usable_span = None
            self.curve_widget.set_usable_span(None, 0)
        else:
            # Mirror PhotometricProcessor, so the plotted curve matches the render under the Auto
            # Grade, Auto Density and Cast Removal toggles.
            slopes, pivots, curvatures = curve_params_from_metrics(config, process_mode, metrics)
            # Green channel is the base curve (white reference + stats slope).
            slope, pivot = slopes[1], pivots[1]
            highlight_hold = auto_highlight_from_metrics(config, process_mode, metrics)
            shadow_density = config.shadow_density + auto_shadow_from_metrics(config, process_mode, metrics)
            self.curve_widget.update_curve(
                config,
                slope=slope,
                pivot=pivot,
                slopes=slopes,
                pivots=pivots,
                curvatures=curvatures,
                highlight_hold=highlight_hold,
                shadow_density=shadow_density,
                process_mode=process_mode,
                mask=(
                    (
                        metrics["contrast_mask_centre"],
                        metrics.get("norm_density_range") or 0.0,
                        filtration_offsets(
                            (config.wb_cyan, config.wb_magenta, config.wb_yellow),
                            metrics.get("final_bounds") or metrics.get("log_bounds"),
                        ),
                    )
                    if metrics.get("contrast_mask_centre") is not None
                    else None
                ),
            )
            self.controls_panel.paper_curve.set_curves(*self.curve_widget.curves())
            self._update_step_wedge(config, process_mode, slope, pivot, metrics)

        from negpy.features.exposure.models import print_constants
        from negpy.features.exposure.stats import FACT_ROWS, negative_statistics
        from negpy.features.transparency.logic import transfer_assumed_anchor

        clip_low, clip_high = self._clip_fracs
        rows = negative_statistics(
            metrics.get("norm_density_range"),
            metrics.get("metered_anchor"),
            clip_low,
            clip_high,
            scan_clip=metrics.get("scan_clip_fractions"),
            repair=self._repair_fractions(metrics),
            gamut=self._gamut_fraction(metrics),
            density_above_base=metrics.get("density_above_base"),
            base_source=str(metrics.get("base_source") or ""),
            clip_proofed=self._scope_lut is not None,
            lost=self._lost_shares(metrics, prints),
            assumed_anchor=print_constants(config.tone_version)["assumed_anchor"] if prints else transfer_assumed_anchor(),
        )
        self.facts_line.set_rows(rows[:FACT_ROWS])
        self.stats_widget.update_stats(rows[FACT_ROWS:])
        self._sync_header_facts()
        for chart in (self.curve_widget, self.waveform_widget, self.parade_widget, self.vectorscope_widget):
            chart.setAccessibleDescription(self.facts_line.text())

    def _lost_shares(self, metrics: Dict[str, Any], prints: bool) -> Any:
        """The (black, white) shares that print with no detail. A slide has no paper curve, so its
        pure black and pure white stand in."""
        from negpy.features.exposure.analysis import lost_shares

        if not prints and None not in self._clip_fracs:
            return self._clip_fracs
        return lost_shares(metrics.get("histogram_density"), self._usable_span)

    def _repair_fractions(self, metrics: Dict[str, Any]) -> Any:
        """The render's repair shares, with ICE's in the infrared place: it ran in the decode, before the render."""
        repair = metrics.get("repair_fractions")
        state = self.controller.state
        return (state.ice_share, *repair[1:]) if repair and state.ice_status else repair

    def _gamut_fraction(self, metrics: Dict[str, Any]) -> Any:
        """Share of the frame the proofed output profile cannot print, or None when
        nothing is being proofed to. The engine measures the frame's colors and knows
        nothing about profiles; the gamut mask is built here, where the ICC lives."""
        hist_color = metrics.get("histogram_color")
        if hist_color is None:
            return None
        from negpy.features.exposure.analysis import gamut_fraction
        from negpy.infrastructure.display.color_mgmt import get_gamut_lut

        _display_cs, _monitor, proof = self.controller.display_transform_params()
        if proof is None:
            return None
        ws_cs = self.controller.state.workspace_color_space
        cached = self._gamut_frac_cache
        if cached is not None and cached[0] is hist_color and cached[1] == (ws_cs, proof):
            return cached[2]
        lut = get_gamut_lut(ws_cs, proof)
        frac = gamut_fraction(hist_color, lut)
        self._gamut_frac_cache = (hist_color, (ws_cs, proof), frac)
        return frac

    def _update_step_wedge(self, config: Any, process_mode: Any, slope: float, pivot: float, metrics: Dict[str, Any]) -> None:
        """21 known log exposures through the same curve the chart just plotted, then the
        render's own alternative process and toning, so the wedge is the print as made."""
        from negpy.features.exposure.analysis import wedge_luma, wedge_rgb, wedge_step_density, wedge_usable_span, wedge_vals
        from negpy.infrastructure.display.icc_lut import apply_lut_f32
        from negpy.features.exposure.logic import auto_highlight_from_metrics, print_curve, print_curve_output
        from negpy.services.rendering.engine import print_wedge

        hold = auto_highlight_from_metrics(config, process_mode, metrics)
        curve = print_curve_output(print_curve(config, slope, pivot, process_mode, highlight_hold=hold), wedge_vals())
        enc = print_wedge(self.controller.session.state.config, curve)
        display_cs, monitor_bytes, proof = self.controller.display_transform_params()
        # Under Proof Scopes the marks read the proofed patches, as the clipping does.
        lut = self._scope_lut
        proofed = enc if not isinstance(lut, np.ndarray) else apply_lut_f32(wedge_rgb(enc)[None], lut)[0]
        span = wedge_usable_span(wedge_luma(proofed))
        step_density = wedge_step_density(metrics.get("norm_density_range"))
        self.step_wedge.update_data(enc, step_density, display_cs, monitor_bytes, proof, span=span)
        self._usable_span = span
        self.curve_widget.set_usable_span(span, len(enc), step_density)
        self._set_strips_available(wedge=True)
