from negpy.kernel.system.i18n import tr
from negpy.kernel.system.config import DEFAULT_WORKSPACE_CONFIG
from negpy.kernel.system.text import count_of
import math
import os

import numpy as np
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QVBoxLayout,
    QWidget,
)

from negpy.desktop.session import ToolMode
from negpy.desktop.view.sidebar.base import BaseSidebar, SliderPage
from negpy.desktop.view.sidebar.tone import _CH_LABEL, _CH_SUFFIX, channel_pages, channel_selector
from negpy.desktop.view.styles.templates import (
    channel_markup,
    clearable_tool_toggle,
    field_row,
    header_actions,
    hint_label,
    section_subheader,
    set_hint_kind,
    tool_toggle,
    wrap_tooltip,
)
from negpy.desktop.view.widgets.stats import CLIPPING_TOOLTIP
from negpy.features.exposure.stats import clipping_row
from negpy.services.assets import rolls
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.segmented_choice import RightClickToggleAll, SegmentedChoice
from negpy.desktop.view.widgets.step_combo import StepCombo
from negpy.desktop.view.widgets.fold import group_fold, rail_fold
from negpy.desktop.view.widgets.sliders import CompactSlider, SliderGroup
from negpy.features.exposure.models import EXPOSURE_CONSTANTS
from negpy.features.hdr.logic import output_scale
from negpy.features.hdr.models import ANCHOR_EV_UNSET, hdr_active
from negpy.features.process.models import SOURCE_ENCODING_LABELS, ProcessMode, SourceEncoding, invalidate_local_bounds
from negpy.infrastructure.loaders.constants import SUPPORTED_TIFF_EXTENSIONS

# The files whose Positive decode follows Source Encoding.
_ENCODED_EXTENSIONS = SUPPORTED_TIFF_EXTENSIONS

_RECOGNIZE_REASONS = {
    "frame_too_small": tr("The frame is too small to recognize"),
    "empty_frame": tr("The frame is empty"),
    "no_film_edge": tr("No film edge was found"),
    "no_stable_base_colour": tr("No stable film base color was found"),
    "base_mask_failed": tr("The film base mask could not be measured"),
    "implausible_base_mask": tr("The film base mask does not fit this frame"),
    "no_picture": tr("No picture area was found"),
    "no_solid_base": tr("No solid film base was found outside the picture"),
    "base_metering_too_small": tr("The film base area is too small after the inset"),
    "base_reading_failed": tr("The film base has no readable pixels"),
}

_SOURCE_ENCODING_TIPS = {
    SourceEncoding.AUTO: tr("Auto: the file's profile or color tag; untagged, linear above 8 bits and sRGB at 8 bits."),
    SourceEncoding.LINEAR: tr("Linear: the samples are linear light, such as a scanner's raw output."),
    SourceEncoding.GAMMA_22: tr("2.2: the samples carry a 2.2 gamma in Adobe RGB primaries."),
}

# Luma Range Clip slider mapping: positions 0 to 100 clip the histogram tails, and
# negative positions map to an outward log-density margin, a gentler-than-zero stretch.
_LUMA_MARGIN_MIN = 1e-6
_LUMA_MARGIN_MAX = 1.0

# Color Clip slider: the per-channel-balance sampling depth, log-interpolated around the
# neutral (pos 0 = base_color_clip). It sets the luma-band depth of the same-pixel
# dense-end refs and the clip percentile of the thin-end fallback pass. The ends reach
# _COLOR_CLIP_MIN (gentlest, near-extreme bounds) and _COLOR_CLIP_MAX (tightest balance).
_COLOR_CLIP_NEUTRAL = float(EXPOSURE_CONSTANTS["base_color_clip"])
_COLOR_CLIP_MIN = 1e-6
_COLOR_CLIP_MAX = 5.0

# Mode bar: one film icon per mode, with the color carrying which one. Orange mask,
# silver grey, slide blue.
_MODES = (
    (ProcessMode.C41, tr("Color"), THEME.mode_c41, tr("Color Negative (C-41): orange-masked negative")),
    (ProcessMode.BW, tr("B&W"), THEME.mode_bw, tr("B&W: a black-and-white print, from a B&W negative or a color negative.")),
    (ProcessMode.E6, tr("Slide"), THEME.mode_e6, tr("Transparency: slide or reversal film")),
)


def _luma_range_slider_to_value(pos: float) -> float:
    if pos >= 0:
        return math.pow(10, 0.05 * pos - 5)
    lo, hi = math.log10(_LUMA_MARGIN_MIN), math.log10(_LUMA_MARGIN_MAX)
    margin = math.pow(10, lo + (-pos / 100.0) * (hi - lo))
    return -margin


def _luma_range_value_to_slider(v: float) -> float:
    if v >= 0:
        return 20 * (math.log10(max(v, 1e-5)) + 5)
    lo, hi = math.log10(_LUMA_MARGIN_MIN), math.log10(_LUMA_MARGIN_MAX)
    return -100.0 * (math.log10(-v) - lo) / (hi - lo)


def _color_slider_to_value(pos: float) -> float:
    ln = math.log10(_COLOR_CLIP_NEUTRAL)
    end = math.log10(_COLOR_CLIP_MAX if pos >= 0 else _COLOR_CLIP_MIN)
    return math.pow(10, ln + (abs(pos) / 100.0) * (end - ln))


def _color_value_to_slider(v: float) -> float:
    ln = math.log10(_COLOR_CLIP_NEUTRAL)
    lv = math.log10(min(max(v, _COLOR_CLIP_MIN), _COLOR_CLIP_MAX))
    if v >= _COLOR_CLIP_NEUTRAL:
        return 100.0 * (lv - ln) / (math.log10(_COLOR_CLIP_MAX) - ln)
    return -100.0 * (lv - ln) / (math.log10(_COLOR_CLIP_MIN) - ln)


def _picked_densities(picked: tuple | None) -> str:
    """A picked end as per-channel density (minus log10 transmittance), or Auto."""
    if picked is None:
        return tr("Auto")
    values = channel_markup([f"{name} {-v:.2f}" for name, v in zip("RGB", picked)])
    return tr("Picked: {values}", values=values)


class ProcessSidebar(BaseSidebar):
    """
    Panel for core film processing, normalization, and roll management.
    """

    def set_clipping(self, clip_low: float | None, clip_high: float | None) -> None:
        """Show the print's shadow and highlight clipping shares: the Analysis stats' Clipping row."""
        row = clipping_row(clip_low, clip_high)
        self.clipping_hint.setText(tr("{value}: {value1}", value=tr(row.name), value1=row.value))
        set_hint_kind(self.clipping_hint, "warning" if row.warn else "muted")

    def _init_ui(self) -> None:
        conf = self.state.config.process
        default = DEFAULT_WORKSPACE_CONFIG.process

        # The top of the "Setup" Roll-tab card -- ControlsPanel wraps it in that section,
        # so it carries no header of its own; deliberately not in
        # self.layout, the same reason analysis_bar below is not.
        self.mode_bar = QWidget()
        mode_col = QVBoxLayout(self.mode_bar)
        mode_col.setContentsMargins(0, 0, 0, 0)
        mode_col.setSpacing(THEME.space_sm)

        mode_row = QHBoxLayout()
        mode_col.addLayout(mode_row)
        self.mode_btn = SegmentedChoice(tuple(("mdi6.film", label, color) for _mode, label, color, _tip in _MODES), tr("Film process"))
        for i, (*_rest, tip) in enumerate(_MODES):
            self.mode_btn.set_choice_tooltip(i, tip)
        mode_row.addWidget(self.mode_btn, 1)

        # Lives beside Film Mode, not inside Normalization: whether the source is
        # already a finished positive is a fact about the file, not a Normalization
        # setting to dig for.
        self.positive_source_btn = self._labeled_toggle(
            "fa5s.image",
            tr("Positive"),
            conf.positive_source,
            (tr("Positive, slides only: the file is already a positive, such as a scanned print or another app's export.")),
        )
        # "&&": QPushButton reads a single "&" as a mnemonic and hides it.
        self.slide_bw_btn = self._labeled_toggle("fa5s.adjust", tr("B&W Slide").replace("&", "&&"), conf.slide_bw, "")
        slide_row = QHBoxLayout()
        slide_row.setSpacing(THEME.space_sm)
        slide_row.addWidget(self.positive_source_btn, 1)
        slide_row.addWidget(self.slide_bw_btn, 1)
        mode_col.addLayout(slide_row)

        self.source_encoding_btn = StepCombo.of(
            [tr(SOURCE_ENCODING_LABELS[enc]) for enc in SourceEncoding],
            tr("Encoding: how the file's samples encode light."),
            [enc.value for enc in SourceEncoding],
        )
        for i, enc in enumerate(SourceEncoding):
            self.source_encoding_btn.set_item_tooltip(i, _SOURCE_ENCODING_TIPS[enc])
        self.source_encoding_row = QWidget()
        self.source_encoding_row.setLayout(field_row(tr("Encoding"), self.source_encoding_btn))
        self.source_encoding_row.layout().setContentsMargins(0, 0, 0, 0)
        self.source_encoding_row.setVisible(False)
        mode_col.addWidget(self.source_encoding_row)

        self.lock_bounds_btn = self._small_toggle(
            "fa5s.lock",
            tr("Lock"),
            False,
            tr("Lock Bounds: keep this frame's measured black and white points, even when the crop or Roll Analysis changes."),
        )

        # Everything that measures this frame, or nudges what the measurement produced.
        # ControlsPanel places it on the Metering card, so it sits outside self.layout --
        # the same reason mode_bar sits above every Roll-tab card.
        self.analysis_bar = QWidget()
        # Nested in a card body, so it takes the body's transparent rule, not the global QWidget fill.
        self.analysis_bar.setObjectName("collapsible_content_body")
        analysis_col = QVBoxLayout(self.analysis_bar)
        analysis_col.setContentsMargins(0, 0, 0, 0)
        analysis_col.setSpacing(THEME.space_sm)
        self.analysis_buffer_slider = CompactSlider(tr("Analysis Buffer"), 0.0, 0.25, default.analysis_buffer, value=conf.analysis_buffer)
        self.reanalyze_frame_btn = self._labeled_action(
            "fa5s.redo",
            tr("Measure Alone"),
            tr("Measure Alone: take this frame off the roll average and measure it on its own, from its current crop."),
        )
        self.analysis_header = section_subheader(tr("ANALYSIS"))
        analysis_col.addLayout(header_actions(self.analysis_header, self.lock_bounds_btn))
        self.clipping_hint = hint_label("")
        self.clipping_hint.setToolTip(wrap_tooltip(CLIPPING_TOOLTIP))
        analysis_col.addWidget(self.clipping_hint)
        self.set_clipping(None, None)

        self.analysis_region_btn = clearable_tool_toggle(
            "fa5s.vector-square",
            tr("Draw Region"),
            tr("Draw a region on the picture for NegPy to measure, then double-click inside it to confirm."),
            tr("Clear Region: let NegPy pick the area to measure."),
        )
        self.clear_analysis_region_btn = self.analysis_region_btn.clear_btn
        # The automatic metering answer sits beside Draw Region: both name the area the
        # meters read, so they belong on one row. The wand is the automatic one.
        self.auto_metering_btn = tool_toggle(
            "fa5s.magic",
            "",
            tr("Auto Metering Region: find the picture area and measure inside it, instead of the region you drew."),
        )
        self.auto_base_dmin_btn = tool_toggle(
            "fa5s.magic",
            "",
            tr("Auto Film Base Dmin: find the film base and set the black point from it, instead of the point you picked."),
        )
        tools_row = QHBoxLayout()
        tools_row.addWidget(self.reanalyze_frame_btn, 1)
        tools_row.addWidget(self.analysis_region_btn, 1)
        tools_row.addWidget(self.auto_metering_btn)
        analysis_col.addLayout(tools_row)

        self.luma_range_clip_slider = CompactSlider(
            tr("Luma Range Clip"),
            -100,
            100,
            _luma_range_value_to_slider(default.luma_range_clip),
            value=_luma_range_value_to_slider(conf.luma_range_clip),
            precision=1,
            step=1,
            has_neutral=True,
        )
        self.color_range_clip_slider = CompactSlider(
            tr("Color Clip"),
            -100,
            100,
            _color_value_to_slider(default.color_range_clip),
            value=_color_value_to_slider(conf.color_range_clip),
            precision=1,
            step=1,
            has_neutral=True,
        )
        self.clip_fold = rail_fold("metering_clip", self.analysis_buffer_slider, self.luma_range_clip_slider, self.color_range_clip_slider)
        analysis_col.addWidget(self.analysis_buffer_slider)
        analysis_col.addWidget(self.clip_fold)

        self.auto_metering_hint = hint_label("")
        self.auto_base_dmin_hint = hint_label("")
        self.meter_inset_slider = CompactSlider(
            tr("Metering Inset"),
            0.0,
            20.0,
            default.meter_inset_percent,
            value=conf.meter_inset_percent,
            step=0.5,
            precision=1,
            unit="%",
        )
        self.meter_inset_slider.setToolTip(wrap_tooltip(tr("How far inside the picture area the auto metering region starts")))
        self.base_inset_slider = CompactSlider(
            tr("Film Base Inset"),
            0.0,
            30.0,
            default.base_inset_px,
            value=conf.base_inset_px,
            step=1.0,
            precision=0,
            unit=" px",
        )
        self.base_inset_slider.setToolTip(wrap_tooltip(tr("How far inside the film base area the auto black point is measured")))
        # The insets fold under the wand that owns them.
        meter_inset_row, self.meter_inset_fold = group_fold("metering_auto_region", tr("Metering Inset"), self.meter_inset_slider)
        base_inset_row, self.base_inset_fold = group_fold("metering_auto_base", tr("Film Base Inset"), self.base_inset_slider)
        # The hint and the inset fold belong to the wand above them, so a rail ties the
        # three together and the user reads them as one answer.
        analysis_col.addWidget(SliderGroup(self.auto_metering_hint, meter_inset_row, self.meter_inset_fold))

        self.dmin_btn = clearable_tool_toggle(
            "mdi6.circle-outline",
            tr("Dmin: Thinnest Spot"),
            tr("Dmin: click the film base or the deepest shadow to set this frame's black point by hand."),
            tr("Clear Dmin: measure the black point automatically again."),
        )
        self.dmax_btn = clearable_tool_toggle(
            "mdi6.circle",
            tr("Dmax: Densest Spot"),
            tr("Dmax: click the brightest highlight to set this frame's white point by hand."),
            tr("Clear Dmax: measure the white point automatically again."),
        )
        self.dmin_hint = hint_label("")
        self.dmax_hint = hint_label("")
        # The automatic film base sits beside Dmin: both set the black point, so they
        # belong on one row. The wand is the automatic one.
        dmin_row = QHBoxLayout()
        dmin_row.addWidget(self.dmin_btn, 1)
        dmin_row.addWidget(self.auto_base_dmin_btn)
        pick_row, self.pick_fold = group_fold(
            "metering_picks",
            tr("Pick by Hand"),
            dmin_row,
            SliderGroup(self.auto_base_dmin_hint, base_inset_row, self.base_inset_fold),
            self.dmin_hint,
            self.dmax_btn,
            self.dmax_hint,
        )
        analysis_col.addLayout(pick_row)
        analysis_col.addWidget(self.pick_fold)

        self.ch_btn = channel_selector(
            tr("Global changes all colors, and R, G or B changes one color layer."),
        )
        self.white_point_slider = CompactSlider(
            tr("White Point"), -0.25, 0.25, default.white_point_offset, value=conf.white_point_offset, has_neutral=True
        )
        self.black_point_slider = CompactSlider(
            tr("Black Point"), -0.25, 0.25, default.black_point_offset, value=conf.black_point_offset, has_neutral=True
        )
        point_row, point_fold = group_fold(
            "metering_points", tr("White / Black Point"), self.ch_btn, self.white_point_slider, self.black_point_slider
        )
        self.point_header = point_fold.button
        analysis_col.addLayout(point_row)
        analysis_col.addWidget(point_fold)

        # Which baseline each axis' bounds come from: the roll's shared meter or the frame's
        # own analysis. ControlsPanel places it at the top of the Roll Analysis card.
        self.baseline_bar = QWidget()
        # Nested in a card body, so it takes the body's transparent rule, not the global QWidget fill.
        self.baseline_bar.setObjectName("collapsible_content_body")
        baseline_col = QVBoxLayout(self.baseline_bar)
        baseline_col.setContentsMargins(0, 0, 0, 0)
        baseline_col.setSpacing(THEME.space_sm)
        self.avg_header = section_subheader(tr("USE AVERAGE"))
        baseline_col.addWidget(self.avg_header)
        self.baseline_source_hint = hint_label("")
        baseline_col.addWidget(self.baseline_source_hint)
        avg_row = QHBoxLayout()
        self.use_luma_avg_btn = self._small_toggle(
            "mdi6.brightness-6",
            tr("Luma"),
            conf.use_luma_average,
            tr("Use the roll's average black and white points, with color still per frame; right-click turns every average on or off."),
        )
        self.use_color_avg_btn = self._small_toggle(
            "mdi6.palette-outline",
            tr("Color"),
            conf.use_color_average,
            tr("Use the roll's average color balance, with black and white points still per frame."),
        )
        self.use_cast_avg_btn = self._small_toggle(
            "mdi6.scale-balance",
            tr("Cast"),
            conf.use_cast_average,
            tr("Color negatives only: use the roll's gray balance for Cast Removal, so frames under one light match."),
        )
        for btn in (self.use_luma_avg_btn, self.use_color_avg_btn, self.use_cast_avg_btn):
            avg_row.addWidget(btn)
        baseline_col.addLayout(avg_row)
        self._use_all_averages = RightClickToggleAll([self.use_luma_avg_btn, self.use_color_avg_btn, self.use_cast_avg_btn])

        # Render exposure for a merged bracket, continuous rather than snapped to the frames that
        # happen to have been shot. The menu still offers those and writes a frame name; this
        # writes a value and wins. 0 = the reference, the brightest unclipped frame, which is the
        # most a merge can open at. output_scale clamps above it.
        self.render_ev_slider = CompactSlider(tr("Render Exposure"), -4.0, 0.0, 0.0, step=0.05, unit=" st")
        self.render_ev_slider.setToolTip(
            wrap_tooltip(tr("Which exposure of a merged bracket to show, in stops below the brightest usable shot."))
        )
        # Live again: the merge is cached unscaled, so a change of exposure is one multiply on the
        # cached buffer rather than another decode of the bracket. valueChanged is already
        # trailing-debounced, so a drag costs a few of those, not a few decodes.
        self.render_ev_slider.valueChanged.connect(lambda v: self.controller.set_hdr_anchor_ev(float(v), persist=False))
        self.render_ev_slider.valueCommitted.connect(lambda v: self.controller.set_hdr_anchor_ev(float(v)))
        self.render_ev_slider.setVisible(False)

        self.layout.addWidget(self.render_ev_slider)

        self.layout.addStretch()

    def _connect_signals(self) -> None:
        self.mode_btn.currentChanged.connect(lambda i: self._on_mode_changed(_MODES[i][0]))
        self.lock_bounds_btn.toggled.connect(self._on_lock_bounds_toggled)

        self.reanalyze_frame_btn.clicked.connect(self._on_reanalyze_frame)
        self.analysis_buffer_slider.valueChanged.connect(lambda v: self._on_buffer_changed(v, persist=False))
        self.analysis_buffer_slider.valueCommitted.connect(lambda v: self._on_buffer_changed(v, persist=True))
        self.analysis_buffer_slider.dragStarted.connect(lambda: self.controller.analysis_buffer_drag_changed.emit(True))
        self.analysis_buffer_slider.dragEnded.connect(lambda: self.controller.analysis_buffer_drag_changed.emit(False))
        self.analysis_region_btn.toggled.connect(self._on_analysis_region_toggled)
        self.clear_analysis_region_btn.clicked.connect(self.controller.clear_analysis_region)
        self.auto_metering_btn.toggled.connect(lambda on: self._on_recognize_toggled("auto_metering", on))
        self.auto_base_dmin_btn.toggled.connect(lambda on: self._on_recognize_toggled("auto_film_base_dmin", on))
        self.meter_inset_slider.valueChanged.connect(lambda v: self._on_recognize_inset_changed("meter_inset_percent", v, persist=False))
        self.meter_inset_slider.valueCommitted.connect(lambda v: self._on_recognize_inset_changed("meter_inset_percent", v, persist=True))
        self.base_inset_slider.valueChanged.connect(lambda v: self._on_recognize_inset_changed("base_inset_px", v, persist=False))
        self.base_inset_slider.valueCommitted.connect(lambda v: self._on_recognize_inset_changed("base_inset_px", v, persist=True))
        for btn, mode, field in ((self.dmin_btn, ToolMode.DMIN_PICK, "manual_dmin"), (self.dmax_btn, ToolMode.DMAX_PICK, "manual_dmax")):
            btn.toggled.connect(lambda on, mode=mode: self.controller.set_active_tool(mode if on else ToolMode.NONE))
            btn.clear_btn.clicked.connect(lambda _=False, field=field: self.controller.clear_bounds_pick(field))

        self.luma_range_clip_slider.valueChanged.connect(lambda v: self._on_luma_range_clip_changed(v, persist=False))
        self.luma_range_clip_slider.valueCommitted.connect(lambda v: self._on_luma_range_clip_changed(v, persist=True))

        self.color_range_clip_slider.valueChanged.connect(lambda v: self._on_color_range_clip_changed(v, persist=False))
        self.color_range_clip_slider.valueCommitted.connect(lambda v: self._on_color_range_clip_changed(v, persist=True))

        self.positive_source_btn.toggled.connect(self._on_positive_source_toggled)
        self.slide_bw_btn.toggled.connect(self.controller.set_slide_bw)
        self.source_encoding_btn.currentIndexChanged.connect(self._on_source_encoding_changed)
        self.use_luma_avg_btn.toggled.connect(self._on_use_luma_average_toggled)
        self.use_color_avg_btn.toggled.connect(self._on_use_color_average_toggled)
        self.use_cast_avg_btn.toggled.connect(self._on_use_cast_average_toggled)
        self._use_all_averages.toggledAll.connect(self._on_use_all_averages)

        self.white_point_slider.valueChanged.connect(lambda v: self._on_white_point_changed(v, persist=False))
        self.white_point_slider.valueCommitted.connect(lambda v: self._on_white_point_changed(v, persist=True))
        self.black_point_slider.valueChanged.connect(lambda v: self._on_black_point_changed(v, persist=False))
        self.black_point_slider.valueCommitted.connect(lambda v: self._on_black_point_changed(v, persist=True))
        self.ch_btn.currentChanged.connect(lambda _i: self.sync_ui())
        self.sync_ui()

    def _channel_index(self) -> int:
        return self.ch_btn.currentIndex()

    def slider_pages(self) -> tuple[SliderPage, ...]:
        return channel_pages(
            self.ch_btn,
            self.state.config.process,
            (
                (tr("White Point"), self.white_point_slider, self.white_point_slider, "white_point_offset", "white_point_trim"),
                (tr("Black Point"), self.black_point_slider, self.black_point_slider, "black_point_offset", "black_point_trim"),
            ),
        )

    def _wp_field(self) -> str:
        idx = self._channel_index()
        return "white_point_offset" if idx == 0 else f"white_point_trim_{_CH_SUFFIX[idx - 1]}"

    def _bp_field(self) -> str:
        idx = self._channel_index()
        return "black_point_offset" if idx == 0 else f"black_point_trim_{_CH_SUFFIX[idx - 1]}"

    def _on_white_point_changed(self, val: float, persist: bool = True) -> None:
        self.controller.set_roll_default("process", persist=persist, readback_metrics=persist, **{self._wp_field(): val})

    def _on_black_point_changed(self, val: float, persist: bool = True) -> None:
        self.controller.set_roll_default("process", persist=persist, readback_metrics=persist, **{self._bp_field(): val})

    def _on_lock_bounds_toggled(self, checked: bool) -> None:
        self.update_config_section("process", lock_bounds=checked, persist=True, render=False)
        self.sync_ui()

    def _on_mode_changed(self, mode: str) -> None:
        self.controller.set_process_mode(mode)
        self.sync_ui()

    def _on_positive_source_toggled(self, checked: bool) -> None:
        self.controller.set_positive_source(checked)

    def _on_source_encoding_changed(self, _index: int) -> None:
        self.controller.set_source_encoding(str(self.source_encoding_btn.currentData()))

    def _on_use_luma_average_toggled(self, checked: bool) -> None:
        self._toggle_roll_axis(use_luma_average=checked)

    def _on_use_color_average_toggled(self, checked: bool) -> None:
        self._toggle_roll_axis(use_color_average=checked)

    def _on_use_cast_average_toggled(self, checked: bool) -> None:
        self.controller.set_roll_average(use_cast_average=checked)

    def _on_use_all_averages(self, checked: bool) -> None:
        fields = {
            self.use_luma_avg_btn: "use_luma_average",
            self.use_color_avg_btn: "use_color_average",
            self.use_cast_avg_btn: "use_cast_average",
        }
        self.controller.set_roll_average(**{f: checked for a, f in fields.items() if not a.isHidden() and a.isEnabled()})

    def _toggle_roll_axis(self, **axis: bool) -> None:
        self.controller.set_roll_average(**axis)

    def _on_analysis_region_toggled(self, checked: bool) -> None:
        self.controller.set_active_tool(ToolMode.ANALYSIS_DRAW if checked else ToolMode.NONE)

    def _on_buffer_changed(self, val: float, persist: bool = True) -> None:
        self.controller.set_roll_default(
            "process",
            persist=persist,
            readback_metrics=persist,
            analysis_buffer=val,
            **invalidate_local_bounds(self.state.config.process),
        )
        self.controller.analysis_buffer_preview_requested.emit(val)

    def _on_recognize_toggled(self, field: str, on: bool) -> None:
        """Turn one recognition answer on or off. The switch decides which answer wins:
        on means the automatic one, off means the hand-drawn one."""
        self.controller.set_roll_default(
            "process",
            persist=True,
            readback_metrics=True,
            **{field: bool(on)},
            **invalidate_local_bounds(self.state.config.process),
        )

    def _on_recognize_inset_changed(self, field: str, val: float, persist: bool = True) -> None:
        """A recognition inset. It changes what the meters read, so the bounds drop with it."""
        self.controller.set_roll_default(
            "process",
            persist=persist,
            readback_metrics=persist,
            **{field: float(val)},
            **invalidate_local_bounds(self.state.config.process),
        )

    def _sync_recognize_hints(self, conf, rides: bool) -> None:
        regions = self.state.last_metrics.get("recognized_regions")
        found = regions is not None and regions.metering is not None
        reason = (
            _RECOGNIZE_REASONS.get(regions.reason, tr("Nothing recognized"))
            if regions is not None and regions.reason
            else tr("Nothing recognized")
        )
        if not conf.auto_metering:
            self.auto_metering_hint.setText(tr("Off: the region you drew is measured."))
        elif not found:
            self.auto_metering_hint.setText(tr("Not recognized: {reason}. The region you drew is measured.", reason=reason))
        elif conf.analysis_rect is not None:
            self.auto_metering_hint.setText(tr("Recognized: the picture area is found, but the region you drew is measured."))
        else:
            self.auto_metering_hint.setText(tr("Recognized: the picture area is measured."))
        base_found = regions is not None and regions.base_log is not None
        if rides:
            self.auto_base_dmin_hint.setText(tr("Off while this frame prints on the roll average."))
        elif not conf.auto_film_base_dmin:
            self.auto_base_dmin_hint.setText(tr("Off: the black point you picked is used."))
        elif not base_found:
            self.auto_base_dmin_hint.setText(tr("Not recognized: {reason}. The black point you picked is used.", reason=reason))
        elif conf.manual_dmin is not None:
            self.auto_base_dmin_hint.setText(tr("Recognized: the film base is found, but the black point you picked is used."))
        else:
            self.auto_base_dmin_hint.setText(tr("Recognized: the film base sets the black point."))
        set_hint_kind(self.auto_metering_hint, "warning" if conf.auto_metering and not found else "muted")
        set_hint_kind(self.auto_base_dmin_hint, "warning" if conf.auto_film_base_dmin and not base_found and not rides else "muted")

    def _cast_baseline_ready(self, conf) -> bool:
        """A neutral axis on this frame, or on the baseline its Cast toggle would take."""
        if conf.locked_neutral_axis is not None:
            return True
        state = self.controller.state
        found = rolls.frame_saved_baseline(
            self.controller.session.repo, state.active_roll_id, state.current_file_hash or "", rolls.average_scope(conf)
        )
        return found is not None and found[0]["axis"] is not None

    def _update_baseline_source_hint(self, conf, transfer: bool) -> None:
        """Names the baseline the average axes read; hidden while neither axis rides one."""
        riding = (conf.use_luma_average or conf.use_color_average) and not transfer
        self.baseline_source_hint.setVisible(riding)
        if not riding:
            return
        if conf.is_locked_initialized:
            repo = self.controller.session.repo
            stale = rolls.frame_baseline_stale(repo, conf)
            outlier = rolls.frame_is_outlier(repo, conf, self.controller.state.current_file_hash or "")
            set_hint_kind(self.baseline_source_hint, "warning" if stale or outlier else "muted")
            baseline = rolls.baseline_label(repo, conf)
            if stale:
                text = tr("Baseline: {value}, from an older analysis", value=baseline)
            elif outlier:
                text = tr(
                    "Baseline: {value}. This frame's color is far from the average, so the average can shift its color", value=baseline
                )
            else:
                text = tr("Baseline: {value}", value=baseline)
            self.baseline_source_hint.setText(text)
        elif self.controller.measuring_baseline() is True:
            set_hint_kind(self.baseline_source_hint, "muted")
            self.baseline_source_hint.setText(tr("Measuring the average…"))
        else:
            set_hint_kind(self.baseline_source_hint, "warning")
            self.baseline_source_hint.setText(tr("No baseline yet: this frame uses its own analysis until Roll Analysis runs"))

    def _sync_reanalyze_btn(self, locked: bool) -> None:
        on_selection = not self.controller.session.selection_is_open_frame()
        self.reanalyze_frame_btn.setEnabled(on_selection or not locked)
        if on_selection:
            n = count_of(len(self.state.selected_indices), "frame").title()
            tip = tr("Measure {value} Alone: take each selected frame off the roll average and measure it on its own.", value=n)
        else:
            tip = tr("Measure Alone: take this frame off the roll average and measure it on its own, from its current crop.")
        self.reanalyze_frame_btn.setToolTip(wrap_tooltip(tip))

    def _on_reanalyze_frame(self) -> None:
        self.controller.reanalyze_selection()

    def _on_luma_range_clip_changed(self, val: float, persist: bool = True) -> None:
        self.controller.set_roll_default(
            "process",
            persist=persist,
            readback_metrics=persist,
            luma_range_clip=_luma_range_slider_to_value(val),
            **invalidate_local_bounds(self.state.config.process),
        )

    def _on_color_range_clip_changed(self, val: float, persist: bool = True) -> None:
        self.controller.set_roll_default(
            "process",
            persist=persist,
            readback_metrics=persist,
            color_range_clip=_color_slider_to_value(val),
            **invalidate_local_bounds(self.state.config.process),
        )

    def sync_ui(self) -> None:
        conf = self.state.config.process
        self.block_signals(True)
        try:
            self.mode_btn.setCurrentIndex(next(i for i, (mode, *_rest) in enumerate(_MODES) if mode == conf.process_mode))
            self.analysis_buffer_slider.setValue(conf.analysis_buffer)
            self.luma_range_clip_slider.setValue(_luma_range_value_to_slider(conf.luma_range_clip))
            self.color_range_clip_slider.setValue(_color_value_to_slider(conf.color_range_clip))
            self.use_luma_avg_btn.setChecked(conf.use_luma_average)
            self.use_color_avg_btn.setChecked(conf.use_color_average)
            self.use_cast_avg_btn.setChecked(conf.use_cast_average)

            # Transparency transfer: the stretch is a fixed window anchored to the decoder's white
            # level, so nothing that tunes a measured stretch has anything to act on.
            from negpy.features.process.path import RenderPath, render_path

            is_e6 = conf.process_mode == ProcessMode.E6
            transfer = render_path(conf) is not RenderPath.PRINT

            # Greyed on a merge, not hidden: the render already ignores it, since WorkspaceConfig
            # holds that invariant, and a control that vanishes teaches nothing about why.
            merged = hdr_active(self.state.config.hdr)

            self.positive_source_btn.setVisible(is_e6)
            self.positive_source_btn.setChecked(conf.positive_source)
            self.slide_bw_btn.setVisible(is_e6)
            self.slide_bw_btn.setChecked(conf.slide_bw)
            path = self.state.current_file_path or ""
            encodes = os.path.splitext(path)[1].lower() in _ENCODED_EXTENSIONS
            self.source_encoding_row.setVisible(is_e6 and conf.positive_source and encodes)
            self.source_encoding_btn.setCurrentIndex(self.source_encoding_btn.findData(SourceEncoding(conf.source_encoding).value))

            # Only a merge has a render exposure to choose, and only the transfer path uses a fixed
            # window for it to mean anything against.
            self.render_ev_slider.setVisible(merged and transfer)
            if merged:
                hdr = self.state.config.hdr
                ev = float(hdr.hdr_anchor_ev)
                if ev >= ANCHOR_EV_UNSET:
                    # Unset means the bracket's middle exposure, which is only 0 EV when it clamps there. A
                    # bare 0.00 would misreport where the picture sits on any bracket spread either side of
                    # the reference.
                    scale = output_scale([float(r) for r in hdr.hdr_ratios])
                    ev = float(np.log2(scale)) if scale > 0 else 0.0
                self.render_ev_slider.blockSignals(True)
                self.render_ev_slider.setValue(ev)
                self.render_ev_slider.blockSignals(False)

            self.lock_bounds_btn.setChecked(conf.lock_bounds)

            self.auto_metering_btn.setChecked(conf.auto_metering)
            self.auto_base_dmin_btn.setChecked(conf.auto_film_base_dmin)
            self.meter_inset_slider.setValue(conf.meter_inset_percent)
            self.base_inset_slider.setValue(conf.base_inset_px)
            rides = conf.use_luma_average and conf.use_color_average
            self._sync_recognize_hints(conf, rides)
            self.meter_inset_slider.setEnabled(conf.auto_metering)
            self.auto_base_dmin_btn.setEnabled(not rides)
            self.base_inset_slider.setEnabled(conf.auto_film_base_dmin and not rides)

            has_region = conf.analysis_rect is not None
            self.analysis_region_btn.setChecked(self.state.active_tool == ToolMode.ANALYSIS_DRAW)
            self.clear_analysis_region_btn.setVisible(has_region)
            # Both axes on the roll average leave nothing for a hand pick to move.
            for btn, hint, mode, picked in (
                (self.dmin_btn, self.dmin_hint, ToolMode.DMIN_PICK, conf.manual_dmin),
                (self.dmax_btn, self.dmax_hint, ToolMode.DMAX_PICK, conf.manual_dmax),
            ):
                btn.setChecked(self.state.active_tool == mode)
                btn.setEnabled(not rides)
                btn.clear_btn.setVisible(picked is not None)
                hint.setText(_picked_densities(picked))
            if rides:
                self.dmin_hint.setText(tr("Off while this frame prints on the roll average: turn off Luma and Color to pick by hand."))

            # Draw Region stays: the slide meters, Estimate and Remove Stain read it too.
            for w in (
                self.analysis_buffer_slider,
                self.pick_fold.content,
                self.avg_header,
                self.use_luma_avg_btn,
                self.use_color_avg_btn,
                self.clip_fold.content,
                self.auto_metering_btn,
                self.auto_metering_hint,
                self.meter_inset_fold.content,
                self.auto_base_dmin_btn,
                self.auto_base_dmin_hint,
                self.base_inset_fold.content,
                self.lock_bounds_btn,
                self.reanalyze_frame_btn,
            ):
                w.setVisible(not transfer)
            self.use_cast_avg_btn.setVisible(conf.process_mode == ProcessMode.C41)
            # A roll baseline is what the averages read, so without a roll they only turn off;
            # the Roll Analysis hint above says why.
            has_roll = bool(self.controller.state.active_roll_id)
            self.use_luma_avg_btn.setEnabled(has_roll or conf.use_luma_average)
            self.use_color_avg_btn.setEnabled(has_roll or conf.use_color_average)
            self.use_cast_avg_btn.setEnabled((has_roll and self._cast_baseline_ready(conf)) or conf.use_cast_average)
            self._update_baseline_source_hint(conf, transfer)

            idx = self._channel_index()
            suffix = _CH_LABEL[idx]
            self.white_point_slider.label.setText(tr("White Point") + suffix)
            self.black_point_slider.label.setText(tr("Black Point") + suffix)
            if idx == 0:
                self.white_point_slider.setValue(conf.white_point_offset)
                self.black_point_slider.setValue(conf.black_point_offset)
            else:
                ch = _CH_SUFFIX[idx - 1]
                self.white_point_slider.setValue(getattr(conf, f"white_point_trim_{ch}"))
                self.black_point_slider.setValue(getattr(conf, f"black_point_trim_{ch}"))
            for i, ch in enumerate(_CH_SUFFIX, start=1):
                self.ch_btn.set_edited(i, getattr(conf, f"white_point_trim_{ch}") != 0.0 or getattr(conf, f"black_point_trim_{ch}") != 0.0)

            # Locked bounds are frozen, so there is nothing left to nudge. The transfer path's
            # window is never measured, so Lock Bounds does not reach it.
            for w in (self.white_point_slider, self.black_point_slider):
                w.setEnabled(transfer or not conf.lock_bounds)

            locked = conf.lock_bounds
            # Each clip slider is disabled when its axis rides the roll baseline. The analysis buffer
            # matters only when at least one axis still analyzes locally, and a freehand analysis
            # region overrides it entirely.
            self.analysis_buffer_slider.setEnabled(not locked and not has_region and not (conf.use_luma_average and conf.use_color_average))
            self._sync_reanalyze_btn(locked)
            both_picked = conf.manual_dmin is not None and conf.manual_dmax is not None
            self.luma_range_clip_slider.setEnabled(not locked and not conf.use_luma_average and not both_picked)
            self.color_range_clip_slider.setEnabled(not locked and not conf.use_color_average and not both_picked)
        finally:
            self.block_signals(False)

    def block_signals(self, blocked: bool) -> None:
        """
        Helper to block/unblock all sliders and buttons.
        """
        widgets = [
            self.mode_btn,
            self.lock_bounds_btn,
            self.analysis_buffer_slider,
            self.analysis_region_btn,
            self.auto_metering_btn,
            self.auto_base_dmin_btn,
            self.meter_inset_slider,
            self.base_inset_slider,
            self.use_luma_avg_btn,
            self.use_color_avg_btn,
            self.use_cast_avg_btn,
            self.luma_range_clip_slider,
            self.color_range_clip_slider,
            self.positive_source_btn,
            self.slide_bw_btn,
            self.source_encoding_btn,
            self.ch_btn,
            self.white_point_slider,
            self.black_point_slider,
        ]
        for w in widgets:
            w.blockSignals(blocked)
