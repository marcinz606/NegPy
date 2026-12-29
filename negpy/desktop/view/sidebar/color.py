from negpy.kernel.system.i18n import tr
from PyQt6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

from negpy.kernel.system.config import DEFAULT_WORKSPACE_CONFIG
from negpy.desktop.session import ToolMode
from negpy.desktop.view.shortcut_registry import tooltip_with_shortcut
from negpy.desktop.view.sidebar.base import BaseSidebar, SliderPage
from negpy.desktop.view.styles.templates import (
    ICON_BUTTON_WIDTH,
    RING_AROUND_SWEEP,
    field_row,
    gradient_icon,
    hint_label,
)
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.collapsible import hidden_by_gating
from negpy.desktop.view.widgets.segmented_choice import SegmentedChoice
from negpy.desktop.view.widgets.sliders import (
    CYAN_TINT,
    MAGENTA_TINT,
    YELLOW_TINT,
    CompactSlider,
    KelvinSlider,
    SliderGroup,
    slider_rows,
)
from negpy.desktop.view.widgets.step_combo import StepCombo
from negpy.features.exposure.auto_wb import takes_auto_wb
from negpy.features.exposure.logic import kelvin_to_wb, wb_to_kelvin
from negpy.features.exposure.models import BwFilter
from negpy.features.process.models import ProcessMode, cast_removal_for_mode
from negpy.features.proof.logic import ProofKind
from negpy.features.process.path import RenderPath, is_mono, render_path
from negpy.features.transparency.logic import slide_kelvin_to_wb, slide_wb_to_kelvin
from negpy.services.assets.white_model import white_model_ready


class ColorSidebar(BaseSidebar):
    """White balance: ML AWB, region CMY, Temperature and Pick WB, and Cast Removal over the whole
    frame. A B&W print from a color negative shows only the contrast Filter."""

    def _init_ui(self) -> None:
        conf = self.state.config.exposure
        default = DEFAULT_WORKSPACE_CONFIG.exposure

        # Flat, in the order the arrows darken a blue sky: None, then yellow to red, then the greens.
        self.filter_combo = StepCombo.of(
            [
                tr("None"),
                tr("Yellow #8"),
                tr("Deep Yellow #15"),
                tr("Orange #21"),
                tr("Red #25"),
                tr("Yellow-Green #11"),
                tr("Green #58"),
            ],
            tr("Filter: a colored filter, as on the camera lens. It darkens the colors opposite to its own."),
            list(BwFilter),
        )
        self.filter_block = QWidget()
        self.filter_block.setObjectName("collapsible_content_body")
        filter_col = QVBoxLayout(self.filter_block)
        filter_col.setContentsMargins(0, 0, 0, 0)
        filter_col.addLayout(field_row(tr("Filter"), self.filter_combo))
        self.layout.addWidget(self.filter_block)

        self.color_block = QWidget()
        self.color_block.setObjectName("collapsible_content_body")
        color_col = QVBoxLayout(self.color_block)
        color_col.setContentsMargins(0, 0, 0, 0)
        color_col.setSpacing(THEME.space_lg)

        process = self.state.config.process
        strength = DEFAULT_WORKSPACE_CONFIG.process.auto_wb_strength
        self.auto_wb_btn = self._labeled_toggle("ph.magic-wand", tr("ML AWB"), process.auto_wb, "")
        self.auto_wb_strength_slider = CompactSlider(tr("Strength"), 0.0, 1.0, strength, value=process.auto_wb_strength)
        self.auto_wb_hint = hint_label(tr("The model is not on this computer. Turn this off and on to download it."), "warning")
        self.auto_wb_rail = SliderGroup(self.auto_wb_strength_slider, self.auto_wb_hint)
        color_col.addWidget(self.auto_wb_btn)
        color_col.addWidget(self.auto_wb_rail)

        self.region_btn = SegmentedChoice(
            (("ph.globe", tr("Global")), ("ph.moon", tr("Shadows")), ("ph.sun", tr("Highlights"))),
            tr("Apply the color controls to the whole picture, or mostly to its dark or bright parts."),
        )
        self.pick_wb_btn = self._tool_toggle(
            "ph.eyedropper",
            "",
            tooltip_with_shortcut(
                tr("Click something in the picture that should be gray, and the color is corrected to make it gray."),
                "pick_wb",
            ),
        )
        self.ring_btn = self._tool_toggle(
            "ph.circles-four",
            "",
            tooltip_with_shortcut(
                tr("Ring-around: compare the picture with a little more of each color, and click the better one."),
                "toggle_ring_around",
            ),
        )
        self.ring_btn.setIcon(gradient_icon("ph.circles-four", RING_AROUND_SWEEP))
        self.pick_wb_btn.setFixedWidth(ICON_BUTTON_WIDTH)
        self.ring_btn.setFixedWidth(ICON_BUTTON_WIDTH)

        region_row = QHBoxLayout()
        region_row.addWidget(self.region_btn, 1)
        region_row.addWidget(self.pick_wb_btn)
        region_row.addWidget(self.ring_btn)
        color_col.addLayout(region_row)

        # Temperature lever over the selected region's pair: M/Y on a print, C/Y on a slide.
        self.temp_slider = KelvinSlider(tr("Temperature"))
        self.temp_slider.setValue(self._kelvin_of(conf, 0))
        self._temp_anchor = None

        self.cyan_slider = CompactSlider(tr("Cyan"), -1.0, 1.0, default.wb_cyan, value=conf.wb_cyan, has_neutral=True, tint=CYAN_TINT)
        self.magenta_slider = CompactSlider(
            tr("Magenta"), -1.0, 1.0, default.wb_magenta, value=conf.wb_magenta, has_neutral=True, tint=MAGENTA_TINT
        )
        self.yellow_slider = CompactSlider(
            tr("Yellow"), -1.0, 1.0, default.wb_yellow, value=conf.wb_yellow, has_neutral=True, tint=YELLOW_TINT
        )

        # Balances each dye layer against the frame's own grays; no region scopes it.
        self.cast_removal_slider = CompactSlider(
            tr("Cast Removal"),
            0.0,
            1.0,
            cast_removal_for_mode(self.state.config.process.process_mode, default.cast_removal_strength),
            value=conf.cast_removal_strength,
        )
        self.cast_removal_slider.setToolTip(
            tr("Cast Removal: removes a color cast that differs between the dark and bright parts of the picture. 0 is off.")
        )
        color_col.addLayout(
            slider_rows(self.temp_slider, self.cyan_slider, self.magenta_slider, self.yellow_slider, self.cast_removal_slider)
        )
        self.layout.addWidget(self.color_block)

        self.layout.addStretch()

    _REGION_FIELDS = (
        ("wb_cyan", "wb_magenta", "wb_yellow"),
        ("shadow_cyan", "shadow_magenta", "shadow_yellow"),
        ("highlight_cyan", "highlight_magenta", "highlight_yellow"),
    )

    def _on_region_changed(self, index: int) -> None:
        self.state.filtration_region = index
        self.sync_ui()

    def _region_index(self) -> int:
        return self.region_btn.currentIndex()

    def _is_slide(self) -> bool:
        return render_path(self.state.config.process) is not RenderPath.PRINT

    def _kelvin_of(self, conf, index: int) -> float:
        """Temperature of region `index`: a slide reads Cyan and Yellow, a print Magenta and Yellow."""
        c_f, m_f, y_f = self._REGION_FIELDS[index]
        if self._is_slide():
            return slide_wb_to_kelvin(getattr(conf, c_f), getattr(conf, y_f))
        return wb_to_kelvin(getattr(conf, m_f), getattr(conf, y_f))

    def slider_pages(self) -> tuple[SliderPage, ...]:
        if hidden_by_gating(self.region_btn):
            return ()
        conf = self.state.config.exposure
        pages = []
        for i, fields in enumerate(self._REGION_FIELDS):
            kelvin = self._kelvin_of(conf, i)
            pages.append(SliderPage(self.region_btn, i, self.temp_slider.label.text(), self.temp_slider, kelvin))
            for slider, field in zip((self.cyan_slider, self.magenta_slider, self.yellow_slider), fields):
                pages.append(SliderPage(self.region_btn, i, slider.label.text(), slider, getattr(conf, field)))
        return tuple(pages)

    def _connect_signals(self) -> None:
        self.region_btn.currentChanged.connect(self._on_region_changed)
        self.filter_combo.currentIndexChanged.connect(
            lambda _i: self.update_config_section("exposure", persist=True, bw_filter=self.filter_combo.currentData())
        )

        self.auto_wb_btn.toggled.connect(self.controller.set_auto_wb)
        self.auto_wb_strength_slider.valueChanged.connect(lambda v: self.controller.set_auto_wb_strength(v, persist=False))
        self.auto_wb_strength_slider.valueCommitted.connect(lambda v: self.controller.set_auto_wb_strength(v))

        self.temp_slider.dragStarted.connect(self._on_temp_drag_started)
        self.temp_slider.dragEnded.connect(self._on_temp_drag_ended)
        self.temp_slider.valueChanged.connect(self._on_temp_changed)
        self.temp_slider.valueCommitted.connect(lambda v: self._on_temp_changed(v, persist=True))

        self.cyan_slider.valueChanged.connect(self._on_cyan_changed)
        self.magenta_slider.valueChanged.connect(self._on_magenta_changed)
        self.yellow_slider.valueChanged.connect(self._on_yellow_changed)
        self.cyan_slider.valueCommitted.connect(lambda v: self._on_cyan_changed(v, persist=True))
        self.cast_removal_slider.valueChanged.connect(
            lambda v: self.update_config_section("exposure", persist=False, readback_metrics=False, cast_removal_strength=v)
        )
        self.cast_removal_slider.valueCommitted.connect(
            lambda v: self.update_config_section("exposure", persist=True, readback_metrics=True, cast_removal_strength=v)
        )
        self.magenta_slider.valueCommitted.connect(lambda v: self._on_magenta_changed(v, persist=True))
        self.yellow_slider.valueCommitted.connect(lambda v: self._on_yellow_changed(v, persist=True))

        self.pick_wb_btn.toggled.connect(self._on_pick_wb_toggled)
        self.ring_btn.clicked.connect(lambda checked: self.controller.toggle_ring_around(force=checked))
        # Session state, not config, so the button follows the controller rather than sync_ui.
        self.controller.proof_changed.connect(self._sync_ring_btn)

    def _sync_ring_btn(self) -> None:
        proof = self.state.proof
        self.ring_btn.setChecked(proof is not None and proof.kind is ProofKind.COLOR)
        # A proof prints the print, so Flat Scan has nothing for it to show.
        self.ring_btn.setEnabled(not self.state.flat_peek)

    def _on_temp_drag_started(self) -> None:
        # Anchor the pair for the whole drag: re-projecting an already-clipped pair on every tick
        # would corrupt the tint component.
        self._temp_anchor = self._temp_pair(self.state.config.exposure)

    def _on_temp_drag_ended(self) -> None:
        self._temp_anchor = None

    def _temp_pair(self, conf) -> tuple:
        """The pair Temperature moves: (cyan, yellow) on a slide, (magenta, yellow) on a print."""
        c_f, m_f, y_f = self._REGION_FIELDS[self._region_index()]
        return (getattr(conf, c_f if self._is_slide() else m_f), getattr(conf, y_f))

    def _on_temp_changed(self, kelvin: float, persist: bool = False) -> None:
        a0, y0 = self._temp_anchor or self._temp_pair(self.state.config.exposure)
        c_f, m_f, y_f = self._REGION_FIELDS[self._region_index()]
        if self._is_slide():
            a2, y2 = slide_kelvin_to_wb(kelvin, a0, y0)
            fields = {c_f: a2, y_f: y2}
        else:
            a2, y2 = kelvin_to_wb(kelvin, a0, y0)
            fields = {m_f: a2, y_f: y2}
        self.update_config_section("exposure", render=True, persist=persist, readback_metrics=persist, **fields)

    def _on_cyan_changed(self, v: float, persist: bool = False) -> None:
        field = ("wb_cyan", "shadow_cyan", "highlight_cyan")[self._region_index()]
        self.update_config_section("exposure", render=True, persist=persist, readback_metrics=persist, **{field: v})

    def _on_magenta_changed(self, v: float, persist: bool = False) -> None:
        field = ("wb_magenta", "shadow_magenta", "highlight_magenta")[self._region_index()]
        self.update_config_section("exposure", render=True, persist=persist, readback_metrics=persist, **{field: v})

    def _on_yellow_changed(self, v: float, persist: bool = False) -> None:
        field = ("wb_yellow", "shadow_yellow", "highlight_yellow")[self._region_index()]
        self.update_config_section("exposure", render=True, persist=persist, readback_metrics=persist, **{field: v})

    def _on_pick_wb_toggled(self, checked: bool) -> None:
        self.controller.set_active_tool(ToolMode.WB_PICK if checked else ToolMode.NONE)

    def _sync_auto_wb(self) -> None:
        process = self.state.config.process
        self.auto_wb_btn.setChecked(process.auto_wb)
        self.auto_wb_strength_slider.setValue(process.auto_wb_strength)
        negative = process.process_mode == ProcessMode.C41
        self.auto_wb_btn.setVisible(negative)
        self.auto_wb_rail.setVisible(negative and process.auto_wb)
        for w in (self.auto_wb_btn, self.auto_wb_strength_slider):
            w.setEnabled(takes_auto_wb(process))
        self.auto_wb_hint.setVisible(not white_model_ready())

    def sync_ui(self) -> None:
        conf = self.state.config.exposure
        self.block_signals(True)
        try:
            self._sync_auto_wb()
            idx = self._region_index()
            self.state.wb_pick_region = idx
            channels = self._REGION_FIELDS[idx]
            self.cyan_slider.setValue(getattr(conf, channels[0]))
            self.magenta_slider.setValue(getattr(conf, channels[1]))
            self.yellow_slider.setValue(getattr(conf, channels[2]))
            self.temp_slider.setValue(self._kelvin_of(conf, idx))
            mode = self.state.config.process.process_mode
            self.cast_removal_slider.set_default(cast_removal_for_mode(mode, DEFAULT_WORKSPACE_CONFIG.exposure.cast_removal_strength))
            self.cast_removal_slider.setValue(conf.cast_removal_strength)
            self.filter_combo.setCurrentIndex(self.filter_combo.findData(conf.bw_filter))
            bw = is_mono(self.state.config.process)
            self.filter_block.setVisible(bw)
            self.color_block.setVisible(not bw)

            for i, fields in enumerate(self._REGION_FIELDS):
                self.region_btn.set_edited(i, sum(getattr(conf, f) != 0.0 for f in fields))

            self.pick_wb_btn.setChecked(self.state.active_tool == ToolMode.WB_PICK)

            region_live = not self.flat_blocked("exposure", *channels)
            for w in (self.temp_slider, self.cyan_slider, self.magenta_slider, self.yellow_slider, self.pick_wb_btn):
                w.setEnabled(region_live)
            # A Shadows or Highlights pick writes fields the flat master ignores, so it would edit the print unseen.
            if not region_live and self.state.active_tool == ToolMode.WB_PICK:
                self.controller.set_active_tool(ToolMode.NONE)
            self.cast_removal_slider.setEnabled(not self.flat_blocked("exposure", "cast_removal_strength"))
            self._sync_ring_btn()
        finally:
            self.block_signals(False)

    def block_signals(self, blocked: bool) -> None:
        for w in (
            self.filter_combo,
            self.auto_wb_btn,
            self.auto_wb_strength_slider,
            self.region_btn,
            self.temp_slider,
            self.cyan_slider,
            self.magenta_slider,
            self.yellow_slider,
            self.cast_removal_slider,
            self.pick_wb_btn,
            self.ring_btn,
        ):
            w.blockSignals(blocked)
