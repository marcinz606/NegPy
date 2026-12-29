from negpy.kernel.system.i18n import tr
from negpy.kernel.system.config import DEFAULT_WORKSPACE_CONFIG
from negpy.desktop.view.sidebar.base import BaseSidebar
from negpy.desktop.view.styles.templates import hint_label, section_subheader
from negpy.desktop.view.widgets.fold import show_while
from negpy.desktop.view.widgets.sliders import CompactSlider, HueSlider, SliderGroup, slider_rows
from negpy.features.altprocess.models import AltProcess
from negpy.features.process.path import is_mono


class ToningSidebar(BaseSidebar):
    """
    Panel for chemical and split toning simulation.
    """

    def _init_ui(self) -> None:
        conf = self.state.config.toning
        default = DEFAULT_WORKSPACE_CONFIG.toning

        self.chemical_header = section_subheader(tr("CHEMICAL TONING"))
        self.chemical_header.setToolTip(tr("Toners act in the order shown, and a later toner does not change what an earlier one toned."))
        self.layout.addWidget(self.chemical_header)
        # Disabled sliders get no hover, so the reason an alternative process grays them hangs here.
        self.alt_process_hint = hint_label("")
        self.alt_process_hint.setVisible(False)
        self.layout.addWidget(self.alt_process_hint)

        self.selenium_slider = CompactSlider(tr("Selenium"), 0.0, 2.0, default.selenium_strength, value=conf.selenium_strength)
        self.sepia_slider = CompactSlider(tr("Sepia"), 0.0, 2.0, default.sepia_strength, value=conf.sepia_strength)
        self.gold_slider = CompactSlider(tr("Gold"), 0.0, 2.0, default.gold_strength, value=conf.gold_strength)
        self.gold_slider.setToolTip(tr("Gold toner, B&W negatives only: blue-black tones, or orange-red highlights over sepia."))
        self.blue_slider = CompactSlider(tr("Iron Blue"), 0.0, 2.0, default.blue_strength, value=conf.blue_strength)
        self.blue_slider.setToolTip(tr("Iron blue toner, B&W negatives only: blue shadows and navy blacks."))
        self.copper_slider = CompactSlider(tr("Copper"), 0.0, 2.0, default.copper_strength, value=conf.copper_strength)
        self.copper_slider.setToolTip(tr("Copper toner, B&W negatives only: pink to brick-red tones, with weaker blacks."))
        self.vanadium_slider = CompactSlider(tr("Vanadium"), 0.0, 2.0, default.vanadium_strength, value=conf.vanadium_strength)
        self.vanadium_slider.setToolTip(tr("Vanadium toner, B&W negatives only: green midtones and highlights while blacks stay black."))
        self.layout.addLayout(
            slider_rows(
                self.selenium_slider,
                self.sepia_slider,
                self.gold_slider,
                self.blue_slider,
                self.copper_slider,
                self.vanadium_slider,
            )
        )

        self.split_header = section_subheader(tr("SPLIT TONING"))
        self.layout.addWidget(self.split_header)

        self.shadow_hue_slider = HueSlider("Shadow Hue", default.shadow_tint_hue, value=conf.shadow_tint_hue)
        self.shadow_str_slider = CompactSlider(
            tr("Shadow Strength"), 0.0, 1.0, default.shadow_tint_strength, value=conf.shadow_tint_strength
        )
        shadow_hue_rail = SliderGroup(self.shadow_hue_slider)

        self.highlight_hue_slider = HueSlider("Highlight Hue", default.highlight_tint_hue, value=conf.highlight_tint_hue)
        self.highlight_str_slider = CompactSlider(
            tr("Highlight Strength"), 0.0, 1.0, default.highlight_tint_strength, value=conf.highlight_tint_strength
        )
        highlight_hue_rail = SliderGroup(self.highlight_hue_slider)
        self.layout.addLayout(slider_rows(self.shadow_str_slider, shadow_hue_rail, self.highlight_str_slider, highlight_hue_rail))
        # A hue tints nothing at strength 0.
        self._sync_hue_rails = (
            show_while(self.shadow_str_slider, shadow_hue_rail),
            show_while(self.highlight_str_slider, highlight_hue_rail),
        )

        self.layout.addStretch()

    def _connect_signals(self) -> None:
        self.selenium_slider.valueChanged.connect(
            lambda v: self.update_config_section("toning", persist=False, readback_metrics=False, selenium_strength=v)
        )
        self.selenium_slider.valueCommitted.connect(
            lambda v: self.update_config_section("toning", persist=True, readback_metrics=True, selenium_strength=v)
        )
        self.sepia_slider.valueChanged.connect(
            lambda v: self.update_config_section("toning", persist=False, readback_metrics=False, sepia_strength=v)
        )
        self.sepia_slider.valueCommitted.connect(
            lambda v: self.update_config_section("toning", persist=True, readback_metrics=True, sepia_strength=v)
        )
        self.gold_slider.valueChanged.connect(
            lambda v: self.update_config_section("toning", persist=False, readback_metrics=False, gold_strength=v)
        )
        self.gold_slider.valueCommitted.connect(
            lambda v: self.update_config_section("toning", persist=True, readback_metrics=True, gold_strength=v)
        )
        self.blue_slider.valueChanged.connect(
            lambda v: self.update_config_section("toning", persist=False, readback_metrics=False, blue_strength=v)
        )
        self.blue_slider.valueCommitted.connect(
            lambda v: self.update_config_section("toning", persist=True, readback_metrics=True, blue_strength=v)
        )
        self.copper_slider.valueChanged.connect(
            lambda v: self.update_config_section("toning", persist=False, readback_metrics=False, copper_strength=v)
        )
        self.copper_slider.valueCommitted.connect(
            lambda v: self.update_config_section("toning", persist=True, readback_metrics=True, copper_strength=v)
        )
        self.vanadium_slider.valueChanged.connect(
            lambda v: self.update_config_section("toning", persist=False, readback_metrics=False, vanadium_strength=v)
        )
        self.vanadium_slider.valueCommitted.connect(
            lambda v: self.update_config_section("toning", persist=True, readback_metrics=True, vanadium_strength=v)
        )
        self.shadow_hue_slider.valueChanged.connect(
            lambda v: self.update_config_section("toning", persist=False, readback_metrics=False, shadow_tint_hue=v)
        )
        self.shadow_hue_slider.valueCommitted.connect(
            lambda v: self.update_config_section("toning", persist=True, readback_metrics=True, shadow_tint_hue=v)
        )
        self.shadow_str_slider.valueChanged.connect(
            lambda v: self.update_config_section("toning", persist=False, readback_metrics=False, shadow_tint_strength=v)
        )
        self.shadow_str_slider.valueCommitted.connect(
            lambda v: self.update_config_section("toning", persist=True, readback_metrics=True, shadow_tint_strength=v)
        )
        self.highlight_hue_slider.valueChanged.connect(
            lambda v: self.update_config_section("toning", persist=False, readback_metrics=False, highlight_tint_hue=v)
        )
        self.highlight_hue_slider.valueCommitted.connect(
            lambda v: self.update_config_section("toning", persist=True, readback_metrics=True, highlight_tint_hue=v)
        )
        self.highlight_str_slider.valueChanged.connect(
            lambda v: self.update_config_section("toning", persist=False, readback_metrics=False, highlight_tint_strength=v)
        )
        self.highlight_str_slider.valueCommitted.connect(
            lambda v: self.update_config_section("toning", persist=True, readback_metrics=True, highlight_tint_strength=v)
        )

    def sync_ui(self) -> None:
        conf = self.state.config.toning
        is_bw = is_mono(self.state.config.process)

        self.block_signals(True)
        try:
            self.selenium_slider.setValue(conf.selenium_strength)
            self.sepia_slider.setValue(conf.sepia_strength)
            self.gold_slider.setValue(conf.gold_strength)
            self.blue_slider.setValue(conf.blue_strength)
            self.copper_slider.setValue(conf.copper_strength)
            self.vanadium_slider.setValue(conf.vanadium_strength)
            self.shadow_hue_slider.setValue(conf.shadow_tint_hue)
            self.shadow_str_slider.setValue(conf.shadow_tint_strength)
            self.highlight_hue_slider.setValue(conf.highlight_tint_hue)
            self.highlight_str_slider.setValue(conf.highlight_tint_strength)
            for refresh in self._sync_hue_rails:
                refresh()

            self.chemical_header.setVisible(is_bw)
            self.split_header.setVisible(is_bw)
            self.selenium_slider.setVisible(is_bw)
            self.sepia_slider.setVisible(is_bw)
            self.gold_slider.setVisible(is_bw)
            self.blue_slider.setVisible(is_bw)
            self.copper_slider.setVisible(is_bw)
            self.vanadium_slider.setVisible(is_bw)

            # Only selenium and gold act on a lith print, and a cyanotype holds no silver. Disabled,
            # not hidden, so the values come back; apply_shortcut_tooltips owns some tooltips.
            alt = self.state.config.altproc.alt_process if is_bw else AltProcess.NONE
            cyano_on = alt == AltProcess.CYANOTYPE
            for w in (self.sepia_slider, self.blue_slider, self.copper_slider, self.vanadium_slider):
                w.setEnabled(alt in (AltProcess.NONE, AltProcess.SABATTIER))
            for w in (self.selenium_slider, self.gold_slider):
                w.setEnabled(not cyano_on)
            hint = {
                AltProcess.LITH: tr("Lith: only Selenium and Gold change the print."),
                AltProcess.CYANOTYPE: tr("Cyanotype: no silver for a toner to act on. Use Bleach and Tannin."),
            }.get(alt, "")
            self.alt_process_hint.setText(hint)
            self.alt_process_hint.setVisible(bool(hint))
        finally:
            self.block_signals(False)

    def block_signals(self, blocked: bool) -> None:
        widgets = [
            self.selenium_slider,
            self.sepia_slider,
            self.gold_slider,
            self.blue_slider,
            self.copper_slider,
            self.vanadium_slider,
            self.shadow_hue_slider,
            self.shadow_str_slider,
            self.highlight_hue_slider,
            self.highlight_str_slider,
        ]
        for w in widgets:
            w.blockSignals(blocked)
