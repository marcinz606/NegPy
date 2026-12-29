from negpy.kernel.system.i18n import digital_names, tr
import qtawesome as qta
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import QColorDialog

from negpy.features.exposure.shown_units import shown_scale
from negpy.kernel.system.config import DEFAULT_WORKSPACE_CONFIG
from negpy.desktop.view.sidebar.base import BaseSidebar
from negpy.desktop.view.styles.icons import small
from negpy.desktop.view.styles.templates import field_row, section_subheader, wrap_tooltip
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.fold import show_while
from negpy.desktop.view.widgets.sliders import CompactSlider, SliderGroup, slider_rows
from negpy.desktop.view.widgets.step_combo import StepCombo


class FinishSidebar(BaseSidebar):
    """
    Panel for post-crop finishing effects: vignette, border.
    """

    def _init_ui(self) -> None:
        conf = self.state.config.finish
        default = DEFAULT_WORKSPACE_CONFIG.finish

        self.layout.addWidget(section_subheader(tr("VIGNETTE")))

        # Not a Digital name of "Burn": a Dodge & Burn mask keeps that word in both sets.
        burn, other = (tr("Amount"), tr("Burn")) if digital_names() else (tr("Burn"), tr("Amount"))
        self.vignette_burn_slider = CompactSlider(
            burn, -2.0, 2.0, default.vignette_stops, value=conf.vignette_stops, unit=" st", scale=shown_scale("vignette_stops")
        )
        self.vignette_burn_slider.find_words = other

        self.vignette_size_slider = CompactSlider(tr("Size"), 0.0, 1.0, default.vignette_size, value=conf.vignette_size)
        self.vignette_roundness_slider = CompactSlider(tr("Roundness"), 0.0, 1.0, default.vignette_roundness, value=conf.vignette_roundness)
        vignette_rail = SliderGroup(self.vignette_size_slider, self.vignette_roundness_slider)
        self.layout.addLayout(slider_rows(self.vignette_burn_slider, vignette_rail))

        self.layout.addWidget(section_subheader(tr("FILED CARRIER")))
        self.carrier_width_slider = CompactSlider(tr("Width"), 0.0, 5.0, default.carrier_width, value=conf.carrier_width)
        self.carrier_width_slider.setToolTip(
            tr("Filed Carrier: a rough black frame around the picture, as from a filed negative carrier. 0 is off.")
        )
        self.carrier_rough_slider = CompactSlider(tr("Roughness"), 0.0, 1.0, default.carrier_rough, value=conf.carrier_rough)
        self.carrier_rough_slider.setToolTip(tr("How rough the outer edge of the black frame is."))

        self.carrier_flare_slider = CompactSlider(tr("Flare"), 0.0, 1.0, default.carrier_flare, value=conf.carrier_flare)
        self.carrier_flare_slider.setToolTip(tr("A soft gray glow just outside the black frame. 0 is off."))
        self.carrier_corner_slider = CompactSlider(tr("Corners"), 0.0, 1.0, default.carrier_corner, value=conf.carrier_corner)
        self.carrier_corner_slider.setToolTip(tr("How round the corners of the black frame are."))
        carrier_rail = SliderGroup(self.carrier_rough_slider, self.carrier_flare_slider, self.carrier_corner_slider)
        self.layout.addLayout(slider_rows(self.carrier_width_slider, carrier_rail))

        self.layout.addWidget(section_subheader(tr("BORDER")))

        self.border_slider = CompactSlider(tr("Width"), 0.0, 2.5, default.border_size, value=conf.border_size)
        self.bottom_weight_slider = CompactSlider(
            tr("Bottom Weight"), 1.0, 2.0, default.border_bottom_weight, value=conf.border_bottom_weight
        )
        self.bottom_weight_slider.setToolTip(wrap_tooltip(tr("Makes the bottom border wider than the others, as in a picture mat.")))

        self.border_color_btn = StepCombo.of(
            [tr("Paper White"), tr("Custom")],
            tr("Paper White matches the border to the paper color; Custom uses the color you pick."),
        )
        for i, icon in enumerate(("ph.file", "ph.palette")):
            self.border_color_btn.setItemIcon(i, qta.icon(small(icon), color=THEME.text_primary, color_disabled=THEME.text_muted))
        self.border_color_btn.setCurrentIndex(0 if conf.border_match_paper else 1)
        self.color_btn = self._icon_action("ph.square-fill", tr("Pick the custom border color…"))
        self._update_color_btn(conf.border_color)
        border_rail = SliderGroup(self.bottom_weight_slider, field_row(tr("Color"), self.border_color_btn, self.color_btn))
        self.layout.addLayout(slider_rows(self.border_slider, border_rail))
        # Each effect is off at 0, and its shape controls with it.
        self._sync_rails = (
            show_while(self.vignette_burn_slider, vignette_rail),
            show_while(self.carrier_width_slider, carrier_rail),
            show_while(self.border_slider, border_rail),
        )

        self.layout.addStretch()

    def _update_color_btn(self, hex_color: str) -> None:
        self.color_btn.setIcon(qta.icon("ph.square-fill", color=hex_color))

    def _connect_signals(self) -> None:
        self.vignette_burn_slider.valueChanged.connect(
            lambda v: self.update_config_section("finish", persist=False, readback_metrics=False, vignette_stops=v)
        )
        self.vignette_burn_slider.valueCommitted.connect(
            lambda v: self.update_config_section("finish", persist=True, readback_metrics=True, vignette_stops=v)
        )

        self.vignette_roundness_slider.valueChanged.connect(
            lambda v: self.update_config_section("finish", persist=False, readback_metrics=False, vignette_roundness=v)
        )
        self.vignette_roundness_slider.valueCommitted.connect(
            lambda v: self.update_config_section("finish", persist=True, readback_metrics=True, vignette_roundness=v)
        )

        self.vignette_size_slider.valueChanged.connect(
            lambda v: self.update_config_section("finish", persist=False, readback_metrics=False, vignette_size=v)
        )
        self.vignette_size_slider.valueCommitted.connect(
            lambda v: self.update_config_section("finish", persist=True, readback_metrics=True, vignette_size=v)
        )

        self.border_slider.valueChanged.connect(
            lambda v: self.update_config_section("finish", persist=False, readback_metrics=False, border_size=v)
        )
        self.border_slider.valueCommitted.connect(
            lambda v: self.update_config_section("finish", persist=True, readback_metrics=True, border_size=v)
        )

        self.carrier_width_slider.valueChanged.connect(
            lambda v: self.update_config_section("finish", persist=False, readback_metrics=False, carrier_width=v)
        )
        self.carrier_width_slider.valueCommitted.connect(
            lambda v: self.update_config_section("finish", persist=True, readback_metrics=True, carrier_width=v)
        )
        self.carrier_rough_slider.valueChanged.connect(
            lambda v: self.update_config_section("finish", persist=False, readback_metrics=False, carrier_rough=v)
        )
        self.carrier_rough_slider.valueCommitted.connect(
            lambda v: self.update_config_section("finish", persist=True, readback_metrics=True, carrier_rough=v)
        )
        self.carrier_flare_slider.valueChanged.connect(
            lambda v: self.update_config_section("finish", persist=False, readback_metrics=False, carrier_flare=v)
        )
        self.carrier_flare_slider.valueCommitted.connect(
            lambda v: self.update_config_section("finish", persist=True, readback_metrics=True, carrier_flare=v)
        )
        self.carrier_corner_slider.valueChanged.connect(
            lambda v: self.update_config_section("finish", persist=False, readback_metrics=False, carrier_corner=v)
        )
        self.carrier_corner_slider.valueCommitted.connect(
            lambda v: self.update_config_section("finish", persist=True, readback_metrics=True, carrier_corner=v)
        )

        self.bottom_weight_slider.valueChanged.connect(
            lambda v: self.update_config_section("finish", persist=False, readback_metrics=False, border_bottom_weight=v)
        )
        self.bottom_weight_slider.valueCommitted.connect(
            lambda v: self.update_config_section("finish", persist=True, readback_metrics=True, border_bottom_weight=v)
        )

        self.border_color_btn.currentIndexChanged.connect(
            lambda i: self.update_config_section("finish", persist=True, border_match_paper=i == 0)
        )

        self.color_btn.clicked.connect(self._on_color_clicked)

    def _on_color_clicked(self) -> None:
        color = QColorDialog.getColor(QColor(self.state.config.finish.border_color))
        if color.isValid():
            hex_color = color.name()
            self._update_color_btn(hex_color)
            self.update_config_section("finish", persist=True, render=True, border_color=hex_color)

    def sync_ui(self) -> None:
        conf = self.state.config.finish
        self.block_signals(True)
        try:
            self.vignette_burn_slider.setValue(conf.vignette_stops)
            self.vignette_size_slider.setValue(conf.vignette_size)
            self.vignette_roundness_slider.setValue(conf.vignette_roundness)
            self.carrier_width_slider.setValue(conf.carrier_width)
            self.carrier_rough_slider.setValue(conf.carrier_rough)
            self.carrier_flare_slider.setValue(conf.carrier_flare)
            self.carrier_corner_slider.setValue(conf.carrier_corner)
            self.border_slider.setValue(conf.border_size)
            self.bottom_weight_slider.setValue(conf.border_bottom_weight)
            self.border_color_btn.setCurrentIndex(0 if conf.border_match_paper else 1)
            self._update_color_btn(conf.border_color)
            self.color_btn.setEnabled(not conf.border_match_paper)
            for refresh in self._sync_rails:
                refresh()
        finally:
            self.block_signals(False)

    def block_signals(self, blocked: bool) -> None:
        widgets = [
            self.vignette_burn_slider,
            self.vignette_size_slider,
            self.vignette_roundness_slider,
            self.carrier_width_slider,
            self.carrier_rough_slider,
            self.carrier_flare_slider,
            self.carrier_corner_slider,
            self.border_slider,
            self.bottom_weight_slider,
            self.border_color_btn,
        ]
        for w in widgets:
            w.blockSignals(blocked)
