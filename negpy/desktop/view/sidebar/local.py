from negpy.kernel.system.i18n import tr
from PyQt6.QtCore import Qt, QSize, pyqtSignal
from PyQt6.QtWidgets import QPushButton, QHBoxLayout, QListWidget, QListWidgetItem, QVBoxLayout, QWidget
import qtawesome as qta
from negpy.desktop.view.widgets.fold import group_fold
from negpy.desktop.view.widgets.segmented_choice import SegmentedChoice
from negpy.desktop.view.widgets.sliders import CYAN_TINT, MAGENTA_TINT, YELLOW_TINT, CompactSlider, SliderGroup, slider_rows
from negpy.desktop.view.sidebar.base import BaseSidebar
from negpy.desktop.session import ToolMode
from negpy.desktop.view.styles.icons import small
from negpy.desktop.view.styles.color_vision import palette_for
from negpy.desktop.view.styles.templates import header_button, hint_label, section_subheader, wrap_tooltip
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.elided_label import ElidedLabel
from negpy.features.exposure.bw_filter import printed_local
from negpy.features.exposure.shown_units import shown_scale
from negpy.features.local.logic import limited_indices
from negpy.features.local.models import MAX_KEYED_MASKS, MaskKey, MaskShape
from negpy.features.process.models import ProcessMode
from negpy.features.process.path import RenderPath, render_path
from negpy.services.view.printing_notes import after_kind, contrast_label, filtration_label, flash_label, tone_limit_label


_MASK_ROW_H = 30
_TONE_TIPS = {
    MaskKey.OFF: tr("The mask acts on every tone inside its shape."),
    MaskKey.HIGHLIGHTS: (tr("The mask acts only on tones lighter than Tone Zone, so a sky burn stops at the skyline.")),
    MaskKey.SHADOWS: (tr("The mask acts only on tones darker than Tone Zone, so the ground lightens and the sky stays as it is.")),
}
_TONE_FULL_TIP = tr("{count} masks already carry a tone limit, so set one of them to All to limit this one.", count=MAX_KEYED_MASKS)

_SHAPE_ICONS = {
    MaskShape.POLYGON: "np.polygon",
    MaskShape.OVAL: "np.oval",
    MaskShape.GRADIENT: "ph.equals",
}


class _MaskRow(QWidget):
    """One mask list row; clicking its background (not the buttons) selects the mask."""

    clicked = pyqtSignal()

    def mousePressEvent(self, event) -> None:
        self.clicked.emit()
        super().mousePressEvent(event)


class LocalSidebar(BaseSidebar):
    """
    Polygon-mask dodge/burn local adjustments. Draw a polygon, then tune its
    print exposure, its grade and its feather independently of other masks.
    """

    def _init_ui(self) -> None:
        self.draw_btn = self._tool_toggle(
            "np.polygon",
            tr("Draw"),
            tr("Draw Mask: click to place points, then double-click or press Enter to close the shape."),
        )
        self.oval_btn = self._tool_toggle(
            "np.oval",
            tr("Oval"),
            tr("Oval: drag out an oval, then use its handles to move, stretch and turn it."),
        )
        self.gradient_btn = self._tool_toggle(
            "ph.equals",
            tr("Card"),
            tr("Card Edge: a burn that fades out, dragged from the full-strength edge to where it ends."),
        )
        self.masks_header = section_subheader(tr("MASKS · 0"))
        self.layout.addWidget(self.masks_header)
        tool_row = QHBoxLayout()
        for btn in (self.draw_btn, self.oval_btn, self.gradient_btn):
            tool_row.addWidget(btn, 1)
        self.layout.addLayout(tool_row)
        self.slide_hint = hint_label(tr("Not applied to slides."))
        self.slide_hint.setToolTip(wrap_tooltip(tr("A slide does not use dodge and burn, but the frame keeps its masks.")))
        self.slide_hint.setVisible(False)
        self.layout.addWidget(self.slide_hint)

        self.mask_list = QListWidget()
        self.mask_list.setToolTip(tr("Click a mask to select it, or use its icons to turn it on or off, show its outline or delete it."))
        self.mask_list.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.mask_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # The row is a custom widget, so drop the app-wide item padding, margin and border that
        # would otherwise squeeze and clip it.
        self.mask_list.setStyleSheet(
            f"QListView::item {{ border: none; margin: 0px; padding: 0px; }}QListView::item:selected {{ background-color: {THEME.bg_checked}; }}"
        )
        self.layout.addWidget(self.mask_list)

        # Exposure-signed like the frame's Print Density and the Finishing edge burn: positive is
        # more light on the paper, so darker.
        self.burn_slider = CompactSlider(tr("Burn"), -2.0, 2.0, 0.0, step=0.05, precision=100, has_neutral=True, unit=" st")
        self.burn_slider.setToolTip(tr("Darkens (positive) or lightens (negative) the area in the mask, in stops."))

        self.feather_slider = CompactSlider(tr("Feather"), 0.0, 0.15, 0.04, step=0.005, precision=1000)
        self.feather_slider.setToolTip(tr("Edge softness for the selected mask"))

        # Inverted like every other grade slider (Tone's ISO-R Grade, split grade, layer trims):
        # dragging right is harder paper, even though R falls.
        self.grade_slider = CompactSlider(
            tr("Grade"),
            -40.0,
            40.0,
            0.0,
            step=5.0,
            precision=1,
            has_neutral=True,
            unit=" R",
            inverted=True,
            scale=shown_scale("mask_grade"),
        )
        self.grade_slider.setToolTip(tr("Contrast inside the mask, where a negative value gives more contrast."))

        self.flash_slider = CompactSlider(tr("Flash"), 0.0, 1.0, 0.0, scale=shown_scale("mask_flash"))
        self.flash_slider.setToolTip(tr("Brings back detail in bright areas inside the mask, like Preflash."))

        self.cyan_slider = CompactSlider(tr("Cyan"), -1.0, 1.0, 0.0, has_neutral=True, tint=CYAN_TINT)
        self.cyan_slider.setToolTip(tr("Shifts the color inside the mask between cyan and red, on top of the Filtration card."))
        self.magenta_slider = CompactSlider(tr("Magenta"), -1.0, 1.0, 0.0, has_neutral=True, tint=MAGENTA_TINT)
        self.magenta_slider.setToolTip(tr("Shifts the color inside the mask between magenta and green, on top of the Filtration card."))
        self.yellow_slider = CompactSlider(tr("Yellow"), -1.0, 1.0, 0.0, has_neutral=True, tint=YELLOW_TINT)
        self.yellow_slider.setToolTip(tr("Shifts the color inside the mask between yellow and blue, on top of the Filtration card."))

        self._tone_keys = (MaskKey.OFF, MaskKey.HIGHLIGHTS, MaskKey.SHADOWS)
        self.tone_btn = SegmentedChoice(
            (("ph.circle-half", tr("All")), ("ph.sun", tr("Highlights")), ("ph.moon", tr("Shadows"))),
            tr("Which tones inside the selected mask's shape it acts on"),
        )

        # Print zones in thirds, the zone strip's and zone placement's own step.
        self.key_zone_slider = CompactSlider(tr("Tone Zone"), 0.0, 10.0, 6.0, step=1.0 / 3.0, precision=3)
        self.key_zone_slider.setToolTip(tr("Where the tone limit starts: 0 is black, V is middle gray, X is white."))
        self.key_softness_slider = CompactSlider(tr("Tone Softness"), 1.0 / 3.0, 3.0, 1.0, step=1.0 / 3.0, precision=3)
        self.key_softness_slider.setToolTip(tr("How gradually the tone limit takes effect: raise it if the edges look rough."))

        self.mask_hint = hint_label()
        self.layout.addWidget(self.mask_hint)
        self.selected_block = QWidget()
        self.selected_block.setObjectName("collapsible_content_body")
        col = QVBoxLayout(self.selected_block)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(THEME.space_lg)
        self.layout.addWidget(self.selected_block)
        col.addWidget(section_subheader(tr("SELECTED MASK")))
        col.addLayout(slider_rows(self.burn_slider, self.grade_slider, self.flash_slider, self.feather_slider))
        filtration_header, self.filtration_fold = group_fold(
            "local_filtration", tr("Filtration"), self.cyan_slider, self.magenta_slider, self.yellow_slider
        )
        col.addLayout(filtration_header)
        col.addWidget(self.filtration_fold)
        col.addWidget(section_subheader(tr("Tone Limit")))
        col.addWidget(self.tone_btn)
        self.tone_limit_rail = SliderGroup(self.key_zone_slider, self.key_softness_slider)
        col.addWidget(self.tone_limit_rail)

        self.layout.addStretch()

    def _connect_signals(self) -> None:
        for btn, mode in self._tool_modes().items():
            btn.toggled.connect(lambda checked, m=mode: self._on_draw_toggled(checked, m))
        # Drag steps render only. The commit writes history and settings, as in every other
        # sidebar. The canvas drops the mask tint between grab and release, so the value is
        # judged on the picture.
        for slider, field in (
            (self.burn_slider, "stops"),
            (self.feather_slider, "feather"),
            (self.grade_slider, "grade"),
            (self.flash_slider, "flash"),
            (self.cyan_slider, "cyan"),
            (self.magenta_slider, "magenta"),
            (self.yellow_slider, "yellow"),
            (self.key_zone_slider, "key_zone"),
            (self.key_softness_slider, "key_softness"),
        ):
            slider.valueChanged.connect(
                lambda v, f=field: self.controller.update_selected_local_mask(persist=False, readback_metrics=False, **{f: float(v)})
            )
            slider.valueCommitted.connect(lambda v, f=field: self.controller.update_selected_local_mask(**{f: float(v)}))
            slider.dragStarted.connect(lambda: self.controller.local_drag_changed.emit(True))
            slider.dragEnded.connect(lambda: self.controller.local_drag_changed.emit(False))
        self.tone_btn.currentChanged.connect(lambda i: self.controller.update_selected_local_mask(key=self._tone_keys[i]))
        self.controller.session.color_vision_changed.connect(self.sync_ui)

    def _tool_modes(self) -> dict:
        return {
            self.draw_btn: ToolMode.LOCAL_DRAW,
            self.oval_btn: ToolMode.LOCAL_OVAL,
            self.gradient_btn: ToolMode.LOCAL_GRADIENT,
        }

    def _on_draw_toggled(self, checked: bool, mode: ToolMode) -> None:
        self.controller.set_active_tool(mode if checked else ToolMode.NONE)

    @staticmethod
    def _toggle_icon(icon_name: str, on: bool):
        return qta.icon(small(icon_name), color=THEME.text_primary if on else THEME.text_hint)

    def _build_mask_row(self, i: int, mask) -> _MaskRow:
        dodge, burn = palette_for(self.state.color_vision).dodge_burn
        limited = limited_indices(self.state.config.local)
        flashed = bool(mask.flash) and i not in limited  # a tone-limited mask carries no flash
        filtration = filtration_label(mask)
        if mask.stops > 0:
            kind, color = tr("Burn"), burn
        elif mask.stops < 0:
            kind, color = tr("Dodge"), dodge
        else:
            # A mask that only changes grade or color, or only flashes, is neither: it adds or holds
            # back no exposure.
            kind, color = tr("Grade"), THEME.text_primary
            if filtration and not mask.grade:
                kind = tr("Filtration")
            elif flashed and not mask.grade:
                kind = tr("Flash")
        row = _MaskRow()
        lay = QHBoxLayout(row)
        lay.setContentsMargins(THEME.space_md, THEME.space_xs, THEME.space_sm, THEME.space_xs)
        lay.setSpacing(THEME.space_sm)

        values = [f"{mask.stops:+.2f} st"] if mask.stops else []
        if mask.grade:
            values.append(contrast_label(mask.grade) or f"{mask.grade:+.0f} R")
        if flashed:
            values.append(flash_label(mask.flash))
        if filtration:
            values.append(filtration)
        if i in limited:
            values.append(tone_limit_label(mask))
        # The shape icon enables/disables the mask's effect; the row dims to text_muted while
        # disabled.
        shape_btn = header_button(
            qta.icon(small(_SHAPE_ICONS[mask.shape]), color=color if mask.enabled else THEME.text_muted),
            tr("Click to enable or disable this mask's effect on the render"),
        )
        label = ElidedLabel(f"{i + 1}.  {kind}   " + "  ".join(after_kind(kind, value) for value in values))
        # On the selected fill the mask colors are too dark for text, so the icon alone keeps them.
        text_color = THEME.text_primary if i == self.state.local_selected_mask else color
        label.setStyleSheet(f"color: {text_color if mask.enabled else THEME.text_muted};")

        # Bright while on, like any toggle; the card itself instead of the hole cut in it.
        invert = header_button(self._toggle_icon("np.yin-yang", mask.invert), tr("Invert: act everywhere except inside this mask."))
        invert.setCheckable(True)
        invert.setChecked(mask.invert)

        visible = i not in self.state.local_hidden_masks
        eye = header_button(
            self._toggle_icon("ph.eye" if visible else "ph.eye-slash", visible), tr("Show or hide this mask's outline on the canvas")
        )
        eye.setCheckable(True)
        eye.setChecked(visible)
        delete = header_button(qta.icon("ph.trash-bold", color=THEME.text_primary), tr("Delete this mask"))

        lay.addWidget(shape_btn)
        lay.addWidget(label)
        lay.addStretch()
        lay.addWidget(invert)
        lay.addWidget(eye)
        lay.addWidget(delete)

        row.clicked.connect(lambda i=i: self.controller.select_local_mask(i))
        shape_btn.clicked.connect(lambda _=False, i=i, m=mask: self.controller.set_local_mask_enabled(i, not m.enabled))
        invert.toggled.connect(lambda checked, i=i: self.controller.set_local_mask_inverted(i, checked))
        eye.toggled.connect(lambda checked, i=i, b=eye: self._on_eye_toggled(i, checked, b))
        delete.clicked.connect(lambda _=False, i=i: self.controller.delete_local_mask(i))
        return row

    def _on_eye_toggled(self, i: int, checked: bool, btn: QPushButton) -> None:
        btn.setIcon(self._toggle_icon("ph.eye" if checked else "ph.eye-slash", checked))
        self.controller.set_local_mask_visible(i, checked)

    def sync_ui(self) -> None:
        conf = self.state.config.local
        transfer = render_path(self.state.config.process) is not RenderPath.PRINT
        # Before the signal block: cancelling re-enters sync_ui through tool_sync_requested.
        if transfer and self.state.active_tool in self._tool_modes().values():
            self.controller.cancel_active_tool()
        self.block_signals(True)
        try:
            for btn, mode in self._tool_modes().items():
                btn.setChecked(self.state.active_tool == mode)
                btn.setEnabled(not transfer)
            self.slide_hint.setVisible(transfer)
            self.mask_list.setEnabled(not transfer)

            n = len(conf.masks)
            self.masks_header.setText(tr("MASKS · {n}", n=n))

            idx = self.state.local_selected_mask
            has_selection = 0 <= idx < n

            self.mask_list.blockSignals(True)
            self.mask_list.clear()
            for i, mask in enumerate(printed_local(self.state.config.process, conf).masks):
                item = QListWidgetItem()
                row = self._build_mask_row(i, mask)
                item.setSizeHint(QSize(0, _MASK_ROW_H))
                self.mask_list.addItem(item)
                self.mask_list.setItemWidget(item, row)
            if has_selection:
                self.mask_list.setCurrentRow(idx)
            else:
                self.mask_list.clearSelection()
            self.mask_list.setVisible(n > 0)
            if n:
                self.mask_list.setFixedHeight(_MASK_ROW_H * n + 2 * self.mask_list.frameWidth())
            self.mask_list.blockSignals(False)
            mask = conf.masks[idx] if has_selection else None
            editable = has_selection and not transfer
            self.selected_block.setVisible(editable)
            self.mask_hint.setVisible(not editable and not transfer)
            self.mask_hint.setText(tr("Click a mask to change it.") if n else tr("Draw a mask, then set how much it burns or dodges."))
            self.burn_slider.setEnabled(editable)
            # The distance between the handles sets the card-edge softness, not a blur.
            self.feather_slider.setEnabled(editable and mask.shape != MaskShape.GRADIENT)
            self.grade_slider.setEnabled(editable)
            self.filtration_fold.content.setEnabled(editable)
            self.filtration_fold.content.setVisible(self.state.config.process.process_mode != ProcessMode.BW)
            limited = limited_indices(conf)
            full = has_selection and idx not in limited and len(limited) >= MAX_KEYED_MASKS
            self.tone_btn.setEnabled(editable)
            for i, key in enumerate(self._tone_keys):
                blocked = full and key != MaskKey.OFF
                self.tone_btn.set_choice_enabled(i, not blocked)
                self.tone_btn.set_choice_tooltip(i, _TONE_FULL_TIP if blocked else _TONE_TIPS[key])
            keyed = editable and mask.key != MaskKey.OFF
            self.flash_slider.setEnabled(editable and not keyed)
            self.key_zone_slider.setEnabled(keyed)
            self.key_softness_slider.setEnabled(keyed)
            self.tone_limit_rail.setVisible(keyed)
            if mask is not None:
                self.burn_slider.setValue(mask.stops)
                self.feather_slider.setValue(mask.feather)
                self.grade_slider.setValue(mask.grade)
                self.flash_slider.setValue(mask.flash)
                self.cyan_slider.setValue(mask.cyan)
                self.magenta_slider.setValue(mask.magenta)
                self.yellow_slider.setValue(mask.yellow)
                self.tone_btn.setCurrentIndex(self._tone_keys.index(mask.key))
                self.key_zone_slider.setValue(mask.key_zone)
                self.key_softness_slider.setValue(mask.key_softness)
        finally:
            self.block_signals(False)

    def block_signals(self, blocked: bool) -> None:
        for w in [
            *self._tool_modes(),
            self.burn_slider,
            self.feather_slider,
            self.grade_slider,
            self.flash_slider,
            self.cyan_slider,
            self.magenta_slider,
            self.yellow_slider,
            self.tone_btn,
            self.key_zone_slider,
            self.key_softness_slider,
        ]:
            w.blockSignals(blocked)
