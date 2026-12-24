from collections.abc import Callable
from typing import Any

from PyQt6.QtWidgets import QGridLayout, QPushButton, QWidget

from negpy.desktop.controller import AppController
from negpy.desktop.view.sidebar.base import BaseSidebar
from negpy.desktop.view.sidebar.favourites import mirror_slider, sync_mirror
from negpy.desktop.view.styles.templates import TEST_STRIP_SWEEP, field_row, gradient_icon, hint_label, labeled_toggle
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.collapsible import FLAT_SCAN_HINT, hidden_by_gating
from negpy.desktop.view.widgets.sliders import CompactSlider
from negpy.desktop.view.widgets.step_combo import StepCombo
from negpy.kernel.system.i18n import tr


class BasicSidebar(BaseSidebar):
    """The controls most frames need, each a mirror of the one on its own card (see FavouritesSidebar)."""

    def __init__(self, controller: AppController, controls):
        self.controls = controls
        super().__init__(controller)

    def _init_ui(self) -> None:
        cp = self.controls
        tone, color, lab = cp.tone_sidebar, cp.color_sidebar, cp.lab_sidebar

        self.flat_hint = hint_label(FLAT_SCAN_HINT)
        self.layout.addWidget(self.flat_hint)

        # (button, the control that holds its state and tooltip, the widget whose card gates it)
        self._buttons: list[tuple[QPushButton, Any, QWidget]] = []
        both, strip, crop, wb = tone.auto_both_action, tone.test_strip_btn, cp.autocrop_sidebar.auto_frame_btn, color.pick_wb_btn
        self.auto_btn = self._mirror_button("fa5s.magic", tr("Auto"), both, both.trigger, tone.auto_btn)
        self.pick_wb_btn = self._mirror_button("fa5s.eye-dropper", tr("Pick WB"), wb, wb.click, wb)
        self.test_strip_btn = self._mirror_button("mdi.view-grid-outline", tr("Test Strip"), strip, strip.click, strip)
        self.test_strip_btn.setIcon(gradient_icon("mdi.view-grid-outline", TEST_STRIP_SWEEP))
        self.auto_crop_btn = self._mirror_button("fa5s.crop-alt", tr("Auto Crop"), crop, crop.click, crop)
        grid = QGridLayout()
        grid.setSpacing(THEME.space_sm)
        for i, (btn, _state, _gate) in enumerate(self._buttons):
            grid.addWidget(btn, i // 2, i % 2)
        self.layout.addLayout(grid)

        # Print Density counts up as the print gets darker, so Brightness runs the other way.
        self.brightness_slider = mirror_slider(tone.density_slider, tr("Brightness (Print Density)"), inverted=True)
        self.brightness_slider.setToolTip(tr("How light the print is, where right is lighter: Print Density on the Tone card."))
        self.contrast_slider = mirror_slider(tone.grade_slider, tr("Contrast (ISO-R Grade)"))
        self._mirrors: list[tuple[CompactSlider, CompactSlider]] = [
            (self.brightness_slider, tone.density_slider),
            (self.contrast_slider, tone.grade_slider),
            *((mirror_slider(src), src) for src in (color.temp_slider, lab.saturation_slider, lab.sharpen_slider)),
        ]
        for clone, _src in self._mirrors:
            self.layout.addWidget(clone)

        self.paper_combo = StepCombo()
        self.paper_combo.setModel(cp.paper_sidebar.paper_combo.model())
        # The longest stock name would otherwise widen the whole panel; the face elides instead.
        self.paper_combo.setSizeAdjustPolicy(StepCombo.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.paper_row = QWidget()
        self.paper_row.setObjectName("collapsible_content_body")
        row = field_row(tr("Print stock"), self.paper_combo)
        row.setContentsMargins(0, 0, 0, 0)
        self.paper_row.setLayout(row)
        self.layout.addWidget(self.paper_row)

        self.sync_ui()

    def _mirror_button(self, icon: str, label: str, state: Any, press: Callable[[], None], gate: QWidget) -> QPushButton:
        btn = labeled_toggle(icon, label, state.isChecked(), "")
        btn.clicked.connect(lambda: (press(), btn.setChecked(state.isChecked())))
        self._buttons.append((btn, state, gate))
        return btn

    def _connect_signals(self) -> None:
        self.paper_combo.activated.connect(self.controls.paper_sidebar.paper_combo.setCurrentIndex)
        # The cards sync first: ControlsPanel connects to the same signals before this panel exists.
        self.controls.modified_synced.connect(self.sync_ui)
        self.controller.image_updated.connect(self.sync_ui)
        self.controller.tool_sync_requested.connect(self.sync_ui)
        self.controller.test_strip_changed.connect(lambda _up: self.sync_ui())

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        # A card left on Shadows or on one channel would swap or gray the controls mirrored here.
        cp = self.controls
        for chooser in (cp.color_sidebar.region_btn, cp.tone_sidebar.ch_btn, cp.paper_sidebar.ch_btn):
            chooser.setCurrentIndex(0)
        self.sync_ui()

    def sync_ui(self) -> None:
        self.flat_hint.setVisible(self.state.flat_peek)
        for btn, state, gate in self._buttons:
            btn.setChecked(state.isChecked())
            btn.setToolTip(state.toolTip())
            btn.setVisible(not hidden_by_gating(gate))
            btn.setEnabled(gate.isEnabled())
        for clone, src in self._mirrors:
            sync_mirror(clone, src)
            if clone is not self.brightness_slider:
                # Past CompactSlider's own setter, which would add the reset hint a second time.
                QWidget.setToolTip(clone, src.toolTip())
                clone.label.setToolTip(src.toolTip())
        paper = self.controls.paper_sidebar.paper_combo
        self.paper_combo.setCurrentIndex(paper.currentIndex())
        self.paper_combo.setToolTip(paper.toolTip())
        self.paper_combo.setEnabled(paper.isEnabled())
        self.paper_row.setVisible(not hidden_by_gating(paper))
