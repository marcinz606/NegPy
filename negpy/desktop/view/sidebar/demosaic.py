from negpy.kernel.system.i18n import tr

from negpy.desktop.settings_catalog import HIGHLIGHT_LEVELS, highlight_bucket
from negpy.desktop.view.sidebar.base import BaseSidebar
from negpy.desktop.view.styles.templates import FIELD_LABEL_WIDTH, FieldLabel, field_row, hint_label, section_subheader, wrap_tooltip
from negpy.desktop.view.widgets.step_combo import StepCombo
from negpy.features.exposure.models import EXPOSURE_CONSTANTS
from negpy.features.hdr.models import hdr_active
from negpy.desktop.session import camera_raw_preview
from negpy.features.process.models import DemosaicMode, ProcessMode
from negpy.infrastructure.loaders.helpers import supported_demosaic_modes

_TIP = tr("How the camera's raw data becomes pixels: Auto is fast on screen and uses NegPy, made for film scans, for export.")

_HIGHLIGHT_TIP = tr(
    "Rebuilds blown highlights in a camera RAW: Blend suits sun and sky, and Reconstruct is stronger but can get the color wrong."
)


def clip_hint_due(scan_clip) -> bool:
    """Whether the Scan clip readout shows a channel clipped past its warning share."""
    if not scan_clip:
        return False
    return max(float(v) for v in scan_clip) > float(EXPOSURE_CONSTANTS["scan_clip_warn"])


def _mode_label(mode: str) -> str:
    """The demosaic choice as shown: NegPy's own words translated, LibRaw's method names as they are."""
    return {"Auto": tr("Auto"), "Linear": tr("Linear")}.get(mode, mode)


class DemosaicSidebar(BaseSidebar):
    """How a camera RAW decodes: CFA interpolation chosen separately for what you see and what
    you get, and a slide's highlight reconstruction. White Balance is the scan's, on the Setup card."""

    def _init_ui(self) -> None:
        conf = self.state.config.process
        modes = [str(m) for m in supported_demosaic_modes()]

        self.preview_combo = StepCombo()
        for mode in modes:
            self.preview_combo.addItem(_mode_label(mode), mode)
        self.preview_combo.setToolTip(_TIP)
        self.export_combo = StepCombo()
        for mode in modes:
            self.export_combo.addItem(_mode_label(mode), mode)
        self.export_combo.setToolTip(_TIP)

        self.layout.addWidget(section_subheader(tr("DEMOSAIC"), top=0))
        self.layout.addLayout(field_row(tr("Preview"), self.preview_combo))
        self.layout.addLayout(field_row(tr("Export"), self.export_combo))

        # Shown only on a frame these do not reach; the general note lives in the tooltip.
        self.hint = hint_label(tr("This frame is not a Bayer or X-Trans RAW, so it arrives already de-mosaiced."))
        self.hint.setVisible(False)
        self.layout.addWidget(self.hint)

        self.preview_combo.setCurrentIndex(max(0, self.preview_combo.findData(str(DemosaicMode(conf.demosaic_preview)))))
        self.export_combo.setCurrentIndex(max(0, self.export_combo.findData(str(DemosaicMode(conf.demosaic_export)))))

        self.highlight_header = section_subheader(tr("HIGHLIGHTS"))
        self.layout.addWidget(self.highlight_header)
        self.highlight_combo = StepCombo()
        self.highlight_combo.addItems([tr(label) for _level, label in HIGHLIGHT_LEVELS])
        self.highlight_combo.setToolTip(wrap_tooltip(_HIGHLIGHT_TIP))
        self.highlight_combo.setCurrentIndex(highlight_bucket(conf.highlight_reconstruction))
        highlight_row = field_row(tr("Recovery"), self.highlight_combo)
        self.highlight_label = highlight_row.itemAt(0).widget()
        self.layout.addLayout(highlight_row)

        self.highlight_merged_hint = hint_label(tr("Not applied to a merged bracket."))
        self.highlight_merged_hint.setToolTip(
            wrap_tooltip(tr("A merged bracket already recovers highlights from its shorter exposures, so unmerge the frame to use this."))
        )
        self.highlight_merged_hint.setVisible(False)
        self.layout.addWidget(self.highlight_merged_hint)

        self._scan_clip = None
        self._scan_clip_hash = None
        self.highlight_clip_hint = hint_label(tr("Clipped scan: highlights can turn pink. Set Recovery to Blend."), "warning")
        self.highlight_clip_hint.setToolTip(
            wrap_tooltip(
                tr(
                    "Part of this frame is at the sensor limit, which can tint highlights pink. Blend or Reconstruct can bring back detail and color."
                )
            )
        )
        self.highlight_clip_hint.setVisible(False)
        self.layout.addWidget(self.highlight_clip_hint)

        # No slider here sizes the label column, and a translated name can be wider than its default.
        labels = self.findChildren(FieldLabel)
        for label in labels:
            label.ensurePolished()
        width = max(FIELD_LABEL_WIDTH, *(label.sizeHint().width() for label in labels))
        for label in labels:
            label.setFixedWidth(width)

    def summary(self) -> str:
        """The demosaic methods in use, for the closed card."""
        conf = self.state.config.process
        return " · ".join(dict.fromkeys(_mode_label(str(DemosaicMode(m))) for m in (conf.demosaic_preview, conf.demosaic_export)))

    def _connect_signals(self) -> None:
        self.preview_combo.currentIndexChanged.connect(lambda _i: self._on_changed("demosaic_preview", self.preview_combo.currentData()))
        self.export_combo.currentIndexChanged.connect(lambda _i: self._on_changed("demosaic_export", self.export_combo.currentData()))
        self.highlight_combo.currentIndexChanged.connect(self._on_highlight_reconstruction_changed)
        self.controller.metrics_available.connect(self._on_metrics)

    def _on_metrics(self, metrics: dict) -> None:
        if "scan_clip_fractions" in metrics:
            self._scan_clip = metrics["scan_clip_fractions"]
            self._scan_clip_hash = self.state.current_file_hash
            self._sync_clip_hint()

    def _sync_clip_hint(self) -> None:
        conf = self.state.config.process
        show = (
            conf.process_mode == ProcessMode.E6
            and self.highlight_combo.isEnabled()
            and highlight_bucket(conf.highlight_reconstruction) == 0
            and self._scan_clip_hash == self.state.current_file_hash
            and clip_hint_due(self._scan_clip)
        )
        self.highlight_clip_hint.setVisible(show)

    def _on_changed(self, field: str, name: str) -> None:
        # apply_config (inside set_roll_default): source_token carries the preview
        # choice, so changing it decodes again.
        self.controller.set_roll_default("demosaic", **{field: DemosaicMode(name)})

    def _on_highlight_reconstruction_changed(self, bucket: int) -> None:
        level, _label = HIGHLIGHT_LEVELS[bucket]
        self.controller.set_roll_default("demosaic", highlight_reconstruction=level)

    def sync_ui(self) -> None:
        conf = self.state.config.process
        self.block_signals(True)
        try:
            # Through the enum: an unrecognised stored value reads back as Auto rather than
            # leaving the combo on whatever it showed.
            self.preview_combo.setCurrentIndex(max(0, self.preview_combo.findData(str(DemosaicMode(conf.demosaic_preview)))))
            self.export_combo.setCurrentIndex(max(0, self.export_combo.findData(str(DemosaicMode(conf.demosaic_export)))))

            # Reconstruction only means anything against a slide's own blown highlights (see
            # effective_highlight_reconstruction), so it hides off Slide. Greyed instead of hidden
            # when the source has no camera matrix (a scanner TIFF, JPEG, or other
            # already-rendered file), and on a merge, which the hint explains.
            is_e6 = conf.process_mode == ProcessMode.E6
            merged = hdr_active(self.state.config.hdr)
            # No camera matrix: not a camera RAW decode, so nothing here is demosaiced.
            self.hint.setVisible(bool(self.state.current_file_hash) and not camera_raw_preview(self.state))
            self.highlight_header.setVisible(is_e6)
            self.highlight_label.setVisible(is_e6)
            self.highlight_combo.setVisible(is_e6)
            self.highlight_combo.setEnabled(camera_raw_preview(self.state) and not merged)
            self.highlight_combo.setCurrentIndex(highlight_bucket(conf.highlight_reconstruction))
            self.highlight_merged_hint.setVisible(is_e6 and merged)
            self._sync_clip_hint()
        finally:
            self.block_signals(False)

    def block_signals(self, blocked: bool) -> None:
        for w in (self.preview_combo, self.export_combo, self.highlight_combo):
            w.blockSignals(blocked)
