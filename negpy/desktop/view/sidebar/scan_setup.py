from typing import Optional

from negpy.kernel.system.i18n import tr

from PyQt6.QtCore import pyqtSignal

from negpy.desktop.view.confirm import confirm_action
from negpy.desktop.view.sidebar.base import BaseSidebar
from negpy.desktop.view.styles.templates import hint_label, section_subheader, wrap_tooltip
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.elided_label import ElidedLabel
from negpy.desktop.view.widgets.segmented_choice import SegmentedChoice
from negpy.features.exposure.papers import resolve_paper
from negpy.features.process.models import SCAN_SETUP_PAPERS, ProcessMode
from negpy.features.process.path import RenderPath, render_path
from negpy.features.rgbscan.models import is_rgb_triplet
from negpy.kernel.system.text import count_of
from negpy.services.assets import scan_setup as scan_setups

_LIGHT_HINT = {
    "camera": {
        "white": tr("A lightbox or LED panel with white light."),
        "narrowband": tr("A Scanlight or RGB LED light with pure red, green and blue."),
    },
    "scanner": {
        "white": tr("A white lamp, as in Plustek, Epson and most flatbed scanners."),
        "narrowband": tr("RGB LED light, as in a Nikon Coolscan or Kodak Pakon."),
    },
}


def frame_setup(session) -> Optional[scan_setups.ScanSetup]:
    """The open frame's Setup; None with no frame open."""
    setup = session.current_scan_setup()
    return setup if isinstance(setup, scan_setups.ScanSetup) else None


def resolved_rig(session) -> tuple[str, str]:
    """(capture, light) of the open frame's Setup; with no frame open, the next scan's: the Scan tab's
    source under the default light."""
    setup = frame_setup(session)
    if setup is None:
        return scan_setups.next_capture(session.repo), scan_setups.default_light(session.repo)
    return setup.capture, setup.light


class ScanSetupSidebar(BaseSidebar):
    """How the open frame was scanned: it sets the RAW decode and the print stock, and decides which
    Roll-tab controls show. Each scan keeps its own, read from the file until the user picks one; a
    pick applies to the selected frames and also picks the Scan tab's scanner."""

    capture_picked = pyqtSignal(str)

    def _init_ui(self) -> None:
        self.capture_btn = SegmentedChoice(
            (("fa5s.camera", tr("Camera")), ("fa5s.camera-retro", tr("Film Scanner"))),
            tr("What this frame was scanned with, which NegPy reads from the file until you pick one."),
            data=(scan_setups.CAMERA, scan_setups.SCANNER),
        )
        self.light_btn = SegmentedChoice(
            (("mdi6.lightbulb-outline", tr("White Light")), ("mdi6.led-on", tr("Narrowband Light"))),
            tr("The light behind the negative"),
            data=(scan_setups.WHITE, scan_setups.NARROWBAND),
        )
        self.wb_header = section_subheader(tr("White Balance"))
        self.linear_raw_btn = SegmentedChoice(
            (("fa5s.palette", tr("Camera WB")), ("fa5s.sliders-h", tr("Linear RAW"))),
            tr("Camera WB uses the camera's white balance, and Linear RAW decodes neutral, for narrowband light."),
            data=(False, True),
        )
        # Grayed rather than hidden where it has no effect, so a frame's value stays in view.
        self.wb_hint = hint_label("")
        self.wb_hint.setVisible(False)
        self.hint = hint_label("")
        self.layout.addWidget(self.capture_btn)
        self.layout.addWidget(self.light_btn)
        self.layout.addWidget(self.wb_header)
        self.layout.addWidget(self.linear_raw_btn)
        self.layout.addWidget(self.wb_hint)
        self.layout.addWidget(self.hint)
        self.whole_roll_btn = self._labeled_action(
            "fa5s.film", tr("Use on Whole Roll"), tr("Give every frame on the roll this frame's camera, light and White Balance.")
        )
        self.layout.addWidget(self.whole_roll_btn)
        # ControlsPanel places it beside the fold that holds this panel.
        self.summary = ElidedLabel()
        self.summary.setStyleSheet(f"font-size: {THEME.font_size_small}px; color: {THEME.text_hint}; background: transparent;")

    def _connect_signals(self) -> None:
        self.capture_btn.currentChanged.connect(lambda _i: self._apply(capture=self.capture_btn.currentData()))
        self.capture_btn.currentChanged.connect(lambda _i: self.capture_picked.emit(self.capture_btn.currentData()))
        self.light_btn.currentChanged.connect(lambda _i: self._apply(light=self.light_btn.currentData()))
        self.linear_raw_btn.currentChanged.connect(lambda _i: self._apply(linear_raw=bool(self.linear_raw_btn.currentData())))
        self.whole_roll_btn.clicked.connect(self._on_whole_roll)

    def _apply(self, capture: Optional[str] = None, light: Optional[str] = None, linear_raw: Optional[bool] = None) -> None:
        self.controller.apply_scan_setup(capture, light, linear_raw)
        # With no frame open nothing re-syncs the panel, and the cards follow the setup.
        self.controller.config_updated.emit()

    def _on_whole_roll(self) -> None:
        setup = frame_setup(self.controller.session)
        if setup is not None and confirm_action(
            self,
            tr("Use on Whole Roll"),
            tr("Set {value} to this frame's scanning setup?", value=count_of(len(self.state.uploaded_files), "frame")),
            tr("Apply"),
            tr("Every frame on the roll takes its camera, light and White Balance, also a frame you set by hand."),
            destructive=False,
        ):
            self.controller.apply_scan_setup(setup.capture, setup.light, self.state.config.process.linear_raw, whole_roll=True)
            self.controller.config_updated.emit()

    def sync_ui(self) -> None:
        setup = frame_setup(self.controller.session)
        capture, light = resolved_rig(self.controller.session)
        process = self.state.config.process
        for btn, value in ((self.capture_btn, capture), (self.light_btn, light), (self.linear_raw_btn, process.linear_raw)):
            btn.blockSignals(True)
            btn.setCurrentIndex(btn.findData(value))
            btn.blockSignals(False)
        has_frame = setup is not None
        # A B&W negative prints the same under either light, so the choice hides and keeps its value.
        bw = process.process_mode == ProcessMode.BW and not process.source_color
        self.light_btn.setVisible(not bw)
        camera = has_frame and capture == scan_setups.CAMERA
        self.wb_header.setVisible(camera)
        self.linear_raw_btn.setVisible(camera)
        self._sync_wb_hint(camera)
        self.whole_roll_btn.setEnabled(has_frame and bool(self.state.active_roll_id) and len(self.state.uploaded_files) > 1)
        parts = [tr("Camera") if capture == scan_setups.CAMERA else tr("Film Scanner")]
        if not bw:
            parts.append(tr("White Light") if light == scan_setups.WHITE else tr("Narrowband Light"))
        if camera and self.linear_raw_btn.isEnabled():
            parts.append(tr("Linear RAW") if process.linear_raw else tr("Camera WB"))
        self.summary.setText(" · ".join(parts))

        if not has_frame:
            rows = [_LIGHT_HINT[capture][light], tr("Sets up the next scan. Open a frame to set how it was scanned.")]
        else:
            detected = ""
            if setup.origin in scan_setups.READ_ORIGINS:
                detected = tr("A camera RAW, so a camera.") if capture == scan_setups.CAMERA else tr("Not a camera RAW, so a film scanner.")
            # apply_scan_setup moves only a Color frame on one of these stocks.
            stock = ""
            if process.process_mode == ProcessMode.C41:
                stock = (
                    tr("Prints on {stock}.", stock=tr(resolve_paper(setup.paper).label))
                    if self.state.config.exposure.paper_profile in SCAN_SETUP_PAPERS
                    else tr("Keeps the print stock you picked.")
                )
            rows = ["" if bw else _LIGHT_HINT[capture][light], detected, stock]
        # A table, not <ul>: a wrapped line hangs under its own text, and the bullets stay flush left.
        html = "".join(f"<tr><td>•&nbsp;</td><td>{t}</td></tr>" for t in rows if t)
        self.hint.setText('<table cellspacing="0" cellpadding="0">' + html + "</table>")
        self.hint.setVisible(bool(html))

    def _sync_wb_hint(self, camera: bool) -> None:
        """Linear RAW is inert on the transfer path, where the camera matrix folds the as-shot
        multipliers back in, and on a Trichrome triplet, whose exposures each decode neutral."""
        conf = self.state.config.process
        e6 = conf.process_mode == ProcessMode.E6
        triplet = is_rgb_triplet(self.state.config.rgbscan)
        self.linear_raw_btn.setEnabled(render_path(conf) is not RenderPath.TRANSFER and not triplet)
        self.wb_hint.setVisible(camera and (e6 or triplet))
        if e6:
            self.wb_hint.setText(
                tr("Scanning setup is not used for slides.") if conf.positive_source else tr("Not applied to an as-captured transparency.")
            )
            self.wb_hint.setToolTip(
                wrap_tooltip(
                    tr("With Positive on, Linear RAW would undo Positive, so leave it off.")
                    if conf.positive_source
                    else tr("Linear RAW has no effect on a slide.")
                )
            )
        elif triplet:
            self.wb_hint.setText(tr("Linear RAW is locked for a Trichrome triplet."))
            self.wb_hint.setToolTip(
                wrap_tooltip(tr("Each Trichrome exposure holds one color only, so camera white balance has nothing to correct."))
            )
