"""Scanlight RGB-scan capture sidebar.

Live R/G/B light sliders + per-channel shutter, one-button triplet capture,
film-stock presets, and a live-view preview for framing/focus. Captured
exposures land in the hot folder and are handed to NegPy's RGB-Scan mode, which
aligns + merges + inverts them.
"""

from negpy.kernel.system.i18n import mark, tr
from negpy.kernel.system.logging import get_logger
from negpy.kernel.system.text import count_of

import json
import os
import re
from dataclasses import asdict, dataclass, fields, replace
from typing import Optional

import negpy_core
import numpy as np
import qtawesome as qta
from PyQt6.QtCore import QTimer, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QAction, QImage, QPixmap, QStandardItemModel
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QInputDialog,
    QListView,
    QMenu,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from negpy.desktop.view.confirm import confirm_unmetered_scan
from negpy.desktop.view.sidebar.calibration_window import (
    BLEND_MODE,
    CAPTURE_MODE_TOOLTIP,
    CAPTURE_MODES,
    SINGLE_MODE,
    TRICHROME_MODE,
    CalibrationWindow,
)
from negpy.desktop.view.sidebar.live_view_window import PIXEL_SHIFT_SETS, LiveViewWindow, SettingStepper, pixel_shift_choice
from negpy.desktop.view.sidebar.roi_image import zebra_image
from negpy.desktop.view.sidebar.scan_output import ScanOutputPanel
from negpy.desktop.view.styles.color_vision import palette_for
from negpy.desktop.view.styles.templates import (
    ICON_BUTTON_WIDTH,
    SCAN_BUTTON_HEIGHT,
    field_row,
    header_actions,
    header_row,
    hint_label,
    icon_button,
    icon_text,
    labeled_action,
    labeled_toggle,
    section_subheader,
    set_hint_kind,
    StatusStrip,
    tool_toggle,
    wrap_tooltip,
)
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.segmented_choice import SegmentedChoice
from negpy.desktop.view.widgets.sliders import CompactSlider, LogSlider, SliderGroup
from negpy.desktop.view.widgets.step_combo import StepCombo
from negpy.infrastructure import simulated
from negpy.infrastructure.capture.base import BulbRelease
from negpy.infrastructure.capture.gphoto import default_settings_path
from negpy.infrastructure.capture.settings import ScanlightSettings, WhiteCaptureMode
from negpy.features.exposure.analysis import output_histogram
from negpy.services.capture.focus_meter import FocusMeter
from negpy.services.capture.live_stats import clip_masks
from negpy.services.capture.meter import framing_mismatch, gray_of, ranked_thumb, raw_clip_mask
from negpy.services.capture.calibration import (
    CLIP_CEILING,
    REFERENCE_LEVELS,
    normalize_start_point,
    scan_ladder,
    shutter_display,
    usable_ladder,
)
from negpy.services.assets.sensor import SensorProfiles
from negpy.services.capture.presets import PresetStore, ScanlightPreset, framing_levels

_CAPTURE_BAR = tr("Capturing… %p%")  # the status strip's bar while a scan runs
_BULB_RELEASE_TOOLTIP = tr("What holds the shutter open in Bulb: the camera's USB cable, or a release cable on the Scanlight.")
_BLEND_SENSOR_TOOLTIP = tr("Sensor crosstalk profile for Blend scans: removes the color leak between the camera's channels.")
_CHANNEL_COLORS = {"R": THEME.channel_red_text, "G": THEME.channel_green_text, "B": THEME.channel_blue_text, "W": THEME.text_secondary}

# One source for the over/under advice, shown on both surfaces of an aborted calibration:
# the calibration window's status line and the pop-up.
# (label, cause: a full sentence for the pop-up, fix: lowercase so the strip can inline it).
_EXPOSURE_WARNINGS = {
    "over": (
        tr("over-exposed"),
        tr("Even the fastest shutter with the LEDs at their minimum still clips the film base."),
        tr("close the aperture (e.g. f/11) or lower the ISO, then recalibrate"),
    ),
    "under": (
        tr("under-exposed"),
        tr("Even the slowest shutter with the LEDs at their maximum stays below the exposure target."),
        tr("open the aperture (e.g. f/5.6) or raise the ISO, then recalibrate"),
    ),
}


@dataclass(frozen=True)
class _Builtin:
    """A preset that needs no calibration: one light pattern at full LED power, exposure free."""

    white: bool  # one white-light exposure; else red, green and blue in turn
    process: WhiteCaptureMode = WhiteCaptureMode.AUTO  # what a white-light frame is, for the import
    infrared: bool = False  # plus an infrared exposure at the IR Shutter


# Built-in presets, which need no calibration. B&W and slide film share the *same* plain white
# light, so they are one preset, and autodetect picks the process. No B&W + IR: silver grain
# blocks infrared, so the plane would show the picture, not the dust on it.
_BUILTIN_PRESETS = {
    mark("White Light (B&W or Slide Film)"): _Builtin(white=True),
    mark("White Light, B&W Negative"): _Builtin(white=True, process=WhiteCaptureMode.BW),
    mark("White Light, Color Negative"): _Builtin(white=True, process=WhiteCaptureMode.C41),
    mark("White Light + IR, Color Negative"): _Builtin(white=True, process=WhiteCaptureMode.C41, infrared=True),
    mark("White Light, Slide"): _Builtin(white=True, process=WhiteCaptureMode.E6),
    mark("White Light + IR, Slide"): _Builtin(white=True, process=WhiteCaptureMode.E6, infrared=True),
    mark("Trichrome, Color Negative"): _Builtin(white=False),
    mark("Trichrome + IR, Color Negative"): _Builtin(white=False, infrared=True),
}
# The white-light built-ins and the process each imports as.
_BUILTIN_WHITE_PRESETS = {name: b.process for name, b in _BUILTIN_PRESETS.items() if b.white}

logger = get_logger(__name__)


def _builtin_tip(b: _Builtin) -> str:
    if b.white:
        return (
            tr("One white-light exposure plus an infrared exposure, with no calibration: Meter sets the camera's exposure.")
            if b.infrared
            else tr("One white-light exposure with no calibration: Meter sets the camera's exposure.")
        )
    return (
        tr("Red, green and blue at full power, one exposure each, plus infrared, with no calibration: Meter sets the camera's exposure.")
        if b.infrared
        else tr("Red, green and blue at full power, one exposure each, with no calibration: Meter sets the camera's exposure.")
    )


# LED settle before each exposure. Narrowband PWM LEDs reach full brightness in under
# 10 ms and set_color is a fire-and-forget serial write, so 50 ms keeps an
# order-of-magnitude margin. A fixed tuning constant, not a persisted setting.
_LED_SETTLE_S = 0.05
#: Time a body takes to switch between its full and magnified view.
_MAGNIFIER_SETTLE_MS = 2500
#: A probe this far under the ceiling in its brightest channel is black-level noise, not a level to expose for.
_METER_FLOOR = 0.0005


def _gray_array(pixmap: QPixmap) -> np.ndarray:
    """HxW uint8 gray copy of a live frame."""
    image = pixmap.toImage().convertToFormat(QImage.Format.Format_Grayscale8)
    bits = image.constBits()
    bits.setsize(image.sizeInBytes())
    rows = np.frombuffer(bits, dtype=np.uint8).reshape(image.height(), image.bytesPerLine())
    return rows[:, : image.width()].copy()


#: Rank correlation of two previews' thumbnails (ranked_thumb) at which they are the same picture.
_SAME_PICTURE = 0.9


@dataclass
class _RawClip:
    mask: np.ndarray  # raw_clip_mask, on the probe's peak map
    exposure: tuple  # _exposure_key at the metered shutter
    reading: object  # the MeterReading, for framing_mismatch
    reference: np.ndarray | None = None  # ranked_thumb of the first preview at that exposure
    resized: tuple | None = None  # (preview shape, mask at that shape), reused frame to frame

    def at(self, shape: tuple) -> np.ndarray:
        if self.resized is None or self.resized[0] != shape:
            h, w = shape
            self.resized = (shape, negpy_core.resize_nearest(self.mask.astype(np.uint8), (w, h)).astype(bool))
        return self.resized[1]


def _rgb_array(pixmap: QPixmap) -> np.ndarray:
    """HxWx3 uint8 RGB copy of a live frame."""
    image = pixmap.toImage().convertToFormat(QImage.Format.Format_RGB888)
    bits = image.constBits()
    bits.setsize(image.sizeInBytes())
    rows = np.frombuffer(bits, dtype=np.uint8).reshape(image.height(), image.bytesPerLine())
    return rows[:, : 3 * image.width()].reshape(image.height(), image.width(), 3).copy()


def _preset_label(name: str, preset: Optional[ScanlightPreset]) -> str:
    """A user preset's row: its name and the capture mode it was calibrated for."""
    if preset is None:
        return name
    if preset.blend_capture:
        mode = CAPTURE_MODES[BLEND_MODE]
    elif preset.single_capture or preset.w_level:
        mode = CAPTURE_MODES[SINGLE_MODE]
    else:
        mode = CAPTURE_MODES[TRICHROME_MODE]
    return f"{name} · {mode}"


class ScanlightSidebar(QWidget):
    """Trichromatic RGB-scan capture panel."""

    cards_changed = pyqtSignal()

    def __init__(self, controller, output: ScanOutputPanel | None = None) -> None:
        super().__init__()
        self.controller = controller
        self.output = output if output is not None else ScanOutputPanel(controller.session.repo)
        self._settings: ScanlightSettings = self._load_settings()
        self._presets = PresetStore(self.controller.session.repo)
        self._scanning = False
        self._camera_verified = False  # "Live View & Scan" is gated until Check confirms camera…
        self._light_verified = False  # …and light, plus a folder + a selected preset
        self._white_offered = False  # white-light presets show once a poll reports a white LED
        self._ir_offered = False  # the + IR presets show once a poll reports infrared LEDs
        self._rgb_mode = True  # Scanlight present → RGB (presets + sliders); else normal white-light scan
        self._manual_mode = False  # True while building a preset by hand (sliders + exposure editable)
        self._manual_populate_pending = False  # seed the sidebar exposure steppers from the body once, then let the user drive
        self._calibrating_preset = ""  # non-empty while the "+" calibration flow is saving a new preset
        self._status_pinned = False  # a pinned status (calibration outcome) outranks the light echo
        self._light_lit = False  # the light as its last echo reported it, shown on light_btn
        self._light_before_lv = False  # the light when Live View opened, put back when it closes
        self._exposure_popup = None  # the over/under pop-up (kept referenced; replaced per calibration)
        self._magnifier_on = False  # camera focus magnifier state (driven by clicks on the live image)
        self._magnifier_seen = False  # the state the stream last published, or a click's own
        self._metering = False  # a Meter probe is on the worker; Scan, Retake and Meter wait for it
        # Meter placed the exposure, or a Live View stepper set it, since the camera connected.
        self._exposure_chosen = False
        self._meter_raw: dict[str, int] = {}  # the body's shutter labels → raw indexes, read once per probe
        self._meter_fastest = ""  # the probe's ladder's fastest label, for the too-bright report
        # The last probe's predicted RAW clipping, the exposure it holds for, and the preview it
        # was metered on (_current_raw_clip).
        self._raw_clip: _RawClip | None = None
        # The Meter's result line and the exposure it set: shown again when Live View opens at that exposure.
        self._meter_note: tuple[tuple, str] | None = None
        # Counts live-view starts and stops; a probe carries the value it was asked under, so a
        # report from a stopped stream is dropped.
        self._lv_session = 0
        self._magnifier_available = True
        self._focus_meter = FocusMeter()
        # Full and magnified views do not share a sharpness scale: reset the peak once the body has switched.
        self._focus_settle_timer = QTimer()
        self._focus_settle_timer.setSingleShot(True)
        self._focus_settle_timer.setInterval(_MAGNIFIER_SETTLE_MS)
        self._focus_settle_timer.timeout.connect(self._reset_focus_meter)
        self._settings_loaded = False  # have the live camera-setting dropdowns been populated yet?
        self._pixel_shift_counts: Optional[tuple[int, ...]] = None  # the body's set sizes; None = no Pixel Shift, () = off on the body
        self._light_has_white = True  # does the connected Scanlight have a white LED? (False = v1-v3, RGB-only)
        self._light_has_ir = False  # infrared LEDs: the Big Scanlight
        self._light_moves_film = False  # the light has a film transport: the Lento Dock
        self._strip_running = False  # a Whole Strip scan: frames finish one by one, the strip at the end
        self._capturing: tuple[str, ...] = ()  # the exposures of the capture in flight, for its status line
        self._free_exposure = False  # a built-in Trichrome preset: ISO, shutter and aperture are the operator's
        self._meter_pending = False  # the card's meter pressed with Live View closed: meter once it streams
        # Advertised camera abilities (issue #621). Optimistic until a body has been opened:
        # an unlisted body matches the generic PTP entry that claims everything, so only a
        # *missing* bit is evidence. Never grey a control out on an uninspected camera.
        self._camera_has_preview = True
        self._camera_has_config = True
        self._suppress_camera_release = False  # true only mid hand-off between lv_window/calib_window
        # Preset-exposure writes still in flight on the worker. Scan stays gated until each is
        # confirmed, so a capture cannot race the body's async programming.
        self._pending_exposure_writes = 0

        self.lv_window = LiveViewWindow(self, repo=self.controller.session.repo)
        self.lv_window.closed.connect(self._on_live_view_window_closed)
        self.lv_image = self.lv_window.image

        # Dedicated pop-up for creating a preset by calibration, independent of the scan
        # cockpit so the first preset can be made. Live frames route to whichever ROI image
        # is active via self._lv_target.
        self.calib_window = CalibrationWindow(self, repo=self.controller.session.repo)
        self.calib_window.closed.connect(self._on_calib_window_closed)
        self.calib_window.calibrateRequested.connect(self._on_calibrate_new_preset)
        self._lv_target = self.lv_image  # RoiImageLabel currently fed by the live-view poll

        self._light_debounce = QTimer()
        self._light_debounce.setSingleShot(True)
        self._light_debounce.setInterval(60)
        self._light_debounce.timeout.connect(self._push_light)

        # Coalesce rapid ISO/shutter/aperture stepping into one verified camera write per
        # setting. Each write takes a second or two, so writing every intermediate step made
        # a few clicks take half a minute.
        self._cam_setting_debounce = QTimer()
        self._cam_setting_debounce.setSingleShot(True)
        self._cam_setting_debounce.setInterval(250)
        self._cam_setting_debounce.timeout.connect(self._flush_camera_settings)
        self._cam_pending: dict[str, tuple[int, str]] = {}  # raw index and the label shown for it

        # Live view: the camera's preview thread rewrites a JPEG and this timer polls it. It
        # runs a little faster than the frame interval and skips re-decoding an unchanged
        # frame, so new frames show promptly without wasting CPU.
        self._lv_jpeg_path = ""
        self._lv_polls = 0
        self._lv_frames_seen = 0
        self._lv_last_mtime = 0.0
        self._lv_timer = QTimer()
        self._lv_timer.setInterval(80)
        self._lv_timer.timeout.connect(self._refresh_live_view)

        # Auto-connect: poll for a USB camera and the light every few seconds while the panel
        # is visible. Paused during live view and scanning, since the body grants one PTP claim.
        self._conn_poll_inflight = False
        self._conn_poll_timer = QTimer()
        self._conn_poll_timer.setInterval(3000)
        self._conn_poll_timer.timeout.connect(self._poll_connection_tick)
        self._conn_poll_timer.start()

        self._init_ui()
        self._connect_signals()
        self._reload_presets()

    def _load_settings(self) -> ScanlightSettings:
        data = self.controller.session.repo.get_global_setting("scanlight_settings", default={})
        if isinstance(data, dict) and data:
            try:
                # Filter to known fields, so a dropped or renamed persisted setting cannot
                # break construction and reset everything to defaults.
                known = {f.name for f in fields(ScanlightSettings)}
                return ScanlightSettings(**{k: v for k, v in data.items() if k in known})
            except Exception:
                pass
        return ScanlightSettings.defaults()

    def _save_settings(self) -> None:
        self.controller.session.repo.save_global_setting("scanlight_settings", asdict(self._settings))

    def _gphoto_available(self) -> bool:
        """True when python-gphoto2 is importable. It is an optional dependency (and has no
        Windows build), so this drives the one-time setup hint."""
        import importlib.util

        return simulated.enabled() or importlib.util.find_spec("gphoto2") is not None

    def _refresh_setup_hint(self) -> None:
        """Show the setup note only while python-gphoto2 is missing."""
        self._setup_hint.setVisible(not self._gphoto_available())

    def _light_slider(self, name: str, letter: str, value: int, default: int) -> CompactSlider:
        slider = CompactSlider(name, 0, 255, default, step=1, precision=1, color=_CHANNEL_COLORS[letter])
        slider.setValue(value)
        slider.valueChanged.connect(lambda _v: self._light_debounce.start())
        return slider

    def _init_ui(self) -> None:
        """Three bodies that the Scan tab puts in cards; a standalone panel stacks them."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(THEME.space_lg)

        self.camera_body = QWidget()
        cam = QVBoxLayout(self.camera_body)
        cam.setContentsMargins(0, 0, 0, 0)
        cam.setSpacing(THEME.space_md)
        # python-gphoto2 is optional, so show a setup note while it is missing. It hides once
        # installed and never nags an equipped user.
        self._setup_hint = hint_label(
            tr("Camera scanning needs python-gphoto2 (`pip install gphoto2`), which has no Windows build. See docs/CAMERA_SCANNING.md."),
            "warning",
        )
        cam.addWidget(self._setup_hint)
        self._setup_hint.setVisible(not self._gphoto_available())
        self._conn_hint = hint_label(tr("Connect the camera by USB, in PC Remote mode. NegPy finds it by itself."))
        cam.addWidget(self._conn_hint)
        status_row = QHBoxLayout()
        status_row.setSpacing(THEME.space_lg)
        self.cam_status = hint_label()
        self.light_status = hint_label()
        self.light_temp = hint_label()  # live LED temperature next to the light status (heat monitoring)
        self.light_temp.hide()  # stay hidden until a reading arrives — an empty label still paints a panel-dark box
        for label in (self.cam_status, self.light_status, self.light_temp):
            label.setWordWrap(False)
            status_row.addWidget(label)
        status_row.addStretch()
        cam.addLayout(status_row)
        self._set_conn_status(self.cam_status, None, tr("Camera"))
        self._set_conn_status(self.light_status, None, tr("Light"))
        # RGB scanning needs the Scanlight. Without it, in normal white-light mode, this hint
        # sits with the connection status. The light poll hides it in RGB mode.
        self._rgb_hint = hint_label(tr("You can also connect the Scanlight to scan in RGB."))
        self._rgb_hint.setVisible(False)
        cam.addWidget(self._rgb_hint)
        self.capture_delay_slider = LogSlider(tr("Capture Delay"), 0, 10, 0, log_floor=0.1, unit=" s")
        self.capture_delay_slider.setValue(self._settings.capture_delay_s)
        self.capture_delay_slider.setToolTip(tr("Wait this long after Scan or Retake before the shot, so a shaky table can settle."))
        cam.addWidget(self.capture_delay_slider)
        # A light with a film transport (the Lento Dock): shown by the light poll.
        self.dock_body = QWidget()
        self.dock_body.setObjectName("collapsible_content_body")
        dock = QVBoxLayout(self.dock_body)
        dock.setContentsMargins(0, 0, 0, 0)
        dock.setSpacing(THEME.space_md)
        self.film_choice = SegmentedChoice(
            (("fa5s.pause", tr("Off")), ("fa5s.step-forward", tr("Next Frame")), ("fa5s.fast-forward", tr("Whole Strip"))),
            tr("What the Lento Dock does with the film when you click Scan."),
            data=("off", "next", "strip"),
        )
        self.film_choice.setCurrentIndex(max(0, self.film_choice.findData(self._settings.film_transport)))
        self.eject_btn = icon_button("fa5s.eject", tr("Eject: move the strip out of the dock."))
        dock.addLayout(field_row(tr("Film"), self.film_choice, self.eject_btn))
        self.strip_flat_btn = labeled_toggle(
            "fa5s.vector-square",
            tr("Shoot Flat Field"),
            self._settings.strip_flat,
            tr("After the strip ejects, shoot the empty dock and use it as the roll's Flat Field profile."),
        )
        self.strip_flat_btn.setVisible(self._settings.film_transport == "strip")
        dock.addWidget(self.strip_flat_btn)
        self.dock_body.setVisible(False)
        cam.addWidget(self.dock_body)
        layout.addWidget(self.camera_body)

        # Scanlight only: _set_rgb_mode hides it for white-light scanning.
        self.light_body = QWidget()
        rgb = QVBoxLayout(self.light_body)
        rgb.setContentsMargins(0, 0, 0, 0)
        rgb.setSpacing(THEME.space_md)

        self.preset_combo = StepCombo()
        self.preset_combo.setToolTip(wrap_tooltip(tr("Pick a preset: one of your own, or a built-in one added under +.")))
        self.preset_combo.setPlaceholderText(tr("Hand-set recipe (unsaved)"))
        # One "+" with a menu, like the Library's import: the two ways to add a preset.
        self.preset_new_btn = icon_button("fa5s.plus", tr("Add a preset: calibrate on the film base, set one by hand, or pick a built-in"))
        self.preset_new_btn.setObjectName("icon_menu_btn")
        add_menu = QMenu(self.preset_new_btn)
        add_menu.setToolTipsVisible(True)
        self.preset_calibrate_action = add_menu.addAction(tr("Calibrate on the Film Base…"))
        self.preset_calibrate_action.triggered.connect(lambda _checked=False: self._on_preset_new())
        self.preset_manual_action = add_menu.addAction(tr("Set by Hand"))
        self.preset_manual_action.setToolTip(
            wrap_tooltip(
                tr("Unlock the sliders and the exposure settings, which Scan uses as they are and the save button keeps as a preset.")
            )
        )
        self.preset_manual_action.triggered.connect(lambda _checked=False: self._on_preset_manual())
        # The built-ins live here, not in the dropdown: picking one adds it to the list and keeps it there.
        self.builtin_menu = add_menu.addMenu(tr("Built-in Presets"))
        self.builtin_menu.setToolTipsVisible(True)
        self.builtin_actions: dict[str, QAction] = {}
        for name, builtin in _BUILTIN_PRESETS.items():
            action = self.builtin_menu.addAction(tr(name))
            action.setCheckable(True)  # checked while it sits in the dropdown
            action.setToolTip(wrap_tooltip(_builtin_tip(builtin)))
            action.triggered.connect(lambda _checked=False, name=name: self._on_builtin_picked(name))
            self.builtin_actions[name] = action
        self.preset_new_btn.setMenu(add_menu)
        self.preset_save_btn = icon_button("fa5s.save", tr("Save the hand-set recipe as a named preset (only while setting one by hand)"))
        self.preset_del_btn = icon_button("fa5s.trash", tr("Delete the selected preset"))
        rgb.addLayout(header_row(section_subheader(tr("PRESET")), self.preset_new_btn, self.preset_save_btn, self.preset_del_btn))
        rgb.addWidget(self.preset_combo)
        self.preset_hint = hint_label("")
        self.preset_hint.setVisible(False)
        rgb.addWidget(self.preset_hint)

        # The recipe's values, on a rail under the preset they belong to: the LED levels, the
        # camera exposure and the infrared row. Channel Delay stays outside: it is the rig's.
        recipe = QVBoxLayout()
        recipe.setContentsMargins(0, 0, 0, 0)
        recipe.setSpacing(THEME.space_md)
        recipe.addWidget(section_subheader(tr("LED LEVELS")))
        self.r_slider = self._light_slider("Red", "R", self._settings.r_level, 255)
        self.g_slider = self._light_slider("Green", "G", self._settings.g_level, 255)
        self.b_slider = self._light_slider("Blue", "B", self._settings.b_level, 255)
        self.w_slider = self._light_slider("White", "W", self._settings.w_level, 0)
        self.r_slider.setToolTip(tr("Red LED level"))
        self.g_slider.setToolTip(tr("Green LED level"))
        self.b_slider.setToolTip(tr("Blue LED level"))
        self.w_slider.setToolTip(tr("White LED, used only by white-light presets: it cannot light together with red, green and blue."))
        for slider in (self.r_slider, self.g_slider, self.b_slider, self.w_slider):
            recipe.addWidget(slider)
        self.light_btn = labeled_toggle(
            "fa5s.power-off", tr("Light On"), False, tr("Turn the Scanlight on at the framing light, or turn it off.")
        )
        recipe.addWidget(self.light_btn)

        # ISO / shutter / aperture: the preset's exposure, wrapped so it hides as a unit for a
        # white-light preset, whose exposure is set in the live view. Each is a stepper, read-only
        # while a preset is active because the scan forces these onto the body, and writable only
        # in "manual preset" mode, where it steps through this body's own choices. Calibration
        # normally solves the shutter.
        self._exposure_widget = QWidget()
        self._exposure_widget.setObjectName("collapsible_content_body")
        _exp = QVBoxLayout(self._exposure_widget)
        _exp.setContentsMargins(0, 0, 0, 0)
        _exp.setSpacing(THEME.space_md)
        self.meter_btn = labeled_action(
            "fa5s.tachometer-alt",
            tr("Meter"),
            tr("Meter: set the shutter so the film base lands just under clipping, at this ISO and aperture."),
        )
        _exp.addLayout(header_actions(section_subheader(tr("CAMERA EXPOSURE")), self.meter_btn))
        self.capture_btn = StepCombo.of(CAPTURE_MODES, CAPTURE_MODE_TOOLTIP)
        # The preset's mode. A hand-set recipe picks any; a Trichrome or Blend preset switches between the two.
        self.capture_btn.setEnabled(False)
        self.capture_mode_row = QWidget()  # a white-light preset has one exposure, so the row hides there
        self.capture_mode_row.setObjectName("collapsible_content_body")
        _mode = QVBoxLayout(self.capture_mode_row)
        _mode.setContentsMargins(0, 0, 0, 0)
        _mode.setSpacing(THEME.space_xs)
        _mode.addLayout(field_row(tr("Capture mode"), self.capture_btn))
        self.bulb_release_btn = SegmentedChoice(
            (("fa5b.usb", tr("USB")), ("fa5s.plug", tr("Cable"))),
            _BULB_RELEASE_TOOLTIP,
            data=(BulbRelease.USB.value, BulbRelease.CABLE.value),
        )
        self.bulb_release_btn.setCurrentIndex(self.bulb_release_btn.findData(self._settings.bulb_release.value))
        # A Blend frame is one exposure under all three LEDs, so the sensor leak needs a profile. A
        # calibrated Blend preset brings its own; this row asks for one when the preset has none.
        self.blend_sensor_combo = StepCombo.of((), _BLEND_SENSOR_TOOLTIP)
        self.blend_sensor_btn = icon_button("fa5s.vials", tr("Make a profile from three shots of the bare light: red, green and blue."))
        self._reload_blend_sensor_profiles()
        self.blend_sensor_row = QWidget()
        self.blend_sensor_row.setObjectName("collapsible_content_body")
        self.blend_sensor_row.setLayout(field_row(tr("Sensor profile"), self.blend_sensor_combo, self.blend_sensor_btn))
        self.bulb_release_rail = SliderGroup(field_row(tr("Shutter release"), self.bulb_release_btn), self.blend_sensor_row)
        self.bulb_release_rail.setVisible(False)  # shown while Blend is the capture mode
        _mode.addWidget(self.bulb_release_rail)
        _exp.addWidget(self.capture_mode_row)
        # Outside the Capture mode row, so a white-light preset keeps it.
        self.pixel_shift_choice = pixel_shift_choice()
        self.keep_shift_btn = labeled_toggle(
            "",
            tr("Keep Source Frames"),
            self._settings.keep_shift_frames,
            tr("Keep the single frames of each set in a folder beside the merged file."),
        )
        self.pixel_shift_rail = SliderGroup(self.keep_shift_btn)
        self.pixel_shift_row = QWidget()
        self.pixel_shift_row.setObjectName("collapsible_content_body")
        _shift = QVBoxLayout(self.pixel_shift_row)
        _shift.setContentsMargins(0, 0, 0, 0)
        _shift.setSpacing(THEME.space_xs)
        _shift.addLayout(field_row(tr("Pixel Shift"), self.pixel_shift_choice))
        _shift.addWidget(self.pixel_shift_rail)
        self.pixel_shift_row.setVisible(False)
        _exp.addWidget(self.pixel_shift_row)
        self.iso_stepper = SettingStepper()
        self.shutter_stepper = SettingStepper(shutter=True)
        self.aperture_stepper = SettingStepper()
        for _tag_text, _which, _stepper in (
            ("ISO", "iso", self.iso_stepper),
            (tr("Shutter"), "shutter", self.shutter_stepper),
            (tr("Aperture"), "aperture", self.aperture_stepper),
        ):
            _stepper.setEnabled(False)  # read-only until "create a manual preset" unlocks it
            _stepper.setToolTip(tr("Locked to the preset: pick Set by Hand under + to set it by hand."))
            _stepper.activated.connect(lambda _i, w=_which, s=_stepper: self._on_sidebar_exposure_changed(w, s))
            _exp.addLayout(field_row(_tag_text, _stepper))
        recipe.addWidget(self._exposure_widget)
        # The infrared exposure's own shutter, set by hand: an IR-cut filter leaves it far slower
        # than the visible channels, and calibration does not solve it. Outside the exposure block,
        # so a white-light preset keeps it; shown with infrared LEDs.
        self._ir_exposure_widget = QWidget()
        self._ir_exposure_widget.setObjectName("collapsible_content_body")
        _ir = QVBoxLayout(self._ir_exposure_widget)
        _ir.setContentsMargins(0, 0, 0, 0)
        self.ir_shutter_stepper = SettingStepper(shutter=True)
        self.ir_shutter_stepper.setToolTip(
            tr("Shutter for the infrared exposure, set by hand and usually much slower than the visible exposure.")
        )
        self.ir_shutter_stepper.activated.connect(lambda _i: self._on_ir_shutter_changed())
        self.ir_toggle = tool_toggle(
            "mdi.led-on",
            "",
            tr(
                "Infrared: end every scan with an infrared exposure for dust removal, with infrared LEDs, an infrared-capable camera and manual focus."
            ),
        )
        self.ir_toggle.setChecked(self._settings.infrared)
        self.ir_toggle.setFixedWidth(ICON_BUTTON_WIDTH)
        self.ir_toggle.toggled.connect(self._on_ir_toggled)
        self.lv_window.channel_btns["IR"].setChecked(self._settings.infrared)
        _ir.addLayout(field_row(tr("IR Shutter"), self.ir_shutter_stepper, self.ir_toggle))
        self._ir_exposure_widget.setVisible(False)
        recipe.addWidget(self._ir_exposure_widget)
        rgb.addWidget(SliderGroup(recipe))
        self.inter_exposure_delay_slider = CompactSlider(tr("Channel Delay"), 0, 5000, 0, step=100, precision=1, unit=" ms")
        self.inter_exposure_delay_slider.setValue(self._settings.inter_exposure_delay_ms)
        self.inter_exposure_delay_slider.setToolTip(
            tr("Wait this long between successive trichrome channel exposures so the camera can flush the previous shot.")
        )
        rgb.addWidget(self.inter_exposure_delay_slider)
        layout.addWidget(self.light_body)

        self.footer = QWidget()
        foot = QVBoxLayout(self.footer)
        foot.setContentsMargins(0, 0, 0, 0)
        foot.setSpacing(THEME.space_md)
        self.gate_hint = hint_label("", "warning")
        foot.addWidget(self.gate_hint)
        self.status_strip = StatusStrip()
        foot.addWidget(self.status_strip)
        self.lv_btn = labeled_toggle("fa5s.video", tr("Live View"), False, tr("Open the live view to frame and focus"))
        self.retake_btn = icon_button("fa5s.redo", tr("Retake: capture the last frame again, without advancing the frame number"))
        self.keep_light_btn = tool_toggle(
            "fa5s.lightbulb",
            "",
            tr("Keep Light On: keep the Scanlight lit after each scan, to frame the next shot on the camera's screen."),
        )
        self.keep_light_btn.setChecked(self._settings.keep_light_on)
        self.keep_light_btn.setFixedWidth(ICON_BUTTON_WIDTH)
        actions = QHBoxLayout()
        actions.addWidget(self.lv_btn, 1)
        actions.addWidget(self.retake_btn)
        actions.addWidget(self.keep_light_btn)
        foot.addLayout(actions)
        self.scan_btn = QPushButton(icon_text(tr("Scan")))
        self.scan_btn.setObjectName("scan_btn")
        self.scan_btn.setFixedHeight(SCAN_BUTTON_HEIGHT)
        self.scan_btn.setProperty("scanning", "false")
        self.scan_btn.setIcon(qta.icon("fa5s.camera", color=THEME.text_on_accent))
        foot.addWidget(self.scan_btn)
        layout.addWidget(self.footer)

        self._apply_gating()
        layout.addStretch()

    def _connect_signals(self) -> None:
        self.light_btn.clicked.connect(self._on_light_clicked)
        self.lv_btn.toggled.connect(self._on_live_view_toggled)
        self.keep_light_btn.toggled.connect(self._on_keep_light_toggled)
        self.film_choice.currentChanged.connect(self._on_film_transport_changed)
        self.strip_flat_btn.toggled.connect(self._on_strip_flat_toggled)
        self.eject_btn.clicked.connect(lambda _checked=False: self.controller.eject_film(self._settings.port))
        self.controller.capture_strip_finished.connect(self._on_strip_finished)
        self.controller.capture_scan_button_pressed.connect(self._on_light_scan_button)
        self.scan_btn.clicked.connect(self._on_scan)
        self.retake_btn.clicked.connect(self._on_retake)
        self.preset_combo.activated.connect(self._on_preset_selected)
        self.capture_btn.currentIndexChanged.connect(lambda _i: self._on_capture_mode_picked())
        self.bulb_release_btn.currentChanged.connect(lambda _i: self._on_bulb_release_picked())
        self.blend_sensor_combo.activated.connect(lambda _i: self._on_blend_sensor_picked())
        self.blend_sensor_btn.clicked.connect(self._open_sensor_calibration)
        self.pixel_shift_choice.currentChanged.connect(lambda _i: self._on_pixel_shift_picked(int(self.pixel_shift_choice.currentData())))
        self.lv_window.pixelShiftChanged.connect(self._on_pixel_shift_picked)
        self.keep_shift_btn.toggled.connect(self._on_keep_shift_toggled)
        self.preset_save_btn.clicked.connect(self._on_preset_save)
        self.preset_del_btn.clicked.connect(self._on_preset_delete)
        # Typing an invalid path greys Scan immediately (with the reason), not on the next click.
        self.output.changed.connect(self._apply_gating)
        self.inter_exposure_delay_slider.valueChanged.connect(self._update_settings_from_ui)
        self.capture_delay_slider.valueChanged.connect(self._update_settings_from_ui)
        self.capture_delay_slider.valueChanged.connect(self.lv_window.set_capture_delay)
        self.lv_window.captureDelayChanged.connect(self._on_lv_capture_delay)
        self.lv_window.set_capture_delay(self._settings.capture_delay_s)

        self.controller.capture_light_set.connect(self._on_light_set)
        self.controller.capture_progress.connect(self._on_progress)
        self.controller.capture_countdown.connect(self._on_countdown)
        self.controller.capture_channel.connect(self._on_channel)
        self.controller.capture_camera_setting_applied.connect(self._on_camera_setting_applied)
        self.controller.capture_live_view_failed.connect(self._on_live_view_failed)
        self.controller.capture_live_view_unsupported.connect(self._on_live_view_unsupported)
        self.controller.capture_focus_magnifier_unavailable.connect(self._on_magnifier_unavailable)
        self.controller.capture_finished.connect(self._on_finished)
        self.controller.capture_clipped.connect(self._on_clipped)
        self.controller.capture_cancelled.connect(self._on_cancelled)
        self.controller.capture_error.connect(self._on_error)
        self.controller.capture_frame_fault.connect(self._on_frame_fault)
        self.controller.capture_status.connect(self._on_status)
        self.controller.capture_live_view_started.connect(self._on_live_view_started)
        self.controller.capture_calibration_progress.connect(self._on_calibration_progress)
        self.controller.capture_calibration_finished.connect(self._on_calibration_finished)
        self.controller.capture_calibration_exposure.connect(self._on_calibration_exposure)
        self.controller.connection_polled.connect(self._on_poll_status)
        self.controller.light_temp_polled.connect(self._on_light_temp)
        self.controller.batch_started.connect(self._keep_scan_windows_on_top)
        # The pop-up toolbar mirrors the panel actions, so a roll scans without tab-switching.
        self.lv_window.scanRequested.connect(self._on_scan)
        self.lv_window.retakeRequested.connect(self._on_retake)
        self.lv_window.meterRequested.connect(self._on_meter)
        self.meter_btn.clicked.connect(self._on_meter)
        self.lv_window.channelsChanged.connect(self._on_channels_changed)
        self.controller.capture_exposure_probe_finished.connect(self._on_probe_finished)
        self.controller.capture_exposure_probe_failed.connect(self._on_probe_failed)
        self.lv_image.clicked.connect(self._on_magnifier_click)
        for which, stepper in (
            ("iso", self.lv_window.iso_stepper),
            ("shutter", self.lv_window.shutter_stepper),
            ("aperture", self.lv_window.aperture_stepper),
        ):
            stepper.activated.connect(lambda _i, w=which, c=stepper: self._on_live_view_exposure(w, c))
        for which, stepper in (
            ("iso", self.calib_window.iso_stepper),  # calibration pop-up drives the same camera
            ("aperture", self.calib_window.aperture_stepper),
        ):
            stepper.activated.connect(lambda _i, w=which, c=stepper: self._on_camera_setting(w, c))
        self._apply_gating()  # now that every widget exists, put the preset area in its read-only state

    def on_activated(self) -> None:
        """Called when the Scan tab is switched to — kick an immediate connection poll."""
        self._refresh_setup_hint()  # re-check whether python-gphoto2 is installed
        self._apply_gating()  # refresh the "what's still missing to scan" hint
        self._poll_connection_tick()

    def _framing_light(self) -> Optional[tuple[int, int, int, int]]:
        """The (r, g, b, w) the light frames by, or None with no Scanlight to control."""
        if not self._rgb_mode:
            return None  # normal white-light scanning has no Scanlight to control
        if self._settings.white_mode and self._light_has_white:
            # A white-light preset: the W slider is the scan light itself.
            return (0, 0, 0, int(self.w_slider.value()))
        # Any RGB state (a selected preset, manual building, or framing in live view) lights
        # the R/G/B mix from the sliders, so it works on every Scanlight and never assumes a
        # white LED an RGB-only body lacks. White stays off: the Scanlight cannot mix both.
        r, g, b = (int(slider.value()) for slider in (self.r_slider, self.g_slider, self.b_slider))
        if not self._manual_mode and self._preset_selected() and not self._settings.single_capture:
            # A triplet preset frames by its own mix through framing_levels: all three channels
            # burn at once against a single-channel exposure. The scan takes the preset's levels.
            r, g, b = framing_levels(r, g, b, rgb_only=not self._light_has_white)
        return (r, g, b, 0)

    def _push_light(self) -> None:
        light = self._framing_light()
        if light is None:
            return
        self.controller.set_scanlight_color(*light, self._settings.port)
        self._update_settings_from_ui()

    def _on_light_off(self) -> None:
        self.controller.set_scanlight_color(0, 0, 0, 0, self._settings.port)

    def _on_light_clicked(self, on: bool) -> None:
        # The toggle shows the light's state, which only the light's echo changes: a write to an
        # unplugged light leaves it as it was.
        self._show_light(self._light_lit)
        if self.lv_btn.isChecked():
            self._light_before_lv = on  # the operator's choice outlasts Live View
        self._push_light() if on else self._on_light_off()

    def _show_light(self, lit: bool) -> None:
        self._light_lit = lit
        self.light_btn.blockSignals(True)
        self.light_btn.setChecked(lit)
        self.light_btn.blockSignals(False)

    @pyqtSlot(int, int, int, int)
    def _on_light_set(self, r: int, g: int, b: int, w: int) -> None:
        self._show_light(bool(r or g or b or w))
        # Ambient echo, not a user action. _on_calibration_finished sets the R/G/B sliders, each
        # starts the light debounce, and this slot fires just after the calibration outcome was
        # written. Refusing to replace a pinned outcome keeps that advice on screen.
        if self._status_pinned:
            return
        self._set_status(tr("Light: W{w}", w=w) if w else tr("Light: R{r} G{g} B{b}", r=r, g=g, b=b))

    def _reload_presets(self, select: str = "") -> None:
        adopted = [name for name in _BUILTIN_PRESETS if name in self._settings.adopted_presets]
        names = self._presets.names()
        self.preset_combo.blockSignals(True)
        self.preset_combo.clear()
        self.preset_combo.addItem(tr("Select preset") if adopted or names else tr("Click + to add a preset"), None)
        if adopted and names:
            self.preset_combo.add_header(tr("Built-in"))
        for name in adopted:
            self.preset_combo.addItem(tr(name), name)  # the stored name is the English key
        if adopted and names:
            self.preset_combo.add_header(tr("Your presets"))
        for name in names:
            self.preset_combo.addItem(_preset_label(name, self._presets.get(name)), name)
        idx = self.preset_combo.findData(select) if select else -1
        # A placeholder keeps Qt from selecting the first item by itself: -1 shows it, for a
        # hand-set recipe; otherwise the first item, “Select preset”.
        self.preset_combo.setCurrentIndex(idx if idx >= 0 else (-1 if self._manual_mode else 0))
        self.preset_combo.blockSignals(False)
        self._refresh_light_channels()
        self._refresh_preset_hint()
        self._apply_gating()

    def _preset_selected(self) -> bool:
        data = self.preset_combo.currentData()
        return bool(data)

    def _set_slider(self, slider, value: int) -> None:
        """Set a light slider + its readout without firing valueChanged — preset apply drives the
        sliders itself, and the sliders reflect the *preset*, not the live LED level."""
        slider.setValue(value)

    def _set_capture_mode(self, single: bool, blend: bool = False) -> None:
        """Point the Capture mode button and the settings at a preset's mode, without the push
        a user's own pick triggers."""
        blend = blend and not single
        self.capture_btn.blockSignals(True)
        self.capture_btn.setCurrentIndex(SINGLE_MODE if single else (BLEND_MODE if blend else 0))
        self.capture_btn.blockSignals(False)
        self._settings = replace(self._settings, single_capture=single, blend_capture=blend)

    def _blend_active(self) -> bool:
        """The scan shoots one Bulb exposure with the LEDs lit in turn."""
        s = self._settings
        return self._rgb_mode and not s.white_mode and not s.single_capture and s.blend_capture

    def _triplet_active(self) -> bool:
        """The scan shoots one exposure per LED."""
        s = self._settings
        return self._rgb_mode and not s.white_mode and not s.single_capture and not s.blend_capture

    def _on_capture_mode_picked(self) -> None:
        self._reload_blend_sensor_profiles()  # the Sensor panel saves profiles too
        self._update_settings_from_ui()
        self._push_light()
        self._refresh_preset_hint()
        self._apply_gating()

    def _on_bulb_release_picked(self) -> None:
        self._settings = replace(self._settings, bulb_release=BulbRelease(self.bulb_release_btn.currentData()))
        self._save_settings()

    def _reload_blend_sensor_profiles(self) -> None:
        """List the saved profiles under a placeholder, and select the Blend one if it still exists."""
        names = SensorProfiles.list_profiles()[1:]  # "None" leaves the leak in, which Blend refuses
        self.blend_sensor_combo.blockSignals(True)
        self.blend_sensor_combo.set_choices([tr("Select a profile"), *names], ["", *names])
        self.blend_sensor_combo.setCurrentIndex(max(0, self.blend_sensor_combo.findData(self._settings.blend_sensor_profile)))
        self.blend_sensor_combo.blockSignals(False)

    def _on_blend_sensor_picked(self) -> None:
        self._settings = replace(self._settings, blend_sensor_profile=self.blend_sensor_combo.currentData() or "")
        self._save_settings()
        self._apply_gating()

    def _open_sensor_calibration(self) -> None:
        from negpy.desktop.view.widgets.file_dialogs import last_open_folder
        from negpy.desktop.view.widgets.sensor_calibration_dialog import SensorCalibrationDialog

        repo = self.controller.session.repo
        dlg = SensorCalibrationDialog(parent=self, start_dir=last_open_folder(repo), repo=repo, controller=self.controller)
        dlg.profile_saved.connect(self._on_blend_sensor_saved)
        dlg.exec()

    def _on_blend_sensor_saved(self, name: str) -> None:
        self._settings = replace(self._settings, blend_sensor_profile=name)
        self._save_settings()
        self._reload_blend_sensor_profiles()
        self._apply_gating()

    def _profile_on_disk(self, name: str) -> bool:
        """Whether `name` is a saved sensor profile, as the Blend list last read the folder."""
        combo = getattr(self, "blend_sensor_combo", None)  # gating first runs before the RGB section exists
        return bool(name) and combo is not None and combo.findData(name) > 0

    def _preset_sensor_profile(self) -> str:
        """The selected preset's own sensor profile, "" when it has none or the file is gone."""
        preset = self._presets.get(self.preset_combo.currentData()) if self._preset_selected() and not self._manual_mode else None
        name = getattr(preset, "sensor_profile", "") or ""
        return name if self._profile_on_disk(name) else ""

    def _blend_profile(self) -> str:
        """The profile a Blend frame's roll takes: the preset's own, else the one picked in the Blend row."""
        return self._preset_sensor_profile() or (
            self._settings.blend_sensor_profile if self._profile_on_disk(self._settings.blend_sensor_profile) else ""
        )

    def _show_lone(self, stepper, label: str) -> None:
        """Make a stepper display one fixed value (a preset's baked setting): no options to step
        through, just the recalled label — or blank (shown as “—”) when the preset stores none."""
        stepper.blockSignals(True)
        stepper.clear()
        if label:
            stepper.addItem(label, None)
        stepper.blockSignals(False)

    @staticmethod
    def _stepper_label(stepper) -> str:
        """The stepper's current label as a clean value ('' for the empty “—” placeholder)."""
        text = stepper.current_label().strip()
        return "" if text == tr("—") else text

    def _apply_preset_exposure(self, iso: str, aperture: str) -> None:
        """Point the active exposure (settings + the read-only ISO/f steppers) at a preset's baked
        values, so a scan forces them. Blank for white-light / no preset — the camera stays free."""
        self._settings = replace(self._settings, iso=iso, aperture=aperture)
        self._show_lone(self.iso_stepper, iso)
        self._show_lone(self.aperture_stepper, aperture)

    def _apply_preset(self, preset) -> None:
        """Show a stored preset read-only: recall its levels, shutter and exposure onto the (disabled)
        sliders + steppers, and point settings at them so a scan reproduces the exact recipe."""
        for slider, value in (
            (self.r_slider, preset.r_level),
            (self.g_slider, preset.g_level),
            (self.b_slider, preset.b_level),
            (self.w_slider, preset.w_level),  # RGB presets store 0 → the white LED stays off
        ):
            self._set_slider(slider, value)
        self._show_lone(self.shutter_stepper, preset.shutter_r)  # one shared shutter (r/g/b are equal)
        self._set_capture_mode(preset.single_capture, preset.blend_capture)
        self._reload_blend_sensor_profiles()  # the preset's profile may be newer than the list
        self._settings = replace(
            self._settings,
            white_mode=False,
            shutter_r=preset.shutter_r,
            shutter_g=preset.shutter_r,
            shutter_b=preset.shutter_r,
            shutter_w=preset.shutter_r,
            shutter_ir=preset.shutter_ir or self._settings.shutter_ir,
        )
        self._select_ir_shutter()
        self._apply_preset_exposure(preset.iso, preset.aperture)  # a scan forces these on the body
        self._apply_preset_camera_settings(preset)  # and reflect them in the live view now
        # The recipe seeds the steppers from the body's own choices; a step overrides it until
        # the preset is picked again. A value the body does not offer stays a fixed label.
        self._free_exposure = True
        self._settings_loaded = False
        self._manual_populate_pending = True
        self._refresh_camera_settings()
        for stepper, label in (
            (self.shutter_stepper, preset.shutter_r),
            (self.iso_stepper, preset.iso),
            (self.aperture_stepper, preset.aperture),
        ):
            idx = stepper.find_label(label) if label else -1
            if idx >= 0:
                stepper.setCurrentIndex(idx)
            elif label:
                self._show_lone(stepper, label)
        self._settings = replace(
            self._settings,
            shutter_r=preset.shutter_r,
            shutter_g=preset.shutter_r,
            shutter_b=preset.shutter_r,
            shutter_w=preset.shutter_r,
            iso=preset.iso,
            aperture=preset.aperture,
        )

    def _set_manual_mode(self, on: bool) -> None:
        """Enter/leave manual-preset mode. On: unlock the sliders + exposure steppers and Save, and
        fill the steppers with the body's real ISO/shutter/aperture choices (so only valid values can
        be picked). Off returns everything to the read-only, preset-driven state. Editability + the
        Save button follow `_manual_mode` in `_refresh_preset_ui` (via `_apply_gating`)."""
        self._manual_mode = on
        self._free_exposure = False
        if on:
            self._settings = replace(self._settings, white_mode=False)
            self._set_slider(self.w_slider, 0)  # RGB preset → white LED off (the Scanlight can't combine them)
            self._reset_hand_set_exposure()
            self._refresh_camera_settings()
            self._update_settings_from_ui()  # seed settings from the freshly populated steppers + sliders
        self._apply_gating()

    def _reset_hand_set_exposure(self) -> None:
        """Blank the hand-set exposure until the body fills it: a previous preset's values, or a
        camera that went away, must not reach Save. The body keeps each step, so a refill reads it back."""
        for stepper in (self.iso_stepper, self.shutter_stepper, self.aperture_stepper):
            self._show_lone(stepper, "")
        self._settings_loaded = False  # force a fresh repopulate of the sidebar exposure steppers
        self._manual_populate_pending = True  # fill them from the body once, then the user owns them

    def _on_live_view_exposure(self, which: str, stepper) -> None:
        """A Live View stepper moved. With the exposure editable it is the card's, so the step
        lands in the settings a scan forces; otherwise it only drives the body."""
        self._exposure_chosen = True
        if self._manual_mode or self._free_exposure:
            self._on_sidebar_exposure_changed(which, stepper)
        else:
            self._on_camera_setting(which, stepper)

    def _on_sidebar_exposure_changed(self, which: str, stepper) -> None:
        """A manual-preset exposure stepper moved: copy its label into settings (what Save bakes and a
        scan forces) and push it to the body via the debounce, so the live view shows the change."""
        label = self._stepper_label(stepper)
        if which == "shutter":
            self._settings = replace(self._settings, shutter_r=label, shutter_g=label, shutter_b=label, shutter_w=label)
        else:
            self._settings = replace(self._settings, **{which: label})
        self._on_camera_setting(which, stepper)  # debounced verified write via the stepper's raw index

    def _on_preset_selected(self, _index: int) -> None:
        name = self.preset_combo.currentData()
        if self._manual_mode:
            self._set_manual_mode(False)  # picking a real preset (or nothing) leaves manual mode
        self._free_exposure = False
        if not name:
            self._apply_preset_exposure("", "")  # no preset → the camera exposure is free again
            self._refresh_preset_hint()  # deselected → clear the note
            self._apply_gating()
            return
        builtin = _BUILTIN_PRESETS.get(name)
        if builtin is not None and builtin.white:
            # Built-in white-light mode, one white exposure: white on, RGB off.
            self._settings = replace(self._settings, white_mode=True, white_process_mode=builtin.process)
            for slider, value in ((self.r_slider, 0), (self.g_slider, 0), (self.b_slider, 0), (self.w_slider, 255)):
                self._set_slider(slider, value)
            self._show_lone(self.shutter_stepper, "")
            self._apply_preset_exposure("", "")  # white-light doesn't lock exposure — the steppers do
            self._set_infrared(builtin.infrared)
            # The exposure is the operator's, as under the built-in Trichrome: the steppers fill from
            # the body and drive it, and the meter sits beside them.
            self._free_exposure = True
            self._settings_loaded = False
            self._manual_populate_pending = True
            self._refresh_camera_settings()
        elif builtin is not None:
            self._apply_builtin_trichrome()
            self._set_infrared(builtin.infrared)
        else:
            preset = self._presets.get(name)
            if preset is None:
                self._apply_preset_exposure("", "")
                self._refresh_preset_hint()
                self._apply_gating()
                return
            self._apply_preset(preset)
            self._set_infrared(preset.infrared)
        self._refresh_preset_hint()  # note (e.g. white-light) sits under the preset row now
        self._push_light()  # apply the recalled light + persist
        self._apply_gating()

    def _on_preset_manual(self) -> None:
        """Set by Hand: a recipe typed in. The dropdown shows no preset while it is unsaved."""
        if self._manual_mode:
            return
        self.preset_combo.blockSignals(True)
        self.preset_combo.setCurrentIndex(-1)
        self.preset_combo.blockSignals(False)
        self._set_manual_mode(True)
        self._refresh_preset_hint()
        self._push_light()  # frame by the hand-set mix while dialling it in

    def _refresh_preset_hint(self) -> None:
        """One-line note under the preset row for the current selection — white-light presets
        do a single exposure. Empty/hidden for narrowband film-stock presets or no selection."""
        name = self.preset_combo.currentData()
        builtin = _BUILTIN_PRESETS.get(name)
        if self._manual_mode and not self._camera_verified:
            text = tr("Set the light levels. The save button keeps them as a preset. Connect the camera to set the exposure as well.")
        elif self._manual_mode:
            text = tr("Set the levels and the exposure. Scan uses them as they stand; the save button keeps them as a preset.")
        elif builtin is not None and builtin.white:
            text = tr("Single white-light exposure.")
        elif builtin is not None:
            text = tr(
                "Red, green and blue at full power, at the camera's shutter: the Aperture Priority Meter sets it, or + calibrates a stock."
            )
        elif self._preset_selected() and getattr(self._presets.get(name), "single_capture", False):
            text = tr("Single exposure with red, green and blue lit together.")
        elif self._blend_active():
            text = tr("Blend lights red, green and blue in turn inside one Bulb exposure.")
        else:
            text = ""
        if self._settings.infrared and (text or self._preset_selected()):
            ir_note = tr("Plus an infrared exposure at the IR Shutter, for a light with infrared LEDs and a camera that passes 850 nm.")
            text = f"{text} {ir_note}".strip()
        self.preset_hint.setText(text)
        self.preset_hint.setVisible(bool(self.preset_hint.text()))

    def _on_preset_save(self) -> None:
        if not self._manual_mode:
            return  # Save only stores a hand-built preset — the button is greyed out otherwise
        name, ok = QInputDialog.getText(self, tr("Save Manual Preset"), tr("Film stock name:"))
        name = name.strip()
        if not ok or not name or name in _BUILTIN_PRESETS:
            return
        self._update_settings_from_ui()  # capture the final slider + stepper values
        self._manual_mode = False  # leaving manual mode → the saved preset becomes the read-only selection
        self._save_current_as_preset(name)  # persist + reload + select + apply + re-gate
        self._push_light()
        self._apply_gating()
        self._set_status(tr("Saved preset “{name}”", name=name))

    def _save_current_as_preset(self, name: str, sensor_profile: str = "") -> None:
        self._update_settings_from_ui()
        s = self._settings
        # Bake the active recipe from settings, set either by calibration or by the manual-mode
        # steppers. A later scan reproduces it. Aperture is blank on a manual lens.
        self._presets.save(
            name,
            ScanlightPreset(
                r_level=s.r_level,
                g_level=s.g_level,
                b_level=s.b_level,
                w_level=s.w_level,
                shutter_r=s.shutter_r,
                shutter_g=s.shutter_g,
                shutter_b=s.shutter_b,
                shutter_ir=s.shutter_ir,
                infrared=s.infrared,
                iso=s.iso,
                aperture=s.aperture,
                single_capture=s.single_capture,
                blend_capture=s.blend_capture,
                sensor_profile=sensor_profile,
            ),
        )
        self._reload_presets(select=name)
        saved = self._presets.get(name)
        if saved is not None:
            self._apply_preset(saved)  # the saved recipe comes up as a selected preset, exposure live

    def _on_builtin_picked(self, name: str) -> None:
        """A built-in from the + menu: into the dropdown, kept there across sessions, and selected."""
        if name not in self._settings.adopted_presets:
            self._settings = replace(self._settings, adopted_presets=(*self._settings.adopted_presets, name))
            self._save_settings()
        self._reload_presets(select=name)
        self._on_preset_selected(self.preset_combo.currentIndex())

    def _on_preset_delete(self) -> None:
        name = self.preset_combo.currentData()
        if not name:
            return
        if name in _BUILTIN_PRESETS:
            self._settings = replace(self._settings, adopted_presets=tuple(n for n in self._settings.adopted_presets if n != name))
            self._save_settings()
            status = tr("Removed “{name}” from the list; it stays under + › Built-in Presets", name=tr(name))
        else:
            self._presets.delete(name)
            status = tr("Deleted preset “{name}”", name=name)
        self._reload_presets()
        self._on_preset_selected(0)  # its exposure lock no longer applies
        self._set_status(status)

    def _on_preset_new(self) -> None:
        """Open the dedicated calibration pop-up to make a new preset from the film base."""
        if self._manual_mode:
            self._set_manual_mode(False)  # calibrating supersedes a half-built manual preset
            self.preset_combo.blockSignals(True)
            self.preset_combo.setCurrentIndex(0)
            self.preset_combo.blockSignals(False)
        if self.lv_btn.isChecked():
            self.lv_btn.setChecked(False)  # stop the scan live-view (one SDK session)
        self._update_settings_from_ui()
        self._lv_target = self.calib_window.image
        self.calib_window.start()
        self._start_live_view_worker()  # live-view stream for the crosshair
        # The framing light is the calibration's own start point (REFERENCE_LEVELS), so the
        # crosshair is placed under the light the probe begins from, not under leftover RGB or
        # an arbitrary grey. Pushed DIRECTLY, leaving the shared sliders on the selected preset,
        # so cancelling restores the preset's own light. Calibration overwrites R/G/B on success.
        self.controller.set_scanlight_color(*REFERENCE_LEVELS, 0, self._settings.port)
        self._set_status(tr("Calibrating a new preset. See the pop-up."))

    def _settings_json(self) -> dict:
        """The live-view settings JSON the stream publishes (ISO/shutter/aperture options + current),
        or {} if the stream hasn't written it yet, or another process did: a simulator, a test or an
        earlier session, whose list would not match this body."""
        try:
            with open(default_settings_path()) as f:
                data = json.load(f)
        except (OSError, ValueError):
            return {}
        if not isinstance(data, dict):
            return {}
        pid = data.get("pid")
        if isinstance(pid, int) and pid != os.getpid():
            return {}
        return data

    def _current_setting_label(self, key: str, require_writable: bool = False) -> str:
        """The current label for a live camera setting (from the stream JSON), '' if unavailable.
        `require_writable` skips a read-only property — aperture on a manual lens isn't baked."""
        info = self._settings_json().get(key)
        if not isinstance(info, dict) or (require_writable and not info.get("writable", False)):
            return ""
        cur = info.get("cur")
        for o in info.get("options", []):
            if o.get("raw") == cur:
                return str(o.get("label", ""))
        return ""

    def _apply_active_preset_camera_settings(self) -> None:
        """Push the active RGB preset's baked exposure (shutter/ISO/aperture) to the body (no-op for
        white/built-in presets or no selection). Used when the scan live view comes up after a preset
        was picked."""
        name = self.preset_combo.currentData()
        if not name or name in _BUILTIN_PRESETS:
            return
        preset = self._presets.get(name)
        if preset is not None:
            self._apply_preset_camera_settings(preset)

    def _apply_preset_camera_settings(self, preset) -> None:
        """Set the body's shutter + ISO + aperture to the values baked into the RGB preset, so the
        scan matches the calibration and the framing brightness is deterministic: the dimmed framing
        light (see framing_levels) is sized against the preset's shutter, so a body left on some
        other speed would frame too dark or too bright. Shutter first — it dominates that brightness.
        Labels are resolved against the live options (a no-op if the value is absent, the body lacks
        the option, or no camera session is open to receive the write)."""
        data = self._settings_json()
        issued = 0
        for key, label in (("shutter", preset.shutter_r), ("iso", preset.iso), ("aperture", preset.aperture)):
            if not label:
                continue
            info = data.get(key)
            if not isinstance(info, dict):
                continue
            for o in info.get("options", []):
                if str(o.get("label", "")) == label:
                    self.controller.set_camera_setting(key, int(o["raw"]), str(o.get("label", "")))
                    issued += 1
                    break
        if issued:
            self._pending_exposure_writes += issued
            self._apply_gating()  # Scan greys out until the worker confirms every write

    @pyqtSlot(str)
    def _on_camera_setting_applied(self, _which: str) -> None:
        if self._pending_exposure_writes == 0:
            return  # a stepper write from manual/white mode, not one of the gated preset writes
        self._pending_exposure_writes -= 1
        if self._pending_exposure_writes == 0:
            self._apply_gating()

    def _available_shutters(self, info: dict | None = None, scanlight: bool = True) -> tuple[str, ...]:
        """The body's writable shutter labels (from the live-view settings JSON, or `info`, its
        shutter entry): the ladder calibration solves on. `scanlight` keeps it inside the span a
        PWM-lit capture meters on; without it, the body's whole ladder."""
        if info is None:
            info = self._settings_json().get("shutter") or {}
        if not info.get("writable", True):  # absent = unknown, so only an explicit read-only blocks
            # A body that reports the shutter read-only ignores every write, and the only symptom
            # is a read-back that never settles (issue #768). Publishing no ladder makes the caller
            # refuse instead of solving against speeds it cannot set.
            return ()
        labels = [str(o.get("label", "")).strip() for o in info.get("options", [])]
        return scan_ladder(labels) if scanlight else usable_ladder(tuple(labels))

    def _on_calibrate_new_preset(self, name: str) -> None:
        if self._scanning:
            self.calib_window.set_status(tr("A scan is running. Wait for it to finish."))
            return
        name = name.strip()
        if not name:
            self.calib_window.set_status(tr("Enter a film-stock name first"))
            return
        if name in _BUILTIN_PRESETS:
            self.calib_window.set_status(tr("“{name}” is a built-in preset; pick another name", name=name))
            return
        roi = self.calib_window.image.roi()
        if roi is None:
            self.calib_window.set_status(tr("Click the clear film base (crosshair) first"))
            return
        candidates = self._available_shutters()
        if not candidates:
            # Without the body's own ladder the only speeds we can name are the built-in ones,
            # spelled in one vendor's vocabulary. Another body ignores them instead of refusing,
            # which reads as "camera rejected it" (issue #768). Say what is actually wrong.
            self.calib_window.set_status(
                tr(
                    "This camera is not reporting settable shutter speeds. Set it to Manual (M), "
                    "make sure live view is running, then try again."
                )
            )
            return
        # Live view stays up: calibration captures within it, like a scan, so there is no
        # reconnect. _stop_calibration_live_view tears it down when the run ends.
        self._calibrating_preset = name
        self._apply_gating()  # a running calibration locks Scan / Retake
        self.calib_window.set_inputs_locked(True)  # freeze name / ROI / ISO / aperture while it meters
        self._update_settings_from_ui()
        from negpy.desktop.workers.capture_worker import CalibrationRequest

        s = self._settings
        self.calib_window.set_progress(0.0)
        # Phase 1: scale the fixed reference start point to the body's live ISO/aperture, so the
        # probe begins near target and needs fewer captures. Levels stay fixed and only the
        # shutter is corrected. A manual lens reads a blank aperture, so the correction is
        # ISO-only and the probe absorbs the rest.
        start_levels, start_shutter = normalize_start_point(
            self._current_setting_label("iso"),
            self._current_setting_label("aperture", require_writable=True),
            candidates=candidates,
        )
        self.controller.start_calibration(
            CalibrationRequest(
                roi=roi,
                output_folder=self.output.folder(),
                port=s.port,
                settle_s=_LED_SETTLE_S,
                shutter_candidates=candidates,
                start_levels=start_levels,
                start_shutter=start_shutter,
                single_capture=self.calib_window.capture_btn.currentIndex() == SINGLE_MODE,
                measure_sensor=self.calib_window.capture_btn.currentIndex() == BLEND_MODE and self.calib_window.wants_sensor_profile(),
            )
        )

    def _on_calib_window_closed(self) -> None:
        """Cancel: abort any in-progress calibration, stop the calib live-view, and route
        frames back to the scan pop-up."""
        if self._lv_target is self.calib_window.image:
            calibration_running = bool(self._calibrating_preset)
            if calibration_running:
                self.controller.cancel_capture()  # calibration runs in this live view → abort it cleanly
            self.controller.stop_live_view()
            self._lv_timer.stop()
            self._lv_target = self.lv_image
            # Keep the job marker until the worker acknowledges a terminal outcome. The shared
            # capture thread is still occupied, so re-enabling Scan here would queue another
            # frame behind work that has not stopped.
            if not calibration_running:
                self._calibrating_preset = ""
            self._apply_gating()
            self._push_light()
        self._maybe_release_camera_session(closing=self.calib_window)

    def _maybe_release_camera_session(self, *, closing=None) -> None:
        """Release the held PTP session once neither camera pop-up is open and nothing is mid-capture.

        Some bodies (Fuji) stay in tethered capture until the session exits; one held open hangs the next connect.
        `closing` names a window whose `closed` fired inside done(), where its isVisible() still reads True.
        """
        if self._suppress_camera_release:
            return  # a hand-off between the two pop-ups, not a real exit
        lv_open = self.lv_window.isVisible() and closing is not self.lv_window
        calib_open = self.calib_window.isVisible() and closing is not self.calib_window
        if lv_open or calib_open:
            return
        if self._scanning or self._calibrating_preset:
            return
        self.controller.close_camera_session()

    def _on_live_view_toggled(self, on: bool) -> None:
        if not on:
            self._meter_pending = False  # a stream closed before it streamed meters nothing
        if on and self.calib_window.isVisible() and not self._calibrating_preset:
            # A hand-off, not an exit. Closing calib_window here looks like the last camera
            # window going away, releases the session, and _start_live_view_worker() below then
            # reopens it at the cost of a reconnect.
            self._suppress_camera_release = True
            try:
                self.calib_window.close()  # only one live-view window at a time
            finally:
                self._suppress_camera_release = False
        if on:
            self._settings_loaded = False  # repopulate the camera-setting dropdowns
            self._update_settings_from_ui()
            self._start_live_view_worker()
            self._light_before_lv = self._light_lit
            self._push_light()  # white light on for focusing under Live View
            self.lv_window.show()
            self.lv_window.raise_()
            self._set_status(tr("Starting live view…"))
        else:
            self.controller.stop_live_view()
            self._lv_timer.stop()
            self._lv_target.set_loading(False)  # drop the buffering spinner
            self._reset_magnifier()
            self._metering = False
            self._lv_session += 1  # a probe still in flight reports to a stopped stream: dropped
            self.lv_window.hide()
            # Back to the state Live View found: on at the capture light, or off.
            self._push_light() if self._light_before_lv else self._on_light_off()
            self._set_status("")  # clear the "Live view running" line once the stream stops

    def _start_live_view_worker(self) -> None:
        """Spawn the live-view stream subprocess (shared by toggle-on and resume)."""
        # Blank the previous session's frame *before* the window is shown, so reopening live view
        # goes straight to black and the buffering spinner instead of flashing the stale image.
        # `_on_live_view_started` re-blanks and pins the mtime.
        self._lv_target.clear_frame()
        self.lv_window.set_histogram(None)  # the row follows the frame: empty until one lands
        self._lv_target.set_loading(True)  # buffering spinner until the first frame lands
        from negpy.desktop.workers.capture_worker import LiveViewRequest

        self.controller.start_live_view(LiveViewRequest())

    @pyqtSlot(str)
    def _on_live_view_started(self, jpeg_path: str) -> None:
        self._lv_jpeg_path = jpeg_path
        self._lv_polls = 0
        self._lv_frames_seen = 0
        self.lv_window.set_preview_available(True)  # restore the pane after a no-preview body
        # Blank the view and ignore the leftover JPEG from the previous session: pin
        # _lv_last_mtime to the stale file so only a *fresh* frame (newer mtime) is shown.
        self._lv_target.clear_frame()
        try:
            self._lv_last_mtime = os.stat(jpeg_path).st_mtime
        except OSError:
            self._lv_last_mtime = 0.0
        if self._lv_target is self.lv_image:  # scan cockpit (not the calibration pop-up)
            self.lv_window.show()
            self.lv_window.raise_()
            # The body may have drifted since a preset was picked with the stream down, because
            # the write lands only once a session is open. Re-assert the preset's exposure.
            self._apply_active_preset_camera_settings()
        self._magnifier_available = True
        self._reset_focus_meter()
        self._lv_timer.start()
        note = self._meter_note
        if self._scanning:
            return  # a session opened again under a scan: the scan's status stands
        scan_view = self._lv_target is self.lv_image  # the calibration stream shows no Meter line
        self._set_status(note[1] if note is not None and scan_view and note[0] == self._exposure_key() else tr("Live view running"))

    def _on_live_view_window_closed(self) -> None:
        if self.lv_btn.isChecked():
            self.lv_btn.setChecked(False)  # stops live view via _on_live_view_toggled(False)
        self._maybe_release_camera_session(closing=self.lv_window)

    def _keep_scan_windows_on_top(self, _title: str, _abortable: bool) -> None:
        """The batch progress popup shows itself with raise_() on every batch — including the
        per-frame "Hashing files" imports after a capture — which puts
        it over the live-view pop-up and reads as "wait here" mid-roll. Re-raise the operator's
        open scan windows one event-loop turn later (the popup's own raise_() runs first)."""
        for window in (self.lv_window, self.calib_window):
            if window.isVisible():
                QTimer.singleShot(0, window.raise_)

    def _refresh_live_view(self) -> None:
        if not self._lv_jpeg_path:
            return
        # Skip the decode and repaint when the preview thread has written no new frame since
        # the last poll. The poll runs a little faster than frames arrive.
        try:
            mtime = os.stat(self._lv_jpeg_path).st_mtime
        except OSError:
            mtime = 0.0
        if mtime and mtime == self._lv_last_mtime:
            return
        pixmap = QPixmap(self._lv_jpeg_path)
        if pixmap.isNull():
            self._lv_polls += 1
            if self._lv_polls == 50 and self._lv_frames_seen == 0:  # ~4s without a frame
                self._set_status(
                    tr(
                        "No live-view image. Is the camera in PC Remote mode? On macOS, a background app such as a cloud sync client can hold the camera; unplug it to free it."
                    )
                )
                self._lv_target.set_loading(False)  # stop the spinner; the hint explains why
            return
        self._lv_last_mtime = mtime
        self._lv_frames_seen += 1
        self._lv_target.set_frame(pixmap)  # scan pop-up or the calibration window
        if self._lv_target is self.lv_image:
            self.lv_window.set_focus(self._focus_meter.update(_gray_array(pixmap)))
            self._update_exposure_readouts(pixmap)
        if self._lv_frames_seen % 12 == 0:
            # About once a second: keep the ISO/shutter/aperture dropdowns fresh in whichever
            # pop-up is streaming. Gated to the scan window, this left the calibration pop-up's
            # ISO/aperture greyed out after camera idle, because the body reports them
            # non-writable for the first frames and nothing re-read the flag.
            # _refresh_camera_settings still skips the calib steppers while a run locks them.
            self._refresh_camera_settings()

    def _on_meter(self) -> None:
        """One RAW probe at the body's current exposure, under the light as lit. The reading
        lands in `_on_meter_finished`. Only while the stream runs."""
        if self._scanning or self._calibrating_preset or self._metering:
            return
        if not self.lv_btn.isChecked():
            # The probe shoots inside the stream: open it, and meter once the body's ladder is known.
            if self.lv_btn.isEnabled():
                self._meter_pending = True
                self._set_status(tr("Opening Live View to meter…"))
                self.lv_btn.setChecked(True)
            return
        # One read of the stream's JSON: the ladder, the probe's shutter and the labels the
        # reading is written back through all come from the same publish.
        info = self._settings_json().get("shutter") or {}
        # Under the Scanlight, shutters faster than 1/250 s integrate too few PWM pulses and are
        # excluded; camera-only scanning meters on the body's whole ladder.
        candidates = self._available_shutters(info, scanlight=self._rgb_mode)
        options = {str(o.get("label", "")): int(o["raw"]) for o in info.get("options", []) if "raw" in o}
        shutter = next((label for label, raw in options.items() if raw == info.get("cur")), "")
        if not candidates:
            self._set_status(tr("Meter: this body publishes no writable shutter"))
            return
        if shutter not in candidates:  # Bulb, a bad label, or past the ladder's span
            self._set_status(
                tr(
                    "Meter: set the shutter between {value} and {value1} first",
                    value=self._shutter_text(candidates[0]),
                    value1=self._shutter_text(candidates[-1]),
                )
            )
            return
        from negpy.desktop.workers.capture_worker import ExposureProbeRequest

        # The preset's medium, as the import reads it: an RGB capture imports as C-41, and AUTO
        # leaves the probe to the classifier. Camera-only scanning ignores the stored preset, as
        # its import does: the probe decides.
        if self._rgb_mode and not self._settings.white_mode:
            medium = "negative"
            # The probe meters the scan light, not the framing mix dimmed under it.
            self.controller.set_scanlight_color(
                int(self.r_slider.value()), int(self.g_slider.value()), int(self.b_slider.value()), 0, self._settings.port
            )
        elif self._rgb_mode:
            medium = {WhiteCaptureMode.BW: "negative", WhiteCaptureMode.C41: "negative", WhiteCaptureMode.E6: "positive"}.get(
                WhiteCaptureMode(self._settings.white_process_mode)
            )
        else:
            medium = None
        self._meter_raw = options
        self._raw_clip = None
        self._meter_note = None
        self._metering = True
        self._apply_gating()
        self._set_status(tr("Metering…"))
        self._meter_fastest = candidates[0]
        self.controller.start_exposure_probe(
            ExposureProbeRequest(
                shutter=shutter,
                shutter_candidates=candidates,
                medium=medium,
                session=self._lv_session,
                wb_decode=not (self._rgb_mode and not self._settings.white_mode),
            )
        )

    def _on_meter_finished(self, reading) -> None:
        """Write the metered shutter to the body as a counted exposure write, so Scan waits
        for the body's confirmation. A white-light or camera-only scan shoots at the body's
        shutter."""
        self._metering = False
        self._relight_after_meter()
        pinned = self._rgb_mode and not self._settings.white_mode  # the relight's echo must not replace the reading
        region = "thin end" if reading.medium == "negative" and reading.region == "highlights" else reading.region
        where = "{medium}, {region}{note}".format(
            medium={"negative": tr("negative"), "positive": tr("positive")}[reading.medium],
            region={"base": tr("base"), "highlights": tr("highlights"), "thin end": tr("thin end")}[region],
            note=tr(" (base unreadable)") if reading.ring_saturated else "",
        )
        level = f"{reading.measured / CLIP_CEILING:.0%}"
        label = reading.recommended
        raw = self._meter_raw.get(label) if label else None
        logger.info(
            "meter: probe at %s read %s of the ceiling%s, recommends %s",
            reading.shutter,
            level,
            " (clipped)" if reading.clipped else "",
            label,
        )
        if reading.measured < _METER_FLOOR * CLIP_CEILING:
            self._apply_gating()
            self._set_status(
                tr("Meter: {where} reads {level}, too dark to meter; check the light", where=where, level=level), pinned=pinned
            )
            return
        if label is None:
            self._apply_gating()
            limit = (
                tr("{fastest}, the fastest the Scanlight meters cleanly", fastest=self._shutter_text(self._meter_fastest))
                if self._rgb_mode
                else self._shutter_text(self._meter_fastest)
            )
            self._set_status(
                tr(
                    "Meter: {where} at {level} needs a shutter faster than {limit}; close the aperture or lower the ISO",
                    where=where,
                    level=level,
                    limit=limit,
                ),
                pinned=pinned,
            )
            return
        if raw is None:
            self._apply_gating()
            self._set_status(
                tr(
                    "Meter: {where} at {level}; {label} is not a step this body offers",
                    where=where,
                    level=level,
                    label=self._shutter_text(label),
                ),
                pinned=pinned,
            )
            return
        self.controller.set_camera_setting("shutter", raw, label)
        self._pending_exposure_writes += 1
        mask = raw_clip_mask(reading)
        if mask is not None:
            self._raw_clip = _RawClip(mask, self._exposure_key(shutter=raw), reading)
        index = self.lv_window.shutter_stepper.findData(raw)
        if index >= 0:
            self.lv_window.shutter_stepper.setCurrentIndex(index)
        note = (
            tr("; the preset scans at {label} until you pick it again", label=self._shutter_text(label))
            if self._adopt_metered_shutter(label, raw)
            else ""
        )
        self._exposure_chosen = not reading.clipped  # a clipped probe steps down and meters again
        self._apply_gating()
        if reading.clipped:
            self._set_status(
                tr(
                    "Meter: {where} clipped on {clipped_fraction:.1%} of the picture at {shutter}; set {label} ({stops:+.1f} st), meter again{note}",
                    where=where,
                    clipped_fraction=reading.clipped_fraction,
                    shutter=self._shutter_text(reading.shutter),
                    label=self._shutter_text(label),
                    stops=reading.stops,
                    note=note,
                ),
                pinned=pinned,
            )
        else:
            self._set_status(
                tr(
                    "Meter: {where} at {level} → {label} ({stops:+.1f} st){note}",
                    where=where,
                    level=level,
                    label=self._shutter_text(label),
                    stops=reading.stops,
                    note=note,
                ),
                pinned=pinned,
            )
        self._meter_note = (self._exposure_key(shutter=raw), self.lv_window.status.text())

    def _relight_after_meter(self) -> None:
        """The probe shot under the scan light; put the framing light back."""
        if self._rgb_mode and not self._settings.white_mode:
            self._push_light()

    def _adopt_metered_shutter(self, label: str, raw: int) -> bool:
        """Under an RGB recipe the metered shutter becomes the scan's, in place of the recipe's,
        until the preset is picked again. A manual preset's stepper takes it, and Save keeps it.
        True when a stored preset took the override."""
        if not self._rgb_mode or self._settings.white_mode:
            return False
        index = self.shutter_stepper.findData(raw) if (self._manual_mode or self._free_exposure) else -1
        if index >= 0:
            self.shutter_stepper.setCurrentIndex(index)
        else:
            self._show_lone(self.shutter_stepper, label)
        self._settings = replace(self._settings, shutter_r=label, shutter_g=label, shutter_b=label, shutter_w=label)
        return self._preset_selected() and not self._manual_mode

    @pyqtSlot(object)
    def _on_probe_finished(self, report) -> None:
        session, reading = report
        if session == self._lv_session:  # a stopped stream's probe writes nothing
            self._on_meter_finished(reading)

    @pyqtSlot(object)
    def _on_probe_failed(self, report) -> None:
        session, reason, camera_lost = report
        if session != self._lv_session:
            return  # a stopped stream's probe: its failure stops nothing
        if camera_lost:
            self._metering = False
            self._on_error(f"Meter: {reason}")  # the worker closed the camera; close the stream with it
        else:
            self._on_meter_failed(reason)

    def _on_meter_failed(self, reason: str) -> None:
        """The probe could not be decoded or metered; the stream and the session stand."""
        self._metering = False
        self._relight_after_meter()
        self._apply_gating()
        self._set_status(tr("Meter: {reason}", reason=reason), pinned=self._rgb_mode and not self._settings.white_mode)

    def _update_exposure_readouts(self, pixmap: QPixmap) -> None:
        """The histogram row and the zebras, from the frame on screen, only while either shows."""
        want_histogram = self.lv_window.histogram_btn.isChecked()
        want_zebra = self.lv_window.zebra_btn.isChecked()
        if not (want_histogram or want_zebra):
            return
        rgb = _rgb_array(pixmap)
        if want_histogram:
            self.lv_window.set_histogram(output_histogram(rgb))
        if want_zebra:
            highlights, blacks = clip_masks(rgb)
            raw = self._current_raw_clip(rgb)
            if raw is not None:
                highlights = raw.at(highlights.shape)
            self.lv_image.set_zebra(zebra_image(highlights, blacks, palette_for(self.controller.state.color_vision).pair))

    def _exposure_key(self, shutter: object = None) -> tuple:
        """What sets the RAW level apart from the film: the body's ISO, shutter and aperture and
        the light's levels. `shutter` stands in for the stepper's while a metered write is on its way."""
        lv, s = self.lv_window, self._settings
        return (
            lv.iso_stepper.currentData(),
            lv.shutter_stepper.currentData() if shutter is None else shutter,
            lv.aperture_stepper.currentData(),
            (self._rgb_mode, s.white_mode, s.r_level, s.g_level, s.b_level, s.w_level),
        )

    def _current_raw_clip(self, rgb: np.ndarray) -> "_RawClip | None":
        """The Meter probe's RAW clipping, while the frame on screen has the same exposure and the
        same picture (rank correlation against the first preview at the metered exposure). A film
        advance, reframe or magnifier hands the zebras back to the preview; a brighter one does not."""
        clip = self._raw_clip
        if clip is None or self._magnifier_on:
            return None
        if self._pending_exposure_writes:
            return clip  # the metered shutter is on its way; the stepper may still lag
        if self._exposure_key() != clip.exposure:
            return None
        thumb = ranked_thumb(gray_of(rgb))
        if clip.reference is None:
            # The first preview at the metered exposure must frame the RAW the probe read, or
            # the map would land on the wrong pixels: drop it and say why.
            reason = framing_mismatch(clip.reading, rgb)
            if reason is not None:
                self._raw_clip = None
                # Appended, so the Meter's own reading stays on the line.
                self._set_status(tr("{status} · RAW zebras off: {reason}", status=self.lv_window.status.text(), reason=reason).lstrip(" ·"))
                return None
            clip.reference = thumb
            return clip
        return clip if float(np.mean(thumb * clip.reference)) >= _SAME_PICTURE else None

    def _relight_after_capture(self) -> None:
        """Push the framing light back after a scan, which ends with the Scanlight off (the
        capture service turns it off in its finally). Only while Live View streams, or when
        Keep Light On asks for it to frame the next shot on the camera's screen."""
        if self.lv_btn.isChecked() or self._settings.keep_light_on:
            self._push_light()
        else:
            self._show_light(False)

    def _on_keep_light_toggled(self, on: bool) -> None:
        self._settings = replace(self._settings, keep_light_on=on)
        self._save_settings()

    def _on_film_transport_changed(self, _index: int) -> None:
        self._settings = replace(self._settings, film_transport=self.film_choice.currentData())
        self.strip_flat_btn.setVisible(self._settings.film_transport == "strip")
        self._save_settings()

    def _on_strip_flat_toggled(self, on: bool) -> None:
        self._settings = replace(self._settings, strip_flat=on)
        self._save_settings()

    @pyqtSlot(str)
    def _on_live_view_unsupported(self, reason: str) -> None:
        """No stream was started because the body advertises none (issue #621). Not an error:
        the scan window stays open and usable with the preview pane replaced by the reason,
        since it holds the only Scan button. Calibration is gated separately in _apply_gating."""
        self._camera_has_preview = False
        self._lv_timer.stop()
        self._lv_target.set_loading(False)  # nothing is buffering; the spinner would lie
        self.lv_window.set_preview_available(False, reason)
        if self._calibrating_preset:
            # The stream died mid-run (a Fujifilm giving up its preview, issue #658). The ROI is
            # placed and metering needs only stills, so let the run finish instead of cancelling
            # work that is about to succeed. The window reports why the image froze.
            self.calib_window.set_status(tr("{reason} The calibration continues without the preview.", reason=reason))
            self._apply_gating()
            return
        if self.calib_window.isVisible():
            self.calib_window.close()  # calibration cannot aim at the base without a stream
        # The refusal published the settings JSON on its way out, normally the preview loop's
        # job. Do what _on_live_view_started would have: fill the exposure steppers from it, then
        # put the selected preset's exposure on the body. Without this the steppers stay empty
        # and the preset is applied only per shot, inside the capture.
        self._settings_loaded = False
        self._refresh_camera_settings()
        self._apply_active_preset_camera_settings()
        self._set_status(reason, pinned=True)
        self._apply_gating()

    @pyqtSlot(str)
    def _on_live_view_failed(self, reason: str) -> None:
        """The preview thread died after its retries and the session was dropped (issue #617:
        the GFX50S II times out with [-110] three times) — without this, whichever pop-up was
        streaming spins on "loading live view" forever. Covers the scan window and the idle
        calibration window (which streams for crosshair placement before a run and as the
        exposure-abort retry surface); a death during a *running* calibration is left to that
        run's own capture error. Both pop-ups close and the same pinned panel warning names
        the reason — reopening is the retry."""
        if self._calibrating_preset:
            return
        if self.lv_btn.isChecked():
            self.lv_btn.setChecked(False)  # full teardown via _on_live_view_toggled(False)
        elif self.calib_window.isVisible():
            self.calib_window.close()  # its closed-handler stops the calib stream + routes the session
        else:
            return
        self._set_status(
            tr(
                "Live view failed: the camera stopped answering ({reason}). Reconnect or power-cycle the camera, then start Live View again.",
                reason=reason,
            ),
            pinned=True,
        )

    def _stop_calibration_live_view(self) -> None:
        """Tear down the live view a calibration captured inside (Step-1-style, no reconnect)
        once it's done or failed — restores the pre-migration state: LV off, re-enable Scan to
        continue. The calibration window's stream isn't tied to the Scan button, so no gate."""
        self.controller.stop_live_view()
        self._lv_timer.stop()
        self._lv_target.set_loading(False)
        self._reset_magnifier()

    def _reset_magnifier(self) -> None:
        """Forget the magnifier state when the stream stops (the camera resets it too)."""
        self._magnifier_on = False
        self._magnifier_seen = False
        self._focus_settle_timer.stop()

    def _track_magnifier(self, on: bool) -> None:
        """Follow the body's published magnifier state. A change from any cause restarts the
        focus peak and realigns the click toggle; a click's own echo is no change."""
        if on == self._magnifier_seen:
            return
        self._magnifier_seen = on
        self._magnifier_on = on
        self._reset_focus_meter()

    def _reset_focus_meter(self) -> None:
        self._focus_meter.reset()
        self.lv_window.set_focus(None)

    @pyqtSlot(str)
    def _on_magnifier_unavailable(self, reason: str) -> None:
        self._magnifier_available = False
        self._magnifier_on = False
        self._focus_settle_timer.stop()
        self._set_status(reason)

    def _on_magnifier_click(self, fx: float, fy: float) -> None:
        """Click the live view to magnify at that spot; click again for the full frame.
        Only while the stream is running."""
        if not self.lv_btn.isChecked():
            return
        self._reset_focus_meter()
        if not self._magnifier_available:
            return
        self._focus_settle_timer.start()
        if self._magnifier_on:
            self._on_magnifier_off()
            return
        x = max(0, min(639, round(fx * 640)))  # 640×480 grid → valid indices 0..639 / 0..479
        y = max(0, min(479, round(fy * 480)))
        self.controller.set_focus_magnifier_pos(x, y)
        self._magnifier_on = self._magnifier_seen = True

    def _on_magnifier_off(self) -> None:
        """Back to the full frame."""
        if self._magnifier_on:
            self.controller.set_focus_magnifier(False)
            self._magnifier_on = self._magnifier_seen = False
            self._set_status(tr("Full frame. Click the image to magnify."))

    def _on_camera_setting(self, which: str, combo) -> None:
        raw = combo.currentData()
        if raw is not None:
            # Buffer the latest value and write once the user pauses, so rapid stepping does not
            # queue a slow verified write per intermediate step.
            self._cam_pending[which] = (int(raw), combo.current_label())
            self._cam_setting_debounce.start()

    def _flush_camera_settings(self) -> None:
        """Apply the buffered ISO/shutter/aperture changes — one verified write per setting."""
        pending, self._cam_pending = self._cam_pending, {}
        for which, (raw, label) in pending.items():
            self.controller.set_camera_setting(which, raw, label)

    def _refresh_camera_settings(self) -> None:
        """Poll the stream's settings JSON → refresh the ISO/Shutter/aperture steppers in both the
        live-view and the calibration pop-up (the calibration one carries no shutter — the
        calibration solves that; it does carry ISO + aperture, which the base is metered at)."""
        # A file this process wrote for an earlier camera must not fill the steppers after an unplug.
        data = self._settings_json() if self._camera_verified else {}
        self._set_pixel_shift_counts(data.get("pixel_shift"))
        if not data:
            return
        magnifier = data.get("magnifier")
        if isinstance(magnifier, dict):
            self._track_magnifier(bool(magnifier.get("on")))
        steppers = {
            "iso": [self.lv_window.iso_stepper],
            "shutter": [self.lv_window.shutter_stepper],
            "aperture": [self.lv_window.aperture_stepper],
        }
        # The calibration pop-up's ISO/aperture are frozen while it meters at them
        # (set_inputs_locked), so mirror the body onto them only when no calibration is running.
        # Otherwise the refresh re-enables the disabled steppers mid-run.
        if not self._calibrating_preset:
            steppers["iso"].append(self.calib_window.iso_stepper)
            steppers["aperture"].append(self.calib_window.aperture_stepper)
        # With the exposure editable, the sidebar steppers mirror the body like the Live View's, so
        # a step on either surface shows on both; a just-stepped stepper refuses the refresh until
        # its write has landed.
        include_sidebar = self._manual_mode or self._free_exposure
        if include_sidebar:
            steppers["iso"].append(self.iso_stepper)
            steppers["shutter"].append(self.shutter_stepper)
            steppers["aperture"].append(self.aperture_stepper)
        for key, group in steppers.items():
            info = data.get(key)
            for stepper in group:
                self._apply_setting_to_stepper(stepper, info)
        self._refresh_ir_shutter(data.get("shutter"))
        self._settings_loaded = True
        note = self._meter_note
        if note is not None and not self._pending_exposure_writes and note[0] != self._exposure_key():
            # The body left the metered exposure, so the kept Meter line is no reading of it.
            self._meter_note = None
            if self.lv_window.status.text() == note[1]:
                self._set_status(tr("Live view running") if self.lv_btn.isChecked() else "")
        if self._meter_pending and self.lv_btn.isChecked():
            self._meter_pending = False
            self._on_meter()
        if include_sidebar and self._manual_populate_pending:
            self._manual_populate_pending = False
            self._update_settings_from_ui()  # seed settings from the freshly filled steppers

    def _apply_setting_to_stepper(self, stepper, info) -> None:
        """Reflect one property's value + options onto a ‹ value › stepper (both pop-ups share it)."""
        if not info:  # property unavailable (e.g. aperture on a manual lens)
            stepper.setEnabled(False)
            if not self._settings_loaded:
                stepper.blockSignals(True)
                stepper.clear()
                stepper.addItem(tr("—"), None)
                stepper.blockSignals(False)
            return
        stepper.setEnabled(bool(info.get("writable", False)))
        if stepper.stepping():
            return  # don't snap the value back while the user is stepping
        options = info.get("options", [])
        if not self._settings_loaded or stepper.count() != len(options):
            stepper.blockSignals(True)
            stepper.clear()
            for o in options:
                stepper.addItem(o["label"], o["raw"])
            stepper.blockSignals(False)
        idx = stepper.findData(info.get("cur"))
        if idx >= 0 and idx != stepper.currentIndex():
            stepper.blockSignals(True)
            stepper.setCurrentIndex(idx)
            stepper.blockSignals(False)

    def _set_pixel_shift_counts(self, counts) -> None:
        """The body's published Pixel Shift set sizes: None, a list, or a missing key read as None."""
        self._pixel_shift_counts = tuple(int(c) for c in counts) if isinstance(counts, list) else None
        self._refresh_pixel_shift()

    def _pixel_shift(self) -> int:
        """Frames per exposure the next scan shoots: the saved set size while the body offers it, else 1."""
        offered = self._pixel_shift_counts or ()
        return self._settings.pixel_shift if self._settings.pixel_shift in offered and not self._blend_active() else 1

    def _refresh_pixel_shift(self) -> None:
        """Show the Pixel Shift choice on both surfaces with the body's set sizes, grayed while it cannot shoot one."""
        counts = self._pixel_shift_counts
        blend = self._blend_active()
        value = self._pixel_shift()
        for choice in (self.pixel_shift_choice, self.lv_window.pixel_shift_choice):
            choice.blockSignals(True)
            choice.setCurrentIndex(choice.findData(value))
            choice.blockSignals(False)
            for i, size in enumerate(PIXEL_SHIFT_SETS):
                choice.set_choice_enabled(i, size == 1 or size in (counts or ()))
            choice.setEnabled(bool(counts) and not blend and not self._scanning)  # one setting for a whole frame
            if not counts:
                why = tr("Turn on Pixel Shift Multi Shooting on the camera to use it.")
            elif blend:
                why = tr("Blend shoots one long exposure, so it cannot take a Pixel Shift set.")
            else:
                why = choice.plain_tooltip
            choice.setToolTip(wrap_tooltip(why))
        self.pixel_shift_row.setVisible(counts is not None)
        self.lv_window.pixel_shift_col.setVisible(counts is not None)
        self.pixel_shift_rail.setVisible(value > 1)

    def pick_pixel_shift(self, size: int) -> None:
        """Pick a set size by shortcut, when the choice is in view and offers it."""
        choice = self.pixel_shift_choice
        if not choice.isHidden() and choice.isEnabled() and (size == 1 or size in (self._pixel_shift_counts or ())):
            self._on_pixel_shift_picked(size)

    def _on_pixel_shift_picked(self, size: int) -> None:
        self._settings = replace(self._settings, pixel_shift=size)
        self._save_settings()
        self._refresh_pixel_shift()

    def _on_keep_shift_toggled(self, on: bool) -> None:
        self._settings = replace(self._settings, keep_shift_frames=on)
        self._save_settings()

    def _refresh_ir_shutter(self, info) -> None:
        """The IR stepper offers the body's shutter choices and holds the saved IR shutter: a
        setting of its own, never a mirror of the body. With none saved it shows the body's."""
        stepper = self.ir_shutter_stepper
        if not info or stepper.stepping():
            return
        stepper.setEnabled(bool(info.get("writable", False)))
        options = info.get("options", [])
        if stepper.count() != len(options):
            stepper.blockSignals(True)
            stepper.clear()
            for o in options:
                stepper.addItem(o["label"], o["raw"])
            stepper.blockSignals(False)
        if not self._select_ir_shutter():
            idx = stepper.findData(info.get("cur"))
            if idx >= 0:
                stepper.setCurrentIndex(idx)

    def _select_ir_shutter(self) -> bool:
        """Point the IR stepper at the saved IR shutter; False when none is saved or offered."""
        idx = self.ir_shutter_stepper.find_label(self._settings.shutter_ir) if self._settings.shutter_ir else -1
        if idx >= 0:
            self.ir_shutter_stepper.setCurrentIndex(idx)
        return idx >= 0

    def _on_ir_toggled(self, on: bool) -> None:
        self._set_infrared(on)
        self._save_settings()
        self._refresh_preset_hint()
        self._apply_gating()

    @pyqtSlot(str)
    def _on_channels_changed(self, letter: str) -> None:
        """A Live View channel toggle moved: IR is the Infrared setting; R, G and B pick what Retake shoots."""
        if letter == "IR":
            self._on_ir_toggled(self.lv_window.channel_btns["IR"].isChecked())
            return
        self._apply_gating()

    def _set_infrared(self, on: bool) -> None:
        """The infrared choice onto the setting and both of its toggles, the card's and Live View's."""
        self._settings = replace(self._settings, infrared=on)
        for toggle in (self.ir_toggle, self.lv_window.channel_btns["IR"]):
            toggle.blockSignals(True)
            toggle.setChecked(on)
            toggle.blockSignals(False)

    def _apply_builtin_trichrome(self) -> None:
        """Red, green and blue at full power, at the body's own exposure: the meter sets the shutter."""
        for slider, value in ((self.r_slider, 255), (self.g_slider, 255), (self.b_slider, 255), (self.w_slider, 0)):
            self._set_slider(slider, value)
        self._show_lone(self.shutter_stepper, "")
        self._set_capture_mode(False, self._settings.blend_capture)  # Blend or not stays the operator's pick
        self._settings = replace(self._settings, white_mode=False, shutter_r="", shutter_g="", shutter_b="", shutter_w="")
        self._apply_preset_exposure("", "")
        # The exposure is the operator's: the steppers fill from the body once, then drive it.
        self._free_exposure = True
        self._settings_loaded = False
        self._manual_populate_pending = True
        self._refresh_camera_settings()

    def _on_ir_shutter_changed(self) -> None:
        self._settings = replace(self._settings, shutter_ir=self._stepper_label(self.ir_shutter_stepper))
        self._save_settings()

    @pyqtSlot(float, str)
    def _on_calibration_progress(self, frac: float, msg: str) -> None:
        if self._calibrating_preset:
            self.calib_window.set_progress(frac)
            self.calib_window.set_status(msg)
        else:
            self.status_strip.set_progress(tr("Calibrating… %p%"), frac)
            self._set_status(msg)

    @pyqtSlot(object)
    def _on_calibration_finished(self, result) -> None:
        self.status_strip.stop_progress()
        self._manual_mode = False  # a calibrated preset is read-only, never left in manual-edit mode
        levels, shutters = result.levels, result.shutters
        self.r_slider.setValue(int(levels[0]))
        self.g_slider.setValue(int(levels[1]))
        self.b_slider.setValue(int(levels[2]))
        self._light_debounce.start()  # setValue does not emit, and the new levels must reach the light
        # An RGB preset means the white LED is off. Without this the W slider keeps a prior white
        # preset's 255, which _update_settings_from_ui bakes into the saved preset.
        self._set_slider(self.w_slider, 0)
        shutter = shutters[0]  # one shared shutter (all three are equal)
        self._show_lone(self.shutter_stepper, shutter)
        self._set_capture_mode(result.single_capture, self.calib_window.capture_btn.currentIndex() == BLEND_MODE)
        self._settings = replace(
            self._settings, white_mode=False, shutter_r=shutter, shutter_g=shutter, shutter_b=shutter, shutter_w=shutter
        )
        # The body sits at the metered ISO/aperture, so capture them: the preset bakes them and
        # later forces them, and the fields show them read-only.
        self._apply_preset_exposure(self._current_setting_label("iso"), self._current_setting_label("aperture", require_writable=True))
        self._update_settings_from_ui()
        self._save_settings()
        # A finished run is on target on every channel, since anything else aborts via
        # _on_calibration_exposure before a result exists, and it always carries its preset name:
        # the flow refuses to start without one. The guard remains because saving under an empty
        # name would write a nameless preset into the store.
        if self._calibrating_preset:
            name = self._calibrating_preset
            self._calibrating_preset = ""
            status = tr("Saved preset “{name}”", name=name)
            sensor_profile = ""
            if self.calib_window.wants_sensor_profile():
                if result.sensor_matrix is not None:
                    SensorProfiles.save(name, list(result.sensor_matrix))
                    sensor_profile = name
                    self._reload_blend_sensor_profiles()  # the gate reads the new profile from this list
                    status = tr("Saved preset “{name}” and its sensor crosstalk profile", name=name)
                else:
                    status = tr(
                        "Saved preset “{name}”, with no sensor crosstalk profile: the probe exposures were too dim to measure one",
                        name=name,
                    )
            self._save_current_as_preset(name, sensor_profile)
            self._lv_target = self.lv_image
            self.calib_window.hide()
            # Pinned: the slider writes above armed the light debounce, whose light_set echo lands
            # right after this line. Without the pin it replaced this outcome before anyone could
            # read it.
            self._set_status(status, pinned=True)
        self._stop_calibration_live_view()  # calibration ran inside live view → tear it down

    @pyqtSlot(str)
    def _on_calibration_exposure(self, status: str) -> None:
        """The solver proved the exposure target unreachable ("over"/"under") and aborted — no
        preset exists. The calibration window stays a LIVE retry surface: unlike the cancel/error
        terminal, the live view keeps streaming into it (steppers keep mirroring the body, the ROI
        sits on a live frame) and the framing light is re-lit — the service switched the Scanlight
        off on its way out, and a black window here read as a crash on the rig. The user adjusts
        the aperture and recalibrates right there; the same advice lands in a pop-up."""
        name = self._calibrating_preset  # read before clearing (the pop-up names the preset)
        self._calibrating_preset = ""
        label, _cause, fix = _EXPOSURE_WARNINGS.get(status, _EXPOSURE_WARNINGS["over"])
        self.calib_window.set_inputs_locked(False)  # re-enable name / ROI / ISO / aperture for the retry
        self.calib_window.set_status(tr("{value}: {value1}", value=label, value1=fix))
        self.calib_window.progress.setVisible(False)
        self._apply_gating()  # re-enable Scan — the capture thread is free again
        self.controller.set_scanlight_color(*REFERENCE_LEVELS, 0, self._settings.port)  # re-light for framing
        self._show_exposure_warning(name, status)

    def _show_exposure_warning(self, name: str, status: str) -> None:
        """The abort reason as a pop-up. The calibration window shows the same advice, but a run
        that ends without a preset deserves an unmissable surface. Non-blocking (show, not exec):
        the teardown behind it continues, and the pop-up is replaced on the next calibration."""
        label, cause, fix = _EXPOSURE_WARNINGS.get(status, _EXPOSURE_WARNINGS["over"])
        if self._exposure_popup is not None:
            self._exposure_popup.close()
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(tr("Calibration Stopped"))
        box.setText(tr("“{name}” was not saved: the film base is {label}.", name=name, label=label))
        box.setInformativeText(f"{cause} {fix[0].upper()}{fix[1:]}.")
        box.show()
        self._exposure_popup = box

    def _on_scan(self) -> None:
        if self._scanning:
            self.controller.cancel_capture()
            return
        self._start_capture(retake=False)

    def _on_light_scan_button(self) -> None:
        """The Lento Dock's S button works as Scan: it starts a scan, or stops one."""
        if self.scan_btn.isEnabled():
            self._on_scan()
        else:
            logger.info("S button ignored: Scan is not ready (%s)", self.scan_btn.toolTip())

    def _on_retake(self) -> None:
        if not self._scanning:
            self._start_capture(retake=True)

    def _last_frame_number(self, folder: str, roll: str) -> int:
        """Highest existing Frame### for `roll` in `folder` (0 if none / unreadable).

        The folder is the source of truth for numbering — a fresh scan takes the next
        number, a retake re-uses this one. Matches the capture filename
        `{roll}_Frame{n:03d}[_R/_G/_B].<raw>`, so the R/G/B triplet counts as one frame.
        """
        pat = re.compile(re.escape(roll) + r"_Frame(\d+)", re.IGNORECASE)
        hi = 0
        try:
            for name in os.listdir(folder):
                m = pat.match(name)
                if m:
                    hi = max(hi, int(m.group(1)))
        except OSError:
            return 0
        return hi

    def _shutter_text(self, label: str) -> str:
        """A shutter label for a message, as the steppers show it."""
        return shutter_display(label, self._shutter_labels())

    def _shutter_labels(self) -> tuple[str, ...]:
        """Every shutter label the body publishes, the slow end included."""
        info = self._settings_json().get("shutter") or {}
        return tuple(str(o.get("label", "")) for o in info.get("options", []))

    def _scan_uses_camera_exposure(self) -> bool:
        """The scan shoots at the body's shutter: no preset or Meter reading supplies one."""
        s = self._settings
        if not self._rgb_mode:
            return True
        return not (s.shutter_w if s.white_mode else s.shutter_r)

    def _start_capture(self, retake: bool) -> None:
        if self._calibrating_preset:
            # Both ride one worker thread, so this would only queue, then fire with the exposure
            # the calibration is replacing.
            self._set_status(tr("A calibration is running. Wait for it to finish."))
            return
        if self._scanning:
            return  # already capturing; a second click must not queue another frame
        output_folder = self.output.folder()
        if not output_folder:
            self.output.browse()
            output_folder = self.output.folder()
            if not output_folder:
                return
        if not (os.path.isabs(output_folder) and os.path.isdir(output_folder)):
            # Belt for a folder that vanished after gating last ran, or that was typed invalid.
            # Without this, makedirs resolves it against the app's working directory and the scan
            # lands somewhere the operator will never look.
            self._set_status(tr("Output folder does not exist: {output_folder}", output_folder=output_folder))
            self._apply_gating()  # greys Scan and repeats the reason in the gate hint
            return

        roll = self.output.roll_name()
        if roll is None:
            self._set_status(tr('Roll name must be a single safe name (not "." or "..", and no path separators).'))
            return
        if not self.output.folder_is_roll():
            self.output.set_roll_text(roll)

        # Capture happens *inside* the live-view session, because the body grants one PTP claim.
        # The preview pauses for the shot and resumes, with no teardown and no reconnect.
        self._update_settings_from_ui()
        self._save_settings()
        if self._scan_uses_camera_exposure() and not self._exposure_chosen:
            if not confirm_unmetered_scan(self, self.controller.session.repo):
                return
            self._exposure_chosen = True  # asked once per camera connection

        from negpy.desktop.workers.capture_worker import CaptureRequest

        s = self._settings
        roll_folder = self.output.target_folder() or output_folder
        # Frame numbers come from the roll's folder, with no manual field: a fresh scan takes the
        # next free number and a retake overwrites the last one. The service creates the subfolder
        # before writing.
        last = self._last_frame_number(roll_folder, roll)
        frame_number = max(1, last if retake else last + 1)
        rgb = self._rgb_mode
        single = rgb and not s.white_mode and s.single_capture
        preset = (
            self._presets.get(self.preset_combo.currentData()) if single and self._preset_selected() and not self._manual_mode else None
        )
        blend = self._blend_active()
        triplet = self._triplet_active()
        # Scan shoots the whole triplet; Retake shoots the exposures checked in Live View.
        channels = self.lv_window.selected_rgb() if triplet and retake else ("R", "G", "B")
        if triplet and retake and not channels and not (s.infrared and self._light_has_ir):
            self._set_status(tr("Select an exposure to shoot again in Live View: R, G, B or IR"))
            return
        shutter_ir = s.shutter_ir
        offered = self._shutter_labels()
        if shutter_ir and offered and shutter_ir not in offered:
            self._set_status(
                tr(
                    "IR Shutter {shutter} is not a step this camera offers; the infrared frame shoots at the camera's shutter",
                    shutter=self._shutter_text(shutter_ir),
                )
            )
            shutter_ir = ""
        dock = rgb and self._light_moves_film
        req = CaptureRequest(
            roll_name=roll,
            frame_number=frame_number,
            output_folder=roll_folder,
            levels=(s.r_level, s.g_level, s.b_level),
            settle_s=_LED_SETTLE_S,
            inter_exposure_delay_s=s.inter_exposure_delay_ms / 1000.0,
            port=s.port,
            # Normal mode has no calibrated shutter or white level: the operator sets the exposure
            # with the live-view steppers, so leave the shutter blank and the camera keeps its own.
            shutters=(s.shutter_r, s.shutter_g, s.shutter_b) if rgb else ("", "", ""),
            white_mode=s.white_mode if rgb else False,
            w_level=s.w_level,
            shutter_w=s.shutter_w,
            white_process_mode=s.white_process_mode,
            is_retake=retake,
            rgb_mode=rgb,
            # Only the RGB triplet forces the preset's ISO/aperture. White-light and normal
            # scanning leave the body free, since the operator sets those in the live view.
            iso=s.iso if rgb and not s.white_mode else "",
            aperture=s.aperture if rgb and not s.white_mode else "",
            as_roll=self.output.as_roll(),
            single_capture=single,
            blend_capture=blend,
            bulb_release=s.bulb_release,
            sensor_profile=self._blend_profile() if blend else (preset.sensor_profile if preset is not None else ""),
            channels=channels,
            shutter_ir=shutter_ir,
            infrared=s.infrared and rgb and self._light_has_ir,
            capture_delay_s=s.capture_delay_s,
            end_light=(self._framing_light() or (0, 0, 0, 0)) if self.lv_btn.isChecked() or s.keep_light_on else (0, 0, 0, 0),
            advance_film=dock and s.film_transport == "next",
            whole_strip=dock and s.film_transport == "strip" and not retake,
            strip_flat=dock and s.film_transport == "strip" and s.strip_flat and not retake,
            shutter_ladder=self._shutter_labels(),
            pixel_shift=self._pixel_shift(),
            pixel_shift_saved=1 if self._blend_active() else s.pixel_shift,
            keep_shift_frames=s.keep_shift_frames,
        )
        self._capturing = tuple(channels) + (("IR",) if req.infrared else ()) if triplet else ()
        self._strip_running = req.whole_strip
        self.set_scanning(True)
        if triplet and channels == ("R", "G", "B"):
            # Triplet progress arrives only after each channel, so the bar shows at 0% at once.
            # A single-exposure capture emits no progress, so it gets no bar.
            self.lv_window.set_progress(0.0)
        self.controller.start_capture(req)

    @pyqtSlot(float)
    def _on_progress(self, progress: float) -> None:
        self.status_strip.set_progress(_CAPTURE_BAR, progress)
        self.lv_window.set_progress(progress)

    def _on_lv_capture_delay(self, seconds: float) -> None:
        self.capture_delay_slider.setValue(seconds)  # emits nothing, so the settings write is explicit
        self._update_settings_from_ui()

    @pyqtSlot(int)
    def _on_countdown(self, seconds: int) -> None:
        # The strip shows its bar, not messages, while a scan runs, so the countdown is a bar too.
        text = tr("Capturing in {seconds} s…", seconds=seconds) if seconds > 0 else tr("Capturing…")
        self.lv_window.set_status(text)
        if seconds > 0:
            self.status_strip.set_progress_indeterminate(text)
        else:
            self.status_strip.start_progress(_CAPTURE_BAR)

    @pyqtSlot(str)
    def _on_channel(self, letter: str) -> None:
        self.lv_window.set_channel(letter)

    @pyqtSlot(list)
    def _on_finished(self, paths: list) -> None:
        shot = self._capturing
        frame = paths[0].split("_Frame")[-1][:3] if paths else ""
        if self._strip_running:  # the strip goes on: Scan stays Stop until the strip ends
            self.lv_window.flash_captured(frame)
            self._set_status(tr("Captured frame {frame}. Inverting in NegPy…", frame=frame))
            return
        self.set_scanning(False)
        self.lv_window.flash_captured(frame)
        whole = not shot or shot[:3] == ("R", "G", "B")
        self._set_status(
            tr("Captured frame {frame}. Inverting in NegPy…", frame=frame)
            if whole
            else tr("Captured the {channels} exposure of frame {frame}", channels=" + ".join(shot), frame=frame)
        )
        self._relight_after_capture()

    @pyqtSlot(int, bool)
    def _on_strip_finished(self, scanned: int, at_end: bool) -> None:
        self._strip_running = False
        self.set_scanning(False)
        self.lv_window.clear_progress()
        self._set_status(
            tr("Scanned the strip: {frames}. Insert the next strip.", frames=count_of(scanned, "frame"))
            if at_end
            else tr("The strip stopped after {frames}. Move the film, then click Scan.", frames=count_of(scanned, "frame"))
        )
        self._relight_after_capture()

    def _on_clipped(self, path: str, share: float) -> None:
        frame = path.split("_Frame")[-1][:3]
        self._set_status(
            tr("Frame {frame} clipped on {share:.0%} of the picture. Lower the exposure, then click Retake.", frame=frame, share=share),
            pinned=True,
        )

    @pyqtSlot()
    def _on_cancelled(self) -> None:
        self._strip_running = False
        self.set_scanning(False)
        self.lv_window.clear_progress()
        if self._calibrating_preset:
            self._finish_calibration_terminal(tr("Calibration canceled"))
            self._set_status(tr("Calibration canceled"))
            return
        self._set_status(tr("Capture canceled"))
        self._relight_after_capture()

    def _finish_calibration_terminal(self, status: str) -> None:
        """Restore the scan UI after calibration stops without producing a preset."""
        self._calibrating_preset = ""
        self.calib_window.set_inputs_locked(False)  # re-enable name / ROI / ISO / aperture for a retry
        self.calib_window.set_status(status)
        self.calib_window.progress.setVisible(False)
        self._lv_target = self.lv_image
        self._stop_calibration_live_view()
        self._apply_gating()
        self._maybe_release_camera_session()  # covers a calibration that was still running when its window closed

    @pyqtSlot(str)
    def _on_frame_fault(self, msg: str) -> None:
        """A frame failed and the camera still answers: report it and keep Live View."""
        self._on_error(msg, session_lost=False)

    @pyqtSlot(str)
    def _on_error(self, msg: str, session_lost: bool = True) -> None:
        # Only a failed capture re-lights: a failed light write also lands here, and re-lighting
        # on it would retry the dead light in a loop.
        was_scanning = self._scanning
        self._strip_running = False
        self.set_scanning(False)
        self.lv_window.clear_progress()
        if self._calibrating_preset:
            # New-preset calibration failed: report in the pop-up, drop back to the scan target.
            self._finish_calibration_terminal(tr("Calibration failed: {msg}", msg=msg))
        else:
            if session_lost and self.lv_btn.isChecked():
                # CaptureWorker discards its camera session on errors, so close the frozen
                # preview. The operator can reopen it to establish a fresh session.
                self.lv_btn.setChecked(False)
            self._set_status(tr("Error: {msg}", msg=msg))
            if was_scanning and not session_lost:
                self._relight_after_capture()  # Live View still streams and frames the next try
            elif was_scanning and self._settings.keep_light_on:
                self._push_light()
            elif was_scanning:
                self._show_light(False)

    @pyqtSlot(str)
    def _on_status(self, msg: str) -> None:
        self._set_status(msg)

    def _set_status(self, text: str, *, pinned: bool = False) -> None:
        """Show a status line on the panel and mirror it into the live-view pop-up.

        `pinned` marks a message the user must not miss (the calibration outcome, possibly carrying
        the over/under aperture advice): the ambient light echo (_on_light_set) declines to replace
        it. Any other write — every one of them user-driven — replaces and unpins as usual."""
        self._status_pinned = pinned and bool(text)
        self.status_strip.set_message(text)
        self.lv_window.set_status(text)

    def _set_conn_status(self, label, state, short: str, detail: str = "") -> None:
        label.setText(tr("● {value}", value=short))
        set_hint_kind(label, "success" if state else ("error" if state is False else "muted"))
        label.setToolTip(detail or short)

    def _poll_connection_tick(self) -> None:
        """Timer tick: while the panel is visible, refresh the camera + light status in the
        background (the auto-connect that replaced 'Check'). Enumerating the USB bus does
        not claim the camera, so this keeps running through live view — that is the only
        way an unplug is noticed while the preview is up."""
        if not self.camera_body.isVisible():
            return
        self.controller.poll_light_temp(self._settings.port)  # cheap light-only read
        if self._conn_poll_inflight or self._scanning:
            return  # a scan owns the worker thread; the poll would only queue behind it
        self._update_settings_from_ui()
        self._conn_poll_inflight = True
        self.controller.poll_connection(self._settings.port)

    @pyqtSlot(dict)
    def _on_poll_status(self, status: dict) -> None:
        self._conn_poll_inflight = False
        was_verified = self._camera_verified
        self._set_conn_status(self.light_status, status["light_ok"], tr("Light"), tr("Scanlight: {value}", value=status["light_detail"]))
        self._light_verified = status["light_ok"]
        self._light_has_white = status.get("light_has_white", True)  # RGB-only Scanlights (v1-v3) have no white LED
        self._light_has_ir = bool(status.get("light_has_ir", False))
        self._light_moves_film = bool(status.get("light_moves_film", False))
        self.dock_body.setVisible(self._rgb_mode and self._light_moves_film)
        self._camera_has_preview = bool(status.get("camera_preview", True))
        self._camera_has_config = bool(status.get("camera_config", True))
        # An RGB triplet must write shutter/ISO/aperture onto the body. A camera whose driver
        # entry has no CONFIG cannot be told any of it, so only plain white-light scanning is
        # honest there, even with a Scanlight attached (issue #621).
        self._set_rgb_mode(status["light_ok"] and self._camera_has_config)
        self._refresh_light_channels()  # show/hide the W slider + white preset for the connected model
        claimed = bool(status.get("usb_claimed_elsewhere"))
        # A body another app holds the claim on is present but not usable. Gate Scan and
        # Calibrate as if it were absent, and let the dot say why instead of showing green.
        self._camera_verified = bool(status["usb_ok"]) and not claimed
        self._set_cam_status(bool(status["usb_ok"]), status["usb_model"], claimed_elsewhere=claimed)
        if self._camera_verified != was_verified:
            self._exposure_chosen = False
            if self._manual_mode and not self._camera_verified:
                self._reset_hand_set_exposure()
                self._update_settings_from_ui()
            self._refresh_preset_hint()  # a hand-set recipe's note names the exposure only with a camera
        if self._camera_verified and not was_verified:
            self._set_status("")  # just connected → drop any stale failure line
        elif was_verified and not self._camera_verified and self.lv_btn.isChecked():
            # The body went away mid-stream, so close the preview instead of leaving the last
            # frame on screen looking live.
            self.lv_btn.setChecked(False)  # → _on_live_view_toggled(False) tears it down
            self._set_status(tr("Camera disconnected"))
        if self._camera_verified and not self._lv_timer.isActive():
            # No preview streams, so the poll's publish is the only fresh read of the body: the
            # steppers fill from it before Live View opens, and a preset's exposure reaches the body.
            if not was_verified:
                self._apply_active_preset_camera_settings()
            self._refresh_camera_settings()
        self._apply_gating()

    @pyqtSlot(object)
    def _on_light_temp(self, temp) -> None:
        """Show the live Scanlight LED temperature next to the Light status (amber when warm).
        RGB-only bodies (v1-v3) have no temperature sensor and report a bogus 0 °C, so hide it there
        (no white channel is our proxy for those models)."""
        if isinstance(temp, (int, float)) and self._light_has_white:
            set_hint_kind(self.light_temp, "warning" if temp >= 55 else "muted")
            self.light_temp.setText(tr("{temp:.0f} °C", temp=temp))
            self.light_temp.show()
        else:
            self.light_temp.setText("")  # no light / no telemetry yet / RGB-only (no sensor)
            self.light_temp.hide()  # hide the widget entirely so no dark placeholder box lingers

    def _set_cam_status(self, ok: bool, model: str, claimed_elsewhere: bool = False) -> None:
        """Camera dot: '● Camera (USB)' when a body answered, '● Camera' when none did — and
        '● Camera (in use)' when it sits on the bus but another program holds its USB claim
        (on macOS the system camera daemon, woken by any app that watches for cameras). The
        enumeration behind the dot cannot see a claim, so without this state the dot showed a
        healthy green while every live-view/scan attempt failed."""
        if claimed_elsewhere:
            self._set_conn_status(self.cam_status, False, tr("Camera (in use)"), tr("Another app is using the camera"))
            # The advice must be readable in the tab, not buried in a tooltip. The connection
            # hint line turns amber and says what to do, instead of the "plug it in" nudge, which
            # is wrong advice for a present body.
            self._conn_hint.setText(
                tr(
                    "Another program is using the camera. On macOS a background app that watches for cameras, "
                    "a cloud sync client for example, holds it through the system camera daemon. Quit that app or "
                    "unplug the cable. NegPy reconnects by itself."
                )
            )
            set_hint_kind(self._conn_hint, "warning")
            self._conn_hint.setVisible(True)
            return
        self._conn_hint.setText(tr("Connect the camera by USB, in PC Remote mode. NegPy finds it by itself."))
        set_hint_kind(self._conn_hint, "muted")
        short = tr("Camera (USB)") if ok else tr("Camera")
        if ok:
            detail = tr("Camera: {model} (USB)", model=model) if model else tr("Camera connected (USB)")
        else:
            detail = tr("no camera: plug it in over USB, in PC Remote mode")
        self._set_conn_status(self.cam_status, ok, short, detail)
        self._conn_hint.setVisible(not ok)  # the "connect the camera" nudge is only useful until it is

    def _missing_requirements(self) -> list[str]:
        """What still blocks scanning — drives both the gate and the hint. Normal white-light
        scanning needs only camera + folder; RGB scanning additionally needs the Scanlight and
        a film-stock preset."""
        m = []
        # The worker runs one job at a time, so a scan clicked mid-calibration would only queue,
        # then fire with the exposure the calibration was about to replace.
        if self._calibrating_preset:
            m.append(tr("wait for the calibration to finish"))
        if self._pending_exposure_writes:
            m.append(tr("wait for the exposure to reach the camera"))
        if self._metering:
            m.append(tr("wait for the meter"))
        if not self._camera_verified:
            m.append(tr("connect the camera"))
        if self._rgb_mode:
            if not self._light_verified:
                m.append(tr("connect the Scanlight"))
            if not (self._preset_selected() or self._manual_mode):
                m.append(tr("select or create a preset"))
            if self._blend_active() and not self._blend_profile():
                m.append(tr("pick or make a sensor profile for Blend"))
        folder = self.output.folder()
        if not folder:
            m.append(tr("choose an output folder"))
        elif not (os.path.isabs(folder) and os.path.isdir(folder)):
            # A typed or stale path (an ejected drive, a literal "~", relative text) must not gate
            # through. The capture's makedirs would create it relative to the app's working
            # directory and the scans would vanish with no error shown.
            m.append(tr("choose a valid output folder (the current one does not exist)"))
        return m

    def _apply_gating(self) -> None:
        """“Live View & Scan” needs camera+light+folder+preset. Under +, Calibrate needs camera+light,
        Set by Hand and a built-in nothing more. When scanning is blocked, say why."""
        missing = self._missing_requirements()
        can_scan = not missing
        # Live view needs only the camera; it stays enabled while open so it can be toggled off.
        self.lv_btn.setEnabled((self._camera_verified and not self._calibrating_preset) or self.lv_btn.isChecked())
        self.scan_btn.setEnabled(can_scan or self._scanning)
        # Which exposures Retake shoots: R, G and B for a triplet preset, IR with infrared LEDs.
        triplet = self._triplet_active()
        can_retake = can_scan and (not triplet or bool(self.lv_window.selected_rgb()) or (self._settings.infrared and self._light_has_ir))
        self.retake_btn.setEnabled(can_retake and not self._scanning)
        self.eject_btn.setEnabled(not self._scanning)
        self.retake_btn.setToolTip(
            tr("Retake: capture the last frame again, without advancing the frame number")
            if can_retake or not can_scan
            else tr("Check R, G, B or IR in Live View to pick what Retake shoots again")
        )
        # Calibration needs the camera, the light, an idle capture worker and live view, whose
        # stream is how the film base is aimed at: the crosshair sits on a live frame. A body
        # without preview can still scan, but it cannot be calibrated this way (issue #621).
        can_calibrate = (
            self._camera_verified
            and self._light_verified
            and self._camera_has_preview
            and not self._scanning
            and not self._calibrating_preset
        )
        # The light levels need only the light, which the preset area already needs. The exposure
        # waits for a camera (see _set_manual_mode).
        can_manual = not self._scanning and not self._calibrating_preset
        self.preset_calibrate_action.setEnabled(can_calibrate)
        self.preset_manual_action.setEnabled(can_manual)
        self.calib_window.calibrate_btn.setEnabled(can_calibrate)  # the pop-up may already be open
        self.preset_calibrate_action.setToolTip(
            wrap_tooltip(
                tr("This camera has no live view, which calibration needs to aim at the film base")
                if not self._camera_has_preview and self._camera_verified
                else tr("NegPy meters the clear base and solves the LED levels and the shutter for this stock, then saves the preset")
            )
        )
        self.lv_window.scan_btn.setEnabled(can_scan)
        self.lv_window.retake_btn.setEnabled(can_retake)
        self.lv_window.channel_widget.setVisible(self._rgb_mode)
        for letter in ("R", "G", "B"):
            self.lv_window.channel_btns[letter].setVisible(triplet)
        self.lv_window.channel_btns["IR"].setVisible(self._light_has_ir)
        for btn in self.lv_window.channel_btns.values():
            btn.setEnabled(not self._scanning)
        # Meter needs the camera and an idle capture worker, not a folder or a preset. The card's
        # button also needs the stream, which the probe shoots inside.
        can_meter = self._camera_verified and not self._scanning and not self._calibrating_preset and not self._metering
        self.lv_window.meter_btn.setEnabled(can_meter)
        if hasattr(self, "meter_btn"):
            self.meter_btn.setEnabled(can_meter)
            self._ir_exposure_widget.setVisible(self._rgb_mode and self._light_has_ir)
        if missing:
            self.scan_btn.setToolTip(wrap_tooltip(tr("Cannot scan yet: {value}", value="; ".join(missing))))
            self.gate_hint.setText(tr("To scan: {value}.", value=", ".join(missing)))
            self.gate_hint.setVisible(True)
        else:
            self.scan_btn.setToolTip(wrap_tooltip(tr("Capture the next frame into the roll, or stop the capture")))
            self.gate_hint.setText("")
            self.gate_hint.setVisible(False)  # collapse the strip when nothing is missing
        self._refresh_preset_ui()

    def _refresh_preset_ui(self) -> None:
        """Sync the preset-area widgets to the current mode. The Live View exposure steppers hide in
        RGB mode while no preset is selected; a recipe keeps them live. The Capture mode row hides for a white-light preset;
        the exposure steppers stay, editable under every built-in and a hand-set recipe. The sliders
        and Save are editable only while building a hand-set recipe."""
        locked = self._rgb_mode and not self._settings.white_mode and not (self._manual_mode or self._free_exposure)
        self.lv_window.settings_widget.setVisible(not locked)
        if not hasattr(self, "inter_exposure_delay_slider"):
            return  # first call lands during __init__, before the RGB section is built
        editable = self._manual_mode
        exposure_editable = (editable or self._free_exposure) and self._camera_verified
        # Trichrome and Blend shoot one calibration, so either preset switches between them.
        trichrome_preset = (
            self._preset_selected() and self._rgb_mode and not self._settings.white_mode and not self._settings.single_capture
        )
        self.capture_btn.setEnabled(editable or trichrome_preset)
        self.capture_btn.set_item_enabled(SINGLE_MODE, editable)
        self.capture_mode_row.setVisible(not self._settings.white_mode)
        self.bulb_release_rail.setVisible(self._blend_active())
        self.blend_sensor_row.setVisible(self._blend_active() and not self._preset_sensor_profile())
        self._refresh_pixel_shift()
        self.inter_exposure_delay_slider.setEnabled(not self._settings.single_capture and not self._blend_active())
        for slider in (self.r_slider, self.g_slider, self.b_slider):
            slider.setEnabled(editable)
        self.w_slider.setEnabled(False)  # the Scanlight can't light white with RGB → a manual RGB preset keeps W off
        if exposure_editable:
            tip = tr("Set it for this preset, in the camera's own steps.")
        elif editable or self._free_exposure:
            tip = tr("Connect the camera to set the exposure.")
        else:
            tip = tr("Locked to the preset: pick Set by Hand under + to set it by hand.")
        for stepper in (self.iso_stepper, self.shutter_stepper, self.aperture_stepper):
            stepper.setEnabled(exposure_editable)
            stepper.setToolTip(tip)
        self.preset_save_btn.setEnabled(editable)  # the floppy only stores a hand-built preset
        name = self.preset_combo.currentData()
        self.preset_del_btn.setEnabled(bool(name))
        self.preset_del_btn.setToolTip(
            tr("Remove the built-in preset from the list; it stays under + › Built-in Presets")
            if name in _BUILTIN_PRESETS
            else tr("Delete the selected preset")
        )

    def _refresh_light_channels(self) -> None:
        """Adapt the light controls to the connected Scanlight. An RGB-only body (v1-v3, no white
        LED) hides the W slider and the white-light presets, since neither can do anything. The
        presets show only once a poll has reported a white LED (v4 / Big), the + IR presets only
        once it has reported infrared LEDs."""
        has_white, has_ir = self._light_has_white, self._light_has_ir
        if self._light_verified:
            self._white_offered = has_white  # a missed poll keeps the last reported answer
            self._ir_offered = has_ir
        offer_white, offer_ir = self._white_offered, self._ir_offered
        rgb_only = self._light_verified and not has_white
        self.w_slider.setVisible(has_white)
        model = self.preset_combo.model()
        view = self.preset_combo.view()
        for name, builtin in _BUILTIN_PRESETS.items():
            offered = (offer_white or not builtin.white) and (offer_ir or not builtin.infrared)
            self.builtin_actions[name].setVisible(offered)
            self.builtin_actions[name].setChecked(name in self._settings.adopted_presets)
            idx = self.preset_combo.findData(name)
            if idx < 0:
                continue
            if isinstance(view, QListView):
                view.setRowHidden(idx, not offered)
            if isinstance(model, QStandardItemModel) and (item := model.item(idx)) is not None:
                item.setEnabled(offered)
        current = _BUILTIN_PRESETS.get(self.preset_combo.currentData())
        if current is not None and ((rgb_only and current.white) or (self._light_verified and current.infrared and not has_ir)):
            self.preset_combo.setCurrentIndex(0)
            self._on_preset_selected(0)
        # White mode is sticky and outlives the dropdown's selection across a restart, so an
        # RGB-only body clears the setting itself and gets the default RGB light back.
        if rgb_only and self._settings.white_mode:
            defaults = ScanlightSettings.defaults()
            r, g, b = defaults.r_level, defaults.g_level, defaults.b_level
            for slider, value in ((self.r_slider, r), (self.g_slider, g), (self.b_slider, b), (self.w_slider, 0)):
                self._set_slider(slider, value)
            self._settings = replace(
                self._settings, white_mode=False, white_process_mode=defaults.white_process_mode, r_level=r, g_level=g, b_level=b, w_level=0
            )
            self._save_settings()
            self._refresh_preset_hint()
            self._apply_gating()
            if self.lv_btn.isChecked():
                self._push_light()

    def _set_rgb_mode(self, on: bool) -> None:
        """Switch between RGB (Scanlight) and normal white-light scanning, driven by the
        Scanlight's presence: connected → show presets + level sliders (narrowband triplet);
        absent → hide them + show the hint (one plain white-light shot, only camera + output)."""
        if on == self._rgb_mode:
            return
        self._rgb_mode = on
        self.light_body.setVisible(on)
        self.keep_light_btn.setVisible(on)
        self.dock_body.setVisible(on and self._light_moves_film)
        self._rgb_hint.setVisible(not on)
        self.cards_changed.emit()
        if not on:
            self._set_status("")  # drop a lingering "Light: R… G… B…" — there's no Scanlight now
        self._apply_gating()

    def set_scanning(self, active: bool) -> None:
        self._scanning = active
        self._refresh_pixel_shift()
        if active:
            self.status_strip.start_progress(_CAPTURE_BAR)
        else:
            self.status_strip.stop_progress()
            self._capturing = ()
        self.scan_btn.setText(icon_text(tr("Stop") if active else tr("Scan")))
        self.scan_btn.setIcon(
            qta.icon("fa5s.stop" if active else "fa5s.camera", color=THEME.text_primary if active else THEME.text_on_accent)
        )
        # Qt re-reads a QSS property selector only on a repolish.
        self.scan_btn.setProperty("scanning", "true" if active else "false")
        style = self.scan_btn.style()
        style.unpolish(self.scan_btn)
        style.polish(self.scan_btn)
        self.lv_window.set_scanning(active)
        self._apply_gating()  # a running scan locks the "+" calibration button

    def _update_settings_from_ui(self) -> None:
        # white_mode / white_process_mode are set by preset selection, not by widgets. Exposure
        # comes from the steppers only while building a manual preset. Otherwise it is the preset
        # or calibration value already in settings, not what the disabled steppers show.
        if self._manual_mode:
            shutter = self._stepper_label(self.shutter_stepper)
            iso = self._stepper_label(self.iso_stepper)
            aperture = self._stepper_label(self.aperture_stepper)
        else:
            shutter, iso, aperture = self._settings.shutter_r, self._settings.iso, self._settings.aperture
        updated = replace(
            self._settings,
            r_level=int(self.r_slider.value()),
            g_level=int(self.g_slider.value()),
            b_level=int(self.b_slider.value()),
            w_level=int(self.w_slider.value()),
            inter_exposure_delay_ms=int(self.inter_exposure_delay_slider.value()),
            capture_delay_s=float(self.capture_delay_slider.value()),
            single_capture=self.capture_btn.currentIndex() == SINGLE_MODE,
            blend_capture=self.capture_btn.currentIndex() == BLEND_MODE,
            shutter_r=shutter,
            shutter_g=shutter,
            shutter_b=shutter,
            # A white-light frame is not calibrated, so there is no baked exposure to force: its
            # live-view steppers are the exposure control (see _refresh_preset_ui). Copying the RGB
            # shutter here overwrote the operator's choice with a narrowband value, too long under
            # white light and refused outright by a dial-locked body (issue #746).
            shutter_w="" if self._settings.white_mode else shutter,
            iso=iso,
            aperture=aperture,
        )
        if updated == self._settings:
            return  # nothing changed → skip the disk write + re-gate (the 3 s poll calls this each tick)
        self._settings = updated
        self._save_settings()
        self._apply_gating()
