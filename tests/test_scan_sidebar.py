"""Offline tests for the generic Scan sidebar.

Constructs the real ScanSidebar against a light fake controller (no AppController,
no GPU, no live SANE) under an offscreen Qt platform, with fabricated
ScannerCapabilities. Proves the generic controls capability-gate, the depth combo
defaults correctly on a 14-bit scanner, the frame-range batch routes correctly,
and a non-Coolscan device hides every Coolscan-only control (the multi-backend
invariant).
"""

from __future__ import annotations

import os
import re
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest
from PyQt6.QtCore import QObject, Qt, pyqtSignal
from PyQt6.QtGui import QValidator
from PyQt6.QtWidgets import QApplication, QWidget

from negpy.desktop.view.sidebar.scan import ScanCaptureMode, ScanSidebar, estimated_frame_bytes
from negpy.desktop.view.styles.theme import THEME
from negpy.infrastructure.scanners.base import ScannerCapabilities, ScannerDevice
from negpy.infrastructure.scanners.params import FILM_TYPES, MultiExposureMode, ScanMode

if not QApplication.instance():
    _app = QApplication(sys.argv)


FULL_CAPS = ScannerCapabilities(
    ir_channel=True,
    supported_dpi=(1000, 4000),
    supported_depths=(8, 16),
    sources=(ScanMode.NEGATIVE,),
    max_area_mm=(36.0, 24.0),
    auto_exposure=True,
    autofocus=True,
    adapter_frame_capacity=40,
    adapter_frame_control=True,
    can_eject=True,
)
FULL_DEVICE = ScannerDevice(id="coolscan3:usb:libusb:001:007", vendor="Nikon", model="LS-5000", capabilities=FULL_CAPS)

# A real LS-50 ED / Coolscan V: 14-bit (not 16), no IR on stock SANE, 6-frame SA-21.
LS50_CAPS = ScannerCapabilities(
    ir_channel=False,
    supported_dpi=(1000, 4000),
    supported_depths=(8, 14),
    sources=(ScanMode.NEGATIVE,),
    max_area_mm=(25.0571, 37.83965),
    auto_exposure=True,
    autofocus=True,
    adapter_frame_capacity=6,
    adapter_frame_control=True,
    can_eject=True,
)
LS50_DEVICE = ScannerDevice(id="coolscan3:usb:libusb:001:050", vendor="Nikon", model="LS-50 ED", capabilities=LS50_CAPS)

# A plain Plustek film scanner without Prescan (locked-out / non-SE model).
MINIMAL_CAPS = ScannerCapabilities(
    ir_channel=False,
    supported_dpi=(1200, 2400),
    supported_depths=(16,),
    sources=(ScanMode.NEGATIVE,),
    max_area_mm=(36.0, 24.0),
)
MINIMAL_DEVICE = ScannerDevice(id="plustek:libusb:001:008", vendor="Plustek", model="OpticFilm", capabilities=MINIMAL_CAPS)

# OpticFilm 8200i SE: Prescan + IR, single depth, no roll feeder.
SE_CAPS = ScannerCapabilities(
    ir_channel=True,
    supported_dpi=(1200, 1800, 3600),
    dpi_fixed=True,
    supported_depths=(16,),
    sources=(ScanMode.TRANSPARENCY,),
    max_area_mm=(36.33, 25.0),
    prescan=True,
    prescan_dpi=1200,
    multi_exposure=True,
    multi_exposure_fixed=True,
    max_n_passes=9,
    prescan_default_crop=(0.0, 0.35, 1.0, 0.65),
)
SE_DEVICE = ScannerDevice(
    id="plustek:usb:07b3:1825:002:006",
    vendor="PLUSTEK",
    model="OpticFilm 8200i SE",
    capabilities=SE_CAPS,
)


# A Coolscan over nkscan: it measures the strip, cleans dust itself and multi-samples.
NKSCAN_CAPS = ScannerCapabilities(
    ir_channel=True,
    supported_dpi=(1000, 4000),
    supported_depths=(16,),
    sources=(ScanMode.NEGATIVE, ScanMode.POSITIVE),
    max_area_mm=(24.0, 36.0),
    can_eject=True,
    hw_clean=True,
    roll_discovery=True,
    film_formats=("135", "66"),
    film_types=tuple(FILM_TYPES),
    max_samples=16,
    superfine=True,
)
NKSCAN_DEVICE = ScannerDevice(id="usb:1-3.2", vendor="Nikon", model="LS-50", capabilities=NKSCAN_CAPS)


class _FakeRepo:
    def __init__(self, settings: dict | None = None) -> None:
        self._store: dict = {"scanner_settings": settings} if settings else {}

    def get_global_setting(self, key: str, default=None):
        return self._store.get(key, default)

    read_global_setting = get_global_setting

    def save_global_setting(self, key: str, value) -> None:
        self._store[key] = value


class _FakeController(QObject):
    scan_devices_ready = pyqtSignal(list)
    scan_progress = pyqtSignal(float, str)  # progress, phase name
    scan_finished = pyqtSignal(str)
    scan_error = pyqtSignal(str)
    scan_cancelled = pyqtSignal()
    scan_frame_done = pyqtSignal(int, str)
    scan_batch_finished = pyqtSignal(list)
    scan_ejected = pyqtSignal(bool)
    scan_eject_error = pyqtSignal(str)
    scan_calibrated = pyqtSignal()
    scan_calibrate_error = pyqtSignal(str)
    scan_strip_returned = pyqtSignal(bool)
    scan_media_polled = pyqtSignal(str, object)
    scan_exposure_metered = pyqtSignal(object, int)
    scan_meter_error = pyqtSignal(str)
    scan_button_polled = pyqtSignal(str, bool)

    def __init__(self, settings: dict | None = None) -> None:
        super().__init__()
        self.session = SimpleNamespace(repo=_FakeRepo(settings))
        self.started: list[tuple[str, object]] = []
        self.ejected_ids: list[str] = []
        self.calibrated_ids: list[str] = []
        self.polled_ids: list[str] = []
        self.button_polls: list[str] = []
        self.device_requests = 0
        self.backend_requests: list[str] = []
        self.cancels = 0

    def request_scan_devices(self) -> None:
        self.device_requests += 1

    def set_scan_backend(self, backend_id: str) -> None:
        self.backend_requests.append(backend_id)

    def start_scan(self, req) -> None:
        self.started.append(("scan", req))

    def start_batch(self, req) -> None:
        self.started.append(("batch", req))

    def start_meter(self, req) -> None:
        self.started.append(("meter", req))

    def cancel_scan(self) -> None:
        self.cancels += 1

    def eject_scanner(self, device_id: str) -> None:
        self.ejected_ids.append(device_id)

    def calibrate_scanner(self, device_id: str) -> None:
        self.calibrated_ids.append(device_id)

    def poll_scanner_media(self, device_id: str) -> None:
        self.polled_ids.append(device_id)

    def poll_scanner_button(self, device_id: str) -> None:
        self.button_polls.append(device_id)


_OUT = tempfile.gettempdir()  # an existing absolute folder: Scan refuses any other


def _sidebar(device: ScannerDevice | None = None, settings: dict | None = None) -> tuple[ScanSidebar, _FakeController]:
    controller = _FakeController({"film_format": "135", **(settings or {})})
    sidebar = ScanSidebar(controller)
    if device is not None:
        sidebar._on_devices_ready([device])
    return sidebar, controller


def _summary(sidebar: ScanSidebar) -> str:
    """The summary line as the eye reads it: the count and size carry markup for weight."""
    return re.sub(r"<[^>]+>", "", sidebar.status_strip._summary.text())


def test_controller_signals_connect_without_error() -> None:
    # Construction wires every scan_* signal; a missing one would raise here.
    sidebar, _ = _sidebar()
    assert sidebar is not None


def test_no_device_disables_controls() -> None:
    sidebar, _ = _sidebar()
    sidebar._update_device_caps()  # no device selected
    assert sidebar.scan_btn.isEnabled() is False
    assert sidebar.eject_btn.isVisibleTo(sidebar) is False
    assert sidebar.frame_spec_edit.isVisibleTo(sidebar) is False
    assert sidebar.ae_btn.isVisibleTo(sidebar) is False
    assert sidebar.autofocus_btn.isVisibleTo(sidebar) is False
    assert sidebar.depth_btn.isVisibleTo(sidebar) is False
    assert sidebar.depth_widget.isVisibleTo(sidebar) is False
    assert sidebar.scan_window_widget.isVisibleTo(sidebar) is False


def test_full_capability_device_enables_coolscan_controls() -> None:
    sidebar, _ = _sidebar(FULL_DEVICE)
    assert sidebar.ir_btn.isEnabled() is True
    assert sidebar.ae_btn.isVisibleTo(sidebar) is True
    assert sidebar.autofocus_btn.isVisibleTo(sidebar) is True
    assert sidebar.eject_btn.isVisibleTo(sidebar) is True
    assert sidebar.frame_spec_edit.isVisibleTo(sidebar) is True
    assert sidebar.depth_btn.isVisibleTo(sidebar) is True
    assert sidebar.depth_widget.isVisibleTo(sidebar) is True


def test_minimal_device_hides_coolscan_controls() -> None:
    # The multi-backend invariant: a plain Plustek shows none of the Coolscan
    # controls and still scans.
    sidebar, _ = _sidebar(MINIMAL_DEVICE)
    assert sidebar.ir_btn.isEnabled() is False
    assert sidebar.ae_btn.isVisibleTo(sidebar) is False
    assert sidebar.autofocus_btn.isVisibleTo(sidebar) is False
    assert sidebar.eject_btn.isVisibleTo(sidebar) is False
    assert sidebar.frame_spec_edit.isVisibleTo(sidebar) is False
    assert sidebar.depth_btn.isVisibleTo(sidebar) is False
    assert sidebar.depth_widget.isVisibleTo(sidebar) is False
    assert sidebar.depth_btn.currentData() == 16
    assert sidebar.prescan_widget.isVisibleTo(sidebar) is False
    assert sidebar.scan_btn.isEnabled() is True


def test_se_device_shows_prescan() -> None:
    sidebar, _ = _sidebar(SE_DEVICE, settings={"backend": "plustek"})
    assert sidebar.prescan_widget.isVisibleTo(sidebar) is True
    assert sidebar.scan_window_widget.isVisibleTo(sidebar) is False
    assert sidebar.ir_btn.isEnabled() is True
    assert sidebar.mode_btn.isEnabled() is True
    assert sidebar.frame_spec_edit.isVisibleTo(sidebar) is False


def test_plustek_backend_hides_sane_window_control() -> None:
    sidebar, _ = _sidebar(MINIMAL_DEVICE, settings={"backend": "plustek"})
    assert sidebar.scan_window_widget.isVisibleTo(sidebar) is False
    assert sidebar.scan_window_status.isVisibleTo(sidebar) is False


def test_plustek_strip_device_gets_the_strip_preview_control() -> None:
    loader_caps = replace(MINIMAL_CAPS, adapter_frame_capacity=6, adapter_frame_control=True, can_eject=True, frame_pitch_mm=37.9)
    device = replace(MINIMAL_DEVICE, capabilities=loader_caps)
    sidebar, _ = _sidebar(device, settings={"backend": "plustek"})
    assert sidebar.scan_window_widget.isVisibleTo(sidebar) is True
    assert sidebar.scan_window_row_label.text() == "Batch"
    assert sidebar.scan_window_btn.text() == " Preview Strip…"
    assert sidebar.prescan_widget.isVisibleTo(sidebar) is False


def test_sane_backend_keeps_single_holder_window_control(monkeypatch) -> None:
    sidebar, _ = _sidebar(MINIMAL_DEVICE, settings={"backend": "plustek"})
    monkeypatch.setattr(sidebar, "_current_backend_id", lambda: "sane")
    sidebar._update_device_caps()
    assert sidebar.scan_window_widget.isVisibleTo(sidebar) is True
    assert sidebar.scan_window_btn.text() == " Preview…"
    assert sidebar.scan_window_row_label.text() == "Window"


def test_minimal_device_disables_multi_exposure() -> None:
    sidebar, _ = _sidebar(MINIMAL_DEVICE)
    assert sidebar.mode_btn.isEnabled() is False
    assert sidebar._capture_mode() == ScanCaptureMode.SINGLE_PASS


def test_minimal_device_hides_passes_control() -> None:
    sidebar, _ = _sidebar(MINIMAL_DEVICE)
    assert sidebar.passes_rail.isVisibleTo(sidebar) is False


def test_only_single_pass_enabled_when_device_has_neither_capability() -> None:
    sidebar, _ = _sidebar(MINIMAL_DEVICE)
    enabled = {mode: sidebar.mode_btn.is_item_enabled(sidebar.mode_btn.findData(mode.value)) for mode in ScanCaptureMode}
    assert enabled[ScanCaptureMode.SINGLE_PASS] is True
    assert enabled[ScanCaptureMode.MULTI_PASS] is False
    assert enabled[ScanCaptureMode.FIXED_ME] is False
    assert enabled[ScanCaptureMode.ADAPTIVE_ME] is False
    assert enabled[ScanCaptureMode.ADAPTIVE_MULTI_PASS] is False


def test_mode_combo_tooltips_present() -> None:
    sidebar, _ = _sidebar(SE_DEVICE, settings={"backend": "plustek"})
    for i in range(sidebar.mode_btn.count()):
        assert str(sidebar.mode_btn.itemData(i, Qt.ItemDataRole.ToolTipRole)).strip()


def test_selecting_multi_pass_reveals_passes_slider_and_unchecks_ir() -> None:
    sidebar, _ = _sidebar(SE_DEVICE, settings={"backend": "plustek", "capture_ir": True})
    sidebar._set_capture_mode(ScanCaptureMode.MULTI_PASS)
    assert sidebar.passes_rail.isVisibleTo(sidebar) is True
    assert sidebar.ir_btn.isChecked() is False


def test_ir_toggle_drops_multi_pass_to_single_pass() -> None:
    sidebar, _ = _sidebar(SE_DEVICE, settings={"backend": "plustek", "n_passes": 3})
    sidebar._set_capture_mode(ScanCaptureMode.MULTI_PASS)
    sidebar.ir_btn.setChecked(True)
    assert sidebar._capture_mode() == ScanCaptureMode.SINGLE_PASS
    assert sidebar.ir_btn.isChecked() is True


def test_ir_toggle_drops_adaptive_multi_pass_to_adaptive_me() -> None:
    sidebar, _ = _sidebar(SE_DEVICE, settings={"backend": "plustek", "n_passes": 3})
    sidebar._set_capture_mode(ScanCaptureMode.ADAPTIVE_MULTI_PASS)
    sidebar.ir_btn.setChecked(True)
    assert sidebar._capture_mode() == ScanCaptureMode.ADAPTIVE_ME
    assert sidebar.ir_btn.isChecked() is True


# A device whose model tables leave multi-exposure and Multi-Pass out at 7200 dpi (GL128
# before pyopticfilm 1.3.9); the panel follows the reported resolutions either way.
SE_7200_DEVICE = replace(
    SE_DEVICE,
    capabilities=replace(
        SE_CAPS,
        supported_dpi=(1200, 1800, 3600, 7200),
        multi_exposure_dpi=(1200, 1800, 3600),
        multi_pass_dpi=(1200, 1800, 3600),
    ),
)


def _pick_dpi(sidebar, dpi: int) -> None:
    combo = sidebar.dpi_choice if sidebar._current_device().capabilities.dpi_fixed else sidebar.dpi_combo
    combo.setCurrentIndex(combo.findData(dpi))


def test_7200_dpi_disables_multi_modes_and_restores_them_below() -> None:
    sidebar, _ = _sidebar(SE_7200_DEVICE, settings={"backend": "plustek", "dpi": 3600, "n_passes": 3})
    sidebar._set_capture_mode(ScanCaptureMode.ADAPTIVE_MULTI_PASS)
    assert sidebar.mode_hint.isVisibleTo(sidebar) is False

    _pick_dpi(sidebar, 7200)
    enabled = {mode: sidebar.mode_btn.is_item_enabled(sidebar.mode_btn.findData(mode.value)) for mode in ScanCaptureMode}
    assert enabled == {
        ScanCaptureMode.SINGLE_PASS: True,
        ScanCaptureMode.MULTI_PASS: False,
        ScanCaptureMode.FIXED_ME: False,
        ScanCaptureMode.ADAPTIVE_ME: False,
        ScanCaptureMode.ADAPTIVE_MULTI_PASS: False,
    }
    assert sidebar._capture_mode() == ScanCaptureMode.SINGLE_PASS
    assert sidebar.mode_hint.isVisibleTo(sidebar) is True
    assert "7200" in sidebar.mode_hint.text()
    assert sidebar.passes_rail.isVisibleTo(sidebar) is False
    assert sidebar.settings.multi_exposure_mode == MultiExposureMode.OFF.value
    assert sidebar.settings.n_passes == 1

    _pick_dpi(sidebar, 3600)
    assert sidebar._capture_mode() == ScanCaptureMode.ADAPTIVE_MULTI_PASS
    assert sidebar.mode_hint.isVisibleTo(sidebar) is False
    assert sidebar.passes_rail.isVisibleTo(sidebar) is True


def test_ir_at_7200_keeps_stacking_off_when_returning_below() -> None:
    sidebar, _ = _sidebar(SE_7200_DEVICE, settings={"backend": "plustek", "dpi": 3600, "n_passes": 3})
    sidebar._set_capture_mode(ScanCaptureMode.ADAPTIVE_MULTI_PASS)
    _pick_dpi(sidebar, 7200)
    sidebar.ir_btn.setChecked(True)
    _pick_dpi(sidebar, 3600)
    assert sidebar._capture_mode() == ScanCaptureMode.ADAPTIVE_ME
    assert sidebar.ir_btn.isChecked() is True


# OpticFilm 7600i v2 (GL845): IR and adaptive multi-exposure, no fixed long, no Multi-Pass,
# no Prescan.
V2_CAPS = ScannerCapabilities(
    ir_channel=True,
    supported_dpi=(900, 1800, 3600, 7200),
    dpi_fixed=True,
    supported_depths=(16,),
    sources=(ScanMode.TRANSPARENCY,),
    max_area_mm=(36.33, 25.0),
    multi_exposure=True,
    multi_exposure_dpi=(900, 1800, 3600, 7200),
)
V2_DEVICE = ScannerDevice(id="plustek:usb:07b3:0c3b:002:007", vendor="PLUSTEK", model="OpticFilm 7600i (v2)", capabilities=V2_CAPS)


def test_fixed_me_is_offered_and_sends_fixed_mode() -> None:
    sidebar, controller = _sidebar(SE_DEVICE, settings={"backend": "plustek"})
    assert sidebar.mode_btn.is_item_enabled(sidebar.mode_btn.findData(ScanCaptureMode.FIXED_ME.value)) is True
    sidebar._set_capture_mode(ScanCaptureMode.FIXED_ME)
    assert sidebar.passes_rail.isVisibleTo(sidebar) is False
    assert sidebar.settings.multi_exposure_mode == MultiExposureMode.FIXED.value
    assert sidebar.settings.n_passes == 1
    sidebar.output.folder_edit.setText(_OUT)
    sidebar._on_scan()
    _kind, req = controller.started[0]
    assert req.params.multi_exposure_mode == MultiExposureMode.FIXED
    assert req.params.n_passes == 1


def test_saved_fixed_me_restores() -> None:
    sidebar, _ = _sidebar(SE_DEVICE, settings={"backend": "plustek", "multi_exposure_mode": "fixed"})
    assert sidebar._capture_mode() == ScanCaptureMode.FIXED_ME


def test_fixed_me_keeps_ir() -> None:
    sidebar, _ = _sidebar(SE_DEVICE, settings={"backend": "plustek", "capture_ir": True})
    sidebar._set_capture_mode(ScanCaptureMode.FIXED_ME)
    assert sidebar.ir_btn.isChecked() is True
    sidebar.ir_btn.setChecked(False)
    sidebar.ir_btn.setChecked(True)
    assert sidebar._capture_mode() == ScanCaptureMode.FIXED_ME


def test_7600i_v2_offers_adaptive_me_only() -> None:
    sidebar, _ = _sidebar(V2_DEVICE, settings={"backend": "plustek", "dpi": 1800})
    assert sidebar.mode_widget.isVisibleTo(sidebar) is True
    enabled = {mode: sidebar.mode_btn.is_item_enabled(sidebar.mode_btn.findData(mode.value)) for mode in ScanCaptureMode}
    assert enabled == {
        ScanCaptureMode.SINGLE_PASS: True,
        ScanCaptureMode.MULTI_PASS: False,
        ScanCaptureMode.FIXED_ME: False,
        ScanCaptureMode.ADAPTIVE_ME: True,
        ScanCaptureMode.ADAPTIVE_MULTI_PASS: False,
    }
    assert sidebar.mode_hint.isVisibleTo(sidebar) is False


def test_saved_fixed_me_falls_back_to_adaptive_on_a_device_without_it() -> None:
    sidebar, _ = _sidebar(V2_DEVICE, settings={"backend": "plustek", "dpi": 1800, "multi_exposure_mode": "fixed"})
    assert sidebar._capture_mode() == ScanCaptureMode.ADAPTIVE_ME
    sidebar._update_settings_from_ui()
    assert sidebar.settings.multi_exposure_mode == MultiExposureMode.ADAPTIVE.value


def test_scan_params_include_prescan_crop() -> None:
    sidebar, controller = _sidebar(
        SE_DEVICE,
        settings={"backend": "plustek", "scan_window": (0.1, 0.2, 0.9, 0.8)},
    )
    sidebar.output.folder_edit.setText(_OUT)
    sidebar._on_scan()
    kind, req = controller.started[0]
    assert kind == "scan"
    assert req.params.window == (0.1, 0.2, 0.9, 0.8)


@pytest.mark.parametrize(
    ("film_types", "film_type", "expected"), [((), "positive", "negative"), (tuple(FILM_TYPES), "positive", "positive")]
)
def test_prescan_previews_as_the_film_type_reads(monkeypatch, film_types, film_type, expected) -> None:
    """A device told nothing about the film (Plustek) previews it as a negative, as Quick Scan does."""
    device = replace(SE_DEVICE, capabilities=replace(SE_DEVICE.capabilities, film_types=film_types))
    sidebar, _ = _sidebar(device, settings={"backend": "plustek", "film_type": film_type})
    seen: list[str] = []

    class _FakeDialog:
        def __init__(self, controller, device, *, initial_window=None, film_type="negative", parent=None, repo=None) -> None:
            seen.append(film_type)

        def exec(self) -> bool:
            return False

    monkeypatch.setattr("negpy.desktop.view.widgets.prescan_dialog.PrescanCropDialog", _FakeDialog)

    sidebar._on_prescan()

    assert seen == [expected]


def test_a_prescan_leaves_no_progress_on_the_panel() -> None:
    """A Prescan's progress reaches the panel too, which never sees the Prescan end: a stuck bar hid
    the message of the next Scan that could not start."""
    sidebar, controller = _sidebar(SE_DEVICE, settings={"backend": "plustek"})
    for fraction in (0.02, 0.5, 1.0):
        controller.scan_progress.emit(fraction, "Scanning")
    assert sidebar.status_strip.showing() != "progress"

    sidebar.output.folder_edit.setText(os.path.join(_OUT, "no-such-folder"))
    sidebar._on_scan()
    assert sidebar.status_strip.showing() == "message"
    assert "Output folder does not exist" in sidebar.status_strip.message()


def test_a_scan_shows_its_progress_on_the_panel() -> None:
    sidebar, controller = _sidebar(SE_DEVICE, settings={"backend": "plustek"})
    sidebar.output.folder_edit.setText(_OUT)
    sidebar._on_scan()
    controller.scan_progress.emit(0.5, "Scanning")
    assert sidebar.status_strip.showing() == "progress"
    assert sidebar.status_strip._bar.value() == 50


def test_full_capability_device_gets_the_strip_preview_window_control(monkeypatch) -> None:
    sidebar, _ = _sidebar(FULL_DEVICE, settings={"backend": "plustek"})
    monkeypatch.setattr(sidebar, "_current_backend_id", lambda: "sane")
    sidebar._update_device_caps()
    assert sidebar.scan_window_widget.isVisibleTo(sidebar) is True
    assert sidebar.scan_window_btn.text() == " Preview Strip…"
    assert sidebar.scan_window_row_label.text() == "Batch"


def test_sane_backend_scan_window_opens_the_quick_preview_dialog(monkeypatch) -> None:
    sidebar, _ = _sidebar(MINIMAL_DEVICE, settings={"backend": "plustek"})
    monkeypatch.setattr(sidebar, "_current_backend_id", lambda: "sane")
    sidebar._update_device_caps()
    rect = (0.2, 0.2, 0.8, 0.8)

    class _FakeDialog:
        def __init__(self, controller, device, initial_window=None, film_type="negative", parent=None, *, repo=None) -> None:
            self.seen = (controller, device, initial_window, film_type)

        def exec(self) -> bool:
            return True

        def scan_rect(self):
            return rect

        def scan_requested(self) -> bool:
            return False

    monkeypatch.setattr("negpy.desktop.view.widgets.quick_scan_preview_dialog.QuickScanPreviewDialog", _FakeDialog)

    sidebar._on_set_scan_window()

    assert sidebar._settings.scan_window == rect


def test_full_capability_device_scan_window_still_opens_the_strip_dialog(monkeypatch) -> None:
    sidebar, _ = _sidebar(FULL_DEVICE, settings={"backend": "plustek"})
    monkeypatch.setattr(sidebar, "_current_backend_id", lambda: "sane")
    sidebar._update_device_caps()
    opened: list = []

    class _FakeDialog:
        def __init__(self, controller, device, **kwargs) -> None:
            opened.append(device)

        def exec(self) -> bool:
            return False  # cancelled — settings must stay untouched

    monkeypatch.setattr("negpy.desktop.view.widgets.strip_preview_dialog.StripPreviewDialog", _FakeDialog)

    sidebar._on_set_scan_window()

    assert opened == [FULL_DEVICE]


def test_14_bit_device_defaults_to_14_not_8() -> None:
    sidebar, _ = _sidebar(LS50_DEVICE)
    # Saved default depth 16 is not offered on an (8, 14) scanner; the combo must
    # land on the deepest supported, never silently on index 0 = 8-bit.
    assert sidebar.depth_btn.isVisibleTo(sidebar) is True
    assert sidebar.depth_btn.currentData() == 14


def test_saved_depth_wins_when_the_device_offers_it() -> None:
    sidebar, _ = _sidebar(LS50_DEVICE, settings={"depth": 8})
    assert sidebar.depth_btn.currentData() == 8


def test_an_unreadable_frame_list_refuses_the_scan() -> None:
    sidebar, controller = _sidebar(FULL_DEVICE)
    sidebar.output.folder_edit.setText(_OUT)
    sidebar.frame_spec_edit.setText("2-")

    assert sidebar.scan_btn.isEnabled() is False
    sidebar._on_scan()
    assert controller.started == []

    sidebar.frame_spec_edit.setText("2-4")
    assert sidebar.scan_btn.isEnabled() is True


def test_canceled_typing_puts_the_stored_frames_back() -> None:
    sidebar, _ = _sidebar(FULL_DEVICE)
    sidebar.frame_spec_edit.setText("2-4")
    sidebar._update_settings_from_ui()
    sidebar.frame_spec_edit.setText("1")
    sidebar.frame_spec_edit.cancel_typing()
    assert sidebar.frame_spec_edit.text() == "2-4"
    assert sidebar.settings.selected_frames == (2, 3, 4)


def test_scan_on_capacity_device_routes_to_batch() -> None:
    sidebar, controller = _sidebar(FULL_DEVICE)
    sidebar.output.folder_edit.setText(_OUT)
    sidebar.frame_spec_edit.setText("2-4")

    sidebar._on_scan()

    assert len(controller.started) == 1
    kind, req = controller.started[0]
    assert kind == "batch"
    assert req.frames == (2, 3, 4)
    assert req.frame_windows == {}
    assert req.device_id == FULL_DEVICE.id


def test_scan_on_plain_device_routes_to_single() -> None:
    sidebar, controller = _sidebar(MINIMAL_DEVICE)
    sidebar.output.folder_edit.setText(_OUT)

    sidebar._on_scan()

    assert len(controller.started) == 1
    kind, req = controller.started[0]
    assert kind == "scan"
    assert req.params.frame is None


def test_scan_uses_dialog_selection_and_per_frame_windows() -> None:
    sidebar, controller = _sidebar(LS50_DEVICE)
    sidebar.output.folder_edit.setText(_OUT)
    rect = (0.1, 0.1, 0.5, 0.5)
    sidebar.settings = replace(sidebar._settings, selected_frames=(1, 2, 4), frame_windows={4: rect})

    sidebar._on_scan()

    kind, req = controller.started[0]
    assert kind == "batch"
    assert req.frames == (1, 2, 4)
    assert req.frame_windows == {4: rect}


def test_clear_scan_window_reverts_to_spinbox_mode() -> None:
    sidebar, _ = _sidebar(LS50_DEVICE)
    sidebar.settings = replace(sidebar._settings, selected_frames=(1, 3), frame_windows={1: (0.0, 0.0, 1.0, 1.0)})

    sidebar._on_clear_scan_window()

    assert sidebar._settings.selected_frames == ()
    assert sidebar._settings.frame_windows == {}


def test_ui_edit_preserves_dialog_selection() -> None:
    sidebar, _ = _sidebar(LS50_DEVICE)
    rect = (0.1, 0.1, 0.5, 0.5)
    sidebar.settings = replace(sidebar._settings, selected_frames=(1, 2, 4), frame_windows={4: rect})

    sidebar.output.folder_edit.setText("/tmp/somewhere-else")  # fires _update_settings_from_ui

    assert sidebar._settings.selected_frames == (1, 2, 4)
    assert sidebar._settings.frame_windows == {4: rect}


def test_backend_combo_lists_registry_default() -> None:
    from negpy.infrastructure.scanners.registry import DEFAULT_BACKEND_ID

    sidebar, _ = _sidebar()
    assert sidebar.backend_btn.findData("plustek") >= 0
    assert sidebar._current_backend_id() == DEFAULT_BACKEND_ID


def test_request_devices_routes_the_backend() -> None:
    from negpy.infrastructure.scanners.registry import DEFAULT_BACKEND_ID

    sidebar, controller = _sidebar()
    controller.device_requests = 0
    sidebar._request_devices()
    assert controller.backend_requests[-1] == DEFAULT_BACKEND_ID
    assert controller.device_requests == 1


def test_load_settings_coerces_unavailable_backend(monkeypatch) -> None:
    """A saved Unix-only backend must not stick on Windows."""
    import sys

    if sys.platform != "win32":
        pytest.skip("Windows-only coercion")

    from negpy.infrastructure.scanners.registry import DEFAULT_BACKEND_ID
    from negpy.infrastructure.scanners.settings import ScannerSettings

    sidebar, controller = _sidebar()
    controller.session.repo.save_global_setting(
        "scanner_settings",
        {"backend": "sane", "dpi": 1800, "depth": 16},
    )
    loaded = sidebar._load_settings()
    assert loaded.backend == DEFAULT_BACKEND_ID
    assert isinstance(loaded, ScannerSettings)


def test_backend_change_persists_and_re_enumerates(monkeypatch) -> None:
    from negpy.desktop.view.sidebar import scan as scan_mod

    monkeypatch.setattr(scan_mod, "backend_choices", lambda: [("sane", "SANE"), ("mock", "Mock")])
    sidebar, controller = _sidebar()
    before = controller.device_requests

    sidebar.backend_btn.setCurrentIndex(1)  # fires _on_backend_changed

    assert sidebar._current_backend_id() == "mock"
    assert controller.backend_requests[-1] == "mock"
    assert controller.device_requests == before + 1
    assert controller.session.repo.get_global_setting("scanner_settings")["backend"] == "mock"


def test_ui_edit_preserves_offset_and_drift() -> None:
    sidebar, _ = _sidebar(LS50_DEVICE)
    sidebar.settings = replace(sidebar._settings, frame_offset_mm=1.5, frame_offset_modifier_mm=-0.1)

    sidebar.output.folder_edit.setText("/tmp/somewhere-else")  # fires _update_settings_from_ui

    assert sidebar._settings.frame_offset_mm == 1.5
    assert sidebar._settings.frame_offset_modifier_mm == -0.1


def test_scan_carries_offset_and_drift_into_the_batch_request() -> None:
    # _on_scan() re-reads settings from the UI right before building the
    # request — the rebuild must not wipe dialog-owned fields.
    sidebar, controller = _sidebar(LS50_DEVICE)
    sidebar.output.folder_edit.setText(_OUT)
    sidebar.settings = replace(sidebar._settings, frame_offset_mm=1.5, frame_offset_modifier_mm=0.2)

    sidebar._on_scan()

    kind, req = controller.started[0]
    assert kind == "batch"
    assert req.params.frame_offset_mm == 1.5
    assert req.frame_offset_modifier_mm == 0.2


def test_scan_carries_the_per_frame_corrections_into_the_batch_request() -> None:
    sidebar, controller = _sidebar(LS50_DEVICE)
    sidebar.output.folder_edit.setText(_OUT)
    sidebar.settings = replace(sidebar._settings, frame_offsets={2: -0.4})

    sidebar._on_scan()

    _kind, req = controller.started[0]
    assert req.frame_offsets == {2: -0.4}


def test_eject_now_in_the_eject_menu_calls_controller() -> None:
    sidebar, controller = _sidebar(FULL_DEVICE)
    sidebar.eject_now_act.trigger()
    assert controller.ejected_ids == [FULL_DEVICE.id]


def test_eject_when_done_sits_in_the_eject_menu_of_a_strip_feeder() -> None:
    sidebar, _ = _sidebar(FULL_DEVICE)
    assert sidebar.eject_after_act in sidebar.eject_btn.menu().actions()
    assert sidebar.eject_after_act.isVisible() is True
    sidebar.eject_after_act.setChecked(not sidebar.settings.eject_after_batch)
    assert sidebar.settings.eject_after_batch is sidebar.eject_after_act.isChecked()

    minimal, _ = _sidebar(MINIMAL_DEVICE)
    assert minimal.eject_after_act.isVisible() is False


def test_ae_flag_flows_into_scan_params() -> None:
    sidebar, controller = _sidebar(FULL_DEVICE)
    sidebar.output.folder_edit.setText(_OUT)
    sidebar.ae_btn.setChecked(True)
    sidebar.autofocus_btn.setChecked(True)

    sidebar._on_scan()

    _kind, req = controller.started[0]
    assert req.params.auto_exposure is True
    assert req.params.autofocus is True


def test_unsupported_ae_af_forced_off_in_scan_params() -> None:
    sidebar, controller = _sidebar(MINIMAL_DEVICE)
    sidebar.output.folder_edit.setText(_OUT)
    sidebar.ae_btn.setChecked(True)
    sidebar.autofocus_btn.setChecked(True)

    sidebar._on_scan()

    _kind, req = controller.started[0]
    assert req.params.auto_exposure is False
    assert req.params.autofocus is False


def test_scan_error_resets_ui_and_shows_status(monkeypatch) -> None:
    sidebar, _ = _sidebar(SE_DEVICE)
    sidebar.set_scanning(True)
    popped: list[tuple[str, str]] = []

    def _fake_warning(parent, title, text, *args, **kwargs):
        del parent, args, kwargs
        popped.append((title, text))
        return 0

    monkeypatch.setattr("negpy.desktop.view.sidebar.scan.QMessageBox.warning", _fake_warning)
    sidebar._on_scan_error("USB I/O failed")

    assert sidebar._scanning is False
    assert sidebar.status_strip.showing() == "message"
    assert "Error: USB I/O failed" in sidebar.status_strip.message()
    assert popped == []


def test_lockout_scan_error_shows_message_box(monkeypatch) -> None:
    sidebar, _ = _sidebar(SE_DEVICE)
    popped: list[tuple[str, str]] = []

    def _fake_warning(parent, title, text, *args, **kwargs):
        del parent, args, kwargs
        popped.append((title, text))
        return 0

    monkeypatch.setattr("negpy.desktop.view.sidebar.scan.QMessageBox.warning", _fake_warning)
    msg = "OpticFilm 8100 (GL845) cannot scan with pyOpticfilm in this release — only OpticFilm 8200i SE is validated."
    sidebar._on_scan_error(msg)

    assert f"Error: {msg}" in sidebar.status_strip.message()
    assert popped == [("Scan", msg)]


def test_indeterminate_scan_phase_uses_busy_progress_bar() -> None:
    sidebar, _ = _sidebar(SE_DEVICE, settings={"backend": "plustek"})
    sidebar.set_scanning(True)
    sidebar._on_scan_progress(0.85, "Merging exposures")
    bar = sidebar.status_strip._bar
    assert bar.minimum() == 0
    assert bar.maximum() == 0
    assert bar.format() == "Merging exposures…"


# ── nkscan-only controls ──────────────────────────────────────────────────


def test_a_measured_strip_device_shows_the_nkscan_controls() -> None:
    sidebar, _ = _sidebar(NKSCAN_DEVICE)
    assert sidebar.dust_btn.isVisibleTo(sidebar) is True
    assert sidebar.ir_btn.isVisibleTo(sidebar) is False
    assert sidebar.superfine_btn.isVisibleTo(sidebar) is True
    assert sidebar.samples_btn.isVisibleTo(sidebar) is True
    assert sidebar.format_combo.isVisibleTo(sidebar) is True
    assert [sidebar.samples_btn.findData(n) for n in (1, 2, 4, 8, 16)] == [0, 1, 2, 3, 4]
    assert sidebar.samples_btn.count() == 5
    assert [sidebar.format_combo.itemData(i) for i in range(sidebar.format_combo.count())] == [None, "135", "66"]


def test_the_format_combo_names_each_format() -> None:
    sidebar, _ = _sidebar(NKSCAN_DEVICE)
    assert [sidebar.format_combo.itemText(i) for i in range(sidebar.format_combo.count())] == ["Not Set", "35mm", "6×6"]


def test_nothing_runs_until_the_film_format_is_set() -> None:
    device = replace(NKSCAN_DEVICE, capabilities=replace(NKSCAN_CAPS, exposure_lock=True))
    sidebar, controller = _sidebar(device, settings={"film_format": None})
    sidebar.output.folder_edit.setText(_OUT)
    for start in (sidebar._on_scan, sidebar._on_meter_frame, sidebar._on_set_scan_window):
        sidebar.status_strip.set_message("")
        start()
        assert "Set Film format" in sidebar.status_strip.message()
    assert controller.started == []
    sidebar.format_combo.setCurrentIndex(sidebar.format_combo.findData("66"))
    assert _scan_params(sidebar, controller).params.film_format == "66"


def test_the_film_format_survives_a_holder_that_sets_its_own() -> None:
    fixed = replace(NKSCAN_DEVICE, capabilities=replace(NKSCAN_CAPS, film_formats=()))
    sidebar, controller = _sidebar(fixed, settings={"film_format": "66"})
    assert _scan_params(sidebar, controller).params.film_format is None
    assert sidebar.settings.film_format == "66"


_WB_DEVICE = replace(NKSCAN_DEVICE, capabilities=replace(NKSCAN_CAPS, white_balance_lock=True))


def _scan_params(sidebar, controller):
    sidebar.output.folder_edit.setText(_OUT)
    sidebar._on_scan()
    sidebar.set_scanning(False)
    return controller.started[-1][1]


def test_the_white_balance_lock_starts_from_the_film() -> None:
    sidebar, controller = _sidebar(_WB_DEVICE)
    sidebar.advanced_fold.set_open(True)
    assert sidebar.wb_lock_btn.isVisibleTo(sidebar) is True
    assert _scan_params(sidebar, controller).params.lock_white_balance is False
    sidebar.film_type_btn.setCurrentIndex(sidebar.film_type_btn.findData("positive"))
    assert sidebar.wb_lock_btn.isChecked() is True
    assert _scan_params(sidebar, controller).params.lock_white_balance is True


def test_a_white_balance_lock_choice_stays_with_its_film() -> None:
    sidebar, controller = _sidebar(_WB_DEVICE)
    sidebar.film_type_btn.setCurrentIndex(sidebar.film_type_btn.findData("positive"))
    sidebar.wb_lock_btn.setChecked(False)
    sidebar.film_type_btn.setCurrentIndex(sidebar.film_type_btn.findData("negative"))
    assert sidebar.wb_lock_btn.isChecked() is False
    sidebar.film_type_btn.setCurrentIndex(sidebar.film_type_btn.findData("positive"))
    assert sidebar.wb_lock_btn.isChecked() is False
    assert sidebar.settings.white_balance_lock == {"positive": False}
    assert _scan_params(sidebar, controller).params.lock_white_balance is False


def test_a_device_without_the_lock_hides_it_and_sends_none() -> None:
    sidebar, controller = _sidebar(NKSCAN_DEVICE)
    assert sidebar.wb_lock_btn.isVisibleTo(sidebar) is False
    assert _scan_params(sidebar, controller).params.lock_white_balance is None


_ADVANCED_DEVICE = replace(NKSCAN_DEVICE, capabilities=replace(NKSCAN_CAPS, analog_gain=True, white_balance_lock=True, deband=True))


def test_the_advanced_settings_start_folded_and_hide_where_the_device_has_none() -> None:
    sidebar, _ = _sidebar(_ADVANCED_DEVICE)
    controls = (sidebar.analog_gain_slider, sidebar.wb_lock_btn, sidebar.deband_btn)
    assert sidebar.advanced_fold.button.isVisibleTo(sidebar) is True
    assert not any(c.isVisibleTo(sidebar) for c in controls)
    sidebar.advanced_fold.set_open(True)
    assert all(c.isVisibleTo(sidebar) for c in controls)

    plain, _ = _sidebar(MINIMAL_DEVICE)
    assert plain.advanced_fold.button.isVisibleTo(plain) is False


def test_remove_bands_reaches_the_request_and_hides_with_superfine() -> None:
    sidebar, controller = _sidebar(_ADVANCED_DEVICE)
    assert _scan_params(sidebar, controller).params.deband is True
    sidebar.superfine_btn.setChecked(True)
    assert sidebar.deband_btn.isHidden() is True
    sidebar.superfine_btn.setChecked(False)
    assert sidebar.deband_btn.isHidden() is False
    sidebar.deband_btn.setChecked(False)
    assert sidebar.settings.deband is False
    assert _scan_params(sidebar, controller).params.deband is False


def test_a_device_without_remove_bands_keeps_the_saved_choice() -> None:
    sidebar, _ = _sidebar(NKSCAN_DEVICE, settings={"backend": "nkscan", "deband": False})
    sidebar._update_settings_from_ui()
    assert sidebar.deband_btn.isHidden() is True
    assert sidebar.settings.deband is False


def test_the_request_names_the_film_only_where_the_device_takes_one() -> None:
    sidebar, controller = _sidebar(NKSCAN_DEVICE)
    sidebar.film_type_btn.setCurrentIndex(sidebar.film_type_btn.findData("positive"))
    assert _scan_params(sidebar, controller).film_type == "positive"
    sidebar, controller = _sidebar(MINIMAL_DEVICE)
    assert _scan_params(sidebar, controller).film_type == ""


def test_calibrate_shows_where_the_device_can_and_locks_the_panel_until_done() -> None:
    device = replace(NKSCAN_DEVICE, capabilities=replace(NKSCAN_CAPS, calibrate=True))
    sidebar, controller = _sidebar(device)
    assert sidebar.calibrate_widget.isVisibleTo(sidebar) is True
    sidebar.calibrate_btn.click()
    assert controller.calibrated_ids == [device.id]
    assert sidebar.scan_btn.isEnabled() is False
    controller.scan_calibrated.emit()
    assert sidebar.scan_btn.isEnabled() is True
    plain, _ = _sidebar(NKSCAN_DEVICE)
    assert plain.calibrate_widget.isVisibleTo(plain) is False


def test_a_sane_device_shows_none_of_them() -> None:
    sidebar, _ = _sidebar(FULL_DEVICE)
    assert sidebar.dust_btn.isVisibleTo(sidebar) is False
    assert sidebar.superfine_btn.isVisibleTo(sidebar) is False
    assert sidebar.samples_btn.isVisibleTo(sidebar) is False
    assert sidebar.format_combo.isVisibleTo(sidebar) is False


def test_a_measured_strip_offers_a_frame_list_and_the_strip_dialog() -> None:
    sidebar, _ = _sidebar(NKSCAN_DEVICE, settings={"backend": "nkscan"})
    assert sidebar.frame_spec_edit.isVisibleTo(sidebar) is True
    assert sidebar.scan_window_btn.text() == " Preview Strip…"


def test_a_measured_strip_scans_as_a_batch() -> None:
    sidebar, controller = _sidebar(NKSCAN_DEVICE)
    sidebar.output.folder_edit.setText(_OUT)
    sidebar._on_scan()
    assert [kind for kind, _req in controller.started] == ["batch"]


def test_the_nkscan_options_reach_the_request() -> None:
    sidebar, controller = _sidebar(NKSCAN_DEVICE)
    sidebar.output.folder_edit.setText(_OUT)
    sidebar.dust_btn.setCurrentIndex(sidebar.dust_btn.findData("ice"))
    sidebar.superfine_btn.setChecked(True)
    sidebar.samples_btn.setCurrentIndex(sidebar.samples_btn.findData(4))
    sidebar.format_combo.setCurrentIndex(sidebar.format_combo.findData("66"))

    sidebar._on_scan()
    params = controller.started[-1][1].params
    assert (params.clean, params.superfine, params.samples, params.film_format) == (True, True, 4, "66")


def test_a_saved_clean_never_reaches_a_device_that_cannot_do_it() -> None:
    """The same guard as autofocus: a stale saved value must not become a refused option."""
    sidebar, controller = _sidebar(FULL_DEVICE, settings={"clean": True, "superfine": True, "samples": 8})
    sidebar.output.folder_edit.setText(_OUT)
    sidebar._on_scan()

    params = controller.started[-1][1].params
    assert (params.clean, params.superfine, params.samples, params.film_format) == (False, False, 1, None)


def test_the_nkscan_options_persist() -> None:
    sidebar, _ = _sidebar(NKSCAN_DEVICE)
    sidebar.dust_btn.setCurrentIndex(sidebar.dust_btn.findData("ice"))
    sidebar.samples_btn.setCurrentIndex(sidebar.samples_btn.findData(2))
    assert (sidebar.settings.clean, sidebar.settings.samples) == (True, 2)


def test_a_measured_strip_says_what_scan_would_do_before_a_preview() -> None:
    """Nothing is cropped yet, and the summary quotes the size of one frame."""
    sidebar, _ = _sidebar(NKSCAN_DEVICE, settings={"backend": "nkscan"})
    assert sidebar.scan_window_status.text().startswith("Full frame")
    assert _summary(sidebar).startswith("Whole strip")


# A flatbed film holder: it measures its frames, but cannot tell when the film changes.
HOLDER_CAPS = ScannerCapabilities(
    ir_channel=True,
    supported_dpi=(300, 600, 1200),
    supported_depths=(16,),
    sources=(ScanMode.TRANSPARENCY,),
    max_area_mm=(24.0, 36.0),
    roll_discovery=True,
    strip_pass=True,
    manual_holder=True,
    film_types=tuple(FILM_TYPES),
)
HOLDER_DEVICE = ScannerDevice(id="pixma:04A91908", vendor="CANON", model="Canoscan 9000F", capabilities=HOLDER_CAPS)


def test_one_press_scans_every_frame_of_a_holder_as_a_roll() -> None:
    sidebar, controller = _sidebar(HOLDER_DEVICE, settings={"film_format": ""})
    sidebar.output.folder_edit.setText(_OUT)
    sidebar.scan_btn.click()
    kind, req = controller.started[-1]
    assert kind == "batch" and req.frames == () and req.as_roll
    assert req.params.depth == 16


@pytest.mark.parametrize(("done", "kept"), [(2, ()), (1, (1, 3))])
def test_frame_picks_of_a_holder_last_for_one_complete_batch(done: int, kept: tuple[int, ...]) -> None:
    sidebar, controller = _sidebar(HOLDER_DEVICE)
    sidebar.settings = replace(sidebar.settings, selected_frames=(1, 3))
    controller.scan_batch_finished.emit([f"{n}.tif" for n in range(done)])
    assert sidebar.settings.selected_frames == kept


def test_a_typed_frame_list_reaches_the_batch_without_a_preview() -> None:
    sidebar, controller = _sidebar(NKSCAN_DEVICE)
    sidebar.output.folder_edit.setText(_OUT)
    sidebar.frame_spec_edit.setText("1,3-5")

    sidebar._on_scan()

    assert controller.started[-1][1].frames == (1, 3, 4, 5)
    assert sidebar.settings.selected_frames == (1, 3, 4, 5)


def test_a_selection_from_the_strip_dialog_shows_in_the_frame_box() -> None:
    sidebar, _ = _sidebar(NKSCAN_DEVICE)
    sidebar.settings = replace(sidebar._settings, selected_frames=(1, 2, 3, 6))
    assert sidebar.frame_spec_edit.text() == "1-3,6"


def test_a_measured_strip_scans_the_frames_the_strip_dialog_picked() -> None:
    sidebar, controller = _sidebar(NKSCAN_DEVICE)
    sidebar.settings = replace(sidebar._settings, selected_frames=(2, 4))
    assert sidebar.frame_spec_edit.text() == "2,4"
    sidebar.output.folder_edit.setText(_OUT)
    sidebar._on_scan()
    assert controller.started[-1][1].frames == (2, 4)


def test_a_measured_strip_with_nothing_picked_scans_the_whole_strip() -> None:
    """Its frame count is unknown until the film is measured, so the batch names no frames."""
    sidebar, controller = _sidebar(NKSCAN_DEVICE)
    sidebar.output.folder_edit.setText(_OUT)
    sidebar._on_scan()

    kind, req = controller.started[-1]
    assert kind == "batch" and req.frames == ()


def test_a_feeder_with_nothing_picked_still_uses_its_frame_range() -> None:
    sidebar, controller = _sidebar(LS50_DEVICE)
    sidebar.output.folder_edit.setText(_OUT)
    sidebar._on_scan()

    assert controller.started[-1][1].frames == tuple(range(1, 7))


def test_selecting_a_device_keeps_the_saved_capability_gated_settings() -> None:
    """Populating the form must not persist a value read before the caps flags catch up."""
    saved = {"backend": "nkscan", "clean": True, "superfine": True, "samples": 8}
    sidebar, _ = _sidebar(NKSCAN_DEVICE, settings=saved)

    assert (sidebar.settings.clean, sidebar.settings.superfine, sidebar.settings.samples) == (True, True, 8)
    assert sidebar.dust_btn.currentData() == "ice" and sidebar.superfine_btn.isChecked()
    assert sidebar.samples_btn.currentData() == 8


def test_selecting_a_device_keeps_a_saved_auto_exposure() -> None:
    sidebar, _ = _sidebar(FULL_DEVICE, settings={"auto_exposure": True, "autofocus": False})
    assert sidebar.settings.auto_exposure is True
    assert sidebar.settings.autofocus is False


# ── what is on the film ───────────────────────────────────────────────────


def test_the_film_types_the_transport_takes_are_offered() -> None:
    sidebar, _ = _sidebar(NKSCAN_DEVICE)
    labels = [sidebar.film_type_btn.itemText(i) for i in range(sidebar.film_type_btn.count())]
    assert labels == ["Color negative", "B&W negative", "Slide", "Kodachrome"]
    assert sidebar.film_type_btn.currentData() == "negative"


def test_a_device_that_is_told_nothing_about_the_film_hides_the_control() -> None:
    sidebar, _ = _sidebar(FULL_DEVICE)
    assert sidebar.film_type_btn.isVisibleTo(sidebar) is False


def test_a_film_that_blocks_infrared_disables_ir_and_ice() -> None:
    """Silver grain stops infrared as it stops light, so the mask is the picture again."""
    sidebar, _ = _sidebar(NKSCAN_DEVICE)
    sidebar.dust_btn.setCurrentIndex(sidebar.dust_btn.findData("ice"))

    sidebar.film_type_btn.setCurrentIndex(sidebar.film_type_btn.findData("mono"))

    assert sidebar.dust_btn.isEnabled() is False and sidebar.dust_btn.currentData() == "off"
    assert "blocks infrared" in sidebar.dust_btn.toolTip()


def test_ir_and_ice_are_one_choice() -> None:
    """Both read the same pass, and ICE bakes its repair in, so only one can be asked for."""
    sidebar, _ = _sidebar(NKSCAN_DEVICE)

    sidebar.dust_btn.setCurrentIndex(sidebar.dust_btn.findData("ir"))
    assert (sidebar.settings.capture_ir, sidebar.settings.clean) == (True, False)

    sidebar.dust_btn.setCurrentIndex(sidebar.dust_btn.findData("ice"))
    assert (sidebar.settings.capture_ir, sidebar.settings.clean) == (False, True)

    sidebar.dust_btn.setCurrentIndex(sidebar.dust_btn.findData("off"))
    assert (sidebar.settings.capture_ir, sidebar.settings.clean) == (False, False)


def test_a_saved_ir_and_ice_pair_comes_back_as_ice_alone() -> None:
    saved = {"backend": "nkscan", "capture_ir": True, "clean": True}
    sidebar, _ = _sidebar(NKSCAN_DEVICE, settings=saved)
    assert sidebar.dust_btn.currentData() == "ice"


def test_kodachrome_turns_ice_off_until_the_user_asks_for_it() -> None:
    sidebar, _ = _sidebar(NKSCAN_DEVICE)
    sidebar.dust_btn.setCurrentIndex(sidebar.dust_btn.findData("ice"))
    sidebar.film_type_btn.setCurrentIndex(sidebar.film_type_btn.findData("kodachrome"))
    assert sidebar.dust_btn.isEnabled() is True
    assert sidebar.settings.clean is False
    assert "Kodachrome" in sidebar.dust_btn._tips[2]

    sidebar.dust_btn.setCurrentIndex(sidebar.dust_btn.findData("ice"))
    assert sidebar.settings.clean is True


def test_ice_asked_for_on_kodachrome_is_restored() -> None:
    sidebar, _ = _sidebar(NKSCAN_DEVICE, settings={"backend": "nkscan", "film_type": "kodachrome", "clean": True})
    assert sidebar.dust_btn.currentData() == "ice"


def test_leaving_black_and_white_drops_its_tooltip() -> None:
    sidebar, _ = _sidebar(NKSCAN_DEVICE)
    tip = sidebar.dust_btn.toolTip()
    for film in ("mono", "negative"):
        sidebar.film_type_btn.setCurrentIndex(sidebar.film_type_btn.findData(film))
    assert sidebar.dust_btn.toolTip() == tip


def test_a_saved_bw_film_greys_ir_and_ice_out_on_the_device_it_is_switched_to() -> None:
    """The film gate reads the ICE capability and the film list, so it runs after both."""
    sidebar, _ = _sidebar(settings={"backend": "nkscan", "film_type": "mono"})
    sidebar._on_devices_ready([FULL_DEVICE, NKSCAN_DEVICE])
    sidebar.device_combo.setCurrentIndex(1)

    assert sidebar.film_type_btn.currentData() == "mono"
    assert sidebar.dust_btn.isEnabled() is False and sidebar.dust_btn.currentData() == "off"


def test_colour_negative_leaves_ice_usable_on_the_device_it_is_switched_to() -> None:
    sidebar, _ = _sidebar(settings={"backend": "nkscan", "film_type": "negative"})
    sidebar._on_devices_ready([SE_DEVICE, NKSCAN_DEVICE])
    sidebar.device_combo.setCurrentIndex(1)

    assert sidebar.dust_btn.isEnabled() is True


def test_going_back_to_colour_negative_restores_them() -> None:
    sidebar, _ = _sidebar(NKSCAN_DEVICE)
    sidebar.film_type_btn.setCurrentIndex(sidebar.film_type_btn.findData("mono"))
    sidebar.film_type_btn.setCurrentIndex(sidebar.film_type_btn.findData("negative"))

    assert sidebar.dust_btn.isEnabled() is True


def test_the_film_type_reaches_the_request_and_the_settings() -> None:
    sidebar, controller = _sidebar(NKSCAN_DEVICE)
    sidebar.output.folder_edit.setText(_OUT)
    sidebar.film_type_btn.setCurrentIndex(sidebar.film_type_btn.findData("positive"))
    sidebar._on_scan()

    assert controller.started[-1][1].params.film_type == "positive"
    assert sidebar.settings.film_type == "positive"


# ── group headers ─────────────────────────────────────────────────────


def test_a_row_hides_where_the_device_has_nothing_for_it() -> None:
    sidebar, _ = _sidebar(MINIMAL_DEVICE)
    assert sidebar.film_type_widget.isVisibleTo(sidebar) is False
    assert sidebar.quality_body.isVisibleTo(sidebar) is True


def test_the_film_row_and_framing_appear_where_the_transport_asks_for_them() -> None:
    sidebar, _ = _sidebar(NKSCAN_DEVICE)
    assert sidebar.film_type_widget.isVisibleTo(sidebar) is True
    assert sidebar.framing_body.isVisibleTo(sidebar) is True


def test_no_device_hides_the_framing_card() -> None:
    sidebar, _ = _sidebar()
    sidebar._update_device_caps()
    assert sidebar.film_type_widget.isVisibleTo(sidebar) is False
    assert sidebar.framing_body.isVisibleTo(sidebar) is False


# ── the status strip ──────────────────────────────────────────────────


def test_the_status_row_keeps_its_height_through_every_role() -> None:
    """Three rows that come and go moved the Scan button under the cursor."""
    sidebar, _ = _sidebar(FULL_DEVICE)
    sidebar.show()
    sidebar.layout().activate()
    reserved = sidebar.status_strip.height()
    top_of_button = sidebar.scan_btn.pos().y()

    for step in (
        lambda: sidebar.set_scanning(True),
        lambda: sidebar._on_scan_progress(0.4, "Scanning"),
        lambda: sidebar._on_scan_error("USB I/O failed on a long path that would wrap a label"),
    ):
        step()
        sidebar.layout().activate()
        assert sidebar.status_strip.height() == reserved
        assert sidebar.scan_btn.pos().y() == top_of_button


def test_the_row_prefers_the_pass_then_the_message_then_the_summary() -> None:
    sidebar, _ = _sidebar(FULL_DEVICE)
    assert sidebar.status_strip.showing() == "summary"

    sidebar.status_strip.set_message("Scanned: /tmp/a.tiff")
    assert sidebar.status_strip.showing() == "message"

    sidebar.status_strip.set_progress("Scanning… %p%", 0.5)
    assert sidebar.status_strip.showing() == "progress"  # a running pass outranks the message

    sidebar.status_strip.stop_progress()
    assert sidebar.status_strip.showing() == "message"

    sidebar._update_settings_from_ui()  # the operator edits: the summary is due again
    assert sidebar.status_strip.showing() == "summary"


# ── the commit button ─────────────────────────────────────────────────


def test_the_scan_button_goes_hollow_while_a_scan_runs() -> None:
    """The fill says "this starts a scan"; Stop must not wear it. QSS reads the property."""
    sidebar, _ = _sidebar(FULL_DEVICE)
    assert sidebar.scan_btn.property("scanning") == "false"

    sidebar.set_scanning(True)
    assert sidebar.scan_btn.property("scanning") == "true"
    assert sidebar.scan_btn.text().strip() == "Stop"

    sidebar.set_scanning(False)
    assert sidebar.scan_btn.property("scanning") == "false"
    assert sidebar.scan_btn.text().strip() == "Scan"


def test_the_scan_button_has_a_rule_to_fill_it() -> None:
    """objectName without a matching rule is how it stayed transparent."""
    from negpy.desktop.view.styles.templates import load_stylesheet

    assert "QPushButton#scan_btn" in load_stylesheet()


# ── the summary above the Scan button ─────────────────────────────────


def test_the_summary_counts_the_frames_the_batch_will_scan() -> None:
    sidebar, _ = _sidebar(FULL_DEVICE, settings={"dpi": 4000})
    sidebar.settings = replace(sidebar._settings, selected_frames=(1, 3, 5))
    text = _summary(sidebar)
    assert text.startswith("3 frames  ·  4000 dpi")
    assert "GB" in text or "MB" in text


def test_the_summary_quotes_a_per_frame_size_for_an_unmeasured_strip() -> None:
    sidebar, _ = _sidebar(NKSCAN_DEVICE)
    text = _summary(sidebar)
    assert text.startswith("Whole strip")
    assert "/frame" in text


def test_the_summary_names_the_extra_passes() -> None:
    sidebar, _ = _sidebar(NKSCAN_DEVICE)
    sidebar.dust_btn.setCurrentIndex(sidebar.dust_btn.findData("ir"))
    sidebar.samples_btn.setCurrentIndex(sidebar.samples_btn.findData(4))

    assert "IR" in _summary(sidebar) and "4× sampled" in _summary(sidebar)

    sidebar.dust_btn.setCurrentIndex(sidebar.dust_btn.findData("ice"))

    assert "ICE" in _summary(sidebar) and "IR" not in _summary(sidebar)


def test_the_count_and_the_size_carry_the_weight_in_the_summary() -> None:
    """The two numbers the operator checks before committing are the two that stand out."""
    sidebar, _ = _sidebar(FULL_DEVICE, settings={"dpi": 4000})
    sidebar.settings = replace(sidebar._settings, selected_frames=(1, 3, 5))
    markup = sidebar.status_strip._summary.text()

    assert f'<span style="color: {THEME.text_primary}">3 frames</span>' in markup
    assert markup.count("<span") == 2  # the count and the size, nothing else
    assert "4000 dpi" in _summary(sidebar)


def test_a_single_holder_device_summarizes_one_frame() -> None:
    # The saved 3600 is not offered here, so the nearest stop the device has is shown and used.
    sidebar, _ = _sidebar(MINIMAL_DEVICE)
    assert _summary(sidebar).startswith("1 frame  ·  2400 dpi")
    assert sidebar._dpi() == 2400


def test_the_summary_shrinks_with_the_crop() -> None:
    full, _ = _sidebar(MINIMAL_DEVICE)
    cropped, _ = _sidebar(MINIMAL_DEVICE, settings={"scan_window": [0.0, 0.0, 0.5, 0.5]})
    assert _summary(full) != _summary(cropped)


def test_an_ir_pass_costs_a_fourth_plane() -> None:
    caps = MINIMAL_CAPS
    plain = estimated_frame_bytes(caps, 2400, 16)
    with_ir = estimated_frame_bytes(caps, 2400, 16, capture_ir=True)
    assert with_ir == pytest.approx(plain * 4 / 3, rel=1e-3)


def test_a_window_scales_the_estimate_by_its_area() -> None:
    caps = MINIMAL_CAPS
    assert estimated_frame_bytes(caps, 2400, 16, window=(0.0, 0.0, 0.5, 0.5)) == pytest.approx(
        estimated_frame_bytes(caps, 2400, 16) / 4, rel=1e-3
    )


# ── the film that came out ────────────────────────────────────────────


def test_ejecting_drops_the_frame_selection_of_the_film_that_left() -> None:
    sidebar, _ = _sidebar(FULL_DEVICE)
    sidebar.settings = replace(sidebar._settings, selected_frames=(1, 3), frame_windows={1: (0.1, 0.1, 0.9, 0.9)})
    assert sidebar.settings.selected_frames == (1, 3)

    sidebar._on_ejected(True)

    assert sidebar.settings.selected_frames == ()
    assert sidebar.settings.frame_windows == {}
    assert "Frame selection cleared" in sidebar.status_strip.message()


def test_ejecting_drops_the_per_frame_corrections_of_the_film_that_left() -> None:
    # A per-frame correction registers one strip's own boundaries; the next strip has its own.
    sidebar, _ = _sidebar(FULL_DEVICE, settings={"frame_offsets": {"2": 0.4}})

    sidebar._on_ejected(True)

    assert sidebar.settings.frame_offsets == {}


def test_a_new_app_run_drops_the_per_strip_state_of_the_last_one() -> None:
    settings = {
        "selected_frames": [1, 3],
        "frame_windows": {"1": [0.1, 0.1, 0.9, 0.9]},
        "frame_offsets": {"3": 1.5},
        "frame_offset_mm": 0.5,
        "frame_offset_modifier_mm": 0.1,
    }
    sidebar, _ = _sidebar(FULL_DEVICE, settings=settings)

    assert (sidebar.settings.selected_frames, sidebar.settings.frame_windows, sidebar.settings.frame_offsets) == ((), {}, {})
    assert (sidebar.settings.frame_offset_mm, sidebar.settings.frame_offset_modifier_mm) == (0.5, 0.1)


def test_ejecting_keeps_the_registration_offsets() -> None:
    # Offset and drift belong to the transport's own registration, not to one strip.
    sidebar, _ = _sidebar(FULL_DEVICE, settings={"selected_frames": [1], "frame_offset_mm": 1.5, "frame_offset_modifier_mm": 0.2})

    sidebar._on_ejected(True)

    assert sidebar.settings.frame_offset_mm == 1.5
    assert sidebar.settings.frame_offset_modifier_mm == 0.2


def test_the_unit_returning_the_strip_clears_what_an_eject_clears() -> None:
    settings = {
        "selected_frames": [1, 3],
        "frame_windows": {"1": [0.1, 0.1, 0.9, 0.9]},
        "frame_offset_mm": 1.5,
        "frame_offset_modifier_mm": 0.2,
    }
    sidebar, controller = _sidebar(FULL_DEVICE, settings=settings)
    sidebar.settings = replace(sidebar._settings, frame_offsets={2: 0.4})

    controller.scan_error.emit("returned")
    controller.scan_strip_returned.emit(True)

    assert (sidebar.settings.selected_frames, sidebar.settings.frame_windows, sidebar.settings.frame_offsets) == ((), {}, {})
    assert (sidebar.settings.frame_offset_mm, sidebar.settings.frame_offset_modifier_mm) == (1.5, 0.2)
    assert sidebar.status_strip.message() == "The scanner sat idle long enough to return the strip. Frame selection cleared."


def test_a_returned_strip_not_back_in_asks_for_it_again() -> None:
    sidebar, controller = _sidebar(FULL_DEVICE, settings={"selected_frames": [1, 3]})

    controller.scan_strip_returned.emit(False)

    assert sidebar.settings.selected_frames == ()
    assert sidebar.status_strip.message() == "The scanner returned the strip while idle. Insert it again."


def test_film_removed_outside_negpy_drops_the_frame_selection() -> None:
    sidebar, controller = _sidebar(FULL_DEVICE)
    controller.scan_media_polled.emit(FULL_DEVICE.id, True)
    sidebar.settings = replace(sidebar._settings, selected_frames=(1, 3))

    controller.scan_media_polled.emit(FULL_DEVICE.id, False)

    assert sidebar.settings.selected_frames == ()
    assert "Film removed" in sidebar.status_strip.message()


def test_film_inserted_says_so() -> None:
    sidebar, controller = _sidebar(FULL_DEVICE)
    controller.scan_media_polled.emit(FULL_DEVICE.id, False)
    assert sidebar.status_strip.message() == "No film loaded"

    controller.scan_media_polled.emit(FULL_DEVICE.id, True)

    assert sidebar.status_strip.message() == "Film loaded"


def test_a_film_poll_of_another_device_or_without_a_state_changes_nothing() -> None:
    sidebar, controller = _sidebar(FULL_DEVICE)
    controller.scan_media_polled.emit(FULL_DEVICE.id, True)
    sidebar.settings = replace(sidebar._settings, selected_frames=(1,))

    controller.scan_media_polled.emit("another:device", False)
    controller.scan_media_polled.emit(FULL_DEVICE.id, None)

    assert sidebar.settings.selected_frames == (1,)


def test_the_film_poll_waits_for_the_last_answer() -> None:
    sidebar, controller = _sidebar(FULL_DEVICE)
    # The right panel shows the action row and the cards, never the sidebar itself
    host = QWidget()
    sidebar.action_row.setParent(host)
    host.show()

    sidebar._poll_media()
    sidebar._poll_media()
    assert controller.polled_ids == [FULL_DEVICE.id]

    controller.scan_media_polled.emit(FULL_DEVICE.id, True)
    sidebar._poll_media()
    assert controller.polled_ids == [FULL_DEVICE.id, FULL_DEVICE.id]


def test_no_film_poll_while_the_panel_is_hidden() -> None:
    sidebar, controller = _sidebar(FULL_DEVICE)

    sidebar._poll_media()

    assert controller.polled_ids == []


def test_ejecting_with_nothing_picked_says_only_that() -> None:
    sidebar, _ = _sidebar(FULL_DEVICE)
    sidebar._on_ejected(True)
    assert sidebar.status_strip.message() == "Film ejected"


# ── typed DPI ─────────────────────────────────────────────────────────


def test_a_typed_dpi_outside_the_device_range_cannot_be_entered() -> None:
    sidebar, _ = _sidebar(MINIMAL_DEVICE)  # supported_dpi=(1200, 2400)
    editor = sidebar.dpi_combo.lineEdit()
    assert editor is not None
    assert editor.validator() is not None
    assert editor.validator().validate("99999", 5)[0] != QValidator.State.Acceptable


def test_an_empty_dpi_box_falls_back_to_the_finest_the_device_offers() -> None:
    sidebar, _ = _sidebar(MINIMAL_DEVICE)
    sidebar.dpi_combo.clear()  # nothing selected and nothing typed
    assert sidebar._dpi() == 2400


def test_a_typed_dpi_counts_without_enter() -> None:
    sidebar, _ = _sidebar(MINIMAL_DEVICE)  # supported_dpi=(1200, 2400)
    sidebar.dpi_combo.setCurrentIndex(sidebar.dpi_combo.findData(2400))
    sidebar.dpi_combo.lineEdit().setText("1800")
    assert sidebar._dpi() == 1800


def test_a_device_with_fixed_resolutions_offers_a_choice_with_no_typing() -> None:
    sidebar, controller = _sidebar(SE_DEVICE, settings={"backend": "plustek", "dpi": 1800})
    assert sidebar.dpi_choice.isVisibleTo(sidebar) is True
    assert sidebar.dpi_combo.isVisibleTo(sidebar) is False
    assert sidebar.dpi_choice.isEditable() is False
    assert [sidebar.dpi_choice.itemData(i) for i in range(sidebar.dpi_choice.count())] == [1200, 1800, 3600]
    assert sidebar._dpi() == 1800
    _pick_dpi(sidebar, 3600)
    assert sidebar._dpi() == 3600
    assert sidebar.settings.dpi == 3600
    sidebar.output.folder_edit.setText(_OUT)
    sidebar._on_scan()
    _kind, req = controller.started[0]
    assert req.params.dpi == 3600


def test_a_saved_dpi_off_a_fixed_list_shows_the_nearest_listed_one() -> None:
    sidebar, _ = _sidebar(SE_DEVICE, settings={"backend": "plustek", "dpi": 2000})
    assert sidebar._dpi() == 1800


def test_a_device_with_a_resolution_range_keeps_the_typed_box() -> None:
    sidebar, _ = _sidebar(MINIMAL_DEVICE)
    assert sidebar.dpi_combo.isVisibleTo(sidebar) is True
    assert sidebar.dpi_choice.isVisibleTo(sidebar) is False
    assert sidebar.dpi_combo.isEditable() is True


def test_a_pass_the_device_cannot_run_is_not_shown_at_all() -> None:
    # Disabled-with-a-reason is for a pass the film blocks; one the transport lacks goes away.
    sidebar, _ = _sidebar(MINIMAL_DEVICE)
    assert sidebar.ir_btn.isVisibleTo(sidebar) is False
    assert sidebar.mode_btn.isVisibleTo(sidebar) is False

    sidebar, _ = _sidebar(SE_DEVICE, settings={"backend": "plustek"})
    assert sidebar.ir_btn.isVisibleTo(sidebar) is True
    assert sidebar.mode_btn.isVisibleTo(sidebar) is True


def test_a_film_that_blocks_infrared_leaves_the_control_visible_to_explain_itself() -> None:
    sidebar, _ = _sidebar(NKSCAN_DEVICE)
    sidebar.film_type_btn.setCurrentIndex(sidebar.film_type_btn.findData("mono"))

    assert sidebar.dust_btn.isVisibleTo(sidebar) is True
    assert sidebar.dust_btn.isEnabled() is False


def test_the_format_combo_offers_the_mono_tiff() -> None:
    sidebar, _ = _sidebar(FULL_DEVICE)
    offered = [sidebar.fmt_btn.itemText(i) for i in range(sidebar.fmt_btn.count())]
    assert offered == ["TIFF", "TIFF (mono)"]


@pytest.mark.parametrize("film", ["negative", "positive", "kodachrome"])
def test_color_film_cannot_be_written_as_a_mono_tiff(film: str) -> None:
    sidebar, controller = _sidebar(NKSCAN_DEVICE, settings={"backend": "nkscan", "film_type": "mono", "output_format": "TIFF (mono)"})
    mono = sidebar.fmt_btn.findData("TIFF (mono)")
    assert sidebar.fmt_btn.is_item_enabled(mono) and sidebar.fmt_btn.currentIndex() == mono

    sidebar.film_type_btn.setCurrentIndex(sidebar.film_type_btn.findData(film))

    assert not sidebar.fmt_btn.is_item_enabled(mono)
    assert sidebar.settings.output_format == "TIFF"
    sidebar.output.folder_edit.setText(_OUT)
    sidebar._on_scan()
    _kind, req = controller.started[0]
    assert req.output_format == "TIFF"

    sidebar.film_type_btn.setCurrentIndex(sidebar.film_type_btn.findData("mono"))
    assert sidebar.fmt_btn.is_item_enabled(mono)


def test_a_saved_mono_tiff_does_not_open_on_color_film() -> None:
    sidebar, _ = _sidebar(NKSCAN_DEVICE, settings={"backend": "nkscan", "film_type": "negative", "output_format": "TIFF (mono)"})
    assert sidebar.fmt_btn.currentData() == "TIFF"


def test_a_device_that_takes_no_film_type_keeps_the_mono_tiff() -> None:
    sidebar, _ = _sidebar(SE_DEVICE, settings={"backend": "plustek", "output_format": "TIFF (mono)"})
    assert sidebar.fmt_btn.currentData() == "TIFF (mono)"


def test_the_chosen_format_reaches_the_batch_request() -> None:
    sidebar, controller = _sidebar(LS50_DEVICE)
    sidebar.output.folder_edit.setText(_OUT)
    sidebar.fmt_btn.setCurrentIndex(sidebar.fmt_btn.findData("TIFF (mono)"))

    sidebar._on_scan()

    _kind, req = controller.started[0]
    assert req.output_format == "TIFF (mono)"


def test_the_strip_tile_height_survives_the_dialog() -> None:
    sidebar, _ = _sidebar(FULL_DEVICE, settings={"strip_tile_height": 260})
    assert sidebar.settings.strip_tile_height == 260


# ── exposure lock ─────────────────────────────────────────────────────────

LOCKING_DEVICE = replace(NKSCAN_DEVICE, capabilities=replace(NKSCAN_CAPS, exposure_lock=True))
_LOCK = {"red": 142562, "green": 356069, "blue": 387643}


def _meter_frame(sidebar: ScanSidebar, monkeypatch, frame: int = 2) -> None:
    from negpy.desktop.view.sidebar import scan as scan_module

    monkeypatch.setattr(scan_module.QInputDialog, "getInt", lambda *_a, **_k: (frame, True))
    sidebar.exposure_meter_btn.click()


def test_meter_frame_while_the_scanner_is_busy_leaves_the_panel_idle(monkeypatch) -> None:
    sidebar, controller = _sidebar(LOCKING_DEVICE)

    def busy(_req) -> None:
        raise RuntimeError("A scanner request is already active")

    controller.start_meter = busy
    _meter_frame(sidebar, monkeypatch)

    assert sidebar._scanning is False
    assert "busy" in sidebar.status_strip.message()


@pytest.mark.parametrize("folder", ["~/Scans", "relative/scans", "/no/such/negpy-folder"])
def test_scan_refuses_an_output_folder_that_is_not_an_existing_absolute_path(folder) -> None:
    sidebar, controller = _sidebar(FULL_DEVICE)
    sidebar.output.folder_edit.setText(folder)
    sidebar._on_scan()
    assert controller.started == []
    assert "Output folder" in sidebar.status_strip.message()


def test_the_exposure_lock_row_shows_only_where_the_backend_offers_it() -> None:
    locking, _ = _sidebar(LOCKING_DEVICE)
    plain, _ = _sidebar(NKSCAN_DEVICE)
    assert locking.exposure_lock_widget.isVisibleTo(locking)
    assert not plain.exposure_lock_widget.isVisibleTo(plain)


def test_meter_frame_meters_the_picked_frame_of_the_film_loaded(monkeypatch) -> None:
    sidebar, controller = _sidebar(LOCKING_DEVICE, settings={"frame_offset_mm": 0.5, "frame_offset_modifier_mm": 0.1})
    sidebar.settings = replace(sidebar._settings, frame_offsets={3: 0.2})

    _meter_frame(sidebar, monkeypatch, frame=3)

    kind, req = controller.started[-1]
    assert kind == "meter"
    assert (req.device_id, req.params.frame, req.params.film_type) == (LOCKING_DEVICE.id, 3, "negative")
    assert (req.params.frame_offset_mm, req.frame_offset_modifier_mm, req.frame_offsets) == (0.5, 0.1, {3: 0.2})
    assert sidebar._scanning


def test_a_metered_frame_locks_every_later_scan_of_that_device(monkeypatch) -> None:
    sidebar, controller = _sidebar(LOCKING_DEVICE)
    _meter_frame(sidebar, monkeypatch)

    controller.scan_exposure_metered.emit(_LOCK, 2)

    assert not sidebar._scanning
    assert (sidebar.settings.exposure_lock, sidebar.settings.exposure_lock_device, sidebar.settings.exposure_lock_frame) == (
        _LOCK,
        LOCKING_DEVICE.id,
        2,
    )
    assert "frame 2" in sidebar.exposure_lock_status.text()
    assert sidebar.exposure_unlock_btn.isEnabled()
    sidebar.output.folder_edit.setText(_OUT)
    sidebar._on_scan()
    assert controller.started[-1][1].params.exposures == _LOCK


def test_a_lock_metered_on_another_scanner_is_not_sent() -> None:
    sidebar, controller = _sidebar(LOCKING_DEVICE, settings={"exposure_lock": _LOCK, "exposure_lock_device": "usb:other"})
    sidebar.output.folder_edit.setText(_OUT)

    sidebar._on_scan()

    assert controller.started[-1][1].params.exposures is None
    assert not sidebar.exposure_unlock_btn.isEnabled()


def test_unlock_forgets_the_lock() -> None:
    sidebar, controller = _sidebar(
        LOCKING_DEVICE, settings={"exposure_lock": _LOCK, "exposure_lock_device": LOCKING_DEVICE.id, "exposure_lock_frame": 2}
    )

    sidebar.exposure_unlock_btn.click()

    assert sidebar.settings.exposure_lock is None
    assert controller.session.repo.get_global_setting("scanner_settings")["exposure_lock"] is None
    sidebar.output.folder_edit.setText(_OUT)
    sidebar._on_scan()
    assert controller.started[-1][1].params.exposures is None


def test_a_failed_metering_keeps_the_lock_it_had(monkeypatch) -> None:
    sidebar, controller = _sidebar(
        LOCKING_DEVICE, settings={"exposure_lock": _LOCK, "exposure_lock_device": LOCKING_DEVICE.id, "exposure_lock_frame": 2}
    )
    _meter_frame(sidebar, monkeypatch)

    controller.scan_meter_error.emit("no film")

    assert not sidebar._scanning
    assert sidebar.settings.exposure_lock == _LOCK
    assert "no film" in sidebar.status_strip.message()


def test_the_debug_log_shows_only_for_nkscan(monkeypatch: pytest.MonkeyPatch) -> None:
    levels: list[str] = []
    monkeypatch.setattr("negpy.infrastructure.scanners.nkscan_log.set_level", lambda level: levels.append(level) or True)
    sidebar, _ = _sidebar(settings={"backend": "plustek", "nkscan_log_level": "trace"})
    assert sidebar.debug_log_widget.isVisibleTo(sidebar) is False
    assert levels == []

    sidebar, _ = _sidebar(settings={"backend": "nkscan", "nkscan_log_level": "trace"})
    assert sidebar.debug_log_widget.isVisibleTo(sidebar) is True
    assert sidebar.debug_log_btn.currentIndex() == 2
    assert levels == ["trace"]


def test_a_chosen_debug_log_level_is_saved_and_applied(monkeypatch: pytest.MonkeyPatch) -> None:
    levels: list[str] = []
    monkeypatch.setattr("negpy.infrastructure.scanners.nkscan_log.set_level", lambda level: levels.append(level) or True)
    sidebar, _ = _sidebar(settings={"backend": "nkscan"})

    sidebar.debug_log_btn.setCurrentIndex(1)

    assert sidebar.settings.nkscan_log_level == "debug"
    assert levels[-1] == "debug"


def test_a_debug_log_that_cannot_start_falls_back_to_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("negpy.infrastructure.scanners.nkscan_log.set_level", lambda level: level == "off")
    sidebar, _ = _sidebar(settings={"backend": "nkscan"})

    sidebar.debug_log_btn.setCurrentIndex(2)

    assert sidebar.debug_log_btn.currentIndex() == 0
    assert sidebar.settings.nkscan_log_level == "off"


def test_a_saved_debug_log_that_cannot_start_shows_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("negpy.infrastructure.scanners.nkscan_log.set_level", lambda level: level == "off")
    sidebar, _ = _sidebar(settings={"backend": "nkscan", "nkscan_log_level": "trace"})

    assert sidebar.debug_log_btn.currentIndex() == 0
    assert sidebar.settings.nkscan_log_level == "off"


def test_scan_as_roll_writes_into_the_roll_subfolder() -> None:
    sidebar, controller = _sidebar(FULL_DEVICE)
    sidebar.output.folder_edit.setText(_OUT)
    sidebar.output.roll_edit.setText("Portra 1")

    sidebar._on_scan()

    _, req = controller.started[0]
    assert req.as_roll is True
    assert req.output_folder == os.path.join(_OUT, "Portra 1")


def test_separate_photos_write_into_the_folder_and_carry_no_roll_name() -> None:
    sidebar, controller = _sidebar(MINIMAL_DEVICE)
    sidebar.output.folder_edit.setText(_OUT)
    sidebar.output.set_as_roll(False)

    sidebar._on_scan()

    _, req = controller.started[0]
    assert req.as_roll is False
    assert req.output_folder == _OUT
    assert req.roll_name == ""


def test_scan_as_roll_refuses_an_unsafe_roll_name() -> None:
    sidebar, controller = _sidebar(MINIMAL_DEVICE)
    sidebar.output.folder_edit.setText(_OUT)
    sidebar.output.roll_edit.setText("../escape")

    sidebar._on_scan()

    assert controller.started == []


def test_one_roll_with_no_name_scans_into_the_output_folder_itself(tmp_path) -> None:
    roll = tmp_path / "Portra 1"
    roll.mkdir()
    sidebar, controller = _sidebar(MINIMAL_DEVICE)
    sidebar.output.folder_edit.setText(str(roll))

    sidebar._on_scan()

    _, req = controller.started[0]
    assert req.as_roll is True
    assert req.output_folder == str(roll)
    assert req.roll_name == "Portra 1"


def test_a_scan_locks_its_setup_until_it_stops() -> None:
    sidebar, _ = _sidebar(MINIMAL_DEVICE)
    sidebar.set_scanning(True)
    assert not sidebar.quality_body.isEnabled() and not sidebar.device_body.isEnabled()
    assert sidebar.scan_btn.isEnabled()
    sidebar.set_scanning(False)
    assert sidebar.quality_body.isEnabled() and sidebar.device_body.isEnabled()


def test_an_active_exposure_lock_shows_above_scan() -> None:
    sidebar, _ = _sidebar(
        LOCKING_DEVICE, settings={"exposure_lock": _LOCK, "exposure_lock_device": LOCKING_DEVICE.id, "exposure_lock_frame": 2}
    )
    assert "Exposure locked (frame 2)" in _summary(sidebar)
    assert sidebar.exposure_lock_status.property("hint") == "warning"

    sidebar.exposure_unlock_btn.click()

    assert "Exposure locked" not in _summary(sidebar)
    assert sidebar.exposure_lock_status.property("hint") == "muted"


def test_a_pattern_without_the_sequence_refuses_the_scan_before_it_starts() -> None:
    sidebar, controller = _sidebar(SE_DEVICE, settings={"backend": "plustek"})
    sidebar.output.folder_edit.setText(_OUT)
    sidebar.pattern_edit.setText("fixed_name")

    sidebar._on_scan()

    assert controller.started == []
    assert sidebar._scanning is False


def test_frames_past_the_holders_slots_refuse_the_scan() -> None:
    sidebar, controller = _sidebar(FULL_DEVICE)
    capacity = FULL_DEVICE.capabilities.adapter_frame_capacity
    if not capacity or FULL_DEVICE.capabilities.roll_discovery:
        pytest.skip("needs a holder with a fixed slot count")
    sidebar.output.folder_edit.setText(_OUT)
    sidebar.frame_spec_edit.setText(f"1-{capacity + 1}")

    assert sidebar.scan_btn.isEnabled() is False
    sidebar._on_scan()
    assert controller.started == []


PLUSTEK_CAPS = ScannerCapabilities(
    ir_channel=False,
    supported_dpi=(1800, 3600, 7200),
    supported_depths=(16,),
    sources=(ScanMode.TRANSPARENCY,),
    max_area_mm=(24.0, 36.0),
    auto_exposure=True,
    multi_exposure=True,
    max_n_passes=9,
    max_samples=2,
)
PLUSTEK_DEVICE = ScannerDevice(id="plustek:1", vendor="Plustek", model="OpticFilm 8100", capabilities=PLUSTEK_CAPS)

PLUSTEK_BUTTON_CAPS = replace(PLUSTEK_CAPS, button_scan=True)
PLUSTEK_BUTTON_DEVICE = ScannerDevice(id="plustek:2", vendor="Plustek", model="OpticFilm 8200i", capabilities=PLUSTEK_BUTTON_CAPS)


def _preset(sidebar: ScanSidebar) -> str:
    return sidebar.quality_btn.currentData()


def test_quality_presets_set_the_controls_and_any_manual_change_reads_custom():
    sidebar, _ = _sidebar(PLUSTEK_DEVICE)

    assert not sidebar.quality_widget.isHidden()
    sidebar.quality_btn.setCurrentIndex(sidebar.quality_btn.findData("max"))
    assert sidebar._capture_mode() == ScanCaptureMode.MULTI_PASS
    assert sidebar._passes_slider_value() == 2 and sidebar._samples() == 2 and sidebar.ae_btn.isChecked()
    assert "Max quality" in sidebar.quality_hint.text()

    sidebar.quality_btn.setCurrentIndex(sidebar.quality_btn.findData("dense"))
    assert sidebar._capture_mode() == ScanCaptureMode.ADAPTIVE_ME and not sidebar.ae_btn.isChecked()
    assert _preset(sidebar) == "dense"

    sidebar.quality_btn.setCurrentIndex(sidebar.quality_btn.findData("fast"))
    assert _preset(sidebar) == "fast" and sidebar._samples() == 1 and not sidebar.ae_btn.isChecked()

    sidebar.ae_btn.setChecked(True)
    assert _preset(sidebar) == "clean"
    sidebar.passes_slider.setValue(3)
    sidebar._set_capture_mode(ScanCaptureMode.MULTI_PASS)
    sidebar._update_settings_from_ui()
    assert _preset(sidebar) == "custom"
    assert sidebar.quality_hint.text().startswith("Custom")


def test_a_scanner_without_auto_exposure_lists_no_profile_that_needs_it():
    caps = replace(PLUSTEK_CAPS, auto_exposure=False)
    sidebar, _ = _sidebar(replace(PLUSTEK_DEVICE, capabilities=caps), settings={"samples": 2, "auto_exposure": True})

    combo = sidebar.quality_btn
    assert not sidebar.quality_widget.isHidden()
    assert [combo.itemData(i) for i in range(combo.count())] == ["fast", "quick", "dense", "dense_max", "custom"]
    assert _preset(sidebar) == "quick"
    combo.setCurrentIndex(combo.findData("dense"))
    assert sidebar._capture_mode() == ScanCaptureMode.ADAPTIVE_ME
    assert str(combo.itemData(3, Qt.ItemDataRole.ToolTipRole)).startswith("Dense film max")


def test_quality_presets_are_hidden_for_other_scanners():
    sidebar, _ = _sidebar(FULL_DEVICE)

    assert sidebar.quality_widget.isHidden() and sidebar.quality_hint.isHidden()


def test_quality_hint_scales_with_the_resolution_and_warns_above_3600():
    sidebar, _ = _sidebar(PLUSTEK_DEVICE)
    sidebar.quality_btn.setCurrentIndex(sidebar.quality_btn.findData("max"))
    assert "about 13 min" in sidebar.quality_hint.text() and "3600 dpi" in sidebar.quality_hint.text()

    sidebar.dpi_combo.setCurrentText("1800")
    assert "about 6 min" in sidebar.quality_hint.text()

    sidebar.dpi_combo.setCurrentText("7200")
    text = sidebar.quality_hint.text()
    assert "about 26 min" in text and "no extra detail" in text

    sidebar.quality_btn.setCurrentIndex(sidebar.quality_btn.findData("dense_max"))
    assert sidebar._capture_mode() == ScanCaptureMode.ADAPTIVE_MULTI_PASS and sidebar._passes_slider_value() == 2


def test_quality_preset_reflects_saved_settings_when_the_device_connects():
    saved = {"samples": 2, "auto_exposure": True, "multi_exposure_mode": "off", "n_passes": 1}
    sidebar, _ = _sidebar(PLUSTEK_DEVICE, settings=saved)

    assert sidebar._samples() == 2 and sidebar.ae_btn.isChecked()
    assert _preset(sidebar) == "low_noise"
    assert sidebar.quality_hint.text().startswith("Low noise")


def test_quick_low_noise_preset_is_multi_sampling_alone():
    sidebar, _ = _sidebar(PLUSTEK_DEVICE)
    sidebar.quality_btn.setCurrentIndex(sidebar.quality_btn.findData("quick"))

    assert sidebar._capture_mode() == ScanCaptureMode.SINGLE_PASS
    assert sidebar._samples() == 2 and not sidebar.ae_btn.isChecked()
    assert _preset(sidebar) == "quick" and "about 2 min" in sidebar.quality_hint.text()


def test_quality_hint_states_the_snr_gain():
    sidebar, _ = _sidebar(PLUSTEK_DEVICE)
    sidebar.quality_btn.setCurrentIndex(sidebar.quality_btn.findData("quick"))

    assert "SNR about ×2 vs Fast (estimate)" in sidebar.quality_hint.text()


def test_quality_dropdown_lists_time_and_snr_for_each_preset_and_follows_dpi():
    sidebar, _ = _sidebar(PLUSTEK_DEVICE)
    tips = [str(sidebar.quality_btn.itemData(i, Qt.ItemDataRole.ToolTipRole) or "") for i in range(sidebar.quality_btn.count())]

    assert any(t.startswith("Max quality") and "about 13 min" in t and "SNR about ×5-8" in t for t in tips)
    assert all(len(sidebar.quality_btn.itemText(i)) < 20 for i in range(sidebar.quality_btn.count())), "the face keeps the short names"

    sidebar.dpi_combo.setCurrentText("1800")
    tips = [str(sidebar.quality_btn.itemData(i, Qt.ItemDataRole.ToolTipRole) or "") for i in range(sidebar.quality_btn.count())]
    assert any(t.startswith("Max quality") and "about 6 min" in t for t in tips)


# ── scanner button poll ──────────────────────────────


def test_button_toggle_visible_and_checked_only_for_button_scan_device() -> None:
    sidebar, _ = _sidebar(PLUSTEK_BUTTON_DEVICE)
    assert sidebar.button_btn.isVisibleTo(sidebar) is True
    assert sidebar.button_btn.isChecked() is True

    sidebar, _ = _sidebar(FULL_DEVICE)
    assert sidebar.button_btn.isVisibleTo(sidebar) is False


def test_poll_button_asks_the_controller_once() -> None:
    sidebar, controller = _sidebar(PLUSTEK_BUTTON_DEVICE)
    sidebar._poll_button()
    assert controller.button_polls == [PLUSTEK_BUTTON_DEVICE.id]

    sidebar._poll_button()  # a poll is already in flight: nothing
    assert controller.button_polls == [PLUSTEK_BUTTON_DEVICE.id]


def test_button_polled_starts_one_scan_then_waits_for_release() -> None:
    sidebar, controller = _sidebar(PLUSTEK_BUTTON_DEVICE)
    started: list = []
    sidebar._on_scan = lambda: started.append(1)

    sidebar._on_button_polled(PLUSTEK_BUTTON_DEVICE.id, True)
    assert len(started) == 1

    sidebar._on_button_polled(PLUSTEK_BUTTON_DEVICE.id, True)  # still held down
    assert len(started) == 1

    sidebar._on_button_polled(PLUSTEK_BUTTON_DEVICE.id, False)  # released
    sidebar._button_blocked_until = 0.0  # the 2.5 s re-arm window has passed
    sidebar._on_button_polled(PLUSTEK_BUTTON_DEVICE.id, True)
    assert len(started) == 2


def test_button_polled_ignored_while_scanning() -> None:
    sidebar, _ = _sidebar(PLUSTEK_BUTTON_DEVICE)
    started: list = []
    sidebar._on_scan = lambda: started.append(1)

    sidebar.set_scanning(True)
    sidebar._on_button_polled(PLUSTEK_BUTTON_DEVICE.id, True)
    assert started == []


def test_poll_button_skipped_when_toggle_is_off() -> None:
    sidebar, controller = _sidebar(PLUSTEK_BUTTON_DEVICE)
    sidebar.button_btn.setChecked(False)
    sidebar._poll_button()
    assert controller.button_polls == []


# ── one-slide adapters (MA-21, SF-210) ────────────────────────────────────

_SLIDE_CAPS = replace(NKSCAN_CAPS, roll_discovery=False, film_formats=(), fixed_gate=True, exposure_lock=True)
MOUNT_DEVICE = replace(NKSCAN_DEVICE, capabilities=replace(_SLIDE_CAPS, can_eject=False))
SLIDE_FEEDER_DEVICE = replace(NKSCAN_DEVICE, capabilities=_SLIDE_CAPS)
_STRIP_LEFTOVERS = {
    "backend": "nkscan",
    "selected_frames": [2, 3],
    "frame_offset_mm": 4.0,
    "frame_offset_modifier_mm": 0.5,
    "frame_offsets": {"1": 2.0},
    "scan_window": [0.1, 0.2, 0.9, 0.8],
}


@pytest.mark.parametrize(("device", "kind"), [(MOUNT_DEVICE, "scan"), (SLIDE_FEEDER_DEVICE, "batch")])
def test_a_slide_adapter_scans_its_one_frame_without_leftover_framing(device, kind) -> None:
    sidebar, controller = _sidebar(device, settings=_STRIP_LEFTOVERS)
    sidebar.output.folder_edit.setText(_OUT)
    sidebar._on_scan()

    got, req = controller.started[0]
    assert got == kind
    assert req.params.frame_offset_mm == 0.0
    assert req.params.window is None
    if kind == "batch":
        assert (req.frames, req.frame_offset_modifier_mm, req.frame_offsets) == ((1,), 0.0, {})
        assert req.eject_when_done is True


def test_a_slide_adapter_offers_nothing_to_frame() -> None:
    for device, ejects in ((MOUNT_DEVICE, False), (SLIDE_FEEDER_DEVICE, True)):
        sidebar, _ = _sidebar(device)
        assert sidebar.frame_spec_widget.isVisibleTo(sidebar) is False
        assert sidebar.scan_window_widget.isVisibleTo(sidebar) is False
        assert sidebar.scan_window_status.isVisibleTo(sidebar) is False
        assert sidebar.eject_after_act.isVisible() is ejects


def test_a_slide_adapter_meters_its_one_frame_without_asking(monkeypatch) -> None:
    from negpy.desktop.view.sidebar import scan as scan_module

    monkeypatch.setattr(scan_module.QInputDialog, "getInt", lambda *_a, **_k: pytest.fail("asked for a frame number"))
    sidebar, controller = _sidebar(MOUNT_DEVICE, settings=_STRIP_LEFTOVERS)
    sidebar.exposure_meter_btn.click()
    _kind, req = controller.started[0]
    assert (req.params.frame, req.params.frame_offset_mm, req.frame_offsets) == (1, 0.0, {})


@pytest.mark.parametrize("film, expected", [("bw", "mono"), ("slide", "positive")])
def test_the_film_of_a_new_roll_waits_for_the_scanner(film: str, expected: str) -> None:
    """A form edit before the scanner shows must not put the film back to negative."""
    sidebar, _ = _sidebar(replace(SE_DEVICE, capabilities=replace(SE_DEVICE.capabilities, film_types=())))
    sidebar.reset_for_new_roll(film)
    sidebar.pattern_edit.setText("frame")
    assert sidebar._settings.film_type == expected


def test_the_film_of_a_new_roll_waits_for_a_scanner_that_went_away() -> None:
    device = replace(SE_DEVICE, capabilities=replace(SE_DEVICE.capabilities, film_types=tuple(FILM_TYPES)))
    sidebar, _ = _sidebar(device)
    sidebar._on_devices_ready([])
    sidebar.reset_for_new_roll("bw")
    sidebar._on_devices_ready([device])
    assert sidebar.film_type_btn.currentData() == "mono"
