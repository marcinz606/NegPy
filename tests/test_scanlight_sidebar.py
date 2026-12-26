"""Smoke tests that the Scanlight capture sidebar actually builds (not just imports).

These instantiate the widget with a mock controller so a typo in `_init_ui` /
`_update_settings_from_ui` (e.g. a bad THEME attribute) fails CI instead of only
at app launch.
"""

import sys
from dataclasses import replace
from unittest.mock import ANY, MagicMock

import pytest
from PyQt6.QtWidgets import QApplication

from negpy.desktop.view.sidebar.scanlight import _BUILTIN_PRESETS, ScanlightSidebar
from negpy.infrastructure.capture.base import BulbRelease
from negpy.infrastructure.capture.settings import ScanlightSettings, WhiteCaptureMode
from negpy.services.capture.presets import ScanlightPreset

if not QApplication.instance():
    _app = QApplication(sys.argv)


def _sidebar(adopt=True, scanlight=True):
    ctrl = MagicMock()
    ctrl.session.repo.get_global_setting.return_value = {}
    w = ScanlightSidebar(ctrl)
    if scanlight:  # as a poll that found the Scanlight leaves it
        w._set_rgb_mode(True)
    w._exposure_chosen = True  # these tests are not about metering; the unmetered tests clear it
    if adopt:  # every built-in in the dropdown, as a user who picked them all under +
        w._settings = replace(w._settings, adopted_presets=tuple(_BUILTIN_PRESETS))
        w._reload_presets()
    return w


@pytest.mark.parametrize("gphoto_available", [False, True])
def test_construction_does_not_show_orphan_hint(top_level_show_spy, monkeypatch, gphoto_available):
    monkeypatch.setattr(ScanlightSidebar, "_gphoto_available", staticmethod(lambda: gphoto_available))
    _sidebar()

    assert top_level_show_spy.events == []


def _poll(usb_ok=False, usb_model="", light_ok=True, light_detail="fw", usb_claimed_elsewhere=False):
    return {
        "usb_ok": usb_ok,
        "usb_model": usb_model,
        "light_ok": light_ok,
        "light_detail": light_detail,
        "usb_claimed_elsewhere": usb_claimed_elsewhere,
    }


def test_the_scanlight_cards_wait_for_a_poll_that_finds_the_light():
    w = _sidebar(scanlight=False)

    assert not w._rgb_mode
    assert w.light_body.isHidden() and w.keep_light_btn.isHidden()
    assert w._rgb_hint.isHidden()  # nothing is known about the light yet


def test_a_first_poll_without_a_scanlight_shows_the_rgb_hint():
    w = _sidebar(scanlight=False)
    w._on_poll_status(_poll(light_ok=False))

    assert not w._rgb_mode
    assert w.light_body.isHidden()
    assert not w._rgb_hint.isHidden()


def test_a_first_poll_with_a_scanlight_shows_its_cards():
    w = _sidebar(scanlight=False)
    w._on_poll_status(_poll(light_ok=True))

    assert w._rgb_mode
    assert not w.light_body.isHidden() and not w.keep_light_btn.isHidden()
    assert w._rgb_hint.isHidden()


def test_sidebar_builds_with_all_controls():
    w = _sidebar()
    for attr in (
        "r_slider",
        "g_slider",
        "b_slider",
        "w_slider",
        "shutter_stepper",
        "iso_stepper",
        "aperture_stepper",
        "lv_btn",
        "lv_image",
        "cam_status",
        "light_status",
        "preset_new_btn",
        "calib_window",
        "gate_hint",
    ):
        assert hasattr(w, attr), attr


def test_manual_rgb_is_offered_only_without_a_scanlight(tmp_path):
    w = _sidebar()
    assert w.manual_rgb_btn.isHidden()  # automatic Scanlight path is on
    w._set_rgb_mode(False)
    assert not w.manual_rgb_btn.isHidden()
    w._set_rgb_mode(True)
    assert w.manual_rgb_btn.isHidden()


def test_manual_rgb_scan_requests_one_channel_and_advances(tmp_path):
    w = _sidebar()
    w._set_rgb_mode(False)
    w.output.folder_edit.setText(str(tmp_path))
    w._camera_verified = True
    w.manual_rgb_btn.setChecked(True)
    assert w.scan_btn.isEnabled()
    assert w.scan_btn.text().strip() == "Scan R"

    w.scan_btn.click()
    req = w.controller.start_capture.call_args.args[0]
    assert req.manual_rgb is True
    assert req.rgb_mode is True
    assert req.channels == ("R",)
    frame = w._manual_rgb_frame
    assert frame is not None

    w._on_finished([str(tmp_path / f"Roll001_Frame{frame:03d}_R.ARW")])
    assert w.scan_btn.text().strip() == "Scan G"
    w.scan_btn.click()
    second = w.controller.start_capture.call_args.args[0]
    assert (second.manual_rgb, second.channels, second.frame_number) == (True, ("G",), frame)

    w._on_finished([str(tmp_path / f"Roll001_Frame{frame:03d}_G.ARW")])
    w.scan_btn.click()
    third = w.controller.start_capture.call_args.args[0]
    assert (third.manual_rgb, third.channels, third.frame_number) == (True, ("B",), frame)

    w._on_finished([str(tmp_path / f"Roll001_Frame{frame:03d}_B.ARW")])
    assert w.scan_btn.text().strip() == "Scan R"  # next frame starts at red again
    assert w._manual_rgb_frame is None


def test_normal_mode_relaxes_gate_to_camera_and_folder(tmp_path):
    w = _sidebar()
    w.output.folder_edit.setText(str(tmp_path))
    w._camera_verified = True
    # RGB mode: the Scanlight + a preset are required → still blocked.
    assert "connect the Scanlight" in " ".join(w._missing_requirements())
    # No Scanlight → normal white-light mode: only camera + output are needed.
    w._set_rgb_mode(False)
    assert not w._rgb_mode
    assert w._missing_requirements() == []


def test_normal_mode_clears_stale_light_status():
    w = _sidebar()
    w._on_light_set(255, 118, 86, 0)  # RGB framing set "Light: R255 G118 B86"
    assert "Light:" in w.status_strip.message()
    w._set_rgb_mode(False)  # Scanlight unplugged → normal mode
    assert w.status_strip.message() == ""  # the stale light status is dropped


def test_normal_mode_capture_request_is_single_no_triplet(tmp_path):
    w = _sidebar()
    w.output.folder_edit.setText(str(tmp_path))
    w._camera_verified = True
    w._set_rgb_mode(False)
    w._start_capture(retake=False)
    req = w.controller.start_capture.call_args[0][0]
    assert not req.rgb_mode and not req.white_mode  # one plain white-light frame, not the RGB triplet


def test_update_settings_from_ui_reads_every_widget():
    w = _sidebar()
    w.r_slider.setValue(123)
    w.w_slider.setValue(77)
    w._update_settings_from_ui()
    assert w._settings.r_level == 123
    assert w._settings.w_level == 77


def test_live_view_popup_has_capture_toolbar():
    w = _sidebar()
    for attr in ("scan_btn", "retake_btn", "status"):
        assert hasattr(w.lv_window, attr), attr
    assert not hasattr(w.lv_window, "zoom_btn")  # digital zoom removed
    assert not hasattr(w.lv_window, "mag_btn")  # magnifier button removed (click-to-magnify)


def test_scan_button_stays_the_enter_key_default():
    # Regression for issue #997: clicking Retake must not steal Qt's implicit
    # default-button status from Scan, or Enter keeps retaking afterwards.
    w = _sidebar()
    assert w.lv_window.scan_btn.isDefault()
    assert not w.lv_window.retake_btn.autoDefault()
    w.lv_window.retake_btn.click()
    assert w.lv_window.scan_btn.isDefault()


def test_magnifier_click_aims_camera_and_maps_to_grid():
    w = _sidebar()
    w.lv_btn.blockSignals(True)
    w.lv_btn.setChecked(True)  # pretend live view is streaming
    w.lv_btn.blockSignals(False)
    w._on_magnifier_click(0.5, 0.5)  # centre → (320, 240) on the 640×480 grid
    w.controller.set_focus_magnifier_pos.assert_called_with(320, 240)
    assert w._magnifier_on  # click turns the magnifier on
    w._magnifier_on = False  # pretend it's off again, to check the corner maps too
    w.controller.set_focus_magnifier_pos.reset_mock()
    w._on_magnifier_click(0.0, 0.0)  # top-left corner → (0, 0)
    w.controller.set_focus_magnifier_pos.assert_called_with(0, 0)


def test_magnifier_click_ignored_when_not_streaming():
    w = _sidebar()
    w._on_magnifier_click(0.5, 0.5)  # live view off → no-op
    assert not w.controller.set_focus_magnifier_pos.called


def test_builtin_white_preset_sets_white_mode():
    w = _sidebar()
    idx = w.preset_combo.findData("White Light (B&W or Slide Film)")
    w.preset_combo.setCurrentIndex(idx)
    w._on_preset_selected(idx)
    assert w._settings.white_mode is True
    assert w._settings.white_process_mode is WhiteCaptureMode.AUTO  # B&W/slide merged → NegPy autodetects


def test_white_light_color_negative_imports_as_c41_with_live_steppers_and_the_meter(tmp_path, monkeypatch):
    import negpy.desktop.view.sidebar.scanlight as sl

    p = tmp_path / "settings.json"
    p.write_text(_shutter_json(cur=1))
    monkeypatch.setattr(sl, "default_settings_path", lambda: str(p))
    w = _sidebar()
    w._camera_verified = True
    w._set_rgb_mode(True)
    w.lv_btn.blockSignals(True)
    w.lv_btn.setChecked(True)  # streaming, so the meter probes at once
    w.lv_btn.blockSignals(False)
    idx = w.preset_combo.findData("White Light, Color Negative")
    w.preset_combo.setCurrentIndex(idx)
    w._on_preset_selected(idx)

    assert w._settings.white_mode is True
    assert w._settings.white_process_mode is WhiteCaptureMode.C41
    assert w._free_exposure and w.shutter_stepper.isEnabled() and w.shutter_stepper.currentText() == "1/60"
    assert not w._exposure_widget.isHidden()  # the meter and the steppers stay on the card under white light
    assert w.capture_mode_row.isHidden()  # one white exposure: Triplet/Single does not apply

    w._on_meter()
    req = w.controller.start_exposure_probe.call_args.args[0]
    assert req.medium == "negative" and req.wb_decode is True


def test_a_trichrome_probe_meters_the_linear_decode(tmp_path, monkeypatch):
    import negpy.desktop.view.sidebar.scanlight as sl

    p = tmp_path / "settings.json"
    p.write_text(_shutter_json(cur=1))
    monkeypatch.setattr(sl, "default_settings_path", lambda: str(p))
    w = _sidebar()
    w._camera_verified = True
    w._set_rgb_mode(True)
    w.lv_btn.blockSignals(True)
    w.lv_btn.setChecked(True)
    w.lv_btn.blockSignals(False)
    idx = w.preset_combo.findData("Trichrome, Color Negative")
    w.preset_combo.setCurrentIndex(idx)
    w._on_preset_selected(idx)

    w._on_meter()

    assert w.controller.start_exposure_probe.call_args.args[0].wb_decode is False


def test_white_preset_does_not_inherit_the_rgb_shutter(tmp_path):
    """Issue #746: a white-light frame has no baked exposure — its live-view steppers own it.
    Carrying the previous RGB preset's shutter over forced a narrowband value onto the body,
    overexposing the frame, and failed the capture outright on a dial-locked Fujifilm."""
    w = _sidebar()
    w._settings = replace(w._settings, shutter_r="1/20", shutter_w="1/20")  # as a calibrated RGB preset leaves it

    idx = w.preset_combo.findData("White Light (B&W or Slide Film)")
    w.preset_combo.setCurrentIndex(idx)
    w._on_preset_selected(idx)

    assert w._settings.white_mode is True
    assert w._settings.shutter_w == ""  # nothing is forced; the camera keeps what the live view set

    w.output.folder_edit.setText(str(tmp_path))
    w._start_capture(retake=False)
    assert w.controller.start_capture.call_args[0][0].shutter_w == ""


def test_white_preset_hint_shows_then_clears():
    w = _sidebar()
    idx = w.preset_combo.findData("White Light (B&W or Slide Film)")
    w.preset_combo.setCurrentIndex(idx)
    w._on_preset_selected(idx)
    assert not w.preset_hint.isHidden()  # note appears under the preset row (not in camera status)
    assert "white-light" in w.preset_hint.text().lower()
    # Deselecting the preset must clear the note (it used to linger in the camera status line).
    w.preset_combo.setCurrentIndex(0)  # "Select preset" (data=None)
    w._on_preset_selected(0)
    assert w.preset_hint.text() == ""
    assert w.preset_hint.isHidden()


def test_set_scanning_mirrors_to_popup_button():
    w = _sidebar()
    w.set_scanning(True)
    assert "Stop" in w.lv_window.scan_btn.text()
    w.set_scanning(False)
    assert "Scan" in w.lv_window.scan_btn.text()


def test_cancelled_scan_returns_sidebar_to_a_terminal_idle_state():
    w = _sidebar()
    w.set_scanning(True)
    w.status_strip.set_progress("Capturing… %p%", 0.67)
    w.lv_btn.blockSignals(True)
    w.lv_btn.setChecked(True)
    w.lv_btn.blockSignals(False)
    w.controller.set_scanlight_color.reset_mock()

    w._on_cancelled()

    assert not w._scanning
    assert w.status_strip.showing() != "progress"
    assert "canceled" in w.status_strip.message().lower()
    assert w.lv_btn.isChecked()  # capture cancellation preserves the live-view session
    assert w.controller.set_scanlight_color.called  # restore the framing light


def test_cancelled_calibration_restores_scan_target_and_gates():
    w = _sidebar()
    w._camera_verified = True
    w._light_verified = True
    w._calibrating_preset = "Portra 400"
    w._lv_target = w.calib_window.image
    w.calib_window.set_progress(0.67)
    w._lv_timer.start()
    w._apply_gating()
    assert not w.preset_calibrate_action.isEnabled()

    w._on_cancelled()

    assert w._calibrating_preset == ""
    assert w._lv_target is w.lv_image
    assert w.calib_window.progress.isHidden()
    assert "canceled" in w.calib_window.status.text().lower()
    assert not w._lv_timer.isActive()
    w.controller.stop_live_view.assert_called_once_with()
    assert w.preset_calibrate_action.isEnabled()
    assert w.calib_window.calibrate_btn.isEnabled()


def test_closing_running_calibration_waits_for_worker_terminal_signal():
    w = _sidebar()
    w._calibrating_preset = "Portra 400"
    w._lv_target = w.calib_window.image

    w._on_calib_window_closed()

    w.controller.cancel_capture.assert_called_once_with()
    assert w._calibrating_preset == "Portra 400"  # worker still owns the capture session

    w._on_cancelled()

    assert w._calibrating_preset == ""
    assert w._lv_target is w.lv_image


def test_running_calibration_locks_the_window_inputs(monkeypatch):
    """A calibration meters a fixed base at a fixed ISO/aperture, so the film-stock name, the base
    ROI and the ISO/aperture must not change under it mid-run. They lock when it starts and unlock
    on a terminal outcome (here a cancel) so a failed run can be adjusted and retried."""
    w = _sidebar()
    w._camera_verified = True
    w._light_verified = True
    w.calib_window.image._set_crosshair(0.5, 0.5)  # place the base patch so the run can start
    # A run also needs the body's own shutter ladder; without one the start refuses (issue #768).
    monkeypatch.setattr(w, "_settings_json", lambda: {"shutter": {"options": [{"label": "1/250"}, {"label": "1/60"}]}})

    w._on_calibrate_new_preset("Portra 400")

    assert w._calibrating_preset == "Portra 400"
    w.controller.start_calibration.assert_called_once()
    assert not w.calib_window.name_edit.isEnabled()
    assert not w.calib_window.iso_stepper.isEnabled()
    assert not w.calib_window.aperture_stepper.isEnabled()
    assert w.calib_window.image._roi_locked  # a click no longer moves the metered patch

    w._on_cancelled()  # terminal → unlock for a retry

    assert w.calib_window.name_edit.isEnabled()
    assert not w.calib_window.image._roi_locked


def test_settings_refresh_does_not_reenable_locked_calibration_inputs(tmp_path, monkeypatch):
    """The periodic camera-settings poll mirrors the body onto the ISO/aperture steppers. While a
    calibration is metering at those settings they are frozen, so the poll must skip the calibration
    pop-up's steppers — otherwise it would re-enable what the run just locked."""
    import json

    import negpy.desktop.view.sidebar.scanlight as sl

    p = tmp_path / "settings.json"
    p.write_text(
        json.dumps(
            {
                "iso": {"cur": 100, "writable": True, "options": [{"raw": 100, "label": "ISO 100"}]},
                "aperture": {"cur": 8, "writable": True, "options": [{"raw": 8, "label": "F8"}]},
            }
        )
    )
    monkeypatch.setattr(sl, "default_settings_path", lambda: str(p))
    w = _sidebar()
    w._calibrating_preset = "Portra 400"
    w.calib_window.set_inputs_locked(True)

    w._refresh_camera_settings()

    assert not w.calib_window.iso_stepper.isEnabled()  # stayed locked despite a writable body value
    assert not w.calib_window.aperture_stepper.isEnabled()
    assert w.lv_window.iso_stepper.isEnabled()  # the live-view stepper still refreshes normally


def test_roi_image_ignores_clicks_while_locked():
    from PyQt6.QtCore import QEvent, QPointF, Qt
    from PyQt6.QtGui import QMouseEvent, QPixmap

    from negpy.desktop.view.sidebar.roi_image import RoiImageLabel

    img = RoiImageLabel()
    img.resize(200, 200)
    img.set_frame(QPixmap(100, 100))  # a frame so _display() maps clicks onto fractions

    def _click(x, y):
        pos = QPointF(x, y)
        img.mousePressEvent(
            QMouseEvent(
                QEvent.Type.MouseButtonPress, pos, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
            )
        )
        img.mouseReleaseEvent(
            QMouseEvent(
                QEvent.Type.MouseButtonRelease, pos, Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier
            )
        )

    _click(100, 100)
    assert img.roi() is not None  # unlocked → a click drops the sampling patch

    img.clear_roi()
    img.set_roi_locked(True)
    _click(120, 120)
    assert img.roi() is None  # locked → the click is ignored, no patch placed


def test_capture_error_closes_the_stale_live_view_session():
    w = _sidebar()
    w.set_scanning(True)
    w.lv_btn.blockSignals(True)
    w.lv_btn.setChecked(True)
    w.lv_btn.blockSignals(False)
    w.lv_window.show()
    w._lv_timer.start()
    w.controller.stop_live_view.reset_mock()

    w._on_error("camera disconnected")

    assert not w._scanning
    assert w.status_strip.showing() != "progress"
    assert not w.lv_btn.isChecked()
    assert w.lv_window.isHidden()
    assert not w._lv_timer.isActive()
    w.controller.stop_live_view.assert_called_once_with()
    assert "camera disconnected" in w.status_strip.message().lower()


def test_status_is_mirrored_into_popup():
    w = _sidebar()
    w._set_status("metering base…")
    assert w.lv_window.status.text() == "metering base…"


def test_popup_scan_signal_triggers_capture(tmp_path):
    w = _sidebar()
    w.output.folder_edit.setText(str(tmp_path))
    w.lv_window.scanRequested.emit()  # the pop-up's Scan button
    assert w.controller.start_capture.called


def test_a_preset_picked_before_live_view_fills_its_steppers_from_the_idle_poll(tmp_path, monkeypatch):
    import negpy.desktop.view.sidebar.scanlight as sl

    p = tmp_path / "settings.json"
    monkeypatch.setattr(sl, "default_settings_path", lambda: str(p))
    w = _sidebar()
    w._on_poll_status(_poll(usb_ok=True, usb_model="ILCE-7RM5"))  # the body is known, nothing published yet
    idx = w.preset_combo.findData("Trichrome, Color Negative")
    w.preset_combo.setCurrentIndex(idx)
    w._on_preset_selected(idx)
    assert w.shutter_stepper.currentText() == ""  # shown as the empty placeholder
    p.write_text(_shutter_json(cur=1))  # the worker's idle poll publishes the body's settings

    w._on_poll_status(_poll(usb_ok=True, usb_model="ILCE-7RM5"))

    assert w.shutter_stepper.currentText() == "1/60"
    assert w.lv_window.shutter_stepper.currentText() == "1/60"


def test_the_live_view_delay_stepper_and_the_card_slider_are_one_setting():
    w = _sidebar()
    assert w.lv_window.delay_stepper.currentText() == "0 s"

    w.lv_window.delay_stepper._step(1)
    w.lv_window.delay_stepper._step(1)  # up the ladder: 0.1, 0.25
    assert w._settings.capture_delay_s == 0.25
    assert w.capture_delay_slider.value() == 0.25

    w.capture_delay_slider.setValue(0.15)  # a value the ladder has no rung for
    w.capture_delay_slider.valueChanged.emit(0.15)  # as a drag does
    assert w._settings.capture_delay_s == 0.15
    assert w.lv_window.delay_stepper.currentText() == "0.15 s"
    w.lv_window.delay_stepper._step(1)
    assert w._settings.capture_delay_s == 0.25  # the next rung, not 0.15 again


def test_a_live_view_step_under_an_editable_exposure_is_what_the_scan_forces(tmp_path, monkeypatch):
    # Both steppers show the stepped value; the frame must shoot at it, not at the recipe's.
    import negpy.desktop.view.sidebar.scanlight as sl

    p = tmp_path / "settings.json"
    p.write_text(_shutter_json(cur=0))
    monkeypatch.setattr(sl, "default_settings_path", lambda: str(p))
    w = _sidebar()
    w.output.folder_edit.setText(str(tmp_path))
    w._camera_verified = True
    idx = w.preset_combo.findData("Trichrome, Color Negative")
    w.preset_combo.setCurrentIndex(idx)
    w._on_preset_selected(idx)
    assert w.shutter_stepper.currentText() == "1/5"

    w.lv_window.shutter_stepper._step(1)  # to 1/60, in the pop-up
    w._start_capture(retake=False)

    req = w.controller.start_capture.call_args.args[0]
    assert req.shutters == ("1/60", "1/60", "1/60")


def test_infrared_stays_off_on_a_light_without_infrared_leds(tmp_path):
    w = _sidebar()
    w.output.folder_edit.setText(str(tmp_path))
    w._camera_verified = True
    w._settings = replace(w._settings, infrared=True)  # persisted from a Big Scanlight session
    w._light_has_ir = False

    w._start_capture(retake=False)

    assert w.controller.start_capture.call_args.args[0].infrared is False


def test_scan_gated_until_all_requirements(tmp_path):
    w = _sidebar()
    # Nothing ready → Scan and the pop-up Scan are disabled.
    assert not w.scan_btn.isEnabled()
    assert not w.lv_window.scan_btn.isEnabled()
    # Satisfy folder + preset + camera + light → enabled.
    w.output.folder_edit.setText(str(tmp_path))
    w.preset_combo.setCurrentIndex(w.preset_combo.findData("White Light (B&W or Slide Film)"))
    w._on_poll_status(_poll(usb_ok=True, usb_model="FAKE-1"))
    assert w.scan_btn.isEnabled()
    assert w.lv_window.scan_btn.isEnabled()
    assert w.gate_hint.text() == ""


def test_gate_hint_lists_missing_requirements():
    w = _sidebar()
    w._on_poll_status(_poll(usb_ok=True))  # camera + light ok; folder + preset still missing
    assert "output folder" in w.gate_hint.text()
    assert "preset" in w.gate_hint.text()
    assert not w.scan_btn.isEnabled()
    assert w.lv_btn.isEnabled()  # needs only the camera


def test_new_preset_button_needs_only_camera_and_light():
    w = _sidebar()
    assert not w.preset_calibrate_action.isEnabled()
    w._on_poll_status(_poll(usb_ok=True))  # no folder / preset yet
    assert w.preset_calibrate_action.isEnabled()  # calibration can create the first preset


def test_magnifier_click_toggles_back_to_full_frame():
    w = _sidebar()
    w.lv_btn.blockSignals(True)
    w.lv_btn.setChecked(True)
    w.lv_btn.blockSignals(False)
    w._on_magnifier_click(0.5, 0.5)  # first click → magnify at that spot
    assert w._magnifier_on
    w.controller.set_focus_magnifier_pos.reset_mock()
    w._on_magnifier_click(0.2, 0.8)  # second click anywhere → back to the full frame
    w.controller.set_focus_magnifier.assert_called_with(False)
    assert not w._magnifier_on
    assert not w.controller.set_focus_magnifier_pos.called  # it does not re-aim on the way out


def test_reset_magnifier_clears_state():
    w = _sidebar()
    w._magnifier_on = True
    w._reset_magnifier()
    assert not w._magnifier_on


def test_the_body_changing_its_magnifier_restarts_the_focus_peak(tmp_path, monkeypatch):
    # The body zooms in on a ring turn and out on its timeout, with no click here. Each switch
    # changes the sharpness scale, so the peak restarts and the click toggle follows the body.
    import json

    import numpy as np

    import negpy.desktop.view.sidebar.scanlight as sl

    p = tmp_path / "settings.json"
    monkeypatch.setattr(sl, "default_settings_path", lambda: str(p))
    w = _sidebar()
    w._camera_verified = True  # the settings file stands in for a connected body
    frame = np.random.default_rng(1).integers(0, 255, (48, 64)).astype(np.uint8)

    def publish(on: bool) -> None:
        p.write_text(json.dumps({"magnifier": {"on": on}}))
        w._refresh_camera_settings()

    publish(False)  # the stream's first publish is no change
    assert w._focus_meter.update(frame) is not None
    w.lv_window.set_focus(w._focus_meter.update(frame))
    publish(False)  # unchanged: the peak stands
    assert w.lv_window.focus_label.text() == "Focus meter: at peak"
    publish(True)  # the body zoomed in by itself
    assert w._magnifier_on
    assert w.lv_window.focus_label.text() == "Focus meter: no reading"
    assert w._focus_meter.update(frame) is not None
    publish(False)  # and timed out
    assert not w._magnifier_on
    assert w.lv_window.focus_label.text() == "Focus meter: no reading"


def test_a_clicks_own_echo_does_not_restart_the_focus_peak(tmp_path, monkeypatch):
    import json

    import numpy as np

    import negpy.desktop.view.sidebar.scanlight as sl

    p = tmp_path / "settings.json"
    monkeypatch.setattr(sl, "default_settings_path", lambda: str(p))
    w = _sidebar()
    w.lv_btn.blockSignals(True)
    w.lv_btn.setChecked(True)
    w.lv_btn.blockSignals(False)
    frame = np.random.default_rng(1).integers(0, 255, (48, 64)).astype(np.uint8)

    w._on_magnifier_click(0.5, 0.5)
    w.lv_window.set_focus(w._focus_meter.update(frame))
    p.write_text(json.dumps({"magnifier": {"on": True}}))  # the body echoes the click
    w._refresh_camera_settings()

    assert w.lv_window.focus_label.text() == "Focus meter: at peak"


def test_a_settings_file_older_than_a_click_does_not_flip_the_toggle(tmp_path, monkeypatch):
    import json

    import negpy.desktop.view.sidebar.scanlight as sl

    p = tmp_path / "settings.json"
    monkeypatch.setattr(sl, "default_settings_path", lambda: str(p))
    w = _sidebar()
    w._camera_verified = True
    w.lv_btn.blockSignals(True)
    w.lv_btn.setChecked(True)
    w.lv_btn.blockSignals(False)

    w._on_magnifier_click(0.5, 0.5)
    p.write_text(json.dumps({"magnifier": {"on": False}}))  # published before the click reached the body
    w._refresh_camera_settings()
    assert w._magnifier_on

    w.controller.set_focus_magnifier_pos.reset_mock()
    w._on_magnifier_click(0.2, 0.8)  # the second click returns to the full frame
    w.controller.set_focus_magnifier.assert_called_with(False)
    assert not w.controller.set_focus_magnifier_pos.called

    w._focus_settle_timer.stop()  # the body has had its time to answer
    p.write_text(json.dumps({"magnifier": {"on": True}}))  # the body zoomed in by itself
    w._refresh_camera_settings()
    assert w._magnifier_on


def test_histogram_and_zebra_toggles_read_the_live_frame(tmp_path):
    from PyQt6.QtGui import QPixmap

    w = _sidebar()
    w.lv_window.histogram_btn.setChecked(True)
    w.lv_window.zebra_btn.setChecked(True)
    img = tmp_path / "frame.png"
    pm = QPixmap(8, 8)
    pm.fill()  # white: every pixel at the top of the range
    assert pm.save(str(img), "PNG")
    w._lv_jpeg_path = str(img)
    w._lv_last_mtime = 0.0

    w._refresh_live_view()

    assert not w.lv_window.histogram.isHidden()
    assert w.lv_window.histogram._channels["r"][255] == 1.0
    assert w.lv_image._zebra is not None
    w.lv_window.zebra_btn.setChecked(False)
    assert w.lv_image._zebra is None
    w.lv_window.histogram_btn.setChecked(False)
    assert w.lv_window.histogram.isHidden()
    w.controller.session.repo.save_global_setting.assert_any_call("live_view_zebra", False)


def _shutter_json(cur: int = 0) -> str:
    import json

    return json.dumps({"shutter": {"cur": cur, "writable": True, "options": [{"raw": 0, "label": "1/5"}, {"raw": 1, "label": "1/60"}]}})


def _metering_sidebar(tmp_path, monkeypatch, cur: int = 0):
    """A sidebar streaming under the white-light preset with a two-rung shutter ladder."""
    import negpy.desktop.view.sidebar.scanlight as sl

    p = tmp_path / "settings.json"
    p.write_text(_shutter_json(cur))
    monkeypatch.setattr(sl, "default_settings_path", lambda: str(p))
    w = _sidebar()
    w._camera_verified = True
    w.lv_btn.blockSignals(True)
    w.lv_btn.setChecked(True)
    w.lv_btn.blockSignals(False)
    w._settings = replace(w._settings, white_mode=True)  # white light: the shutter is free
    w._refresh_camera_settings()
    return w, p


def _reading(**fields):
    from negpy.services.capture.calibration import CLIP_CEILING
    from negpy.services.capture.meter import MeterReading

    base = dict(
        medium="negative",
        region="base",
        measured=0.62 * CLIP_CEILING,
        clipped=False,
        clipped_fraction=0.0,
        shutter="1/5",
        recommended="1/60",
        stops=0.54,
    )
    return MeterReading(**{**base, **fields})


def test_meter_asks_the_worker_with_the_body_shutter_and_ladder_and_gates_scan(tmp_path, monkeypatch):
    w, _ = _metering_sidebar(tmp_path, monkeypatch, cur=1)

    w._on_meter()

    req = w.controller.start_exposure_probe.call_args.args[0]
    assert req.shutter == "1/60"
    assert req.shutter_candidates == ("1/60", "1/5")
    assert w._metering and not w.lv_window.meter_btn.isEnabled()
    assert "wait for the meter" in w._missing_requirements()
    w._on_meter()  # a second press while the probe runs
    assert w.controller.start_exposure_probe.call_count == 1


def test_a_negative_without_a_readable_base_says_so_and_still_sets_the_shutter(tmp_path, monkeypatch):
    w, _ = _metering_sidebar(tmp_path, monkeypatch)
    w._on_meter()

    w._on_meter_finished(_reading(region="highlights", ring_saturated=True))

    assert w.lv_window.status.text() == "Meter: negative, thin end (base unreadable) at 62% → 1/60 (+0.5 st)"
    w.controller.set_camera_setting.assert_called_once_with("shutter", 1, "1/60")


def test_a_dark_probe_is_reported_not_exposed_for(tmp_path, monkeypatch):
    from negpy.services.capture.calibration import CLIP_CEILING

    w, _ = _metering_sidebar(tmp_path, monkeypatch)
    w._on_meter()

    w._on_meter_finished(_reading(measured=0.0002 * CLIP_CEILING, recommended="1/5", stops=4.0))

    assert "too dark to meter" in w.lv_window.status.text()
    assert not w.controller.set_camera_setting.called and not w._metering


def test_meter_reading_writes_the_shutter_as_a_counted_exposure_write(tmp_path, monkeypatch):
    w, _ = _metering_sidebar(tmp_path, monkeypatch)
    w._on_meter()

    w._on_meter_finished(_reading())

    w.controller.set_camera_setting.assert_called_once_with("shutter", 1, "1/60")
    assert w._pending_exposure_writes == 1  # Scan waits for the body's confirmation
    assert "wait for the exposure to reach the camera" in w._missing_requirements()
    assert w.lv_window.shutter_stepper.currentText() == "1/60"
    assert w.lv_window.status.text() == "Meter: negative, base at 62% → 1/60 (+0.5 st)"
    w._on_camera_setting_applied("shutter")
    assert w._pending_exposure_writes == 0 and not w._metering


def _zebra_hatched(image, xs, ys) -> bool:
    return any(image.pixelColor(x, y).alpha() for x in xs for y in ys)


def test_the_zebras_show_the_probes_raw_clipping_while_the_exposure_and_the_picture_hold(tmp_path, monkeypatch):
    import numpy as np
    from PyQt6.QtGui import QPixmap

    from negpy.services.capture.meter import ranked_thumb

    w, _ = _metering_sidebar(tmp_path, monkeypatch)
    w.lv_window.zebra_btn.setChecked(True)
    rng = np.random.default_rng(0)
    picture = rng.integers(40, 200, (40, 60, 3), dtype=np.uint8)
    peaks = np.zeros((40, 60), np.float32)
    peaks[:10, :10] = 1.0  # a clipped corner
    w._on_meter()
    w._on_meter_finished(_reading(peaks=peaks, thumb=ranked_thumb(picture.mean(axis=2)), shape=(40, 60)))
    w._on_camera_setting_applied("shutter")  # the body confirms the metered shutter

    frame = QPixmap.fromImage(_qimage(picture))
    w._update_exposure_readouts(frame)  # the reference picture
    assert _zebra_hatched(w.lv_image._zebra, range(10), range(10))  # the probe's RAW clipping
    assert not _zebra_hatched(w.lv_image._zebra, range(20, 60), range(20, 40))

    brighter = QPixmap.fromImage(_qimage(np.clip(_rgb(frame) * 1.3, 0, 254).astype(np.uint8)))
    w._update_exposure_readouts(brighter)  # the same frame, a brighter preview
    assert _zebra_hatched(w.lv_image._zebra, range(10), range(10))

    advanced = QPixmap.fromImage(_qimage(rng.integers(40, 200, (40, 60, 3), dtype=np.uint8)))
    w._update_exposure_readouts(advanced)  # the next frame: a different picture
    assert not _zebra_hatched(w.lv_image._zebra, range(10), range(10))

    w._update_exposure_readouts(frame)
    assert _zebra_hatched(w.lv_image._zebra, range(10), range(10))
    w.lv_window.aperture_stepper.addItem("f/5.6", 99)
    w.lv_window.aperture_stepper.setCurrentIndex(w.lv_window.aperture_stepper.findData(99))  # one stop more light
    w._update_exposure_readouts(frame)
    assert not _zebra_hatched(w.lv_image._zebra, range(10), range(10))


def test_raw_zebras_are_dropped_with_a_reason_when_the_preview_frames_another_picture(tmp_path, monkeypatch):
    import numpy as np
    from PyQt6.QtGui import QPixmap

    from negpy.services.capture.meter import ranked_thumb

    w, _ = _metering_sidebar(tmp_path, monkeypatch)
    w.lv_window.zebra_btn.setChecked(True)
    rng = np.random.default_rng(1)
    probe = rng.integers(40, 200, (40, 60, 3), dtype=np.uint8)
    w._on_meter()
    w._on_meter_finished(_reading(peaks=np.ones((40, 60), np.float32), thumb=ranked_thumb(probe.mean(axis=2)), shape=(40, 60)))
    w._on_camera_setting_applied("shutter")

    wide = QPixmap.fromImage(_qimage(rng.integers(40, 200, (34, 60, 3), dtype=np.uint8)))  # 16:9-ish
    w._update_exposure_readouts(wide)
    assert w._raw_clip is None
    status = w.lv_window.status.text()
    assert status.startswith("Meter: ")  # the reading stays on the line
    assert status.endswith("RAW zebras off: the preview is 60:34 and the RAW 60:40")


def _qimage(rgb):
    from PyQt6.QtGui import QImage

    h, w = rgb.shape[:2]
    return QImage(rgb.tobytes(), w, h, 3 * w, QImage.Format.Format_RGB888).copy()


def _rgb(pixmap):
    from negpy.desktop.view.sidebar.scanlight import _rgb_array

    return _rgb_array(pixmap).astype(float)


def test_a_reading_from_a_stopped_stream_writes_nothing(tmp_path, monkeypatch):
    w, _ = _metering_sidebar(tmp_path, monkeypatch)
    w._on_meter()
    w.lv_btn.setChecked(False)  # live view stopped with the probe on the worker
    w.lv_btn.blockSignals(True)
    w.lv_btn.setChecked(True)  # and started again, so a second probe can go
    w.lv_btn.blockSignals(False)
    w._on_meter()

    first, second = (c.args[0].session for c in w.controller.start_exposure_probe.call_args_list)
    assert first != second
    w._on_probe_finished((first, _reading()))  # the stopped stream's probe reports first
    w.controller.set_camera_setting.assert_not_called()
    assert w._metering  # the second probe still owns the meter
    w._on_probe_failed((first, "late", True))  # even a lost camera from the stopped stream stops nothing
    assert w._metering and w.lv_btn.isChecked()
    w._on_probe_finished((second, _reading()))
    w.controller.set_camera_setting.assert_called_once_with("shutter", 1, "1/60")


def test_camera_only_meters_on_the_bodys_whole_ladder_and_lets_the_probe_decide(tmp_path, monkeypatch):
    w, _ = _metering_sidebar(tmp_path, monkeypatch, cur=1)
    w._rgb_mode = False  # no Scanlight
    w._settings = replace(w._settings, white_process_mode="E6")  # left over from a slide session

    w._on_meter()

    req = w.controller.start_exposure_probe.call_args.args[0]
    assert req.medium is None
    assert req.shutter_candidates == w._available_shutters(w._settings_json()["shutter"], scanlight=False)


def test_meter_reading_the_body_cannot_take_is_reported_not_claimed(tmp_path, monkeypatch):
    w, _ = _metering_sidebar(tmp_path, monkeypatch)
    w._on_meter()

    w._on_meter_finished(_reading(recommended="1/160"))

    assert not w.controller.set_camera_setting.called
    assert "1/160 is not a step this body offers" in w.lv_window.status.text()
    assert not w._metering


def test_meter_past_the_fastest_rung_asks_for_aperture_or_iso(tmp_path, monkeypatch):
    w, _ = _metering_sidebar(tmp_path, monkeypatch)
    w._on_meter()

    w._on_meter_finished(_reading(recommended=None, stops=0.3))

    assert not w.controller.set_camera_setting.called
    assert "close the aperture or lower the ISO" in w.lv_window.status.text()


def test_meter_is_refused_while_busy_unparseable_or_without_a_ladder(tmp_path, monkeypatch):
    import json

    w, p = _metering_sidebar(tmp_path, monkeypatch)
    w._scanning = True
    w._on_meter()
    w._scanning = False
    p.write_text(
        json.dumps(
            {
                "shutter": {
                    "cur": 2,
                    "writable": True,
                    "options": [{"raw": 0, "label": "1/5"}, {"raw": 1, "label": "1/60"}, {"raw": 2, "label": "Bulb"}],
                }
            }
        )
    )
    w._on_meter()
    assert w.lv_window.status.text() == "Meter: set the shutter between 1/60 and 1/5 first"
    p.write_text(json.dumps({"shutter": {"cur": 0, "writable": False, "options": [{"raw": 0, "label": "1/5"}]}}))
    w._on_meter()

    assert not w.controller.start_exposure_probe.called
    assert w.lv_window.status.text() == "Meter: this body publishes no writable shutter"


def test_a_failed_probe_keeps_the_stream_and_frees_the_meter(tmp_path, monkeypatch):
    w, _ = _metering_sidebar(tmp_path, monkeypatch)
    w._on_meter()

    w._on_meter_failed("could not convert string to float: 'Bulb'")

    assert w.lv_btn.isChecked() and not w._metering
    assert w.lv_window.meter_btn.isEnabled()
    assert w.lv_window.status.text().startswith("Meter: could not convert")


def test_the_white_light_presets_carry_the_film_type_to_the_probe(tmp_path, monkeypatch):
    w, _ = _metering_sidebar(tmp_path, monkeypatch)
    for name, medium in (
        ("White Light, Slide", "positive"),
        ("White Light, B&W Negative", "negative"),
        ("White Light (B&W or Slide Film)", None),
    ):
        index = w.preset_combo.findData(name)
        assert index >= 0, name
        w.preset_combo.setCurrentIndex(index)
        w._on_preset_selected(index)
        w._metering = False
        w._on_meter()
        assert w.controller.start_exposure_probe.call_args.args[0].medium == medium, name


def test_camera_settings_populate_and_set(tmp_path, monkeypatch):
    import json

    import negpy.desktop.view.sidebar.scanlight as sl

    p = tmp_path / "settings.json"
    p.write_text(
        json.dumps(
            {
                "iso": {
                    "cur": 200,
                    "label": "ISO 200",
                    "writable": True,
                    "options": [{"raw": 100, "label": "ISO 100"}, {"raw": 200, "label": "ISO 200"}],
                },
                "aperture": None,  # unavailable (manual lens)
            }
        )
    )
    monkeypatch.setattr(sl, "default_settings_path", lambda: str(p))
    w = _sidebar()
    w._camera_verified = True  # the settings file stands in for a connected body
    w._refresh_camera_settings()
    assert w.lv_window.iso_stepper.count() == 2
    assert w.lv_window.iso_stepper.currentData() == 200  # reflects the camera's current value
    assert not w.lv_window.aperture_stepper.isEnabled()  # unavailable → disabled
    # user steps ISO to 100 → controller gets the raw value (after the debounce flushes)
    w.lv_window.iso_stepper.setCurrentIndex(w.lv_window.iso_stepper.findData(100))
    w._on_camera_setting("iso", w.lv_window.iso_stepper)
    w._flush_camera_settings()
    w.controller.set_camera_setting.assert_called_with("iso", 100, ANY)


def test_camera_setting_writes_are_debounced_to_the_final_value(tmp_path, monkeypatch):
    import json

    import negpy.desktop.view.sidebar.scanlight as sl

    p = tmp_path / "settings.json"
    p.write_text(
        json.dumps(
            {
                "shutter": {
                    "cur": 0,
                    "writable": True,
                    "options": [{"raw": 0, "label": "1/5"}, {"raw": 1, "label": "1/60"}, {"raw": 2, "label": "1/125"}],
                }
            }
        )
    )
    monkeypatch.setattr(sl, "default_settings_path", lambda: str(p))
    w = _sidebar()
    w._camera_verified = True  # the settings file stands in for a connected body
    w._refresh_camera_settings()
    st = w.lv_window.shutter_stepper
    for raw in (1, 2):  # rapid stepping 1/5 → 1/60 → 1/125
        st.setCurrentIndex(st.findData(raw))
        w._on_camera_setting("shutter", st)
    w.controller.set_camera_setting.assert_not_called()  # nothing written until the user pauses
    w._flush_camera_settings()
    w.controller.set_camera_setting.assert_called_once_with("shutter", 2, ANY)  # only the final value


def test_setting_stepper_steps_and_clamps():
    from negpy.desktop.view.sidebar.live_view_window import SettingStepper

    s = SettingStepper()
    for raw, label in ((100, "ISO 100"), (200, "ISO 200"), (400, "ISO 400")):
        s.addItem(label, raw)
    s.setCurrentIndex(s.findData(200))
    seen = []
    s.activated.connect(lambda _i: seen.append(s.currentData()))
    s._step(1)  # → 400
    assert s.currentData() == 400
    s._step(1)  # already at the top → clamped, no change, no emit
    assert s.currentData() == 400
    s._step(-1)  # → 200
    assert s.currentData() == 200
    assert seen == [400, 200]  # only real moves emit an `activated`


def test_scan_button_reads_scan_then_stop():
    w = _sidebar()
    assert w.scan_btn.text().strip() == "Scan"
    w.set_scanning(True)
    assert w.scan_btn.text().strip() == "Stop" and w.scan_btn.property("scanning") == "true"
    w.set_scanning(False)
    assert w.scan_btn.text().strip() == "Scan"


def test_poll_clears_stale_searching_status_on_connect():
    w = _sidebar()  # USB mode
    w._camera_verified = False
    w._set_status("Camera disconnected")
    w._on_poll_status(_poll(usb_ok=True, usb_model="ZV-E1"))  # USB body appears → connected
    assert w._camera_verified
    assert w.status_strip.message() == ""  # the stale failure line is dropped on connect


def test_poll_finds_usb_camera_marks_green():
    w = _sidebar()  # USB mode by default
    w._conn_poll_inflight = True
    w._on_poll_status(_poll(usb_ok=True, usb_model="ZV-E1"))
    assert w._camera_verified and w._light_verified
    assert not w._conn_poll_inflight  # cleared so the next tick can run
    assert "USB" in w.cam_status.text()  # transport shown in the label


def test_poll_camera_claimed_by_another_app_says_so_and_gates(monkeypatch):
    # macOS hands the body to Preview/Photos/Image Capture the moment one opens; the bus
    # listing still succeeds, so the dot used to show a healthy green while every open failed
    # with -53 and the only clue was a transient error line. The dot must say what to do,
    # and the camera must gate as unusable until the claim clears.
    w = _sidebar()
    w._on_poll_status(_poll(usb_ok=True, usb_model="USB PTP Class Camera", usb_claimed_elsewhere=True))
    assert not w._camera_verified  # present but unusable → Scan/Calibrate stay gated
    assert "in use" in w.cam_status.text()
    # The advice is readable in the tab (amber hint line), not buried in a tooltip.
    assert w._conn_hint.isVisibleTo(w)
    # The holder is named honestly: on macOS it is the system camera daemon, woken by whatever
    # asks for a camera, and that is routinely a background sync client with no window at all.
    # Telling the user to close three applications sends them hunting for windows that are not
    # open, which is exactly what happened in issue #949 before the trigger was traced.
    assert "camera daemon" in w._conn_hint.text()
    assert "background app" in w._conn_hint.text()
    assert "Preview" not in w._conn_hint.text()
    assert w._conn_hint.property("hint") == "warning"
    # The claim clearing (next successful open / re-plug) restores the normal green dot
    # and puts the hint line back to its plug-in nudge (hidden while a camera is present).
    w._on_poll_status(_poll(usb_ok=True, usb_model="ILCE-7CM2"))
    assert w._camera_verified
    assert "USB" in w.cam_status.text()
    assert not w._conn_hint.isVisibleTo(w)
    assert "Connect the camera" in w._conn_hint.text()


def test_disconnect_during_live_view_closes_the_preview():
    # Enumerating the bus keeps running through live view, so an unplug is caught there
    # too — and the last frame must not be left on screen looking live.
    w = _sidebar()
    w._camera_verified = True
    w.lv_btn.blockSignals(True)
    w.lv_btn.setChecked(True)
    w.lv_btn.blockSignals(False)
    w._on_poll_status(_poll(usb_ok=False))
    assert not w._camera_verified
    assert not w.lv_btn.isChecked()
    assert "disconnected" in w.status_strip.message().lower()


def test_poll_no_usb_in_usb_mode_marks_not_connected():
    w = _sidebar()  # USB mode
    w._camera_verified = True
    w._on_poll_status(_poll(usb_ok=False))  # nothing plugged in
    assert not w._camera_verified
    assert w._light_verified


def test_frame_number_auto_derived_from_roll_subfolder(tmp_path):
    w = _sidebar()
    w.output.folder_roll_btn.setChecked(False)
    w.output.folder_edit.setText(str(tmp_path))
    w.output.roll_edit.setText("Roll007")
    roll_dir = tmp_path / "Roll007"

    def captured_req():
        return w.controller.start_capture.call_args[0][0]

    # Empty output → the first fresh scan is frame 1, targeting a per-roll subfolder.
    w._start_capture(retake=False)
    w.set_scanning(False)  # the finished signal would do this
    assert captured_req().frame_number == 1
    assert captured_req().output_folder == str(roll_dir)  # Output/Roll007/
    # Two triplets already in the roll's subfolder → the next fresh scan is frame 3.
    roll_dir.mkdir(exist_ok=True)
    for n in (1, 2):
        for ch in ("R", "G", "B"):
            (roll_dir / f"Roll007_Frame{n:03d}_{ch}.ARW").write_bytes(b"x")
    w.controller.start_capture.reset_mock()
    w._start_capture(retake=False)
    w.set_scanning(False)  # the finished signal would do this
    assert captured_req().frame_number == 3
    # A retake re-shoots the last frame (2), not a new number.
    w.controller.start_capture.reset_mock()
    w._start_capture(retake=True)
    w.set_scanning(False)  # the finished signal would do this
    assert captured_req().frame_number == 2


@pytest.mark.parametrize(
    "roll_name",
    [
        pytest.param("2026/07", id="posix-separator"),
        pytest.param("/Volumes/scans/Roll007", id="posix-absolute"),
        pytest.param(r"2026\07", id="windows-separator"),
        pytest.param(r"C:\Scans\Roll007", id="windows-absolute"),
        pytest.param(".", id="current-directory"),
        pytest.param("..", id="parent-directory"),
        pytest.param("Roll\0escape", id="nul"),
    ],
)
def test_capture_rejects_unsafe_roll_name(tmp_path, roll_name):
    w = _sidebar()
    w.output.folder_roll_btn.setChecked(False)
    w.output.folder_edit.setText(str(tmp_path))
    w.output.roll_edit.setText(roll_name)

    w._start_capture(retake=False)

    assert not w.controller.start_capture.called
    assert "single safe name" in w.status_strip.message().lower()


def test_blank_roll_name_falls_back_consistently(tmp_path):
    w = _sidebar()
    w.output.folder_roll_btn.setChecked(False)
    w.output.folder_edit.setText(str(tmp_path))
    w.output.roll_edit.clear()

    w._start_capture(retake=False)

    req = w.controller.start_capture.call_args.args[0]
    assert req.roll_name == "Roll001"
    assert req.output_folder == str(tmp_path / "Roll001")
    assert w.output.roll_edit.text() == "Roll001"
    saved = [
        value
        for key, value in (c.args for c in w.controller.session.repo.save_global_setting.call_args_list)
        if key == "scan_output_settings"
    ]
    assert saved[-1]["roll_name"] == "Roll001"


def test_safe_roll_name_is_trimmed_consistently(tmp_path):
    w = _sidebar()
    w.output.folder_roll_btn.setChecked(False)
    w.output.folder_edit.setText(str(tmp_path))
    w.output.roll_edit.setText("  Summer 2026  ")

    w._start_capture(retake=False)

    req = w.controller.start_capture.call_args.args[0]
    assert req.roll_name == "Summer 2026"
    assert req.output_folder == str(tmp_path / "Summer 2026")
    assert w.output.roll_edit.text() == "Summer 2026"
    saved = [
        value
        for key, value in (c.args for c in w.controller.session.repo.save_global_setting.call_args_list)
        if key == "scan_output_settings"
    ]
    assert saved[-1]["roll_name"] == "Summer 2026"


def test_temp_label_hides_when_no_reading():
    w = _sidebar()
    assert w.light_temp.isHidden()  # starts hidden — an empty label paints a dark bg_panel box
    w._on_light_temp(42.0)  # a reading arrives
    assert not w.light_temp.isHidden() and "42" in w.light_temp.text()
    w._on_light_temp(None)  # light unplugged / no telemetry
    assert w.light_temp.isHidden() and w.light_temp.text() == ""  # no lingering placeholder box


def test_setup_hint_toggles_with_gphoto2_availability(monkeypatch):
    w = _sidebar()
    monkeypatch.setattr("importlib.util.find_spec", lambda _name: None)
    w._refresh_setup_hint()
    assert not w._setup_hint.isHidden()  # python-gphoto2 missing → the setup hint shows
    monkeypatch.setattr("importlib.util.find_spec", lambda _name: object())
    w._refresh_setup_hint()
    assert w._setup_hint.isHidden()  # installed → hint hidden (never nags an equipped user)


def test_scan_is_blocked_while_a_calibration_runs():
    """The worker runs one job at a time. A scan clicked mid-calibration would only queue,
    then fire with the exposure the calibration was about to replace — and cancelling the
    calibration would not stop it."""
    w = _sidebar()
    w._calibrating_preset = "Portra 400"
    assert "wait for the calibration to finish" in w._missing_requirements()
    w._apply_gating()
    assert not w.lv_window.scan_btn.isEnabled()
    assert not w.lv_window.retake_btn.isEnabled()
    assert "calibration" in w.gate_hint.text().lower()

    w._calibrating_preset = ""
    assert "wait for the calibration to finish" not in w._missing_requirements()


def test_calibration_is_blocked_while_a_scan_runs():
    w = _sidebar()
    w._on_poll_status(_poll(usb_ok=True))
    assert w.preset_calibrate_action.isEnabled()  # camera + light present
    w.set_scanning(True)
    assert not w.preset_calibrate_action.isEnabled()
    w.set_scanning(False)
    assert w.preset_calibrate_action.isEnabled()


def test_calibrate_button_in_an_open_popup_is_refused_during_a_scan():
    """The '+' button only *opens* the pop-up. If it was already open, its own
    "Calibrate & Save" button is the real trigger — and it must refuse mid-scan."""
    w = _sidebar()
    w.set_scanning(True)
    w._on_calibrate_new_preset("Portra 400")
    assert not w.controller.start_calibration.called
    assert "scan is running" in w.calib_window.status.text().lower()
    assert not w.calib_window.calibrate_btn.isEnabled()


def test_scan_is_refused_while_a_calibration_runs(tmp_path):
    w = _sidebar()
    w.output.folder_edit.setText(str(tmp_path))
    w._calibrating_preset = "Portra 400"
    w._start_capture(retake=False)
    assert not w.controller.start_capture.called
    assert "calibration is running" in w.status_strip.message().lower()


def test_a_second_scan_click_does_not_queue_another_frame(tmp_path):
    w = _sidebar()
    w.output.folder_edit.setText(str(tmp_path))
    w.set_scanning(True)
    w._start_capture(retake=False)
    assert not w.controller.start_capture.called


def test_rgb_preset_sets_the_white_slider_to_zero(monkeypatch):
    w = _sidebar()
    monkeypatch.setattr(w._presets, "get", lambda _n: ScanlightPreset(r_level=200, g_level=100, b_level=90, w_level=0, shutter_r="1/5"))
    w.preset_combo.addItem("TestStock", "TestStock")
    idx = w.preset_combo.findData("TestStock")
    w.preset_combo.setCurrentIndex(idx)
    w._on_preset_selected(idx)
    assert w.w_slider.value() == 0  # RGB preset carries no white; the slider reflects the preset
    assert w.r_slider.value() == 200


def test_builtin_white_preset_turns_rgb_off_and_white_full():
    w = _sidebar()
    idx = w.preset_combo.findData("White Light (B&W or Slide Film)")
    w.preset_combo.setCurrentIndex(idx)
    w._on_preset_selected(idx)
    assert (w.r_slider.value(), w.g_slider.value(), w.b_slider.value()) == (0, 0, 0)  # white-only → RGB off
    assert w.w_slider.value() == 255  # white on full


@pytest.mark.parametrize("has_white", [True, False])
def test_live_view_frames_with_the_preset_rgb_values(has_white):
    # The framing/focusing light IS the preset's RGB (one light for scanning and focusing), never
    # white — so it works on every Scanlight, incl. an RGB-only body with no white LED (issue #455).
    w = _sidebar()
    w._light_has_white = has_white
    w._set_slider(w.r_slider, 200)
    w._set_slider(w.g_slider, 100)
    w._set_slider(w.b_slider, 150)
    w.lv_btn.blockSignals(True)
    w.lv_btn.setChecked(True)  # live view → framing/focusing
    w.lv_btn.blockSignals(False)
    w.controller.set_scanlight_color.reset_mock()
    w._push_light()
    assert w.controller.set_scanlight_color.call_args[0][:4] == (200, 100, 150, 0)


def test_calibration_window_has_iso_and_aperture_but_no_shutter():
    w = _sidebar()
    for attr in ("iso_stepper", "aperture_stepper", "consistency_hint"):
        assert hasattr(w.calib_window, attr), attr
    assert not hasattr(w.calib_window, "shutter_stepper")  # the calibration solves the shutter itself


def test_calibration_steppers_are_populated_and_drive_the_camera(tmp_path, monkeypatch):
    import json

    import negpy.desktop.view.sidebar.scanlight as sl

    p = tmp_path / "settings.json"
    p.write_text(
        json.dumps(
            {
                "iso": {"cur": 100, "writable": True, "options": [{"raw": 100, "label": "100"}, {"raw": 200, "label": "200"}]},
                "aperture": {"cur": 8, "writable": True, "options": [{"raw": 8, "label": "f/8"}, {"raw": 11, "label": "f/11"}]},
            }
        )
    )
    monkeypatch.setattr(sl, "default_settings_path", lambda: str(p))
    w = _sidebar()
    w._camera_verified = True  # the settings file stands in for a connected body
    w._refresh_camera_settings()
    assert w.calib_window.iso_stepper.count() == 2 and w.calib_window.aperture_stepper.count() == 2
    w.calib_window.iso_stepper.setCurrentIndex(w.calib_window.iso_stepper.findData(200))
    w._on_camera_setting("iso", w.calib_window.iso_stepper)
    w._flush_camera_settings()
    w.controller.set_camera_setting.assert_called_with("iso", 200, ANY)  # the calib stepper drives the body


def _rgb_preset(**kw):
    return ScanlightPreset(r_level=200, g_level=100, b_level=90, shutter_r="1/5", **kw)


def test_rgb_preset_keeps_the_scan_live_view_steppers_live(monkeypatch):
    w = _sidebar()  # RGB mode is the default
    monkeypatch.setattr(w._presets, "get", lambda _n: _rgb_preset())
    w.preset_combo.addItem("TestStock", "TestStock")
    idx = w.preset_combo.findData("TestStock")
    w.preset_combo.setCurrentIndex(idx)
    w._on_preset_selected(idx)
    assert not w.lv_window.settings_widget.isHidden()  # the preset's exposure is live on both surfaces


def test_white_preset_keeps_the_scan_live_view_steppers():
    w = _sidebar()
    idx = w.preset_combo.findData("White Light (B&W or Slide Film)")
    w.preset_combo.setCurrentIndex(idx)
    w._on_preset_selected(idx)
    assert not w.lv_window.settings_widget.isHidden()  # white light = nothing calibrated to protect


def test_normal_mode_keeps_the_scan_live_view_steppers():
    w = _sidebar()
    w._set_rgb_mode(False)  # Scanlight unplugged → plain camera-only white-light scanning
    assert not w.lv_window.settings_widget.isHidden()


def _calibrate(w, monkeypatch, name="Portra 400", single_capture=False, sensor_matrix=None):
    """Drive _on_calibration_finished as the worker would (a result exists only when every channel
    hit target — anything else arrives via _on_calibration_exposure). Returns the baked preset."""
    import types

    saved: dict = {}
    monkeypatch.setattr(w._presets, "save", lambda _n, preset: saved.update(preset=preset))
    monkeypatch.setattr(w._presets, "get", lambda _n: None)
    monkeypatch.setattr(w, "_reload_presets", lambda **_k: None)
    w._calibrating_preset = name
    w._on_calibration_finished(
        types.SimpleNamespace(
            levels=(200, 180, 90), shutters=("1/5", "1/5", "1/5"), single_capture=single_capture, sensor_matrix=sensor_matrix
        )
    )
    return saved["preset"]


def test_calibration_exposure_abort_saves_nothing_and_keeps_a_live_retry_window(monkeypatch):
    # The solver proved the target unreachable and aborted — a preset that misses its target is
    # worthless, so none may exist. The calibration window must stay a LIVE retry surface: on the
    # rig, tearing down its stream and leaving the Scanlight off (the service switches it off on
    # exit) made the open window black and dead — it read as a crash, and the ROI/steppers were
    # useless for the retry the advice asks for.
    from negpy.services.capture.calibration import REFERENCE_LEVELS

    w = _sidebar()
    saved: dict = {}
    monkeypatch.setattr(w._presets, "save", lambda _n, preset: saved.update(preset=preset))
    w.calib_window.show()
    w._lv_target = w.calib_window.image  # as _on_preset_new leaves it while the flow runs
    w._calibrating_preset = "Phoenix II"
    w._on_calibration_exposure("over")
    assert not saved, "an aborted calibration must not write a preset"
    assert w._calibrating_preset == ""  # the run is over (Scan re-enabled, inputs unlocked)
    assert w.calib_window.isVisible()  # stays open for the retry
    assert "over-exposed" in w.calib_window.status.text() and "close the aperture" in w.calib_window.status.text()
    # The retry surface stays alive: frames keep routing into this window (no teardown, no
    # retargeting), and the framing light is re-lit so the user sees the film, not black.
    assert w._lv_target is w.calib_window.image
    w.controller.stop_live_view.assert_not_called()
    w.controller.set_scanlight_color.assert_called_with(*REFERENCE_LEVELS, 0, w._settings.port)
    assert w._exposure_popup is not None
    assert "was not saved" in w._exposure_popup.text()
    assert "Close the aperture" in w._exposure_popup.informativeText()


def test_calibration_exposure_abort_under_advises_opening_the_aperture(monkeypatch):
    w = _sidebar()
    w._calibrating_preset = "Phoenix II"
    w._on_calibration_exposure("under")
    assert "under-exposed" in w.calib_window.status.text() and "open the aperture" in w.calib_window.status.text()
    assert "Open the aperture" in w._exposure_popup.informativeText()


def test_calibration_on_target_opens_no_popup(monkeypatch):
    w = _sidebar()
    _calibrate(w, monkeypatch)
    assert w._exposure_popup is None


def test_calibration_outcome_survives_the_light_echo(monkeypatch):
    # The bug this pins: _on_calibration_finished sets the R/G/B sliders, each start()s the 60 ms
    # light debounce; the worker's light_set echo then wrote "Light: R… G… B…" over the outcome
    # line, which lived for a blink and vanished. The immediate assertions above never caught it
    # because the echo arrives after the handler returns.
    w = _sidebar()
    _calibrate(w, monkeypatch)
    assert "Saved preset" in w.status_strip.message()
    w._on_light_set(213, 92, 78, 0)  # the async echo, exactly as the worker delivers it
    assert "Saved preset" in w.status_strip.message(), "the light echo must not clobber the calibration outcome"
    # The pin is not forever: the next user-driven status (a new flow) replaces it, and the ambient
    # light echo works again afterwards.
    w._set_status("Calibrating a new preset. See the pop-up.")
    w._on_light_set(10, 20, 30, 0)
    assert w.status_strip.message() == "Light: R10 G20 B30"


def test_calibration_bakes_the_metered_iso_and_aperture(tmp_path, monkeypatch):
    import json

    import negpy.desktop.view.sidebar.scanlight as sl

    p = tmp_path / "settings.json"
    p.write_text(
        json.dumps(
            {
                "iso": {"cur": 2, "writable": True, "options": [{"raw": 0, "label": "Auto"}, {"raw": 2, "label": "100"}]},
                "aperture": {"cur": 8, "writable": True, "options": [{"raw": 8, "label": "f/8"}]},
            }
        )
    )
    monkeypatch.setattr(sl, "default_settings_path", lambda: str(p))
    preset = _calibrate(_sidebar(), monkeypatch)
    assert preset.iso == "100" and preset.aperture == "f/8" and preset.shutter_r == "1/5"


def test_calibration_bakes_no_aperture_for_a_manual_lens(tmp_path, monkeypatch):
    import json

    import negpy.desktop.view.sidebar.scanlight as sl

    p = tmp_path / "settings.json"  # a manual lens: gphoto omits the aperture key entirely
    p.write_text(json.dumps({"iso": {"cur": 2, "writable": True, "options": [{"raw": 2, "label": "100"}]}}))
    monkeypatch.setattr(sl, "default_settings_path", lambda: str(p))
    preset = _calibrate(_sidebar(), monkeypatch, name="HP5")
    assert preset.iso == "100" and preset.aperture == ""  # set by hand on the ring


def test_applying_an_rgb_preset_drives_the_body_iso_and_aperture(tmp_path, monkeypatch):
    import json

    import negpy.desktop.view.sidebar.scanlight as sl

    p = tmp_path / "settings.json"
    p.write_text(
        json.dumps(
            {
                "iso": {"cur": 0, "writable": True, "options": [{"raw": 0, "label": "Auto"}, {"raw": 2, "label": "100"}]},
                "aperture": {"cur": 8, "writable": True, "options": [{"raw": 8, "label": "f/8"}, {"raw": 11, "label": "f/11"}]},
            }
        )
    )
    monkeypatch.setattr(sl, "default_settings_path", lambda: str(p))
    w = _sidebar()
    monkeypatch.setattr(w._presets, "get", lambda _n: _rgb_preset(iso="100", aperture="f/11"))
    w.preset_combo.addItem("TestStock", "TestStock")
    idx = w.preset_combo.findData("TestStock")
    w.preset_combo.setCurrentIndex(idx)
    w._on_preset_selected(idx)
    w.controller.set_camera_setting.assert_any_call("iso", 2, "100")  # label "100" → this body's raw, checked again at the write
    w.controller.set_camera_setting.assert_any_call("aperture", 11, "f/11")  # label "f/11" → raw


def test_applying_rgb_preset_shows_and_stores_the_exposure(monkeypatch):
    w = _sidebar()
    w._camera_verified = True  # the settings file stands in for a connected body
    monkeypatch.setattr(w._presets, "get", lambda _n: _rgb_preset(iso="100", aperture="f/8"))
    w.preset_combo.addItem("TestStock", "TestStock")
    idx = w.preset_combo.findData("TestStock")
    w.preset_combo.setCurrentIndex(idx)
    w._on_preset_selected(idx)
    assert w.iso_stepper.currentText() == "100" and w.aperture_stepper.currentText() == "f/8"  # read-only steppers
    assert w.shutter_stepper.currentText() == "1/5"  # _rgb_preset defaults the shutter to 1/5
    assert w._settings.iso == "100" and w._settings.aperture == "f/8"  # what the scan will force
    assert w.iso_stepper.isEnabled()  # the recipe's exposure is live: a step overrides it until the preset is picked again


def test_white_preset_clears_the_exposure_fields():
    w = _sidebar()
    w._camera_verified = True  # the settings file stands in for a connected body
    w._apply_preset_exposure("100", "f/8")  # leftover from a previous RGB preset
    idx = w.preset_combo.findData("White Light (B&W or Slide Film)")
    w.preset_combo.setCurrentIndex(idx)
    w._on_preset_selected(idx)
    assert w.iso_stepper.currentText() == "" and w._settings.iso == ""  # white-light frees the exposure
    assert not w._exposure_widget.isHidden() and w.iso_stepper.isEnabled()  # the steppers stay and drive the body


def test_manual_preset_option_unlocks_editing():
    w = _sidebar()
    w._camera_verified = True  # a manual preset needs the camera's exposure choices
    w._on_preset_manual()
    assert w._manual_mode
    assert w.r_slider.isEnabled() and w.iso_stepper.isEnabled() and w.shutter_stepper.isEnabled()
    assert w.preset_save_btn.isEnabled()  # the floppy is active only while building a manual preset


def test_white_slider_is_locked_off_in_manual_mode():
    w = _sidebar()
    w._camera_verified = True
    w._set_slider(w.w_slider, 200)  # leftover from a white-light preset
    w._on_preset_manual()
    assert w.w_slider.value() == 0 and not w.w_slider.isEnabled()  # RGB + white can't combine on the Scanlight
    w._push_light()
    assert w.controller.set_scanlight_color.call_args[0][3] == 0  # the white LED stays off while building


def test_selecting_a_preset_is_read_only(monkeypatch):
    w = _sidebar()
    w._camera_verified = True  # the settings file stands in for a connected body
    monkeypatch.setattr(w._presets, "get", lambda _n: _rgb_preset(iso="100", aperture="f/8"))
    w.preset_combo.addItem("TestStock", "TestStock")
    idx = w.preset_combo.findData("TestStock")
    w.preset_combo.setCurrentIndex(idx)
    w._on_preset_selected(idx)
    assert not w._manual_mode
    assert not w.r_slider.isEnabled() and w.iso_stepper.isEnabled()  # no dragging a stored recipe's levels; its exposure is live
    assert not w.preset_save_btn.isEnabled()  # floppy greyed out


def test_manual_save_bakes_the_stepper_values_and_exits(tmp_path, monkeypatch):
    import json

    import negpy.desktop.view.sidebar.scanlight as sl

    p = tmp_path / "settings.json"
    p.write_text(
        json.dumps(
            {
                "iso": {"cur": 2, "writable": True, "options": [{"raw": 2, "label": "100"}, {"raw": 3, "label": "200"}]},
                "shutter": {"cur": 1, "writable": True, "options": [{"raw": 0, "label": "1/2"}, {"raw": 1, "label": "1/5"}]},
                "aperture": {"cur": 8, "writable": True, "options": [{"raw": 8, "label": "f/8"}]},
            }
        )
    )
    monkeypatch.setattr(sl, "default_settings_path", lambda: str(p))
    w = _sidebar()
    w._camera_verified = True
    saved: dict = {}
    monkeypatch.setattr(w._presets, "save", lambda _n, preset: saved.update(preset=preset))
    monkeypatch.setattr(w._presets, "get", lambda _n: None)
    monkeypatch.setattr(w, "_reload_presets", lambda **_k: None)
    monkeypatch.setattr(sl.QInputDialog, "getText", lambda *a, **k: ("Homebrew", True))
    w._on_preset_manual()
    assert w.iso_stepper.count() == 2  # steppers filled from the body's own choices
    w._on_preset_save()  # the floppy
    assert saved["preset"].iso == "100" and saved["preset"].shutter_r == "1/5" and saved["preset"].aperture == "f/8"
    assert not w._manual_mode  # saving returns to the read-only, preset-driven state


def test_manual_stepper_edits_survive_a_periodic_refresh(tmp_path, monkeypatch):
    import json

    import negpy.desktop.view.sidebar.scanlight as sl

    p = tmp_path / "settings.json"
    p.write_text(
        json.dumps(
            {
                "iso": {"cur": 2, "writable": True, "options": [{"raw": 2, "label": "100"}, {"raw": 3, "label": "200"}]},
                "shutter": {"cur": 1, "writable": True, "options": [{"raw": 0, "label": "1/2"}, {"raw": 1, "label": "1/5"}]},
                "aperture": {"cur": 8, "writable": True, "options": [{"raw": 8, "label": "f/8"}]},
            }
        )
    )
    monkeypatch.setattr(sl, "default_settings_path", lambda: str(p))
    w = _sidebar()
    w._camera_verified = True
    w._on_preset_manual()  # one-shot populate: ISO stepper lands on the body's "100"
    w.iso_stepper._step(1)  # the user steps it to 200 with the arrow
    w._on_sidebar_exposure_changed("iso", w.iso_stepper)
    assert w._settings.iso == "200"
    w._refresh_camera_settings()  # a periodic refresh (body still reports 100 — write not landed / no session)
    assert w.iso_stepper.currentText() == "200"  # not snapped back to the body's value
    assert w._settings.iso == "200"


def test_set_by_hand_sets_the_light_without_a_camera():
    w = _sidebar()  # no camera verified by default
    assert w.preset_manual_action.isEnabled()  # an untethered camera still needs the light set by hand
    w._on_preset_manual()
    assert w._manual_mode
    assert all(s.isEnabled() for s in (w.r_slider, w.g_slider, w.b_slider)) and w.capture_btn.isEnabled()
    assert not any(s.isEnabled() for s in (w.iso_stepper, w.shutter_stepper, w.aperture_stepper))
    assert "Connect the camera" in w.preset_hint.text()
    w.r_slider.setValue(90)
    w._push_light()
    assert w.controller.set_scanlight_color.call_args[0][0] == 90


def test_set_by_hand_without_a_camera_saves_no_exposure(monkeypatch):
    import negpy.desktop.view.sidebar.scanlight as sl

    w = _sidebar()
    _select_stored(w, monkeypatch, _rgb_preset(iso="200", aperture="f/8"))  # leaves its exposure on the steppers
    w._on_preset_manual()
    assert [s.currentText() for s in (w.iso_stepper, w.shutter_stepper, w.aperture_stepper)] == ["", "", ""]
    saved: dict = {}
    monkeypatch.setattr(w._presets, "save", lambda _n, preset: saved.update(preset=preset))
    monkeypatch.setattr(w._presets, "get", lambda _n: None)
    monkeypatch.setattr(w, "_reload_presets", lambda **_k: None)
    monkeypatch.setattr(sl.QInputDialog, "getText", lambda *a, **k: ("Untethered", True))
    w._on_preset_save()
    preset = saved["preset"]
    assert (preset.shutter_r, preset.iso, preset.aperture) == ("", "", "")  # a scan keeps the camera's own exposure
    assert (preset.r_level, preset.g_level, preset.b_level) == (200, 100, 90)


def test_a_camera_that_connects_during_set_by_hand_fills_the_exposure(tmp_path, monkeypatch):
    import json

    import negpy.desktop.view.sidebar.scanlight as sl

    p = tmp_path / "settings.json"
    p.write_text(
        json.dumps(
            {
                "iso": {"cur": 2, "writable": True, "options": [{"raw": 2, "label": "100"}, {"raw": 3, "label": "200"}]},
                "shutter": {"cur": 1, "writable": True, "options": [{"raw": 0, "label": "1/2"}, {"raw": 1, "label": "1/5"}]},
                "aperture": {"cur": 8, "writable": True, "options": [{"raw": 8, "label": "f/8"}]},
            }
        )
    )
    monkeypatch.setattr(sl, "default_settings_path", lambda: str(p))
    w = _sidebar()
    w._on_preset_manual()
    w._on_poll_status(_poll(usb_ok=True, usb_model="Canon"))
    assert all(s.isEnabled() for s in (w.iso_stepper, w.shutter_stepper, w.aperture_stepper))
    assert (w._settings.iso, w._settings.shutter_r, w._settings.aperture) == ("100", "1/5", "f/8")
    assert "Connect the camera" not in w.preset_hint.text()
    w._on_poll_status(_poll(usb_ok=False))  # the camera goes away again
    assert not w.iso_stepper.isEnabled() and w.iso_stepper.currentText() == ""
    assert (w._settings.iso, w._settings.shutter_r, w._settings.aperture) == ("", "", "")  # Save bakes no stale exposure
    assert "Connect the camera" in w.preset_hint.text()
    w._on_poll_status(_poll(usb_ok=True, usb_model="Canon"))  # back: the body still holds the steps
    assert (w._settings.iso, w._settings.shutter_r, w._settings.aperture) == ("100", "1/5", "f/8")


def _exposure_labels(w):
    return [s.currentText() for s in (w.iso_stepper, w.shutter_stepper, w.aperture_stepper)]


def test_set_by_hand_blanks_a_previous_exposure_until_the_camera_publishes_its_own(tmp_path, monkeypatch):
    import negpy.desktop.view.sidebar.scanlight as sl

    monkeypatch.setattr(sl, "default_settings_path", lambda: str(tmp_path / "missing.json"))  # not written yet
    w = _sidebar()
    w._camera_verified = True
    _select_stored(w, monkeypatch, _rgb_preset(iso="200", aperture="f/8"))
    w._on_preset_manual()
    assert _exposure_labels(w) == ["", "", ""]
    assert (w._settings.iso, w._settings.shutter_r, w._settings.aperture) == ("", "", "")


def test_a_built_in_preset_without_a_camera_locks_the_exposure():
    w = _sidebar()
    idx = w.preset_combo.findData("Trichrome, Color Negative")
    w.preset_combo.setCurrentIndex(idx)
    w._on_preset_selected(idx)
    assert not any(s.isEnabled() for s in (w.iso_stepper, w.shutter_stepper, w.aperture_stepper))
    assert w.iso_stepper.toolTip() == "Connect the camera to set the exposure."


def test_a_settings_file_left_by_an_unplugged_camera_fills_nothing(tmp_path, monkeypatch):
    import json

    import negpy.desktop.view.sidebar.scanlight as sl

    p = tmp_path / "settings.json"
    p.write_text(json.dumps({"iso": {"cur": 2, "writable": True, "options": [{"raw": 2, "label": "100"}]}}))
    monkeypatch.setattr(sl, "default_settings_path", lambda: str(p))
    w = _sidebar()  # no camera
    w._on_preset_manual()
    w._refresh_camera_settings()
    assert _exposure_labels(w) == ["", "", ""] and w.lv_window.iso_stepper.count() == 0


def _white_preset_item(w):
    from PyQt6.QtGui import QStandardItemModel

    import negpy.desktop.view.sidebar.scanlight as sl

    idx = w.preset_combo.findData(next(iter(sl._BUILTIN_WHITE_PRESETS)))
    model = w.preset_combo.model()
    assert isinstance(model, QStandardItemModel)
    return model.item(idx)


def test_rgb_only_scanlight_hides_white_slider_and_preset():
    w = _sidebar()
    w._light_verified, w._light_has_white = True, False  # a v1-v3 body: no white LED
    w._refresh_light_channels()
    assert w.w_slider.isHidden()  # W slider gone
    assert not _white_preset_item(w).isEnabled()


def test_white_scanlight_keeps_white_slider_and_preset():
    w = _sidebar()
    w._light_verified, w._light_has_white = True, True  # v4 / Big
    w._refresh_light_channels()
    assert not w.w_slider.isHidden()
    assert _white_preset_item(w).isEnabled()


def test_poll_status_carries_white_capability_to_the_ui():
    w = _sidebar()
    w._on_poll_status({"light_ok": True, "light_detail": "hw2 (fw1)", "light_has_white": False, "usb_ok": False, "usb_model": ""})
    assert w._light_has_white is False and w.w_slider.isHidden()


def test_rgb_only_scanlight_hides_the_temperature():
    w = _sidebar()
    w._light_has_white = False  # v1-v3: no temperature sensor, reports a bogus 0 °C
    w._on_light_temp(0.0)
    assert w.light_temp.isHidden()  # not shown as "0 °C"


def test_white_scanlight_shows_the_temperature():
    w = _sidebar()
    w._light_has_white = True  # v4 / Big have a thermistor
    w._on_light_temp(42.0)
    assert not w.light_temp.isHidden() and "42" in w.light_temp.text()


def test_rgb_preset_shows_the_exposure_fields(monkeypatch):
    w = _sidebar()
    monkeypatch.setattr(w._presets, "get", lambda _n: _rgb_preset(iso="100", aperture="f/8"))
    w.preset_combo.addItem("TestStock", "TestStock")
    idx = w.preset_combo.findData("TestStock")
    w.preset_combo.setCurrentIndex(idx)
    w._on_preset_selected(idx)
    assert not w._exposure_widget.isHidden()


def test_scan_request_carries_the_preset_exposure(tmp_path):
    w = _sidebar()  # RGB mode is the default
    w._apply_preset_exposure("100", "f/8")  # as selecting a calibrated RGB preset would
    w.output.folder_edit.setText(str(tmp_path))
    w.output.roll_edit.setText("Roll001")
    w._start_capture(retake=False)
    req = w.controller.start_capture.call_args[0][0]
    assert req.iso == "100" and req.aperture == "f/8"  # the worker forces these on the body


def test_available_shutters_drops_unparseable_labels_from_any_body(monkeypatch):
    # The camera's shutter ladder is untrusted input: the a7 IV publishes "1/0" (a bulb-like label
    # with a zero denominator), other bodies publish "Bulb"/"" etc. _available_shutters must skip
    # every unparseable label without crashing and keep the usable ones, whatever the model. This
    # guards Bug 4 generically (any body), not just the specific a7 IV "1/0" that was reported.
    w = _sidebar()
    monkeypatch.setattr(
        w,
        "_settings_json",
        lambda: {
            "shutter": {
                "options": [
                    {"label": "1/250"},
                    {"label": "1/0"},  # a7 IV bulb-like: zero denominator (was an uncaught crash)
                    {"label": "Bulb"},  # string bulb: non-numeric
                    {"label": ""},  # empty label
                    {"label": "1/60"},
                    {"label": "2"},  # 2 s: within the calibration range (under-exposure cure) → kept
                    {"label": "30"},  # 30 s: parses fine but outside the solver's ladder → dropped
                ]
            }
        },
    )
    # No exception, junk dropped, usable labels kept fastest-first — INCLUDING the 2 s label (the
    # under-exposure cure needs it; a <=1 s cap here would silently block it).
    assert w._available_shutters() == ("1/250", "1/60", "2")


def test_available_shutters_clamps_to_the_solver_ladder_at_both_ends(monkeypatch):
    # This per-body ladder overrides the built-in one, so every limit the solver relies on must hold
    # here too. The floor is the PWM-banding guard: the Scanlight dims at 40 kHz, so a 1/250 s frame
    # integrates ~160 pulses while a body's 1/8000 s catches ~5 and meters noise. Bodies publish down
    # to 1/8000, so without this clamp the probe could halve its way there and poison k.
    from negpy.services.capture.calibration import SHUTTER_CANDIDATES, shutter_seconds

    w = _sidebar()
    monkeypatch.setattr(
        w,
        "_settings_json",
        lambda: {
            "shutter": {
                "options": [
                    {"label": "1/8000"},  # far below the solver's floor → dropped (PWM banding)
                    {"label": "1/1000"},  # still faster than the ladder's floor → dropped
                    {"label": "1/250"},  # exactly the floor → kept
                    {"label": "1/60"},
                    {"label": "2"},  # exactly the ceiling → kept
                    {"label": "4"},  # beyond the ceiling → dropped
                ]
            }
        },
    )
    assert w._available_shutters() == ("1/250", "1/60", "2")
    # Bounds are derived from the solver's ladder, never restated — extending SHUTTER_CANDIDATES
    # must widen this automatically, or the two silently disagree depending on whether live view
    # published a ladder.
    assert shutter_seconds(SHUTTER_CANDIDATES[0]) <= shutter_seconds("1/250")
    assert shutter_seconds("2") <= shutter_seconds(SHUTTER_CANDIDATES[-1])


def test_calibration_finish_zeroes_the_white_slider_and_preset(monkeypatch):
    # A calibrated preset is RGB-only (the Scanlight can't mix white with RGB). If the W slider
    # still carries a prior white preset's 255, it must not leak into the saved preset. Regression:
    # the calibrated preset stored w_level=255 and the slider kept showing white on (Bug 2).
    w = _sidebar()
    w._set_slider(w.w_slider, 255)  # as a previously selected white-light preset would leave it
    preset = _calibrate(w, monkeypatch)
    assert preset.w_level == 0  # baked preset carries no white
    assert w.w_slider.value() == 0  # and the slider reflects it


def test_new_preset_frames_with_the_calibration_start_point_not_the_preset(monkeypatch):
    # Opening the calibration pop-up frames with the calibration's fixed start point
    # (REFERENCE_LEVELS) — not the leftover R/G/B of the previously selected preset (Bug 5). It
    # pushes that light DIRECTLY and leaves the shared R/G/B/W sliders on the selected preset, so
    # the preset's own light is restored on cancel/hand-off (the shared-slider regression).
    from negpy.services.capture.calibration import REFERENCE_LEVELS

    w = _sidebar()  # RGB mode is the default
    for slider, value in ((w.r_slider, 40), (w.g_slider, 30), (w.b_slider, 250), (w.w_slider, 0)):
        w._set_slider(slider, value)  # the selected preset — distinct from REFERENCE_LEVELS
    w._on_preset_new()
    r, g, b, wl, _port = w.controller.set_scanlight_color.call_args[0]
    assert (r, g, b, wl) == (*REFERENCE_LEVELS, 0)  # framed at the calibration start point
    assert (w.r_slider.value(), w.g_slider.value(), w.b_slider.value()) == (40, 30, 250)  # preset untouched


def test_cancelling_calibration_leaves_scan_framing_on_the_preset():
    # The scan window frames on the selected preset's RGB. Cancelling the calibration pop-up must not
    # leave the scan framing stuck on the calibration start-point light — the shared R/G/B/W sliders
    # are why the direct-push framing light matters (guards the regression Bug 5's first fix caused).
    w = _sidebar()
    for slider, value in ((w.r_slider, 40), (w.g_slider, 30), (w.b_slider, 250), (w.w_slider, 0)):
        w._set_slider(slider, value)  # the selected preset — distinct from REFERENCE_LEVELS
    w._on_preset_new()  # frames at the start point (pushed directly, sliders untouched)
    w._on_calib_window_closed()  # cancel
    w.controller.set_scanlight_color.reset_mock()
    w._on_live_view_toggled(True)  # open the scan live view
    r, g, b, wl, _port = w.controller.set_scanlight_color.call_args[0]
    assert (r, g, b, wl) == (40, 30, 250, 0)  # the preset's light, not the start-point framing light


def test_calibration_pop_up_settings_poll_re_enables_iso_and_aperture(tmp_path, monkeypatch):
    # Bug 1: after camera idle, opening the calibration pop-up directly used to leave ISO/aperture
    # greyed out because the ~1/s settings poll only ran while the SCAN window streamed. It now runs
    # for the calibration window too, so a fresh writable settings JSON re-enables its ISO/aperture
    # without first opening the scan window (Robin's workaround). Guards against re-gating the poll.
    import json

    from PyQt6.QtGui import QPixmap

    import negpy.desktop.view.sidebar.scanlight as sl

    p = tmp_path / "settings.json"
    p.write_text(
        json.dumps(
            {
                "iso": {"cur": 2, "writable": True, "options": [{"raw": 0, "label": "Auto"}, {"raw": 2, "label": "100"}]},
                "aperture": {"cur": 8, "writable": True, "options": [{"raw": 8, "label": "f/8"}]},
            }
        )
    )
    monkeypatch.setattr(sl, "default_settings_path", lambda: str(p))

    w = _sidebar()
    w._camera_verified = True  # the settings file stands in for a connected body
    w.calib_window.iso_stepper.setEnabled(False)  # camera-idle: greyed out
    w.calib_window.aperture_stepper.setEnabled(False)
    w._lv_target = w.calib_window.image  # the calibration pop-up is the streaming target
    w._calibrating_preset = ""  # not mid-run (a run would legitimately keep them locked)

    # Drive one live-view frame landing on the ~1/s poll boundary.
    img = tmp_path / "frame.png"
    pm = QPixmap(8, 8)
    pm.fill()
    assert pm.save(str(img), "PNG")  # a valid image so _refresh_live_view gets past the null check
    w._lv_jpeg_path = str(img)
    w._lv_last_mtime = 0.0
    w._lv_frames_seen = 11  # +1 → 12 → the poll fires

    w._refresh_live_view()

    assert w.calib_window.iso_stepper.isEnabled()  # writable body value → re-enabled by the poll
    assert w.calib_window.aperture_stepper.isEnabled()
    assert w.calib_window.iso_stepper.count() == 2  # and populated from the body's options


def test_calibrate_request_carries_the_iso_aperture_normalized_start_point(tmp_path, monkeypatch):
    # Phase-1 wiring: the sidebar reads the body's live ISO/aperture and hands the solver a start
    # point scaled to them. ISO 400 (2 stops more sensitive) → start shutter 2 stops faster (1/5 → 1/20);
    # levels stay fixed (same Scanlight).
    import json

    import negpy.desktop.view.sidebar.scanlight as sl
    from negpy.services.capture.calibration import REFERENCE_LEVELS

    p = tmp_path / "settings.json"
    p.write_text(
        json.dumps(
            {
                "iso": {"cur": 4, "writable": True, "options": [{"raw": 4, "label": "400"}]},
                "aperture": {"cur": 8, "writable": True, "options": [{"raw": 8, "label": "f/8"}]},
                "shutter": {"options": [{"label": "1/250"}, {"label": "1/20"}, {"label": "1/5"}]},
            }
        )
    )
    monkeypatch.setattr(sl, "default_settings_path", lambda: str(p))

    w = _sidebar()
    roi_sentinel = object()
    monkeypatch.setattr(w.calib_window.image, "roi", lambda: roi_sentinel)
    w._on_calibrate_new_preset("Portra 400")

    req = w.controller.start_calibration.call_args[0][0]
    assert req.roi is roi_sentinel
    assert req.start_shutter == "1/20"  # 1/5 scaled 2 stops faster for ISO 400
    assert req.start_levels == REFERENCE_LEVELS  # unchanged — same light for every body
    assert req.shutter_candidates == ("1/250", "1/20", "1/5")


def test_legacy_white_process_mode_names_still_load():
    """A `scanlight_settings` dict saved before the process-mode rename carries the old
    names; they must resolve to a mode rather than silently reading as autodetect."""
    assert ScanlightSettings(white_process_mode="E-6").white_process_mode is WhiteCaptureMode.E6
    assert ScanlightSettings(white_process_mode="B&W").white_process_mode is WhiteCaptureMode.BW
    assert ScanlightSettings(white_process_mode="nonsense").white_process_mode is WhiteCaptureMode.AUTO


def _settings_json(tmp_path, monkeypatch, *, writable=True, options=("1/60", "1/30", "1/8")):
    import json

    from negpy.desktop.view.sidebar import scanlight as mod

    path = tmp_path / "lv.json"
    payload = {"shutter": {"cur": 0, "writable": writable, "options": [{"label": lbl, "raw": i} for i, lbl in enumerate(options)]}}
    path.write_text(json.dumps(payload))
    monkeypatch.setattr(mod, "default_settings_path", lambda: str(path))
    return path


def test_shutter_ladder_ignores_a_body_that_reports_it_read_only(tmp_path, monkeypatch):
    """Issue #768: a body that reports the shutter read-only swallows every write silently, and
    solving against speeds it cannot set is what produced "camera rejected it or it did not settle"."""
    w = _sidebar()
    _settings_json(tmp_path, monkeypatch, writable=True)
    assert w._available_shutters() == ("1/60", "1/30", "1/8")

    _settings_json(tmp_path, monkeypatch, writable=False)
    assert w._available_shutters() == ()


def test_calibration_refuses_rather_than_writing_a_foreign_shutter_label(tmp_path, monkeypatch):
    """With no ladder from the body, the only labels available are the built-in ones — spelled in
    one vendor's vocabulary. Say what is wrong instead of writing them onto someone else's camera."""
    w = _sidebar()
    _settings_json(tmp_path, monkeypatch, writable=False)
    w.calib_window.image._roi = (0.4, 0.4, 0.2, 0.2)

    w._on_calibrate_new_preset("Portra 400")

    assert not w.controller.start_calibration.called
    assert "settable shutter speeds" in w.calib_window.status.text()
    assert not w._calibrating_preset  # the run never started


@pytest.mark.parametrize("key, signal", [("S", "scanRequested"), ("R", "retakeRequested")])
def test_live_view_letter_keys_win_over_main_window_shortcuts(key, signal):
    # The main window binds S and R too, and on macOS it sees a panel's keys.
    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QKeySequence, QShortcut
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QMainWindow

    from negpy.desktop.view.sidebar.live_view_window import LiveViewWindow
    from negpy.desktop.view.widgets.floating_panel import float_over_app

    main = QMainWindow()
    main_fired = []
    QShortcut(QKeySequence(key), main).activated.connect(lambda: main_fired.append(key))
    win = LiveViewWindow(main)
    float_over_app(win, platform="darwin")
    fired = []
    getattr(win, signal).connect(lambda: fired.append(key))
    main.show()
    win.show()
    win.activateWindow()
    assert QTest.qWaitForWindowActive(win, 2000)
    win.scan_btn.setFocus()
    QTest.keyClick(win.scan_btn, getattr(Qt.Key, f"Key_{key}"))
    assert fired == [key]
    assert main_fired == []
    win.close()
    main.close()


def test_live_view_keys_follow_a_rebind():
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest

    from negpy.desktop.view.shortcut_registry import default_bindings, set_current_bindings
    from negpy.desktop.view.sidebar.live_view_window import LiveViewWindow

    win = LiveViewWindow()
    fired = []
    win.scanRequested.connect(lambda: fired.append("scan"))
    set_current_bindings({**default_bindings(), "live_view_scan": "Shift+Space"})
    try:
        QTest.keyClick(win, Qt.Key.Key_S)
        QTest.keyClick(win, Qt.Key.Key_Space, Qt.KeyboardModifier.ShiftModifier)
        win.apply_shortcut_tooltips()
        assert "Space" in win.scan_btn.toolTip()
    finally:
        set_current_bindings(default_bindings())
    assert fired == ["scan"]


def test_live_view_matches_a_shifted_symbol_binding():
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest

    from negpy.desktop.view.shortcut_registry import default_bindings, set_current_bindings
    from negpy.desktop.view.sidebar.live_view_window import LiveViewWindow

    win = LiveViewWindow()
    fired = []
    win.retakeRequested.connect(lambda: fired.append("retake"))
    set_current_bindings({**default_bindings(), "live_view_retake": "?"})
    try:
        QTest.keyClick(win, Qt.Key.Key_Question, Qt.KeyboardModifier.ShiftModifier)
    finally:
        set_current_bindings(default_bindings())
    assert fired == ["retake"]


def test_live_view_prefers_the_exact_shift_binding():
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest

    from negpy.desktop.view.shortcut_registry import default_bindings, set_current_bindings
    from negpy.desktop.view.sidebar.live_view_window import LiveViewWindow

    win = LiveViewWindow()
    fired = []
    win.scanRequested.connect(lambda: fired.append("scan"))
    win.retakeRequested.connect(lambda: fired.append("retake"))
    set_current_bindings({**default_bindings(), "live_view_scan": "S", "live_view_retake": "Shift+S"})
    try:
        QTest.keyClick(win, Qt.Key.Key_S, Qt.KeyboardModifier.ShiftModifier)
        QTest.keyClick(win, Qt.Key.Key_S)
    finally:
        set_current_bindings(default_bindings())
    assert fired == ["retake", "scan"]


@pytest.mark.parametrize("on", [True, False])
def test_scan_as_roll_reaches_the_capture_request(tmp_path, on):
    w = _sidebar()
    w.output.folder_edit.setText(str(tmp_path))
    w.output.as_roll_btn.setChecked(on)

    w._start_capture(retake=False)

    assert w.controller.start_capture.call_args.args[0].as_roll is on


def test_folder_as_roll_captures_into_the_output_folder_itself(tmp_path):
    folder = tmp_path / "Portra 400"
    folder.mkdir()
    w = _sidebar()
    w.output.folder_edit.setText(str(folder))

    w._start_capture(retake=False)

    req = w.controller.start_capture.call_args.args[0]
    assert req.output_folder == str(folder)
    assert req.roll_name == "Portra 400"
    assert req.as_roll is True
    assert not w.output.roll_edit.isEnabled()


def _streaming_sidebar():
    w = _sidebar()
    w.lv_btn.blockSignals(True)
    w.lv_btn.setChecked(True)
    w.lv_btn.blockSignals(False)
    return w


def test_a_click_resets_the_focus_meter_peak():
    w = _streaming_sidebar()
    w._focus_meter._peak = 5.0
    w._on_magnifier_click(0.5, 0.5)
    assert w._focus_meter._peak == 0.0


def test_a_click_only_resets_the_meter_once_the_magnifier_is_unavailable():
    w = _streaming_sidebar()
    w._on_magnifier_click(0.5, 0.5)
    w._on_magnifier_unavailable("cannot stream its magnified view")
    assert not w._magnifier_on
    assert not w._focus_settle_timer.isActive()
    w.controller.set_focus_magnifier_pos.reset_mock()
    w._focus_meter._peak = 5.0
    w._on_magnifier_click(0.5, 0.5)
    assert not w.controller.set_focus_magnifier_pos.called
    assert w._focus_meter._peak == 0.0


def test_live_view_window_shows_the_focus_reading():
    w = _sidebar()
    w.lv_window.set_focus(0.5)
    assert w.lv_window.focus_label.text() == "Focus meter: 50% of peak"
    w.lv_window.set_focus(0.995)
    assert w.lv_window.focus_label.text() == "Focus meter: at peak"
    w.lv_window.set_focus(None)
    assert w.lv_window.focus_label.text() == "Focus meter: no reading"


def _select_stored(w, monkeypatch, preset):
    monkeypatch.setattr(w._presets, "get", lambda _n: preset)
    w.preset_combo.addItem("TestStock", "TestStock")
    idx = w.preset_combo.findData("TestStock")
    w.preset_combo.setCurrentIndex(idx)
    w._on_preset_selected(idx)


def test_single_capture_preset_is_shown_read_only_and_scans_one_exposure(tmp_path, monkeypatch):
    w = _sidebar()
    _select_stored(w, monkeypatch, _rgb_preset(iso="100", aperture="f/8", single_capture=True))
    assert w.capture_btn.currentIndex() == 1 and not w.capture_btn.isEnabled()
    assert "lit together" in w.preset_hint.text()
    assert not w.inter_exposure_delay_slider.isEnabled()  # one exposure has no channel gap

    w.output.folder_edit.setText(str(tmp_path))
    w.output.roll_edit.setText("Roll001")
    w._start_capture(retake=False)
    req = w.controller.start_capture.call_args[0][0]
    assert req.single_capture and req.rgb_mode and not req.white_mode
    assert (req.levels, req.shutters[0], req.iso, req.aperture) == ((200, 100, 90), "1/5", "100", "f/8")


def test_channel_delay_is_live_for_one_exposure_plus_infrared(monkeypatch):
    w = _sidebar()
    _select_stored(w, monkeypatch, _rgb_preset(single_capture=True))
    w._light_has_ir = True
    w._on_ir_toggled(True)
    assert w.inter_exposure_delay_slider.isEnabled()
    w._on_ir_toggled(False)
    assert not w.inter_exposure_delay_slider.isEnabled()


@pytest.mark.parametrize(
    ("capturing", "infrared", "files", "expected"),
    [
        (("R", "G", "B", "IR"), True, ("_R", "_G", "_B", "_IR"), "Captured frame 003. Inverting in NegPy…"),
        (("R", "G", "B", "IR"), True, ("_R", "_G", "_B"), "Captured frame 003 without its infrared exposure."),
        ((), True, ("",), "Captured frame 003 without its infrared exposure."),  # white light, one file
        ((), False, ("",), "Captured frame 003. Inverting in NegPy…"),
        (("G", "IR"), True, ("_G",), "Captured the G exposure of frame 003"),
        (("G", "B"), False, ("_G",), "Captured the G exposure of frame 003"),
        (("IR",), True, ("_IR",), "Captured the IR exposure of frame 003"),
    ],
)
def test_the_finished_status_names_the_exposures_on_disk(monkeypatch, capturing, infrared, files, expected):
    w = _sidebar()
    shown = []
    monkeypatch.setattr(w, "_set_status", lambda text, **_k: shown.append(text))
    w._capturing, w._capturing_ir = capturing, infrared
    w._on_finished([f"/roll/Roll001_Frame003{ch}.ARW" for ch in files])
    assert shown[-1] == expected


def test_triplet_preset_scan_request_is_not_single_capture(tmp_path, monkeypatch):
    w = _sidebar()
    _select_stored(w, monkeypatch, _rgb_preset(single_capture=True))
    _select_stored(w, monkeypatch, _rgb_preset())  # a triplet preset after a single-capture one
    assert w.capture_btn.currentIndex() == 0 and w.preset_hint.text() == ""
    assert w.inter_exposure_delay_slider.isEnabled()
    w.output.folder_edit.setText(str(tmp_path))
    w.output.roll_edit.setText("Roll001")
    w._start_capture(retake=False)
    assert not w.controller.start_capture.call_args[0][0].single_capture


@pytest.mark.parametrize(("single", "expected"), [(True, (200, 100, 90, 0)), (False, (25, 12, 11, 0))])
def test_single_capture_preset_frames_under_its_own_scan_light(monkeypatch, single, expected):
    w = _sidebar()
    _select_stored(w, monkeypatch, _rgb_preset(single_capture=single))
    assert w.controller.set_scanlight_color.call_args[0][:4] == expected  # a triplet preset frames dimmed


def test_calibration_request_carries_the_window_capture_mode(monkeypatch):
    w = _sidebar()
    w._camera_verified = True
    w._light_verified = True
    w.calib_window.image._set_crosshair(0.5, 0.5)
    monkeypatch.setattr(w, "_settings_json", lambda: {"shutter": {"options": [{"label": "1/250"}, {"label": "1/60"}]}})
    w.calib_window.capture_btn.setCurrentIndex(1)

    w._on_calibrate_new_preset("Portra 400")

    assert w.controller.start_calibration.call_args[0][0].single_capture
    assert not w.calib_window.capture_btn.isEnabled()  # locked with the other inputs while it meters


def test_single_capture_calibration_bakes_the_mode_into_the_preset(monkeypatch):
    w = _sidebar()
    assert _calibrate(w, monkeypatch, single_capture=True).single_capture
    assert w.capture_btn.currentIndex() == 1
    assert not _calibrate(w, monkeypatch).single_capture


def test_manual_preset_can_be_marked_single_capture(tmp_path, monkeypatch):
    import negpy.desktop.view.sidebar.scanlight as sl

    w = _sidebar()
    w._camera_verified = True
    saved: dict = {}
    monkeypatch.setattr(w._presets, "save", lambda _n, preset: saved.update(preset=preset))
    monkeypatch.setattr(w._presets, "get", lambda _n: None)
    monkeypatch.setattr(w, "_reload_presets", lambda **_k: None)
    monkeypatch.setattr(sl.QInputDialog, "getText", lambda *a, **k: ("Homebrew", True))
    w._on_preset_manual()
    assert w.capture_btn.isEnabled()
    w.capture_btn.setCurrentIndex(1)
    assert w._settings.single_capture
    w._on_preset_save()
    assert saved["preset"].single_capture


def test_a_trichrome_preset_scans_as_blend_through_the_picked_release(tmp_path, monkeypatch):
    w = _sidebar()
    _select_stored(w, monkeypatch, _rgb_preset(iso="100", aperture="f/8"))
    assert w.capture_btn.isEnabled() and not w.capture_btn.is_item_enabled(1)  # Single Exposure has its own calibration
    assert w.bulb_release_rail.isHidden()

    w.capture_btn.setCurrentIndex(2)
    assert w._settings.blend_capture and not w._settings.single_capture
    assert not w.bulb_release_rail.isHidden() and "Bulb" in w.preset_hint.text()
    assert not w.inter_exposure_delay_slider.isEnabled()  # one exposure has no channel gap
    w.bulb_release_btn.setCurrentIndex(w.bulb_release_btn.findData("cable"))
    assert w._settings.bulb_release is BulbRelease.CABLE

    w.output.folder_edit.setText(str(tmp_path))
    w.output.roll_edit.setText("Roll001")
    w._start_capture(retake=False)
    req = w.controller.start_capture.call_args[0][0]
    assert req.blend_capture and not req.single_capture and req.bulb_release is BulbRelease.CABLE
    assert (req.levels, req.shutters[0], req.iso, req.aperture) == ((200, 100, 90), "1/5", "100", "f/8")


def test_each_preset_brings_back_its_own_capture_mode(monkeypatch):
    w = _sidebar()
    _select_stored(w, monkeypatch, _rgb_preset(blend_capture=True))
    assert w.capture_btn.currentIndex() == 2 and w._settings.blend_capture and w.capture_btn.isEnabled()
    _select_stored(w, monkeypatch, _rgb_preset(single_capture=True))
    assert w.capture_btn.currentIndex() == 1 and not w.capture_btn.isEnabled() and not w._settings.blend_capture
    _select_stored(w, monkeypatch, _rgb_preset())
    assert w.capture_btn.currentIndex() == 0 and not w._settings.blend_capture


def test_blend_is_a_capture_mode_beside_trichrome_and_single_exposure():
    w = _sidebar()
    for combo in (w.capture_btn, w.calib_window.capture_btn):
        assert [combo.itemText(i) for i in range(combo.count())] == ["Trichrome", "Single Exposure", "Blend"]


def test_a_blend_calibration_solves_a_triplet_and_saves_a_blend_preset(monkeypatch):
    w = _sidebar()
    w._camera_verified = True
    w._light_verified = True
    w.calib_window.image._set_crosshair(0.5, 0.5)
    monkeypatch.setattr(w, "_settings_json", lambda: {"shutter": {"options": [{"label": "1/250"}, {"label": "1/60"}]}})
    w.calib_window.capture_btn.setCurrentIndex(2)
    btn = w.calib_window.sensor_profile_btn
    assert btn.isEnabled() and btn.isChecked()  # on by default, as for Single Exposure

    w._on_calibrate_new_preset("Portra 400")
    req = w.controller.start_calibration.call_args[0][0]
    assert not req.single_capture and req.measure_sensor

    saves = _profile_saves(monkeypatch)
    preset = _calibrate(w, monkeypatch, sensor_matrix=_UNMIX)
    assert preset.blend_capture and not preset.single_capture
    assert saves == [("Portra 400", _UNMIX)] and preset.sensor_profile == "Portra 400"
    assert w.capture_btn.currentIndex() == 2


def _blend_profiles(w, monkeypatch, *names):
    import negpy.desktop.view.sidebar.scanlight as sl

    monkeypatch.setattr(sl.SensorProfiles, "list_profiles", staticmethod(lambda: ["None", *names]))
    w._reload_blend_sensor_profiles()


def test_blend_asks_for_a_sensor_profile_before_it_can_scan(tmp_path, monkeypatch):
    w = _sidebar()
    _blend_profiles(w, monkeypatch, "Rig A", "Rig B")
    _select_stored(w, monkeypatch, _rgb_preset())
    gate = "pick or make a sensor profile for Blend"
    assert gate not in w._missing_requirements()  # a Trichrome scan needs no profile

    w.capture_btn.setCurrentIndex(2)
    assert gate in w._missing_requirements()
    assert [w.blend_sensor_combo.itemData(i) for i in range(w.blend_sensor_combo.count())] == ["", "Rig A", "Rig B"]

    w.blend_sensor_combo.setCurrentIndex(2)
    w._on_blend_sensor_picked()
    assert gate not in w._missing_requirements() and w._settings.blend_sensor_profile == "Rig B"

    w.output.folder_edit.setText(str(tmp_path))
    w.output.roll_edit.setText("Roll001")
    w._start_capture(retake=False)
    assert w.controller.start_capture.call_args[0][0].sensor_profile == "Rig B"


def test_a_deleted_blend_profile_asks_again(monkeypatch):
    w = _sidebar()
    w._settings = replace(w._settings, blend_sensor_profile="Gone")
    _blend_profiles(w, monkeypatch, "Rig A")
    _select_stored(w, monkeypatch, _rgb_preset(blend_capture=True))
    assert w.blend_sensor_combo.currentIndex() == 0
    assert "pick or make a sensor profile for Blend" in w._missing_requirements()


def test_a_blend_preset_with_its_own_profile_scans_with_it_and_asks_for_nothing(tmp_path, monkeypatch):
    w = _sidebar()
    _blend_profiles(w, monkeypatch, "Portra 400", "Rig A")
    _select_stored(w, monkeypatch, _rgb_preset(blend_capture=True, sensor_profile="Portra 400"))
    assert "pick or make a sensor profile for Blend" not in w._missing_requirements()
    assert not w.bulb_release_rail.isHidden() and w.blend_sensor_row.isHidden()

    w.output.folder_edit.setText(str(tmp_path))
    w.output.roll_edit.setText("Roll001")
    w._start_capture(retake=False)
    assert w.controller.start_capture.call_args[0][0].sensor_profile == "Portra 400"


def test_a_blend_preset_without_a_profile_shows_the_picker():
    w = _sidebar()
    w._settings = replace(w._settings, blend_capture=True)
    w._apply_gating()
    assert not w.blend_sensor_row.isHidden()


def test_sensor_profile_toggle_is_on_by_default_for_blend():
    w = _sidebar()
    w.calib_window.capture_btn.setCurrentIndex(2)
    assert w.calib_window.sensor_profile_btn.isChecked() and w.calib_window.wants_sensor_profile()


def test_a_profile_made_from_the_blend_row_is_selected(monkeypatch):
    w = _sidebar()
    _blend_profiles(w, monkeypatch, "Fresh")
    w._on_blend_sensor_saved("Fresh")
    assert w.blend_sensor_combo.currentData() == "Fresh" and w._settings.blend_sensor_profile == "Fresh"


def test_settings_restore_the_bulb_release_and_fall_back_to_usb():
    assert ScanlightSettings(bulb_release="cable").bulb_release is BulbRelease.CABLE
    assert ScanlightSettings(bulb_release="laser").bulb_release is BulbRelease.USB


_UNMIX = (1.0, -0.1, 0.0, -0.1, 1.0, -0.3, 0.0, -0.3, 1.0)


def _profile_saves(monkeypatch):
    import negpy.desktop.view.sidebar.scanlight as sl

    saves: list = []
    monkeypatch.setattr(sl.SensorProfiles, "save", staticmethod(lambda name, matrix: saves.append((name, tuple(matrix)))))
    return saves


def test_sensor_profile_toggle_follows_the_capture_mode():
    w = _sidebar()
    btn = w.calib_window.sensor_profile_btn
    assert not btn.isChecked() and not btn.isEnabled() and not w.calib_window.wants_sensor_profile()  # Triplet
    w.calib_window.capture_btn.setCurrentIndex(1)
    assert btn.isChecked() and btn.isEnabled() and w.calib_window.wants_sensor_profile()
    w.calib_window.set_inputs_locked(True)
    assert not btn.isEnabled() and btn.isChecked()


def test_sensor_profile_toggle_keeps_the_operators_pick_across_triplet():
    w = _sidebar()
    btn = w.calib_window.sensor_profile_btn
    w.calib_window.capture_btn.setCurrentIndex(1)
    btn.click()  # off
    w.calib_window.capture_btn.setCurrentIndex(0)
    w.calib_window.capture_btn.setCurrentIndex(1)
    assert not btn.isChecked() and not w.calib_window.wants_sensor_profile()


def test_single_capture_calibration_saves_a_sensor_profile_with_the_preset(monkeypatch):
    w = _sidebar()
    saves = _profile_saves(monkeypatch)
    w.calib_window.capture_btn.setCurrentIndex(1)

    preset = _calibrate(w, monkeypatch, single_capture=True, sensor_matrix=_UNMIX)

    assert saves == [("Portra 400", _UNMIX)]
    assert preset.sensor_profile == "Portra 400"
    assert "sensor crosstalk profile" in w.status_strip.message()


def test_sensor_profile_toggle_off_saves_the_preset_alone(monkeypatch):
    w = _sidebar()
    saves = _profile_saves(monkeypatch)
    w.calib_window.capture_btn.setCurrentIndex(1)
    w.calib_window.sensor_profile_btn.click()

    preset = _calibrate(w, monkeypatch, single_capture=True, sensor_matrix=_UNMIX)

    assert saves == [] and preset.sensor_profile == ""


def test_a_run_that_measured_no_unmix_saves_the_preset_and_says_so(monkeypatch):
    w = _sidebar()
    saves = _profile_saves(monkeypatch)
    w.calib_window.capture_btn.setCurrentIndex(1)

    preset = _calibrate(w, monkeypatch, single_capture=True, sensor_matrix=None)

    assert saves == [] and preset.sensor_profile == ""
    assert "no sensor crosstalk profile" in w.status_strip.message()


def test_scan_request_carries_the_single_capture_presets_sensor_profile(tmp_path, monkeypatch):
    w = _sidebar()
    _select_stored(w, monkeypatch, _rgb_preset(single_capture=True, sensor_profile="TestStock"))
    w.output.folder_edit.setText(str(tmp_path))
    w.output.roll_edit.setText("Roll001")
    w._start_capture(retake=False)
    assert w.controller.start_capture.call_args[0][0].sensor_profile == "TestStock"


def test_a_preset_stored_in_an_earlier_session_still_carries_its_sensor_profile(tmp_path):
    from dataclasses import asdict

    stored = {"Portra 400": asdict(_rgb_preset(single_capture=True, sensor_profile="Portra 400"))}
    ctrl = MagicMock()
    ctrl.session.repo.get_global_setting.side_effect = lambda key, default=None: stored if key == "scanlight_presets" else {}
    w = ScanlightSidebar(ctrl)
    w._set_rgb_mode(True)  # the Scanlight answered the poll
    idx = w.preset_combo.findData("Portra 400")
    w.preset_combo.setCurrentIndex(idx)
    w._on_preset_selected(idx)
    w.output.folder_edit.setText(str(tmp_path))
    w.output.roll_edit.setText("Roll001")
    w._start_capture(retake=False)
    assert w.controller.start_capture.call_args[0][0].sensor_profile == "Portra 400"


def test_triplet_scan_request_carries_no_sensor_profile(tmp_path, monkeypatch):
    w = _sidebar()
    _select_stored(w, monkeypatch, _rgb_preset(sensor_profile="TestStock"))
    w.output.folder_edit.setText(str(tmp_path))
    w.output.roll_edit.setText("Roll001")
    w._start_capture(retake=False)
    assert w.controller.start_capture.call_args[0][0].sensor_profile == ""


def _finish_scan(w):
    w.set_scanning(True)
    w.controller.set_scanlight_color.reset_mock()
    w._on_finished(["/roll/Roll_Frame004_R.cr3"])


def test_scan_without_live_view_leaves_the_light_off_by_default():
    w = _sidebar()
    assert not w.keep_light_btn.isChecked()
    _finish_scan(w)
    w.controller.set_scanlight_color.assert_not_called()


def test_keep_light_on_relights_after_a_scan_without_live_view():
    w = _sidebar()
    w.keep_light_btn.setChecked(True)
    _finish_scan(w)
    assert w.controller.set_scanlight_color.called


def test_keep_light_on_relights_after_a_canceled_scan():
    w = _sidebar()
    w.keep_light_btn.setChecked(True)
    w.set_scanning(True)
    w.controller.set_scanlight_color.reset_mock()
    w._on_cancelled()
    assert w.controller.set_scanlight_color.called


def test_keep_light_on_relights_after_a_failed_scan():
    w = _sidebar()
    w.keep_light_btn.setChecked(True)
    w.set_scanning(True)
    w.controller.set_scanlight_color.reset_mock()
    w._on_error("camera disconnected")
    assert w.controller.set_scanlight_color.called


def test_a_failed_light_write_does_not_relight():
    w = _sidebar()
    w.keep_light_btn.setChecked(True)
    w.controller.set_scanlight_color.reset_mock()
    w._on_error("Scanlight: write failed")  # no scan running: the light itself failed
    w.controller.set_scanlight_color.assert_not_called()


def test_keep_light_on_is_saved_and_restored():
    w = _sidebar()
    w.keep_light_btn.setChecked(True)
    key, saved = w.controller.session.repo.save_global_setting.call_args[0]
    assert key == "scanlight_settings" and saved["keep_light_on"] is True

    ctrl = MagicMock()
    ctrl.session.repo.get_global_setting.return_value = saved
    assert ScanlightSidebar(ctrl).keep_light_btn.isChecked()


def test_keep_light_on_shows_only_with_a_scanlight():
    w = _sidebar()
    assert not w.keep_light_btn.isHidden()
    w._set_rgb_mode(False)
    assert w.keep_light_btn.isHidden()
    w._set_rgb_mode(True)
    assert not w.keep_light_btn.isHidden()


@pytest.mark.parametrize(("single", "expected"), [(True, (200, 100, 90, 0)), (False, (25, 12, 11, 0))])
def test_keep_light_on_relights_each_preset_at_its_framing_light(monkeypatch, single, expected):
    w = _sidebar()
    _select_stored(w, monkeypatch, _rgb_preset(single_capture=single))
    w.keep_light_btn.setChecked(True)
    _finish_scan(w)
    assert w.controller.set_scanlight_color.call_args[0][:4] == expected


@pytest.mark.parametrize("hidden", [False, True])
def test_keep_light_on_shortcut_acts_only_while_the_toggle_shows(hidden):
    from negpy.desktop.view.keyboard_shortcuts import ShortcutManager

    manager = ShortcutManager.__new__(ShortcutManager)
    manager.window = MagicMock()
    btn = manager.window.right_panel.scanlight_sidebar.keep_light_btn
    btn.isHidden.return_value = hidden

    manager._build_actions()["scanlight_keep_light_on"]()

    assert btn.toggle.called is not hidden


def test_meter_under_an_rgb_preset_shoots_the_scan_light_and_overrides_the_recipes_shutter(tmp_path, monkeypatch):
    w, _ = _metering_sidebar(tmp_path, monkeypatch, cur=1)
    w._rgb_mode = True
    w._settings = replace(w._settings, white_mode=False, shutter_r="1/5", shutter_g="1/5", shutter_b="1/5")
    monkeypatch.setattr(
        w._presets,
        "get",
        lambda _n: ScanlightPreset(r_level=212, g_level=140, b_level=96, shutter_r="1/5", shutter_g="1/5", shutter_b="1/5"),
    )
    w.preset_combo.addItem("Stock", "Stock")
    idx = w.preset_combo.findData("Stock")
    w.preset_combo.setCurrentIndex(idx)
    w._on_preset_selected(idx)  # the real path: a stored recipe, steppers live

    w._on_meter()

    assert w.controller.set_scanlight_color.call_args.args[:4] == (212, 140, 96, 0)  # the scan light, not the framing mix
    assert w.controller.start_exposure_probe.call_args.args[0].medium == "negative"
    w._on_meter_finished(_reading())
    assert not w._manual_mode and w.preset_combo.currentData() == "Stock"
    assert (w._settings.shutter_r, w._settings.shutter_g, w._settings.shutter_b) == ("1/60", "1/60", "1/60")
    assert w.shutter_stepper.currentText() == "1/60"
    assert w.lv_window.status.text().endswith("the preset scans at 1/60 until you pick it again")
    assert w.controller.set_scanlight_color.call_args.args[:4] == (26, 17, 12, 0)  # the framing light is back


def test_channel_toggles_shape_retake_only(tmp_path):
    w = _sidebar()
    w.output.folder_edit.setText(str(tmp_path))
    w._camera_verified = w._light_verified = True
    w.preset_combo.setCurrentIndex(w.preset_combo.findData("Trichrome, Color Negative"))
    w._on_preset_selected(w.preset_combo.currentIndex())
    (tmp_path / f"{w.output.roll_name()}_Frame002_R.ARW").write_bytes(b"x")  # frame 2 exists
    lit = w.controller.set_scanlight_color.call_count

    w.lv_window.channel_btns["R"].setChecked(False)

    assert w.controller.set_scanlight_color.call_count == lit  # the framing light keeps the preset's mix
    w._start_capture(retake=False)
    req = w.controller.start_capture.call_args.args[0]
    assert (req.channels, req.frame_number, req.is_retake) == (("R", "G", "B"), 3, False)  # Scan shoots the whole triplet
    w.set_scanning(False)
    w._start_capture(retake=True)
    req = w.controller.start_capture.call_args.args[0]
    assert (req.channels, req.frame_number, req.is_retake) == (("G", "B"), 2, True)
    w.set_scanning(False)
    for letter in ("G", "B"):
        w.lv_window.channel_btns[letter].setChecked(False)
    assert w.scan_btn.isEnabled() and not w.retake_btn.isEnabled()  # nothing to shoot again, infrared off
    assert w.retake_btn.toolTip().startswith("Check R, G, B or IR in Live View")
    w.controller.start_capture.reset_mock()
    w._start_capture(retake=True)
    assert not w.controller.start_capture.called


def _rows(w):
    return [w.preset_combo.itemText(i) for i in range(w.preset_combo.count())]


def test_built_ins_live_under_plus_until_picked():
    w = _sidebar(adopt=False)
    assert _rows(w) == ["Click + to add a preset"]
    assert [a.text() for a in w.builtin_menu.actions()] == list(_BUILTIN_PRESETS)
    assert not any(a.isChecked() for a in w.builtin_actions.values())

    w._on_builtin_picked("Trichrome, Color Negative")

    assert _rows(w) == ["Select preset", "Trichrome, Color Negative"] and w._preset_selected()
    assert w.builtin_actions["Trichrome, Color Negative"].isChecked()
    saved = w.controller.session.repo.save_global_setting.call_args_list
    assert any(k == "scanlight_settings" and v["adopted_presets"] == ("Trichrome, Color Negative",) for (k, v), _ in saved)
    w._on_builtin_picked("Trichrome, Color Negative")  # picking it again selects it, once in the list
    assert _rows(w) == ["Select preset", "Trichrome, Color Negative"]

    w._on_preset_delete()

    assert _rows(w) == ["Click + to add a preset"] and not w._preset_selected()
    assert w._settings.adopted_presets == () and not w.builtin_actions["Trichrome, Color Negative"].isChecked()
    assert "Built-in Presets" in w.status_strip.message() and not w.preset_del_btn.isEnabled()


def test_the_preset_list_shows_headers_only_with_both_groups(monkeypatch):
    w = _sidebar(adopt=False)
    monkeypatch.setattr(w._presets, "names", lambda: ["Portra 400"])
    w._reload_presets()
    assert _rows(w) == ["Select preset", "Portra 400"]  # the user's own, no caption over one group

    w._on_builtin_picked("Trichrome, Color Negative")

    assert _rows(w) == ["Select preset", "Built-in", "Trichrome, Color Negative", "Your presets", "Portra 400"]
    assert not w.preset_combo.model().item(1).isEnabled()  # a caption row is not a choice


def test_adopted_presets_persist_and_an_older_settings_dict_loads_clean(monkeypatch):
    ctrl = MagicMock()
    stored = {"adopted_presets": ["Trichrome, Color Negative", "A built-in this build no longer has"], "capture_delay_s": 1.0}
    ctrl.session.repo.get_global_setting.side_effect = lambda k, default=None: stored if k == "scanlight_settings" else default
    w = ScanlightSidebar(ctrl)
    assert w._settings.adopted_presets == ("Trichrome, Color Negative", "A built-in this build no longer has")  # a tuple again
    assert _rows(w) == ["Select preset", "Trichrome, Color Negative"]  # an unknown name is not a row

    ctrl.session.repo.get_global_setting.side_effect = lambda k, default=None: (
        {"white_mode": True, "w_level": 255} if k == "scanlight_settings" else default
    )
    w = ScanlightSidebar(ctrl)  # a user from before the list existed
    assert w._settings.adopted_presets == () and _rows(w) == ["Click + to add a preset"]
    monkeypatch.setattr(w._presets, "names", lambda: ["Portra 400"])
    w._reload_presets()
    assert _rows(w) == ["Select preset", "Portra 400"]  # their own presets are untouched


def test_the_light_gates_the_built_in_submenu_like_the_rows():
    w = _sidebar(adopt=False)
    w._on_poll_status(_rgb_only_poll())
    assert not w.builtin_actions["White Light, Color Negative"].isVisible()
    assert w.builtin_actions["Trichrome, Color Negative"].isVisible()
    assert not w.builtin_actions["Trichrome + IR, Color Negative"].isVisible()  # no infrared LEDs reported
    w._on_poll_status({**_poll(usb_ok=True), "light_has_white": True, "light_has_ir": True})
    assert all(a.isVisible() for a in w.builtin_actions.values())


def test_an_ir_shutter_the_camera_does_not_offer_falls_back_to_the_cameras(tmp_path, monkeypatch):
    w, _ = _metering_sidebar(tmp_path, monkeypatch, cur=1)
    w._light_verified = True
    w.output.folder_edit.setText(str(tmp_path))
    w._settings = replace(w._settings, shutter_ir="1/2")  # a label from another body

    w._start_capture(retake=False)

    assert w.controller.start_capture.call_args.args[0].shutter_ir == ""
    assert "not a step this camera offers" in w.status_strip.message()


def test_built_in_trichrome_exposure_is_live(tmp_path, monkeypatch):
    w, _ = _metering_sidebar(tmp_path, monkeypatch, cur=1)  # the stream JSON holds the body's ladder
    w._light_verified = True
    w.output.folder_edit.setText(str(tmp_path))
    w.preset_combo.setCurrentIndex(w.preset_combo.findData("Trichrome, Color Negative"))
    w._on_preset_selected(w.preset_combo.currentIndex())

    assert w._free_exposure and w.shutter_stepper.isEnabled() and w.shutter_stepper.currentText() == "1/60"
    w.shutter_stepper.setCurrentIndex(0)
    w._on_sidebar_exposure_changed("shutter", w.shutter_stepper)
    assert w._settings.shutter_r == "1/5"
    w._start_capture(retake=False)
    assert w.controller.start_capture.call_args.args[0].shutters == ("1/5", "1/5", "1/5")
    w.preset_combo.setCurrentIndex(0)
    w._on_preset_selected(0)
    assert not w._free_exposure and not w.shutter_stepper.isEnabled()


def test_channel_buttons_follow_the_connected_light():
    w = _sidebar()
    w._on_poll_status({**_poll(usb_ok=True), "light_has_ir": True})
    assert w.lv_window.channel_widget.isVisibleTo(w.lv_window)
    assert w.lv_window.channel_btns["IR"].isVisibleTo(w.lv_window)
    assert w.lv_window.channel_btns["R"].isVisibleTo(w.lv_window)
    w.preset_combo.setCurrentIndex(w.preset_combo.findData("White Light, Slide"))
    w._on_preset_selected(w.preset_combo.currentIndex())
    assert not w.lv_window.channel_btns["R"].isVisibleTo(w.lv_window)  # a white frame has no channels to pick
    w.lv_window.channel_btns["IR"].setChecked(True)
    assert w._settings.infrared and w.ir_toggle.isChecked()  # one Infrared setting, two toggles
    w._on_poll_status({**_poll(usb_ok=True), "light_has_ir": False})
    assert not w.lv_window.channel_btns["IR"].isVisibleTo(w.lv_window)
    w._on_poll_status(_poll(usb_ok=True, light_ok=False))
    assert not w.lv_window.channel_widget.isVisibleTo(w.lv_window)


def test_the_ir_shutter_is_its_own_setting_and_reaches_the_ir_shot(tmp_path, monkeypatch):
    w, _ = _metering_sidebar(tmp_path, monkeypatch, cur=1)  # the body sits at 1/60
    w._on_poll_status({**_poll(usb_ok=True), "light_has_ir": True})
    assert w._ir_exposure_widget.isVisibleTo(w)
    w._refresh_camera_settings()
    assert w.ir_shutter_stepper.currentText() == "1/60"  # nothing saved: the body's shutter shows

    w.ir_shutter_stepper.setCurrentIndex(0)
    w._on_ir_shutter_changed()

    assert w._settings.shutter_ir == "1/5"
    w._refresh_camera_settings()
    assert w.ir_shutter_stepper.currentText() == "1/5"  # a refresh does not snap it back to the body
    w.output.folder_edit.setText(str(tmp_path))
    w._set_infrared(True)
    w._start_capture(retake=False)
    assert w.controller.start_capture.call_args.args[0].shutter_ir == "1/5"
    w._on_poll_status({**_poll(usb_ok=True), "light_has_ir": False})
    assert not w._ir_exposure_widget.isVisibleTo(w)


def test_built_in_trichrome_presets_scan_without_calibration_and_carry_infrared():
    w = _sidebar()
    w._camera_verified = True
    w._on_poll_status({**_poll(usb_ok=True), "light_has_ir": True})
    combo = w.preset_combo
    combo.setCurrentIndex(combo.findData("Trichrome + IR, Color Negative"))
    w._on_preset_selected(combo.currentIndex())

    assert not w._settings.white_mode and w._preset_selected()
    assert (w.r_slider.value(), w.g_slider.value(), w.b_slider.value()) == (255, 255, 255)
    assert w._settings.infrared and w.ir_toggle.isChecked()
    assert w.preset_del_btn.isEnabled() and w.preset_del_btn.toolTip().startswith("Remove the built-in preset")
    assert "preset" not in " ".join(w._missing_requirements())
    assert "infrared exposure" in w.preset_hint.text()
    w.ir_toggle.setChecked(False)
    assert not w._settings.infrared
    combo.setCurrentIndex(combo.findData("White Light + IR, Slide"))
    w._on_preset_selected(combo.currentIndex())
    assert w._settings.white_mode and w._settings.infrared
    w._on_poll_status({**_poll(usb_ok=True), "light_has_ir": False})  # a light without infrared LEDs drops it
    assert combo.currentData() is None


def test_scan_under_an_infrared_preset_asks_for_the_infrared_exposure(tmp_path):
    w = _sidebar()
    w._light_has_ir = True
    w.output.folder_edit.setText(str(tmp_path))
    w._camera_verified = w._light_verified = True
    w.preset_combo.setCurrentIndex(w.preset_combo.findData("Trichrome + IR, Color Negative"))
    w._on_preset_selected(w.preset_combo.currentIndex())

    w._start_capture(retake=False)

    req = w.controller.start_capture.call_args.args[0]
    assert req.infrared and not req.white_mode and not req.single_capture and req.shutters == ("", "", "")


def test_a_hand_set_recipe_scans_without_a_save(tmp_path):
    w = _sidebar()
    w.output.folder_edit.setText(str(tmp_path))
    w._camera_verified = w._light_verified = True
    w._on_preset_manual()

    assert w._manual_mode and w._missing_requirements() == []
    assert "save button" in w.preset_hint.text()


def test_the_card_meter_opens_live_view_and_meters_once_it_streams(tmp_path, monkeypatch):
    w, _ = _metering_sidebar(tmp_path, monkeypatch, cur=1)
    w.lv_btn.blockSignals(True)
    w.lv_btn.setChecked(False)
    w.lv_btn.blockSignals(False)
    w._apply_gating()
    assert w.meter_btn.isEnabled()

    w._on_meter()

    assert w.lv_btn.isChecked() and w._meter_pending and not w.controller.start_exposure_probe.called
    w._refresh_camera_settings()
    assert w.controller.start_exposure_probe.called and not w._meter_pending
    w.lv_btn.setChecked(False)


def test_the_plus_menu_offers_calibration_and_hand_setting():
    w = _sidebar()
    assert w.preset_combo.currentText() == "Select preset"  # the placeholder shows only for a hand-set recipe
    assert [a.text() for a in w.preset_new_btn.menu().actions()] == ["Calibrate on the Film Base…", "Set by Hand", "Built-in Presets"]
    assert w.preset_new_btn.isEnabled() and w.preset_manual_action.isEnabled()  # neither needs a camera
    assert not w.preset_calibrate_action.isEnabled()  # calibration also needs the light


def _rgb_only_poll():
    return _poll(usb_ok=True, usb_model="Canon", light_detail="Scanlight v2/v3 (fw5)") | {"light_has_white": False}


@pytest.mark.parametrize(("has_white", "expected"), [(True, (25, 12, 11, 0)), (False, (115, 100, 90, 0))])
def test_triplet_framing_on_an_rgb_only_scanlight_clears_its_floor(monkeypatch, has_white, expected):
    # The v4 dims 3 stops; an RGB-only body raises each channel to its floor, capped at the preset.
    w = _sidebar()
    w._light_has_white = has_white
    _select_stored(w, monkeypatch, _rgb_preset())
    w.controller.set_scanlight_color.reset_mock()
    w._push_light()
    assert w.controller.set_scanlight_color.call_args[0][:4] == expected


def test_a_sticky_white_mode_is_cleared_on_an_rgb_only_scanlight():
    ctrl = MagicMock()
    ctrl.session.repo.get_global_setting.side_effect = lambda k, default=None: (
        {"white_mode": True, "r_level": 0, "g_level": 0, "b_level": 0, "w_level": 255} if k == "scanlight_settings" else default
    )
    w = ScanlightSidebar(ctrl)
    w._on_poll_status(_rgb_only_poll())
    assert not w._settings.white_mode
    assert (w._settings.r_level, w._settings.g_level, w._settings.b_level, w._settings.w_level) == (255, 255, 255, 0)
    ctrl.set_scanlight_color.reset_mock()
    w.lv_btn.setChecked(True)
    r, g, b, white, _port = ctrl.set_scanlight_color.call_args[0]
    assert white == 0 and min(r, g, b) > 0


def test_white_mode_never_lights_a_missing_white_led():
    w = _sidebar()
    w._light_has_white = False
    w._settings = replace(w._settings, white_mode=True)
    w.controller.set_scanlight_color.reset_mock()
    w._push_light()
    assert w.controller.set_scanlight_color.call_args[0][3] == 0


def _white_rows_hidden(w):
    # The + IR white presets follow the light's infrared LEDs, not its white one.
    view = w.preset_combo.view()
    return [view.isRowHidden(w.preset_combo.findData(name)) for name, b in _BUILTIN_PRESETS.items() if b.white and not b.infrared]


def test_white_presets_show_only_once_a_white_led_is_reported():
    w = _sidebar()
    assert all(_white_rows_hidden(w))  # no poll yet
    w._on_poll_status(_rgb_only_poll())
    assert all(_white_rows_hidden(w))
    w._on_poll_status(_poll(usb_ok=True, usb_model="Canon") | {"light_has_white": True})
    assert not any(_white_rows_hidden(w))
    w._reload_presets()
    assert not any(_white_rows_hidden(w))  # a rebuilt list keeps them


def test_a_sticky_white_mode_survives_until_the_light_reports():
    ctrl = MagicMock()
    ctrl.session.repo.get_global_setting.side_effect = lambda k, default=None: (
        {"white_mode": True, "w_level": 255} if k == "scanlight_settings" else default
    )
    w = ScanlightSidebar(ctrl)
    assert w._settings.white_mode  # a v4's white preset is not dropped before the first poll


def test_rgb_only_framing_leaves_the_scan_at_the_preset_levels(tmp_path, monkeypatch):
    w = _sidebar()
    w._light_verified, w._light_has_white = True, False
    _select_stored(w, monkeypatch, _rgb_preset())
    assert w.controller.set_scanlight_color.call_args[0][:3] == (115, 100, 90)
    w.output.folder_edit.setText(str(tmp_path))
    w.output.roll_edit.setText("Roll001")
    w._start_capture(retake=False)
    assert w.controller.start_capture.call_args[0][0].levels == (200, 100, 90)


def test_a_missed_poll_keeps_the_white_presets_offered():
    w = _sidebar()
    w._on_poll_status(_poll(usb_ok=True, usb_model="Canon") | {"light_has_white": True})
    w._on_poll_status(_poll(usb_ok=True, usb_model="Canon", light_ok=False) | {"light_has_white": True})
    assert not any(_white_rows_hidden(w))


def test_a_decimal_shutter_ladder_shows_fractions_and_keeps_the_camera_label(tmp_path, monkeypatch):
    import json

    import negpy.desktop.view.sidebar.scanlight as sl

    options = [{"raw": i, "label": label} for i, label in enumerate(("0.0167s", "0.0200s", "0.0250s", "0.0333s", "0.4000s"))]
    p = tmp_path / "settings.json"
    p.write_text(json.dumps({"shutter": {"cur": 3, "writable": True, "options": options}}))
    monkeypatch.setattr(sl, "default_settings_path", lambda: str(p))
    w = _sidebar()
    w._camera_verified = True
    w._set_manual_mode(True)

    stepper = w.shutter_stepper
    assert [stepper.itemText(i) for i in range(stepper.count())] == ["1/60", "1/50", "1/40", "1/30", '0.4"']
    assert w.lv_window.shutter_stepper.currentText() == "1/30"
    stepper.setCurrentIndex(stepper.find_label("0.4000s"))
    w._on_sidebar_exposure_changed("shutter", stepper)
    assert w._settings.shutter_r == "0.4000s"  # the scan sends the camera's own label
    assert w._shutter_text("0.0333s") == "1/30"


def test_the_light_toggle_turns_the_framing_light_on_and_shows_the_echo():
    w = _sidebar()
    w.controller.set_scanlight_color.reset_mock()

    w.light_btn.click()

    assert w.controller.set_scanlight_color.call_args[0][:4] != (0, 0, 0, 0)
    assert not w.light_btn.isChecked()  # only the light's echo marks it lit
    w._on_light_set(25, 12, 11, 0)
    assert w.light_btn.isChecked()


def test_the_light_toggle_turns_a_lit_light_off():
    w = _sidebar()
    w._on_light_set(25, 12, 11, 0)
    w.controller.set_scanlight_color.reset_mock()

    w.light_btn.click()

    assert w.controller.set_scanlight_color.call_args[0][:4] == (0, 0, 0, 0)
    w._on_light_set(0, 0, 0, 0)
    assert not w.light_btn.isChecked()


@pytest.mark.parametrize("lit", [False, True])
def test_closing_live_view_puts_the_light_back_as_it_was(lit):
    w = _sidebar()
    w._on_light_set(*((25, 12, 11, 0) if lit else (0, 0, 0, 0)))
    w.lv_btn.setChecked(True)
    w._on_light_set(25, 12, 11, 0)  # Live View lights the framing light
    w.controller.set_scanlight_color.reset_mock()

    w.lv_btn.setChecked(False)

    assert (w.controller.set_scanlight_color.call_args[0][:4] != (0, 0, 0, 0)) is lit


def test_the_light_turned_off_in_live_view_stays_off_after_it():
    w = _sidebar()
    w._on_light_set(25, 12, 11, 0)
    w.lv_btn.setChecked(True)
    w.light_btn.click()  # off, by hand
    w.controller.set_scanlight_color.reset_mock()

    w.lv_btn.setChecked(False)

    assert w.controller.set_scanlight_color.call_args[0][:4] == (0, 0, 0, 0)


@pytest.mark.parametrize(("live_view", "keep_light", "lit"), [(False, False, False), (True, False, True), (False, True, True)])
def test_a_scan_asks_to_end_at_the_framing_light_only_while_it_frames(tmp_path, monkeypatch, live_view, keep_light, lit):
    w = _sidebar()
    _select_stored(w, monkeypatch, _rgb_preset())
    w.output.folder_edit.setText(str(tmp_path))
    w.output.roll_edit.setText("Roll001")
    w.keep_light_btn.setChecked(keep_light)
    w.lv_btn.blockSignals(True)
    w.lv_btn.setChecked(live_view)
    w.lv_btn.blockSignals(False)

    w._start_capture(retake=False)

    end = w.controller.start_capture.call_args[0][0].end_light
    assert any(end) is lit
    if lit:
        assert end == w._framing_light()


def test_a_scan_that_ends_dark_shows_the_light_off():
    w = _sidebar()
    w._on_light_set(25, 12, 11, 0)
    _finish_scan(w)
    assert not w.light_btn.isChecked()


def _unmetered_camera_sidebar(tmp_path, monkeypatch, answers):
    """A camera-only sidebar with no exposure chosen; the confirmation answers from `answers`."""
    w = _sidebar()
    w.output.folder_edit.setText(str(tmp_path))
    w._camera_verified = True
    w._set_rgb_mode(False)
    w._exposure_chosen = False
    asked = []
    monkeypatch.setattr("negpy.desktop.view.sidebar.scanlight.confirm_unmetered_scan", lambda *_a: asked.append(1) or answers.pop(0))
    return w, asked


def test_an_unmetered_scan_asks_first_and_cancel_shoots_nothing(tmp_path, monkeypatch):
    w, asked = _unmetered_camera_sidebar(tmp_path, monkeypatch, [False])

    w._start_capture(retake=False)

    assert asked == [1]
    w.controller.start_capture.assert_not_called()


def test_an_unmetered_scan_asks_once_per_camera_connection(tmp_path, monkeypatch):
    w, asked = _unmetered_camera_sidebar(tmp_path, monkeypatch, [True, True])

    w._start_capture(retake=False)
    w.set_scanning(False)
    w._start_capture(retake=False)
    assert asked == [1] and w.controller.start_capture.call_count == 2

    w._on_poll_status(_poll(usb_ok=False, light_ok=False))
    w._on_poll_status(_poll(usb_ok=True, usb_model="D3300", light_ok=False))
    w.set_scanning(False)
    w._start_capture(retake=False)
    assert asked == [1, 1]


def test_a_preset_shutter_scans_without_asking(tmp_path, monkeypatch):
    w, asked = _unmetered_camera_sidebar(tmp_path, monkeypatch, [])
    w._set_rgb_mode(True)
    w._settings = replace(w._settings, white_mode=False, shutter_r="1/60", shutter_g="1/60", shutter_b="1/60")

    assert not w._scan_uses_camera_exposure()
    w._settings = replace(w._settings, white_mode=True, shutter_w="")
    assert w._scan_uses_camera_exposure()
    assert asked == []


def test_a_clipped_capture_pins_a_retake_advice():
    w = _sidebar()

    w._on_clipped("/scans/Roll01_Frame010.NEF", 0.356)

    assert "Frame 010" in w.status_strip.message() and "36%" in w.status_strip.message()
    assert w._status_pinned


@pytest.mark.parametrize("single", [False, True])
def test_a_calibrated_preset_scans_without_asking(tmp_path, monkeypatch, single):
    w, asked = _unmetered_camera_sidebar(tmp_path, monkeypatch, [])
    w._set_rgb_mode(True)
    w._light_verified = True
    w._apply_preset(ScanlightPreset(r_level=200, g_level=150, b_level=255, shutter_r="1/60", iso="100", single_capture=single))
    monkeypatch.setattr(w, "_preset_selected", lambda: True)

    w._start_capture(retake=False)

    assert asked == []
    req = w.controller.start_capture.call_args[0][0]
    assert req.shutters == ("1/60", "1/60", "1/60")


def _dock_poll(**fields):
    return {**_poll(usb_ok=True, usb_model="ILCE-7M4", light_detail="Lento Dock 35 (fw 1.0.224)"), "light_moves_film": True, **fields}


def _dock_sidebar(transport="off", strip_flat=False):
    w = _sidebar()
    w._on_poll_status(_dock_poll())
    w._exposure_chosen = True  # the poll found a new camera, which asks about metering again
    w.film_choice.setCurrentIndex(w.film_choice.findData(transport))
    w.strip_flat_btn.setChecked(strip_flat)
    return w


def _scan(w, tmp_path, retake=False):
    w.output.folder_edit.setText(str(tmp_path))
    w.output.roll_edit.setText("Roll001")
    w._start_capture(retake=retake)
    return w.controller.start_capture.call_args[0][0]


def test_the_film_controls_show_only_with_a_light_that_moves_film():
    w = _sidebar()
    assert w.dock_body.isHidden()
    w._on_poll_status(_dock_poll())
    assert not w.dock_body.isHidden()
    w._on_poll_status(_poll(usb_ok=True, usb_model="ILCE-7M4"))  # a Scanlight
    assert w.dock_body.isHidden()
    w._on_poll_status(_dock_poll())
    w._set_rgb_mode(False)
    assert w.dock_body.isHidden()


def test_shoot_flat_field_shows_only_for_a_whole_strip():
    w = _dock_sidebar()
    assert w.strip_flat_btn.isHidden()
    w.film_choice.setCurrentIndex(w.film_choice.findData("strip"))
    assert not w.strip_flat_btn.isHidden()
    w.film_choice.setCurrentIndex(w.film_choice.findData("next"))
    assert w.strip_flat_btn.isHidden()


def test_the_film_settings_are_saved_and_restored():
    w = _dock_sidebar("strip", strip_flat=True)
    key, saved = w.controller.session.repo.save_global_setting.call_args[0]
    assert key == "scanlight_settings" and saved["film_transport"] == "strip" and saved["strip_flat"] is True

    ctrl = MagicMock()
    ctrl.session.repo.get_global_setting.return_value = saved
    restored = ScanlightSidebar(ctrl)
    assert restored.film_choice.currentData() == "strip" and restored.strip_flat_btn.isChecked()


@pytest.mark.parametrize(
    ("transport", "strip_flat", "expected"),
    [
        ("off", False, (False, False, False)),
        ("next", False, (True, False, False)),
        ("strip", False, (False, True, False)),
        ("strip", True, (False, True, True)),
        ("next", True, (True, False, False)),  # Shoot Flat Field belongs to a whole strip
    ],
)
def test_a_scan_asks_for_what_the_film_choice_says(tmp_path, transport, strip_flat, expected):
    req = _scan(_dock_sidebar(transport, strip_flat), tmp_path)
    assert (req.advance_film, req.whole_strip, req.strip_flat) == expected


def test_a_retake_never_runs_a_strip(tmp_path):
    req = _scan(_dock_sidebar("strip", strip_flat=True), tmp_path, retake=True)
    assert not req.whole_strip and not req.strip_flat


def test_a_scanlight_ignores_a_saved_film_choice(tmp_path):
    w = _dock_sidebar("strip", strip_flat=True)
    w._on_poll_status(_poll(usb_ok=True, usb_model="ILCE-7M4"))  # the dock was swapped for a Scanlight
    req = _scan(w, tmp_path)
    assert not (req.advance_film or req.whole_strip or req.strip_flat)


def test_scan_stays_stop_until_the_strip_ends(tmp_path):
    w = _dock_sidebar("strip")
    _scan(w, tmp_path)
    assert w._scanning
    w._on_finished(["/roll/Roll001_Frame001.ARW"])
    assert w._scanning  # one frame of the strip, not the strip
    w._on_strip_finished(6, True)
    assert not w._scanning
    assert "6 frames" in w.status_strip.message()


def test_stop_during_a_strip_ends_it(tmp_path):
    w = _dock_sidebar("strip")
    _scan(w, tmp_path)
    w._on_cancelled()
    assert not w._scanning and not w._strip_running


def test_eject_asks_the_controller_and_waits_for_the_scan():
    w = _dock_sidebar()
    w.eject_btn.click()
    w.controller.eject_film.assert_called_once()
    w.set_scanning(True)
    assert not w.eject_btn.isEnabled()


def test_the_docks_scan_button_works_as_scan(monkeypatch):
    w = _dock_sidebar()
    started = []
    monkeypatch.setattr(w, "_start_capture", lambda retake: started.append(retake))
    w.scan_btn.setEnabled(False)  # not ready to scan
    w._on_light_scan_button()
    assert started == []
    w.scan_btn.setEnabled(True)
    w._on_light_scan_button()
    assert started == [False]
    w._scanning = True
    w._on_light_scan_button()
    w.controller.cancel_capture.assert_called_once()


def test_a_user_preset_row_names_its_capture_mode(monkeypatch):
    w = _sidebar(adopt=False)
    presets = {
        "Portra 400": _rgb_preset(),
        "Gold 200": _rgb_preset(single_capture=True),
        "Ektar 100": _rgb_preset(blend_capture=True),
    }
    monkeypatch.setattr(w._presets, "names", lambda: sorted(presets))
    monkeypatch.setattr(w._presets, "get", presets.get)
    w._reload_presets(select="Ektar 100")
    assert _rows(w) == ["Select preset", "Ektar 100 · Blend", "Gold 200 · Single Exposure", "Portra 400 · Trichrome"]
    assert w.preset_combo.currentData() == "Ektar 100"
