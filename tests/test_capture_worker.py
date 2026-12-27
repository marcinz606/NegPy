"""CaptureWorker cancellation behavior at the camera/service boundary."""

import threading
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from negpy.desktop.workers.capture_worker import CalibrationRequest, CaptureRequest, CaptureWorker, SensorResponseRequest
from negpy.services.capture.calibration import Roi


class CancellingCamera:
    def __init__(self, worker: CaptureWorker) -> None:
        self.worker = worker

    def capture(self, out_path: str, shutter=None, iso=None, aperture=None) -> str:
        path = os.path.splitext(out_path)[0] + ".ARW"
        with open(path, "wb") as raw:
            raw.truncate(8 * 1024 * 1024)
        self.worker.cancel()  # Stop pressed while the camera is downloading the RAW.
        return path


class FakeLight:
    def set_color(self, **_channels) -> None:
        pass

    def off(self) -> None:
        pass


class FailingControlCamera:
    def __init__(self) -> None:
        self.closed = False

    def is_open(self) -> bool:
        return not self.closed

    def close(self) -> None:
        self.closed = True

    def set_focus_magnifier(self, _on: bool) -> None:
        raise RuntimeError("USB disconnected")

    def set_focus_magnifier_at(self, _x: int, _y: int) -> None:
        raise RuntimeError("USB disconnected")

    def set_iso(self, _raw: int) -> None:
        raise RuntimeError("USB disconnected")

    def set_shutter(self, _raw: int) -> None:
        pass

    def set_aperture(self, _raw: int) -> None:
        pass


@pytest.mark.parametrize(
    ("slot", "args"),
    [
        ("set_focus_magnifier", (True,)),
        ("set_focus_magnifier_pos", (320, 240)),
        ("set_camera_setting", ("iso", 1)),
    ],
)
def test_camera_control_slot_failure_is_recoverable(slot, args, caplog):
    worker = CaptureWorker()
    camera = FailingControlCamera()
    worker._camera = camera
    errors = []
    worker.error.connect(errors.append)

    getattr(worker, slot)(*args)

    assert camera.closed
    assert errors and "USB disconnected" in errors[-1]
    assert "Reconnect" in errors[-1]
    assert f"{slot} failed" in caplog.text


def test_normal_capture_cancel_before_promotion_preserves_retake(tmp_path, monkeypatch):
    existing = tmp_path / "Roll01_Frame007.ARW"
    existing.write_bytes(b"existing-good-raw")
    worker = CaptureWorker()
    monkeypatch.setattr(worker, "_acquire_camera", lambda: CancellingCamera(worker))
    finished = []
    worker.finished.connect(finished.append)

    worker.run_capture(
        CaptureRequest(
            roll_name="Roll01",
            frame_number=7,
            output_folder=str(tmp_path),
            levels=(200, 180, 255),
            rgb_mode=False,
            is_retake=True,
        )
    )

    assert existing.read_bytes() == b"existing-good-raw"
    assert finished == []


def test_scanlight_white_cancel_before_promotion_preserves_retake(tmp_path, monkeypatch):
    existing = tmp_path / "Slide01_Frame003.ARW"
    existing.write_bytes(b"existing-good-raw")
    worker = CaptureWorker()
    monkeypatch.setattr(worker, "_acquire_camera", lambda: CancellingCamera(worker))
    monkeypatch.setattr(worker, "_ensure_light", lambda _port: FakeLight())
    finished = []
    worker.finished.connect(finished.append)

    worker.run_capture(
        CaptureRequest(
            roll_name="Slide01",
            frame_number=3,
            output_folder=str(tmp_path),
            levels=(200, 180, 255),
            settle_s=0,
            white_mode=True,
            is_retake=True,
        )
    )

    assert existing.read_bytes() == b"existing-good-raw"
    assert finished == []


def test_single_capture_emits_one_file_and_no_triplet(tmp_path, monkeypatch):
    class Camera:
        def capture(self, out_path: str, shutter=None, iso=None, aperture=None) -> str:
            path = os.path.splitext(out_path)[0] + ".ARW"
            with open(path, "wb") as raw:
                raw.truncate(8 * 1024 * 1024)
            return path

    worker = CaptureWorker()
    monkeypatch.setattr(worker, "_acquire_camera", lambda: Camera())
    monkeypatch.setattr(worker, "_ensure_light", lambda _port: FakeLight())
    finished = []
    worker.finished.connect(finished.append)

    worker.run_capture(
        CaptureRequest(
            roll_name="Roll01", frame_number=2, output_folder=str(tmp_path), levels=(200, 180, 255), settle_s=0, single_capture=True
        )
    )

    assert finished == [[str(tmp_path / "Roll01_Frame002.ARW")]]


@pytest.mark.parametrize("outcome", ["success", "error", "cancel"])
def test_calibration_uses_disposable_scratch_without_touching_roll(tmp_path, monkeypatch, outcome):
    import negpy.desktop.workers.capture_worker as capture_worker_module

    user_file = tmp_path / "_negpy_calibration.ARW"
    user_file.write_bytes(b"user-owned-raw")
    worker = CaptureWorker()

    class FakeCalibrationService:
        written_path: Path | None = None

        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def calibrate(self, _roi, scratch_path, **_kwargs):
            written = Path(scratch_path).with_suffix(".ARW")
            written.write_bytes(b"temporary-calibration-raw")
            FakeCalibrationService.written_path = written
            if outcome == "cancel":
                worker.cancel()
                raise RuntimeError("calibration cancelled")
            if outcome == "error":
                raise RuntimeError("decode failed")
            return SimpleNamespace(levels=(1, 2, 3), shutters=("1/15",) * 3)

    monkeypatch.setattr(capture_worker_module, "CalibrationService", FakeCalibrationService)
    monkeypatch.setattr(worker, "_ensure_light", lambda _port: FakeLight())
    monkeypatch.setattr(worker, "_acquire_camera", lambda: object())

    worker.run_calibration(CalibrationRequest(roi=Roi(0, 0, 1, 1), output_folder=str(tmp_path), settle_s=0))

    assert user_file.read_bytes() == b"user-owned-raw"
    assert FakeCalibrationService.written_path is not None
    assert not FakeCalibrationService.written_path.exists()
    assert not FakeCalibrationService.written_path.parent.exists()


def test_meter_probes_once_in_scratch_and_reports_the_reading(tmp_path, monkeypatch):
    import numpy as np

    import negpy.infrastructure.capture.raw_demosaic as demosaic_module
    from negpy.desktop.workers.capture_worker import ExposureProbeRequest
    from negpy.services.capture.calibration import CLIP_CEILING

    worker = CaptureWorker()
    probes: list[tuple[Path, str | None]] = []

    class Camera:
        def capture(self, path, shutter=None, **_kwargs):
            written = Path(path).with_suffix(".ARW")
            written.write_bytes(b"probe")
            probes.append((written, shutter))
            return str(written)

    monkeypatch.setattr(worker, "_acquire_camera", lambda: Camera())
    monkeypatch.setattr(
        demosaic_module, "linear_demosaic", lambda _path, half_size=False: np.full((60, 90, 3), 0.6 * CLIP_CEILING, np.float32)
    )
    readings = []
    worker.exposure_probe_finished.connect(readings.append)

    worker.run_exposure_probe(ExposureProbeRequest(shutter="1/30", session=7))

    assert len(probes) == 1 and not probes[0][0].exists()
    assert probes[0][1] == "1/30"  # shot at the label the reading is computed against
    session, reading = readings[0]
    assert session == 7  # echoed, so a stopped stream's report can be told apart
    assert reading.shutter == "1/30"
    assert reading.measured == pytest.approx(0.6 * CLIP_CEILING, rel=0.01)


def test_a_white_light_probe_meters_after_the_cameras_white_balance(tmp_path, monkeypatch):
    import numpy as np

    import negpy.infrastructure.capture.raw_demosaic as demosaic_module
    from negpy.desktop.workers.capture_worker import ExposureProbeRequest
    from negpy.services.capture.calibration import CLIP_CEILING

    worker = CaptureWorker()

    class Camera:
        def capture(self, path, shutter=None, **_kwargs):
            written = Path(path).with_suffix(".ARW")
            written.write_bytes(b"probe")
            return str(written)

    monkeypatch.setattr(worker, "_acquire_camera", lambda: Camera())
    monkeypatch.setattr(
        demosaic_module, "linear_demosaic", lambda _path, half_size=False: np.full((60, 90, 3), 0.3 * CLIP_CEILING, np.float32)
    )
    monkeypatch.setattr(demosaic_module, "as_shot_wb", lambda _path: [2.0, 1.0, 1.5])
    readings = []
    worker.exposure_probe_finished.connect(readings.append)

    worker.run_exposure_probe(ExposureProbeRequest(shutter="1/30", wb_decode=True))
    worker.run_exposure_probe(ExposureProbeRequest(shutter="1/30"))

    assert readings[0][1].measured == pytest.approx(0.6 * CLIP_CEILING, rel=0.01)  # red, after its 2x gain
    assert readings[1][1].measured == pytest.approx(0.3 * CLIP_CEILING, rel=0.01)  # a narrowband frame decodes linear


def test_a_probe_that_cannot_be_metered_reports_without_dropping_the_session(tmp_path, monkeypatch):
    import numpy as np

    import negpy.infrastructure.capture.raw_demosaic as demosaic_module
    from negpy.desktop.workers.capture_worker import ExposureProbeRequest

    worker = CaptureWorker()

    class Camera:
        def is_open(self):
            return True

        def close(self):
            pass

        def capture(self, path, shutter=None, **_kwargs):
            written = Path(path).with_suffix(".ARW")
            written.write_bytes(b"probe")
            return str(written)

    worker._camera = Camera()
    monkeypatch.setattr(worker, "_acquire_camera", lambda: worker._camera)
    monkeypatch.setattr(demosaic_module, "linear_demosaic", lambda _path, half_size=False: np.zeros((60, 90, 3), np.float32))
    failures, errors = [], []
    worker.exposure_probe_failed.connect(failures.append)
    worker.error.connect(errors.append)

    worker.run_exposure_probe(ExposureProbeRequest(shutter="Bulb"))

    assert len(failures) == 1 and errors == []
    assert worker._camera is not None  # the session stands; only the math failed


class ClaimedCamera:
    """A body on the bus whose USB claim another program holds (gphoto -53)."""

    def __init__(self) -> None:
        self.open_calls = 0

    def is_open(self) -> bool:
        return False

    def open(self) -> None:
        self.open_calls += 1
        from negpy.infrastructure.capture.gphoto import CameraClaimedError

        raise CameraClaimedError(
            "could not open the camera: [-53] Could not claim the USB device. Close Preview, Photos and Image Capture, then retry."
        )

    def close(self) -> None:
        pass


def test_poll_reports_a_camera_claimed_by_another_app(monkeypatch):
    # macOS hands the body to Preview/Photos/Image Capture the moment one of them opens.
    # Enumeration still succeeds, so the camera dot showed a healthy "connected" while every
    # open failed with -53 — the poll must surface the claim so the UI can say what to do.
    import negpy.desktop.workers.capture_worker as capture_worker_module

    worker = CaptureWorker()
    worker._camera = ClaimedCamera()
    monkeypatch.setattr(capture_worker_module, "list_cameras", lambda: [{"model": "USB PTP Class Camera"}])
    monkeypatch.setattr(worker, "_ensure_light", lambda _port: (_ for _ in ()).throw(RuntimeError("no light")))
    seen: list[dict] = []
    worker.poll_status.connect(seen.append)

    with pytest.raises(Exception):
        worker._acquire_camera()  # as any live-view/scan/calibration attempt would
    # The failed open flips the dot IMMEDIATELY (rig find: waiting for the next 3 s timer
    # tick reads as "I pressed Scan and nothing happened" while the dot stays green).
    assert seen and seen[-1]["usb_ok"] is True
    assert seen[-1]["usb_claimed_elsewhere"] is True

    # A claimed body routinely flaps OFF gphoto's enumeration while the other app holds it
    # (macOS daemons answer the bus in our stead). That is part of the claimed state, not an
    # unplug — the verdict must survive it, or the dot snaps back to green within one tick
    # (the exact regression seen on the rig).
    monkeypatch.setattr(capture_worker_module, "list_cameras", lambda: [])
    worker.poll_connection("")
    assert seen[-1]["usb_ok"] is True
    assert seen[-1]["usb_claimed_elsewhere"] is True

    # Without the claim verdict, an empty bus means what it says: no camera.
    worker._claimed_elsewhere = False
    worker.poll_connection("")
    assert seen[-1]["usb_ok"] is False


def test_poll_self_heals_once_the_other_app_releases_the_camera(monkeypatch):
    # Only an open attempt can clear the verdict, but Scan/Calibrate are gated while it
    # stands — the user cannot trigger one (rig find: dot stayed red after closing Preview).
    # In the claimed state we hold no session, so the poll probes the open itself: the dot
    # turns green by itself, and the probe session is released again immediately.
    import negpy.desktop.workers.capture_worker as capture_worker_module

    class ReleasedCamera:
        model = "ILCE-7CM2"

        def __init__(self) -> None:
            self.opened = False
            self.closed = False

        def is_open(self) -> bool:
            return self.opened and not self.closed

        def open(self) -> None:
            self.opened = True

        def close(self) -> None:
            self.closed = True

    worker = CaptureWorker()
    worker._claimed_elsewhere = True  # Preview held it during the last attempt
    cam = ReleasedCamera()
    worker._camera = cam
    monkeypatch.setattr(capture_worker_module, "list_cameras", lambda: [{"model": "USB PTP Class Camera"}])
    monkeypatch.setattr(worker, "_ensure_light", lambda _port: (_ for _ in ()).throw(RuntimeError("no light")))
    seen: list[dict] = []
    worker.poll_status.connect(seen.append)
    worker.poll_connection("")
    assert seen[-1]["usb_claimed_elsewhere"] is False  # healed without any user action
    assert seen[-1]["usb_model"] == "ILCE-7CM2"  # the probe read the real name off the body
    # The reclaimed session is kept. Handing it back gives the OS camera daemon an opening it
    # holds for minutes, and the next thing the user does is exactly what needs the camera.
    assert cam.opened and not cam.closed
    assert worker._holds_camera()


def test_a_setting_write_takes_the_session_when_live_view_has_released_it(monkeypatch):
    # A closed Live View window releases the session; a card stepper write opens it again.
    class Body:
        def __init__(self) -> None:
            self.writes: list[tuple] = []
            self._open = False

        def is_open(self) -> bool:
            return self._open

        def open(self) -> None:
            self._open = True

        def set_shutter(self, raw, label=None) -> None:
            self.writes.append(("shutter", raw, label))

        def set_iso(self, raw, label=None) -> None:
            self.writes.append(("iso", raw, label))

        set_aperture = set_iso

    worker = CaptureWorker()
    body = Body()
    monkeypatch.setattr(worker, "_acquire_camera", lambda: (body.open(), body)[1])
    applied: list[str] = []
    worker.camera_setting_applied.connect(applied.append)

    worker.set_camera_setting("shutter", 29, "1/20")

    assert body.writes == [("shutter", 29, "1/20")]
    assert applied == ["shutter"]  # the panel's Scan gate counts this report


def test_a_setting_write_with_no_camera_reports_and_still_releases_the_scan_gate(monkeypatch):
    worker = CaptureWorker()
    monkeypatch.setattr(worker, "_acquire_camera", lambda: (_ for _ in ()).throw(RuntimeError("unplugged")))
    errors: list[str] = []
    applied: list[str] = []
    worker.error.connect(errors.append)
    worker.camera_setting_applied.connect(applied.append)

    worker.set_camera_setting("shutter", 29, "1/20")

    assert applied == ["shutter"]
    assert errors and "Reconnect" in errors[0]


def test_a_setting_write_stays_quiet_while_another_app_holds_the_body(monkeypatch):
    worker = CaptureWorker()
    worker._claimed_elsewhere = True
    monkeypatch.setattr(worker, "_acquire_camera", lambda: (_ for _ in ()).throw(AssertionError("must not probe")))
    errors: list[str] = []
    applied: list[str] = []
    worker.error.connect(errors.append)
    worker.camera_setting_applied.connect(applied.append)

    worker.set_camera_setting("shutter", 29, "1/20")

    assert errors == [] and applied == ["shutter"]


def test_poll_identifies_the_body_on_first_sight(monkeypatch):
    # libgphoto2's database labels post-database bodies "USB PTP Class Camera" (the a7C II is
    # not in it, #431); the real name lives on the device. The first poll after a body appears
    # probes it once (open → read → close), so the dot shows "ILCE-7CM2" from the start instead
    # of the database placeholder — and a foreign claim is detected before the user's first
    # attempt, not only after it.
    import negpy.desktop.workers.capture_worker as capture_worker_module

    class IdentifiableCamera:
        model = "ILCE-7CM2"

        def __init__(self) -> None:
            self.open_calls = 0
            self._open = False

        def is_open(self) -> bool:
            return self._open

        def open(self) -> None:
            self.open_calls += 1
            self._open = True

        def close(self) -> None:
            self._open = False

    worker = CaptureWorker()
    cam = IdentifiableCamera()
    worker._camera = cam
    monkeypatch.setattr(capture_worker_module, "list_cameras", lambda: [{"model": "USB PTP Class Camera"}])
    monkeypatch.setattr(worker, "_ensure_light", lambda _port: (_ for _ in ()).throw(RuntimeError("no light")))
    seen: list[dict] = []
    worker.poll_status.connect(seen.append)
    worker.poll_connection("")
    assert seen[-1]["usb_model"] == "ILCE-7CM2"  # real name, not the database placeholder
    assert worker._holds_camera()  # the probe keeps the claim it won
    worker.poll_connection("")
    assert cam.open_calls == 1  # identified once, not per tick


def test_poll_publishes_the_held_bodys_settings_while_idle(monkeypatch):
    # Only the preview thread publishes the settings file, so a preset picked before Live View
    # opened showed every exposure stepper empty. The poll publishes from the session it holds.
    import negpy.desktop.workers.capture_worker as capture_worker_module

    class HeldCamera:
        model = "ILCE-7RM5"

        def __init__(self) -> None:
            self.published = 0

        def is_open(self) -> bool:
            return True

        def publish_settings(self) -> None:
            self.published += 1

    worker = CaptureWorker()
    worker._camera = HeldCamera()
    worker._identify_attempted = True
    monkeypatch.setattr(capture_worker_module, "list_cameras", lambda: [{"model": "USB PTP Class Camera"}])
    monkeypatch.setattr(worker, "_ensure_light", lambda _port: (_ for _ in ()).throw(RuntimeError("no light")))
    worker.poll_connection("")
    worker.poll_connection("")
    assert worker._camera.published == 2  # every idle tick, so a dial turn shows within one


def test_poll_identify_is_one_shot_for_a_body_that_will_not_open(monkeypatch):
    # A body that fails to open for a non-claim reason must not be hammered with an open
    # attempt every 3 s tick — one try per bus appearance, then the placeholder name stands.
    import negpy.desktop.workers.capture_worker as capture_worker_module

    class BrokenCamera:
        def __init__(self) -> None:
            self.open_calls = 0

        def is_open(self) -> bool:
            return False

        def open(self) -> None:
            self.open_calls += 1
            from negpy.infrastructure.capture.gphoto import GphotoError

            raise GphotoError("could not open the camera: [-1] Unspecified error")

        def close(self) -> None:
            pass

    worker = CaptureWorker()
    cam = BrokenCamera()
    worker._camera = cam
    monkeypatch.setattr(capture_worker_module, "list_cameras", lambda: [{"model": "USB PTP Class Camera"}])
    monkeypatch.setattr(worker, "_ensure_light", lambda _port: (_ for _ in ()).throw(RuntimeError("no light")))
    seen: list[dict] = []
    worker.poll_status.connect(seen.append)
    worker.poll_connection("")
    worker.poll_connection("")
    assert cam.open_calls == 1  # tried once, then left alone
    assert seen[-1]["usb_ok"] is True and seen[-1]["usb_claimed_elsewhere"] is False
    # A re-plug re-arms the identify: the next body may be a different one. (The empty-bus
    # poll drops the camera object, so the fake must be re-injected for the re-appearance.)
    monkeypatch.setattr(capture_worker_module, "list_cameras", lambda: [])
    worker.poll_connection("")
    assert worker._identify_attempted is False  # re-armed by the disappearance
    worker._camera = cam
    monkeypatch.setattr(capture_worker_module, "list_cameras", lambda: [{"model": "USB PTP Class Camera"}])
    worker.poll_connection("")
    assert cam.open_calls == 2


def test_a_non_claim_open_failure_resets_the_claimed_verdict():
    # An unplugged body fails to open with a plain GphotoError. That must clear the claim
    # verdict, or the "in use — close Preview…" advice sticks to a camera that is simply gone.
    class OpenFailsOtherwise:
        def is_open(self) -> bool:
            return False

        def open(self) -> None:
            from negpy.infrastructure.capture.gphoto import GphotoError

            raise GphotoError("could not open the camera: [-105] Unknown model")

        def close(self) -> None:
            pass

    worker = CaptureWorker()
    worker._claimed_elsewhere = True  # left over from the Preview episode
    worker._camera = OpenFailsOtherwise()
    with pytest.raises(Exception):
        worker._acquire_camera()
    assert worker._claimed_elsewhere is False


def test_successful_open_clears_the_claimed_state(monkeypatch):
    class OpensFine:
        model = "ILCE-7CM2"

        def is_open(self) -> bool:
            return False

        def open(self) -> None:
            pass

        def close(self) -> None:
            pass

    worker = CaptureWorker()
    worker._claimed_elsewhere = True  # left over from a failed attempt
    worker._camera = OpensFine()
    worker._acquire_camera()
    assert worker._claimed_elsewhere is False


def _sensor_run(worker, req=None):
    measured, failed = [], []
    worker.sensor_response_measured.connect(measured.append)
    worker.sensor_response_failed.connect(failed.append)
    worker.measure_sensor_response(req or SensorResponseRequest(settle_s=0))
    return measured, failed


def test_sensor_response_measures_on_the_simulated_rig_and_releases_the_camera(monkeypatch):
    monkeypatch.setenv("NEGPY_SIMULATE_HARDWARE", "1")
    worker = CaptureWorker()
    try:
        measured, failed = _sensor_run(worker)
        assert not failed and measured[0].shape == (3, 3)
        assert all(measured[0][i, i] == measured[0][:, i].max() for i in range(3))
        assert not worker._holds_camera()
    finally:
        worker.shutdown()


def test_sensor_response_keeps_a_session_it_did_not_open_and_restores_the_light(monkeypatch):
    monkeypatch.setenv("NEGPY_SIMULATE_HARDWARE", "1")
    from negpy.infrastructure.simulated.scanlight import current_color

    worker = CaptureWorker()
    try:
        worker._acquire_camera()
        worker.set_light(10, 20, 30, 0, "")
        measured, _failed = _sensor_run(worker)
        assert measured and worker._holds_camera()
        assert tuple(current_color()[:3]) == (10, 20, 30)
    finally:
        worker.shutdown()


@pytest.mark.parametrize("run", ["calibration", "sensor", "sensor_at_quit"])
def test_stop_during_channel_delay_ends_a_measurement_before_its_next_shot(tmp_path, monkeypatch, run):
    monkeypatch.setenv("NEGPY_SIMULATE_HARDWARE", "1")
    worker = CaptureWorker()
    outcome = {"cancelled": 0, "bad": [], "shots": 0}
    worker.cancelled.connect(lambda: outcome.update(cancelled=outcome["cancelled"] + 1))
    for signal in (worker.error, worker.sensor_response_failed, worker.sensor_response_measured, worker.calibration_finished):
        signal.connect(outcome["bad"].append)

    class PressedStop(threading.Event):
        def wait(self, timeout=None):
            (worker._cancel if run == "sensor_at_quit" else self).set()
            return self.is_set()

    stop = PressedStop()
    try:
        camera = worker._acquire_camera()
        capture = camera.capture

        def _shoot(*args, **kwargs):
            outcome["shots"] += 1
            return capture(*args, **kwargs)

        monkeypatch.setattr(camera, "capture", _shoot)
        if run != "calibration":
            worker.measure_sensor_response(SensorResponseRequest(settle_s=0, inter_exposure_delay_s=1.5, cancel=stop))
        else:
            worker._cancel = stop
            worker.run_calibration(
                CalibrationRequest(roi=Roi(0.4, 0.4, 0.2, 0.2), output_folder=str(tmp_path), settle_s=0, inter_exposure_delay_s=1.5)
            )
        assert outcome == {"cancelled": int(run == "calibration"), "bad": [], "shots": 1}
    finally:
        worker.shutdown()


def test_an_abandoned_sensor_response_never_touches_the_hardware(monkeypatch):
    worker = CaptureWorker()
    monkeypatch.setattr(worker, "_ensure_light", lambda _port: pytest.fail("light used"))
    req = SensorResponseRequest()
    req.cancel.set()
    assert _sensor_run(worker, req) == ([], [])


@pytest.mark.parametrize("broken, drops", [("_ensure_light", False), ("read_settings", True)])
def test_a_failed_sensor_response_drops_a_held_session_only_for_a_camera_fault(monkeypatch, broken, drops):
    monkeypatch.setenv("NEGPY_SIMULATE_HARDWARE", "1")
    worker = CaptureWorker()
    dropped = []
    worker.live_view_failed.connect(dropped.append)

    def _fail(*_args):
        raise RuntimeError("it broke")

    try:
        camera = worker._acquire_camera()
        monkeypatch.setattr(camera if broken == "read_settings" else worker, broken, _fail)
        measured, failed = _sensor_run(worker)
        assert not measured and failed == ["it broke"]
        assert bool(dropped) == drops and worker._holds_camera() != drops
    finally:
        worker.shutdown()


def test_presence_poll_reports_the_simulated_rig_without_opening_the_camera(monkeypatch):
    monkeypatch.setenv("NEGPY_SIMULATE_HARDWARE", "1")
    worker = CaptureWorker()
    seen = []
    worker.presence_polled.connect(lambda camera, light: seen.append((camera, light)))
    try:
        worker.poll_presence("")
        assert seen == [(True, True)] and not worker._holds_camera()
        worker._claimed_elsewhere = True
        worker.poll_presence("")
        assert seen[-1] == (False, True)
    finally:
        worker.shutdown()


def test_presence_poll_reports_a_missing_scanlight(monkeypatch):
    import negpy.desktop.workers.capture_worker as capture_worker_module

    worker = CaptureWorker()
    seen = []
    worker.presence_polled.connect(lambda camera, light: seen.append((camera, light)))
    monkeypatch.setattr(capture_worker_module, "list_cameras", lambda: [])
    monkeypatch.setattr(worker, "_ensure_light", lambda _port: (_ for _ in ()).throw(RuntimeError("No serial ports found.")))
    worker.poll_presence("")
    assert seen == [(False, False)]


def test_a_probe_that_cannot_be_decoded_keeps_the_session(tmp_path, monkeypatch):
    import negpy.infrastructure.capture.raw_demosaic as demosaic_module
    from negpy.desktop.workers.capture_worker import ExposureProbeRequest

    worker = CaptureWorker()

    class Camera:
        def is_open(self):
            return True

        def close(self):
            raise AssertionError("the session must stay open")

        def capture(self, path, shutter=None, **_kwargs):
            written = Path(path).with_suffix(".ARW")
            written.write_bytes(b"probe")
            return str(written)

    def reject(_path, half_size=False):
        raise ValueError("unsupported file format")

    worker._camera = Camera()
    monkeypatch.setattr(worker, "_acquire_camera", lambda: worker._camera)
    monkeypatch.setattr(demosaic_module, "linear_demosaic", reject)
    failures, errors = [], []
    worker.exposure_probe_failed.connect(failures.append)
    worker.error.connect(errors.append)

    worker.run_exposure_probe(ExposureProbeRequest(shutter="1/30"))

    assert failures == [(0, "unsupported file format", False)] and errors == []
    assert worker._camera is not None


def test_a_probe_whose_capture_fails_reports_the_lost_camera_with_its_session(tmp_path, monkeypatch):
    from negpy.desktop.workers.capture_worker import ExposureProbeRequest

    worker = CaptureWorker()

    class Camera:
        def is_open(self):
            return True

        def close(self):
            pass

        def capture(self, path, shutter=None, **_kwargs):
            raise RuntimeError("could not set shutter")

    worker._camera = Camera()
    monkeypatch.setattr(worker, "_acquire_camera", lambda: worker._camera)
    failures, errors = [], []
    worker.exposure_probe_failed.connect(failures.append)
    worker.error.connect(errors.append)

    worker.run_exposure_probe(ExposureProbeRequest(shutter="1/30", session=3))

    assert failures == [(3, "could not set shutter", True)] and errors == []


class _TripletCamera:
    """Writes every exposure it is asked for; the `_IR` stem fails when `ir_fails` is set."""

    def __init__(self, ir_fails: bool = False, cur: int = 7):
        self.ir_fails = ir_fails
        self.cur = cur
        self.shots: list[tuple[str, object]] = []
        self.restored: list[int] = []

    def read_settings(self):
        return {"shutter": {"cur": self.cur, "options": [{"label": "1/60", "raw": 7}]}}

    def set_shutter(self, raw):
        self.restored.append(raw)

    def capture(self, out_path, shutter=None, iso=None, aperture=None):
        path = os.path.splitext(out_path)[0] + ".ARW"
        self.shots.append((os.path.basename(path), shutter))
        if self.ir_fails and path.endswith("_IR.ARW"):
            raise RuntimeError("the body refused the infrared shutter")
        with open(path, "wb") as f:
            f.write(b"\0" * (9 * 1024 * 1024))
        return path

    def close(self):
        pass


def _run(worker, **fields):
    finished, errors, cancelled = [], [], []
    worker.finished.connect(finished.append)
    worker.error.connect(errors.append)
    worker.cancelled.connect(lambda: cancelled.append(True))
    worker.run_capture(CaptureRequest(**fields))
    return finished, errors, cancelled


def test_a_failed_infrared_exposure_keeps_the_finished_frame(tmp_path, monkeypatch):
    # The visible exposures are promoted before the infrared one runs, so an infrared failure
    # must not fail the frame: that path deletes every file of the frame as a partial capture.
    camera = _TripletCamera(ir_fails=True)
    worker = CaptureWorker()
    monkeypatch.setattr(worker, "_acquire_camera", lambda: camera)
    monkeypatch.setattr(worker, "_ensure_light", lambda _port: FakeLight())
    statuses = []
    worker.status.connect(statuses.append)

    finished, errors, _ = _run(
        worker, roll_name="Roll", frame_number=5, output_folder=str(tmp_path), levels=(255, 255, 255), infrared=True, shutter_ir="4"
    )

    assert [os.path.basename(p) for p in finished[0]] == ["Roll_Frame005_R.ARW", "Roll_Frame005_G.ARW", "Roll_Frame005_B.ARW"]
    assert sorted(os.listdir(tmp_path)) == ["Roll_Frame005_B.ARW", "Roll_Frame005_G.ARW", "Roll_Frame005_R.ARW"]
    assert errors == [] and any("Infrared exposure failed" in s for s in statuses)
    assert camera.restored == [7]  # the body is back on its own shutter even so


def test_a_subset_scan_shoots_each_selected_channel_at_its_own_level_and_shutter(tmp_path, monkeypatch):
    camera = _TripletCamera()
    light = FakeLight()
    worker = CaptureWorker()
    monkeypatch.setattr(worker, "_acquire_camera", lambda: camera)
    monkeypatch.setattr(worker, "_ensure_light", lambda _port: light)

    finished, errors, _ = _run(
        worker,
        roll_name="Roll",
        frame_number=2,
        output_folder=str(tmp_path),
        levels=(200, 150, 100),
        shutters=("1/5", "1/10", "1/20"),
        channels=("G", "B"),
    )

    assert [os.path.basename(p) for p in finished[0]] == ["Roll_Frame002_G.ARW", "Roll_Frame002_B.ARW"]
    assert camera.shots == [("Roll_Frame002_G.ARW", "1/10"), ("Roll_Frame002_B.ARW", "1/20")]
    assert errors == []


class _RecordingStop:
    """A Stop event that logs each timed wait; Stop is pressed during a wait when `press` is set."""

    def __init__(self, log: list, press: bool = False):
        self.log, self.press, self.stopped = log, press, False

    def wait(self, seconds):
        self.log.append(seconds)
        self.stopped = self.stopped or self.press
        return self.stopped

    def is_set(self):
        return self.stopped


def _run_logged(tmp_path, monkeypatch, press=False, log=None, **fields):
    """The frame's settings reads, shots and Channel Delay waits, in order."""
    log = [] if log is None else log

    class Camera(_TripletCamera):
        def read_settings(self):
            log.append("read")
            return super().read_settings()

        def capture(self, out_path, shutter=None, iso=None, aperture=None):
            path = super().capture(out_path, shutter, iso, aperture)
            log.append(os.path.basename(path).removeprefix("Roll_Frame001").removesuffix(".ARW"))
            return path

    worker = CaptureWorker()
    worker._cancel = _RecordingStop(log, press)
    monkeypatch.setattr(worker, "_acquire_camera", Camera)
    monkeypatch.setattr(worker, "_ensure_light", lambda _port: FakeLight())
    monkeypatch.setattr(worker, "_report_clipping", lambda _path: None)
    monkeypatch.setattr("negpy.services.capture.service.time.sleep", lambda _s: None)
    fields = {"shutters": ("1/60",) * 3, "shutter_ir": "1/60", "inter_exposure_delay_s": 1.5} | fields
    result = _run(worker, roll_name="Roll", frame_number=1, output_folder=str(tmp_path), levels=(255, 255, 255), **fields)
    return log, result


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        # The service itself waits between the exposures of a full triplet.
        ({"infrared": True}, ["_R", "_G", "_B", 1.5, "read", "_IR"]),
        ({"infrared": True, "white_mode": True}, ["", 1.5, "read", "_IR"]),
        ({"infrared": True, "single_capture": True}, ["", 1.5, "read", "_IR"]),
        ({"infrared": True, "channels": ("G", "B"), "is_retake": True}, ["_G", 1.5, "_B", 1.5, "read", "_IR"]),
        ({"channels": ("R", "B"), "is_retake": True}, ["_R", 1.5, "_B"]),
        ({"infrared": True, "channels": (), "is_retake": True}, ["read", "_IR"]),
        ({"infrared": True, "inter_exposure_delay_s": 0.0}, ["_R", "_G", "_B", "read", "_IR"]),
    ],
)
def test_channel_delay_separates_every_exposure_of_a_frame(tmp_path, monkeypatch, fields, expected):
    log, (finished, errors, _) = _run_logged(tmp_path, monkeypatch, **fields)

    assert log == expected
    assert len(finished) == 1 and errors == []


@pytest.mark.parametrize(
    ("fields", "shot"),
    [
        ({"infrared": True}, ["_R", "_G", "_B"]),
        ({"infrared": True, "channels": ("G",), "is_retake": True}, ["_G"]),
        ({"channels": ("G", "B"), "is_retake": True}, ["_G"]),
        ({"infrared": True, "channels": ("G", "B"), "is_retake": True}, ["_G"]),
    ],
)
def test_stop_during_channel_delay_reports_the_exposures_already_shot(tmp_path, monkeypatch, caplog, fields, shot):
    # Those files are in place by then, over the previous ones on a Retake, so the frame must re-import.
    log, (finished, errors, cancelled) = _run_logged(tmp_path, monkeypatch, press=True, **fields)

    assert log == [*shot, 1.5]  # nothing is shot after Stop
    assert [os.path.basename(p) for p in finished[0]] == [f"Roll_Frame001{ch}.ARW" for ch in shot]
    assert errors == [] and cancelled == []
    assert not [r for r in caplog.records if r.levelname == "ERROR"]  # a Stop is no failure


@pytest.mark.parametrize("press", [False, True])
def test_channel_delay_comes_before_the_shutter_is_put_back(tmp_path, monkeypatch, press):
    # `press` stops the capture during that wait: the body still gets its own shutter back.
    log, restored = [], []
    monkeypatch.setattr(_TripletCamera, "set_shutter", lambda _self, raw: (log.append("restore"), restored.append(raw)))
    seen, (finished, errors, _) = _run_logged(
        tmp_path, monkeypatch, log=log, press=press, infrared=True, channels=(), is_retake=True, shutter_ir="4"
    )

    assert seen == ["read", "_IR", 1.5, "restore"] and restored == [7]
    assert len(finished) == 1 and errors == []


def test_no_restore_when_infrared_shoots_at_the_bodys_own_shutter(tmp_path, monkeypatch):
    log, _ = _run_logged(tmp_path, monkeypatch, infrared=True, channels=(), is_retake=True, shutter_ir="1/60")

    assert log == ["read", "_IR"]


def test_a_failed_retake_of_infrared_alone_is_an_error(tmp_path, monkeypatch):
    camera = _TripletCamera(ir_fails=True)
    worker = CaptureWorker()
    monkeypatch.setattr(worker, "_acquire_camera", lambda: camera)
    monkeypatch.setattr(worker, "_ensure_light", lambda _port: FakeLight())

    finished, errors, _ = _run(
        worker,
        roll_name="Roll",
        frame_number=1,
        output_folder=str(tmp_path),
        levels=(255, 255, 255),
        channels=(),
        infrared=True,
        is_retake=True,
    )

    assert finished == [] and len(errors) == 1


def test_an_infrared_exposure_leaves_the_body_alone_when_its_shutter_is_unknown(tmp_path, monkeypatch):
    camera = _TripletCamera(cur=-1)  # the body reports no current shutter
    worker = CaptureWorker()
    monkeypatch.setattr(worker, "_acquire_camera", lambda: camera)
    monkeypatch.setattr(worker, "_ensure_light", lambda _port: FakeLight())

    finished, _, _ = _run(
        worker, roll_name="Roll", frame_number=1, output_folder=str(tmp_path), levels=(255, 255, 255), infrared=True, shutter_ir="4"
    )

    assert len(finished[0]) == 4 and camera.restored == []


def test_an_infrared_preset_ends_the_frame_with_an_ir_exposure(tmp_path, monkeypatch):
    class WritingCamera:
        def __init__(self):
            self.shutters = []
            self.restored = []

        def read_settings(self):
            return {"shutter": {"cur": 7, "options": [{"label": "1/60", "raw": 7}]}}

        def set_shutter(self, raw):
            self.restored.append(raw)

        def capture(self, out_path, shutter=None, iso=None, aperture=None):
            path = os.path.splitext(out_path)[0] + ".ARW"
            self.shutters.append(shutter)
            with open(path, "wb") as f:
                f.write(b"\0" * (9 * 1024 * 1024))
            return path

        def close(self):
            pass

    camera = WritingCamera()
    worker = CaptureWorker()
    monkeypatch.setattr(worker, "_acquire_camera", lambda: camera)
    monkeypatch.setattr(worker, "_ensure_light", lambda _port: FakeLight())
    finished = []
    worker.finished.connect(finished.append)

    worker.run_capture(
        CaptureRequest(
            roll_name="Slide01",
            frame_number=3,
            output_folder=str(tmp_path),
            levels=(0, 0, 0),
            white_mode=True,
            w_level=255,
            infrared=True,
            shutter_ir="4",
        )
    )

    assert [os.path.basename(p) for p in finished[0]] == ["Slide01_Frame003.ARW", "Slide01_Frame003_IR.ARW"]
    assert camera.shutters == [None, "4"] and camera.restored == [7]  # the body is back on its own shutter


class RecordingLight:
    def __init__(self) -> None:
        self.colors: list[tuple] = []

    def set_color(self, r=0, g=0, b=0, w=0, ir=0, save=False) -> None:
        self.colors.append((r, g, b, w, ir))

    def off(self) -> None:
        self.colors.append((0, 0, 0, 0, 0))


class RawCamera:
    def capture(self, out_path: str, shutter=None, iso=None, aperture=None) -> str:
        path = os.path.splitext(out_path)[0] + ".ARW"
        with open(path, "wb") as raw:
            raw.truncate(8 * 1024 * 1024)
        return path


@pytest.mark.parametrize("infrared", [False, True])
def test_only_the_frames_last_exposure_leaves_the_end_light_lit(tmp_path, monkeypatch, infrared):
    worker = CaptureWorker()
    light = RecordingLight()
    monkeypatch.setattr(worker, "_acquire_camera", lambda: RawCamera())
    monkeypatch.setattr(worker, "_ensure_light", lambda _port: light)

    worker.run_capture(
        CaptureRequest(
            roll_name="Roll01",
            frame_number=1,
            output_folder=str(tmp_path),
            levels=(200, 180, 255),
            settle_s=0,
            infrared=infrared,
            end_light=(25, 12, 11, 0),
        )
    )

    assert light.colors[-1] == (25, 12, 11, 0, 0)
    assert light.colors.count((25, 12, 11, 0, 0)) == 1
    # The visible exposures hand to the infrared one through off; with no infrared, nothing turns it off.
    assert ((0, 0, 0, 0, 0) in light.colors) is infrared


@pytest.mark.parametrize(("share", "emitted"), [(0.36, [0.36]), (None, [])])
def test_a_single_file_capture_reports_clipping_after_it_finishes(tmp_path, monkeypatch, share, emitted):
    class Camera:
        def capture(self, out_path: str, shutter=None, iso=None, aperture=None) -> str:
            path = os.path.splitext(out_path)[0] + ".ARW"
            with open(path, "wb") as raw:
                raw.truncate(8 * 1024 * 1024)
            return path

    worker = CaptureWorker()
    monkeypatch.setattr(worker, "_acquire_camera", lambda: Camera())
    monkeypatch.setattr("negpy.infrastructure.capture.raw_demosaic.linear_demosaic", lambda _p, half_size=False: None)
    monkeypatch.setattr("negpy.services.capture.meter.picture_clipping", lambda _img: share)
    events = []
    worker.finished.connect(lambda paths: events.append("finished"))
    worker.clipped.connect(lambda _path, s: events.append(s))

    worker.run_capture(
        CaptureRequest(roll_name="Roll01", frame_number=1, output_folder=str(tmp_path), levels=(0, 0, 0), settle_s=0, rgb_mode=False)
    )

    assert events == ["finished", *emitted]


def test_a_failed_clipping_check_keeps_the_frame(tmp_path, monkeypatch):
    def broken(_path, half_size=False):
        raise ValueError("not a raw")

    monkeypatch.setattr("negpy.infrastructure.capture.raw_demosaic.linear_demosaic", broken)
    worker = CaptureWorker()
    errors, clipped = [], []
    worker.error.connect(errors.append)
    worker.clipped.connect(lambda *a: clipped.append(a))

    worker._report_clipping(str(tmp_path / "Roll01_Frame001.ARW"))

    assert errors == [] and clipped == []


class _RawCamera:
    def capture(self, out_path: str, shutter=None, iso=None, aperture=None) -> str:
        path = os.path.splitext(out_path)[0] + ".ARW"
        with open(path, "wb") as raw:
            raw.truncate(8 * 1024 * 1024)
        return path


class FakeDock(FakeLight):
    """A light with a film transport, as the Lento Dock driver has: `advance_frame` gives the
    frame index, None at the end of the strip, or raises."""

    def __init__(self, events: list, result=0) -> None:
        self.events, self.result = events, result

    def advance_frame(self):
        self.events.append("advance")
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def _scan_one_frame(tmp_path, monkeypatch, light, **request):
    worker = CaptureWorker()
    monkeypatch.setattr(worker, "_acquire_camera", lambda: _RawCamera())
    monkeypatch.setattr(worker, "_ensure_light", lambda _port: light)
    monkeypatch.setattr(worker, "_report_clipping", lambda _path: None)
    seen = {"status": [], "error": []}
    worker.finished.connect(lambda _paths: light.events.append("finished"))
    worker.status.connect(seen["status"].append)
    worker.error.connect(seen["error"].append)
    worker.run_capture(
        CaptureRequest(
            roll_name="Roll01",
            frame_number=1,
            output_folder=str(tmp_path),
            levels=(200, 180, 255),
            settle_s=0,
            single_capture=True,
            **request,
        )
    )
    return seen


def test_advance_film_moves_the_film_after_the_frame_is_reported(tmp_path, monkeypatch):
    events: list = []
    seen = _scan_one_frame(tmp_path, monkeypatch, FakeDock(events), advance_film=True)
    assert events == ["finished", "advance"]
    assert seen["status"][-1] == "The next frame is in place."
    assert seen["error"] == []


def test_advance_film_reports_the_end_of_the_strip(tmp_path, monkeypatch):
    events: list = []
    seen = _scan_one_frame(tmp_path, monkeypatch, FakeDock(events, result=None), advance_film=True)
    assert events == ["finished", "advance"]
    assert seen["status"][-1] == "End of the strip. Insert the next strip."


@pytest.mark.parametrize("request_fields", [{"advance_film": False}, {"advance_film": True, "is_retake": True}])
def test_the_film_stays_without_advance_film_and_on_retake(tmp_path, monkeypatch, request_fields):
    events: list = []
    _scan_one_frame(tmp_path, monkeypatch, FakeDock(events), **request_fields)
    assert events == ["finished"]


def test_a_failed_advance_keeps_the_frame_and_says_what_to_do(tmp_path, monkeypatch):
    events: list = []
    seen = _scan_one_frame(tmp_path, monkeypatch, FakeDock(events, result=TimeoutError("no FRAMEAT")), advance_film=True)
    assert events == ["finished", "advance"]
    assert seen["error"] == []  # the frame is on disk: an error would read as a failed capture
    assert seen["status"][-1] == "The film did not move: no FRAMEAT. Move it with the dock's buttons."
    assert (tmp_path / "Roll01_Frame001.ARW").exists()


def test_a_light_without_a_film_transport_ignores_advance_film(tmp_path, monkeypatch):
    class Light(FakeLight):
        events: list = []

    light = Light()
    seen = _scan_one_frame(tmp_path, monkeypatch, light, advance_film=True)
    assert light.events == ["finished"]
    assert seen["error"] == []


def test_the_poll_reports_a_light_that_moves_film(monkeypatch):
    import negpy.desktop.workers.capture_worker as capture_worker_module

    class Dock(FakeDock):
        def describe(self):
            return "Lento Dock 35 (fw 1.0.224)", False, False

    worker = CaptureWorker()
    monkeypatch.setattr(capture_worker_module, "list_cameras", lambda: [])
    monkeypatch.setattr(worker, "_ensure_light", lambda _port: Dock([]))
    polled = []
    worker.poll_status.connect(polled.append)
    worker.poll_connection("")
    assert polled[-1]["light_ok"] and polled[-1]["light_moves_film"]
    assert polled[-1]["light_detail"] == "Lento Dock 35 (fw 1.0.224)"


class StripDock(FakeLight):
    """A dock with `frames` frames on the strip; records each film movement in `events`."""

    def __init__(self, frames: int) -> None:
        self.frames, self.at, self.events = frames, 0, []

    def advance_frame(self):
        self.events.append("advance")
        if self.at >= self.frames - 1:
            return None
        self.at += 1
        return self.at - 1

    def eject(self) -> None:
        self.events.append("eject")


def _run_strip(tmp_path, monkeypatch, dock, peaks=(), camera=None, **request):
    import negpy.desktop.workers.capture_worker as capture_worker_module

    worker = CaptureWorker()
    monkeypatch.setattr(worker, "_acquire_camera", lambda: camera or _RawCamera())
    monkeypatch.setattr(worker, "_ensure_light", lambda _port: dock)
    monkeypatch.setattr(worker, "_report_clipping", lambda _path: None)
    monkeypatch.setattr(capture_worker_module.APP_CONFIG, "flatfield_dir", str(tmp_path / "flatfield"), raising=False)
    levels = iter(peaks)
    shots = []
    monkeypatch.setattr(capture_worker_module, "_flat_peak", lambda path: shots.append(path) or next(levels))
    seen = {"finished": [], "flat": [], "strip": [], "error": [], "cancelled": 0}
    worker.finished.connect(lambda paths: (seen["finished"].append(paths), dock.events.append("frame")))
    worker.flat_captured.connect(seen["flat"].append)
    worker.strip_finished.connect(lambda n, end: seen["strip"].append((n, end)))
    worker.error.connect(seen["error"].append)
    worker.cancelled.connect(lambda: seen.__setitem__("cancelled", seen["cancelled"] + 1))
    fields = dict(
        roll_name="Roll01",
        frame_number=1,
        output_folder=str(tmp_path),
        levels=(200, 110, 40),
        settle_s=0,
        single_capture=True,
        whole_strip=True,
        shutters=("1/2", "1/2", "1/2"),
        shutter_ladder=("1/250", "1/125", "1/60", "1/30", "1/15", "1/8", "1/4", "1/2", "1"),
    )
    fields.update(request)
    worker.run_capture(CaptureRequest(**fields))
    return seen, shots


def test_a_whole_strip_scans_every_frame_then_ejects(tmp_path, monkeypatch):
    dock = StripDock(frames=4)
    seen, _ = _run_strip(tmp_path, monkeypatch, dock)
    assert dock.events == ["frame", "advance"] * 4 + ["eject"]
    assert [p[0].rsplit("_", 1)[-1] for p in seen["finished"]] == [f"Frame00{n}.ARW" for n in (1, 2, 3, 4)]
    assert seen["strip"] == [(4, True)] and seen["error"] == []


def test_stop_ends_the_strip_between_frames(tmp_path, monkeypatch):
    dock = StripDock(frames=6)
    worker_box = {}

    def stop_after_two(*_):
        if dock.events.count("frame") == 2:
            worker_box["w"].cancel()

    import negpy.desktop.workers.capture_worker as capture_worker_module

    original = capture_worker_module.CaptureWorker._advance_film

    def advance_then_maybe_stop(self, port, eject=True):
        worker_box["w"] = self
        moved = original(self, port, eject)
        stop_after_two()
        return moved

    monkeypatch.setattr(capture_worker_module.CaptureWorker, "_advance_film", advance_then_maybe_stop)
    seen, _ = _run_strip(tmp_path, monkeypatch, dock)
    assert dock.events.count("frame") == 2
    assert seen["cancelled"] == 1 and seen["strip"] == []


def test_shoot_flat_field_shoots_the_empty_dock_after_the_eject(tmp_path, monkeypatch):
    dock = StripDock(frames=2)
    seen, shots = _run_strip(tmp_path, monkeypatch, dock, peaks=(0.7,), strip_flat=True)
    assert dock.events == ["frame", "advance", "frame", "advance", "eject"]
    assert len(shots) == 1 and seen["flat"] == shots
    assert os.path.dirname(shots[0]) == str(tmp_path / "flatfield" / "references")  # never in the roll
    assert "_FlatField_" in os.path.basename(shots[0])
    assert seen["strip"] == [(2, True)]


def test_a_clipped_flat_is_shot_again_at_a_faster_shutter(tmp_path, monkeypatch):
    camera_shutters = []

    class Camera(_RawCamera):
        def capture(self, out_path, shutter=None, iso=None, aperture=None):
            camera_shutters.append(shutter)
            return super().capture(out_path)

    dock = StripDock(frames=1)
    seen, shots = _run_strip(tmp_path, monkeypatch, dock, peaks=(1.0, 0.8), camera=Camera(), strip_flat=True)
    assert len(shots) == 2
    assert camera_shutters[-2:] == ["1/15", "1/60"]  # after the frame: three stops under 1/2, then two more
    assert seen["flat"] == [shots[-1]]


def test_a_flat_that_clips_at_every_shutter_keeps_the_strip(tmp_path, monkeypatch):
    dock = StripDock(frames=3)
    seen, _ = _run_strip(tmp_path, monkeypatch, dock, peaks=(1.0,) * 4, strip_flat=True)
    assert len(seen["finished"]) == 3 and seen["strip"] == [(3, True)]
    assert seen["flat"] == [] and seen["error"] == []


def test_a_strip_that_stops_early_shoots_no_flat(tmp_path, monkeypatch):
    class StuckDock(StripDock):
        def advance_frame(self):
            raise TimeoutError("no reply")

    dock = StuckDock(frames=3)
    seen, shots = _run_strip(tmp_path, monkeypatch, dock, peaks=(0.7,), strip_flat=True)
    assert seen["strip"] == [(1, False)] and shots == [] and "eject" not in dock.events


def test_the_eject_button_reports_the_film_out(monkeypatch):
    dock = StripDock(frames=3)
    worker = CaptureWorker()
    monkeypatch.setattr(worker, "_ensure_light", lambda _port: dock)
    status = []
    worker.status.connect(status.append)
    worker.eject_film("")
    assert dock.events == ["eject"] and status[-1] == "The film is out. Insert the next strip."


def test_the_lights_scan_button_reaches_the_worker_signal(monkeypatch):
    import negpy.desktop.workers.capture_worker as capture_worker_module

    dock = StripDock(frames=1)
    dock.on_scan_button = None
    monkeypatch.setattr(capture_worker_module, "open_light", lambda _port: dock)
    worker = CaptureWorker()
    pressed = []
    worker.scan_button_pressed.connect(lambda: pressed.append(1))
    worker._ensure_light("")
    dock.on_scan_button()
    assert pressed == [1]


class _BulbCamera:
    """A body at `current` in its own ladder that takes Bulb exposures."""

    def __init__(self, current="1/2"):
        self.ladder = ["1/4", "1/2", "1", "Bulb"]
        self.current = current
        self.bulbs = []
        self.kept = []
        self.released = 0
        self.closed_calls = 0
        self.dock = None
        self.moved_before_file = []

    def release_bulb(self):
        self.released += 1

    def is_open(self):
        return True

    def close(self):
        pass

    def read_settings(self):
        return {"shutter": {"cur": self.ladder.index(self.current), "options": [{"label": s, "raw": i} for i, s in enumerate(self.ladder)]}}

    def capture_bulb(self, out_path, expose, *, usb_release=True, iso=None, aperture=None, keep_bulb=False, on_closed=None):
        expose()
        self.bulbs.append(usb_release)
        self.kept.append(keep_bulb)
        if on_closed is not None:
            on_closed()
            self.closed_calls += 1
            if self.dock is not None:  # the camera is still busy: the film moves meanwhile
                deadline = time.monotonic() + 2.0
                while self.dock.events.count("advance") < self.closed_calls and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.moved_before_file.append(self.dock.events.count("advance") == self.closed_calls)
        path = os.path.splitext(out_path)[0] + ".ARW"
        with open(path, "wb") as f:
            f.write(b"\0" * (9 * 1024 * 1024))
        return path


def _blend_worker(monkeypatch, camera, waits):
    import negpy.desktop.workers.capture_worker as cw

    worker = CaptureWorker()
    monkeypatch.setattr(worker, "_acquire_camera", lambda: camera)
    monkeypatch.setattr(worker, "_ensure_light", lambda _port: FakeLight())
    monkeypatch.setattr(worker, "_report_clipping", lambda _path: None)
    real = cw.CaptureService
    monkeypatch.setattr(cw, "CaptureService", lambda light, cam: real(light, cam, sleep=waits.append))
    return worker


@pytest.mark.parametrize(("shutters", "seconds"), [(("1/4", "1/4", "1/4"), 0.25), (("", "", ""), 0.5)])
def test_blend_lights_each_channel_for_the_preset_shutter_or_the_bodys(tmp_path, monkeypatch, shutters, seconds):
    camera, waits = _BulbCamera(), []
    worker = _blend_worker(monkeypatch, camera, waits)
    channels = []
    worker.channel.connect(channels.append)

    finished, errors, _ = _run(
        worker, roll_name="Roll", frame_number=3, output_folder=str(tmp_path), levels=(255, 255, 255), shutters=shutters, blend_capture=True
    )

    assert errors == [] and finished == [[str(tmp_path / "Roll_Frame003.ARW")]]
    assert waits[1:4] == pytest.approx([seconds] * 3) and channels == ["R", "G", "B"]
    assert camera.bulbs == [True]


def test_blend_on_a_body_left_at_bulb_asks_for_a_shutter_time(tmp_path, monkeypatch):
    camera = _BulbCamera(current="Bulb")
    worker = _blend_worker(monkeypatch, camera, [])

    finished, errors, _ = _run(
        worker, roll_name="Roll", frame_number=1, output_folder=str(tmp_path), levels=(255, 255, 255), blend_capture=True
    )

    assert finished == [] and camera.bulbs == []
    assert errors and "shutter time" in errors[0]


def test_a_whole_strip_in_blend_shoots_one_bulb_exposure_per_frame_then_ejects(tmp_path, monkeypatch):
    import negpy.desktop.workers.capture_worker as cw

    real = cw.CaptureService
    monkeypatch.setattr(cw, "CaptureService", lambda light, cam: real(light, cam, sleep=lambda _s: None))
    dock, camera = StripDock(frames=3), _BulbCamera()

    seen, _ = _run_strip(tmp_path, monkeypatch, dock, camera=camera, single_capture=False, blend_capture=True)

    # The advance overlaps the camera's processing, so it may land before or after the frame's report.
    assert sorted(dock.events[:-1]) == ["advance"] * 3 + ["frame"] * 3 and dock.events[-1] == "eject"
    assert camera.bulbs == [True] * 3
    assert seen["strip"] == [(3, True)] and seen["error"] == []


def test_advance_film_after_a_blend_scan_moves_the_film(tmp_path, monkeypatch):
    camera, waits = _BulbCamera(), []
    worker = _blend_worker(monkeypatch, camera, waits)
    dock = StripDock(frames=3)
    monkeypatch.setattr(worker, "_ensure_light", lambda _port: dock)

    assert worker.run_capture(
        CaptureRequest(
            roll_name="Roll", frame_number=1, output_folder=str(tmp_path), levels=(255, 255, 255), blend_capture=True, advance_film=True
        )
    )
    assert dock.events == ["advance"]


def test_a_blend_strip_holds_bulb_between_frames_and_restores_it_before_the_flat(tmp_path, monkeypatch):
    import negpy.desktop.workers.capture_worker as cw

    camera, order = _BulbCamera(), []
    worker = _blend_worker(monkeypatch, camera, [])
    worker._camera = camera  # the held session the strip releases
    dock = StripDock(frames=2)
    monkeypatch.setattr(worker, "_ensure_light", lambda _port: dock)
    monkeypatch.setattr(camera, "release_bulb", lambda: order.append("release"))
    monkeypatch.setattr(worker, "_capture_flat", lambda _req: order.append("flat") or str(tmp_path / "flat.ARW"))
    monkeypatch.setattr(cw.APP_CONFIG, "flatfield_dir", str(tmp_path / "ff"), raising=False)

    worker.run_capture(
        CaptureRequest(
            roll_name="Roll",
            frame_number=1,
            output_folder=str(tmp_path),
            levels=(255, 255, 255),
            shutters=("1/2",) * 3,
            blend_capture=True,
            whole_strip=True,
            strip_flat=True,
        )
    )

    assert camera.kept == [True, True]  # every strip frame leaves Bulb set for the next
    assert order == ["release", "flat"]  # the flat meters from the restored shutter step


def test_a_single_blend_scan_puts_the_shutter_back(tmp_path, monkeypatch):
    camera = _BulbCamera()
    worker = _blend_worker(monkeypatch, camera, [])
    worker.run_capture(
        CaptureRequest(roll_name="Roll", frame_number=1, output_folder=str(tmp_path), levels=(255, 255, 255), blend_capture=True)
    )
    assert camera.kept == [False]


def test_a_blend_strip_moves_the_film_while_the_camera_finishes_the_shot(tmp_path, monkeypatch):
    import negpy.desktop.workers.capture_worker as cw

    real = cw.CaptureService
    monkeypatch.setattr(cw, "CaptureService", lambda light, cam: real(light, cam, sleep=lambda _s: None))
    dock, camera = StripDock(frames=3), _BulbCamera()
    camera.dock = dock

    seen, _ = _run_strip(tmp_path, monkeypatch, dock, camera=camera, single_capture=False, blend_capture=True)

    assert camera.moved_before_file == [True, True, True]  # each advance ran before the camera handed over the file
    assert dock.events.count("advance") == 3  # one move per frame: the loop does not move the film again
    assert seen["strip"] == [(3, True)]


def test_a_blend_frame_that_fails_after_the_film_moved_says_how_to_retake_it(tmp_path, monkeypatch):
    import negpy.desktop.workers.capture_worker as cw

    real = cw.CaptureService
    monkeypatch.setattr(cw, "CaptureService", lambda light, cam: real(light, cam, sleep=lambda _s: None))

    class _FailsAfterClose(_BulbCamera):
        def capture_bulb(self, out_path, expose, **kw):
            expose()
            kw["on_closed"]()
            raise RuntimeError("the camera sent no RAW file")

    dock = StripDock(frames=3)
    worker = CaptureWorker()
    monkeypatch.setattr(worker, "_acquire_camera", lambda: _FailsAfterClose())
    monkeypatch.setattr(worker, "_ensure_light", lambda _port: dock)
    monkeypatch.setattr(worker, "_report_clipping", lambda _path: None)
    statuses, errors = [], []
    worker.status.connect(statuses.append)
    worker.error.connect(errors.append)

    worker.run_capture(
        CaptureRequest(
            roll_name="Roll",
            frame_number=4,
            output_folder=str(tmp_path),
            levels=(255, 255, 255),
            shutters=("1/2",) * 3,
            blend_capture=True,
            whole_strip=True,
        )
    )

    assert errors and dock.events.count("advance") == 1
    assert any("Frame 4 failed after the film moved on" in s for s in statuses)


def test_a_new_light_connection_takes_host_control(monkeypatch):
    class DockLight:
        controlled = 0

        def take_control(self):
            self.controlled += 1

        def is_connected(self):
            return True

    light = DockLight()
    monkeypatch.setattr("negpy.desktop.workers.capture_worker.open_light", lambda _port: light)
    worker = CaptureWorker()
    assert worker._ensure_light("/dev/cu.usbserial-10") is light
    assert worker._ensure_light("/dev/cu.usbserial-10") is light
    assert light.controlled == 1


class EntranceDock(StripDock):
    """A strip that waits at the entrance until the worker feeds it."""

    def __init__(self, frames: int) -> None:
        super().__init__(frames)
        self.waiting = True

    def strip_waiting(self) -> bool:
        return self.waiting

    def insert_strip(self) -> None:
        self.events.append("insert")
        self.waiting = False


def test_a_whole_strip_feeds_a_waiting_strip_first(tmp_path, monkeypatch):
    dock = EntranceDock(frames=2)
    seen, _ = _run_strip(tmp_path, monkeypatch, dock)
    assert dock.events == ["insert", "frame", "advance", "frame", "advance", "eject"]
    assert seen["strip"] == [(2, True)]


def test_a_failed_feed_stops_before_the_first_frame(tmp_path, monkeypatch):
    class StuckEntrance(EntranceDock):
        def insert_strip(self) -> None:
            raise RuntimeError("the dock reported 'INSERT ERR no_border'")

    dock = StuckEntrance(frames=2)
    seen, _ = _run_strip(tmp_path, monkeypatch, dock)
    assert seen["error"] and seen["finished"] == [] and seen["strip"] == []


@pytest.mark.parametrize(
    ("fields", "goes"),
    [
        ({"is_retake": True}, True),
        ({"is_retake": True, "white_mode": True}, True),
        ({"is_retake": True, "infrared": True}, False),  # replaced in place
        ({"is_retake": True, "channels": ("G",)}, False),  # the rest of the picture stays
        ({}, False),
    ],
)
def test_a_retake_without_infrared_sets_the_old_infrared_file_aside(tmp_path, monkeypatch, fields, goes):
    old = tmp_path / "Roll_Frame001_IR.ARW"
    old.write_bytes(b"old")
    trashed: list = []
    monkeypatch.setattr("negpy.desktop.workers.capture_worker.move_to_trash", lambda p: trashed.append(p) or "")
    _run_logged(tmp_path, monkeypatch, **fields)

    assert trashed == ([str(old)] if goes else [])
