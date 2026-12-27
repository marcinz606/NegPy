"""GphotoCamera unit tests — a fake libgphoto2, so CI needs no camera.

The fake reproduces the three behaviours that shaped the driver: a choice widget with no
choices whose value must never be read, asynchronous property writes, and a capture that
fails unless the event queue was drained.
"""

import json
import logging
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from negpy.infrastructure.capture.base import Camera
from negpy.infrastructure.capture.gphoto import (
    CameraClaimedError,
    GphotoCamera,
    GphotoError,
    LiveViewUnsupported,
    _pin_locale,
    _safe_value,
    list_cameras,
)

# ---- fake libgphoto2 --------------------------------------------------------


class _Err(Exception):
    def __init__(self, message, code=None):
        super().__init__(message)
        self.code = code


class _Widget:
    def __init__(self, fake, name, value, choices, readonly=False, kind="radio"):
        self._fake, self._name = fake, name
        self.value, self.choices, self.readonly, self.kind = value, choices, readonly, kind

    def get_type(self):
        return {"radio": FakeGP.GP_WIDGET_RADIO, "text": FakeGP.GP_WIDGET_TEXT}[self.kind]

    def get_readonly(self):
        return self.readonly

    def count_choices(self):
        return len(self.choices)

    def get_choice(self, i):
        return self.choices[i]

    def get_value(self):
        if self.kind == "radio" and not self.choices:
            raise AssertionError("reading a choiceless widget segfaults the real library")
        return self.value

    def set_value(self, v):
        self._pending = v

    @property
    def pending(self):
        return getattr(self, "_pending", self.value)


class _File:
    def __init__(self, data):
        self._data = data

    def get_data_and_size(self):
        return self._data


class _Path:
    folder = "/"

    def __init__(self, name="capt0001.ARW"):
        self.name = name


class _Camera:
    def __init__(self, fake):
        self._fake = fake

    def _check(self):
        if self._fake.gone:
            raise _Err("[-7] I/O problem")

    def init(self):
        if self._fake.init_codes:
            code = self._fake.init_codes.pop(0)
            self._fake.init_attempts += 1
            raise _Err(f"[{code}] open refused", code)
        if self._fake.init_error:
            raise _Err(self._fake.init_error)
        self._fake.init_attempts += 1
        self._fake.opened = True

    def exit(self):
        self._fake.opened = False

    def set_port_info(self, port):
        self._fake.aimed_at.append(port)

    def get_summary(self):
        return "Model: FAKE-1\nSerial: x"

    def get_abilities(self):
        if self._fake.abilities_error:
            raise _Err("[-1] cannot read abilities")
        return _Abilities(self._fake.driver_model, self._fake.operations)

    def get_single_config(self, name):
        self._check()
        if self._fake.readback_error and self._fake.writes and self._fake.writes[-1][0] == name:
            raise _Err("[-7] I/O problem during readback")
        if name not in self._fake.props:
            raise _Err(f"no property {name}", -2)
        return self._fake.props[name]

    def set_single_config(self, name, widget):
        if self._fake.reject_writes:
            raise _Err("[-2] bad parameters")
        self._fake.writes.append((name, widget.pending))
        self._fake.settle(name, widget.pending)

    def capture(self, _kind):
        if self._fake.undrained:
            raise _Err("[-1] unspecified error")
        if "d01b" in self._fake.props and self._fake.props["d01b"].value != "1":
            raise _Err("[-1] Unspecified error")  # the X-T5 takes no still while magnified
        if self._fake.object_capacity is not None and self._fake.stored_objects >= self._fake.object_capacity:
            # Fujifilm behaviour (issue #658): the tether buffer holds every un-deleted shot
            # and the body refuses the next trigger outright once it is full.
            raise _Err("[-1] unspecified error")
        self._fake.undrained = True
        self._fake.captures += 1
        self._fake.stored_objects += 1
        return _Path(self._fake.raw_name)

    def file_get(self, _folder, _name, _kind):
        return _File(b"RAWDATA" * 3)

    def file_delete(self, _folder, _name):
        if self._fake.reject_deletes:
            raise _Err("[-2] bad parameters")
        self._fake.deletes += 1
        self._fake.stored_objects = max(0, self._fake.stored_objects - 1)

    def capture_preview(self):
        self._check()
        if self._fake.preview_error:  # only the preview is broken; the body still answers
            raise _Err(self._fake.preview_error)
        if self._fake.late_events or self._fake.event_gap:
            # Fujifilm behaviour (issue #658): post-shot events left unread block the preview.
            raise _Err("[-1] Unspecified error")
        if self._fake.magnifier_stalls and self._fake.props["eoszoom"].value != "1":
            return _File(b"")  # the D3300 answers busy while enlarged
        self._fake.previews += 1
        return _File(b"\xff\xd8JPEG")

    def wait_for_event(self, ms):
        self._fake.event_waits.append(ms)
        if self._fake.events:
            return self._fake.events.pop(0)
        if self._fake.undrained:
            self._fake.undrained = False
            if self._fake.late_events:
                self._fake.event_gap = True  # the pause that ends an impatient drain early
            return FakeGP.GP_EVENT_CAPTURE_COMPLETE, None
        if self._fake.event_gap:
            self._fake.event_gap = False
            return FakeGP.GP_EVENT_TIMEOUT, None
        if self._fake.late_events:
            self._fake.late_events -= 1
            return FakeGP.GP_EVENT_CAPTURE_COMPLETE, None
        return FakeGP.GP_EVENT_TIMEOUT, None


class _CameraList:
    def __init__(self, items):
        self._items = items

    def count(self):
        return len(self._items)

    def get_name(self, i):
        return self._items[i][0]

    def get_value(self, i):
        return self._items[i][1]


class _Abilities:
    def __init__(self, model, operations):
        self.model, self.operations = model, operations


class _Entry:
    """A driver entry in libgphoto2's abilities list."""

    def __init__(self, model, device_type=0, usb_vendor=0):
        self.model, self.device_type, self.usb_vendor = model, device_type, usb_vendor


class _Lookup(list):
    """A libgphoto2 port or abilities list: index by position, look up by key."""

    def __init__(self, items, key):
        super().__init__(items)
        self._key = key

    def load(self):
        pass

    def lookup_path(self, path):
        return [self._key(i) for i in self].index(path)

    lookup_model = lookup_path


class FakeGP:
    GP_WIDGET_RADIO, GP_WIDGET_MENU, GP_WIDGET_TEXT = 5, 6, 2
    GP_CAPTURE_IMAGE, GP_FILE_TYPE_NORMAL = 0, 1
    GP_EVENT_TIMEOUT, GP_EVENT_FILE_ADDED, GP_EVENT_CAPTURE_COMPLETE = 0, 2, 3
    GP_OPERATION_CAPTURE_PREVIEW, GP_OPERATION_CONFIG = 8, 16
    GP_DEVICE_AUDIO_PLAYER = 1
    GPhoto2Error = _Err

    def __init__(
        self,
        *,
        settle_writes=True,
        init_error=None,
        cameras=(("FAKE-1", "usb:1"),),
        raw_name="capt0001.ARW",
        magnifier="sony",  # "sony" | "canon" | "fuji" | None
        aperture_name="f-number",
        capture_target="sdram",
        driver_model="USB PTP Class Camera",
        operations=25,  # CAPTURE_IMAGE | CAPTURE_PREVIEW | CONFIG, as the generic PTP entry reports
        entries=(),  # driver entries by model; a model with none counts as a camera
    ):
        self.driver_model = driver_model
        self.operations = operations
        self.abilities_error = False
        self.preview_error = None  # set to a message so capture_preview fails but config reads do not
        self.magnifier_stalls = False  # no frames while the magnifier is on
        self.late_events = 0  # post-shot events the body only hands over after a pause (Fujifilm, #658)
        self.event_gap = False
        self.event_waits: list[int] = []  # the quiet-window ms passed to each wait_for_event
        self.stored_objects = 0  # tethered shots the body still holds (deletes drain this)
        self.object_capacity = None  # int → refuse captures when full, as the X-T5 does (#658)
        self.deletes = 0
        self.events: list = []  # queued (kind, data) the body reports before anything else
        self.reject_deletes = False  # a body whose RAM target refuses the delete
        self.opened = False
        self.undrained = False
        self.gone = False  # set by unplug(): the body stops answering, as on a pulled cable
        self.reject_writes = False  # a value this body does not offer
        self.readback_error = False
        self.captures = self.previews = 0
        self.writes: list[tuple[str, str]] = []
        self.init_error = init_error
        self.init_codes: list[int] = []  # codes init() raises before it succeeds
        self.init_attempts = 0
        self.raw_name = raw_name
        self._cameras = list(cameras)
        self._settle_writes = settle_writes
        self.props = {
            "iso": _Widget(self, "iso", "100", ["Auto", "100", "200"]),
            "shutterspeed": _Widget(self, "shutterspeed", "1/5", ["1/2", "1/5", "1/10"]),
            "capturetarget": _Widget(self, "capturetarget", capture_target, ["card", "sdram"]),
        }
        # Sony and Fujifilm use f-number; Canon, Nikon and Olympus use aperture.
        # Either way, a lens with no electronic diaphragm offers no choices, and reading
        # its value in the real library is a SIGSEGV.
        self.props[aperture_name] = _Widget(self, aperture_name, None, [], readonly=True)
        if magnifier == "sony":  # ratio and position packed into one value
            self.props["focusmagnifier"] = _Widget(self, "focusmagnifier", "Off,320,240", ["Off", "1", "6.9", "13.7"])
        elif magnifier == "canon":  # ratio only; choices[0] == "1" *is* off
            self.props["eoszoom"] = _Widget(self, "eoszoom", "1", ["1", "5", "10"])
        elif magnifier == "fuji":  # a raw property number, aimed through the focus point
            self.driver_model = "Fuji Fujifilm X-T5"
            self.props["d01b"] = _Widget(self, "d01b", "1", ["1", "2", "4", "5", "17"])
            self.props["focuspoint"] = _Widget(self, "focuspoint", "0,0,4", [], kind="text")
            self.props["focuspoints"] = _Widget(self, "focuspoints", "117 Points (9x13)", ["117 Points (9x13)", "425 Points (17x25)"])
        self.Camera = lambda: _Camera(self)
        self.Camera.autodetect = lambda: _CameraList(self._cameras)
        self.aimed_at: list[str] = []  # the port each open was pointed at
        self.PortInfoList = lambda: _Lookup([port for _model, port in self._cameras], key=lambda p: p)
        self.CameraAbilitiesList = lambda: _Lookup(list(entries), key=lambda e: e.model)

    def unplug(self):
        self.gone = True
        self._cameras = []

    def settle(self, name, value):
        if not self._settle_writes:
            return
        widget = self.props[name]
        # The magnifier echoes the position back alongside the ratio, and clamps it.
        widget.value = f"{value.split(',')[0]},589,438" if name == "focusmagnifier" else value


@pytest.fixture
def fake():
    return FakeGP()


@pytest.fixture
def cam(fake):
    camera = GphotoCamera(gp_module=fake, jpeg_path="/tmp/negpy_t.jpg", settings_path="/tmp/negpy_t.json")
    camera.open()
    yield camera
    camera.close()


# ---- the segfault guard -----------------------------------------------------


def test_safe_value_refuses_to_read_a_choiceless_widget(fake):
    # Reading it in the real library dereferences NULL and kills the process.
    assert _safe_value(fake, fake.props["f-number"]) is None
    assert _safe_value(fake, fake.props["iso"]) == "100"


def test_a_setting_write_republishes_the_settings_file(fake, tmp_path):
    settings = tmp_path / "lv.json"
    camera = GphotoCamera(gp_module=fake, jpeg_path=str(tmp_path / "lv.jpg"), settings_path=str(settings))
    camera.open()
    camera.set_shutter(2)  # "1/10"
    assert json.loads(settings.read_text())["shutter"]["cur"] == 2  # the UI reads the body's state from here
    camera.close()


def test_read_settings_omits_a_property_with_no_choices(cam):
    settings = cam.read_settings()
    assert "aperture" not in settings  # the UI greys the stepper out on a missing key
    assert set(settings) == {"iso", "shutter", "magnifier"}


def test_read_settings_reports_the_body_magnifier_state(cam):
    assert cam.read_settings()["magnifier"] == {"on": False}
    cam.set_focus_magnifier_at(320, 240)
    assert cam.read_settings()["magnifier"] == {"on": True}  # read off the body's echo, "6.9,589,438"
    cam.set_focus_magnifier(False)
    assert cam.read_settings()["magnifier"] == {"on": False}


def test_sonys_reposition_only_step_reads_as_off(fake, cam):
    fake.props["focusmagnifier"].value = "1,320,240"  # the body's own button, first press
    assert cam.read_settings()["magnifier"] == {"on": False}


def test_an_unreadable_magnifier_omits_the_entry_and_keeps_the_rest(fake, cam):
    fake.props["focusmagnifier"].value = None
    settings = cam.read_settings()
    assert "magnifier" not in settings
    assert set(settings) == {"iso", "shutter"}


def test_read_settings_has_no_magnifier_entry_for_a_body_without_one():
    camera = GphotoCamera(gp_module=FakeGP(magnifier=None))
    camera.open()
    assert "magnifier" not in camera.read_settings()
    camera.close()


def test_read_settings_shape_matches_the_ui_contract(cam):
    iso = cam.read_settings()["iso"]
    assert iso["cur"] == 1  # index of "100" in the body's full choice list
    assert iso["writable"] is True
    # "Auto" is dropped (a scan wants a fixed ISO); survivors keep their original raw index.
    assert iso["options"] == [{"label": "100", "raw": 1}, {"label": "200", "raw": 2}]


def test_read_settings_drops_auto_and_mfnr_pseudo_isos(fake):
    # Sony lists "Auto ISO" and low "Multi Frame Noise Reduction" pseudo-ISOs the scan can't use.
    fake.props["iso"] = _Widget(fake, "iso", "100", ["Auto ISO", "80 Multi Frame Noise Reduction", "100", "125"])
    camera = GphotoCamera(gp_module=fake)
    camera.open()
    options = camera.read_settings()["iso"]["options"]
    assert [o["label"] for o in options] == ["100", "125"]  # only fixed numeric ISOs
    assert [o["raw"] for o in options] == [2, 3]  # original positions in the full list
    camera.close()


def test_read_settings_switches_the_body_off_auto_iso(fake):
    # On Auto/MFNR the stepper can't show the value (it was filtered), so instead of faking a fixed
    # ISO the body is switched to its lowest real one, and that is reported — no discrepancy.
    fake.props["iso"] = _Widget(fake, "iso", "Auto ISO", ["Auto ISO", "80 Multi Frame Noise Reduction", "100", "125"])
    camera = GphotoCamera(gp_module=fake)
    camera.open()
    settings = camera.read_settings()["iso"]
    assert ("iso", "100") in fake.writes  # switched off Auto to the lowest fixed ISO
    assert settings["cur"] == 2  # 100's raw index in the full list → stepper and body agree
    camera.close()


# ---- capture ----------------------------------------------------------------


def test_gphoto_camera_satisfies_the_camera_protocol(cam):
    assert isinstance(cam, Camera)


def test_capture_writes_the_raw_and_drains_events(cam, fake, tmp_path):
    out = tmp_path / "Roll1_Frame001_R.ARW"
    assert cam.capture(str(out)) == str(out)
    assert out.read_bytes() == b"RAWDATA" * 3
    cam._post_shot.join()  # a successful shot drains on a worker; wait before asserting
    assert not fake.undrained  # a leftover event makes the *next* capture fail


def test_three_captures_in_a_row_succeed(cam, tmp_path):
    # Without the drain the second capture raises "[-1] unspecified error".
    for channel in "RGB":
        cam.capture(str(tmp_path / f"f_{channel}.ARW"))


def test_capture_deletes_the_downloaded_shot_off_the_camera(cam, fake, tmp_path):
    cam.capture(str(tmp_path / "f.ARW"))
    assert fake.deletes == 1 and fake.stored_objects == 0


def test_captures_outlast_a_fuji_style_tether_buffer(fake, tmp_path):
    """Issue #658: the X-T5 keeps every un-deleted tethered shot and refuses the 13th capture
    once ~1 GB is held (both reporter sessions died at exactly shot #13). With the delete
    after every download the buffer never fills, so a roll scans through."""
    fake.object_capacity = 2
    camera = GphotoCamera(gp_module=fake)
    camera.open()
    for i in range(6):
        camera.capture(str(tmp_path / f"f{i}.ARW"))
    assert fake.captures == 6  # far past the capacity a delete-less client wedges at
    camera.close()


def test_a_refused_delete_does_not_fail_the_capture(cam, fake, tmp_path):
    fake.reject_deletes = True  # e.g. a self-recycling RAM target that has nothing to delete
    out = cam.capture(str(tmp_path / "f.ARW"))
    assert out.endswith(".ARW")  # the image is already downloaded; the delete is best-effort


def test_capture_sets_the_shutter_first(cam, fake, tmp_path):
    cam.capture(str(tmp_path / "f.ARW"), shutter="1/10")
    assert ("shutterspeed", "1/10") in fake.writes


def test_capture_rejects_a_shutter_the_camera_will_not_accept(cam, fake, tmp_path):
    fake.reject_writes = True

    with pytest.raises(GphotoError, match="could not set shutter"):
        cam.capture(str(tmp_path / "f.ARW"), shutter="1/10")

    assert fake.captures == 0


def test_capture_rejects_a_shutter_that_never_settles(cam, fake, tmp_path, monkeypatch):
    fake._settle_writes = False
    clock = iter((0.0, 4.0))
    monkeypatch.setattr("negpy.infrastructure.capture.gphoto.time.monotonic", lambda: next(clock))

    with pytest.raises(GphotoError, match="did not settle"):
        cam.capture(str(tmp_path / "f.ARW"), shutter="1/10")

    assert fake.captures == 0


def _drop_writes(fake, count):
    """The body takes the next `count` writes and ignores them, as a Sony does right after a shot."""
    settle, left = fake.settle, [count]

    def drop(name, value):
        left[0] -= 1
        if left[0] < 0:
            settle(name, value)

    fake.settle = drop


def test_a_shutter_write_dropped_right_after_a_shot_is_sent_again(cam, fake, tmp_path, monkeypatch):
    monkeypatch.setattr("negpy.infrastructure.capture.gphoto._WRITE_SETTLE_S", 0.05)
    monkeypatch.setattr(cam._set_verified.__func__, "__defaults__", (0.05, None))
    cam.capture(str(tmp_path / "a.ARW"))
    _drop_writes(fake, 1)
    cam.capture(str(tmp_path / "b.ARW"), shutter="1/10")

    assert fake.writes.count(("shutterspeed", "1/10")) == 2 and fake.captures == 2


def test_only_the_first_write_of_a_property_after_a_shot_gets_a_second_try(cam, fake, tmp_path):
    _drop_writes(fake, 99)

    def sent(name, value):
        before = len(fake.writes)
        assert cam._set_verified(name, value, settle_s=0.05) is False
        return len(fake.writes) - before

    assert sent("iso", "200") == 1  # no shot yet
    cam.capture(str(tmp_path / "a.ARW"))
    assert [sent("iso", "200"), sent("shutterspeed", "1/10"), sent("iso", "200")] == [2, 2, 1]


def test_capture_writes_the_shutter_even_when_the_body_reports_it(cam, fake, tmp_path):
    cam.capture(str(tmp_path / "f.ARW"), shutter="1/5")  # the cache says 1/5; the dial may not
    assert ("shutterspeed", "1/5") in fake.writes


def test_capture_forces_the_preset_iso_and_aperture(cam, fake, tmp_path):
    fake.props["f-number"] = _Widget(fake, "f-number", "8", ["5.6", "8", "11"])  # an electronic lens
    cam.capture(str(tmp_path / "f.ARW"), iso="200", aperture="11")
    assert ("iso", "200") in fake.writes  # a drifted body is pulled back to the preset's exposure
    assert ("f-number", "11") in fake.writes


def test_capture_writes_iso_that_reads_as_set(cam, fake, tmp_path):
    cam.capture(str(tmp_path / "f.ARW"), iso="100")  # the cache says ISO 100; the dial may not
    assert ("iso", "100") in fake.writes


def test_capture_tolerates_an_iso_the_body_rejects(cam, fake, tmp_path):
    fake.reject_writes = True  # unlike the shutter, a rejected ISO warns and the scan proceeds
    out = cam.capture(str(tmp_path / "f.ARW"), iso="200")
    assert out.endswith(".ARW")  # captured anyway, not raised


def test_capture_failure_raises_gphoto_error(cam, fake, tmp_path):
    fake.undrained = True  # simulate a queue the driver failed to drain
    with pytest.raises(GphotoError):
        cam.capture(str(tmp_path / "f.ARW"))


def test_capture_rejects_processed_jpeg_instead_of_accepting_it_as_raw(tmp_path):
    fake = FakeGP(raw_name="IMG_0001.JPG")
    camera = GphotoCamera(gp_module=fake)
    camera.open()

    with pytest.raises(GphotoError, match="camera to RAW"):
        camera.capture(str(tmp_path / "Roll1_Frame001_R.raw"))

    assert not (tmp_path / "Roll1_Frame001_R.JPG").exists()
    assert not fake.undrained
    camera.close()


# ---- properties -------------------------------------------------------------


def test_set_iso_writes_the_chosen_label(cam, fake):
    cam.set_iso(2)
    assert _settings_writes(fake) == [("iso", "200")]


def test_set_choice_refuses_an_index_whose_label_moved(cam, fake):
    cam.set_iso(1, "200")  # the body lists "100" at index 1: the panel's list is from another body
    assert ("iso", "200") not in _settings_writes(fake) and _settings_writes(fake) == []


def test_set_choice_ignores_an_out_of_range_index(cam, fake):
    cam.set_iso(99)
    assert _settings_writes(fake) == []


def test_a_write_that_never_settles_is_reported_not_raised(fake, caplog):
    fake._settle_writes = False
    camera = GphotoCamera(gp_module=fake)
    camera.open()
    camera._set_verified("iso", "200", settle_s=0.05)
    assert "did not settle" in caplog.text


def test_a_readback_error_is_reported_not_raised(cam, fake, caplog):
    fake.readback_error = True

    assert cam._set_verified("iso", "200", settle_s=0.05) is False
    assert "could not verify iso" in caplog.text


# ---- focus magnifier --------------------------------------------------------


def test_magnifier_ratios_are_read_from_the_body(cam):
    # ['Off', '1', '6.9', '13.7'] -> the first step only repositions, so 'on' is 6.9.
    assert cam._probe_magnifier() is not None
    assert cam._magnifier_ratios == ("6.9", "13.7")
    assert cam._magnifier_off == "Off"


# ---- other vendors ----------------------------------------------------------


def test_a_body_without_a_magnifier_disables_it_instead_of_raising():
    """Most bodies expose no magnifier at all, and an exception here would cross a Qt slot
    and abort the process."""
    fake = FakeGP(magnifier=None)
    camera = GphotoCamera(gp_module=fake)
    camera.open()
    assert camera._probe_magnifier() is None
    camera.set_focus_magnifier_at(100, 100)  # must not raise
    camera.set_focus_magnifier(True)
    camera.set_focus_magnifier(False)
    assert _settings_writes(fake) == []  # nothing was sent to the body
    camera.close()


def test_aperture_is_found_under_the_vendor_s_own_name():
    # Canon, Nikon, Fujifilm and Olympus expose "aperture" rather than "f-number".
    fake = FakeGP(aperture_name="aperture")
    fake.props["aperture"] = _Widget(fake, "aperture", "5.6", ["2.8", "5.6", "8"])
    camera = GphotoCamera(gp_module=fake)
    camera.open()
    assert camera._property("aperture") == "aperture"
    assert camera.read_settings()["aperture"]["cur"] == 1
    camera.set_aperture(2)
    assert ("aperture", "8") in fake.writes
    camera.close()


def test_reopening_for_another_body_reprobes_property_names():
    fake = FakeGP(aperture_name="f-number")
    camera = GphotoCamera(gp_module=fake)
    camera.open()
    assert "aperture" not in camera.read_settings()
    camera.close()

    del fake.props["f-number"]
    fake.props["aperture"] = _Widget(fake, "aperture", "5.6", ["2.8", "5.6", "8"])
    camera.open()
    camera.set_aperture(2)

    assert ("aperture", "8") in fake.writes
    camera.close()


def test_the_raw_suffix_comes_from_the_camera(tmp_path):
    # A Canon writes .CR3, a Nikon .NEF. Inventing ".ARW" would mislabel both.
    fake = FakeGP(raw_name="IMG_0001.CR3")
    camera = GphotoCamera(gp_module=fake)
    camera.open()
    written = camera.capture(str(tmp_path / "Roll1_Frame001_R.raw"))
    assert written == str(tmp_path / "Roll1_Frame001_R.CR3")
    assert (tmp_path / "Roll1_Frame001_R.CR3").exists()
    camera.close()


def test_magnifier_position_is_kept_off_the_edges(cam, fake):
    # The body reads (0, 0) as "switch off", so the origin must never be sent.
    cam.set_focus_magnifier_at(0, 0)
    name, value = fake.writes[-1]
    assert name == "focusmagnifier"
    ratio, x, y = value.split(",")
    assert ratio == "6.9" and int(x) > 0 and int(y) > 0


def test_magnifier_position_is_clamped_into_the_grid(cam, fake):
    cam.set_focus_magnifier_at(9999, 9999)
    _name, value = fake.writes[-1]
    _ratio, x, y = value.split(",")
    assert int(x) <= 640 and int(y) <= 480


def test_magnifier_write_is_fire_and_forget(cam, fake, caplog):
    # The body takes ~1-2 s to engage the magnifier, and polling the read-back for that whole time
    # holds the single PTP claim and freezes the live preview (that freeze is the click-to-zoom
    # lag). So the write is fire-and-forget: sent, then return without a read-back poll — even on a
    # body that never echoes the value back, there is no settle timeout and no freeze.
    fake._settle_writes = False  # the body would never confirm the write
    cam.set_focus_magnifier_at(100, 100)
    assert fake.writes[-1][0] == "focusmagnifier"  # the aim/zoom write was still sent
    assert "did not settle" not in caplog.text  # but nothing waited on the read-back


def test_magnifier_off_writes_the_packed_off_value(cam, fake):
    cam.set_focus_magnifier(False)  # fresh session → default aim point (320, 240)
    assert ("focusmagnifier", "Off,320,240") in fake.writes


def test_a_canon_style_magnifier_zooms_without_aiming(caplog):
    caplog.set_level(logging.INFO)
    """Canon splits ratio and position, and only the packed Sony form carries a coordinate
    space we know — so the click zooms, it just cannot aim."""
    fake = FakeGP(magnifier="canon")
    camera = GphotoCamera(gp_module=fake)
    camera.open()
    assert camera._probe_magnifier() is not None
    assert camera._magnifier_ratios == ("5", "10")  # choices[0] == "1" is off, not a step

    camera.set_focus_magnifier_at(200, 150)
    assert fake.writes[-1] == ("eoszoom", "5")  # zoomed, no position sent
    assert "cannot be aimed" in caplog.text

    camera.set_focus_magnifier(False)
    assert fake.writes[-1] == ("eoszoom", "1")
    camera.close()


@pytest.fixture
def xt5():
    return FakeGP(magnifier="fuji")


@pytest.fixture
def xt5_cam(xt5):
    camera = GphotoCamera(gp_module=xt5, jpeg_path="/tmp/negpy_t.jpg", settings_path="/tmp/negpy_t.json")
    camera.open()
    yield camera
    camera.close()


def test_a_fujifilm_click_selects_the_deepest_step(xt5, xt5_cam):
    assert xt5_cam._probe_magnifier() is not None
    assert xt5_cam._magnifier_ratios == ("2", "17")  # choices[0] == "1" is full frame
    xt5_cam.set_focus_magnifier(True)
    assert xt5.writes[-1] == ("d01b", "17")
    assert xt5_cam.read_settings()["magnifier"] == {"on": True}
    xt5_cam.set_focus_magnifier(False)
    assert xt5.writes[-1] == ("d01b", "1")


def test_a_raw_property_number_is_a_magnifier_only_on_its_own_vendor():
    fake = FakeGP(magnifier="fuji")
    fake.driver_model = "Nikon DSC D610"  # 0xD01B is another control there
    camera = GphotoCamera(gp_module=fake)
    camera.open()
    assert camera._probe_magnifier() is None
    camera.set_focus_magnifier_at(320, 240)
    assert _settings_writes(fake) == []
    camera.close()


@pytest.mark.parametrize(
    ("click", "point"),
    [
        ((320, 240), "0,0,4"),  # the centre point
        ((480, 120), "4,3,4"),  # right and up are positive
        ((128, 336), "-4,-2,4"),
        ((639, 0), "6,4,4"),  # the grid is 13 points wide and 9 high
    ],
)
def test_a_fujifilm_click_moves_the_focus_point_before_it_zooms(xt5, xt5_cam, click, point):
    xt5_cam.set_focus_magnifier_at(*click)
    assert xt5.writes[-2:] == [("focuspoint", point), ("d01b", "17")]


def test_a_fujifilm_click_follows_the_grid_the_body_reports(xt5, xt5_cam):
    xt5.props["focuspoints"].value = "425 Points (17x25)"
    xt5_cam.set_focus_magnifier_at(480, 120)
    assert xt5.writes[-2] == ("focuspoint", "7,5,4")


def test_an_unreadable_focus_point_still_zooms(xt5, xt5_cam):
    xt5.props["focuspoint"].value = ""
    xt5_cam.set_focus_magnifier_at(480, 120)
    assert _settings_writes(xt5) == [("d01b", "17")]


def test_a_still_returns_a_fujifilm_magnifier_to_full_frame_first(xt5, xt5_cam, tmp_path):
    xt5_cam.set_focus_magnifier_at(320, 240)
    xt5_cam.capture(str(tmp_path / "frame.raw"))  # the body refuses a still while magnified
    assert xt5.props["d01b"].value == "1"
    assert xt5.captures == 1


def test_the_unzoom_before_a_still_is_a_plain_write(xt5, xt5_cam, tmp_path, monkeypatch):
    # A verified write can restart the session on a Fujifilm body, and the body cannot end its
    # session while it is magnified.
    xt5_cam.set_focus_magnifier_at(320, 240)
    verified: list[str] = []
    real = xt5_cam._set_verified
    monkeypatch.setattr(xt5_cam, "_set_verified", lambda name, *a, **k: verified.append(name) or real(name, *a, **k))
    xt5_cam.capture(str(tmp_path / "frame.raw"), iso="200")
    assert "d01b" not in verified
    assert xt5.writes.index(("d01b", "1")) < xt5.writes.index(("iso", "200"))


def test_a_still_releases_a_zoom_left_by_an_earlier_session(xt5, xt5_cam, tmp_path):
    xt5.props["d01b"].value = "5"
    xt5_cam.capture(str(tmp_path / "frame.raw"))
    assert ("d01b", "1") in xt5.writes


def test_a_still_at_full_frame_writes_no_zoom(xt5, xt5_cam, tmp_path):
    xt5_cam.capture(str(tmp_path / "frame.raw"))
    assert _settings_writes(xt5) == []


def test_stopping_live_view_releases_a_fujifilm_zoom_and_its_focus_point(xt5, tmp_path):
    camera = GphotoCamera(gp_module=xt5, jpeg_path=str(tmp_path / "lv.jpg"), settings_path=str(tmp_path / "lv.json"))
    camera.start()
    camera.set_focus_magnifier_at(480, 120)
    camera.stop()
    assert xt5.writes[-2:] == [("d01b", "1"), ("focuspoint", "0,0,4")]
    xt5.writes.clear()
    camera.stop()
    assert xt5.writes == []  # nothing is left to put back
    camera.close()


def test_stopping_live_view_leaves_a_self_releasing_magnifier_alone(fake, tmp_path):
    camera = GphotoCamera(gp_module=fake, jpeg_path=str(tmp_path / "lv.jpg"), settings_path=str(tmp_path / "lv.json"))
    camera.start()
    camera.set_focus_magnifier_at(320, 240)
    writes = len(fake.writes)
    camera.stop()
    assert len(fake.writes) == writes
    camera.close()


def test_reopening_for_another_body_reprobes_the_magnifier():
    fake = FakeGP(magnifier="sony")
    camera = GphotoCamera(gp_module=fake)
    camera.open()
    camera.set_focus_magnifier(True)
    assert fake.writes[-1][0] == "focusmagnifier"
    camera.close()

    del fake.props["focusmagnifier"]
    fake.props["eoszoom"] = _Widget(fake, "eoszoom", "1", ["1", "5", "10"])
    fake.writes.clear()
    camera.open()
    camera.set_focus_magnifier(True)

    assert fake.writes[-1] == ("eoszoom", "5")
    camera.close()


def test_reopening_resets_the_magnifier_aim_to_centre():
    fake = FakeGP(magnifier="sony")
    camera = GphotoCamera(gp_module=fake)
    camera.open()
    camera.set_focus_magnifier_at(100, 100)
    camera.close()

    fake.writes.clear()
    camera.open()
    camera.set_focus_magnifier(True)

    assert fake.writes[-1] == ("focusmagnifier", "6.9,320,240")
    camera.close()


def test_reopening_resets_the_unavailable_aim_warning(caplog):
    caplog.set_level(logging.INFO)
    fake = FakeGP(magnifier="canon")
    camera = GphotoCamera(gp_module=fake)
    camera.open()
    camera.set_focus_magnifier_at(100, 100)
    assert "cannot be aimed" in caplog.text
    camera.close()

    caplog.clear()
    camera.open()
    camera.set_focus_magnifier_at(100, 100)

    assert "cannot be aimed" in caplog.text
    camera.close()


# ---- live view --------------------------------------------------------------


def test_a_fresh_camera_is_not_open(fake):
    assert not GphotoCamera(gp_module=fake).is_open()


def test_unplugged_camera_stops_reporting_itself_open(fake, tmp_path):
    """A handle left behind by a vanished body must not keep claiming to be open."""
    import time

    deaths: list[str] = []
    camera = GphotoCamera(
        gp_module=fake,
        jpeg_path=str(tmp_path / "lv.jpg"),
        settings_path=str(tmp_path / "lv.json"),
        on_preview_died=deaths.append,
    )
    camera.start()
    assert camera.is_open()

    fake.unplug()  # every camera call now raises, as it does when the cable is pulled
    for _ in range(300):
        if not camera.is_open():
            break
        time.sleep(0.01)
    else:
        raise AssertionError("the session still reports itself open")
    assert not camera.is_running()  # the preview thread gave up rather than spinning forever
    assert len(deaths) == 1  # the death was reported, not swallowed (issue #617's silent hang)
    camera.close()


def test_reopening_replaces_a_dead_handle(fake):
    camera = GphotoCamera(gp_module=fake)
    camera.open()
    camera._alive = False  # as the preview thread marks it when the body stops answering
    camera.open()  # must tear the corpse down and init a fresh session, not return early
    assert camera.is_open()
    camera.close()


def test_live_view_publishes_frames_and_settings(fake, tmp_path):
    jpeg, settings = tmp_path / "lv.jpg", tmp_path / "lv.json"
    camera = GphotoCamera(gp_module=fake, jpeg_path=str(jpeg), settings_path=str(settings))
    camera.start()
    try:
        for _ in range(200):
            if jpeg.exists() and settings.exists():
                break
            import time

            time.sleep(0.01)
    finally:
        camera.close()
    assert jpeg.read_bytes().startswith(b"\xff\xd8")
    assert set(json.loads(settings.read_text())) == {"iso", "shutter", "magnifier", "pid"}
    assert not camera.is_running()


def test_live_view_is_refused_on_a_body_without_the_preview_ability(tmp_path):
    """Issue #621: calling capture_preview on an a6000 wedges its PTP session until the body is
    power-cycled, so the refusal has to come before the first call, not after three failures."""
    fake = FakeGP(driver_model="Sony Alpha-A6000 (Control)", operations=49)  # IMAGE|CONFIG|TRIGGER
    camera = GphotoCamera(gp_module=fake, jpeg_path=str(tmp_path / "lv.jpg"))

    with pytest.raises(LiveViewUnsupported, match="does not support live view"):
        camera.start()

    assert fake.previews == 0  # the wedge is avoided, not merely reported
    assert not camera.is_running()
    assert camera.is_open()  # the session itself stays usable — this body still scans
    camera.close()


def test_a_broken_preview_keeps_the_session_alive_when_the_camera_still_answers(fake, tmp_path):
    """Issue #658: a Fujifilm returns [-1] from capture_preview forever while it keeps shooting.
    Dropping the session there kills a working scan, and the reopen loop that follows walks the
    body off the USB bus."""
    import time

    unusable: list[str] = []
    died: list[str] = []
    camera = GphotoCamera(
        gp_module=fake,
        jpeg_path=str(tmp_path / "lv.jpg"),
        settings_path=str(tmp_path / "lv.json"),
        on_preview_died=died.append,
        on_preview_unusable=unusable.append,
    )
    camera.start()
    fake.preview_error = "[-1] Unspecified error"  # only the preview breaks; config reads still work

    for _ in range(300):
        if not camera.is_running():
            break
        time.sleep(0.01)
    else:
        raise AssertionError("the preview thread never gave up")

    assert unusable and not died  # reported as "no preview", not as a dead camera
    assert camera.is_open()  # the session a scan needs is untouched
    camera.close()


def test_a_body_with_a_broken_preview_is_not_restarted(fake, tmp_path):
    """Restarting is what turns one failed preview into a reconnect loop."""
    import time

    camera = GphotoCamera(gp_module=fake, jpeg_path=str(tmp_path / "lv.jpg"), settings_path=str(tmp_path / "lv.json"))
    camera.start()
    fake.preview_error = "[-1] Unspecified error"
    for _ in range(300):
        if not camera.is_running():
            break
        time.sleep(0.01)

    previews = fake.previews
    with pytest.raises(LiveViewUnsupported, match="live view does not work"):
        camera.start()
    assert fake.previews == previews  # refused without touching the body again
    camera.close()


def test_fuji_gets_a_patient_event_drain(tmp_path):
    """The X-T5 delivers post-shot events with pauses past 50 ms; a drain that stops at the
    first quiet 50 ms leaves them unread, which blocks the next preview (issue #658)."""
    fuji = FakeGP(driver_model="Fuji Fujifilm X-T5", operations=25)
    camera = GphotoCamera(gp_module=fuji, jpeg_path=str(tmp_path / "a.jpg"))
    camera.open()
    camera._drain_events()
    assert fuji.event_waits[-1] == 300  # waits out Fujifilm's inter-event pauses
    camera.close()

    other = FakeGP()
    camera = GphotoCamera(gp_module=other, jpeg_path=str(tmp_path / "b.jpg"))
    camera.open()
    camera._drain_events()
    assert other.event_waits[-1] == 50  # everyone else keeps the snappy window
    camera.close()


class _FujiCamera(_Camera):
    def __init__(self, fake: FakeGP) -> None:
        super().__init__(fake)
        self.native_preview = False
        self.exits = 0

    def init(self) -> None:
        super().init()
        self.native_preview = False

    def exit(self) -> None:
        self.exits += 1
        self.native_preview = False
        super().exit()

    def set_single_config(self, name: str, widget: Any) -> None:
        if self.native_preview:
            raise _Err("[-1] exposure writes are blocked by native preview", -1)
        if name != "prioritymode" and self._fake.props["prioritymode"].value != "USB":
            raise _Err("[-1] USB control is required", -1)
        super().set_single_config(name, widget)

    def capture_preview(self) -> _File:
        if not self.native_preview and self._fake.props["prioritymode"].value != "USB":
            raise _Err("[-110] I/O in progress", -110)
        frame = super().capture_preview()
        self.native_preview = True
        return frame

    def capture(self, kind: int) -> _Path:
        self.native_preview = False
        self._fake.props["prioritymode"].value = "USB"
        return super().capture(kind)

    def file_delete(self, folder: str, name: str) -> None:
        super().file_delete(folder, name)
        self._fake.props["prioritymode"].value = "Camera"


def _use_fuji_camera(fake: FakeGP) -> None:
    detect = fake.Camera.autodetect

    def new_camera() -> _FujiCamera:
        return _FujiCamera(fake)

    new_camera.autodetect = detect  # ty: ignore[unresolved-attribute]
    fake.Camera = new_camera


@pytest.fixture
def fuji_cam(tmp_path: Path) -> Iterator[tuple[FakeGP, GphotoCamera]]:
    fake = FakeGP(driver_model="Fuji Fujifilm X-T2", magnifier=None)
    fake.props["prioritymode"] = _Widget(fake, "prioritymode", "Camera", ["Camera", "USB"])
    _use_fuji_camera(fake)
    camera = GphotoCamera(gp_module=fake, jpeg_path=str(tmp_path / "lv.jpg"), settings_path=str(tmp_path / "lv.json"))
    camera.open()
    fake.writes.clear()
    yield fake, camera
    camera.close()


def _preview_once(camera: GphotoCamera, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(camera, "_publish_frame", lambda data: camera._stop.set())
    monkeypatch.setattr(camera, "_publish_settings", lambda: None)
    camera._stop.clear()
    camera._preview_loop()
    assert camera._native_preview_active


def test_fuji_shutter_write_leaves_native_preview(fuji_cam: tuple[FakeGP, GphotoCamera], monkeypatch: pytest.MonkeyPatch) -> None:
    fake, camera = fuji_cam
    handle = camera._camera
    _preview_once(camera, monkeypatch)

    camera.set_shutter(2)

    assert fake.props["shutterspeed"].value == "1/10"
    assert camera._camera is not handle  # init on a handle that has exited can crash in libusb
    assert handle.exits == 1 and fake.init_attempts == 2
    assert not camera._native_preview_active
    _preview_once(camera, monkeypatch)
    assert fake.previews == 2


def test_fuji_metering_shutter_is_set_before_capture(
    fuji_cam: tuple[FakeGP, GphotoCamera], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake, camera = fuji_cam
    _preview_once(camera, monkeypatch)

    camera.capture(str(tmp_path / "probe.ARW"), shutter="1/5")
    camera._post_shot.join()

    assert fake.props["shutterspeed"].value == "1/5"
    assert fake.captures == 1
    assert fake.init_attempts == 2
    assert not camera._busy.is_set()


def test_fuji_preview_restores_usb_control_after_each_capture(
    fuji_cam: tuple[FakeGP, GphotoCamera], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake, camera = fuji_cam
    _preview_once(camera, monkeypatch)
    for index in range(2):
        camera.capture(str(tmp_path / f"frame{index}.ARW"))
        camera._post_shot.join()
        assert fake.props["prioritymode"].value == "Camera"
        assert not camera._native_preview_active

        _preview_once(camera, monkeypatch)

        assert fake.props["prioritymode"].value == "USB"
        assert not camera._preview_broken
    assert fake.previews == 3
    assert fake.init_attempts == 1  # Preview recovery does not reopen a working session.


def test_fuji_restart_failure_keeps_session_dead(fuji_cam: tuple[FakeGP, GphotoCamera], monkeypatch: pytest.MonkeyPatch) -> None:
    fake, camera = fuji_cam
    _preview_once(camera, monkeypatch)
    fake.init_error = "[-7] disconnected"
    monkeypatch.setattr("negpy.infrastructure.capture.gphoto._OPEN_RETRY_DELAYS_S", (0.0,))
    died: list[str] = []
    camera._on_preview_died = died.append
    monkeypatch.setattr(camera, "is_running", lambda: True)

    with pytest.raises(GphotoError, match="could not open the camera"):
        camera._set_verified("shutterspeed", "1/10")
    assert len(died) == 1 and "could not open the camera" in died[0]
    assert not camera.is_open()
    assert not camera._native_preview_active
    assert ("shutterspeed", "1/10") not in fake.writes
    before = fake.previews
    camera._stop.clear()
    camera._preview_loop()
    assert fake.previews == before


def test_fuji_restart_retries_a_new_handle(fuji_cam: tuple[FakeGP, GphotoCamera], monkeypatch: pytest.MonkeyPatch) -> None:
    fake, camera = fuji_cam
    _preview_once(camera, monkeypatch)
    monkeypatch.setattr("negpy.infrastructure.capture.gphoto._OPEN_RETRY_DELAYS_S", (0.0,))
    fake.init_codes = [-105]

    assert camera._set_verified("shutterspeed", "1/10")
    assert camera.is_open()


def test_fuji_restart_survives_a_failed_exit(fuji_cam: tuple[FakeGP, GphotoCamera], monkeypatch: pytest.MonkeyPatch) -> None:
    fake, camera = fuji_cam
    _preview_once(camera, monkeypatch)

    def refuse() -> None:
        raise _Err("[-1] unspecified error", -1)

    monkeypatch.setattr(camera._camera, "exit", refuse)

    assert camera._set_verified("shutterspeed", "1/10")
    assert camera.is_open()


def test_fuji_restart_leaves_the_magnifier_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeGP(driver_model="Fuji Fujifilm X-T5", magnifier="fuji")
    camera = GphotoCamera(gp_module=fake, jpeg_path=str(tmp_path / "lv.jpg"))
    try:
        camera.open()
        _preview_once(camera, monkeypatch)
        camera.set_focus_magnifier(True)
        assert fake.props["d01b"].value != "1"
        at_exit: list[str] = []
        monkeypatch.setattr(camera._camera, "exit", lambda: at_exit.append(fake.props["d01b"].value))

        camera.set_shutter(2)

        assert at_exit == ["1"]
        assert fake.props["shutterspeed"].value == "1/10"
    finally:
        camera.close()


def test_fuji_capture_shoots_on_the_restarted_handle(
    fuji_cam: tuple[FakeGP, GphotoCamera], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake, camera = fuji_cam
    _preview_once(camera, monkeypatch)

    def stale(kind: int) -> None:
        raise AssertionError("capture on the handle that has exited")

    monkeypatch.setattr(camera._camera, "capture", stale)

    camera.capture(str(tmp_path / "a.ARW"), shutter="1/10")
    camera._post_shot.join()
    assert fake.captures == 1


def test_fuji_readonly_priority_is_left_alone(fuji_cam: tuple[FakeGP, GphotoCamera]) -> None:
    fake, camera = fuji_cam
    fake.props["prioritymode"].value = "Camera"
    fake.props["prioritymode"].readonly = True

    assert not camera._set_verified("shutterspeed", "1/10")  # the body's own refusal reports the failure
    assert all(name != "prioritymode" for name, _ in fake.writes)
    assert camera.is_open()


def test_fuji_unsettled_priority_does_not_block_exposure_write(
    fuji_cam: tuple[FakeGP, GphotoCamera], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    fake, camera = fuji_cam
    monkeypatch.setattr("negpy.infrastructure.capture.gphoto._PRIORITY_SETTLE_S", 0.2)
    fake.props["prioritymode"].value = "Camera"
    handle = camera._camera
    write = handle.set_single_config

    def lagging_priority(name: str, widget: Any) -> None:
        if name == "prioritymode":
            fake.writes.append((name, widget.pending))
            return
        fake.props["prioritymode"].value = "USB"  # the body switches later, after the read-back gave up
        write(name, widget)

    monkeypatch.setattr(handle, "set_single_config", lagging_priority)

    assert camera._set_verified("shutterspeed", "1/10")
    assert ("prioritymode", "USB") in fake.writes
    assert "did not settle on USB" in caplog.text


def test_fuji_priority_error_does_not_count_as_preview_failure(
    fuji_cam: tuple[FakeGP, GphotoCamera], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, camera = fuji_cam
    fake.props["prioritymode"].value = "USB"
    handle = camera._camera
    read = handle.get_single_config

    def failing_priority(name: str) -> Any:
        if name == "prioritymode":
            raise _Err("[-7] I/O problem", -7)
        return read(name)

    monkeypatch.setattr(handle, "get_single_config", failing_priority)
    _preview_once(camera, monkeypatch)

    assert fake.previews == 1
    assert not camera._preview_broken


def test_fuji_without_priority_property_can_still_preview(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeGP(driver_model="Fuji Fujifilm X-T5")
    camera = GphotoCamera(gp_module=fake, jpeg_path=str(tmp_path / "lv.jpg"))
    try:
        camera.open()
        _preview_once(camera, monkeypatch)
        assert fake.previews == 1
    finally:
        camera.close()


def test_other_vendors_keep_their_session_for_exposure_writes(fake: FakeGP, cam: GphotoCamera) -> None:
    cam._native_preview_active = True
    cam.set_shutter(2)

    assert fake.props["shutterspeed"].value == "1/10"
    assert fake.init_attempts == 1
    assert all(name != "prioritymode" for name, value in fake.writes)


def test_the_preview_never_drains_before_a_capture_has_happened(fake, tmp_path):
    """Issue #745: on a freshly opened Canon EOS, wait_for_event with nothing pending
    segfaults the process, and no `except` can catch that. Nothing but an actual still may
    arm the preview loop's drain."""
    import time

    camera = GphotoCamera(gp_module=fake, jpeg_path=str(tmp_path / "lv.jpg"), settings_path=str(tmp_path / "lv.json"))
    camera.start()
    for _ in range(300):
        if fake.previews >= 3:
            break
        time.sleep(0.01)

    assert fake.previews >= 3  # the stream is genuinely running
    assert fake.event_waits == []  # ...and never touched the event queue
    camera.close()


def test_preview_survives_a_still_that_leaves_late_events(fake, tmp_path):
    """Issue #658's core failure: events the body hands over only after a pause killed every
    capture_preview after the first still. The preview thread now drains before its first
    frame after a capture (and before any retry), so the stream survives."""
    import time

    camera = GphotoCamera(gp_module=fake, jpeg_path=str(tmp_path / "lv.jpg"), settings_path=str(tmp_path / "lv.json"))
    camera.start()
    for _ in range(300):
        if fake.previews:
            break
        time.sleep(0.01)

    fake.late_events = 2  # this still's events arrive with a pause the overlapped drain trips over
    camera.capture(str(tmp_path / "f.ARW"))
    before = fake.previews
    for _ in range(300):
        if fake.previews > before:
            break
        time.sleep(0.01)
    else:
        raise AssertionError("the preview never came back after the still")

    assert camera.is_running()  # not degraded, not dropped — the stream simply continued
    assert fake.late_events == 0 and not fake.event_gap  # the queue was actually cleared
    camera.close()


def test_an_idle_session_publishes_on_request_and_a_streaming_one_leaves_it_to_the_preview(fake, tmp_path):
    settings = tmp_path / "lv.json"
    camera = GphotoCamera(gp_module=fake, jpeg_path=str(tmp_path / "lv.jpg"), settings_path=str(settings))
    camera.publish_settings()
    assert not settings.exists()  # closed: nothing to read
    camera.open()
    camera.publish_settings()
    assert set(json.loads(settings.read_text())) == {"iso", "shutter", "magnifier", "pid"}
    settings.unlink()
    camera.is_running = lambda: True  # the preview thread owns the publish while it streams
    camera.publish_settings()
    assert not settings.exists()
    camera.close()


def test_refusing_live_view_still_publishes_the_camera_settings(tmp_path):
    """The preview loop is what normally writes them, so a body that never streams would leave
    the scan window's ISO/shutter steppers empty and its preset exposure unresolvable."""
    settings = tmp_path / "lv.json"
    fake = FakeGP(driver_model="Sony Alpha-A6000 (Control)", operations=49)
    camera = GphotoCamera(gp_module=fake, jpeg_path=str(tmp_path / "lv.jpg"), settings_path=str(settings))

    with pytest.raises(LiveViewUnsupported):
        camera.start()

    assert set(json.loads(settings.read_text())) == {"iso", "shutter", "magnifier", "pid"}
    camera.close()


def test_mtp_mode_is_reported_as_a_wrong_usb_mode_not_a_missing_feature(tmp_path):
    """The same body usually lists a Control entry *with* preview, so blaming the camera would
    send the user chasing a limit that does not exist."""
    fake = FakeGP(driver_model="Sony Alpha-A7 IV (MTP mode)", operations=1)
    camera = GphotoCamera(gp_module=fake, jpeg_path=str(tmp_path / "lv.jpg"))

    with pytest.raises(LiveViewUnsupported, match="PC Remote"):
        camera.start()
    camera.close()


def test_an_unlisted_body_is_trusted_rather_than_blocked(fake, tmp_path):
    """The generic PTP entry advertises everything, and bodies that match it (the a7C II) work
    fine — so a missing entry must never gate live view off."""
    camera = GphotoCamera(gp_module=fake, jpeg_path=str(tmp_path / "lv.jpg"), settings_path=str(tmp_path / "lv.json"))
    assert camera.capabilities.preview and camera.capabilities.config  # optimistic while closed
    camera.start()
    assert camera.is_running()
    assert camera.capabilities.generic  # matched the catch-all entry, and streams regardless
    camera.close()


def test_unreadable_abilities_do_not_block_a_working_camera(fake, tmp_path):
    """Introspection is advisory: a body whose abilities cannot be read must still stream."""
    fake.abilities_error = True
    camera = GphotoCamera(gp_module=fake, jpeg_path=str(tmp_path / "lv.jpg"), settings_path=str(tmp_path / "lv.json"))
    camera.start()
    assert camera.is_running()
    camera.close()


def test_capture_target_is_moved_into_memory():
    """Canon and Nikon default to the card and refuse to shoot without one; the option is
    named differently everywhere, so match the word rather than a label."""
    fake = FakeGP(capture_target="card")
    camera = GphotoCamera(gp_module=fake)
    camera.open()
    assert ("capturetarget", "sdram") in fake.writes
    camera.close()


def test_capture_target_left_alone_when_the_body_offers_no_memory_option(caplog):
    caplog.set_level(logging.INFO)
    fake = FakeGP(capture_target="card")
    fake.props["capturetarget"] = _Widget(fake, "capturetarget", "card", ["card"])
    camera = GphotoCamera(gp_module=fake)
    camera.open()
    assert _settings_writes(fake) == []
    assert "no in-memory capture target" in caplog.text
    camera.close()


def test_setting_a_value_the_body_rejects_warns_instead_of_raising(cam, fake, caplog):
    """A value the body offers but refuses at write time (mode-locked dial, busy body). The
    scan should degrade to the current exposure, not die."""
    fake.reject_writes = True
    assert cam._set_verified("iso", "200") is False  # "200" IS on this body's list
    assert "could not set iso" in caplog.text


def test_pin_locale_overrides_a_preset_language(monkeypatch):
    """Linux desktops ship LANGUAGE preset (e.g. 'de_DE:de'); it must be overridden, not
    left in place, or gphoto's choice strings stay translated and the word-matched lookups
    miss."""
    monkeypatch.setenv("LANGUAGE", "de_DE:de")
    _pin_locale()
    assert os.environ["LANGUAGE"] == "C"


def test_a_value_the_body_never_published_is_refused_not_written(cam, fake, caplog):
    """Issue #768: a Nikon D600 was handed '0.4' from the built-in (Sony-spelled) ladder.
    libgphoto2 takes the string, the camera ignores it, and the only symptom is a read-back that
    never settles. Refuse up front and name what the body does offer."""
    with caplog.at_level(logging.WARNING):
        assert cam._set_verified("shutterspeed", "0.4") is False

    assert _settings_writes(fake) == []  # nothing was sent to the body
    message = caplog.text
    assert "does not offer" in message and "1/5" in message  # the body's real choices are named


def test_open_retries_a_transport_error_that_clears_itself(fake, monkeypatch):
    # A body that is enumerated but momentarily busy refuses the open and accepts it moments
    # later. Surfacing that first refusal sent users hunting for a cause that had already gone,
    # and on macOS it named apps that were not even running.
    monkeypatch.setattr("negpy.infrastructure.capture.gphoto.time.sleep", lambda _s: None)
    # -10 is a timeout the reporter's log shows clearing in a second; -99 is a code no body has
    # ever handed us, and it must be retried just the same, or the next camera's hiccup gets no
    # retry only because nobody has met it yet.
    fake.init_codes = [-10, -99]
    camera = GphotoCamera(gp_module=fake, jpeg_path="/tmp/negpy_t.jpg", settings_path="/tmp/negpy_t.json")

    camera.open()

    assert camera.is_open()
    assert fake.init_attempts == 3  # two refusals absorbed, third opened
    camera.close()


def test_open_gives_up_on_a_transport_error_that_does_not_clear(fake, monkeypatch):
    # The retries are bounded, and what reaches the user names the transport, never a list of
    # applications that have nothing to do with the failure.
    monkeypatch.setattr("negpy.infrastructure.capture.gphoto.time.sleep", lambda _s: None)
    fake.init_codes = [-10, -10, -10, -10]
    camera = GphotoCamera(gp_module=fake, jpeg_path="/tmp/negpy_t.jpg", settings_path="/tmp/negpy_t.json")

    with pytest.raises(GphotoError, match="could not open the camera") as e:
        camera.open()
    assert "Preview" not in str(e.value) and "Image Capture" not in str(e.value)


def test_open_never_retries_a_claim_conflict(fake, monkeypatch):
    # Whoever holds a PTP body keeps it for minutes, so retrying only delays the one message
    # that explains what happened. It must be typed, too: the camera dot reads that type.
    monkeypatch.setattr("negpy.infrastructure.capture.gphoto.time.sleep", lambda _s: None)
    fake.init_codes = [-53, -53, -53, -53]
    camera = GphotoCamera(gp_module=fake, jpeg_path="/tmp/negpy_t.jpg", settings_path="/tmp/negpy_t.json")

    with pytest.raises(CameraClaimedError):
        camera.open()
    assert fake.init_attempts == 1  # refused once, reported at once


# ---- choosing the device to open ----------------------------------------------


_IPHONE = "Apple iPhone 5 (PTP mode)"
_ENTRIES = (
    _Entry(_IPHONE, usb_vendor=0x05AC),  # a still camera to libgphoto2, but Apple's
    _Entry("Samsung Galaxy models (MTP)", device_type=1),  # an MTP phone is an audio player
    _Entry("Fuji Fujifilm X-T5", usb_vendor=0x04CB),
)
_PHONE_THEN_CAMERA = ((_IPHONE, "usb:020,004"), ("Fuji Fujifilm X-T5", "usb:020,007"))


def _camera_on(fake):
    return GphotoCamera(gp_module=fake, jpeg_path="/tmp/negpy_t.jpg", settings_path="/tmp/negpy_t.json")


def test_open_skips_a_phone_ahead_of_the_camera():
    fake = FakeGP(cameras=_PHONE_THEN_CAMERA, entries=_ENTRIES)
    camera = _camera_on(fake)

    camera.open()
    assert fake.aimed_at == ["usb:020,007"]
    camera.close()


def test_open_refuses_a_phone_alone_on_the_bus(monkeypatch):
    monkeypatch.setattr("negpy.infrastructure.capture.gphoto.time.sleep", lambda _s: None)
    fake = FakeGP(cameras=((_IPHONE, "usb:020,004"),), entries=_ENTRIES)

    with pytest.raises(GphotoError, match="cannot take photos"):
        _camera_on(fake).open()
    assert fake.init_attempts == 0 and fake.aimed_at == []


def test_open_waits_for_a_camera_that_leaves_only_a_phone_on_the_bus(monkeypatch):
    fake = FakeGP(cameras=((_IPHONE, "usb:020,004"),), entries=_ENTRIES)

    def replug(_s):
        fake._cameras = list(_PHONE_THEN_CAMERA)

    monkeypatch.setattr("negpy.infrastructure.capture.gphoto.time.sleep", replug)
    _camera_on(fake).open()
    assert fake.aimed_at == ["usb:020,007"]


def test_open_retries_at_the_address_a_returning_body_takes(monkeypatch):
    fake = FakeGP(cameras=(("Fuji Fujifilm X-T5", "usb:020,007"),), entries=_ENTRIES)
    fake.init_codes = [-7]

    def replug(_s):
        fake._cameras = [("Fuji Fujifilm X-T5", "usb:020,009")]

    monkeypatch.setattr("negpy.infrastructure.capture.gphoto.time.sleep", replug)
    _camera_on(fake).open()
    assert fake.aimed_at == ["usb:020,007", "usb:020,009"]


@pytest.mark.parametrize(
    "bus, expected",
    [
        (_PHONE_THEN_CAMERA, ["Fuji Fujifilm X-T5"]),
        ((("Samsung Galaxy models (MTP)", "usb:001,003"),), []),
        # Most camera entries lack the capture flag, so the flag must not decide.
        ((("Fuji Fujifilm X-S10", "usb:001,002"),), ["Fuji Fujifilm X-S10"]),
        ((("Brand New Body", "usb:001,002"),), ["Brand New Body"]),
    ],
)
def test_list_cameras_leaves_out_phones_only(monkeypatch, bus, expected):
    fake = FakeGP(cameras=bus, entries=(*_ENTRIES, _Entry("Fuji Fujifilm X-S10", usb_vendor=0x04CB)))
    monkeypatch.setattr("negpy.infrastructure.capture.gphoto._gp", lambda: fake)

    assert [c["model"] for c in list_cameras()] == expected


# ---- a magnifier that stops the stream ---------------------------------------


def _settings_writes(fake):
    """The writes after open's own capturetarget write."""
    return [w for w in fake.writes if w[0] != "capturetarget"]


def _wait_for(condition, what):
    import time

    for _ in range(300):
        if condition():
            return
        time.sleep(0.01)
    raise AssertionError(what)


def test_a_magnifier_that_stops_the_stream_is_switched_off_and_retired(tmp_path):
    fake = FakeGP(magnifier="canon")
    fake.magnifier_stalls = True
    reasons: list[str] = []
    camera = GphotoCamera(
        gp_module=fake,
        jpeg_path=str(tmp_path / "lv.jpg"),
        settings_path=str(tmp_path / "lv.json"),
        on_magnifier_unusable=reasons.append,
    )
    camera.start()
    _wait_for(lambda: fake.previews > 0, "the preview never started")
    camera.set_focus_magnifier_at(320, 240)
    _wait_for(lambda: reasons, "the stalled magnifier was never reported")

    assert fake.props["eoszoom"].value == "1"  # back at full frame
    before = fake.previews
    _wait_for(lambda: fake.previews > before, "the preview did not resume")
    assert camera.is_running()

    writes = len(fake.writes)
    camera.set_focus_magnifier_at(320, 240)
    assert len(fake.writes) == writes
    assert len(reasons) == 2
    camera.close()


def test_a_body_known_to_stall_never_engages_its_magnifier():
    fake = FakeGP(magnifier="canon", driver_model="Nikon DSC D3300")
    reasons: list[str] = []
    camera = GphotoCamera(gp_module=fake, on_magnifier_unusable=reasons.append)
    camera.open()
    writes = len(fake.writes)
    camera.set_focus_magnifier_at(320, 240)
    assert len(fake.writes) == writes
    assert len(reasons) == 1
    camera.close()


# ---- Bulb -------------------------------------------------------------------


def _bulb_body(fake, release="bulb"):
    """A body with a Bulb step and a USB bulb release: Sony and Nikon's toggle, or Canon's remote release."""
    fake.props["shutterspeed"].choices = ["Bulb", "1/2", "1/5", "1/10"]
    if release == "bulb":
        fake.props["bulb"] = _Widget(fake, "bulb", 0, ["0", "1"])
    elif release == "canon":
        fake.props["eosremoterelease"] = _Widget(fake, "eosremoterelease", "None", ["None", "Press Full", "Release Full"])


def _file_after_release(fake, *names):
    """The body adds its files once the shutter closes."""

    def _expose():
        fake.events.extend((FakeGP.GP_EVENT_FILE_ADDED, _Path(n)) for n in names)

    return _expose


def test_bulb_presses_and_releases_around_the_exposure(cam, fake, tmp_path):
    _bulb_body(fake)
    order = []

    def _expose():
        order.append(("expose", fake.writes[-1]))
        _file_after_release(fake, "capt0002.ARW")()

    out = cam.capture_bulb(str(tmp_path / "f.raw"), _expose, iso="100")
    cam._post_shot.join()

    assert out == str(tmp_path / "f.ARW") and (tmp_path / "f.ARW").read_bytes() == b"RAWDATA" * 3
    assert order == [("expose", ("bulb", 1))]
    assert ("shutterspeed", "Bulb") in fake.writes and ("iso", "100") in fake.writes
    assert fake.writes.index(("bulb", 1)) < fake.writes.index(("bulb", 0))
    assert fake.writes[-1] == ("shutterspeed", "1/5")  # the operator's step comes back
    assert fake.deletes == 1


def test_bulb_uses_canons_remote_release(cam, fake, tmp_path):
    _bulb_body(fake, release="canon")
    cam.capture_bulb(str(tmp_path / "f.raw"), _file_after_release(fake, "capt0002.CR3"))
    assert ("eosremoterelease", "Press Full") in fake.writes and ("eosremoterelease", "Release Full") in fake.writes


def test_bulb_by_cable_sets_bulb_and_presses_nothing(cam, fake, tmp_path):
    _bulb_body(fake)
    cam.capture_bulb(str(tmp_path / "f.raw"), _file_after_release(fake, "capt0002.ARW"), usb_release=False)
    assert ("shutterspeed", "Bulb") in fake.writes
    assert not [w for w in fake.writes if w[0] == "bulb"]


def test_bulb_by_cable_runs_on_a_body_set_to_bulb_by_hand(cam, fake, tmp_path):
    # No Bulb step over USB: a dial-set body is left as it is, and the cable opens it.
    out = cam.capture_bulb(str(tmp_path / "f.raw"), _file_after_release(fake, "capt0002.ARW"), usb_release=False)
    assert out.endswith(".ARW") and not [w for w in fake.writes if w[0] == "shutterspeed"]


def test_bulb_over_usb_refuses_a_body_without_bulb(cam, fake, tmp_path):
    ran = []
    with pytest.raises(GphotoError, match="no Bulb shutter"):
        cam.capture_bulb(str(tmp_path / "f.raw"), lambda: ran.append(1))
    assert ran == []


def test_bulb_over_usb_refuses_a_body_without_a_release(cam, fake, tmp_path):
    _bulb_body(fake, release=None)
    with pytest.raises(GphotoError, match="no bulb release"):
        cam.capture_bulb(str(tmp_path / "f.raw"), lambda: None)
    assert ("shutterspeed", "Bulb") not in fake.writes  # refused before the body leaves its step


def test_bulb_skips_and_deletes_a_jpeg_beside_the_raw(cam, fake, tmp_path):
    _bulb_body(fake)
    out = cam.capture_bulb(str(tmp_path / "f.raw"), _file_after_release(fake, "capt0002.JPG", "capt0002.ARW"))
    assert out.endswith(".ARW") and fake.deletes == 2


def test_bulb_without_a_raw_times_out(cam, fake, tmp_path, monkeypatch):
    _bulb_body(fake)
    monkeypatch.setattr("negpy.infrastructure.capture.gphoto._BULB_FILE_TIMEOUT_S", 0.0)
    with pytest.raises(GphotoError, match="no RAW"):
        cam.capture_bulb(str(tmp_path / "f.raw"), lambda: None)


def test_bulb_releases_the_button_when_the_exposure_fails(cam, fake, tmp_path):
    _bulb_body(fake)

    def _fail():
        raise RuntimeError("light unplugged")

    with pytest.raises(RuntimeError):
        cam.capture_bulb(str(tmp_path / "f.raw"), _fail)
    assert fake.writes.index(("bulb", 1)) < fake.writes.index(("bulb", 0))
    assert fake.writes[-1] == ("shutterspeed", "1/5")
    assert not cam._busy.is_set()


def test_keep_bulb_holds_bulb_for_the_next_frame_and_release_restores_it(cam, fake, tmp_path):
    _bulb_body(fake)
    cam.capture_bulb(str(tmp_path / "f1.raw"), _file_after_release(fake, "capt0002.ARW"), keep_bulb=True)
    assert fake.writes[-1] == ("bulb", 0)  # no restore yet: the body stays in Bulb
    before = len([w for w in fake.writes if w == ("shutterspeed", "Bulb")])

    cam.capture_bulb(str(tmp_path / "f2.raw"), _file_after_release(fake, "capt0003.ARW"), keep_bulb=True)
    assert len([w for w in fake.writes if w == ("shutterspeed", "Bulb")]) == before  # not written again

    cam.release_bulb()
    assert fake.writes[-1] == ("shutterspeed", "1/5")
    cam.release_bulb()  # nothing held: no write
    assert fake.writes[-1] == ("shutterspeed", "1/5")


def test_a_plain_capture_restores_a_held_bulb_first(cam, fake, tmp_path):
    _bulb_body(fake)
    cam.capture_bulb(str(tmp_path / "f1.raw"), _file_after_release(fake, "capt0002.ARW"), keep_bulb=True)
    cam._post_shot.join()
    cam.capture(str(tmp_path / "flat.ARW"))
    assert ("shutterspeed", "1/5") in fake.writes[fake.writes.index(("bulb", 0)) :]


def test_close_restores_a_held_bulb(fake, tmp_path):
    _bulb_body(fake)
    camera = GphotoCamera(gp_module=fake, jpeg_path=str(tmp_path / "l.jpg"), settings_path=str(tmp_path / "l.json"))
    camera.open()
    camera.capture_bulb(str(tmp_path / "f1.raw"), _file_after_release(fake, "capt0002.ARW"), keep_bulb=True)
    camera.close()
    assert fake.writes[-1] == ("shutterspeed", "1/5")


def test_a_failed_held_frame_restores_the_shutter(cam, fake, tmp_path):
    _bulb_body(fake)
    cam.capture_bulb(str(tmp_path / "f1.raw"), _file_after_release(fake, "capt0002.ARW"), keep_bulb=True)

    def _fail():
        raise RuntimeError("light unplugged")

    with pytest.raises(RuntimeError):
        cam.capture_bulb(str(tmp_path / "f2.raw"), _fail, keep_bulb=True)
    assert fake.writes[-1] == ("shutterspeed", "1/5")


def test_on_closed_runs_after_the_release_and_before_the_download(cam, fake, tmp_path):
    _bulb_body(fake)
    at_close = []
    cam.capture_bulb(
        str(tmp_path / "f.raw"),
        _file_after_release(fake, "capt0002.ARW"),
        on_closed=lambda: at_close.append((fake.writes[-1], fake.deletes)),
    )
    assert at_close == [(("bulb", 0), 0)]  # the button is up, and nothing is downloaded yet


def test_on_closed_does_not_run_when_the_exposure_fails(cam, fake, tmp_path):
    _bulb_body(fake)
    called = []

    def _fail():
        raise RuntimeError("light unplugged")

    with pytest.raises(RuntimeError):
        cam.capture_bulb(str(tmp_path / "f.raw"), _fail, on_closed=lambda: called.append(1))
    assert called == []


def test_a_body_that_refuses_bulb_says_to_check_the_drive_mode(cam, fake, tmp_path, monkeypatch):
    _bulb_body(fake)
    fake._settle_writes = False  # a Sony in continuous drive keeps its step, whatever is written
    clock = iter((0.0, 4.0))
    monkeypatch.setattr("negpy.infrastructure.capture.gphoto.time.monotonic", lambda: next(clock, 4.0))
    with pytest.raises(GphotoError, match="drive mode to single shooting"):
        cam.capture_bulb(str(tmp_path / "f.raw"), lambda: None)
