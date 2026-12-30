"""NkscanBackend: capability projection, frame resolution, option plumbing, error typing."""

from __future__ import annotations

import dataclasses
import threading

import numpy as np
import pytest

from negpy.infrastructure.scanners.base import StripReturned, TransientScanError
from negpy.infrastructure.scanners.nkscan_backend import _crop_frame, _offset_units, _shift_frame, _stack_rgb
from negpy.infrastructure.scanners.params import FILM_TYPES, ScanMode, ScanParams
from tests.scanners import fake_nkscan
from tests.scanners.fake_nkscan import DEVICE_ID, FRAMES, FakeCapabilities, make_backend

_PARAMS = ScanParams(dpi=1000, depth=16, capture_ir=False)


def _column_top(backend, address: int) -> int:
    """The column address nearest `address`: a nudge moves a frame by full thumbnail columns."""
    columns = backend.column_addresses(DEVICE_ID)
    return int(columns[np.argmin(np.abs(columns - address))])


def _scan(backend, params=_PARAMS, progress=None):
    return backend.scan(DEVICE_ID, params, progress or (lambda *_: None), threading.Event())


# ── capabilities ──────────────────────────────────────────────────────────


def test_capabilities_project_the_dpi_ladder_and_the_optical_stop() -> None:
    backend, _ = make_backend()
    caps = backend.list_devices()[0].capabilities

    assert caps.supported_dpi == (600, 1200, 2400, 3600, 4000)
    assert caps.supported_depths == (16,)
    assert caps.sources == (ScanMode.NEGATIVE, ScanMode.POSITIVE)


def test_capabilities_announce_the_nkscan_only_controls() -> None:
    backend, _ = make_backend()
    caps = backend.list_devices()[0].capabilities

    assert caps.hw_clean and caps.roll_discovery and caps.superfine
    assert caps.max_samples == 16
    assert "135" in caps.film_formats
    assert caps.ir_channel and caps.can_eject
    # Neither is controllable through the bindings, so neither gets a control.
    assert not caps.autofocus and not caps.auto_exposure
    assert caps.exposure_time_us is None
    # The frame count is unknown until a strip is measured.
    assert caps.adapter_frame_capacity is None


def test_a_continuous_range_outside_every_stop_still_offers_a_ladder() -> None:
    backend, _ = make_backend(caps=FakeCapabilities(x_dpi_range=(20, 40), optical_dpi=40))
    assert backend.list_devices()[0].capabilities.supported_dpi[0] == 40


def test_devices_are_named_from_the_unit() -> None:
    backend, _ = make_backend()
    device = backend.list_devices()[0]
    assert device.id == DEVICE_ID
    assert (device.vendor, device.model) == ("Nikon", "LS-50")


def test_list_devices_caches_and_refresh_probes_the_open_unit() -> None:
    backend, module = make_backend()
    backend.list_devices()
    backend.list_devices()
    assert len(module.opened) == 1

    module.caps = FakeCapabilities(model="LS-5000")
    assert backend.refresh_devices()[0].model == "LS-5000"
    assert len(module.opened) == 1  # the same session reads the capabilities again


def test_a_unit_that_is_gone_is_closed() -> None:
    backend, module = make_backend()
    backend.list_devices()
    module.locations = ()

    assert backend.refresh_devices() == []
    assert module.opened[-1].closed


def test_close_closes_every_unit() -> None:
    backend, module = make_backend()
    backend.list_devices()

    backend.close()

    assert module.opened[-1].closed


def test_a_held_device_is_probed_on_its_open_session() -> None:
    """nkscan reserves an open unit, thus a second open would be refused."""
    backend, module = make_backend()
    backend.list_devices()
    with backend.open_session(DEVICE_ID):
        assert [d.id for d in backend.refresh_devices()] == [DEVICE_ID]
    assert len(module.opened) == 1


# ── frames ────────────────────────────────────────────────────────────────


def test_a_scan_with_no_frame_takes_the_first_detected_one() -> None:
    backend, module = make_backend()
    _scan(backend)
    assert module.opened[-1].scans[0]["frame"] == FRAMES[0]


def test_a_frame_index_resolves_against_the_detected_rects() -> None:
    backend, module = make_backend()
    _scan(backend, ScanParams(dpi=1000, depth=16, capture_ir=False, frame=3))
    assert module.opened[-1].scans[0]["frame"] == FRAMES[2]


def test_a_frame_past_the_detected_count_fails_rather_than_scanning_something_else() -> None:
    backend, _ = make_backend()
    with pytest.raises(RuntimeError, match="Frame 9 was not detected"):
        _scan(backend, ScanParams(dpi=1000, depth=16, capture_ir=False, frame=9))


def test_discovery_runs_once_and_is_reused_across_scans() -> None:
    backend, module = make_backend()
    _scan(backend)
    _scan(backend, ScanParams(dpi=1000, depth=16, capture_ir=False, frame=2))
    assert sum(len(s.discoveries) for s in module.opened) == 1


def test_an_eject_forgets_the_rects_because_the_film_has_moved() -> None:
    backend, _ = make_backend(with_eject=True)
    _scan(backend)
    assert backend.frames(DEVICE_ID)

    assert backend.eject(DEVICE_ID) is True
    assert backend.frames(DEVICE_ID) == []


def test_no_detected_frames_is_a_plain_failure() -> None:
    backend, _ = make_backend(frames=())
    with pytest.raises(RuntimeError, match="No frames were detected"):
        _scan(backend)


def test_the_film_format_reaches_discovery() -> None:
    backend, module = make_backend()
    _scan(backend, ScanParams(dpi=1000, depth=16, capture_ir=False, film_format="66"))
    assert module.opened[-1].discoveries == ["66"]


def test_a_film_format_change_measures_the_film_again() -> None:
    backend, module = make_backend()
    _scan(backend, ScanParams(dpi=1000, depth=16, capture_ir=False, film_format="135"))
    _scan(backend, ScanParams(dpi=1000, depth=16, capture_ir=False, film_format="66"))
    assert [d for s in module.opened for d in s.discoveries] == ["135", "66"]
    assert backend.detect_frames(DEVICE_ID, film_format="66") == len(FRAMES)
    assert [d for s in module.opened for d in s.discoveries] == ["135", "66"]


def test_an_unknown_film_format_is_refused_before_the_unit_moves() -> None:
    backend, module = make_backend()
    with pytest.raises(RuntimeError, match="Unknown film format"):
        _scan(backend, ScanParams(dpi=1000, depth=16, capture_ir=False, film_format="120"))
    assert module.opened == []


# ── geometry ──────────────────────────────────────────────────────────────


def test_offset_millimetres_become_stage_addresses() -> None:
    assert _offset_units(25.4, 4000) == 4000
    assert _offset_units(0.0, 4000) == 0


def test_a_frame_slides_along_the_feed_axis_only() -> None:
    assert _shift_frame((100, 10, 1100, 810), 50) == (150, 10, 1150, 810)


def test_a_frame_cannot_slide_before_the_stage_range() -> None:
    assert _shift_frame((100, 10, 1100, 810), -400) == (0, 10, 1000, 810)


def test_a_window_crops_inside_the_frame() -> None:
    assert _crop_frame((100, 10, 1100, 810), (0.0, 0.5, 0.5, 1.0)) == (600, 10, 1100, 410)


def test_a_degenerate_window_keeps_a_pixel() -> None:
    top, left, bottom, right = _crop_frame((100, 10, 1100, 810), (0.5, 0.5, 0.5, 0.5))
    assert bottom > top and right > left


def test_the_offset_and_the_window_both_reach_the_scan() -> None:
    backend, module = make_backend()
    _scan(
        backend,
        ScanParams(dpi=1000, depth=16, capture_ir=False, frame=1, frame_offset_mm=5.08, window=(0.0, 0.0, 1.0, 0.5)),
    )
    top, _left, bottom, _right = module.opened[-1].scans[0]["frame"]
    assert top == _column_top(backend, FRAMES[0][0] + 800)
    assert bottom - top == (FRAMES[0][2] - FRAMES[0][0]) // 2


# ── result ────────────────────────────────────────────────────────────────


def test_the_planes_come_back_as_one_rgb_array() -> None:
    backend, _ = make_backend()
    result = _scan(backend)
    assert result.rgb.shape == (8, 6, 3)
    assert result.rgb.dtype == np.uint16
    assert result.ir is None and result.ir_valid_mask is None


def test_an_ir_scan_carries_the_plane_and_names_the_scan() -> None:
    backend, _ = make_backend()
    result = _scan(backend, ScanParams(dpi=1000, depth=16, capture_ir=True))
    assert result.ir is not None and result.ir.shape == (8, 6)
    assert result.ir_valid_mask is None
    assert result.capture_info == "NegPy Coolscan scan: LS-50, negative, 1000 dpi"


def test_a_single_plane_unit_still_yields_three_channels() -> None:
    mono = {"default": np.full((4, 3), 7, np.uint16)}
    rgb = _stack_rgb(mono)
    assert rgb.shape == (4, 3, 3)
    assert (rgb[..., 0] == rgb[..., 2]).all()


def test_a_scan_with_no_planes_at_all_is_an_error() -> None:
    with pytest.raises(RuntimeError, match="no image planes"):
        _stack_rgb({})


# ── options ───────────────────────────────────────────────────────────────


def test_ice_samples_and_superfine_reach_the_scan() -> None:
    backend, module = make_backend()
    _scan(backend, ScanParams(dpi=2400, depth=16, capture_ir=False, clean=True, samples=4, superfine=True))
    asked = module.opened[-1].scans[0]
    assert asked["clean"] and not asked["infrared"] and asked["superfine"]
    assert (asked["samples"], asked["dpi"]) == (4, 2400)


def test_samples_outside_the_bound_are_refused() -> None:
    backend, module = make_backend()
    with pytest.raises(RuntimeError, match="Samples must be 1..16"):
        _scan(backend, ScanParams(dpi=1000, depth=16, capture_ir=False, samples=32))
    assert module.opened == []


def test_hardware_auto_exposure_is_refused_rather_than_ignored() -> None:
    backend, _ = make_backend()
    with pytest.raises(RuntimeError, match="meters every frame"):
        _scan(backend, ScanParams(dpi=1000, depth=16, capture_ir=False, auto_exposure=True))


def test_every_frame_leaves_autofocus_to_nkscan() -> None:
    """nkscan focuses on each frame unless it is told to hold the lens or move it."""
    backend, module = make_backend()
    for frame in (1, 2):
        _scan(backend, dataclasses.replace(_PARAMS, frame=frame))
    scans = [scan for session in module.opened for scan in session.scans]
    assert len(scans) == 2 and all(scan["focus"] in (None, "auto") for scan in scans)


def test_a_missed_focus_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    backend, _ = make_backend(focused="not_reached")
    with caplog.at_level("WARNING"):
        _scan(backend)
    assert "did not reach focus" in caplog.text


def test_the_default_autofocus_request_is_honoured_silently() -> None:
    """nkscan focuses every frame itself, so the default True is the truth, not an unmet option."""
    backend, _ = make_backend()
    assert _PARAMS.autofocus is True
    assert _scan(backend).rgb.shape[2] == 3


# ── lifetime and errors ───────────────────────────────────────────────────


def test_scans_stage_the_one_open_unit() -> None:
    backend, module = make_backend()
    _scan(backend)
    _scan(backend)
    assert len(module.opened) == 1
    session = module.opened[-1]
    assert session.staged == 2 and not session.closed


def test_a_failed_operation_closes_the_unit_and_the_next_opens_it_again() -> None:
    backend, module = make_backend()
    module.scan_error = module.ScannerError("the unit stopped answering")
    with pytest.raises(RuntimeError):
        _scan(backend)
    assert module.opened[-1].closed

    module.scan_error = None
    _scan(backend)

    assert len(module.opened) == 2 and not module.opened[-1].closed


def test_film_is_loaded_when_the_holder_is_empty() -> None:
    backend, module = make_backend(film_loaded=False)
    _scan(backend)
    assert module.opened[-1].loads == 1


def test_film_the_unit_returned_is_loaded_again_and_the_scan_stops() -> None:
    backend, module = make_backend()
    backend.detect_frames(DEVICE_ID)
    module.film_loaded = False

    staged = module.opened[-1].staged

    with pytest.raises(StripReturned) as raised:
        _scan(backend)

    assert raised.value.loaded
    assert module.opened[-1].loads == 1
    assert module.opened[-1].staged == staged
    assert not module.opened[-1].closed  # a return is no fault of the unit
    assert backend.frames(DEVICE_ID) == []


def test_a_returned_strip_the_unit_cannot_take_back_asks_for_it_again() -> None:
    backend, module = make_backend()
    backend.detect_frames(DEVICE_ID)
    module.film_loaded = False
    module.film_waiting = False
    staged = module.opened[-1].staged

    with pytest.raises(StripReturned, match="Insert it again") as raised:
        _scan(backend)

    assert not raised.value.loaded
    assert module.opened[-1].staged == staged


def test_film_reloaded_after_the_unit_returned_it_is_measured_again() -> None:
    backend, module = make_backend()
    backend.detect_frames(DEVICE_ID)
    module.film_loaded = False
    with pytest.raises(StripReturned):
        _scan(backend)
    module.film_loaded = True

    _scan(backend)

    assert module.opened[-1].discoveries == [None, None]


def test_film_ejected_by_negpy_loads_again_without_a_word() -> None:
    backend, module = make_backend(with_eject=True)
    _scan(backend)
    backend.eject(DEVICE_ID)
    module.film_loaded = False

    _scan(backend)

    assert module.opened[-1].loads == 1


def test_ejecting_a_strip_the_unit_returned_is_not_refused() -> None:
    backend, module = make_backend(with_eject=True)
    backend.detect_frames(DEVICE_ID)
    module.film_loaded = False

    assert backend.eject(DEVICE_ID) is True


def test_a_held_device_refuses_a_stateless_scan() -> None:
    backend, _ = make_backend()
    with backend.open_session(DEVICE_ID):
        with pytest.raises(RuntimeError, match="held by an open session"):
            _scan(backend)


def test_a_second_session_on_a_held_device_is_refused() -> None:
    backend, _ = make_backend()
    with backend.open_session(DEVICE_ID):
        with pytest.raises(RuntimeError, match="already held"):
            backend.open_session(DEVICE_ID)


def test_a_session_scan_reuses_the_one_hold() -> None:
    backend, module = make_backend()
    with backend.open_session(DEVICE_ID) as session:
        session.scan(_PARAMS, lambda *_: None, threading.Event())
        session.scan(_PARAMS, lambda *_: None, threading.Event())
    assert len(module.opened) == 1  # the probe opened the unit, and the hold uses it
    assert len(module.opened[-1].scans) == 2


def test_a_closed_session_refuses_scans_and_eject_is_a_noop() -> None:
    backend, _ = make_backend()
    session = backend.open_session(DEVICE_ID)
    session.close()
    with pytest.raises(RuntimeError, match="is closed"):
        session.scan(_PARAMS, lambda *_: None, threading.Event())
    assert session.eject() is False


def test_ejecting_a_session_releases_the_hold() -> None:
    backend, module = make_backend(with_eject=True)
    session = backend.open_session(DEVICE_ID)
    assert session.eject() is True
    assert module.opened[-1].ejects == 1
    assert session.eject() is False
    assert module.opened[-1].ejects == 1
    with backend.open_session(DEVICE_ID) as reopened:
        assert reopened.device_id == DEVICE_ID


def test_a_failure_to_stage_still_releases_the_unit() -> None:
    backend, module = make_backend()
    module.frames = FRAMES
    module.discover_error = fake_nkscan.MediaError("no film in the holder")
    with pytest.raises(RuntimeError, match="no film"):
        _scan(backend)
    assert module.opened[-1].closed


def test_a_transport_glitch_is_typed_transient() -> None:
    backend, _ = make_backend(scan_error=fake_nkscan.TransportError("the link dropped"))
    with pytest.raises(TransientScanError):
        _scan(backend)


def test_a_busy_unit_is_typed_transient() -> None:
    backend, _ = make_backend(scan_error=fake_nkscan.DeviceBusy("another process has it"))
    with pytest.raises(TransientScanError):
        _scan(backend)


def test_a_media_fault_is_not_transient() -> None:
    backend, _ = make_backend(scan_error=fake_nkscan.MediaError("the holder jammed"))
    with pytest.raises(RuntimeError) as excinfo:
        _scan(backend)
    assert not isinstance(excinfo.value, TransientScanError)


def test_an_unsupported_operation_names_it() -> None:
    backend, _ = make_backend(scan_error=fake_nkscan.UnsupportedError("nope", op="clean", reason="mono film"))
    with pytest.raises(RuntimeError, match="clean: mono film"):
        _scan(backend)


def test_a_cancel_from_the_progress_callback_reads_as_cancelled() -> None:
    backend, _ = make_backend(scan_error=fake_nkscan.ScanCancelled("stopped"))
    with pytest.raises(RuntimeError, match="[Cc]ancel"):
        _scan(backend)


# ── progress ──────────────────────────────────────────────────────────────


def test_progress_reports_a_fraction_and_a_phase_name() -> None:
    backend, _ = make_backend(progress_steps=4)
    seen: list[tuple[float, str]] = []
    _scan(backend, progress=lambda fraction, phase="Scanning": seen.append((fraction, phase)))

    assert ("Detecting frames" in [p for _f, p in seen]) and ("Scanning" in [p for _f, p in seen])
    assert [f for f, p in seen if p == "Scanning"] == [0.25, 0.5, 0.75, 1.0]


def test_a_cancel_mid_read_stops_the_pass() -> None:
    backend, module = make_backend(progress_steps=4)
    cancel = threading.Event()

    def progress(_fraction: float, phase: str = "Scanning") -> None:
        if phase == "Scanning":
            cancel.set()

    with pytest.raises(RuntimeError, match="[Cc]ancel"):
        backend.scan(DEVICE_ID, _PARAMS, progress, cancel)
    assert len(module.opened[-1].scans) == 1


# ── units that read one line at a time ────────────────────────────────────


def test_a_unit_with_no_fast_read_still_scans() -> None:
    """The LS-50 offers only line ordering, and says so, so the fast read is never asked for."""
    backend, module = make_backend(caps=FakeCapabilities(multi_line=False))
    result = _scan(backend)

    assert result.rgb.shape == (8, 6, 3)
    assert [s["superfine"] for s in module.opened[-1].scans] == [True]


def test_a_unit_with_a_fast_read_is_asked_for_it() -> None:
    backend, module = make_backend()
    _scan(backend)
    assert module.opened[-1].scans[-1]["superfine"] is False


def test_a_different_unsupported_operation_still_fails() -> None:
    backend, _ = make_backend(scan_error=fake_nkscan.UnsupportedError("nope", op="clean", reason="mono film"))
    with pytest.raises(RuntimeError, match="clean: mono film"):
        _scan(backend)


# ── how many frames the film carries ──────────────────────────────────────


def test_detect_frames_measures_the_loaded_film() -> None:
    backend, module = make_backend()
    assert backend.detect_frames(DEVICE_ID) == len(FRAMES)
    assert module.opened[-1].discoveries == [None]


def test_detect_frames_reuses_what_a_preview_already_measured() -> None:
    backend, module = make_backend()
    backend.detect_frames(DEVICE_ID)
    measurements = sum(len(s.discoveries) for s in module.opened)

    assert backend.detect_frames(DEVICE_ID) == len(FRAMES)
    assert sum(len(s.discoveries) for s in module.opened) == measurements


def test_detect_frames_uses_a_held_session_rather_than_opening_a_second() -> None:
    backend, module = make_backend()
    with backend.open_session(DEVICE_ID):
        held = len(module.opened)
        assert backend.detect_frames(DEVICE_ID, film_format="66") == len(FRAMES)
        assert len(module.opened) == held
        assert module.opened[-1].discoveries == ["66"]


def test_bare_film_detects_nothing() -> None:
    backend, _ = make_backend(frames=())
    assert backend.detect_frames(DEVICE_ID) == 0


# ── what the unit says it can do ──────────────────────────────────────────


def test_a_unit_that_offers_one_read_mode_offers_no_superfine_control() -> None:
    backend, _ = make_backend(caps=FakeCapabilities(multi_line=False))
    caps = backend.list_devices()[0].capabilities
    assert caps.superfine is False


def test_a_unit_that_ignores_repeated_reads_offers_no_samples_control() -> None:
    backend, _ = make_backend(caps=FakeCapabilities(max_samples=1))
    caps = backend.list_devices()[0].capabilities
    assert caps.max_samples == 1


def test_the_samples_ceiling_is_the_units_own() -> None:
    backend, _ = make_backend(caps=FakeCapabilities(max_samples=4))
    assert backend.list_devices()[0].capabilities.max_samples == 4


def test_a_unit_that_cannot_give_the_film_back_offers_no_eject() -> None:
    backend, _ = make_backend(caps=FakeCapabilities(eject=False))
    assert backend.list_devices()[0].capabilities.can_eject is False


def test_the_format_is_offered_only_where_the_holder_does_not_fix_it() -> None:
    open_choice, _ = make_backend(caps=FakeCapabilities(framing="thumbnail", film_formats=("66", "67", "69")))
    assert open_choice.list_devices()[0].capabilities.film_formats == ("66", "67", "69")

    fixed, _ = make_backend(caps=FakeCapabilities(framing="perforation", film_format="135", film_formats=()))
    assert fixed.list_devices()[0].capabilities.film_formats == ()


def test_only_a_unit_that_takes_a_thumbnail_pass_cuts_previews_from_a_strip_pass() -> None:
    for thumbnail in (True, False):
        backend, _ = make_backend(caps=FakeCapabilities(framing="published", thumbnail=thumbnail))
        assert backend.list_devices()[0].capabilities.strip_pass is thumbnail


# ── metering ──────────────────────────────────────────────────────────────


def test_the_scan_is_metered_for_the_film_its_format_and_the_measured_base() -> None:
    """nkscan picks the white balance lock for the film, so the backend does not pass one."""
    for film in ("negative", "positive", "kodachrome", "mono"):
        backend, module = make_backend()
        _scan(backend, dataclasses.replace(_PARAMS, film_type=film, capture_ir=False))
        scan = module.opened[-1].scans[-1]
        assert (scan["film"], scan["format"]) == (film, _PARAMS.film_format), film
        assert scan["base_density"] == module.base_density
        assert scan["lock_white_balance"] is None


def test_the_strip_is_measured_for_the_film() -> None:
    backend, module = make_backend()
    _scan(backend, dataclasses.replace(_PARAMS, film_type="positive", capture_ir=False))
    assert module.opened[-1].films == ["positive"]


def test_a_strip_measured_for_another_film_is_measured_again() -> None:
    backend, module = make_backend()
    backend.detect_frames(DEVICE_ID, film_format=_PARAMS.film_format, film_type="negative")
    _scan(backend, dataclasses.replace(_PARAMS, film_type="positive", capture_ir=False))
    assert module.opened[-1].films == ["negative", "positive"]


# ── what is on the film ───────────────────────────────────────────────────


def test_ir_on_black_and_white_is_refused_before_the_unit_moves() -> None:
    backend, module = make_backend()
    with pytest.raises(RuntimeError, match="B&W negative blocks infrared"):
        _scan(backend, ScanParams(dpi=1000, depth=16, capture_ir=True, film_type="mono"))
    assert module.opened == []


def test_ice_on_kodachrome_reaches_the_unit() -> None:
    backend, module = make_backend()
    _scan(backend, ScanParams(dpi=1000, depth=16, capture_ir=False, clean=True, film_type="kodachrome"))
    assert module.opened[-1].scans[-1]["clean"] is True


def test_black_and_white_still_scans_without_ir() -> None:
    backend, module = make_backend()
    _scan(backend, ScanParams(dpi=1000, depth=16, capture_ir=False, film_type="mono"))
    assert module.opened[-1].scans[0]["infrared"] is False


def test_an_unknown_film_type_is_refused() -> None:
    backend, _ = make_backend()
    with pytest.raises(RuntimeError, match="Unknown film type"):
        _scan(backend, ScanParams(dpi=1000, depth=16, capture_ir=False, film_type="tintype"))


# ── the fake against the real extension ───────────────────────────────────


def test_the_fake_capabilities_carry_what_the_extension_does() -> None:
    """The fake is the whole test suite's idea of the bindings, so it has to keep up with them.

    Every capability the backend reads is a property on the real class; one the fake invents
    would pass here and fail on hardware.
    """
    nkscan = pytest.importorskip("nkscan")
    real = set(dir(nkscan.Capabilities))
    assert {f.name for f in dataclasses.fields(FakeCapabilities)} <= real


def test_the_films_the_backend_names_are_films_the_extension_knows() -> None:
    nkscan = pytest.importorskip("nkscan")
    for film in FILM_TYPES:
        nkscan.Capabilities.locks_white_balance(film)  # raises for a film it does not know


def test_a_per_frame_offset_slides_only_the_feed_axis_of_the_frame_asked_for() -> None:
    """The rect moves by the dialled distance on the feed axis only."""
    shift = round(0.7 * 4000 / 25.4)  # 0.7 mm at the fake's optical dpi
    for frame, offset_mm in ((3, 0.0), (3, 0.7), (3, -0.7), (1, 0.7)):
        backend, module = make_backend(strip_slack=20)  # room on the strip pass for the nudge
        _scan(backend, dataclasses.replace(_PARAMS, frame=frame, frame_offset_mm=offset_mm))

        rect = module.opened[-1].scans[-1]["frame"]
        detected = FRAMES[frame - 1]
        expected = _column_top(backend, detected[0] + round(offset_mm / 0.7 * shift)) - detected[0] if offset_mm else 0
        assert rect[0] - detected[0] == expected
        assert rect[2] - detected[2] == expected
        assert (rect[1], rect[3]) == (detected[1], detected[3])  # across-film edges untouched
        assert rect[2] - rect[0] == detected[2] - detected[0]  # the frame keeps its length


def test_the_scan_logs_the_detected_and_the_shifted_rect(caplog) -> None:
    """Which rect a frame was actually scanned at has to be readable without the file."""
    import logging

    backend, _module = make_backend()
    with caplog.at_level(logging.INFO):
        _scan(backend, dataclasses.replace(_PARAMS, frame=2, frame_offset_mm=1.0))

    assert "detected (10742, 0, 16410, 3945)" in caplog.text
    assert "+1.00 mm" in caplog.text


# ── exposure lock ─────────────────────────────────────────────────────────


def _meter(backend, params=_PARAMS):
    return backend.meter(DEVICE_ID, params, lambda *_: None, threading.Event())


def test_the_backend_offers_an_exposure_lock() -> None:
    backend, _ = make_backend()
    assert backend.list_devices()[0].capabilities.exposure_lock


def test_locked_exposures_reach_the_scan_and_skip_metering() -> None:
    backend, module = make_backend()
    locked = {"red": 5, "green": 6, "blue": 7}
    _scan(backend, dataclasses.replace(_PARAMS, exposures=locked))
    assert module.opened[-1].scans[-1]["exposures"] == locked


def test_a_scan_reports_the_exposures_it_ran_at() -> None:
    backend, _ = make_backend()
    assert _scan(backend).exposures == {"red": 1, "green": 2, "blue": 3}


def test_metering_reads_the_whole_detected_frame_with_its_offset_but_not_the_window() -> None:
    backend, module = make_backend()
    params = dataclasses.replace(_PARAMS, frame=2, frame_offset_mm=1.0, window=(0.1, 0.1, 0.9, 0.9))

    exposures = _meter(backend, params)

    session = module.opened[-1]
    assert session.meters == [
        {
            "frame": _shift_frame(FRAMES[1], _column_top(backend, FRAMES[1][0] + _offset_units(1.0, 4000)) - FRAMES[1][0]),
            "infrared": True,
            "film": _PARAMS.film_type,
            "format": _PARAMS.film_format,
            "base_density": module.base_density,
            "lock_white_balance": None,
        }
    ]
    assert session.scans == []
    assert exposures == {"red": 11, "green": 22, "blue": 33, "infrared": 44}
    assert not session.closed


def test_a_short_pass_is_a_transient_error_so_the_scan_is_retried() -> None:
    backend, module = make_backend()
    backend.detect_frames(DEVICE_ID)
    module.short_pass = True
    with pytest.raises(TransientScanError, match="pass ended early: 0 blocks"):
        _scan(backend)


def test_a_short_thumbnail_pass_caches_no_frames() -> None:
    backend, _ = make_backend(short_pass=True)
    with pytest.raises(TransientScanError, match="thumbnail"):
        backend.detect_frames(DEVICE_ID)
    assert backend.frames(DEVICE_ID) == []


def test_a_held_device_refuses_a_stateless_meter() -> None:
    backend, _ = make_backend()
    with backend.open_session(DEVICE_ID):
        with pytest.raises(RuntimeError, match="held"):
            _meter(backend)


# ── analog gain ───────────────────────────────────────────────────────────


def test_deband_reaches_the_scan_and_shows_only_where_the_rows_scan_together() -> None:
    backend, module = make_backend()
    assert backend.list_devices()[0].capabilities.deband is bool(module.caps.multi_line)
    for deband in (True, False):
        _scan(backend, dataclasses.replace(_PARAMS, deband=deband))
        assert module.opened[-1].scans[-1]["deband"] is deband


def test_a_missing_film_format_says_what_to_do() -> None:
    backend, module = make_backend()
    module.scan_error = module.UnsupportedError("x", op="film format", reason="this holder does not fix it (try: 645, 66)")
    with pytest.raises(RuntimeError, match="Set Film format") as caught:
        _scan(backend)
    assert "645" not in str(caught.value)


def test_the_backend_offers_analog_gain() -> None:
    backend, _ = make_backend()
    assert backend.list_devices()[0].capabilities.analog_gain


def test_no_analog_gain_leaves_the_metering_to_the_scan() -> None:
    backend, module = make_backend()
    _scan(backend)
    session = module.opened[-1]
    assert session.meters == [] and session.scans[-1]["exposures"] is None


def test_analog_gain_scales_the_metered_exposures_per_channel() -> None:
    backend, module = make_backend()
    _scan(backend, dataclasses.replace(_PARAMS, capture_ir=True, analog_gain_ev=1.0, channel_gain_ev=(1.0, 0.0, -1.0)))
    session = module.opened[-1]
    assert [m["infrared"] for m in session.meters] == [True]
    # The fake meters 11/22/33/44; infrared keeps its own exposure.
    assert session.scans[-1]["exposures"] == {"red": 44, "green": 44, "blue": 33, "infrared": 44}


def test_analog_gain_applies_on_top_of_a_locked_exposure() -> None:
    backend, module = make_backend()
    locked = {"red": 100, "green": 100, "blue": 100}
    _scan(backend, dataclasses.replace(_PARAMS, exposures=locked, channel_gain_ev=(0.5, 0.0, 0.0)))
    session = module.opened[-1]
    assert session.meters == []
    assert session.scans[-1]["exposures"] == {"red": 141, "green": 100, "blue": 100}


def test_analog_gain_outside_the_range_is_refused_before_the_unit_moves() -> None:
    backend, module = make_backend()
    with pytest.raises(RuntimeError, match="Analog Gain must be"):
        _scan(backend, dataclasses.replace(_PARAMS, channel_gain_ev=(2.5, 0.0, 0.0)))
    assert module.opened == []


def test_a_load_that_fails_still_leaves_the_return_to_report() -> None:
    backend, module = make_backend()
    backend.detect_frames(DEVICE_ID)
    module.film_loaded = False
    module.load_error = fake_nkscan.TransientError("usb glitch")

    with pytest.raises(TransientScanError):
        _scan(backend)
    module.load_error = None

    with pytest.raises(StripReturned):
        _scan(backend)


def test_ejecting_a_strip_the_unit_already_returned_counts_as_ejected() -> None:
    backend, module = make_backend()
    backend.detect_frames(DEVICE_ID)
    module.film_loaded = False
    module.film_waiting = False

    assert backend.eject(DEVICE_ID) is True
    assert module.opened[-1].ejects == 0

    module.film_loaded = True
    _scan(backend)  # settled by the eject: nothing left to report


def test_an_eject_that_does_nothing_leaves_the_return_to_report() -> None:
    backend, module = make_backend(with_eject=False)
    backend.detect_frames(DEVICE_ID)
    module.film_loaded = False  # the strip waits in the adapter

    assert backend.eject(DEVICE_ID) is False

    with pytest.raises(StripReturned):
        _scan(backend)


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch) -> _Clock:
    from negpy.infrastructure.scanners import nkscan_backend

    fake = _Clock()
    monkeypatch.setattr(nkscan_backend.time, "monotonic", fake)
    return fake


def test_a_long_idle_counts_as_a_return_though_the_strip_reads_as_loaded(clock) -> None:
    from negpy.infrastructure.scanners.nkscan_backend import _IDLE_RETURN_S

    backend, module = make_backend()
    backend.detect_frames(DEVICE_ID)
    clock.now += _IDLE_RETURN_S
    staged = module.opened[-1].staged

    with pytest.raises(StripReturned) as raised:
        _scan(backend)

    assert raised.value.loaded
    assert module.opened[-1].staged == staged
    _scan(backend)
    assert module.opened[-1].discoveries == [None, None]  # measured again


def test_a_short_idle_keeps_the_measured_strip(clock) -> None:
    from negpy.infrastructure.scanners.nkscan_backend import _IDLE_RETURN_S

    backend, module = make_backend()
    backend.detect_frames(DEVICE_ID)
    clock.now += _IDLE_RETURN_S - 1

    _scan(backend)

    assert module.opened[-1].discoveries == [None]


def test_each_contact_starts_the_idle_clock_again(clock) -> None:
    from negpy.infrastructure.scanners.nkscan_backend import _IDLE_RETURN_S

    backend, module = make_backend()
    backend.detect_frames(DEVICE_ID)
    clock.now += _IDLE_RETURN_S - 1
    _scan(backend)
    clock.now += _IDLE_RETURN_S - 1

    _scan(backend)

    assert module.opened[-1].discoveries == [None]


def test_a_long_idle_with_nothing_measured_is_not_a_return(clock) -> None:
    from negpy.infrastructure.scanners.nkscan_backend import _IDLE_RETURN_S

    backend, _ = make_backend()
    clock.now += _IDLE_RETURN_S * 2

    _scan(backend)


def test_a_holder_with_its_own_frame_table_keeps_the_plain_reload() -> None:
    backend, module = make_backend(caps=FakeCapabilities(framing="published"))
    backend.detect_frames(DEVICE_ID)
    module.film_loaded = False
    staged = module.opened[-1].staged

    _scan(backend)

    assert module.opened[-1].loads == 1
    assert module.opened[-1].staged == staged + 1


def test_a_long_idle_is_no_return_on_a_holder_with_its_own_frame_table(clock) -> None:
    from negpy.infrastructure.scanners.nkscan_backend import _IDLE_RETURN_S

    backend, module = make_backend(caps=FakeCapabilities(framing="published"))
    backend.detect_frames(DEVICE_ID)
    clock.now += _IDLE_RETURN_S * 2

    _scan(backend)

    assert module.opened[-1].discoveries == [None]


def test_a_nudge_is_held_on_the_strip_pass() -> None:
    """The scan lands where the preview showed: both clamp a nudge to the strip pass."""
    backend, module = make_backend(strip_slack=0)  # the last frame ends where the pass ends
    _scan(backend, dataclasses.replace(_PARAMS, frame=3, frame_offset_mm=5.0))
    assert module.opened[-1].scans[-1]["frame"] == FRAMES[2]


def test_ice_without_ir_keeps_no_infrared_plane() -> None:
    """ICE reads the infrared plane to clean the frame, but the scan asked for no IR file."""
    backend, module = make_backend()
    result = _scan(backend, dataclasses.replace(_PARAMS, capture_ir=False, clean=True))
    assert module.opened[-1].scans[-1]["clean"] is True
    assert result.ir is None and result.ir_valid_mask is None
    assert result.capture_info is None  # a cleaned scan is not cleaned again


def test_ir_and_ice_together_are_refused_before_the_unit_moves() -> None:
    backend, module = make_backend()
    with pytest.raises(RuntimeError, match="IR and ICE cannot be used together"):
        _scan(backend, dataclasses.replace(_PARAMS, capture_ir=True, clean=True))
    assert module.opened == []


# ── film poll ─────────────────────────────────────────────────────────────


def test_the_film_poll_asks_the_open_unit() -> None:
    backend, module = make_backend()
    backend.list_devices()

    assert backend.media_loaded(DEVICE_ID) is True
    module.film_loaded = False
    assert backend.media_loaded(DEVICE_ID) is False
    assert len(module.opened) == 1


def test_film_that_went_out_drops_its_frames() -> None:
    backend, module = make_backend()
    backend.detect_frames(DEVICE_ID)
    module.film_loaded = False

    backend.media_loaded(DEVICE_ID)

    assert backend.frames(DEVICE_ID) == []
    assert backend.strip_pass(DEVICE_ID) is None


def test_the_white_balance_lock_reaches_the_metering_and_the_scan() -> None:
    backend, module = make_backend()
    assert backend.list_devices()[0].capabilities.white_balance_lock
    _meter(backend, dataclasses.replace(_PARAMS, lock_white_balance=False))
    _scan(backend, dataclasses.replace(_PARAMS, lock_white_balance=True))
    assert module.opened[-1].meters[-1]["lock_white_balance"] is False
    assert module.opened[-1].scans[-1]["lock_white_balance"] is True


def test_every_format_nkscan_takes_has_a_name() -> None:
    from negpy.infrastructure.scanners.params import film_format_label

    assert all(film_format_label(f) != f for f in ("135", "half", "66", "67", "69"))


def test_calibrate_runs_with_nothing_loaded_and_refuses_with_film() -> None:
    backend, module = make_backend()
    assert backend.list_devices()[0].capabilities.calibrate
    module.film_loaded = module.film_waiting = False
    backend.calibrate(DEVICE_ID)
    assert module.opened[-1].calibrations == 1
    module.film_loaded = module.film_waiting = True
    with pytest.raises(RuntimeError):
        backend.calibrate(DEVICE_ID)


# ── adapters that hold one slide ──────────────────────────────────────────


@pytest.mark.parametrize(
    ("caps", "fixed_gate"),
    [
        (FakeCapabilities(framing="address", thumbnail=False, max_frames=1, eject=False), True),  # MA-21
        (FakeCapabilities(framing="address", thumbnail=False, max_frames=1, eject=True), True),  # SF-210
        (FakeCapabilities(framing="address", thumbnail=False, max_frames=40, eject=True), False),  # IA-20
        (FakeCapabilities(framing="address", thumbnail=False, max_frames=0, eject=True), False),  # count not known
        (FakeCapabilities(framing="perforation", max_frames=6), False),  # SA-21
        (FakeCapabilities(framing="published", max_frames=1), False),  # an FH holder
    ],
)
def test_only_a_one_slide_adapter_is_not_a_strip(caps, fixed_gate) -> None:
    backend, _ = make_backend(caps=caps)
    got = backend.list_devices()[0].capabilities
    assert (got.fixed_gate, got.roll_discovery) == (fixed_gate, not fixed_gate)
