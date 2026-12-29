# SPDX-License-Identifier: GPL-3.0-or-later
"""PlustekBackend driving the OpticFilm 135i film loader against the pyopticfilm mock."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

import pytest

pytest.importorskip("pyopticfilm")

from negpy.infrastructure.scanners.plustek_backend import PlustekBackend, PlustekSession, _loader_area  # noqa: E402
from pyopticfilm.device.model_135i import MODEL_135I  # noqa: E402
from pyopticfilm.scanner import Scanner  # noqa: E402
from pyopticfilm.usb.device import PID_OPTICFILM_135I, VID_PLUSTEK, UsbDeviceInfo  # noqa: E402
from pyopticfilm.usb.fake import MockFilmLoaderTransport  # noqa: E402
from tests.scanners.test_plustek_backend import _BACKEND, _fake_scanner, _params, _patch_enum  # noqa: E402


def _info_135i() -> UsbDeviceInfo:
    return UsbDeviceInfo(vendor_id=VID_PLUSTEK, product_id=PID_OPTICFILM_135I, bus=6, address=2)


def _caps(monkeypatch):
    _patch_enum(monkeypatch, [_info_135i()])
    return PlustekBackend().list_devices()[0].capabilities


def test_135i_scan_ready_caps_describe_a_six_frame_feeder(monkeypatch, _loader_ready):
    caps = _caps(monkeypatch)
    assert caps.adapter_frame_capacity == 6
    assert caps.adapter_frame_control is True
    assert caps.can_eject is True
    assert caps.frame_pitch_mm == pytest.approx(MODEL_135I.frame_slot_mm()[1])
    assert caps.max_area_mm == MODEL_135I.frame_slot_mm()
    assert (caps.prescan, caps.prescan_dpi, caps.prescan_mirror_x, caps.prescan_default_crop) == (False, 0, False, None)
    assert (caps.roll_discovery, caps.strip_pass) == (False, False)
    assert (caps.max_samples, caps.button_scan) == (1, False)


def test_loader_is_not_metered_by_a_driver_that_meters_film(monkeypatch, _loader_ready):
    monkeypatch.setattr(Scanner, "meter_film_exposure", lambda *_a, **_k: 14000, raising=False)
    assert _caps(monkeypatch).auto_exposure is False
    scanner = _loader_scanner()
    with pytest.raises(RuntimeError, match="no 'ae' option"):
        _scan(monkeypatch, scanner, auto_exposure=True)
    scanner.scan.assert_not_called()


def test_loader_rejects_samples(monkeypatch, _loader_ready):
    scanner = _loader_scanner()
    with pytest.raises(RuntimeError, match="supports Samples 1"):
        _scan(monkeypatch, scanner, samples=2)
    scanner.scan.assert_not_called()


def test_flatbed_gl128_caps_keep_prescan_and_no_adapter(monkeypatch):
    _patch_enum(monkeypatch)
    caps = PlustekBackend().list_devices()[0].capabilities
    assert caps.prescan is True
    assert caps.prescan_dpi == 1200
    assert caps.adapter_frame_capacity is None
    assert caps.can_eject is False


def _loader_scanner():
    scanner = _fake_scanner()
    scanner.model = MODEL_135I
    return scanner


def _backend(monkeypatch) -> PlustekBackend:
    _patch_enum(monkeypatch, [_info_135i()])
    return PlustekBackend()


def _scan(monkeypatch, scanner, **kwargs):
    return _backend(monkeypatch)._scan_on_scanner(scanner, _params(dpi=600, **kwargs), lambda *_: None, threading.Event())


@pytest.mark.parametrize(("frame", "expected"), [(2, 1), (None, 0)])
def test_loader_frame_is_passed_zero_based(monkeypatch, _loader_ready, frame, expected):
    scanner = _loader_scanner()
    _scan(monkeypatch, scanner, frame=frame)
    assert scanner.scan.call_args.kwargs["frame"] == expected


@pytest.mark.parametrize("frame", [0, 7])
def test_loader_rejects_a_frame_past_the_holder(monkeypatch, _loader_ready, frame):
    scanner = _loader_scanner()
    with pytest.raises(RuntimeError, match="is not on the holder"):
        _scan(monkeypatch, scanner, frame=frame)
    scanner.scan.assert_not_called()


def test_flatbed_still_rejects_a_frame(monkeypatch):
    scanner = _fake_scanner()
    with pytest.raises(RuntimeError, match="no frame-selection option"):
        _backend(monkeypatch)._scan_on_scanner(scanner, _params(frame=1), lambda *_: None, threading.Event())
    scanner.scan.assert_not_called()


def test_flatbed_scan_passes_no_frame_kwarg(monkeypatch):
    scanner = _fake_scanner()
    _backend(monkeypatch)._scan_on_scanner(scanner, _params(), lambda *_: None, threading.Event())
    assert "frame" not in scanner.scan.call_args.kwargs


@pytest.mark.parametrize(
    ("window", "offset_mm", "expected"),
    [
        (None, 0.0, None),
        ((0.1, 0.2, 0.9, 0.8), 0.0, (0.1, 0.2, 0.9, 0.8)),
        (None, 10.0, (0.0, 0.25, 1.0, 1.0)),
        ((0.0, 0.0, 1.0, 1.0), 10.0, (0.0, 0.25, 1.0, 1.0)),
        ((0.0, 0.5, 1.0, 1.0), 10.0, (0.0, 0.75, 1.0, 1.0)),
        ((0.0, 0.2, 1.0, 0.8), 20.0, (0.0, 0.7, 1.0, 1.0)),
    ],
)
def test_loader_area_composes_window_and_offset(window, offset_mm, expected):
    area = _loader_area(window, offset_mm, 40.0)
    if expected is None:
        assert area is None
    else:
        assert area == pytest.approx(expected)


@dataclass
class _Recorder(MockFilmLoaderTransport):
    """Mock 135i that records every motor START."""

    starts: list[dict[int, int]] = field(default_factory=list)

    def _after_register_write(self, addr: int, value: int) -> None:
        if addr == 0x0F and value & 0xFF == 0x01:
            self.starts.append(dict(self.registers))
        super()._after_register_write(addr, value)


@dataclass
class _Rig:
    transport: _Recorder
    scanners: list[Scanner] = field(default_factory=list)
    calls: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    def count(self, name: str) -> int:
        return len(self.calls.get(name, []))


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _s: None)


@pytest.fixture
def rig(monkeypatch, tmp_path) -> _Rig:
    """One shared mock transport; every open gets a new Scanner, as every real open does."""
    transport = _Recorder()
    rig = _Rig(transport)

    def open_scanner(*_a, **_k) -> Scanner:
        scanner = Scanner.open_fake(MODEL_135I, transport, calib_cache=tmp_path / "calib.json")
        rig.scanners.append(scanner)
        return scanner

    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", open_scanner)
    for name in ("load_holder", "eject_holder", "scan", "home", "disarm_bringup_motor"):
        original = getattr(Scanner, name)

        def spy(self, *args, _name=name, _original=original, **kwargs):
            rig.calls.setdefault(_name, []).append(kwargs)
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(Scanner, name, spy)
    return rig


def _run(backend: PlustekBackend, **kwargs):
    params = _params(dpi=600, **kwargs)
    return backend.scan(_info_135i().device_id, params, lambda *_: None, threading.Event())


def test_loader_scan_returns_rgb_and_ir_from_the_mock(monkeypatch, _loader_ready, rig):
    result = _run(_backend(monkeypatch), capture_ir=True, frame=1)
    assert result.rgb.ndim == 3 and result.rgb.shape[2] == 3
    assert result.ir is not None
    assert result.dpi == 600
    assert rig.count("load_holder") == 1


def test_loader_scan_skips_flatbed_geometry_and_calibration(monkeypatch, _loader_ready, rig):
    _run(_backend(monkeypatch), frame=1)
    assert rig.calls["scan"][0].get("geometry") is None
    assert rig.count("disarm_bringup_motor") == 0


def test_loader_is_never_homed(monkeypatch, _loader_ready, rig):
    _run(_backend(monkeypatch), frame=1)
    assert rig.count("home") == 0


@pytest.mark.parametrize("held", [False, True])
def test_locked_135i_writes_no_motor_start(monkeypatch, _loader_locked, rig, held):
    backend = _backend(monkeypatch)
    with pytest.raises(RuntimeError, match="cannot scan with pyOpticfilm"):
        if held:
            backend.open_session(_info_135i().device_id)
        else:
            _run(backend, frame=1)
    assert rig.transport.starts == []
    assert rig.count("load_holder") == 0


def test_loader_backend_eject_runs_the_eject_and_returns_true(monkeypatch, _loader_ready, rig):
    assert _backend(monkeypatch).eject(_info_135i().device_id) is True
    assert rig.count("eject_holder") == 1
    assert rig.count("load_holder") == 0
    assert rig.scanners[0]._closed


def test_locked_135i_eject_returns_false_without_opening(monkeypatch, _loader_locked, rig):
    assert _backend(monkeypatch).eject(_info_135i().device_id) is False
    assert rig.scanners == []
    assert rig.count("eject_holder") == 0


def test_loader_session_eject_is_terminal_and_true(monkeypatch, _loader_ready, rig):
    backend = _backend(monkeypatch)
    session = backend.open_session(_info_135i().device_id)
    assert session.eject() is True
    assert rig.count("eject_holder") == 1
    assert rig.scanners[0]._closed
    assert backend._sessions == {}
    assert session.eject() is False
    assert rig.count("eject_holder") == 1


def test_flatbed_session_eject_closes_and_returns_false(monkeypatch):
    scanner = _fake_scanner()
    session = PlustekSession(_backend(monkeypatch), "dev", scanner)
    assert session.eject() is False
    scanner.eject_holder.assert_not_called()
    scanner.close.assert_called_once()


def test_loader_strip_preview_yields_six_tiles(monkeypatch, _loader_ready, rig):
    from negpy.infrastructure.scanners.per_frame_roll import PerFrameRollSession

    backend = _backend(monkeypatch)
    device = backend.list_devices()[0]
    session = PerFrameRollSession(backend, device, dpi=600)
    tiles = list(session.preview(range(1, session.slot_count + 1), cancel=threading.Event()))

    assert [t.slot for t in tiles] == [1, 2, 3, 4, 5, 6]
    assert all(t.error is None and t.rgb is not None for t in tiles)
    assert [c["frame"] for c in rig.calls["scan"]] == [0, 1, 2, 3, 4, 5]


_ID = _info_135i().device_id


def _cancel() -> threading.Event:
    return threading.Event()


def _session_scan(session, frame: int):
    return session.scan(_params(dpi=600, frame=frame), lambda *_: None, _cancel())


def test_session_loads_once_and_scans_two_frames(monkeypatch, _loader_ready, rig):
    session = _backend(monkeypatch).open_session(_ID)
    _session_scan(session, 1)
    _session_scan(session, 2)
    session.close()
    assert len(rig.scanners) == 1
    assert [c["frame"] for c in rig.calls["scan"]] == [0, 1]
    assert rig.count("load_holder") == 1


def test_two_separate_opens_each_load_the_holder(monkeypatch, _loader_ready, rig):
    backend = _backend(monkeypatch)
    _run(backend, frame=1)
    _run(backend, frame=2)
    assert len(rig.scanners) == 2
    assert rig.count("load_holder") == 2


def test_session_scan_after_eject_is_refused(monkeypatch, _loader_ready, rig):
    session = _backend(monkeypatch).open_session(_ID)
    session.eject()
    starts = len(rig.transport.starts)
    with pytest.raises(RuntimeError, match="is closed"):
        _session_scan(session, 1)
    assert len(rig.transport.starts) == starts


def test_scan_after_eject_with_the_holder_removed_is_refused(monkeypatch, _loader_ready, rig):
    backend = _backend(monkeypatch)
    backend.eject(_ID)
    rig.transport.holder_present = False
    starts = len(rig.transport.starts)
    with pytest.raises(RuntimeError, match="No film holder is in the loader"):
        _run(backend, frame=1)
    assert len(rig.transport.starts) == starts


def test_scan_after_eject_with_the_holder_left_in_the_slot_asks_for_a_new_insert(monkeypatch, _loader_ready, rig):
    rig.transport.eject_needs_reinsert = True  # As a real 135i: an ejected holder engages only after a new insert.
    backend = _backend(monkeypatch)
    backend.eject(_ID)
    with pytest.raises(RuntimeError, match="Pull the holder out and insert it again"):
        _run(backend, frame=1)
    assert rig.count("scan") == 0


def test_holder_absent_is_refused_without_a_move(monkeypatch, _loader_ready, rig):
    rig.transport.holder_present = False
    backend = _backend(monkeypatch)
    with pytest.raises(RuntimeError, match="No film holder is in the loader"):
        _run(backend, frame=1)
    with pytest.raises(RuntimeError, match="No film holder is in the loader"):
        backend.open_session(_ID)
    assert rig.transport.starts == []
    assert all(s._closed for s in rig.scanners)
    assert backend._sessions == {}


def test_holder_inward_is_refused_with_the_eject_hint(monkeypatch, _loader_ready, rig):
    rig.transport.at_home = False
    with pytest.raises(RuntimeError, match="Click Eject Now"):
        _run(_backend(monkeypatch), frame=1)
    assert rig.transport.starts == []
    assert rig.count("load_holder") == 0


def test_service_reports_no_media_state_for_plustek(monkeypatch, _loader_ready, rig):
    from negpy.services.scanning.service import ScannerService

    service = ScannerService()
    service._backend = _backend(monkeypatch)
    assert service.media_loaded(_ID) is None
    assert rig.scanners == []
