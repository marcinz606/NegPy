# SPDX-License-Identifier: GPL-3.0-or-later
"""In-tree PlustekBackend contract tests (no hardware required)."""

from __future__ import annotations

import ast
import sys
import threading
import types
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from negpy.infrastructure.scanners.base import ScannerUnavailable, TransientScanError
from negpy.infrastructure.scanners.params import MultiExposureMode, ScanParams
from negpy.infrastructure.scanners.result import ScanResult

pytest.importorskip("pyopticfilm")

from negpy.infrastructure.scanners.plustek_backend import PlustekBackend  # noqa: E402
from pyopticfilm.exceptions import ScanCancelled, UsbError  # noqa: E402
from pyopticfilm.image import ScanImage  # noqa: E402
from pyopticfilm.usb.device import (  # noqa: E402
    PID_OPTICFILM_8200I_SE,
    VID_PLUSTEK,
    UsbDeviceInfo,
)

_NEGPY_ROOT = Path(__file__).resolve().parents[2] / "negpy"
_ADAPTER = _NEGPY_ROOT / "infrastructure" / "scanners" / "plustek_backend.py"
_DEVICE_ID = "plustek:usb:07b3:1825:002:006"
_BACKEND = "negpy.infrastructure.scanners.plustek_backend"


def _is_driver_module(mod: str) -> bool:
    if mod == "negpy.infrastructure.scanners.plustek_backend":
        return False
    return mod.startswith("pyopticfilm")


def _collect_driver_imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name
                if _is_driver_module(mod):
                    hits.append(f"{path.relative_to(_NEGPY_ROOT.parent)}:{node.lineno}:{mod}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            mod = node.module
            if _is_driver_module(mod):
                hits.append(f"{path.relative_to(_NEGPY_ROOT.parent)}:{node.lineno}:{mod}")
    return hits


def test_only_adapter_imports_plustek_driver() -> None:
    """After extraction, only plustek_backend.py may import pyopticfilm."""
    offenders: list[str] = []
    for path in _NEGPY_ROOT.rglob("*.py"):
        rel = path.relative_to(_NEGPY_ROOT)
        if rel == Path("infrastructure/scanners/plustek_backend.py"):
            continue
        offenders.extend(_collect_driver_imports(path))
    assert offenders == [], "driver imports outside adapter:\n" + "\n".join(offenders)


def _params(**kwargs) -> ScanParams:
    base = dict(dpi=1800, depth=16, capture_ir=False, autofocus=False)
    base.update(kwargs)
    return ScanParams(**base)


def _info() -> UsbDeviceInfo:
    return UsbDeviceInfo(
        vendor_id=VID_PLUSTEK,
        product_id=PID_OPTICFILM_8200I_SE,
        bus=2,
        address=6,
    )


def _stub_pyusb(monkeypatch) -> None:
    """Satisfy PlustekBackend.__init__ when usb.core is unavailable (defense-in-depth)."""
    usb = types.ModuleType("usb")
    usb.core = types.ModuleType("usb.core")
    monkeypatch.setitem(sys.modules, "usb", usb)
    monkeypatch.setitem(sys.modules, "usb.core", usb.core)


def _patch_enum(monkeypatch, devices: list[UsbDeviceInfo] | None = None) -> None:
    _stub_pyusb(monkeypatch)
    devices = devices if devices is not None else [_info()]
    monkeypatch.setattr(f"{_BACKEND}.find_devices", lambda supported_only=True: list(devices))
    monkeypatch.setattr(f"{_BACKEND}.list_devices", lambda: list(devices))


def _fake_scanner(
    *,
    progress_steps: int = 0,
    me_fractions: list[float] | None = None,
    scan_error: Exception | None = None,
    rgb: np.ndarray | None = None,
):
    from pyopticfilm.device.model_8200i_se import MODEL_8200I_SE

    if rgb is None:
        rgb = np.zeros((8, 8, 3), dtype=np.uint16)
    image = ScanImage(rgb=rgb, dpi=1800, device_model="PLUSTEK OpticFilm 8200i SE")

    scanner = MagicMock()
    scanner.model = MODEL_8200I_SE
    scanner.asic._initialized = True
    scanner.asic.is_at_home.return_value = True

    def scan(**kwargs):
        cancel = kwargs.get("cancel")
        if cancel is not None and cancel.is_set():
            raise ScanCancelled("cancelled")
        on_status = kwargs.get("on_status")
        if on_status is not None:
            on_status("priming")
            on_status("scanning")
        progress = kwargs.get("progress")
        if progress is not None:
            if me_fractions is not None:
                for frac in me_fractions:
                    progress(frac)
            else:
                for i in range(1, progress_steps + 1):
                    progress(i / progress_steps)
        if scan_error is not None:
            raise scan_error
        out_rgb = rgb.copy()
        ir = None
        if kwargs.get("infrared"):
            ir = out_rgb[:, :, 1].copy()
        return ScanImage(
            rgb=out_rgb,
            dpi=kwargs.get("resolution", 1800),
            device_model=image.device_model,
            ir=ir,
        )

    scanner.scan.side_effect = scan
    scanner.calibrate = MagicMock(return_value=MagicMock(asic_shading=True, has_asic_blob=True))
    scanner.calibrator = MagicMock()
    scanner.calibrator.find_for_scan.return_value = None
    scanner.calibrator.ensure_colour_asic_shading = MagicMock(return_value=MagicMock(asic_shading=True, has_asic_blob=True))
    scanner._bringup_motor_armed = True
    scanner.disarm_bringup_motor = MagicMock()
    scanner.arm_bringup_motor = MagicMock()
    scanner.close = MagicMock()
    return scanner


class _FakeOpen:
    def __init__(self, scanner):
        self._scanner = scanner

    def __call__(self, *args, **kwargs):
        return self

    def __enter__(self):
        return self._scanner

    def __exit__(self, *exc):
        self._scanner.close()
        return False


def test_backend_list_devices_empty(monkeypatch):
    _patch_enum(monkeypatch, [])
    assert PlustekBackend().list_devices() == []


def test_8100_v2_caps_match_pyopticfilm_model(monkeypatch):
    """GL128 models other than the 8200i SE (e.g. 8100 V2) surface their own caps."""
    from pyopticfilm.device.model_8100_v2 import MODEL_8100_V2
    from pyopticfilm.usb.device import PID_OPTICFILM_8100_V2

    info = UsbDeviceInfo(
        vendor_id=VID_PLUSTEK,
        product_id=PID_OPTICFILM_8100_V2,
        bus=3,
        address=12,
    )
    _patch_enum(monkeypatch, [info])
    monkeypatch.setattr(f"{_BACKEND}.model_for_device", lambda *_a, **_k: MODEL_8100_V2)
    dev = PlustekBackend().list_devices()[0]
    caps = dev.capabilities
    assert caps.ir_channel is False
    assert caps.multi_exposure is True
    assert caps.max_n_passes > 1
    assert caps.prescan is True
    assert caps.prescan_mirror_x is True  # 8100 V2 inherits mirror_x from 8200i SE
    assert 1200 in caps.supported_dpi


def test_8300i_se_caps_match_pyopticfilm_model(monkeypatch):
    from pyopticfilm.device.model_8300i_se import MODEL_8300I_SE
    from pyopticfilm.usb.device import PID_OPTICFILM_8300I_SE

    info = UsbDeviceInfo(
        vendor_id=VID_PLUSTEK,
        product_id=PID_OPTICFILM_8300I_SE,
        bus=4,
        address=8,
    )
    _patch_enum(monkeypatch, [info])
    monkeypatch.setattr(f"{_BACKEND}.model_for_device", lambda *_a, **_k: MODEL_8300I_SE)
    caps = PlustekBackend().list_devices()[0].capabilities
    assert caps.ir_channel is True
    assert caps.multi_exposure is True
    assert caps.max_n_passes > 1
    assert caps.prescan is True
    assert 1200 in caps.supported_dpi


def test_7600i_v1_caps_hide_gl128_only_features(monkeypatch):
    from pyopticfilm.device.model_7600i_v1 import MODEL_7600I_V1
    from pyopticfilm.usb.device import PID_OPTICFILM_7600I

    info = UsbDeviceInfo(
        vendor_id=VID_PLUSTEK,
        product_id=PID_OPTICFILM_7600I,
        bus=5,
        address=3,
        bcd_device=0x0400,
    )
    _patch_enum(monkeypatch, [info])
    monkeypatch.setattr(f"{_BACKEND}.model_for_device", lambda *_a, **_k: MODEL_7600I_V1)
    caps = PlustekBackend().list_devices()[0].capabilities
    assert caps.ir_channel is True
    assert caps.multi_exposure is False
    assert caps.max_n_passes == 1
    assert caps.prescan is False
    assert caps.prescan_dpi == 0
    assert set(caps.supported_dpi) == {1440, 3600, 7200}


def _info_135i() -> UsbDeviceInfo:
    from pyopticfilm.usb.device import PID_OPTICFILM_135I

    return UsbDeviceInfo(vendor_id=VID_PLUSTEK, product_id=PID_OPTICFILM_135I, bus=6, address=2)


def test_locked_135i_is_listed_without_gl128_session_features(monkeypatch, _loader_locked):
    _patch_enum(monkeypatch, [_info_135i()])
    device = PlustekBackend().list_devices()[0]
    caps = device.capabilities
    assert device.model == "OpticFilm 135i"
    assert caps.prescan is False
    assert caps.prescan_dpi == 0
    assert caps.prescan_default_crop is None
    assert caps.max_n_passes == 1
    assert caps.multi_pass_dpi == ()
    assert caps.multi_exposure is False
    assert caps.button_scan is False
    assert caps.adapter_frame_capacity is None
    assert caps.adapter_frame_control is False
    assert caps.can_eject is False
    assert caps.frame_pitch_mm == 0.0


@pytest.mark.parametrize("held", [False, True])
def test_locked_135i_scan_is_refused_before_any_device_move(monkeypatch, _loader_locked, held):
    from pyopticfilm.device.select import MODEL_135I

    info = _info_135i()
    _patch_enum(monkeypatch, [info])
    scanner = _fake_scanner()
    scanner.model = MODEL_135I
    scanner.asic._initialized = False
    scanner.asic.is_at_home.return_value = False
    backend = PlustekBackend()
    with pytest.raises(RuntimeError, match="cannot scan with pyOpticfilm"):
        if held:
            monkeypatch.setattr(f"{_BACKEND}.Scanner.open", lambda *a, **k: scanner)
            backend.open_session(info.device_id)
        else:
            monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
            backend.scan(info.device_id, _params(dpi=1200), lambda *_: None, threading.Event())
    scanner.asic.init.assert_not_called()
    scanner.home.assert_not_called()
    scanner.scan.assert_not_called()
    scanner.close.assert_called()


def test_auto_exposure_is_offered_only_with_a_driver_that_meters(monkeypatch):
    from pyopticfilm.device.select import MODEL_8100_V2
    from pyopticfilm.scanner import Scanner

    from negpy.infrastructure.scanners.plustek_backend import _caps_for, _validate_params

    monkeypatch.delattr(Scanner, "meter_film_exposure", raising=False)
    assert _caps_for(MODEL_8100_V2).auto_exposure is False
    with pytest.raises(RuntimeError, match="Auto-exposure"):
        _validate_params(_params(dpi=3600, auto_exposure=True), model=MODEL_8100_V2)

    monkeypatch.setattr(Scanner, "meter_film_exposure", lambda *_a, **_k: 20000, raising=False)
    assert _caps_for(MODEL_8100_V2).auto_exposure is True
    _validate_params(_params(dpi=3600, auto_exposure=True), model=MODEL_8100_V2)


def test_7600i_v1_rejects_ir_at_unsupported_dpi():
    from negpy.infrastructure.scanners.plustek_backend import _validate_params
    from pyopticfilm.device.model_7600i_v1 import MODEL_7600I_V1

    with pytest.raises(RuntimeError, match="infrared"):
        _validate_params(_params(dpi=1440, capture_ir=True), model=MODEL_7600I_V1)


def test_7600i_v1_accepts_colour_ir_at_3600():
    from negpy.infrastructure.scanners.plustek_backend import _validate_params
    from pyopticfilm.device.model_7600i_v1 import MODEL_7600I_V1

    _validate_params(_params(dpi=3600, capture_ir=True), model=MODEL_7600I_V1)


def test_7600i_v1_rejects_multi_pass():
    from negpy.infrastructure.scanners.plustek_backend import _validate_params
    from pyopticfilm.device.model_7600i_v1 import MODEL_7600I_V1

    with pytest.raises(RuntimeError, match="Multi-Pass"):
        _validate_params(_params(dpi=3600, n_passes=3), model=MODEL_7600I_V1)


def test_backend_list_devices_maps_caps(monkeypatch):
    _patch_enum(monkeypatch)
    devices = PlustekBackend().list_devices()
    assert len(devices) == 1
    dev = devices[0]
    assert dev.id == _info().device_id
    assert "Transparency" in [str(s) for s in dev.capabilities.sources]
    assert 3600 in dev.capabilities.supported_dpi
    assert dev.capabilities.can_eject is False
    assert dev.capabilities.exposure_time_us is None
    assert dev.capabilities.ir_channel is True
    assert dev.capabilities.autofocus is False
    assert dev.capabilities.prescan is True
    assert dev.capabilities.prescan_dpi == 1200
    assert dev.capabilities.multi_exposure is True
    from negpy.infrastructure.scanners.params import MAX_N_PASSES

    assert dev.capabilities.max_n_passes == MAX_N_PASSES
    assert dev.capabilities.prescan_default_crop is not None


def test_refresh_devices_re_enumerates(monkeypatch):
    _patch_enum(monkeypatch)
    backend = PlustekBackend()
    assert backend.refresh_devices() == backend.list_devices()


def test_eject_returns_false(monkeypatch):
    _patch_enum(monkeypatch)
    assert PlustekBackend().eject(_DEVICE_ID) is False


def test_unavailable_without_pyusb(monkeypatch):
    import builtins

    monkeypatch.delitem(sys.modules, "usb", raising=False)
    monkeypatch.delitem(sys.modules, "usb.core", raising=False)

    real_import = builtins.__import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "usb.core" or name == "usb" or (name == "usb" and fromlist):
            raise ImportError("simulated missing pyusb")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ScannerUnavailable, match="pyopticfilm"):
        PlustekBackend()


def test_scan_returns_well_formed_result(monkeypatch):
    _patch_enum(monkeypatch)
    scanner = _fake_scanner(progress_steps=2)
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
    result = PlustekBackend().scan(_DEVICE_ID, _params(), lambda *_: None, threading.Event())
    assert isinstance(result, ScanResult)
    assert result.rgb.ndim == 3 and result.rgb.shape[2] == 3
    assert result.dpi == 1800
    assert result.device_model


def test_samples_2_scans_at_twice_the_dpi_and_returns_the_averaged_blocks(monkeypatch):
    _patch_enum(monkeypatch)
    blocks = np.arange(4 * 4 * 3, dtype=np.uint16).reshape(4, 4, 3) * 100
    noise = np.tile(np.array([[0, 2], [4, 6]], dtype=np.uint16), (4, 4))[:, :, None]
    scanner = _fake_scanner(rgb=np.repeat(np.repeat(blocks, 2, axis=0), 2, axis=1) + noise)
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
    result = PlustekBackend().scan(_DEVICE_ID, _params(samples=2, dpi=1800), lambda *_: None, threading.Event())
    assert scanner.scan.call_args.kwargs["resolution"] == 3600
    assert result.dpi == 1800
    np.testing.assert_array_equal(result.rgb, blocks + 3)


def test_scan_honours_pre_set_cancel(monkeypatch):
    _patch_enum(monkeypatch)
    scanner = _fake_scanner()
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(Exception, match="[Cc]ancel"):
        PlustekBackend().scan(_DEVICE_ID, _params(), lambda *_: None, cancel)


def test_progress_stays_within_unit_range(monkeypatch):
    _patch_enum(monkeypatch)
    scanner = _fake_scanner(progress_steps=4)
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
    seen: list[float] = []
    PlustekBackend().scan(
        _DEVICE_ID,
        _params(),
        lambda fraction, phase="Scanning": seen.append(fraction),
        threading.Event(),
    )
    assert seen
    assert all(0.0 <= v <= 1.0 for v in seen)


def test_transport_glitches_are_typed_transient(monkeypatch):
    _patch_enum(monkeypatch)
    scanner = _fake_scanner(scan_error=UsbError("Error during device I/O"))
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
    with pytest.raises(TransientScanError):
        PlustekBackend().scan(_DEVICE_ID, _params(), lambda *_: None, threading.Event())


def test_real_errors_are_not_transient(monkeypatch):
    _patch_enum(monkeypatch)
    scanner = _fake_scanner()
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
    with pytest.raises(Exception) as excinfo:
        PlustekBackend().scan(
            _DEVICE_ID,
            _params(frame=3),
            lambda *_: None,
            threading.Event(),
        )
    assert not isinstance(excinfo.value, TransientScanError)
    assert "frame" in str(excinfo.value).lower()


def test_capture_ir_returns_ir_plane(monkeypatch):
    _patch_enum(monkeypatch)
    scanner = _fake_scanner()
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
    result = PlustekBackend().scan(
        _DEVICE_ID,
        _params(capture_ir=True),
        lambda *_: None,
        threading.Event(),
    )
    assert result.ir is not None
    assert result.ir.ndim == 2
    assert scanner.scan.call_count == 1
    assert scanner.scan.call_args.kwargs.get("infrared") is True


def test_scan_rgb_not_mirrored(monkeypatch):
    """Guard against re-introducing NegPy-side horizontal flips."""
    _patch_enum(monkeypatch)
    rgb = np.zeros((8, 8, 3), dtype=np.uint16)
    rgb[:, 0, 0] = 1000
    rgb[:, 7, 0] = 2000
    scanner = _fake_scanner(rgb=rgb)
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
    result = PlustekBackend().scan(_DEVICE_ID, _params(), lambda *_: None, threading.Event())
    assert result.rgb[0, 0, 0] == 1000
    assert result.rgb[0, 7, 0] == 2000


def test_multi_exposure_passthrough(monkeypatch):
    _patch_enum(monkeypatch)
    scanner = _fake_scanner()
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
    PlustekBackend().scan(
        _DEVICE_ID,
        _params(multi_exposure_mode=MultiExposureMode.ADAPTIVE),
        lambda *_: None,
        threading.Event(),
    )
    assert scanner.scan.call_args.kwargs.get("multi_exposure") is True
    assert scanner.scan.call_args.kwargs.get("align_passes") is True
    assert scanner.scan.call_args.kwargs.get("n_passes") == 1


def test_colour_scan_passes_adaptive_me_mode(monkeypatch):
    _patch_enum(monkeypatch)
    scanner = _fake_scanner()
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
    PlustekBackend().scan(
        _DEVICE_ID,
        _params(multi_exposure_mode=MultiExposureMode.ADAPTIVE),
        lambda *_: None,
        threading.Event(),
    )
    assert scanner.scan.call_args.kwargs.get("multi_exposure") is True
    assert scanner.scan.call_args.kwargs.get("on_status") is not None


def test_colour_scan_passes_adaptive_long_mode(monkeypatch):
    _patch_enum(monkeypatch)
    scanner = _fake_scanner()
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
    PlustekBackend().scan(
        _DEVICE_ID,
        _params(multi_exposure_mode=MultiExposureMode.ADAPTIVE),
        lambda *_: None,
        threading.Event(),
    )
    assert scanner.scan.call_args.kwargs.get("me_long_mode") == "adaptive"


def test_fixed_me_passes_fixed_long_mode(monkeypatch):
    _patch_enum(monkeypatch)
    scanner = _fake_scanner()
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
    PlustekBackend().scan(
        _DEVICE_ID,
        _params(multi_exposure_mode=MultiExposureMode.FIXED),
        lambda *_: None,
        threading.Event(),
    )
    assert scanner.scan.call_args.kwargs.get("multi_exposure") is True
    assert scanner.scan.call_args.kwargs.get("me_long_mode") == "fixed"


@pytest.mark.parametrize("model_name", ["MODEL_8200I_SE", "MODEL_8100_V2", "MODEL_8300I_SE"])
def test_gl128_caps_offer_fixed_me(monkeypatch, model_name):
    import pyopticfilm.device.model_8100_v2 as v2
    import pyopticfilm.device.model_8200i_se as se
    import pyopticfilm.device.model_8300i_se as se3

    model = getattr({"MODEL_8200I_SE": se, "MODEL_8100_V2": v2, "MODEL_8300I_SE": se3}[model_name], model_name)
    _patch_enum(monkeypatch)
    monkeypatch.setattr(f"{_BACKEND}.model_for_device", lambda *_a, **_k: model)
    caps = PlustekBackend().list_devices()[0].capabilities
    assert caps.multi_exposure_fixed is True
    assert caps.fixed_multi_exposure_at(1800)
    assert caps.dpi_fixed is True


def test_7600i_v2_is_scan_ready_with_ir_and_adaptive_me(monkeypatch):
    from pyopticfilm.device.select import MODEL_7600I_V2, model_for_device, model_is_scan_ready
    from pyopticfilm.usb.device import PID_OPTICFILM_7600I

    assert model_for_device(PID_OPTICFILM_7600I, 0x0605) is MODEL_7600I_V2
    assert model_is_scan_ready(MODEL_7600I_V2)
    info = UsbDeviceInfo(
        vendor_id=VID_PLUSTEK,
        product_id=PID_OPTICFILM_7600I,
        bus=5,
        address=4,
        bcd_device=0x0605,
    )
    _patch_enum(monkeypatch, [info])
    device = PlustekBackend().list_devices()[0]
    caps = device.capabilities
    assert device.model == "OpticFilm 7600i (v2)"
    assert caps.ir_channel is True
    assert caps.multi_exposure is True
    assert caps.multi_exposure_fixed is False
    assert caps.max_n_passes == 1
    assert set(caps.supported_dpi) == {900, 1800, 3600, 7200}
    assert caps.dpi_fixed is True
    assert caps.multi_exposure_at(3600)


def test_7600i_v2_validates_ir_with_adaptive_me_and_rejects_fixed_and_multi_pass():
    from negpy.infrastructure.scanners.plustek_backend import _validate_params
    from pyopticfilm.device.select import MODEL_7600I_V2

    _validate_params(_params(dpi=3600, capture_ir=True, multi_exposure_mode=MultiExposureMode.ADAPTIVE), model=MODEL_7600I_V2)
    with pytest.raises(RuntimeError, match="Fixed Multi-Exposure"):
        _validate_params(_params(dpi=3600, multi_exposure_mode=MultiExposureMode.FIXED), model=MODEL_7600I_V2)
    with pytest.raises(RuntimeError, match="Multi-Pass"):
        _validate_params(_params(dpi=3600, n_passes=3), model=MODEL_7600I_V2)


def _info_8200i() -> UsbDeviceInfo:
    from pyopticfilm.usb.device import PID_OPTICFILM_8200I

    return UsbDeviceInfo(vendor_id=VID_PLUSTEK, product_id=PID_OPTICFILM_8200I, bus=7, address=3, bcd_device=0x0605)


def test_8200i_is_scan_ready_with_ir_and_adaptive_me(monkeypatch):
    """pyopticfilm 1.3.11 unlocks the GL845 8200i: the same features as the 7600i v2."""
    from negpy.infrastructure.scanners.plustek_backend import _validate_params
    from pyopticfilm.device.model_8200i import MODEL_8200I
    from pyopticfilm.device.select import model_is_scan_ready

    assert model_is_scan_ready(MODEL_8200I)
    _patch_enum(monkeypatch, [_info_8200i()])
    device = PlustekBackend().list_devices()[0]
    caps = device.capabilities
    assert device.model == "OpticFilm 8200i"
    assert caps.ir_channel is True
    assert caps.multi_exposure is True
    assert caps.multi_exposure_fixed is False
    assert caps.max_n_passes == 1
    assert caps.prescan is False
    assert set(caps.supported_dpi) == {900, 1800, 3600, 7200}
    assert caps.multi_exposure_at(3600)

    _validate_params(_params(dpi=3600, capture_ir=True, multi_exposure_mode=MultiExposureMode.ADAPTIVE), model=MODEL_8200I)
    with pytest.raises(RuntimeError, match="Fixed Multi-Exposure"):
        _validate_params(_params(dpi=3600, multi_exposure_mode=MultiExposureMode.FIXED), model=MODEL_8200I)
    with pytest.raises(RuntimeError, match="Multi-Pass"):
        _validate_params(_params(dpi=3600, n_passes=3), model=MODEL_8200I)


def test_8200i_scan_skips_gl128_geometry_and_calibration(monkeypatch):
    from pyopticfilm.device.model_8200i import MODEL_8200I

    info = _info_8200i()
    _patch_enum(monkeypatch, [info])
    scanner = _fake_scanner()
    scanner.model = MODEL_8200I
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
    PlustekBackend().scan(info.device_id, _params(dpi=1800, capture_ir=True), lambda *_: None, threading.Event())
    kwargs = scanner.scan.call_args.kwargs
    assert kwargs["geometry"] is None
    assert kwargs["infrared"] is True
    scanner.calibrator.ensure_colour_asic_shading.assert_not_called()


def test_7600i_v2_scan_skips_gl128_geometry_and_calibration(monkeypatch):
    from pyopticfilm.device.select import MODEL_7600I_V2

    _patch_enum(monkeypatch)
    scanner = _fake_scanner()
    scanner.model = MODEL_7600I_V2
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
    PlustekBackend().scan(
        _DEVICE_ID,
        _params(dpi=1800, capture_ir=True, multi_exposure_mode=MultiExposureMode.ADAPTIVE),
        lambda *_: None,
        threading.Event(),
    )
    kwargs = scanner.scan.call_args.kwargs
    assert kwargs["geometry"] is None
    assert kwargs["multi_exposure"] is True and kwargs["infrared"] is True
    assert kwargs["me_long_mode"] == "adaptive"
    scanner.calibrator.ensure_colour_asic_shading.assert_not_called()


def _info_7600i_v2() -> UsbDeviceInfo:
    from pyopticfilm.usb.device import PID_OPTICFILM_7600I

    return UsbDeviceInfo(vendor_id=VID_PLUSTEK, product_id=PID_OPTICFILM_7600I, bus=5, address=4, bcd_device=0x0605)


def _gl128_model(model_name: str):
    import pyopticfilm.device.model_8100_v2 as v2
    import pyopticfilm.device.model_8200i_se as se
    import pyopticfilm.device.model_8300i_se as se3

    return getattr({"MODEL_8200I_SE": se, "MODEL_8100_V2": v2, "MODEL_8300I_SE": se3}[model_name], model_name)


def test_7600i_v2_offers_a_prescan_crop_at_its_lowest_dpi(monkeypatch):
    _patch_enum(monkeypatch, [_info_7600i_v2()])
    caps = PlustekBackend().list_devices()[0].capabilities
    assert caps.prescan is True
    assert caps.prescan_dpi == 900 == min(caps.supported_dpi)
    # pyopticfilm takes this model's area in the same left-to-right order as its image, and the
    # Prescan is shown mirrored, so the dialog's map flips X once.
    assert caps.prescan_mirror_x is True
    assert caps.prescan_default_crop is None
    # The GL128-only modes stay off.
    assert caps.max_n_passes == 1
    assert caps.multi_pass_dpi == ()
    assert caps.multi_exposure_fixed is False


@pytest.mark.parametrize("model_name", ["MODEL_8200I_SE", "MODEL_8100_V2", "MODEL_8300I_SE"])
def test_gl128_prescan_caps_are_unchanged(monkeypatch, model_name):
    from negpy.infrastructure.scanners.params import MAX_N_PASSES
    from pyopticfilm.scan.bringup import default_frame_crop_norm

    model = _gl128_model(model_name)
    _patch_enum(monkeypatch)
    monkeypatch.setattr(f"{_BACKEND}.model_for_device", lambda *_a, **_k: model)
    caps = PlustekBackend().list_devices()[0].capabilities
    assert caps.prescan is True
    assert caps.prescan_dpi == 1200
    assert caps.prescan_mirror_x is True
    assert caps.prescan_default_crop is not None
    assert caps.prescan_default_crop == default_frame_crop_norm(model)
    assert caps.max_n_passes == MAX_N_PASSES
    assert caps.multi_exposure_fixed is True


@pytest.mark.parametrize("model_name", ["MODEL_8200I_SE", "MODEL_8100_V2", "MODEL_8300I_SE", "MODEL_7600I_V2"])
def test_prescan_crop_maps_to_the_area_pyopticfilm_expects(monkeypatch, model_name):
    """The dialog's crop-to-window map agrees with pyopticfilm's own Prescan map on every Prescan model."""
    from negpy.infrastructure.scanners.params import crop_to_scan_window
    from pyopticfilm.device.select import MODEL_7600I_V2
    from pyopticfilm.scan.bringup import image_crop_to_scan_area

    model = MODEL_7600I_V2 if model_name == "MODEL_7600I_V2" else _gl128_model(model_name)
    _patch_enum(monkeypatch)
    monkeypatch.setattr(f"{_BACKEND}.model_for_device", lambda *_a, **_k: model)
    caps = PlustekBackend().list_devices()[0].capabilities
    drawn = (0.1, 0.2, 0.4, 0.9)
    # The 7600i v2 Prescan is shown mirrored, so a rect drawn on it is the mirrored rect of the image.
    on_image = (1 - drawn[2], drawn[1], 1 - drawn[0], drawn[3]) if model_name == "MODEL_7600I_V2" else drawn
    assert crop_to_scan_window(drawn, mirror_x=caps.prescan_mirror_x) == pytest.approx(image_crop_to_scan_area(model, on_image))


def test_7600i_v2_prescan_request_scans_the_full_window_at_900_uncalibrated(monkeypatch):
    from negpy.infrastructure.scanners.plustek_backend import _validate_params
    from pyopticfilm.device.select import MODEL_7600I_V2

    info = _info_7600i_v2()
    _patch_enum(monkeypatch, [info])
    caps = PlustekBackend().list_devices()[0].capabilities
    # The params that ScanWorker.run_prescan builds.
    params = ScanParams(dpi=caps.prescan_dpi, depth=16, capture_ir=False, autofocus=False, auto_exposure=False, window=None, prescan=True)
    _validate_params(params, model=MODEL_7600I_V2)
    # The GL128 Prescan dpi is not a 7600i v2 resolution.
    with pytest.raises(RuntimeError, match="Unsupported dpi=1200"):
        _validate_params(_params(dpi=1200), model=MODEL_7600I_V2)

    scanner = _fake_scanner()
    scanner.model = MODEL_7600I_V2
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
    result = PlustekBackend().scan(info.device_id, params, lambda *_: None, threading.Event())
    kwargs = scanner.scan.call_args.kwargs
    assert kwargs["resolution"] == 900
    assert kwargs["area"] is None
    assert kwargs["geometry"] is None
    # Uncalibrated, so pyopticfilm also skips its auto-exposure pass.
    assert kwargs["apply_calib"] is False
    assert result.dpi == 900


def test_7600i_v2_prescan_flat_fields_with_a_saved_calibration(monkeypatch):
    """Uncalibrated, the preview shows the sensor's column stripes. A calibration saved by an earlier
    session removes them without a calibration pass; a final scan still measures its own."""
    from pyopticfilm.device.select import MODEL_7600I_V2

    info = _info_7600i_v2()
    _patch_enum(monkeypatch, [info])
    scanner = _fake_scanner()
    scanner.model = MODEL_7600I_V2
    scanner.calibrator.find_for_scan.return_value = MagicMock(asic_shading=False)
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
    prescan = ScanParams(dpi=900, depth=16, capture_ir=False, autofocus=False, window=None, prescan=True)

    PlustekBackend().scan(info.device_id, prescan, lambda *_: None, threading.Event())

    kwargs = scanner.scan.call_args.kwargs
    assert scanner.calibrator.cache.reuse_saved is True
    assert kwargs["apply_calib"] is True
    assert kwargs["single_pass_exposure"] == 14000  # base exposure: no auto-exposure pass
    lookup = scanner.calibrator.find_for_scan.call_args.kwargs
    assert lookup["method"] == "transparency" and lookup["geometry"].pixels == 1286

    final = _fake_scanner()
    final.model = MODEL_7600I_V2
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(final))
    PlustekBackend().scan(info.device_id, _params(dpi=900), lambda *_: None, threading.Event())
    assert final.calibrator.cache.reuse_saved is not True
    assert final.scan.call_args.kwargs["single_pass_exposure"] is None


def test_gl128_prescan_keeps_its_calibration(monkeypatch):
    _patch_enum(monkeypatch)
    scanner = _fake_scanner()
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
    PlustekBackend().scan(_DEVICE_ID, _params(dpi=1200, prescan=True), lambda *_: None, threading.Event())
    assert scanner.scan.call_args.kwargs["apply_calib"] is True
    scanner.calibrator.ensure_colour_asic_shading.assert_called_once()


@pytest.mark.parametrize("capture_ir", [False, True])
def test_7600i_v2_prescan_crop_reaches_scanner_scan_mirrored(monkeypatch, capture_ir):
    """The 7600i v2 Prescan is shown mirrored: a crop on its left scans the right of the film window."""
    from negpy.infrastructure.scanners.params import crop_to_scan_window
    from pyopticfilm.device.select import MODEL_7600I_V2
    from pyopticfilm.scan.geometry import compute_geometry

    info = _info_7600i_v2()
    _patch_enum(monkeypatch, [info])
    caps = PlustekBackend().list_devices()[0].capabilities
    drawn = (0.1, 0.2, 0.4, 0.9)
    window = crop_to_scan_window(drawn, mirror_x=caps.prescan_mirror_x)
    assert window == pytest.approx((0.6, 0.2, 0.9, 0.9))

    scanner = _fake_scanner()
    scanner.model = MODEL_7600I_V2
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
    PlustekBackend().scan(info.device_id, _params(dpi=3600, capture_ir=capture_ir, window=window), lambda *_: None, threading.Event())
    kwargs = scanner.scan.call_args.kwargs
    assert kwargs["area"] == pytest.approx(window)
    assert kwargs["geometry"] is None
    assert kwargs["infrared"] is capture_ir
    assert kwargs["apply_calib"] is True
    scanner.calibrator.ensure_colour_asic_shading.assert_not_called()

    # pyopticfilm starts that sensor window x1 of the way across the film window, counted from the
    # left. The full frame is trimmed to a multiple of 16, so measure against the window itself.
    full = compute_geometry(3600, model=MODEL_7600I_V2)
    crop = compute_geometry(3600, model=MODEL_7600I_V2, area=kwargs["area"])
    window_px = MODEL_7600I_V2.x_size_ta_mm * 3600 / 25.4
    assert crop.startx - full.startx == pytest.approx(window[0] * window_px, abs=2)
    assert crop.pixels == pytest.approx((window[2] - window[0]) * window_px, abs=16)


def test_7600i_v2_prescan_image_is_mirrored_and_its_scans_are_not(monkeypatch):
    from pyopticfilm.device.select import MODEL_7600I_V2

    info = _info_7600i_v2()
    _patch_enum(monkeypatch, [info])
    rgb = np.arange(2 * 3 * 3, dtype=np.uint16).reshape(2, 3, 3)
    scanner = _fake_scanner(rgb=rgb)
    scanner.model = MODEL_7600I_V2
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
    backend = PlustekBackend()

    prescan = backend.scan(info.device_id, _params(dpi=900, prescan=True), lambda *_: None, threading.Event())
    final = backend.scan(info.device_id, _params(dpi=900), lambda *_: None, threading.Event())

    assert np.array_equal(prescan.rgb, rgb[:, ::-1])
    assert np.array_equal(final.rgb, rgb)


def test_gl128_prescan_image_is_not_mirrored(monkeypatch):
    _patch_enum(monkeypatch)
    rgb = np.arange(2 * 3 * 3, dtype=np.uint16).reshape(2, 3, 3)
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(_fake_scanner(rgb=rgb)))

    result = PlustekBackend().scan(_DEVICE_ID, _params(dpi=1200, prescan=True), lambda *_: None, threading.Event())

    assert np.array_equal(result.rgb, rgb)


def test_n_passes_flows_through_to_scanner_scan(monkeypatch):
    _patch_enum(monkeypatch)
    scanner = _fake_scanner()
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
    PlustekBackend().scan(
        _DEVICE_ID,
        _params(n_passes=5),
        lambda *_: None,
        threading.Event(),
    )
    assert scanner.scan.call_args.kwargs.get("multi_exposure") is False
    assert scanner.scan.call_args.kwargs.get("n_passes") == 5
    assert scanner.scan.call_args.kwargs.get("align_passes") is True


def test_n_passes_upper_boundary_accepted(monkeypatch):
    """9 is the top of the valid range (10 is rejected — see
    test_n_passes_rejects_out_of_range_value) and must actually reach scanner.scan."""
    _patch_enum(monkeypatch)
    scanner = _fake_scanner()
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
    PlustekBackend().scan(
        _DEVICE_ID,
        _params(n_passes=9),
        lambda *_: None,
        threading.Event(),
    )
    assert scanner.scan.call_args.kwargs.get("n_passes") == 9


def test_adaptive_multi_pass_passes_both_axes(monkeypatch):
    """multi_exposure_mode and n_passes are independent — both reach scanner.scan together."""
    _patch_enum(monkeypatch)
    scanner = _fake_scanner()
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
    PlustekBackend().scan(
        _DEVICE_ID,
        _params(multi_exposure_mode=MultiExposureMode.ADAPTIVE, n_passes=4),
        lambda *_: None,
        threading.Event(),
    )
    assert scanner.scan.call_args.kwargs.get("multi_exposure") is True
    assert scanner.scan.call_args.kwargs.get("n_passes") == 4


def test_n_passes_rejects_out_of_range_value(monkeypatch):
    _patch_enum(monkeypatch)
    scanner = _fake_scanner()
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
    with pytest.raises(RuntimeError, match="n_passes"):
        PlustekBackend().scan(
            _DEVICE_ID,
            _params(n_passes=10),
            lambda *_: None,
            threading.Event(),
        )
    scanner.scan.assert_not_called()


def test_n_passes_rejects_below_minimum(monkeypatch):
    _patch_enum(monkeypatch)
    scanner = _fake_scanner()
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
    with pytest.raises(RuntimeError, match="n_passes"):
        PlustekBackend().scan(
            _DEVICE_ID,
            _params(n_passes=0),
            lambda *_: None,
            threading.Event(),
        )
    scanner.scan.assert_not_called()


def test_ir_and_multi_pass_together_is_rejected(monkeypatch):
    _patch_enum(monkeypatch)
    scanner = _fake_scanner()
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
    with pytest.raises(RuntimeError, match="Multi-Pass"):
        PlustekBackend().scan(
            _DEVICE_ID,
            _params(capture_ir=True, n_passes=3),
            lambda *_: None,
            threading.Event(),
        )
    scanner.scan.assert_not_called()


def test_on_status_reports_priming_then_scanning(monkeypatch):
    _patch_enum(monkeypatch)
    scanner = _fake_scanner()
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
    phases: list[str] = []

    def progress(fraction: float, phase: str = "Scanning") -> None:
        phases.append(phase)

    PlustekBackend().scan(_DEVICE_ID, _params(), progress, threading.Event())
    assert "Priming" in phases
    assert "Scanning" in phases
    priming_i = phases.index("Priming")
    assert "Scanning" in phases[priming_i + 1 :]


def test_me_scan_reports_preparing_then_long_pass(monkeypatch):
    _patch_enum(monkeypatch)
    scanner = _fake_scanner(me_fractions=[0.25, 0.5, 0.5, 0.75, 1.0])
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
    seen: list[tuple[float, str]] = []

    def progress(fraction: float, phase: str = "Scanning") -> None:
        seen.append((fraction, phase))

    PlustekBackend().scan(
        _DEVICE_ID,
        _params(multi_exposure_mode=MultiExposureMode.ADAPTIVE),
        progress,
        threading.Event(),
    )
    phases = [phase for _, phase in seen]
    assert "Preparing long exposure" in phases
    assert phases.index("Preparing long exposure") < phases.index("Merging exposures")
    assert phases.count("Scanning") >= 2


def test_me_scan_reports_merging_at_completion(monkeypatch):
    _patch_enum(monkeypatch)
    scanner = _fake_scanner(me_fractions=[1.0])
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
    phases: list[str] = []

    def progress(_fraction: float, phase: str = "Scanning") -> None:
        phases.append(phase)

    PlustekBackend().scan(
        _DEVICE_ID,
        _params(multi_exposure_mode=MultiExposureMode.ADAPTIVE),
        progress,
        threading.Event(),
    )
    assert "Merging exposures" in phases
    assert "Preparing long exposure" not in phases


@pytest.mark.parametrize("n_passes", [1, 3, 9])
def test_adaptive_multi_pass_reports_single_boundary_regardless_of_n_passes(monkeypatch, n_passes):
    """Every repeat within a slot shares one exposure, so there is exactly one
    short→long boundary no matter how many passes are stacked on each side of it."""
    _patch_enum(monkeypatch)
    fractions = [i / (2 * n_passes) for i in range(1, 2 * n_passes)] + [1.0]
    scanner = _fake_scanner(me_fractions=fractions)
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
    seen: list[tuple[float, str]] = []

    def progress(fraction: float, phase: str = "Scanning") -> None:
        seen.append((fraction, phase))

    PlustekBackend().scan(
        _DEVICE_ID,
        _params(multi_exposure_mode=MultiExposureMode.ADAPTIVE, n_passes=n_passes),
        progress,
        threading.Event(),
    )
    phases = [phase for _, phase in seen]
    assert phases.count("Preparing long exposure") == 1
    assert phases.count("Merging exposures") == 1
    assert "Preparing next exposure" not in phases


def test_multi_pass_without_me_has_no_preparing_or_merging_phases(monkeypatch):
    """Passes alone (no ME) has no exposure-change boundary and no fusion step."""
    _patch_enum(monkeypatch)
    scanner = _fake_scanner(progress_steps=5)
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
    phases: list[str] = []

    def progress(fraction: float, phase: str = "Scanning") -> None:
        phases.append(phase)

    PlustekBackend().scan(
        _DEVICE_ID,
        _params(n_passes=5),
        progress,
        threading.Event(),
    )
    assert "Preparing long exposure" not in phases
    assert "Merging exposures" not in phases


def test_non_me_scan_skips_me_progress_phases(monkeypatch):
    _patch_enum(monkeypatch)
    scanner = _fake_scanner(progress_steps=4)
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
    phases: list[str] = []

    def progress(_fraction: float, phase: str = "Scanning") -> None:
        phases.append(phase)

    PlustekBackend().scan(_DEVICE_ID, _params(), progress, threading.Event())
    assert "Preparing long exposure" not in phases
    assert "Merging exposures" not in phases


def test_cold_calib_enters_scan_clock_first(monkeypatch):
    _patch_enum(monkeypatch)
    scanner = _fake_scanner()
    order: list[str] = []
    scanner.asic.enter_scan_clock.side_effect = lambda: order.append("clock")
    scanner.calibrator.ensure_colour_asic_shading.side_effect = lambda *_a, **_k: (
        order.append("ensure") or MagicMock(asic_shading=True, has_asic_blob=True)
    )
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
    PlustekBackend().scan(_DEVICE_ID, _params(), lambda *_: None, threading.Event())
    assert order == ["clock", "ensure"]


@pytest.mark.parametrize("model_name", ["MODEL_8200I_SE", "MODEL_8100_V2", "MODEL_8300I_SE"])
def test_gl128_caps_offer_multi_modes_at_7200(monkeypatch, model_name):
    """pyopticfilm 1.3.9 runs multi-exposure and Multi-Pass at 7200 dpi on GL128 again."""
    import pyopticfilm.device.model_8100_v2 as v2
    import pyopticfilm.device.model_8200i_se as se
    import pyopticfilm.device.model_8300i_se as se3

    model = getattr({"MODEL_8200I_SE": se, "MODEL_8100_V2": v2, "MODEL_8300I_SE": se3}[model_name], model_name)
    _patch_enum(monkeypatch)
    monkeypatch.setattr(f"{_BACKEND}.model_for_device", lambda *_a, **_k: model)
    caps = PlustekBackend().list_devices()[0].capabilities
    assert 7200 in caps.multi_exposure_dpi and 3600 in caps.multi_exposure_dpi
    assert 7200 in caps.multi_pass_dpi and 3600 in caps.multi_pass_dpi
    assert caps.multi_exposure_at(7200) and caps.multi_pass_at(7200)
    assert caps.fixed_multi_exposure_at(7200)


def test_7600i_v1_caps_have_no_multi_mode_resolutions(monkeypatch):
    from pyopticfilm.device.model_7600i_v1 import MODEL_7600I_V1

    _patch_enum(monkeypatch)
    monkeypatch.setattr(f"{_BACKEND}.model_for_device", lambda *_a, **_k: MODEL_7600I_V1)
    caps = PlustekBackend().list_devices()[0].capabilities
    assert caps.multi_exposure_dpi == () and caps.multi_pass_dpi == ()


@pytest.mark.parametrize(
    "kwargs",
    [dict(multi_exposure_mode=MultiExposureMode.ADAPTIVE), dict(n_passes=3)],
)
def test_validate_follows_the_model_multi_mode_resolutions(kwargs):
    from types import SimpleNamespace

    from negpy.infrastructure.scanners.plustek_backend import _validate_params
    from pyopticfilm.device.model_8200i_se import MODEL_8200I_SE

    _validate_params(_params(dpi=7200, **kwargs), model=MODEL_8200I_SE)
    # A model whose tables leave 7200 out is still refused there.
    gated = SimpleNamespace(
        model="Gated",
        asic="GL128",
        usb_product_id=0x1825,
        resolutions_dpi=MODEL_8200I_SE.resolutions_dpi,
        bpp_color=MODEL_8200I_SE.bpp_color,
        supports_infrared=True,
        exposure_long=42000,
        multi_pass_allowed_at=lambda dpi: dpi != 7200,
    )
    with pytest.raises(RuntimeError, match="7200 dpi"):
        _validate_params(_params(dpi=7200, **kwargs), model=gated)
    _validate_params(_params(dpi=3600, **kwargs), model=gated)


def test_validate_accepts_single_pass_at_7200():
    from negpy.infrastructure.scanners.plustek_backend import _validate_params
    from pyopticfilm.device.model_8200i_se import MODEL_8200I_SE

    _validate_params(_params(dpi=7200), model=MODEL_8200I_SE)


def test_scan_ensures_colour_calib_before_scan(monkeypatch):
    _patch_enum(monkeypatch)
    scanner = _fake_scanner()
    order: list[str] = []
    scanner.calibrator.ensure_colour_asic_shading.side_effect = lambda *_a, **_k: (
        order.append("ensure") or MagicMock(asic_shading=True, has_asic_blob=True)
    )
    inner_scan = scanner.scan.side_effect

    def scan_tracked(**kwargs):
        order.append("scan")
        return inner_scan(**kwargs)

    scanner.scan.side_effect = scan_tracked
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
    PlustekBackend().scan(_DEVICE_ID, _params(), lambda *_: None, threading.Event())
    assert order[0] == "ensure"
    assert "scan" in order


def test_scan_skips_calib_when_asic_already_ready(monkeypatch):
    _patch_enum(monkeypatch)
    scanner = _fake_scanner()
    entry = MagicMock(asic_shading=True, has_asic_blob=True)
    scanner.calibrator.find_for_scan.return_value = entry
    scanner.asic.asic_shading_ready = True
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
    PlustekBackend().scan(_DEVICE_ID, _params(), lambda *_: None, threading.Event())
    scanner.calibrator.ensure_colour_asic_shading.assert_not_called()


def test_default_se_scan_passes_preview_safe_geometry(monkeypatch):
    """window=None must not use bare area=None (feed2=13704 motor-gate failure)."""
    _patch_enum(monkeypatch)
    scanner = _fake_scanner()
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
    PlustekBackend().scan(_DEVICE_ID, _params(dpi=1200), lambda *_: None, threading.Event())
    assert scanner.scan.call_count >= 1
    kwargs = scanner.scan.call_args.kwargs
    assert kwargs.get("geometry") is not None
    assert kwargs.get("area") is None
    assert kwargs["geometry"].lincnt_register == 4836
    feed2 = scanner.model.feed_to_scan_steps_for_area(kwargs["geometry"].area)
    assert feed2 == 13128


def test_explicit_window_uses_crop_geometry(monkeypatch):
    """SE crop must pass forced geometry (LINCNT-clamped), not bare area=window."""
    _patch_enum(monkeypatch)
    scanner = _fake_scanner()
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
    window = (0.1, 0.1, 0.9, 0.5)
    PlustekBackend().scan(
        _DEVICE_ID,
        _params(dpi=1200, window=window),
        lambda *_: None,
        threading.Event(),
    )
    kwargs = scanner.scan.call_args.kwargs
    assert kwargs.get("geometry") is not None
    assert kwargs.get("area") is None
    geo = kwargs["geometry"]
    assert geo.pixels % 2 == 0
    feed2 = scanner.model.feed_to_scan_steps_for_area(geo.area)
    max_lc = scanner.model.max_lincnt_for(feed2, 1200)
    assert geo.lincnt_register <= max_lc


def test_open_session_shape(monkeypatch):
    _patch_enum(monkeypatch)
    scanner = _fake_scanner()
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", lambda *a, **k: scanner)
    backend = PlustekBackend()
    session = backend.open_session(_DEVICE_ID)
    try:
        assert session.device_id == _DEVICE_ID
        for method in ("scan", "eject", "close", "__enter__", "__exit__"):
            assert callable(getattr(session, method, None))
    finally:
        session.close()


def test_session_scans_on_held_handle(monkeypatch):
    _patch_enum(monkeypatch)
    scanner = _fake_scanner()
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", lambda *a, **k: scanner)
    backend = PlustekBackend()
    with backend.open_session(_DEVICE_ID) as session:
        result = session.scan(_params(), lambda *_: None, threading.Event())
    assert isinstance(result, ScanResult)
    scanner.close.assert_called()


def test_session_close_is_idempotent(monkeypatch):
    _patch_enum(monkeypatch)
    scanner = _fake_scanner()
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", lambda *a, **k: scanner)
    backend = PlustekBackend()
    session = backend.open_session(_DEVICE_ID)
    session.close()
    session.close()


def test_session_eject_ends_the_session_and_is_idempotent(monkeypatch):
    _patch_enum(monkeypatch)
    scanner = _fake_scanner()
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", lambda *a, **k: scanner)
    backend = PlustekBackend()
    session = backend.open_session(_DEVICE_ID)
    closed_before = scanner.close.call_count
    assert session.eject() is False
    assert scanner.close.call_count == closed_before + 1
    assert session.eject() is False
    assert scanner.close.call_count == closed_before + 1
    backend.open_session(_DEVICE_ID).close()


def test_backend_scan_refuses_while_session_held(monkeypatch):
    _patch_enum(monkeypatch)
    scanner = _fake_scanner()
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", lambda *a, **k: scanner)
    backend = PlustekBackend()
    session = backend.open_session(_DEVICE_ID)
    try:
        with pytest.raises(RuntimeError, match="held"):
            backend.scan(_DEVICE_ID, _params(), lambda *_: None, threading.Event())
    finally:
        session.close()


def _button_scanner(monkeypatch, raw_value: int, *, read_error: Exception | None = None) -> MagicMock:
    scanner = _fake_scanner()

    def read_register(reg):
        if read_error is not None:
            raise read_error
        return raw_value

    scanner.asic.protocol.read_register.side_effect = read_register
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", _FakeOpen(scanner))
    return scanner


@pytest.mark.parametrize("raw,pressed", [(0xFE, False), (0xF6, True), (0xBE, True), (0xB6, True)])
def test_poll_button_register_bits(monkeypatch, raw, pressed):
    """0x31 idles at 0xFE; a press clears bit 3 (0xF6) or bit 6 (0xBE)."""
    _patch_enum(monkeypatch)
    scanner = _button_scanner(monkeypatch, raw)
    assert PlustekBackend().poll_button(_DEVICE_ID) is pressed
    scanner.asic.protocol.read_register.assert_called_once_with(0x31)


def test_poll_button_read_failure_returns_false(monkeypatch):
    _patch_enum(monkeypatch)
    _button_scanner(monkeypatch, 0xFE, read_error=UsbError("register read failed"))
    assert PlustekBackend().poll_button(_DEVICE_ID) is False


def test_poll_button_refuses_held_device_without_opening(monkeypatch):
    _patch_enum(monkeypatch)
    scanner = _fake_scanner()
    open_mock = MagicMock(side_effect=lambda *a, **k: _FakeOpen(scanner)(*a, **k))
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", open_mock)
    backend = PlustekBackend()
    backend._sessions[_DEVICE_ID] = object()
    assert backend.poll_button(_DEVICE_ID) is False
    open_mock.assert_not_called()


def test_poll_button_refuses_when_lock_held_and_stays_held(monkeypatch):
    _patch_enum(monkeypatch)
    scanner = _fake_scanner()
    open_mock = MagicMock(side_effect=lambda *a, **k: _FakeOpen(scanner)(*a, **k))
    monkeypatch.setattr(f"{_BACKEND}.Scanner.open", open_mock)
    backend = PlustekBackend()
    assert backend._usb_lock.acquire(blocking=True)
    try:
        assert backend.poll_button(_DEVICE_ID) is False
        open_mock.assert_not_called()
        assert backend._usb_lock.locked()
    finally:
        backend._usb_lock.release()


def test_poll_button_frees_lock_after_poll(monkeypatch):
    _patch_enum(monkeypatch)
    _button_scanner(monkeypatch, 0xF6)
    backend = PlustekBackend()
    assert backend.poll_button(_DEVICE_ID) is True
    assert not backend._usb_lock.locked()


def test_8100_v2_caps_report_button_scan(monkeypatch):
    from pyopticfilm.device.model_8100_v2 import MODEL_8100_V2
    from pyopticfilm.usb.device import PID_OPTICFILM_8100_V2

    info = UsbDeviceInfo(
        vendor_id=VID_PLUSTEK,
        product_id=PID_OPTICFILM_8100_V2,
        bus=6,
        address=1,
    )
    _patch_enum(monkeypatch, [info])
    monkeypatch.setattr(f"{_BACKEND}.model_for_device", lambda *_a, **_k: MODEL_8100_V2)
    caps = PlustekBackend().list_devices()[0].capabilities
    assert caps.button_scan is True


def test_7600i_v1_caps_report_no_button_scan(monkeypatch):
    from pyopticfilm.device.model_7600i_v1 import MODEL_7600I_V1
    from pyopticfilm.usb.device import PID_OPTICFILM_7600I

    info = UsbDeviceInfo(
        vendor_id=VID_PLUSTEK,
        product_id=PID_OPTICFILM_7600I,
        bus=7,
        address=2,
        bcd_device=0x0400,
    )
    _patch_enum(monkeypatch, [info])
    monkeypatch.setattr(f"{_BACKEND}.model_for_device", lambda *_a, **_k: MODEL_7600I_V1)
    caps = PlustekBackend().list_devices()[0].capabilities
    assert caps.button_scan is False
