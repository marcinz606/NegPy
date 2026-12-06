"""Per-line multi-sample on SANE devices: avision's boolean `multi-sample` and coolscan's
`samples-per-scan` count both reach the Samples control and the device."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest

from negpy.infrastructure.scanners.params import ScanParams
from negpy.infrastructure.scanners.sane_backend import SaneBackend, _caps_from_options, _detect_max_samples

_AVISION_ID = "avision:libusb:001:013"
_COOLSCAN_ID = "coolscan3:usb:libusb:001:004"


@dataclass
class FakeOption:
    constraint: Any = None
    desc: str = ""
    unit: Any = None
    active: bool = True
    settable: bool = True

    def is_active(self) -> bool:
        return self.active

    def is_settable(self) -> bool:
        return self.settable


def _base_opts() -> dict[str, FakeOption]:
    return {
        "depth": FakeOption(constraint=[8, 16]),
        "mode": FakeOption(constraint=["Color"]),
        "resolution": FakeOption(constraint=[800, 1600, 3200]),
        "tl_x": FakeOption(constraint=(0.0, 36.0, 0.0), unit=3),
        "tl_y": FakeOption(constraint=(0.0, 24.0, 0.0), unit=3),
        "br_x": FakeOption(constraint=(0.0, 36.0, 0.0), unit=3),
        "br_y": FakeOption(constraint=(0.0, 24.0, 0.0), unit=3),
    }


def _avision_opts(active: bool = True) -> dict[str, FakeOption]:
    return {**_base_opts(), "multi_sample": FakeOption(active=active)}


def _coolscan_opts() -> dict[str, FakeOption]:
    return {**_base_opts(), "samples_per_scan": FakeOption(constraint=(1, 16, 1))}


class FakeDev:
    _INTERNAL = ("opt_map", "writes")

    def __init__(self, opts: dict[str, FakeOption]) -> None:
        object.__setattr__(self, "opt_map", opts)
        object.__setattr__(self, "writes", [])

    @property
    def opt(self) -> dict[str, FakeOption]:
        return self.opt_map

    def __setattr__(self, name: str, value: Any) -> None:
        if name not in self.opt_map:
            raise AttributeError(f"No such SANE option: {name}")
        self.writes.append((name, value))

    def start(self) -> None:
        pass

    def get_parameters(self):
        return ("color", 1, (4, 4), 8, 12)

    def arr_snap(self, progress=None) -> np.ndarray:
        return np.zeros((4, 4, 3), dtype=np.uint8)

    def cancel(self) -> None:
        pass

    def close(self) -> None:
        pass


@dataclass
class FakeSaneModule:
    dev: FakeDev
    device_id: str
    opened: list[str] = field(default_factory=list)

    def init(self) -> None:
        pass

    def open(self, device_id: str) -> FakeDev:
        self.opened.append(device_id)
        return self.dev

    def get_devices(self) -> list[tuple[str, str, str]]:
        return [(self.device_id, "Vendor", "Film scanner")]


def _run_scan(dev: FakeDev, device_id: str, samples: int) -> None:
    backend = SaneBackend.__new__(SaneBackend)
    backend._sane = FakeSaneModule(dev, device_id)
    backend._sane_initialized = True
    backend._devices_cache = None
    backend._id_remap = {}
    backend._active_sessions = {}
    backend._session_lock = threading.Lock()
    backend.scan(device_id, ScanParams(dpi=800, depth=8, capture_ir=False, samples=samples), None, threading.Event())


def _scan(opts: dict[str, FakeOption], device_id: str, samples: int) -> FakeDev:
    dev = FakeDev(opts)
    _run_scan(dev, device_id, samples)
    return dev


class TestDetectMaxSamples:
    def test_boolean_option_allows_two(self) -> None:
        assert _detect_max_samples(_avision_opts()) == 2

    def test_count_option_allows_its_range_max(self) -> None:
        assert _detect_max_samples(_coolscan_opts()) == 16

    def test_dashed_name_is_found(self) -> None:
        assert _detect_max_samples({"multi-sample": FakeOption()}) == 2

    def test_inactive_option_allows_one(self) -> None:
        assert _detect_max_samples(_avision_opts(active=False)) == 1

    def test_no_option_allows_one(self) -> None:
        assert _detect_max_samples(_base_opts()) == 1

    def test_capabilities_carry_it(self) -> None:
        assert _caps_from_options(_avision_opts(), _AVISION_ID).max_samples == 2


class TestScanWritesSamples:
    def test_avision_two_samples_sets_the_boolean(self) -> None:
        assert ("multi_sample", True) in _scan(_avision_opts(), _AVISION_ID, 2).writes

    def test_avision_one_sample_clears_the_boolean(self) -> None:
        assert ("multi_sample", False) in _scan(_avision_opts(), _AVISION_ID, 1).writes

    def test_coolscan_count_is_written(self) -> None:
        assert ("samples_per_scan", 4) in _scan(_coolscan_opts(), _COOLSCAN_ID, 4).writes

    def test_device_without_the_option_gets_no_write(self) -> None:
        names = [name for name, _ in _scan(_base_opts(), _AVISION_ID, 1).writes]
        assert "multi_sample" not in names and "samples_per_scan" not in names

    def test_count_above_the_device_limit_fails_unwritten(self) -> None:
        dev = FakeDev(_avision_opts())
        with pytest.raises(RuntimeError, match="Samples must be 1..2, not 4"):
            _run_scan(dev, _AVISION_ID, 4)
        assert "multi_sample" not in [name for name, _ in dev.writes]
