"""A stand-in for the nkscan extension module, so the backend is testable without hardware.

The real module is a compiled PyO3 extension. `NkscanBackend` keeps it on `self._nk` for
exactly this reason: `make_backend` builds the backend without running its import.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Any, Callable
from unittest import mock

import numpy as np

from negpy.infrastructure.scanners.nkscan_backend import NkscanBackend

DEVICE_ID = "usb:1-3.2"
# Rects an LS-50 measured on a real 135 strip: 4000 addresses to the inch, so a frame is
# 5668 tall by 3945 across, and the pitch between them is a little over its height.
FRAMES = ((4387, 0, 10055, 3945), (10742, 0, 16410, 3945), (17753, 0, 23421, 3945))


class ScannerError(RuntimeError): ...


class TransientError(ScannerError): ...


class TransportError(TransientError): ...


class DeviceBusy(TransientError): ...


class DeviceNotFound(ScannerError): ...


class MediaError(ScannerError): ...


class ScanCancelled(ScannerError): ...


class UnsupportedError(ScannerError):
    def __init__(self, message: str, op: str = "scan", reason: str = "not offered") -> None:
        super().__init__(message)
        self.op = op
        self.reason = reason


# What the real Capabilities.locks_white_balance answers: only a colour negative is metered
# per channel, and the binding refuses a film it does not know.
_LOCKED_FILMS = {"negative": False, "mono": True, "monochrome": True, "positive": True, "slide": True, "kodachrome": True}


@dataclass(frozen=True)
class FakeCapabilities:
    vendor: str = "Nikon"
    product: str = "LS-50 ED"
    revision: str = "1.00"
    model: str | None = "LS-50"
    x_dpi_range: tuple[int, int] = (500, 4000)
    y_dpi_range: tuple[int, int] = (500, 4000)
    optical_dpi: int = 4000
    max_frames: int = 6
    thumbnail_dpi: tuple[int, int] = (250, 250)
    focus_range: tuple[int, int] = (0, 255)
    max_samples: int = 16
    framing: str = "thumbnail"
    thumbnail: bool = True
    film_format: str | None = None
    film_formats: tuple[str, ...] = ("135", "half", "IX240", "16")
    multi_line: bool = True
    eject: bool = True
    autofocus: bool = True
    hardware_metering: bool = False
    interleavings: tuple[str, ...] = ("LINE_WITHOUT_DISTANCE", "MULTILINE_SIMULTANEOUS")

    @staticmethod
    def locks_white_balance(film: str) -> bool:
        try:
            return _LOCKED_FILMS[film.lower()]
        except KeyError:
            raise RuntimeError(f"unknown film type {film!r}") from None


@dataclass(frozen=True)
class FakeDevice:
    location: str
    name: str = "LS-50"


@dataclass(frozen=True)
class FakeDiscovery:
    frames: list[tuple[int, int, int, int]]
    thumbnail: dict[str, np.ndarray] | None = None
    addresses_per_column: float | None = None
    column_addresses: list[int] | None = None
    thumbnail_complete: bool | None = None
    thumbnail_blocks: int | None = None
    base_density: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class FakeScanResult:
    colors: dict[str, np.ndarray]
    ir: np.ndarray | None
    dpi: int
    rows: int
    cols: int
    exposures: dict[str, int]
    cleaned: int | None
    focused: str = "focused"
    focus_position: int | None = 210
    complete: bool = True
    blocks: int = 1


@dataclass
class FakeNkscanModule:
    """Every knob a scenario needs, and a record of what the backend asked for."""

    locations: tuple[str, ...] = (DEVICE_ID,)
    frames: tuple[tuple[int, int, int, int], ...] = FRAMES
    caps: FakeCapabilities = field(default_factory=FakeCapabilities)
    film_loaded: bool = True  # the unit's own state, which every session reads
    film_waiting: bool = True  # what load() finds in the adapter
    load_error: Exception | None = None
    with_eject: bool = False
    progress_steps: int = 0
    rows: int = 8
    cols: int = 6
    thumbnail: bool = True
    strip_slack: int = 4  # columns past the last frame; negative pushes frames off the pass
    # Not the caps' 4000 / 250, as on a real pass.
    addresses_per_column: float = 16.3
    base_density: tuple[float, float, float] = (0.42, 0.74, 0.88)
    scan_error: Exception | None = None
    short_pass: bool = False  # the next pass, thumbnail or frame, stops before its last block
    focused: str = "focused"  # what autofocus reports
    discover_error: Exception | None = None
    open_error: Exception | None = None
    probe_error: Exception | None = None
    opened: list[Any] = field(default_factory=list)

    def __post_init__(self) -> None:
        module = self

        class Session(FakeSession):
            _module = module

        self.Session = Session
        self.Capabilities = FakeCapabilities
        for name in (
            "ScannerError",
            "TransientError",
            "TransportError",
            "DeviceBusy",
            "DeviceNotFound",
            "MediaError",
            "ScanCancelled",
            "UnsupportedError",
        ):
            setattr(self, name, globals()[name])

    def list_devices(self) -> list[FakeDevice]:
        return [FakeDevice(location=loc) for loc in self.locations]

    def strip_pass(self) -> dict[str, np.ndarray] | None:
        """The whole-strip pass. Each frame's band holds its slot number, so a tile shows where it was cut."""
        if not self.thumbnail or not self.frames:
            return None
        scale = self.addresses_per_column
        cols = round(max(f[2] for f in self.frames) / scale) + self.strip_slack
        plane = np.zeros((self.rows, cols), np.uint16)
        for slot, (top, _l, bottom, _r) in enumerate(self.frames, 1):
            plane[:, round(top / scale) : round(bottom / scale)] = slot
        return {c: plane.copy() for c in ("red", "green", "blue")}

    @property
    def sessions(self) -> list[Any]:
        return self.opened


class FakeSession:
    _module: FakeNkscanModule

    def __init__(self, location: str) -> None:
        module = self._module
        if location not in module.locations:
            raise DeviceNotFound(f"no scanner at {location}")
        if module.open_error is not None:
            raise module.open_error
        self.location = location
        self.closed = False
        self.staged = 0
        self.loads = 0
        self.ejects = 0
        self.discoveries: list[str | None] = []
        self.films: list[str | None] = []
        self.scans: list[dict[str, Any]] = []
        self.meters: list[dict[str, Any]] = []
        module.opened.append(self)

    @classmethod
    def open(cls, device: FakeDevice) -> FakeSession:
        if cls._module.probe_error is not None:
            raise cls._module.probe_error
        return cls(device.location)

    @property
    def capabilities(self) -> FakeCapabilities:
        return self._module.caps

    def media_loaded(self) -> bool:
        return self._module.film_loaded

    def load(self) -> bool:
        self.loads += 1
        if self._module.load_error is not None:
            raise self._module.load_error
        self._module.film_loaded = self._module.film_waiting
        return self._module.film_loaded

    def stage(self) -> None:
        self.staged += 1

    def calibrate(self) -> None:
        if self.media_loaded():
            raise MediaError("film is loaded")
        self.calibrations = getattr(self, "calibrations", 0) + 1

    def eject(self) -> bool:
        self.ejects += 1
        return self._module.with_eject

    def nikon_profile(self, film: str) -> bytes | None:
        return b"profile for " + film.encode()

    def discover_frames(
        self,
        format: str | None = None,  # noqa: A002 - the binding's own name
        film: str | None = None,
        progress: Callable[..., Any] | None = None,
    ) -> FakeDiscovery:
        module = self._module
        self.discoveries.append(format)
        self.films.append(film)
        if progress is not None:
            progress("discover", 0, 1, 1)
        if module.discover_error is not None:
            raise module.discover_error
        thumbnail = module.strip_pass()
        cols = next(iter(thumbnail.values())).shape[1] if thumbnail else 0
        return FakeDiscovery(
            frames=list(module.frames),
            thumbnail=thumbnail,
            addresses_per_column=module.addresses_per_column if thumbnail else None,
            column_addresses=[round(c * module.addresses_per_column) for c in range(cols)] if thumbnail else None,
            thumbnail_complete=not module.short_pass if thumbnail else None,
            thumbnail_blocks=(1 - module.short_pass) if thumbnail else None,
            base_density=module.base_density if thumbnail else None,
        )

    def scan_frame(
        self,
        frame: tuple[int, int, int, int],
        dpi: int | None = None,
        samples: int = 1,
        superfine: bool = False,
        infrared: bool = False,
        clean: bool = False,
        film: str | None = None,
        format: str | None = None,  # noqa: A002 - the binding's own name
        base_density: tuple[float, float, float] | None = None,
        lock_white_balance: bool | None = None,
        exposures: dict[str, int] | None = None,
        progress: Callable[..., Any] | None = None,
        deband: bool = True,
        focus: Any = None,
    ) -> FakeScanResult:
        module = self._module
        # A unit whose CCD reads one line at a time refuses the fast ordering, in the recipe
        # check before the stage moves.
        if not module.caps.multi_line and not superfine:
            raise UnsupportedError(
                "color interleaving: this unit does not read the CCD three rows at once",
                op="color interleaving",
                reason="only ColorInterleaving(LINE_WITHOUT_DISTANCE)",
            )
        self.scans.append(
            {
                "frame": frame,
                "dpi": dpi,
                "samples": samples,
                "superfine": superfine,
                "infrared": infrared,
                "clean": clean,
                "film": film,
                "format": format,
                "base_density": base_density,
                "lock_white_balance": lock_white_balance,
                "exposures": exposures,
                "deband": deband,
                "focus": focus,
            }
        )
        for step in range(1, module.progress_steps + 1):
            if progress is not None and progress("scan", 0, step, module.progress_steps) is False:
                raise ScanCancelled("cancelled by the progress callback")
        if module.scan_error is not None:
            raise module.scan_error
        rows, cols = module.rows, module.cols
        colors = {name: np.full((rows, cols), value, np.uint16) for name, value in (("red", 10), ("green", 20), ("blue", 30))}
        return FakeScanResult(
            colors=colors,
            # nkscan also reads the infrared plane to clean, and returns it.
            ir=np.full((rows, cols), 40, np.uint16) if infrared or clean else None,
            dpi=int(dpi or module.caps.optical_dpi),
            rows=rows,
            cols=cols,
            exposures={"red": 1, "green": 2, "blue": 3},
            cleaned=7 if clean else None,
            focused=module.focused,
            complete=not module.short_pass,
            blocks=1 - module.short_pass,
        )

    def meter_frame(
        self,
        frame: tuple[int, int, int, int],
        infrared: bool = False,
        film: str | None = None,
        format: str | None = None,  # noqa: A002 - the binding's own name
        base_density: tuple[float, float, float] | None = None,
        lock_white_balance: bool | None = None,
        progress: Callable[..., Any] | None = None,
    ) -> dict[str, int]:
        self.meters.append(
            {
                "frame": frame,
                "infrared": infrared,
                "film": film,
                "format": format,
                "base_density": base_density,
                "lock_white_balance": lock_white_balance,
            }
        )
        if self._module.scan_error is not None:
            raise self._module.scan_error
        exposures = {"red": 11, "green": 22, "blue": 33}
        return {**exposures, "infrared": 44} if infrared else exposures

    def close(self) -> None:
        self.closed = True


def make_backend(module: FakeNkscanModule | None = None, **kwargs: Any) -> tuple[NkscanBackend, FakeNkscanModule]:
    """A backend wired to a fake module.

    Constructed through the real `__init__` with the fake standing in for the extension, so the
    backend's own state cannot drift from what a test set up by hand.
    """
    module = module or FakeNkscanModule(**kwargs)
    with mock.patch.dict(sys.modules, {"nkscan": module}):
        return NkscanBackend(), module
