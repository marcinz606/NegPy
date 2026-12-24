from negpy.kernel.system.i18n import tr
import sys
from pathlib import Path
from typing import Callable

from negpy.infrastructure import simulated
from negpy.infrastructure.scanners.base import ScannerBackend, ScannerUnavailable


def _make_sane() -> ScannerBackend:
    from negpy.infrastructure.scanners.sane_backend import SaneBackend

    return SaneBackend()


def _make_plustek() -> ScannerBackend:
    try:
        from negpy.infrastructure.scanners.plustek_backend import PlustekBackend
    except ImportError as exc:
        raise ScannerUnavailable(
            tr(
                "Plustek USB backend failed to import. Install with: uv sync --group plustek. On Windows, bind the scanner's USB id to WinUSB with Zadig (see docs/PLUSTEK_WINDOWS.md), for example 07b3:1825 (8200i SE), 07b3:1824 (8100 V2), 07b3:181f (8300i SE), or 07b3:0c3b (7600i v1)."
            )
        ) from exc

    from negpy.kernel.system.paths import get_default_user_dir

    calib_cache = Path(get_default_user_dir()) / "plustek_calib"
    return PlustekBackend(calib_cache=calib_cache)


def _make_nkscan() -> ScannerBackend:
    from negpy.infrastructure.scanners.nkscan_backend import NkscanBackend

    return NkscanBackend()


def _make_pieusb() -> ScannerBackend:
    from negpy.infrastructure.scanners.pieusb_backend import PieusbBackend

    return PieusbBackend()


def _make_dimage5400() -> ScannerBackend:
    from negpy.infrastructure.scanners.dimage5400_backend import Dimage5400Backend

    return Dimage5400Backend()


def _make_sim() -> ScannerBackend:
    from negpy.infrastructure.simulated.scanner import SimulatedBackend

    return SimulatedBackend()


def _make_sim_nkscan() -> ScannerBackend:
    from negpy.infrastructure.scanners.nkscan_backend import NkscanBackend
    from negpy.infrastructure.simulated.nkscan import Module

    return NkscanBackend(Module())


DEFAULT_BACKEND_ID = "plustek" if sys.platform == "win32" else "sane"

# id -> (display label, factory). Insertion order drives the sidebar dropdown. SANE is
# Unix-only (python-sane); Windows ships Plustek USB and PIEUSB.
BACKENDS: dict[str, tuple[str, Callable[[], ScannerBackend]]] = {
    "nkscan": ("Nikon Coolscan (nkscan)", _make_nkscan),
    "plustek": ("pyOpticfilm (Plustek)", _make_plustek),
    "pieusb": ("PIEUSB", _make_pieusb),
    "dimage5400": ("Minolta DiMAGE Scan Elite 5400 / 5400 II", _make_dimage5400),
}
if sys.platform != "win32":
    BACKENDS = {
        "sane": ("SANE", _make_sane),
        **BACKENDS,
    }
if simulated.enabled():
    DEFAULT_BACKEND_ID = "sim"
    BACKENDS = {"sim": ("Simulated", _make_sim), "sim-nkscan": ("Simulated (nkscan)", _make_sim_nkscan), **BACKENDS}


def backend_choices() -> list[tuple[str, str]]:
    """(id, label) pairs for the dropdown, in registration order."""
    return [(bid, label) for bid, (label, _factory) in BACKENDS.items()]


def create_backend(backend_id: str) -> ScannerBackend:
    """Instantiate the backend for `backend_id`, falling back to the default for
    an unknown/removed id — persisted settings may name a backend that no longer
    ships, and that must not crash a scan."""
    _label, factory = BACKENDS.get(backend_id) or BACKENDS[DEFAULT_BACKEND_ID]
    return factory()
