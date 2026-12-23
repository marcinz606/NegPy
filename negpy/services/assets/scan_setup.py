"""How each scan was made: what captured it, the light behind the film and the White Balance
its RAW decodes with. One record per scan, keyed by its base hash, so every roll fork and both
halves of a scan share it. The Setup card shows and changes it; a fresh frame decodes by it."""

from dataclasses import dataclass, replace
from typing import Any, Optional

from negpy.domain.models import WorkspaceConfig
from negpy.features.process.models import SCAN_SETUP_PAPERS, ProcessMode, scan_setup_rig, scan_setup_values
from negpy.infrastructure.loaders.source_kind import is_scanned_positive_source
from negpy.services.assets.half_frame import base_hash

CAMERA, SCANNER = "camera", "scanner"
WHITE, NARROWBAND = "white", "narrowband"

# Who decided a record: read from the file and the default light, read from a saved edit, a
# camera capture, a film scanner scan, or the user.
ORIGIN_FILE, ORIGIN_EDIT, ORIGIN_CAPTURE, ORIGIN_SCAN, ORIGIN_PICKED = "file", "edit", "capture", "scan", "picked"
READ_ORIGINS = frozenset({ORIGIN_FILE, ORIGIN_EDIT})

# {roll id: White Balance} that a roll's Raw Decode card held, kept by migrate_white_balance_to_setup
# so a frame of that roll with no edit and no record decodes as it did.
ROLL_WHITE_BALANCE_KEY = "white_balance_by_roll"


@dataclass(frozen=True)
class ScanSetup:
    capture: str
    light: str
    linear_raw: bool
    origin: str

    @property
    def paper(self) -> str:
        return scan_setup_values(self.capture, self.light)[1]


def rig(capture: str, light: str, origin: str) -> ScanSetup:
    """A record whose White Balance follows the rig's rule."""
    return ScanSetup(capture, light, scan_setup_values(capture, light)[0], origin)


def setup_key(file_hash: str) -> str:
    return base_hash(file_hash) or file_hash


def default_light(repo: Any) -> str:
    return scan_setup_rig(repo.get_global_setting("scan_setup"))[1]


def next_capture(repo: Any) -> str:
    """What the next scan comes from: the Scan tab's source."""
    return SCANNER if repo.get_global_setting("scan_source", "camera") == "film" else CAMERA


def capture_of(asset: dict) -> str:
    """Camera for a camera RAW, Film Scanner for anything else. Discovery reads it into
    `scanner_source`, off the main thread, since a Coolscan NEF or a DNG is told apart by opening it."""
    scanner = asset.get("scanner_source")
    if scanner is None:
        scanner = is_scanned_positive_source(asset.get("path") or "")
    return SCANNER if scanner else CAMERA


def inferred(capture: str, saved: Optional[WorkspaceConfig], light: str) -> ScanSetup:
    """The record for a scan with none: *capture*, and the light its saved edit shows, else *light*.
    A Color print on Pakon is a narrowband rig, on Neutral or from a camera's own white balance a white one."""
    if saved is None:
        return rig(capture, light, ORIGIN_FILE)
    proc = saved.process
    read = None
    paper = saved.exposure.paper_profile if proc.process_mode == ProcessMode.C41 else ""
    if paper == "pakon":
        read = NARROWBAND
    elif paper == "neutral" or (capture == CAMERA and not proc.linear_raw):
        read = WHITE
    return ScanSetup(capture, read or light, bool(proc.linear_raw), ORIGIN_EDIT)


def load(repo: Any, file_hashes: list[str]) -> dict[str, ScanSetup]:
    """{base hash: record} for those of *file_hashes* that have one."""
    rows = repo.load_scan_setups([setup_key(h) for h in file_hashes])
    if not isinstance(rows, dict):
        return {}
    return {k: ScanSetup(*v) for k, v in rows.items()}


def save(repo: Any, records: dict[str, tuple[ScanSetup, str]]) -> None:
    """Store {file_hash: (record, file_path)} in one transaction."""
    repo.save_scan_setups([(setup_key(h), s.capture, s.light, s.linear_raw, s.origin, path) for h, (s, path) in records.items()])


def with_setup(config: WorkspaceConfig, setup: ScanSetup) -> WorkspaceConfig:
    """*config* decoding by *setup*, and printing on its light's stock when it is a Color frame on a
    stock the rig itself picks. A frame on any other stock keeps it."""
    process, exposure = config.process, config.exposure
    if process.process_mode == ProcessMode.C41 and exposure.paper_profile in SCAN_SETUP_PAPERS:
        exposure = replace(exposure, paper_profile=setup.paper)
    if process.linear_raw != setup.linear_raw:
        process = replace(process, linear_raw=setup.linear_raw)
    if process is config.process and exposure is config.exposure:
        return config
    return replace(config, process=process, exposure=exposure)
