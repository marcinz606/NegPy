"""What a scan knows about a file that its name does not carry: the roll name, the frame number,
the film type and the film format.

A film scanner names files by date and sequence, so the scan writes the facts here, in one global
setting keyed by folder, then file name. A frame with no saved edit takes them when it hydrates.
"""

import os
from typing import Any, Callable, Dict, Optional, Tuple

from negpy.features.process.models import ProcessMode
from negpy.infrastructure.scanners.params import FilmType

_KEY = "capture_facts"

_PROCESS_MODES = {
    FilmType.NEGATIVE.value: ProcessMode.C41,
    FilmType.MONO.value: ProcessMode.BW,
    FilmType.POSITIVE.value: ProcessMode.E6,
    FilmType.KODACHROME.value: ProcessMode.E6,
}


def _all_facts(repo: Any) -> Dict[str, Dict[str, dict]]:
    saved = repo.get_global_setting(_KEY, default=None)
    return {folder: dict(facts) for folder, facts in saved.items() if isinstance(facts, dict)} if isinstance(saved, dict) else {}


def record_capture_facts(
    repo: Any, path: str, roll: str, frame: Optional[int], film_type: str = "", film_format: Optional[str] = None
) -> None:
    """Records *roll* ("" for none), *frame* (None for none), *film_type* ("" for none) and
    *film_format* (None for none) for *path*; records nothing when all are unset."""
    if not roll and frame is None and not film_type and not film_format:
        return
    folder, name = os.path.split(path)
    store = _all_facts(repo)
    facts = store.setdefault(os.path.normpath(folder), {})
    entry: Dict[str, Any] = {"roll": roll, "frame": frame}
    if film_type:
        entry["film"] = film_type
    if film_format:
        entry["format"] = film_format
    if facts.get(name) != entry:
        facts[name] = entry
        repo.save_global_setting(_KEY, store)


def _entry(repo: Any, path: str) -> dict:
    folder, name = os.path.split(path)
    entry = _all_facts(repo).get(os.path.normpath(folder), {}).get(name)
    return entry if isinstance(entry, dict) else {}


def capture_facts(repo: Any, path: str) -> Tuple[str, Optional[int]]:
    """(roll, frame) recorded for *path*, ("", None) when none were."""
    entry = _entry(repo, path)
    frame = entry.get("frame")
    return str(entry.get("roll") or ""), int(frame) if isinstance(frame, int) else None


def scan_process_mode(film_type: str) -> Optional[ProcessMode]:
    """The Film Mode of a scanner film type, None for none."""
    return _PROCESS_MODES.get(film_type)


def scan_film(repo: Any, path: str) -> Tuple[Optional[ProcessMode], Optional[str]]:
    """(Film Mode, film format) that the scan of *path* was told, each None when it was told nothing."""
    entry = _entry(repo, path)
    fmt = entry.get("format")
    return scan_process_mode(str(entry.get("film") or "")), str(fmt) if fmt else None


def rehome_paths(repo: Any, move: Callable[[str], str]) -> None:
    """Repoint each recorded folder through *move*, after a folder rename or move."""
    store = _all_facts(repo)
    moved: Dict[str, Dict[str, dict]] = {}
    for folder, facts in store.items():
        moved.setdefault(os.path.normpath(move(folder)), {}).update(facts)
    if moved != store:
        repo.save_global_setting(_KEY, moved)
