"""The roll name and frame number a scan gave a file whose name does not carry them.

A film scanner names files by date and sequence, so the scan writes the facts here, in one global
setting keyed by folder, then file name. A frame with no saved edit takes them when it hydrates.
"""

import os
from typing import Any, Callable, Dict, Optional, Tuple

_KEY = "capture_facts"


def _all_facts(repo: Any) -> Dict[str, Dict[str, dict]]:
    saved = repo.get_global_setting(_KEY, default=None)
    return {folder: dict(facts) for folder, facts in saved.items() if isinstance(facts, dict)} if isinstance(saved, dict) else {}


def record_capture_facts(repo: Any, path: str, roll: str, frame: Optional[int]) -> None:
    """Records *roll* ("" for none) and *frame* (None for none) for *path*; records nothing when both are unset."""
    if not roll and frame is None:
        return
    folder, name = os.path.split(path)
    store = _all_facts(repo)
    facts = store.setdefault(os.path.normpath(folder), {})
    entry = {"roll": roll, "frame": frame}
    if facts.get(name) != entry:
        facts[name] = entry
        repo.save_global_setting(_KEY, store)


def capture_facts(repo: Any, path: str) -> Tuple[str, Optional[int]]:
    """(roll, frame) recorded for *path*, ("", None) when none were."""
    folder, name = os.path.split(path)
    entry = _all_facts(repo).get(os.path.normpath(folder), {}).get(name)
    if not isinstance(entry, dict):
        return "", None
    frame = entry.get("frame")
    return str(entry.get("roll") or ""), int(frame) if isinstance(frame, int) else None


def rehome_paths(repo: Any, move: Callable[[str], str]) -> None:
    """Repoint each recorded folder through *move*, after a folder rename or move."""
    store = _all_facts(repo)
    moved: Dict[str, Dict[str, dict]] = {}
    for folder, facts in store.items():
        moved.setdefault(os.path.normpath(move(folder)), {}).update(facts)
    if moved != store:
        repo.save_global_setting(_KEY, moved)
