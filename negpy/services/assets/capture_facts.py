"""The roll name and frame number a scan gave a file whose name does not carry them.

A film scanner names files by date and sequence, so the scan writes the facts here, one global
setting per folder (file name -> facts). A frame with no saved edit takes them when it hydrates.
"""

import os
from typing import Any, Dict, Optional, Tuple

_KEY_PREFIX = "capture_facts:"


def _key(folder: str) -> str:
    return _KEY_PREFIX + os.path.normpath(folder)


def _folder_facts(repo: Any, folder: str) -> Dict[str, dict]:
    saved = repo.get_global_setting(_key(folder), default=None)
    return dict(saved) if isinstance(saved, dict) else {}


def record_capture_facts(repo: Any, path: str, roll: str, frame: Optional[int]) -> None:
    """Records *roll* ("" for none) and *frame* (None for none) for *path*; records nothing when both are unset."""
    if not roll and frame is None:
        return
    folder, name = os.path.split(path)
    facts = _folder_facts(repo, folder)
    entry = {"roll": roll, "frame": frame}
    if facts.get(name) != entry:
        facts[name] = entry
        repo.save_global_setting(_key(folder), facts)


def capture_facts(repo: Any, path: str) -> Tuple[str, Optional[int]]:
    """(roll, frame) recorded for *path*, ("", None) when none were."""
    folder, name = os.path.split(path)
    entry = _folder_facts(repo, folder).get(name)
    if not isinstance(entry, dict):
        return "", None
    frame = entry.get("frame")
    return str(entry.get("roll") or ""), int(frame) if isinstance(frame, int) else None
