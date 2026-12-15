"""The AI recognition switch of each frame.

The switch belongs to the frame, not to the album: an album's switch is a batch
operation over the switches of the frames it holds. So the switch is stored per
frame, keyed by the frame's own content hash, and one photo keeps one switch in
every album it belongs to.
"""

from typing import Any, Dict, Optional

RECOGNITION_KEY = "ai_recognition_by_hash"


def _read(repo: Any) -> Dict[str, bool]:
    saved = repo.get_global_setting(RECOGNITION_KEY, default=None)
    return {k: bool(v) for k, v in saved.items()} if isinstance(saved, dict) else {}


def _write(repo: Any, store: Dict[str, bool]) -> None:
    repo.save_global_setting(RECOGNITION_KEY, store)


def frame_recognition(repo: Any, file_hash: str) -> Optional[bool]:
    """The frame's own answer to the recognition question, or None when it never
    answered and the album's answer rules."""
    if not file_hash:
        return None
    store = _read(repo)
    value = store.get(file_hash)
    return None if value is None else bool(value)


def set_frame_recognition(repo: Any, file_hash: str, enabled: Optional[bool]) -> None:
    """Keeps the frame's own answer, or drops it so the album's answer rules again."""
    if not file_hash:
        return
    store = _read(repo)
    if enabled is None:
        store.pop(file_hash, None)
    else:
        store[file_hash] = bool(enabled)
    _write(repo, store)


def merge_frame_recognition(repo: Any, values: Dict[str, bool]) -> None:
    """Adds the given answers to the store, keeping the ones already there."""
    if not values:
        return
    store = _read(repo)
    store.update({k: bool(v) for k, v in values.items()})
    _write(repo, store)
