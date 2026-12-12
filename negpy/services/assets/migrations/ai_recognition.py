"""Moves the AI recognition switches out of the albums and into the frames.

The switch belongs to the frame, so the answers an album held for its frames move
to the frame store, keyed by the frame's own content hash. An album's own answer
stays on the album, where it is the batch it gives to the frames it holds.

An album whose answer the per-frame switch wrote on its way is corrected: a frame
switch never changes the album, so such an album keeps the frames it had. An album
made in the album dialog keeps its answer, because the dialog is what wrote it.

Best-effort and idempotent: it never raises into app startup.
"""

from negpy.kernel.system.logging import get_logger
from negpy.services.ai import recognition as ai_recognition
from negpy.services.assets import rolls

logger = get_logger(__name__)

_DONE_FLAG = "ai_recognition_moved_to_frames_v1"


def migrate_ai_recognition_to_frames(repo) -> None:
    if repo.get_global_setting(_DONE_FLAG):
        return
    try:
        store = rolls.saved_rolls(repo)
        moved: dict = {}
        polluted = set()
        for roll_id, entry in store.items():
            frames = entry.get("frame_ai_recognition")
            if not isinstance(frames, dict):
                continue
            for file_hash, enabled in frames.items():
                moved[rolls.unforked_hash(file_hash)] = bool(enabled)
            # A frame switch wrote the album's answer on its way, so an album with
            # frame answers of its own never answered for itself.
            if "ai_metering_region" not in (entry.get("defaults") or {}):
                polluted.add(roll_id)
        ai_recognition.merge_frame_recognition(repo, moved)
        _correct_album_answers(repo, store, polluted)
    except Exception:
        logger.exception("AI-recognition migration failed; continuing without it")
        return
    repo.save_global_setting(_DONE_FLAG, True)


def _correct_album_answers(repo, store: dict, polluted: set) -> None:
    """Drops the answer the frame switch wrote on its way.

    An album the dialog never touched never answered the question, so it does not
    recognize until the user says so. The frames that asked for recognition keep
    their own answer.
    """
    for roll_id in polluted:
        rolls.set_roll_ai_recognition(repo, roll_id, False)
