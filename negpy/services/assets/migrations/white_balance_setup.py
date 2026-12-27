"""One-time move of White Balance (linear_raw) off the roll's Raw Decode card, onto each scan's Setup.

Drops the roll value and keeps it per roll (scan_setup.ROLL_WHITE_BALANCE_KEY) for that roll's
frames with no edit, which have no Setup yet. A saved edit that followed the roll takes the roll's
value as its own, which its Setup reads. Then unlocks Raw Decode on each frame whose lock held only
a White Balance of its own. Also drops the global settings the app-wide Setup kept.
Runs until it completes (a done flag) and never raises into app startup.
"""

import json
import sqlite3
from contextlib import closing

from negpy.features.process.models import ProcessConfig
from negpy.kernel.system.logging import get_logger
from negpy.services.assets import rolls
from negpy.services.assets.migrations.roll_fields import _rolls_for_row
from negpy.services.assets.scan_setup import ROLL_WHITE_BALANCE_KEY

logger = get_logger(__name__)

_DONE_FLAG = "white_balance_to_setup_v1"
_CARD = "demosaic"
_FIELD = "linear_raw"


def _frame_edit(repo, roll_id: str, file_hash: str):
    """The edit a frame shows in *roll_id*: its fork for that roll, else its shared one."""
    return repo.load_file_settings(rolls.roll_edit_hash(file_hash, roll_id)) or repo.load_file_settings(file_hash)


def _only_white_balance(repo, roll_id: str, file_hash: str, defaults: dict) -> bool:
    """Whether a Raw Decode lock guards nothing else: every other field of the card equals the roll's
    value, else the value the frame had before the lock, else the config default."""
    saved = _frame_edit(repo, roll_id, file_hash)
    if saved is None:
        return True
    reference = {**rolls.frame_baseline(repo, roll_id, file_hash, _CARD), **defaults}
    unset = ProcessConfig()
    return all(rolls.same_value(getattr(saved.process, f), reference.get(f, getattr(unset, f))) for f in rolls.card_fields(_CARD))


def _write_to_followers(repo, kept: dict) -> None:
    """Give each saved edit that is not locked on Raw Decode the White Balance its roll rendered it with."""
    with closing(sqlite3.connect(repo.edits_db_path)) as conn, conn:
        for file_hash, settings_json, file_path in conn.execute("SELECT file_hash, settings_json, file_path FROM file_settings").fetchall():
            base = rolls.unforked_hash(file_hash)
            roll_id = next(
                (
                    r
                    for r in _rolls_for_row(repo, file_hash, file_path)
                    if r in kept and _CARD not in rolls.frame_override_cards(repo, r, base)
                ),
                None,
            )
            if roll_id is None:
                continue
            try:
                data = json.loads(settings_json) if settings_json else {}
            except (ValueError, TypeError):
                continue
            if bool(data.get(_FIELD, ProcessConfig().linear_raw)) == kept[roll_id]:
                continue
            data[_FIELD] = kept[roll_id]
            if not data.get("lock_bounds"):
                # The bounds were measured on the other decode.
                data["local_floors"] = data["local_ceils"] = [0.0, 0.0, 0.0]
            conn.execute("UPDATE file_settings SET settings_json = ? WHERE file_hash = ?", (json.dumps(data, default=str), file_hash))


def migrate_white_balance_to_setup(repo) -> None:
    if repo.get_global_setting(_DONE_FLAG):
        return
    try:
        saved = rolls.saved_rolls(repo)
        # Kept before any roll loses its value, so a run that stops part way loses nothing.
        kept = {roll_id: bool(entry["defaults"][_FIELD]) for roll_id, entry in saved.items() if _FIELD in (entry.get("defaults") or {})}
        if kept:
            earlier = repo.get_global_setting(ROLL_WHITE_BALANCE_KEY)
            repo.save_global_setting(ROLL_WHITE_BALANCE_KEY, {**(earlier if isinstance(earlier, dict) else {}), **kept})
            _write_to_followers(repo, kept)
        for roll_id, entry in saved.items():
            if roll_id in kept:
                rolls.restore_roll_fields(repo, roll_id, {_FIELD: rolls._ABSENT})
            defaults = rolls.roll_defaults(repo, roll_id)
            for file_hash, cards in (entry.get("frame_overrides") or {}).items():
                if _CARD in cards and _only_white_balance(repo, roll_id, file_hash, defaults):
                    rolls.set_frame_override(repo, roll_id, file_hash, _CARD, False)
        setup = repo.get_global_setting("scan_setup")
        if isinstance(setup, dict) and "capture" in setup:
            repo.save_global_setting("scan_setup", {k: v for k, v in setup.items() if k != "capture"})
        if repo.get_global_setting("last_linear_raw") is not None:
            repo.save_global_setting("last_linear_raw", None)
    except Exception:
        # No done flag: every step is safe to repeat, so the next start finishes the move.
        logger.exception("White Balance move to the Setup failed; the next start tries again")
        return
    repo.save_global_setting(_DONE_FLAG, True)
