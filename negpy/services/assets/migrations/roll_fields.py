"""One-time moves of fields between the roll cards and the frames. Each keeps what every
frame renders: a field that joins a roll card locks that card on a frame that already holds
its own value, and a field that leaves one gives each frame the value it took from its roll.
Best-effort and idempotent: guarded by a done flag, and none raises into app startup.
"""

import json
import sqlite3
from contextlib import closing
from dataclasses import replace

from negpy.domain.models import WorkspaceConfig
from negpy.features.geometry.models import with_auto_crop
from negpy.features.process.models import ProcessConfig
from negpy.kernel.system.logging import get_logger
from negpy.services.assets import rolls

logger = get_logger(__name__)

_DONE_FLAG = "roll_field_locks_migrated_v1"
_BASELINE_SPLIT_FLAG = "baseline_card_split_v1"
_CAST_REMOVAL_FLAG = "cast_removal_to_frames_v1"
_SECTION_PUSHES_FLAG = "section_pushes_dropped_v1"
_AUTO_CROP_FLAG = "auto_crop_roll_card_v1"
_RAW_DECODE_SPLIT_FLAG = "raw_decode_linear_raw_v1"
_CROP_TO_FRAMES_FLAG = "crop_to_frames_v1"
_FILM_ENCODING_FLAG = "film_card_source_encoding_v1"
_POINTS_TO_FRAMES_FLAG = "points_to_frames_v1"

# The Crop card's settings, which were the roll's "autocrop" card; Auto Crop was its "auto_crop" card.
_CROP_SHAPE_FIELDS = ("autocrop_mode", "autocrop_offset", "autocrop_rebate_trim", "autocrop_ratio", "autocrop_square")

# White and Black Point, which were on the roll's "process" card.
_POINT_FIELDS = (
    "white_point_offset",
    "black_point_offset",
    "white_point_trim_red",
    "white_point_trim_green",
    "white_point_trim_blue",
    "black_point_trim_red",
    "black_point_trim_green",
    "black_point_trim_blue",
)

NEW_ROLL_FIELDS = {
    "demosaic": ("highlight_reconstruction",),
}


def _rolls_for_row(repo, file_hash: str, file_path: str) -> list:
    """A fork belongs to its own roll alone; a shared edit to every roll holding its path."""
    base = rolls.unforked_hash(file_hash)
    if base != file_hash:
        return [file_hash[len(base) + len(rolls._FORK_SEP) :]]
    return rolls.rolls_containing_path(repo, file_path) if file_path else []


def migrate_new_roll_field_locks(repo) -> None:
    """Highlight Recovery is a roll default (the ``demosaic`` card). Locks that card on every frame saved
    with its own value, so the first Roll push does not overwrite it."""
    if repo.get_global_setting(_DONE_FLAG):
        return
    try:
        defaults = ProcessConfig()
        locks = []
        with closing(sqlite3.connect(repo.edits_db_path)) as conn:
            for file_hash, settings_json, file_path in conn.execute("SELECT file_hash, settings_json, file_path FROM file_settings"):
                try:
                    data = json.loads(settings_json) if settings_json else {}
                except (ValueError, TypeError):
                    continue
                cards = [
                    card
                    for card, fields in NEW_ROLL_FIELDS.items()
                    if any(data.get(f, getattr(defaults, f)) != getattr(defaults, f) for f in fields)
                ]
                if not cards:
                    continue
                for roll_id in _rolls_for_row(repo, file_hash, file_path):
                    locks.extend((roll_id, rolls.unforked_hash(file_hash), card) for card in cards)
        for roll_id, file_hash, card in locks:
            rolls.set_frame_override(repo, roll_id, file_hash, card, True)
    except Exception:
        logger.exception("New roll-field lock migration failed; continuing without it")
    repo.save_global_setting(_DONE_FLAG, True)


def migrate_baseline_card_split(repo) -> None:
    """Use Luma/Color Average left the Normalization (``process``) card for their own
    ``baseline`` card. A frame locked on the old card keeps both halves of that lock, so
    nothing it renders changes."""
    if repo.get_global_setting(_BASELINE_SPLIT_FLAG):
        return
    try:
        for roll_id, entry in rolls.saved_rolls(repo).items():
            for file_hash, cards in entry.get("frame_overrides", {}).items():
                if "process" in cards:
                    rolls.set_frame_override(repo, roll_id, file_hash, "baseline", True)
    except Exception:
        logger.exception("Roll Analysis card split migration failed; continuing without it")
    repo.save_global_setting(_BASELINE_SPLIT_FLAG, True)


def migrate_cast_removal_to_frames(repo) -> None:
    """Cast Removal is a Filtration field, not a roll card. A saved frame that followed its
    roll's Cast Removal keeps that value as its own, a frame with no saved edit gets it from the
    roll's frame seed; the roll's value and the card's locks go."""
    if repo.get_global_setting(_CAST_REMOVAL_FLAG):
        return
    try:
        saved = rolls.saved_rolls(repo)
        roll_values = {
            roll_id: e["defaults"]["cast_removal_strength"]
            for roll_id, e in saved.items()
            if "cast_removal_strength" in e.get("defaults", {})
        }
        if roll_values:
            with closing(sqlite3.connect(repo.edits_db_path)) as conn, conn:
                rows = conn.execute("SELECT file_hash, settings_json, file_path FROM file_settings").fetchall()
                for file_hash, settings_json, file_path in rows:
                    base = rolls.unforked_hash(file_hash)
                    roll_id = next(
                        (
                            r
                            for r in _rolls_for_row(repo, file_hash, file_path)
                            if r in roll_values and "cast_removal" not in rolls.frame_override_cards(repo, r, base)
                        ),
                        None,
                    )
                    if roll_id is None:
                        continue
                    try:
                        data = json.loads(settings_json) if settings_json else {}
                    except (ValueError, TypeError):
                        continue
                    data["cast_removal_strength"] = float(roll_values[roll_id])
                    conn.execute(
                        "UPDATE file_settings SET settings_json = ? WHERE file_hash = ?", (json.dumps(data, default=str), file_hash)
                    )
        for roll_id, entry in saved.items():
            for file_hash, cards in entry.get("frame_overrides", {}).items():
                if "cast_removal" in cards:
                    rolls.set_frame_override(repo, roll_id, file_hash, "cast_removal", False)
            if roll_id in roll_values:
                rolls.add_frame_seed(repo, roll_id, cast_removal_strength=roll_values[roll_id])
                rolls.restore_roll_fields(repo, roll_id, {"cast_removal_strength": rolls._ABSENT})
    except Exception:
        logger.exception("Cast Removal move to Filtration failed; continuing without it")
    repo.save_global_setting(_CAST_REMOVAL_FLAG, True)


def migrate_linear_raw_card_split(repo) -> None:
    """Linear RAW left the Calibration (``sensor``) card for Raw Decode (``demosaic``). A
    frame locked on the old card keeps both halves of that lock, so nothing it renders changes."""
    if repo.get_global_setting(_RAW_DECODE_SPLIT_FLAG):
        return
    try:
        for roll_id, entry in rolls.saved_rolls(repo).items():
            for file_hash, cards in entry.get("frame_overrides", {}).items():
                if "sensor" in cards:
                    rolls.set_frame_override(repo, roll_id, file_hash, "demosaic", True)
    except Exception:
        logger.exception("Raw Decode card split migration failed; continuing without it")
    repo.save_global_setting(_RAW_DECODE_SPLIT_FLAG, True)


def migrate_drop_section_pushes(repo) -> None:
    """Removes every roll's whole-roll apply record, which the roll cards replace."""
    if repo.get_global_setting(_SECTION_PUSHES_FLAG):
        return
    try:
        rolls.drop_section_pushes(repo)
    except Exception:
        logger.exception("section_pushes cleanup failed; continuing without it")
    repo.save_global_setting(_SECTION_PUSHES_FLAG, True)


def migrate_auto_crop_roll_locks(repo) -> None:
    """Auto Crop is a roll default (the ``auto_crop`` card). Locks that card on every frame saved with Auto Crop on, so the
    first Roll push of it off does not clear their crops. A hand-drawn crop needs no lock."""
    if repo.get_global_setting(_AUTO_CROP_FLAG):
        return
    try:
        locks = []
        with closing(sqlite3.connect(repo.edits_db_path)) as conn:
            for file_hash, settings_json, file_path in conn.execute("SELECT file_hash, settings_json, file_path FROM file_settings"):
                try:
                    data = json.loads(settings_json) if settings_json else {}
                except (ValueError, TypeError):
                    continue
                if not data.get("crop_from_auto"):
                    continue
                for roll_id in _rolls_for_row(repo, file_hash, file_path):
                    locks.append((roll_id, rolls.unforked_hash(file_hash)))
        for roll_id, file_hash in locks:
            rolls.set_frame_override(repo, roll_id, file_hash, "auto_crop", True)
    except Exception:
        logger.exception("Auto Crop roll-card lock migration failed; continuing without it")
    repo.save_global_setting(_AUTO_CROP_FLAG, True)


def migrate_crop_to_frames(repo) -> None:
    """Crop is a frame card, not two roll cards. A saved frame keeps the crop it resolved to
    through its roll as its own, a frame with no saved edit gets it from the roll's frame seed;
    the roll's crop values and the cards' locks go, and a whole-roll Geometry apply hands its crop
    fields to Crop. Runs after migrate_auto_crop_roll_locks, so a frame saved with Auto Crop on keeps it."""
    if repo.get_global_setting(_CROP_TO_FRAMES_FLAG):
        return
    try:
        saved = rolls.saved_rolls(repo)
        roll_values = {}
        for roll_id, entry in saved.items():
            values = {f: v for f, v in entry.get("defaults", {}).items() if f in (*_CROP_SHAPE_FIELDS, "crop_from_auto")}
            if values:
                roll_values[roll_id] = values
        if roll_values:
            with closing(sqlite3.connect(repo.edits_db_path)) as conn, conn:
                rows = conn.execute("SELECT file_hash, settings_json, file_path FROM file_settings").fetchall()
                for file_hash, settings_json, file_path in rows:
                    roll_id = next((r for r in _rolls_for_row(repo, file_hash, file_path) if r in roll_values), None)
                    if roll_id is None:
                        continue
                    try:
                        data = json.loads(settings_json) if settings_json else {}
                    except (ValueError, TypeError):
                        continue
                    before = WorkspaceConfig.from_flat_dict(data)
                    locked = rolls.frame_override_cards(repo, roll_id, rolls.unforked_hash(file_hash))
                    old, new = before.to_dict(), _with_roll_crop(before, roll_values[roll_id], locked).to_dict()
                    changed = {k: v for k, v in new.items() if old.get(k) != v}
                    if changed:
                        data.update(changed)
                        conn.execute(
                            "UPDATE file_settings SET settings_json = ? WHERE file_hash = ?", (json.dumps(data, default=str), file_hash)
                        )
        for roll_id, entry in saved.items():
            for file_hash, cards in entry.get("frame_overrides", {}).items():
                for card in ("autocrop", "auto_crop"):
                    if card in cards:
                        rolls.set_frame_override(repo, roll_id, file_hash, card, False)
            if roll_id in roll_values:
                rolls.add_frame_seed(repo, roll_id, **roll_values[roll_id])
                rolls.restore_roll_fields(repo, roll_id, {f: rolls._ABSENT for f in roll_values[roll_id]})
    except Exception:
        logger.exception("Crop move to the frames failed; continuing without it")
    repo.save_global_setting(_CROP_TO_FRAMES_FLAG, True)


def migrate_film_card_source_encoding(repo) -> None:
    """Encoding joined the Film card. A roll with Film defaults gets Auto, the value every
    frame had before, because a field the roll never set never matches and would lock the card."""
    if repo.get_global_setting(_FILM_ENCODING_FLAG):
        return
    try:
        for roll_id, entry in rolls.saved_rolls(repo).items():
            defaults = entry.get("defaults", {})
            if "source_encoding" not in defaults and ("process_mode" in defaults or "positive_source" in defaults):
                rolls.set_roll_defaults(repo, roll_id, source_encoding=ProcessConfig().source_encoding.value)
    except Exception:
        logger.exception("Film card Encoding migration failed; continuing without it")
    repo.save_global_setting(_FILM_ENCODING_FLAG, True)


def migrate_points_to_frames(repo) -> None:
    """White and Black Point are Tone fields, not part of the Metering (``process``) roll card. A saved
    frame that followed its roll keeps the roll's points as its own, a frame with no saved edit gets them
    from the roll's frame seed; the roll's points go, and so does a card lock that only the points held."""
    if repo.get_global_setting(_POINTS_TO_FRAMES_FLAG):
        return
    try:
        saved = rolls.saved_rolls(repo)
        shipped = ProcessConfig()
        metering = rolls.card_fields("process")
        roll_points = {}
        for roll_id, entry in saved.items():
            values = {f: float(v) for f, v in entry.get("defaults", {}).items() if f in _POINT_FIELDS}
            if values:
                roll_points[roll_id] = values
        unlocks = []
        with closing(sqlite3.connect(repo.edits_db_path)) as conn, conn:
            rows = conn.execute("SELECT file_hash, settings_json, file_path FROM file_settings").fetchall()
            for file_hash, settings_json, file_path in rows:
                base = rolls.unforked_hash(file_hash)
                try:
                    data = json.loads(settings_json) if settings_json else {}
                except (ValueError, TypeError):
                    continue
                following = None
                for roll_id in _rolls_for_row(repo, file_hash, file_path):
                    if roll_id not in saved or (file_hash == base and rolls.is_forked(repo, roll_id, base)):
                        continue
                    if "process" not in rolls.frame_override_cards(repo, roll_id, base):
                        if following is None and roll_id in roll_points:
                            following = roll_id
                        continue
                    reference = {
                        **{f: getattr(shipped, f) for f in (*metering, *_POINT_FIELDS)},
                        **rolls.frame_baseline(repo, roll_id, base, "process"),
                        **saved[roll_id].get("defaults", {}),
                    }
                    matches = {f: rolls.same_value(data.get(f, getattr(shipped, f)), reference[f]) for f in (*metering, *_POINT_FIELDS)}
                    # A lock with nothing different on it is a pin the user set, so it stays.
                    if all(matches[f] for f in metering) and not all(matches[f] for f in _POINT_FIELDS):
                        unlocks.append((roll_id, base))
                if following is not None:
                    data.update(roll_points[following])
                    conn.execute(
                        "UPDATE file_settings SET settings_json = ? WHERE file_hash = ?", (json.dumps(data, default=str), file_hash)
                    )
        for roll_id, base in unlocks:
            rolls.set_frame_override(repo, roll_id, base, "process", False)
        for roll_id, values in roll_points.items():
            rolls.add_frame_seed(repo, roll_id, **values)
            rolls.restore_roll_fields(repo, roll_id, {f: rolls._ABSENT for f in values})
    except Exception:
        logger.exception("White and Black Point move to the frames failed; continuing without it")
    repo.save_global_setting(_POINTS_TO_FRAMES_FLAG, True)


def with_frame_seed(config: WorkspaceConfig, seed: dict) -> WorkspaceConfig:
    """*config* with the orientation, crop, Cast Removal, and White and Black Point of a roll's frame seed."""
    turned = {f: seed[f] for f in ("rotation", "flip_horizontal", "flip_vertical") if f in seed}
    if turned:
        # A carried turn by hand would keep Auto Orient off the roll's photos.
        config = replace(config, geometry=replace(config.geometry, **turned, rotated_by_hand=False))
    if "crop_rect" in seed:
        # A carried rect was placed on another roll's frame.
        config = with_auto_crop(config, False)
    config = _with_roll_crop(config, seed, set())
    points = {f: float(seed[f]) for f in _POINT_FIELDS if f in seed}
    if points:
        config = replace(config, process=replace(config.process, **points))
    if "cast_removal_strength" in seed:
        config = replace(config, exposure=replace(config.exposure, cast_removal_strength=float(seed["cast_removal_strength"])))
    return config


def _with_roll_crop(config: WorkspaceConfig, values: dict, locked: set) -> WorkspaceConfig:
    """*config* as its roll's crop resolved it: the shape on an unlocked "autocrop" card, Auto Crop
    on an unlocked "auto_crop" card unless the frame holds a hand-drawn crop."""
    if "autocrop" not in locked:
        shape = {f: rolls.config_value(values[f]) for f in _CROP_SHAPE_FIELDS if f in values}
        config = replace(config, geometry=replace(config.geometry, **shape))
    geometry = config.geometry
    hand_drawn = geometry.crop_rect is not None and not geometry.crop_from_auto
    if "auto_crop" not in locked and not hand_drawn and "crop_from_auto" in values:
        on = bool(values["crop_from_auto"])
        if on != geometry.crop_from_auto:
            config = with_auto_crop(config, on)
    return config
