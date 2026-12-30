"""Storage for the settings that carry onto a freshly-opened file.

The set is a user choice, held as a list of `SettingRow` ids, and the values come from a
flat snapshot of the last persisted edit. Everything the picker can offer is a catalog
row; the few carries that are not plain config values — the last chosen flat-field
profile, the Kelvin roll-locks — stay in `AppState._apply_sticky_settings`.
"""

from __future__ import annotations

import os
from typing import Any, Optional

import negpy.kernel.system.paths as paths
from negpy.domain.interfaces import IRepository
from negpy.domain.models import ExportConfig, ExportPresetOutputMode, WorkspaceConfig
from negpy.features.lab.models import LabConfig
from negpy.desktop.settings_catalog import (
    CATALOG,
    DEFAULT_STICKY_IDS,
    SettingRow,
    all_rows,
    rows_by_id,
    selected_flat_dict,
)

STICKY_CONFIG_KEY = "sticky_config"
STICKY_ROWS_KEY = "sticky_rows"

_CATALOG_EXPORT_FIELDS = frozenset(f for title, rows in CATALOG if title == "Export" for r in rows for f in r.fields)

# Export fields the catalog deliberately does not list: the export and contact-sheet output
# folders and the ICC paths. They are workspace state rather than a look, so they carry
# unconditionally and never appear in the picker. Derived, so a new Export row cannot
# leave one silently uncarried.
EXPORT_REMAINDER: frozenset[str] = frozenset(ExportConfig.__dataclass_fields__) - _CATALOG_EXPORT_FIELDS

# Demosaic preferences, carried unconditionally for the same reason.
ALWAYS_STICKY_PROCESS: tuple[tuple[str, str], ...] = (
    ("last_demosaic_preview", "demosaic_preview"),
    ("last_demosaic_export", "demosaic_export"),
)

# White Balance belongs to each scan's Setup (services/assets/scan_setup.py), which a fresh frame decodes by.
SCAN_SETUP_PROCESS_FIELDS = frozenset({"linear_raw"})

# The carry picker leaves these rows out: a choice there would change nothing.
ALWAYS_STICKY_ROW_IDS: frozenset[str] = frozenset(
    r.id
    for r in all_rows()
    if r.section == "process" and set(r.fields) & ({attr for _key, attr in ALWAYS_STICKY_PROCESS} | SCAN_SETUP_PROCESS_FIELDS)
)

# The heal, scratch and exclusion brush belongs to the user, not to a frame: every frame
# opens with the size last used, whatever size its own edit was saved with.
BRUSH_SIZE_KEY = "last_brush_size"


def load_sticky_rows(repo: IRepository) -> list[SettingRow]:
    """The rows the user has chosen to carry, defaults when they never chose."""
    stored = repo.get_global_setting(STICKY_ROWS_KEY)
    ids = set(stored) if isinstance(stored, list) else set(DEFAULT_STICKY_IDS)
    by_id = rows_by_id()
    return [row for row_id, row in by_id.items() if row_id in ids]


def save_sticky_rows(repo: IRepository, ids: list[str]) -> None:
    repo.save_global_setting(STICKY_ROWS_KEY, sorted(ids))


# Kept out of the snapshot and written only by the Description… dialog, so the last
# confirm wins for the roll instead of whichever frame was saved last.
DESCRIPTION_FIELDS_KEY = "last_description_fields"


def sticky_snapshot(config: WorkspaceConfig) -> dict[str, Any]:
    """Every catalog-reachable field, so any row can be made sticky later. A new photo starts on the
    current tone version, so the last photo's stays behind."""
    flat = selected_flat_dict(config, all_rows())
    flat.pop("description_fields", None)
    flat.pop("tone_version", None)
    return flat


# The last snapshot parsed and its config: every frame hydration reads it, and it rarely changes.
_parsed: Optional[tuple[dict, WorkspaceConfig]] = None


def load_sticky_config(repo: IRepository) -> Optional[WorkspaceConfig]:
    global _parsed
    stored = repo.get_global_setting(STICKY_CONFIG_KEY)
    if not isinstance(stored, dict) or not stored:
        return None
    if _parsed is None or _parsed[0] != stored:
        # A snapshot from before Auto Orient holds only turns by hand.
        _parsed = (stored, WorkspaceConfig.from_flat_dict({"rotated_by_hand": True, **stored}))
    return _parsed[1]


# Legacy per-key sticky store, superseded by STICKY_CONFIG_KEY. Only the keys the old
# _apply_sticky_settings actually read are worth carrying forward.
_LEGACY_KEYS: dict[str, str] = {
    "last_process_mode": "process_mode",
    "last_analysis_buffer": "analysis_buffer",
    "last_luma_range_clip": "luma_range_clip",
    "last_color_range_clip": "color_range_clip",
    "last_crosstalk_strength": "crosstalk_strength",
    "last_crosstalk_matrix": "crosstalk_matrix",
    "last_crosstalk_profile": "crosstalk_profile",
    "last_sensor_matrix": "sensor_matrix",
    "last_sensor_profile": "sensor_profile",
    "last_hue_trim": "hue_trim",
    "last_aspect_ratio": "autocrop_ratio",
    "last_autocrop_mode": "autocrop_mode",
    "last_autocrop_offset": "autocrop_offset",
    "last_autocrop_rebate_trim": "autocrop_rebate_trim",
    "last_flip_horizontal": "flip_horizontal",
    "last_flip_vertical": "flip_vertical",
    "last_auto_exposure": "auto_exposure",
    "last_auto_normalize_contrast": "auto_normalize_contrast",
    "last_paper_dmin": "paper_dmin",
    "last_paper_black": "paper_black",
    "last_cast_removal_strength": "cast_removal_strength",
    "last_paper_profile": "paper_profile",
    "last_dust_remove": "dust_remove",
    "last_protect_original_metadata": "protect_original_metadata",
}

_LEGACY_DICT_KEYS = ("last_lab_config", "last_export_config")


def migrate_legacy(repo: IRepository) -> None:
    """Seed the snapshot from the superseded per-key store, once."""
    if repo.get_global_setting(STICKY_CONFIG_KEY) is not None:
        return
    flat: dict[str, Any] = {}
    for legacy_key, field in _LEGACY_KEYS.items():
        value = repo.get_global_setting(legacy_key)
        if value is not None:
            flat[field] = value
    for legacy_key in _LEGACY_DICT_KEYS:
        stored = repo.get_global_setting(legacy_key)
        if isinstance(stored, dict):
            flat.update(stored)
    # True Black was renamed to Paper Black, inverted.
    if "paper_black" not in flat:
        legacy_bpc = repo.get_global_setting("last_true_black")
        if legacy_bpc is not None:
            flat["paper_black"] = not bool(legacy_bpc)
    if not flat:
        return
    known = {f for r in all_rows() for f in r.fields}
    repo.save_global_setting(STICKY_CONFIG_KEY, {k: v for k, v in flat.items() if k in known})


_EXPORT_DESTINATION_MIGRATED_KEY = "export_destination_migrated_v1"


def migrate_legacy_export_destination(repo: IRepository) -> None:
    """Drop a sticky output_mode / export_path / output_subfolder that still matches
    ExportConfig's own former factory default, once, so an untouched destination tracks
    the current default instead of freezing at whatever it was on first export. A
    destination the user actually chose never matches this exact combination."""
    if repo.get_global_setting(_EXPORT_DESTINATION_MIGRATED_KEY):
        return
    repo.save_global_setting(_EXPORT_DESTINATION_MIGRATED_KEY, True)
    sticky_export = repo.get_global_setting("last_export_config")
    if not isinstance(sticky_export, dict):
        return
    if sticky_export.get("output_mode") != ExportPresetOutputMode.ABSOLUTE:
        return
    if sticky_export.get("export_path") != os.path.join(paths.get_default_user_dir(), "export"):
        return
    remaining = {k: v for k, v in sticky_export.items() if k not in ("output_mode", "export_path", "output_subfolder")}
    repo.save_global_setting("last_export_config", remaining)


_AUTO_CROP_ROW_MIGRATED_KEY = "auto_crop_sticky_row_v1"
_SQUARE_ROW_MIGRATED_KEY = "sticky_rows_square_before_crop_v1"
_ORIENT_ROW_MIGRATED_KEY = "sticky_rows_orient_after_crop_v1"
_CHROMA_ZERO_MIGRATED_KEY = "sticky_chroma_zero_v1"


def migrate_square_before_crop_sticky_row(repo: IRepository) -> None:
    """Add Square Before Crop to a saved row choice, once, as Auto Crop's own row was: it is
    an Auto Crop setting and travels with it."""
    if repo.get_global_setting(_SQUARE_ROW_MIGRATED_KEY):
        return
    repo.save_global_setting(_SQUARE_ROW_MIGRATED_KEY, True)
    stored = repo.get_global_setting(STICKY_ROWS_KEY)
    if isinstance(stored, list):
        save_sticky_rows(repo, sorted(set(stored) | {"geometry.autocrop_square"}))


def migrate_orient_after_crop_sticky_row(repo: IRepository) -> None:
    """Add Orient After Crop to a saved row choice, once, so it travels with Auto Crop."""
    if repo.get_global_setting(_ORIENT_ROW_MIGRATED_KEY):
        return
    repo.save_global_setting(_ORIENT_ROW_MIGRATED_KEY, True)
    stored = repo.get_global_setting(STICKY_ROWS_KEY)
    if isinstance(stored, list):
        save_sticky_rows(repo, sorted(set(stored) | {"geometry.autocrop_orient"}))


def migrate_auto_crop_sticky_row(repo: IRepository) -> None:
    """Add Auto Crop to a saved row choice, once. A user who never chose rows gets it from
    DEFAULT_STICKY_IDS, and turning it off after this stays."""
    if repo.get_global_setting(_AUTO_CROP_ROW_MIGRATED_KEY):
        return
    repo.save_global_setting(_AUTO_CROP_ROW_MIGRATED_KEY, True)
    stored = repo.get_global_setting(STICKY_ROWS_KEY)
    if isinstance(stored, list):
        save_sticky_rows(repo, sorted(set(stored) | {"geometry.crop_from_auto"}))


def migrate_carried_chroma_zero(repo: IRepository) -> None:
    """Set a carried Chroma of 0 back to 1, once. A B&W frame hid it and carried it to color
    files, where a switch to Color saved it again; a fresh file then opens gray."""
    if repo.get_global_setting(_CHROMA_ZERO_MIGRATED_KEY):
        return
    repo.save_global_setting(_CHROMA_ZERO_MIGRATED_KEY, True)
    stored = repo.get_global_setting(STICKY_CONFIG_KEY)
    if isinstance(stored, dict) and stored.get("saturation") == 0.0:
        repo.save_global_setting(STICKY_CONFIG_KEY, {**stored, "saturation": float(LabConfig.saturation)})
