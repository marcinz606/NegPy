"""
Backward-compat migrations for persisted configs (edits.db rows, .negpy sidecars,
export presets). Every legacy key rename, value rewrite and retired-field drop
belongs here — add new ones to this module, not to ``from_flat_dict``.

Not here: coercions that must run on *every* construction rather than only on load
— ``ExposureConfig.__post_init__`` (legacy 0-5 paper grade → ISO R, cast_removal
bool → strength), ``ProcessConfig.__post_init__`` (pre-rename process-mode names,
which also arrive from sticky settings and asset dicts) and the tuple-rehydrating
``__post_init__``s. String literals only (no ``domain.models`` import — that module
imports this one).

Also not here: migrations that rewrite *rows* rather than a config payload, since those
need a repository and this module stays dependency-free. They live in
``services/assets/migrations/``, one module per migration. A one-time value rewrite
there needs a done flag rather than a per-load equality check, since a load can't tell
a legacy row from a value the user just saved.
"""

import math
from typing import Any, Dict

# Old field name → new field name.
KEY_RENAMES: Dict[str, str] = {
    "export_border_size": "border_size",
    "export_border_color": "border_color",
    # Shadow-neutral + density-balance became Cast Removal, then Cast Removal
    # became a 0..1 strength (bool coerced in ExposureConfig.__post_init__).
    "auto_shadow_neutral": "cast_removal_strength",
    "cast_removal": "cast_removal_strength",
    # D-Range Clip split into luma + color clips; the old slider is the luma axis.
    "drange_clip": "luma_range_clip",
    # The frame-wide density control (ex "Print Saturation") absorbed the per-pixel
    # one and took its name (see the pop in migrate_flat_config).
    "density_saturation": "dye_separation",
    "density_saturation_trim_red": "dye_separation_trim_red",
    "density_saturation_trim_green": "dye_separation_trim_green",
    "density_saturation_trim_blue": "dye_separation_trim_blue",
    "use_colour_average": "use_color_average",
    # An old save with True and no rect lands armed, so it resolves on the next render.
    "manual_crop_rect": "crop_rect",
    "auto_crop_enabled": "crop_from_auto",
    # Lens distortion moved from the rig's flat-field profile to the per-image geometry.
    "k1": "distortion_k1",
}

# Fields removed over time. Old saves still carry them, so drop them silently and
# keep the warning for truly unknown keys.
DROPPED_KEYS: frozenset[str] = frozenset(
    {
        "flare",  # veiling-glare floor
        "toe_width",  # Toe and Shoulder set the knee shape
        "shoulder_width",
        "toe_width_trim_red",
        "toe_width_trim_green",
        "toe_width_trim_blue",
        "shoulder_width_trim_red",
        "shoulder_width_trim_green",
        "shoulder_width_trim_blue",
        "ir_inpaint_radius",  # IR stroke synthesis, replaced by score-weighted fill
        "ir_method",  # one IR reconstruction method left
        "auto_cast_removal",  # cast removal became always-on
        "DEFAULT_MATRIX",  # serialized crosstalk default, never a real field
        "surround",  # dim-surround print gamma, removed in #432 (replaced by Snap)
        "density_chroma_damping",
        "density_divergence_damping",
        "chroma_damping",  # Dye Mute, first form
        "density_saturation_damping",
        "density_damping_spatial",
        "vibrance",  # Lab Vibrance, retired in favour of the per-pixel Dye Separation
        # Flat-field moved from a reference *path* to an opaque profile_id. The DB
        # migration rewrites the edits it can reach; this drops the legacy key from
        # sidecars and presets that slip through. Those need the profile re-picked.
        "reference_path",
        # Lith's bool became the alt_process enum it shares with Cyanotype
        # (migrate_flat_config reads it before this pop).
        "lith_enabled",
        # Gear presets merged into metadata presets, which store the resolved gear
        # fields rather than a library reference (services/assets/migrations/gear_presets.py).
        "gear_preset_id",
        # Optical-removal exclusions became strokes (dust_exclusion_strokes); the loose
        # patch list they replaced cannot be unpacked as one.
        "dust_exclusions",
        # The Contrast Mask's blur scale (spacer); the tone mask's blur is fixed.
        "mask_blur",
        "mask_spacer",
        # Slide Normalize (a metered stretch through the print curve) was retired: every slide
        # renders through the transfer curve (migrate_flat_config reads it before this pop).
        "e6_normalize",
        # Batch metadata sync: Metadata cards are roll defaults, so every frame already carries the roll's values.
        "sync_to_batch",
        # Narrowband and its bundled input profile became the Pakon print stock (migrate_flat_config).
        "narrowband_scan",
        # Export sharpening: a resized export runs the Lab Sharpening at its final size instead.
        "output_sharpen",
        # The pixel-grid contact sheet; the darkroom sheet keeps its settings app-wide, not per edit.
        "contact_sheet_cell_px",
        "contact_sheet_gap",
        "contact_sheet_margin",
        "contact_sheet_max_tiles",
        "contact_sheet_show_labels",
        "contact_sheet_background_color",
        "contact_sheet_label_color",
        "contact_sheet_template",
        "contact_sheet_default_cell_px",
        "contact_sheet_default_gap",
        "contact_sheet_default_margin",
        "contact_sheet_default_max_tiles",
        "contact_sheet_default_show_labels",
        "contact_sheet_default_background_color",
        "contact_sheet_default_label_color",
        # The on-export bake is now an app-global toggle, not a per-edit field.
        "export_bake_auto_density_grade",
    }
)

# Retired export formats -> the closest surviving one. DNG maps to TIFF, the other
# 16-bit master, so a saved DNG preset keeps its bit depth instead of 8-bit JPEG.
RETIRED_EXPORT_FORMATS: Dict[str, str] = {"DNG": "TIFF"}

# Crosstalk profile display names, old -> current; Portra stays in the name, its datasheets were not re-issued.
# Applied in ProcessConfig.__post_init__, not migrate_flat_config: roll defaults overlay the field raw.
CROSSTALK_PROFILE_RENAMES: Dict[str, str] = {
    "Default": "Generic C41",
    "Kodak Portra 160 (approx)": "Kodak Ektacolor Pro 160 / Portra 160 (approx)",
    "Kodak Portra 400 (approx)": "Kodak Ektacolor Pro 400 / Portra 400 (approx)",
    "Kodak Portra 800 (approx)": "Kodak Ektacolor Pro 800 / Portra 800 (approx)",
}


def migrate_export_fmt(fmt: str) -> str:
    return RETIRED_EXPORT_FORMATS.get(fmt, fmt)


def migrate_paper_ratio(ratio: str) -> str:
    """Free is a crop ratio; a saved Free paper ratio exports a square page, so it reads as Original."""
    return "Original" if ratio == "Free" else ratio


def migrate_flat_config(data: Dict[str, Any]) -> Dict[str, Any]:
    """Rewrite a flat config dict from any older NegPy version in place, and return it.

    Value rewrites run before DROPPED_KEYS is popped — several of them read a key
    on their way to deleting it.
    """
    # The per-pixel Dye Separation merged into the frame-wide control and took its
    # name, so the same key means different things either side of the merge and an old
    # ±0.5 value would read as heavy desaturation. A dict carrying density_saturation
    # predates the merge, and anything under the new slider floor (0.25) can only be
    # the old signed control. Drop those before the rename writes that key.
    # Not DROPPED_KEYS: those pops run last and would take it back out.
    if "density_saturation" in data or float(data.get("dye_separation", 1.0)) < 0.25:
        data.pop("dye_separation", None)
    data.pop("density_vibrance", None)

    for old_key, new_key in KEY_RENAMES.items():
        if old_key in data:
            data[new_key] = data.pop(old_key)

    # Slide Normalize retired. A normalized slide keeps a metered render: Auto Density and
    # Auto Grade on, on the transfer curve. On a raw slide both were inert, so they start off
    # as a slide now does. The key goes on the next save, so this runs once per row.
    if "e6_normalize" in data and str(data.get("process_mode", "")) in ("Transparency", "E-6"):
        if bool(data["e6_normalize"]):
            data["auto_exposure"] = data["auto_normalize_contrast"] = True
        elif not data.get("positive_source"):
            data["auto_exposure"] = data["auto_normalize_contrast"] = False

    # The linear Contrast Mask (gamma ±0.5) became the one-way tone mask (strength 0..1). Its
    # positive side maps across the range; the contrast boost (negative) has no equivalent.
    if "contrast_mask" in data:
        legacy = float(data.pop("contrast_mask") or 0.0)
        data.setdefault("contrast_mask_strength", min(max(legacy, 0.0) / 0.5, 1.0))

    # True Black (BPC on) renamed to Paper Black with inverted polarity.
    if "true_black" in data:
        data["paper_black"] = not bool(data.pop("true_black"))

    # Single roll-average toggle split into independent luma + color axes.
    if "use_roll_average" in data:
        legacy = bool(data.pop("use_roll_average"))
        data.setdefault("use_luma_average", legacy)
        data.setdefault("use_color_average", legacy)

    if "lens_from_metadata" in data:
        legacy = bool(data.pop("lens_from_metadata"))
        data.setdefault("lens_distortion_from_metadata", legacy)
        data.setdefault("lens_ca_from_metadata", legacy)

    # Lab "Separation" moved to ProcessConfig crosstalk: the 1.0-2.0 slider maps to
    # strength 0-1. crosstalk_matrix/crosstalk_profile keep their names and re-route
    # by field membership; the old serialized DEFAULT_MATRIX field is dropped.
    if "color_separation" in data and "crosstalk_strength" not in data:
        data["crosstalk_strength"] = min(max(float(data.pop("color_separation")) - 1.0, 0.0), 1.0)
    data.pop("color_separation", None)

    # Vignette became an exposure-domain burn: old ±1 strength (neg = darken) maps
    # to stops (pos = burn) with an approximate look-preserving factor.
    if "vignette_strength" in data and "vignette_stops" not in data:
        data["vignette_stops"] = -2.0 * float(data.pop("vignette_strength"))
    data.pop("vignette_strength", None)

    # The filed carrier's toggle folded into carrier_width (0 = off). An old save
    # serialized both keys, so a stored width of 2.0 with the toggle off would read
    # as "on" under the new width>0 gating. Force the width to 0.
    if "carrier_enabled" in data and not data.pop("carrier_enabled"):
        data["carrier_width"] = 0.0

    if "use_original_res" in data and "export_resolution_mode" not in data:
        data["export_resolution_mode"] = "original" if data.pop("use_original_res") else "print"
    else:
        data.pop("use_original_res", None)

    if "same_as_source" in data and "output_mode" not in data:
        data["output_mode"] = "same_as_source" if data.pop("same_as_source") else "absolute"
    else:
        data.pop("same_as_source", None)

    # Metadata: migrate legacy combined override fields to structured gear fields.
    if data.get("camera_override") and not data.get("camera_model"):
        co = str(data.pop("camera_override", "")).strip()
        if co and not data.get("camera_make"):
            parts = co.split(None, 1)
            if len(parts) == 2:
                data["camera_make"], data["camera_model"] = parts[0], parts[1]
            else:
                data["camera_model"] = co
        elif co:
            data["camera_model"] = co
    else:
        data.pop("camera_override", None)
    if data.get("lens_override") and not data.get("lens_model"):
        data["lens_model"] = str(data.pop("lens_override", "")).strip()
    else:
        data.pop("lens_override", None)

    # Lith and Cyanotype are mutually exclusive, so the panel keeps one enum instead
    # of a bool each. The three lith_* sliders kept their names.
    if "lith_enabled" in data and "alt_process" not in data:
        data["alt_process"] = "lith" if data["lith_enabled"] else "none"

    # Narrowband applied RGBScan.icc on a negative's print, which the Pakon stock reproduces on
    # Digital's curve. Another stock or a slide or B&W edit keeps its paper.
    if (
        data.get("narrowband_scan")
        and str(data.get("process_mode", "")) not in ("B&W Negative", "B&W", "Transparency", "E-6")
        and data.get("paper_profile", "neutral") == "neutral"
    ):
        data["paper_profile"] = "pakon"

    # A print edit with toe_width set its knee softness by the widths, which Toe and Shoulder set now.
    # Each slider takes the value that prints closest to its width's knee; a negative Shoulder did nothing.
    if "toe_width" in data and str(data.get("process_mode", "")) not in ("Transparency", "E-6") and not data.get("positive_source"):

        def _width(key: str) -> float:
            return max(float(data.get(key) or 2.5), 0.1)

        def _clamp(value: float) -> float:
            return min(max(value, -1.0), 1.0)

        data["toe"] = _clamp(float(data.get("toe", 0.0)) + 0.12 * (_width("toe_width") - 2.5))
        data["shoulder"] = _clamp(1.4 * max(float(data.get("shoulder", 0.0)), 0.0) + math.log(_width("shoulder_width") / 2.5, 1.9))

    # An edit saved before the automatic tone was retuned prints as it did (ExposureConfig.tone_version).
    data.setdefault("tone_version", 1)

    # A saved edit from before Thin Negatives keeps its look.
    if "process_mode" in data:
        data.setdefault("thin_correction", 0.0)

    if "export_fmt" in data:
        data["export_fmt"] = migrate_export_fmt(str(data["export_fmt"]))

    for key in DROPPED_KEYS:
        data.pop(key, None)

    return data
