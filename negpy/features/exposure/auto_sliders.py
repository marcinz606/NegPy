"""Auto Density and Auto Grade on their sliders.

The stored value is an offset on the meter; the slider shows meter + offset, and an edit
converts back. A toggle flips only the flag.
"""

from dataclasses import replace
from typing import Any, Container, Dict, Mapping, Optional, Tuple

from negpy.features.exposure.logic import (
    auto_base_slope,
    auto_highlight_from_metrics,
    auto_shadow_from_metrics,
    compute_pivot,
    curve_params_from_metrics,
    effective_grade_range,
    effective_midtone_gamma,
    grade_to_slope,
    slope_to_grade,
    thin_pivot,
    thin_slope_factor,
)
from negpy.features.exposure.models import EXPOSURE_CONSTANTS, TONE_VERSION, ExposureConfig
from negpy.features.exposure.papers import effective_constants, effective_paper_profile, slope_gain

# The offsets at which the meter alone decides.
NEUTRAL: Dict[str, float] = {f: float(getattr(ExposureConfig(), f)) for f in ("density", "grade", "shadow_density", "highlight_density")}

# What print_shown_values gives: the sliders', and the burn that no slider holds but Bake freezes.
SHOWN: Tuple[str, ...] = (*NEUTRAL, "highlight_hold")


def _paper(exposure: ExposureConfig, process_mode: Optional[str], metrics: Mapping[str, Any]) -> Tuple[Any, float]:
    profile = effective_paper_profile(exposure.paper_profile, process_mode, exposure.tone_version, metrics.get("thin_black"))
    return profile, (profile.d_min if exposure.paper_dmin else 0.0)


def _density_shift(exposure: ExposureConfig, process_mode: Optional[str], metrics: Mapping[str, Any]) -> Optional[float]:
    """Print Density the metered anchor is worth: the gap between the metered and the
    reference pivot at green's slope, as compute_pivot is linear in density."""
    anchor = metrics.get("metered_anchor")
    if not exposure.auto_exposure or anchor is None:
        return None
    profile, d_min = _paper(exposure, process_mode, metrics)
    slope = curve_params_from_metrics(exposure, process_mode, metrics)[0][1]
    mg = effective_midtone_gamma(profile, exposure.midtone_gamma)
    metered = thin_pivot(slope, 1.0, d_min, float(anchor), profile, mg, metrics.get("thin_black"))
    gap = metered - compute_pivot(slope, 1.0, d_min, paper=profile)
    return gap / float(effective_constants(profile)["density_multiplier"])


def _auto_slope(exposure: ExposureConfig, process_mode: Optional[str], metrics: Mapping[str, Any]) -> Optional[float]:
    lum_range, textural = metrics.get("norm_density_range"), metrics.get("textural_range")
    if not exposure.auto_normalize_contrast or lum_range is None or textural is None:
        return None
    profile, d_min = _paper(exposure, process_mode, metrics)
    anchor = metrics.get("metered_anchor") if exposure.auto_exposure else None
    mg = effective_midtone_gamma(profile, exposure.midtone_gamma)
    slope = auto_base_slope(exposure.grade, True, lum_range, textural, metrics.get("shadow_point"), anchor, d_min, profile, mg)
    return slope * _thin_factor(exposure, process_mode, metrics)


def _thin_factor(exposure: ExposureConfig, process_mode: Optional[str], metrics: Mapping[str, Any]) -> float:
    profile, d_min = _paper(exposure, process_mode, metrics)
    anchor = metrics.get("metered_anchor") if exposure.auto_exposure else None
    mg = effective_midtone_gamma(profile, exposure.midtone_gamma)
    meters = (metrics.get("norm_density_range"), metrics.get("textural_range"), metrics.get("shadow_point"))
    return thin_slope_factor(metrics.get("thin_black"), *meters, anchor, d_min, profile, mg)


def print_shown_values(
    exposure: ExposureConfig, process_mode: Optional[str], metrics: Mapping[str, Any], fields: Container[str] = SHOWN
) -> Dict[str, float]:
    """Manual-equivalent value of each slider in `fields` that an auto drives, for the autos that
    are on and metered. Grade is the ISO R that prints the auto's slope on the frame's own range."""
    shown: Dict[str, float] = {}
    shift = _density_shift(exposure, process_mode, metrics) if "density" in fields else None
    if shift is not None:
        shown["density"] = exposure.density - shift
    slope = _auto_slope(exposure, process_mode, metrics) if "grade" in fields else None
    if slope is not None:
        shown["grade"] = slope_to_grade(slope, metrics["norm_density_range"], slope_gain(_paper(exposure, process_mode, metrics)[0]))
    if exposure.auto_normalize_contrast and metrics.get("highlight_point") is not None:
        if exposure.tone_version >= TONE_VERSION:
            if "highlight_hold" in fields:
                shown["highlight_hold"] = auto_highlight_from_metrics(exposure, process_mode, metrics)
        elif "highlight_density" in fields:  # version 1 burns in the slider's own zone
            shown["highlight_density"] = exposure.highlight_density + auto_highlight_from_metrics(exposure, process_mode, metrics)
    if "shadow_density" in fields and exposure.auto_normalize_contrast and metrics.get("shadow_point") is not None:
        shown["shadow_density"] = exposure.shadow_density + auto_shadow_from_metrics(exposure, process_mode, metrics)
    return shown


def print_stored_value(
    exposure: ExposureConfig, process_mode: Optional[str], metrics: Mapping[str, Any], field: str, shown: float
) -> float:
    """Inverse of print_shown_values for one field."""
    if field == "density":
        shift = _density_shift(exposure, process_mode, metrics)
        return shown if shift is None else shown + shift
    if field == "grade":
        if _auto_slope(exposure, process_mode, metrics) is None:
            return shown
        lum_range = metrics["norm_density_range"]
        r_eff = effective_grade_range(True, lum_range, metrics["textural_range"])
        gain = slope_gain(_paper(exposure, process_mode, metrics)[0])
        thin = _thin_factor(exposure, process_mode, metrics)
        slope = grade_to_slope(shown, lum_range, gain) / thin
        # Under the Shadow Reach floor a softer grade is the ISO R ratio on the floored meter slope.
        floored = _auto_slope(replace(exposure, grade=NEUTRAL["grade"]), process_mode, metrics) / thin
        if slope < floored and floored > grade_to_slope(NEUTRAL["grade"], r_eff, gain):
            return min(NEUTRAL["grade"] * floored / slope, float(EXPOSURE_CONSTANTS["iso_r_max"]))
        return slope_to_grade(slope, r_eff, gain)
    if field == "highlight_density" and "highlight_density" in print_shown_values(exposure, process_mode, metrics, (field,)):
        return shown - auto_highlight_from_metrics(exposure, process_mode, metrics)
    if field == "shadow_density" and exposure.auto_normalize_contrast and metrics.get("shadow_point") is not None:
        return shown - auto_shadow_from_metrics(exposure, process_mode, metrics)
    return shown


def grade_at_softest(exposure: ExposureConfig, process_mode: Optional[str], metrics: Mapping[str, Any]) -> bool:
    """Whether the frame prints its softest slope while the Grade slider still shows travel
    toward the soft end: a flat negative reaches the slope floor before R180."""
    if metrics.get("norm_density_range") is None:
        return False
    softest = float(EXPOSURE_CONSTANTS["iso_r_max"])
    if print_shown_values(exposure, process_mode, metrics, ("grade",)).get("grade", exposure.grade) >= softest - 0.5:
        return False
    slope = curve_params_from_metrics(exposure, process_mode, metrics)[0][1]
    return slope <= curve_params_from_metrics(replace(exposure, grade=softest), process_mode, metrics)[0][1] + 1e-6
