from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Dict, NamedTuple, Tuple


class RenderIntent(StrEnum):
    """
    How the Print stage renders the positive.

    PRINT: the full photographic-paper look (the default conversion).
    FLAT:  a low-contrast master for further editing elsewhere. Keeps the
           mask-neutralized inversion, bypasses the creative print decisions
           (auto density/grade, cast removal, toe/shoulder) and the lab, local,
           toning and finish stages.
    """

    PRINT = "print"
    FLAT = "flat"


class BwFilter(StrEnum):
    """A contrast filter on the camera lens, for a B&W print from a color negative (Wratten numbers)."""

    NONE = "none"
    YELLOW_8 = "yellow_8"
    DEEP_YELLOW_15 = "deep_yellow_15"
    ORANGE_21 = "orange_21"
    RED_25 = "red_25"
    YELLOW_GREEN_11 = "yellow_green_11"
    GREEN_58 = "green_58"

    @classmethod
    def _missing_(cls, value: object) -> "BwFilter":
        return cls.NONE


# How a new edit prints its automatic tone. A saved edit keeps the version it was made with, so a
# retune never moves a finished print (print_constants).
TONE_VERSION = 2


@dataclass(frozen=True)
class ExposureConfig:
    """
    Print parameters (Density, Grade, Color).
    """

    density: float = 1.0
    # The print and E-6 transfer curves are an identity at this grade (transfer_grade_ref).
    grade: float = 115.0
    # Per-layer contrast trims in ISO-R points (crossover correction).
    grade_trim_red: float = 0.0
    grade_trim_green: float = 0.0
    grade_trim_blue: float = 0.0
    wb_cyan: float = 0.0
    wb_magenta: float = 0.0
    wb_yellow: float = 0.0
    shadow_cyan: float = 0.0
    shadow_magenta: float = 0.0
    shadow_yellow: float = 0.0
    highlight_cyan: float = 0.0
    highlight_magenta: float = 0.0
    highlight_yellow: float = 0.0
    # Neutral zone density offsets (ΔD, achromatic): + = denser = darker print.
    # Ranges are asymmetric: density is log10, so an equal ΔD reads smaller near d_max.
    shadow_density: float = 0.0
    highlight_density: float = 0.0
    # The Highlight Hold burn that Bake froze, in the hold's own zone. Auto Grade solves its own.
    highlight_hold: float = 0.0
    # A shadow lift fades to nothing at paper black, so the black point barely moves.
    hold_black: bool = False
    # Tone mask: lifts large dark areas and holds back large bright ones, more the farther they sit
    # from mid-gray (contrast_mask_coeffs). [0, 1]; 0 = off.
    contrast_mask_strength: float = 0.0
    # A diffuser under the enlarger lens: the paper sees the light mixed with a blurred copy,
    # so shadows bleed into highlights. [0, 1]; 0 = off; fixed spread (DIFFUSION_PSF).
    diffusion: float = 0.0
    # Split grade: zone contrast in ISO-R points (negative = harder), global
    # value + per-layer trims like Grade.
    shadow_grade: float = 0.0
    highlight_grade: float = 0.0
    shadow_grade_trim_red: float = 0.0
    shadow_grade_trim_green: float = 0.0
    shadow_grade_trim_blue: float = 0.0
    highlight_grade_trim_red: float = 0.0
    highlight_grade_trim_green: float = 0.0
    highlight_grade_trim_blue: float = 0.0
    toe: float = 0.0
    shoulder: float = 0.0
    # Per-layer knee trims on top of the global toe/shoulder (endpoint crossover).
    toe_trim_red: float = 0.0
    toe_trim_green: float = 0.0
    toe_trim_blue: float = 0.0
    shoulder_trim_red: float = 0.0
    shoulder_trim_green: float = 0.0
    shoulder_trim_blue: float = 0.0
    paper_dmin: bool = False
    # On shows the paper's natural Dmax as a lifted black. Consumed inverted as
    # bpc (= not paper_black), so the default keeps black point compensation on.
    paper_black: bool = False
    # Additive trim on the paper's variable midtone gamma (tanh S-curve).
    midtone_gamma: float = 0.0
    # Per-layer Snap trims on top of the global midtone gamma (midtone crossover).
    midtone_gamma_trim_red: float = 0.0
    midtone_gamma_trim_green: float = 0.0
    midtone_gamma_trim_blue: float = 0.0
    # Uniform paper pre-exposure as a fraction of the threshold exposure. [0, 1]; 0 = off.
    preflash: float = 0.0
    cast_removal_strength: float = 0.5
    auto_exposure: bool = True
    auto_normalize_contrast: bool = True
    # Set by a load, a reset or a paste, never by a control (migrate_flat_config).
    tone_version: int = TONE_VERSION
    render_intent: str = RenderIntent.PRINT
    paper_profile: str = "neutral"
    # Density-domain saturation, composed into the dye_mix kernel slot (see
    # papers.py: resolve_saturation_matrix). 1.0 = identity; trims are per-layer.
    dye_separation: float = 1.0
    dye_separation_trim_red: float = 0.0
    dye_separation_trim_green: float = 0.0
    dye_separation_trim_blue: float = 0.0
    # Tapers dye_separation by each pixel's own chroma (see
    # logic.separation_damping_gain). Inert at dye_separation 1.0: it only
    # redistributes that slider's push.
    separation_damping: float = 0.0
    bw_filter: BwFilter = BwFilter.NONE

    def __post_init__(self) -> None:
        """
        Legacy: grade was a 0-5 paper grade (R = 150 - 20*G). ISO R starts at
        50, so a stored value <= 5 is legacy. Convert it with the old ladder.
        """
        if self.grade <= 5.0:
            object.__setattr__(self, "grade", 150.0 - 20.0 * self.grade)
        # Legacy: cast_removal was a bool toggle; MIGRATIONS renames the key, coerce its value.
        if isinstance(self.cast_removal_strength, bool):
            object.__setattr__(self, "cast_removal_strength", 1.0 if self.cast_removal_strength else 0.0)
        object.__setattr__(self, "bw_filter", BwFilter(self.bw_filter))
        object.__setattr__(self, "tone_version", int(self.tone_version))


class ThinPrint(NamedTuple):
    """What an underexposed frame's lift tells the print (features/process/thin.py): its weight, its film
    base and middle in normalized luma."""

    weight: float
    base: float
    middle: float


EXPOSURE_CONSTANTS: Dict[str, Any] = {
    # Max absolute density offset per CMY white-balance slider unit.
    "cmy_max_density": 0.2,
    # Scales the density slider's effect on the exposure pivot.
    "density_multiplier": 0.2,
    # Density the reference tone (assumed_anchor) prints at. The paper S-curve, the zone
    # weights and the regional CMY split centre on it.
    "reference_print_density": 0.75,
    # Auto Density: density the metered anchor prints at (Print Density Target).
    "anchor_target_density": 0.75,
    # Zone Density (ΔD) weights: mid-sparing sigmoids centred in the three-quarter/
    # quarter tones (offsets from reference_print_density), so midtones get neither
    # offset. Mirrored as literals in exposure.wgsl: change both together.
    "zone_density_sharpness": 4.0,
    "zone_density_shadow_offset": 0.75,
    "zone_density_highlight_offset": -0.40,
    # Hold Black: the density span below the paper-black ceiling over which a shadow lift fades.
    "zone_black_hold_taper": 0.6,
    # Normalized midtone of a typical negative in [0,1] log space: the reference tone with Auto
    # Density off, and the center it pulls toward. Only the typical reading works here: any other
    # value leaves (1 - anchor_meter_strength) of the difference in every print.
    "assumed_anchor": 0.55,
    # ISO R bounds: hardest and softest grade allowed.
    "iso_r_min": 50.0,
    "iso_r_max": 180.0,
    # Bounds on the per-channel straight-line slope k.
    "slope_min": 2.0,
    "slope_max": 10.0,
    # An underexposed negative (features/process/thin.py): the most print density Auto Grade gives per
    # negative density, the gamma where it starts to ease toward that, and the lightest print density for
    # the frame's middle.
    "thin_max_gamma": 3.5,
    "thin_gamma_knee": 2.2,
    "thin_mid_density": 1.35,
    # The paper toe it softens to, and the density its film base prints at with the least room under D_max.
    "thin_toe_sharpness": 3.6,
    "thin_black_density": 1.97,
    "thin_black_room": 0.15,
    # Physical paper black (D_max) and paper white (D_min) densities.
    "d_max": 2.3,
    "d_min": 0.06,
    # Global multiplier on the toe and shoulder slider values.
    "toe_shoulder_strength": 0.85,
    # Asymmetric H&D print curve: a straight midtone of slope k between a toe
    # (shadow roll-off to d_max) and a shoulder (highlight roll-off to d_min),
    # each a smooth softplus bound of sharpness *_sharpness_base.
    "toe_sharpness_base": 6.0,
    "shoulder_sharpness_base": 3.0,
    # Density moved per slider unit: d_max_eff = d_max - toe*this,
    # d_min_eff = d_min + shoulder*this. toe_height is larger because density is
    # log10, so a ΔD near d_max reads smaller in L* than the same ΔD near d_min.
    "toe_height": 0.90,
    "shoulder_height": 0.35,
    # k = grade_contrast_scale * density_range / (ISO_R/100). Calibrated so R115
    # reproduces the legacy mid-curve slope.
    "grade_contrast_scale": 2.9,
    # Side length of the block-median pre-filter grid for exposure analysis.
    "analysis_grid": 1024,
    # Base percentile clip on the luma-range histogram analysis.
    "base_luma_clip": 0.01,
    # Neutral per-tail clip for per-channel balance (orange-mask cast removal),
    # independent of luma range. The slider spans percentiles around this.
    "base_color_clip": 1.0,
    # Scan-exposure warning: linear level treated as sensor-white clipping. Film
    # base and scene shadows sit near sensor white, so clipped pixels collapse
    # distinct densities to D=0.
    "scan_clip_level": 0.99,
    # Per-channel clipped fraction above which the Analysis panel warns.
    "scan_clip_warn": 0.01,
    # Cast Removal neutral axis: per-channel refs at a highlight/midtone/shadow luma
    # band, each over the band's lowest-chroma pixels. R/B fit green's axis with a
    # quadratic through all three, else a line through mid+shadow. Bands are
    # normalized luma.
    "neutral_axis_highlight_band": (0.10, 0.30),
    "neutral_axis_mid_band": (0.40, 0.60),
    "neutral_axis_shadow_band": (0.72, 0.92),
    # Lowest-chroma fraction of each band kept as the near-neutral set.
    "neutral_axis_chroma_quantile": 0.30,
    # Above this median corrected chroma (pass 2) the set is not trustworthy:
    # fall back to the shadow-only tie.
    "neutral_axis_chroma_cap": 0.29,
    # Pass-1 chroma ceiling: admits strong correctable casts, rejects saturated content.
    "neutral_axis_first_pass_cap": 0.55,
    "neutral_axis_min_pixels": 64,
    # Foliage sector: cells whose offset from the stretched neutral exceeds this chroma at a
    # hue in this range never enter a near-neutral set. Hue is atan2(-s, t) in degrees, with
    # t = (dR + dB) / 2 and s = (dR - dB) / 2 the offsets from green: 0 is green, 45 yellow.
    "neutral_axis_foliage_chroma": 0.03,
    "neutral_axis_foliage_hue": (-25.0, 80.0),
    # Sky and water sector, the same rule from azure to blue. A clear sky pales toward the horizon,
    # so its palest cells are a band's lowest-chroma set; the floor sits above a film or process cast.
    "neutral_axis_sky_chroma": 0.06,
    "neutral_axis_sky_hue": (-150.0, -60.0),
    # Confidence sample-size half-point: the size term is n / (n + this).
    "neutral_axis_confidence_n0": 256,
    # Mid/shadow deviation-difference dead zone (a plausible crossover passes free)
    # and the roll-off width of the confidence agreement term beyond it.
    "neutral_axis_agreement_deadzone": 0.10,
    "neutral_axis_agreement_scale": 0.20,
    # Interdecile width of a near-neutral set's R-G and B-G offsets: a wide set holds colored
    # content beside its grays, so confidence rolls off past the dead zone over the scale.
    "neutral_axis_width_deadzone": 0.15,
    "neutral_axis_width_scale": 0.30,
    # Width (percentile points) of the luma-extreme band the same-pixel color
    # floor refs read; Color Clip sets the band's depth.
    "color_bounds_band_width": 4.0,
    # Clamp on each channel's deviation from green at any anchor.
    "midtone_cast_max_offset": 0.2,
    # Curvature clamp (fraction of slope, <0.5): keeps the per-channel core
    # monotonic on [0,1].
    "neutral_axis_curv_max_ratio": 0.45,
    # Gain clamp for the transparency-path affine cast solve (and its reciprocal):
    # bounds the correction when green's midtone and shadow refs sit close together.
    "cast_affine_gain_limit": 2.0,
    # Activity gate shared by the anchor and textural-range meters: the grid is tiled
    # into sectors of 2x2 blocks of activity_block cells, and a sector votes only if
    # its block means span more than this log10 density (about a third of a stop on a
    # colour negative), so rebate, sky and walls drop out. Below activity_min_fraction
    # of sectors passing, every cell votes.
    "activity_block": 8,
    "activity_gate_density": 0.05,
    "activity_min_fraction": 0.05,
    # Per-tail percentile trim of the textured-cell window the anchor is placed from.
    "anchor_trim_clip": 5.0,
    # Safety band around assumed_anchor that clamps the auto-metered result.
    "anchor_meter_band": 0.12,
    # Auto Density: fraction of the distance from assumed_anchor toward the
    # metered anchor that is applied.
    "anchor_meter_strength": 0.2,
    # Grade-coupled baseline roll-off: toe_eff += this * slope_norm, so hard
    # grades get more toe. The 0.35/0.90 factor holds the baseline ΔD
    # (this * toe_height) constant against the perceptual toe_height.
    "toe_grade_strength": 0.15 * 0.35 / 0.90,
    "shoulder_grade_strength": 0.12,
    # Auto Grade: effective_range = K * floor_ceil * ((1 - s) + s * nominal / textural).
    "auto_grade_target": 0.85,
    # Auto Grade adaptation strength s: 0 = fixed paper, 1 = every frame's textural
    # range prints alike. Alkofer (US 4,731,671) corrects 60-80% toward the norm.
    "auto_grade_strength": 0.4,
    # Cap on the textural range's print span, as a multiple of a normal negative's.
    "auto_grade_max_overfill": 1.2,
    # Textural (P10-P90) density range of a normal negative, log10 D: the norm the
    # grade is shrunk toward.
    "auto_grade_nominal_range": 0.9,
    # floor_ceil/textural ratio of a normal negative; sizes the unmetered fallback.
    "auto_grade_nominal_ratio": 1.5,
    # Percentile margin for the "textural" scene range (rejects speculars and dust).
    "textural_range_clip": 10.0,
    # Auto Grade shadow reach: the dark tail of the textured cells (this percentile of
    # the normalized luma) must print at least this straight-line density; the grade
    # only ever goes harder for it (Gindele, US 7,113,649).
    "shadow_reach_percentile": 99.0,
    "shadow_reach_density": 1.9,
    # Auto Grade highlight hold, the soft-exposure half of a split-grade print: the bright
    # tail of the textured cells (this percentile) must print at least this density above the
    # paper base, met by an automatic highlight zone burn (never a lift), capped at
    # highlight_hold_max. 0 = off.
    "highlight_hold_percentile": 2.0,
    "highlight_hold_density": 0.10,
    "highlight_hold_max": 0.5,
    # Center of the hold's own zone, from reference_print_density: just past paper white, with
    # zone_density_sharpness. A burn takes contrast where its weight falls, so centered in the
    # Zone Density highlight zone it flattened the light midtones.
    "highlight_hold_zone_offset": -0.85,
    # Auto Grade shadow hold: a partial shadow lift (never a burn) on Shadow Reach's tail past
    # its line plus the overshoot, capped at shadow_hold_max. 0 = off.
    "shadow_hold_strength": 0.40,
    "shadow_hold_overshoot": 0.15,
    "shadow_hold_max": 0.3,
    # Preflash threshold: the density above paper white that the ISO R range starts at.
    "preflash_threshold_density": 0.04,
    # Flat / digital-intermediate master (RenderIntent.FLAT). A log-video master:
    # the normalized log signal becomes the code value directly, with no 10^-D
    # decode and no sRGB OETF, so it stays flat and fully invertible.
    # code = clip(flat_log_lift + flat_log_gain*(1 - val), 0, 1). Fixed, with no
    # per-frame metering, so a roll of equal scans renders identically.
    # Log-master contrast; <1 keeps it flat.
    "flat_log_gain": 0.65,
    # Code value the scene shadow (val=1) lands on.
    "flat_log_lift": 0.10,
    # Variable-gamma paper S-curve. Extra local gamma at the midtone centre via
    # v += gamma*width*tanh((v - v_star)/width), easing to zero toward the toe and
    # shoulder, like a real paper curve. Anchor-preserving.
    # Extra midtone gamma at the centre (0 disables the S-shape).
    "paper_midtone_gamma": 0.05,
    # Density half-width over which that boost eases to the tails.
    "paper_gamma_width": 0.6,
    # Chroma (RMS dye-density spread above paper base) that Separation Damping
    # leaves untouched: below it a pixel takes the full Dye Separation push, above
    # it the inverse. Both ends are failure modes: too high and every pixel takes
    # the same push (the frame-wide matrix again), too low and the crossing leaves
    # the picture. Inlined as a WGSL literal: change both.
    "separation_damping_ref_spread": 0.35,
}

# What a version 1 edit prints with: a darker reference tone, and the Highlight Hold burn in the
# Zone Density highlight zone.
_TONE_1: Dict[str, float] = {
    "assumed_anchor": 0.46,
    "highlight_hold_zone_offset": EXPOSURE_CONSTANTS["zone_density_highlight_offset"],
}


def print_constants(tone_version: int = TONE_VERSION) -> Dict[str, Any]:
    """EXPOSURE_CONSTANTS as an edit of *tone_version* prints with them; the shared dict itself for
    the current version."""
    return EXPOSURE_CONSTANTS if tone_version >= TONE_VERSION else {**EXPOSURE_CONSTANTS, **_TONE_1}


# Auto Density / Auto Grade targets the user can retune (Set Targets dialog).
# App-global, not per-image: one calibration per install. key -> (min, max).
TUNABLE_TARGETS: Dict[str, Tuple[float, float]] = {
    "anchor_target_density": (0.4, 1.1),
    "anchor_meter_strength": (0.0, 1.0),
    "anchor_meter_band": (0.0, 0.4),
    "auto_grade_target": (0.4, 1.2),
    "auto_grade_strength": (0.0, 1.0),
    "shadow_reach_density": (1.4, 2.2),
    "highlight_hold_density": (0.0, 0.4),
    "shadow_hold_strength": (0.0, 1.0),
}
DEFAULT_TARGETS: Dict[str, float] = {k: float(EXPOSURE_CONSTANTS[k]) for k in TUNABLE_TARGETS}

# Render caches key on config hashes, which don't see a global-constant edit.
# Both engines fold this into the exposure stage's key so it re-runs.
TARGETS_REVISION = 0


def apply_targets(values: Dict[str, float]) -> None:
    """Overlay user target overrides onto EXPOSURE_CONSTANTS; invalidates render caches."""
    global TARGETS_REVISION
    EXPOSURE_CONSTANTS.update({k: float(v) for k, v in values.items() if k in TUNABLE_TARGETS})
    TARGETS_REVISION += 1
