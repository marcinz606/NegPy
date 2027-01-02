"""
Darkroom paper profiles — per-paper overrides of the H&D print character.

A profile overrides a few EXPOSURE_CONSTANTS keys (the paper's characteristic
curve) plus optional color terms. It only sets the curve *shape*; Grade still
owns contrast and Density/toe/shoulder still trim on top. The default profile
reproduces EXPOSURE_CONSTANTS exactly. B&W profiles are tonal only under normal
development (the B&W path collapses to luminance, so the RA4 color terms are
inert — paper tone is a Toning job). The exception is Lith: `lith_path` is the paper's
infectious-development color and the only color term a B&W profile acts on.

A profile whose comment names a datasheet is fitted to it with scripts/fit_paper_profile.py,
which renders through print_curve at the slope the Grade gives the curve's ISO R (accept when
RMS ≤ ~0.05 D). The others were loosely mapped from datasheets: mainly d_max is grounded, and
their knee/midtone values are light touches for character. paper_midtone_gamma stays within
±0.25, because Snap and its per-layer trims add to it below the kernel's |gamma| < 1 bound.
"""

from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from negpy.features.exposure.models import EXPOSURE_CONSTANTS, TONE_VERSION, ThinPrint, print_constants
from negpy.features.exposure.print_lut import DyeLut, DyeMatrix, DyeMatrixRows, PrintColor, PrintLut, flat_matrix, load_print_lut
from negpy.features.process.models import ProcessMode
from negpy.kernel.system.i18n import mark

DEFAULT_PROFILE_KEY = "neutral"

_IDENTITY_DYE: DyeMatrixRows = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))

# Lith hue path: four (a*, b*) anchors at the density fractions in
# LITH_CONSTANTS["path_u"], reading peach, ochre, olive, neutral. The olive knot is not
# decorative: the green transition between warm highlights and cold blacks is the
# signature of a lith print on warmtone paper.
LithPath = Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], Tuple[float, float]]

# The default belongs to the *Digital* profile, so it stays restrained: a hint of warmth,
# not a look. Pick a warmtone paper to get the color.
_DEFAULT_LITH_PATH: LithPath = ((4.0, 8.0), (2.0, 8.0), (-1.0, 4.0), (0.0, 0.0))

# A color stock's dyes are a LUT baked by scripts/build_print_luts.py (negpy/features/exposure/print_luts/):
# a datasheet's spectral dye density curves, or a minilab's measured profile. Stocks on one datasheet's
# dyes share its LUT.

# Paper-character keys a profile overrides in the effective constants dict.
_TONAL_KEYS = (
    "d_max",
    "d_min",
    "toe_sharpness_base",
    "shoulder_sharpness_base",
    "toe_height",
    "shoulder_height",
    "paper_midtone_gamma",
    "paper_gamma_width",
)


@dataclass(frozen=True)
class PaperProfile:
    """
    One paper's print character. Tonal fields default to the current
    EXPOSURE_CONSTANTS values; color fields are identity (neutral).

    channel_gamma — per-channel (R, G, B) slope multipliers (dye-layer contrast
    crossover), relative to G = 1. slope_gain — the straight-line slope over the one the
    Grade gives, for a paper whose knees take much of its ISO R. base_tint_cmy — per-channel
    (C, M, Y) additions to the minimum density floor (shows in highlights). print_color — the stock's dyes: a
    DyeMatrix coupling D_rgb = M · D_dye above base, or a DyeLut from dye density to color.
    d_max_drop — how far each layer's (R, G, B) maximum dye density sits below d_max, in the
    kernel's dye densities, for a stock whose layers run out at different densities.
    lith_path — the paper's lith color path, read by the Lith stage.
    kind picks the process mode the paper shows in; medium is its group in the dropdown;
    short names it on a paper test strip band. tone_version is the edit's, not the stock's.
    """

    label: str
    short: str = ""
    kind: str = "ra4"  # "default" | "bw" | "ra4"
    medium: str = "paper"  # "digital" | "paper" | "film"
    d_max: float = EXPOSURE_CONSTANTS["d_max"]
    d_min: float = EXPOSURE_CONSTANTS["d_min"]
    toe_sharpness_base: float = EXPOSURE_CONSTANTS["toe_sharpness_base"]
    shoulder_sharpness_base: float = EXPOSURE_CONSTANTS["shoulder_sharpness_base"]
    toe_height: float = EXPOSURE_CONSTANTS["toe_height"]
    shoulder_height: float = EXPOSURE_CONSTANTS["shoulder_height"]
    paper_midtone_gamma: float = EXPOSURE_CONSTANTS["paper_midtone_gamma"]
    paper_gamma_width: float = EXPOSURE_CONSTANTS["paper_gamma_width"]
    channel_gamma: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    slope_gain: float = 1.0
    base_tint_cmy: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    d_max_drop: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    print_color: PrintColor = DyeMatrix(_IDENTITY_DYE)
    lith_path: LithPath = _DEFAULT_LITH_PATH
    tone_version: int = TONE_VERSION
    # An underexposed frame's softer toe_sharpness_base, from effective_paper_profile.
    thin_toe: float | None = None


PAPER_PROFILES: Dict[str, PaperProfile] = {
    DEFAULT_PROFILE_KEY: PaperProfile(label=mark("Digital (Adobe RGB)"), short=mark("Digital"), kind="default", medium="digital"),
    # Digital's curve with a Pakon minilab's colors: the LUT is RGBScan.icc applied to Digital's print.
    "pakon": PaperProfile(label=mark("Digital (Pakon)"), short="Pakon", kind="ra4", medium="digital", print_color=DyeLut("pakon")),
    # A Frontier 350/370's file output, from its own tables, with a neutral gray axis. The curve shape is fitted to its
    # gray curve on the print density axis (543 codes per log E). slope_gain prints L* 90 to 10 over Digital's log E span
    # at the same Grade. The fit's equal-ISO-R gain (1.5) separates the layers so far that warm shadows block in two.
    "frontier": PaperProfile(
        label=mark("Digital (Frontier)"),
        short="Frontier",
        kind="ra4",
        medium="digital",
        d_max=2.52,
        d_min=0.005,
        toe_sharpness_base=3.53,
        shoulder_sharpness_base=1.21,
        paper_midtone_gamma=0.25,
        paper_gamma_width=2.0,
        slope_gain=1.2,
        print_color=DyeLut("frontier"),
    ),
    # Nikon Scan 4's color for an LS-5000 color negative, from its CML4 tables, with a neutral gray axis. The curve shape
    # is fitted to Nikon's gray curve (fixed tone curve, gamma 2.2, CML4); its log E scale is free, because Nikon sets it
    # per frame. slope_gain prints L* 90 to 10 over Digital's log E span at the same Grade.
    "nikon_scan": PaperProfile(
        label=mark("Digital (Nikon Scan)"),
        short="Nikon Scan",
        kind="ra4",
        medium="digital",
        d_max=2.72,
        d_min=0.005,
        toe_sharpness_base=4.72,
        shoulder_sharpness_base=1.22,
        paper_midtone_gamma=-0.21,
        paper_gamma_width=1.28,
        slope_gain=1.6,
        print_color=DyeLut("nikon_scan"),
    ),
    # ── B&W (tonal only) ──────────────────────────────────────────────────────
    "ilford_mg_rc": PaperProfile(
        label="Ilford Multigrade RC",
        short="MG RC",
        toe_sharpness_base=4.0,
        kind="bw",
        # Neutral VC workhorse; Dmax ~2.1, normal contrast.
        d_max=2.10,
        d_min=0.04,
        paper_midtone_gamma=0.15,
        # Multigrade resists lith. Rudman's lithability test reads an incorporated accelerator,
        # which short-circuits the semiquinone cascade, so the restrained default path is right
        # for it.
    ),
    "ilford_fb_classic": PaperProfile(
        label="Ilford Multigrade FB Classic",
        short="MG FB",
        kind="bw",
        # Fitted to Ilford's data sheet (October 2013, glossy), Multigrade filters 0 to 5 in one shape.
        # d_min is an estimate: the sheet plots density above the base.
        d_max=2.08,
        d_min=0.04,
        toe_sharpness_base=5.81,
        shoulder_sharpness_base=2.83,
        paper_midtone_gamma=-0.15,
        paper_gamma_width=1.09,
    ),
    "foma_fomatone": PaperProfile(
        label="Foma Fomatone MG Classic",
        short="Fomatone",
        kind="bw",
        # Warm chlorobromide; gentler rendering, Dmax ~2.0.
        d_max=2.0,
        d_min=0.05,
        toe_sharpness_base=3.5,
        paper_midtone_gamma=0.10,
        # The canonical lith paper: reddish-yellow highlights through an olive transition to
        # green-black shadows (Moersch's per-paper tables).
        lith_path=((14.0, 22.0), (7.0, 26.0), (-8.0, 14.0), (-2.0, 2.0)),
    ),
    "foma_fomabrom": PaperProfile(
        label="Foma Fomabrom Variant",
        short="Fomabrom",
        toe_sharpness_base=4.0,
        kind="bw",
        # Neutral baryta, Dmax 2.0.
        d_max=2.0,
        d_min=0.04,
        paper_midtone_gamma=0.15,
        # Yellowish highlights to greenish black, less colorful than Fomatone.
        lith_path=((6.0, 18.0), (2.0, 18.0), (-9.0, 10.0), (-2.0, 1.0)),
    ),
    # Fitted to Kodak G-26 (seven filter grades, F surface, Dektol 1:2).
    "kodak_polymax_ii": PaperProfile(
        label="Kodak Polymax II RC",
        short="Polymax II",
        kind="bw",
        d_max=2.13,
        d_min=0.062,
        toe_sharpness_base=3.58,
        shoulder_sharpness_base=3.07,
        paper_midtone_gamma=-0.111,
        paper_gamma_width=0.47,
    ),
    # Fitted to Kodak G-4037 (four filter grades, E surface, Dektol 1:2).
    "kodak_polycontrast_iv": PaperProfile(
        label="Kodak Polycontrast IV RC",
        short="Polycontrast IV",
        kind="bw",
        d_max=2.15,
        d_min=0.062,
        toe_sharpness_base=5.99,
        shoulder_sharpness_base=2.96,
        paper_midtone_gamma=-0.148,
        paper_gamma_width=0.85,
    ),
    # ── RA4 color ───────────────────────────────────────────────────────────
    # A Kodak paper prints its datasheet curve at the default Grade. slope_gain is the lowest that fits:
    # more also spreads the layers and brings hard Grades to slope_max.
    "kodak_endura": PaperProfile(
        label="Kodak Endura Premier",
        short="Endura Premier",
        kind="ra4",
        # Neutral, with deep blacks and a punchy midtone S. The datasheet R/G/B diverge only at
        # Dmax, red densest, which cools the deep shadows: d_max is the cyan layer's top and
        # d_max_drop the other two below it, from E-4070's Status A curves read through its dyes.
        # Paper white and its tint are the curves' feet.
        d_max=2.73,
        d_min=0.096,
        toe_sharpness_base=4.53,
        shoulder_sharpness_base=2.25,
        paper_midtone_gamma=0.25,
        paper_gamma_width=2.0,
        slope_gain=1.4,
        base_tint_cmy=(0.009, 0.010, -0.018),
        d_max_drop=(0.0, 0.31, 0.41),
        # Dyes from E-4070's spectral dye density curves, under D50.
        print_color=DyeLut("kodak_e4070"),
    ),
    # Fuji publishes no characteristic curve. The knees are fitted to the grey wedge koraks.nl
    # measured on ADOX Color Mission, a Crystal Archive paper; the midtone is an
    # estimate for a consumer RA4 paper. Paper white, base tint, Dmax and dyes come from
    # Fujifilm's Frontier-PD profile for the paper; the HD stock keeps this curve with its own profile.
    "fuji_crystal": PaperProfile(
        label="Fujicolor Crystal Archive",
        short="Crystal Archive",
        kind="ra4",
        d_max=2.42,
        d_min=0.083,
        toe_sharpness_base=5.96,
        shoulder_sharpness_base=2.89,
        paper_midtone_gamma=0.22,
        base_tint_cmy=(0.008, 0.007, -0.016),
        print_color=DyeLut("fuji_ca_dpii"),
    ),
    "fuji_crystal_hd": PaperProfile(
        label="Fujicolor Crystal Archive HD",
        short="Crystal HD",
        kind="ra4",
        d_max=2.14,
        d_min=0.071,
        toe_sharpness_base=5.96,
        shoulder_sharpness_base=2.89,
        paper_midtone_gamma=0.22,
        base_tint_cmy=(0.015, 0.011, -0.026),
        print_color=DyeLut("fuji_ca_hd"),
    ),
    # Fitted to Kodak E-4021 (Status A R/G/B, shared with Supra Endura), with its dyes: spektrafilm's
    # trace of the 2009 sheet (CC BY-SA 4.0, NOTICE.md), under D50.
    "kodak_portra_endura": PaperProfile(
        label="Kodak Portra Endura",
        short="Portra Endura",
        kind="ra4",
        d_max=2.65,
        d_min=0.093,
        toe_sharpness_base=2.96,
        shoulder_sharpness_base=1.77,
        paper_midtone_gamma=0.215,
        paper_gamma_width=2.0,
        slope_gain=1.2,
        channel_gamma=(0.968, 1.0, 1.013),
        base_tint_cmy=(-0.002, 0.012, -0.009),
        d_max_drop=(0.0, 0.11, 0.44),
        print_color=DyeLut("kodak_e4021"),
    ),
    "kodak_supra_endura": PaperProfile(
        label="Kodak Supra Endura",
        short="Supra Endura",
        kind="ra4",
        d_max=2.60,
        d_min=0.095,
        toe_sharpness_base=5.87,
        shoulder_sharpness_base=1.48,
        paper_midtone_gamma=0.25,
        paper_gamma_width=2.0,
        slope_gain=1.4,
        channel_gamma=(1.008, 1.0, 1.0),
        base_tint_cmy=(0.011, -0.009, -0.003),
        d_max_drop=(0.0, 0.17, 0.34),
        print_color=DyeLut("kodak_e4021"),
    ),
    # Fitted to Kodak E-4020 (Status A R/G/B). Dyes are E-4070's: the E-4020 sheet draws each dye
    # over a density floor in every band, which desaturates past any RA4 print, and spektrafilm's
    # Ultra Endura is the later High Definition paper (E-4044). d_max is the magenta layer's top.
    "kodak_ultra_endura": PaperProfile(
        label="Kodak Ultra Endura",
        short="Ultra Endura",
        kind="ra4",
        d_max=2.69,
        d_min=0.096,
        toe_sharpness_base=5.28,
        shoulder_sharpness_base=2.38,
        paper_midtone_gamma=0.25,
        paper_gamma_width=2.0,
        slope_gain=1.2,
        channel_gamma=(1.109, 1.0, 1.051),
        base_tint_cmy=(-0.003, -0.003, 0.005),
        d_max_drop=(0.04, 0.0, 0.42),
        print_color=DyeLut("kodak_e4070"),
    ),
    # Fitted to Kodak E-7020 (Status A R/G/B). Its spectral dye density curves are E-4070's.
    # d_max is the magenta layer's top.
    "kodak_ektacolor_edge": PaperProfile(
        label="Kodak Ektacolor Edge",
        short="Ektacolor Edge",
        kind="ra4",
        d_max=2.33,
        d_min=0.083,
        toe_sharpness_base=2.41,
        shoulder_sharpness_base=2.30,
        paper_midtone_gamma=0.250,
        paper_gamma_width=1.51,
        slope_gain=1.2,
        channel_gamma=(1.013, 1.0, 1.004),
        base_tint_cmy=(0.011, 0.011, -0.022),
        d_max_drop=(0.11, 0.0, 0.29),
        print_color=DyeLut("kodak_e4070"),
    ),
    # ── Color print film (kind "ra4": the kind gates the C-41 mode) ─────────
    # Fitted to Kodak H-1-2383 (Status A R/G/B) with the `print` fit, which scales the
    # projection Dmax (near 4) into the paper range. The datasheet draws one shared base, so
    # no tint. Dyes from its spectral dye density curves, viewed under a xenon projector.
    "kodak_2383": PaperProfile(
        label="Kodak Vision 2383",
        short="2383",
        kind="ra4",
        medium="film",
        d_max=2.29,
        d_min=0.065,
        toe_sharpness_base=2.65,
        shoulder_sharpness_base=2.86,
        paper_midtone_gamma=-0.019,
        paper_gamma_width=0.31,
        channel_gamma=(1.034, 1.0, 0.989),
        print_color=DyeLut("kodak_2383"),
    ),
    # Fitted like 2383 to Kodak H-1-2393t (1998); its curves and dyes are spektrafilm's trace of
    # that sheet (CC BY-SA 4.0, NOTICE.md). The base tint is within the trace's noise.
    "kodak_2393": PaperProfile(
        label="Kodak Vision 2393",
        short="2393",
        kind="ra4",
        medium="film",
        d_max=2.25,
        d_min=0.025,
        toe_sharpness_base=3.22,
        shoulder_sharpness_base=2.28,
        paper_midtone_gamma=0.074,
        paper_gamma_width=0.58,
        channel_gamma=(1.075, 1.0, 1.049),
        print_color=DyeLut("kodak_2393"),
    ),
}


def slope_gain(paper: PaperProfile | None) -> float:
    """The paper's straight-line slope over the one its Grade gives; 1 without a paper."""
    return 1.0 if paper is None else float(paper.slope_gain)


def resolve_paper(key: str) -> PaperProfile:
    """Profile for `key`, falling back to the Digital default on unknown keys."""
    return PAPER_PROFILES.get(key, PAPER_PROFILES[DEFAULT_PROFILE_KEY])


def resolve_print_color(paper: PaperProfile | None) -> Tuple[Optional[np.ndarray], Optional[PrintLut]]:
    """
    (dye matrix, LUT) for the print kernel. The matrix is row-normalized (rows sum to 1, so
    neutrals are preserved) and None for identity, so the default path stays byte-exact.
    """
    color = None if paper is None else paper.print_color
    if isinstance(color, DyeLut):
        return None, load_print_lut(color.key)
    if color is None or color.rows == _IDENTITY_DYE:
        return None, None
    m = np.array(color.rows, dtype=np.float64)
    return m / np.maximum(m.sum(axis=1, keepdims=True), 1e-6), None


def resolve_flat_matrix(paper: PaperProfile | None) -> Optional[np.ndarray]:
    """The stock's color as the Flat master's density 3×3: a matrix stock's own rows, a LUT stock's
    stand-in (`flat_matrix`). None for identity, so the Digital flat master stays byte-exact."""
    color = None if paper is None else paper.print_color
    if isinstance(color, DyeLut):
        return flat_matrix(color.key)
    dye, _ = resolve_print_color(paper)
    return dye


# Achromatic projection in density space (all rows 1/3) -- see resolve_saturation_matrix.
_ACHROMATIC_J = np.full((3, 3), 1.0 / 3.0, dtype=np.float64)


def resolve_saturation_matrix(k_rgb: Tuple[float, float, float]) -> Optional[np.ndarray]:
    """
    Density-domain saturation matrix, applied to density above paper base
    (same coordinate as a dye matrix). Row ch is k_rgb[ch]*I[ch] + (1-k_rgb[ch])*J[ch]
    — each row still sums to 1 regardless of its own k, so per-channel k's
    diverge (R/G/B pushed independently) without breaking neutral preservation;
    no per-row normalization needed. k=1 on every channel is identity (returns
    None so the default path stays byte-exact); k=0 full desaturation (collapse
    to the achromatic mean) for that channel's row; k>1 boosts density
    separation.
    """
    if k_rgb == (1.0, 1.0, 1.0):
        return None
    k = np.array(k_rgb, dtype=np.float64)
    return np.diag(k) + (1.0 - k)[:, np.newaxis] * _ACHROMATIC_J


def compose_density_matrices(dye: Optional[np.ndarray], sat: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """
    Composite density-domain matrix for the dye_mix kernel slot, or None if
    both factors are identity (mirrors resolve_print_color's allocation-free
    common case).

    sat is applied outermost, dye innermost (sat @ dye), so a matrix stock's coupling
    does not reabsorb the push. A LUT stock passes dye=None: separation then acts on the
    dye amounts before the LUT, as a more saturated negative would on that paper.
    """
    if dye is None and sat is None:
        return None
    d = np.eye(3, dtype=np.float64) if dye is None else dye
    s = np.eye(3, dtype=np.float64) if sat is None else sat
    return s @ d


# Which paper kind each process mode exposes. E-6 (slide) has no entry and gets only the
# Digital default. Keyed by ProcessMode, a StrEnum, so plain-string process_mode values
# look up fine.
_MODE_KIND: Dict[str, str] = {ProcessMode.C41: "ra4", ProcessMode.BW: "bw"}
_MEDIUM_ORDER = ("digital", "paper", "film")
# The names of the media in the Print stock list and in Paper Test Strip.
MEDIUM_NAMES = {"digital": mark("Digital"), "paper": mark("Paper"), "film": mark("Print film")}


def profiles_for_mode(process_mode: str) -> List[Tuple[str, PaperProfile]]:
    """Selectable (key, profile) pairs for `process_mode`: the Digital default first, then the
    papers whose kind matches the mode, by medium and label (default only for E-6)."""
    allowed = _MODE_KIND.get(process_mode)
    out = [(DEFAULT_PROFILE_KEY, PAPER_PROFILES[DEFAULT_PROFILE_KEY])]
    if allowed is not None:
        papers = [(k, p) for k, p in PAPER_PROFILES.items() if p.kind == allowed]
        out += sorted(papers, key=lambda kp: (_MEDIUM_ORDER.index(kp[1].medium), kp[1].label.casefold()))
    return out


def effective_paper_profile(
    key: str, process_mode: str | None, tone_version: int = TONE_VERSION, thin: ThinPrint | None = None
) -> PaperProfile:
    """_mode_paper, with the shadow toe softened by a *thin* frame's weight."""
    paper = _mode_paper(key, process_mode, tone_version)
    if thin is None:
        return paper
    base = float(effective_constants(paper)["toe_sharpness_base"])
    soft = min(base, float(EXPOSURE_CONSTANTS["thin_toe_sharpness"]))
    return replace(paper, thin_toe=base + thin.weight * (soft - base))


def _mode_paper(key: str, process_mode: str | None, tone_version: int) -> PaperProfile:
    """Mode-aware resolve: the stored profile only when its kind matches the mode,
    otherwise the Digital default. E-6 and any cross-mode/stale value collapse to
    default, so an incompatible `paper_profile` can never leak into a render.
    A caller that solves the print curve passes the edit's *tone_version*."""
    paper = resolve_paper(key)
    if paper.kind != "default" and (process_mode is None or _MODE_KIND.get(process_mode) != paper.kind):
        paper = PAPER_PROFILES[DEFAULT_PROFILE_KEY]
    return paper if tone_version >= TONE_VERSION else replace(paper, tone_version=tone_version)


def effective_constants(paper: PaperProfile | None) -> Dict[str, Any]:
    """
    EXPOSURE_CONSTANTS with the profile's tonal overrides applied. Returns the
    shared dict unchanged when paper is None or the Digital default at the current tone version, so the
    common path stays allocation-free and byte-for-byte identical.
    """
    if paper is None:
        return EXPOSURE_CONSTANTS
    if paper.kind == "default" and paper.thin_toe is None:
        return print_constants(paper.tone_version)
    c = dict(print_constants(paper.tone_version))
    if paper.kind != "default":
        for k in _TONAL_KEYS:
            c[k] = getattr(paper, k)
    if paper.thin_toe is not None:
        c["toe_sharpness_base"] = paper.thin_toe
    return c
