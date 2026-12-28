from dataclasses import dataclass, field
from typing import List, Tuple

# Heal `size` is a diameter at this reference long edge (px). Pinned, so stored heals keep
# their footprint when preview_render_size changes.
HEAL_SIZE_REF = 1600

# Brush diameter bounds at HEAL_SIZE_REF, shared by the heal, scratch and exclusion brushes.
# The slider and the canvas wheel clamp read these, so one range governs every route to the
# value. The top end covers an area of film, which an exclusion band has to do.
HEAL_SIZE_MIN = 2.0
HEAL_SIZE_MAX = 64.0

# Last element of a heal stroke that rebuilds all film under the brush. A painted stroke without it
# comes from an edit where a stroke was a search area: only the marks found under it are repaired.
HEAL_REBUILD = 1

IR_STANDARD, IR_ICE = "standard", "ice"

# How far below clear film infrared must fall to count as dust for ICE, as a fraction. Nikon's own value.
ICE_THRESHOLD = 0.02


@dataclass(frozen=True)
class IceSettings:
    """What the decode needs to run ICE."""

    threshold: float = ICE_THRESHOLD
    fine: bool = False
    film: str = "negative"  # the frame's film, for a scan that does not name its own


@dataclass(frozen=True)
class RetouchConfig:
    dust_remove: bool = False
    dust_threshold: float = 0.66
    # Seed bar for hair-shaped detections, on the same scale as dust_threshold.
    dust_hair_threshold: float = 0.66
    dust_size: int = 4
    manual_dust_spots: List[Tuple[float, float, float]] = field(default_factory=list)
    # Each stroke: (points, size, 0.0, 0.0, HEAL_REBUILD). points = [[nx, ny], ...] source-normalized,
    # one point for a spot; size = diameter at HEAL_SIZE_REF scale; the zeros keep the saved format.
    # manual_dust_spots is the pre-stroke format.
    manual_heal_strokes: List[Tuple] = field(default_factory=list)
    # Each line: (nx0, ny0, nx1, ny1, width), the source-normalized endpoints of a transport
    # scratch plus the width the guide drew, at HEAL_SIZE_REF scale. Traced from one click.
    # What gets repaired is re-measured from the line's own evidence at render time.
    scratch_lines: List[Tuple] = field(default_factory=list)
    # How readily a transport scratch is followed, where higher is conservative, as with the
    # other thresholds. Sets the ridge bar for both the extent along the line and the band
    # grown out from it, so it trades reach against picking up film either side.
    scratch_threshold: float = 0.5
    manual_dust_size: int = 6
    # Each stroke: (points, size). points = [[nx, ny], ...] source-normalized, size = the
    # band diameter at HEAL_SIZE_REF scale; a one-point stroke is a single patch. Optical
    # detection is released under the pixels the band covers, so film the detector read as
    # dust keeps its own. Toggling dust_remove clears the list.
    dust_exclusion_strokes: List[Tuple] = field(default_factory=list)
    # Each stroke: (points, size, src_dx, src_dy, strength, feather, match_tone); the first four as in
    # manual_heal_strokes, then the brush settings it was painted with (strength and feather 0-1).
    clone_strokes: List[Tuple] = field(default_factory=list)
    # The Clone brush settings the next stroke takes.
    clone_strength: float = 1.0
    clone_feather: float = 0.5
    clone_match_tone: bool = True
    ir_dust_remove: bool = False
    # Sensitivity on the normalized IR ratio, where higher is conservative. The default gives
    # a cutoff of 0.59 with attenuation on: division fixes shallow dust and the fill rebuilds
    # cores.
    ir_threshold: float = 0.66
    # IR-division tier: recover the image under semi-transparent dust, with no cloning.
    # Tracks ir_dust_remove from the single "IR Removal" control. B&W and Kodachrome frames
    # are auto-skipped by the degenerate guard, not by this flag.
    ir_attenuation: bool = True
    # IR_ICE runs in the decode, on a scan ICE can read; every other scan takes IR_STANDARD.
    ir_engine: str = IR_STANDARD
    ice_threshold: float = ICE_THRESHOLD
    ice_fine: bool = False
