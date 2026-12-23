from dataclasses import dataclass, field
from enum import StrEnum
from typing import List, Tuple

from negpy.kernel.system.i18n import mark

# Heal `size` is a diameter at this reference long edge (px). Pinned, so stored heals keep
# their footprint when preview_render_size changes.
HEAL_SIZE_REF = 1600

# Brush diameter bounds at HEAL_SIZE_REF, shared by the heal, scratch and exclusion brushes.
# The slider and the canvas wheel clamp read these, so one range governs every route to the
# value. The top end covers an area of film, which an exclusion band has to do.
HEAL_SIZE_MIN = 2.0
HEAL_SIZE_MAX = 64.0


class DustDetector(StrEnum):
    STANDARD = "standard"
    ML = "ml"


DUST_DETECTOR_LABELS: dict[DustDetector, str] = {
    DustDetector.STANDARD: mark("Standard"),
    DustDetector.ML: mark("ML"),
}


@dataclass(frozen=True)
class RetouchConfig:
    dust_remove: bool = False
    dust_detector: DustDetector = DustDetector.STANDARD
    dust_threshold: float = 0.66
    # Seed bar for hair-shaped detections, on the same scale as dust_threshold.
    dust_hair_threshold: float = 0.66
    dust_size: int = 4
    manual_dust_spots: List[Tuple[float, float, float]] = field(default_factory=list)
    # Each stroke: (points, size, src_dx, src_dy). points = [[nx, ny], ...] source-normalized,
    # size = diameter at HEAL_SIZE_REF scale, and (src_dx, src_dy) = legacy (0.0, 0.0) tuple
    # slots retained for serialized schema compatibility (Clone uses clone_strokes). A single-
    # point stroke is a spot. manual_dust_spots is the legacy pre-stroke format.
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

    def __post_init__(self) -> None:
        try:
            det = DustDetector(self.dust_detector)
        except ValueError:
            det = DustDetector.STANDARD
        object.__setattr__(self, "dust_detector", det)
