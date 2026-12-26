from dataclasses import dataclass, replace
from enum import StrEnum
from typing import TYPE_CHECKING, Optional, Tuple

from negpy.features.process.models import invalidate_local_bounds

if TYPE_CHECKING:
    from negpy.domain.models import WorkspaceConfig


# Valid fine_rotation span (degrees), shared by the sidebar slider and the crop
# tool's handles. Beyond ±45° is an orientation change: use the 90° buttons.
FINE_ROTATION_LIMIT = 45.0


class AspectRatio(StrEnum):
    FREE = "Free"
    ORIGINAL = "Original"
    R_1_1 = "1:1"
    R_3_2 = "3:2"
    R_4_3 = "4:3"
    R_5_4 = "5:4"
    R_6_7 = "6:7"
    R_7_5 = "7:5"
    R_65_24 = "65:24"
    R_16_9 = "16:9"
    R_16_10 = "16:10"
    R_8_5_11 = "8.5:11"
    R_ISO_A = "1:1.4142"
    # Reciprocal (portrait) mirrors of the ratios above. The crop tool's picker omits
    # them (CROP_RATIO_CHOICES) because it auto-orients a ratio to the current drag,
    # so both forms would show the same shape twice. They stay real members because
    # the export "Paper ratio" picker does NOT auto-orient, and "Detect closest aspect
    # ratio" needs both forms to match a portrait film frame.
    R_2_3 = "2:3"
    R_3_4 = "3:4"
    R_4_5 = "4:5"
    R_7_6 = "7:6"
    R_5_7 = "5:7"
    R_24_65 = "24:65"
    R_9_16 = "9:16"
    R_10_16 = "10:16"
    R_11_8_5 = "11:8.5"
    R_ISO_A_LANDSCAPE = "1.4142:1"


# Ratios offered in the crop tool's picker: one canonical entry per shape (the
# AspectRatio docstring says why the reciprocals are not here). FREE = no constraint.
CROP_RATIO_CHOICES: list[AspectRatio] = [
    AspectRatio.FREE,
    AspectRatio.R_1_1,
    AspectRatio.R_3_2,
    AspectRatio.R_4_3,
    AspectRatio.R_5_4,
    AspectRatio.R_6_7,
    AspectRatio.R_7_5,
    AspectRatio.R_65_24,
    AspectRatio.R_16_9,
    AspectRatio.R_16_10,
    AspectRatio.R_8_5_11,
    AspectRatio.R_ISO_A,
]

# Maps each portrait AspectRatio to its canonical entry in CROP_RATIO_CHOICES, so a
# portrait-only value always resolves to something the picker can display.
_PORTRAIT_TO_CANONICAL_CROP_RATIO: dict[str, str] = {
    AspectRatio.R_2_3: AspectRatio.R_3_2,
    AspectRatio.R_3_4: AspectRatio.R_4_3,
    AspectRatio.R_4_5: AspectRatio.R_5_4,
    AspectRatio.R_7_6: AspectRatio.R_6_7,
    AspectRatio.R_5_7: AspectRatio.R_7_5,
    AspectRatio.R_24_65: AspectRatio.R_65_24,
    AspectRatio.R_9_16: AspectRatio.R_16_9,
    AspectRatio.R_10_16: AspectRatio.R_16_10,
    AspectRatio.R_11_8_5: AspectRatio.R_8_5_11,
    AspectRatio.R_ISO_A_LANDSCAPE: AspectRatio.R_ISO_A,
}


def canonical_crop_ratio(ratio: str) -> str:
    """Maps a ratio to the form shown in the crop tool's ratio picker. Portrait-
    oriented AspectRatio values collapse to their landscape/canonical counterpart
    (see _PORTRAIT_TO_CANONICAL_CROP_RATIO); "Free", "Original", and anything
    already canonical pass through unchanged."""
    return _PORTRAIT_TO_CANONICAL_CROP_RATIO.get(ratio, ratio)


# Candidates for "Detect closest aspect ratio" (geometry.logic._closest_standard_ratio):
# real film/scan formats only, both orientations. Keep output-only sizes (7:5, 16:9,
# 16:10, 8.5:11) out: they sit too close to 3:2 and 5:4 in log-ratio space, so contour
# noise tips the match onto them and 35mm scans misclassify as "7:5".
FILM_FORMAT_RATIOS: list[AspectRatio] = [
    AspectRatio.R_1_1,
    AspectRatio.R_3_2,
    AspectRatio.R_2_3,
    AspectRatio.R_4_3,
    AspectRatio.R_3_4,
    AspectRatio.R_5_4,
    AspectRatio.R_4_5,
    AspectRatio.R_6_7,
    AspectRatio.R_7_6,
    AspectRatio.R_65_24,
    AspectRatio.R_24_65,
]


class AutocropMode(StrEnum):
    IMAGE = "image"  # crop to exposed image area (default)
    FILM = "film"  # crop to film extent, keep rebate/sprockets


@dataclass(frozen=True)
class GeometryConfig:
    lens_distortion_from_metadata: bool = False
    lens_ca_from_metadata: bool = False
    rotation: int = 0
    # Set by Rotate, so that a photo turned back to 0 by hand still counts as turned by hand.
    rotated_by_hand: bool = False
    fine_rotation: float = 0.0
    flip_horizontal: bool = False
    flip_vertical: bool = False
    # Easel tilt and swing, in per-cent of the frame rather than degrees (see
    # geometry.logic). Positive converge_v stretches the top edge, converge_h the left.
    converge_v: float = 0.0  # [-15.0, 15.0] %
    converge_h: float = 0.0  # [-15.0, 15.0] %
    # Radial lens-distortion coefficient, corrected before keystone. [-0.10, 0.10]
    distortion_k1: float = 0.0
    # Crops out the replicated-edge wedge fine rotation and keystone leave behind,
    # whenever no manual or auto crop_rect is set. See logic.compute_geometry_crop_rect.
    crop_to_valid: bool = False
    autocrop_offset: int = 0
    # Free, not 3:2: autocrop reads the film format off the detected frame, so the
    # default fits 6x6, 645 and 6x7 as well as 35mm. A fixed 3:2 center-cropped every
    # other format down to a third of the picture. An explicit ratio still overrides.
    autocrop_ratio: AspectRatio = AspectRatio.FREE
    autocrop_mode: AutocropMode = AutocropMode.IMAGE
    # Fraction of the detected rebate to cut: 0.0 = film edge, 1.0 = image edge, above
    # 1.0 bites into the picture. Image mode only.
    autocrop_rebate_trim: float = 1.0
    # Square Before Crop: Auto Crop squares a freshly armed frame first (_resolve_armed_autocrop).
    autocrop_square: bool = False
    # This arm's squaring has run, found an angle or not; a new arm (with_auto_crop) clears it.
    autocrop_squared: bool = False
    # Orient After Crop: Auto Crop turns a freshly armed frame upright after cropping.
    autocrop_orient: bool = False
    # This arm's orientation check has run, turned the frame or not; a new arm (with_auto_crop) clears it.
    autocrop_oriented: bool = False

    # One normalized rect in transformed-image space, auto or manual. `crop_from_auto`
    # doubles as Auto Crop's armed state:
    #   None + False  no crop
    #   None + True   armed: the next render detects a rect, the controller freezes it here
    #   rect + True   resolved auto crop
    #   rect + False  manual crop (or an auto crop since dragged)
    crop_rect: Optional[Tuple[float, float, float, float]] = None
    crop_from_auto: bool = False
    # autocrop_detection_key the auto rect was found under; a mismatch re-detects on the
    # next render. Empty for a manual rect, which nothing invalidates.
    crop_detect_key: str = ""

    def __post_init__(self) -> None:
        """Ensure a JSON-loaded list is converted back to a tuple, keeping the
        frozen dataclass hashable for pipeline cache keys. Enum fields coerce so a
        retired or hand-edited saved value degrades to the default, not a load failure."""
        if self.lens_distortion_from_metadata:
            object.__setattr__(self, "distortion_k1", 0.0)
        if self.crop_rect is not None:
            object.__setattr__(self, "crop_rect", tuple(self.crop_rect))
        if self.autocrop_mode not in (AutocropMode.IMAGE, AutocropMode.FILM):
            object.__setattr__(self, "autocrop_mode", AutocropMode.IMAGE)
        try:
            object.__setattr__(self, "autocrop_ratio", AspectRatio(self.autocrop_ratio))
        except ValueError:
            object.__setattr__(self, "autocrop_ratio", AspectRatio.FREE)


def crops_frame(geometry: GeometryConfig) -> bool:
    """Whether the frame has a crop ROI (GeometryProcessor's branches): a rect, Crop by Default's
    void-free rect, or a Crop Offset margin."""
    return bool(geometry.crop_rect) or (geometry.crop_to_valid and not geometry.crop_from_auto) or geometry.autocrop_offset > 0


def holds_own_skew(geometry: GeometryConfig) -> bool:
    """The frame already has its own Fine Rotation, Tilt or Swing, set by hand, by the Auto
    Skew button or by an earlier squaring: Auto Crop's squaring leaves it as it is."""
    return geometry.fine_rotation != 0.0 or geometry.converge_v != 0.0 or geometry.converge_h != 0.0


def squares_on_arm(geometry: GeometryConfig) -> bool:
    """Square Before Crop squares this frame before its next crop detection: on, not yet run
    for this arm, and no skew of the frame's own."""
    return geometry.autocrop_square and not geometry.autocrop_squared and not holds_own_skew(geometry)


def may_auto_orient(geometry: GeometryConfig) -> bool:
    """The frame has no coarse rotation of its own, and nobody turned it back to 0 by hand."""
    return geometry.rotation == 0 and not geometry.rotated_by_hand


def orients_on_arm(geometry: GeometryConfig) -> bool:
    """Orient After Crop turns this frame upright after its crop resolves: on, not yet run
    for this arm, and not a frame with a rotation of its own."""
    return geometry.autocrop_orient and not geometry.autocrop_oriented and may_auto_orient(geometry)


def with_auto_crop(config: "WorkspaceConfig", on: bool) -> "WorkspaceConfig":
    """*config* with Auto Crop on (armed) or off (uncropped). Every path that turns it on or
    off goes through here: a rect kept across the switch would read as the other kind."""
    geometry = replace(
        config.geometry,
        crop_rect=None,
        crop_from_auto=on,
        crop_detect_key="",
        autocrop_squared=False,
        autocrop_oriented=False,
    )
    return replace(config, geometry=geometry, process=replace(config.process, **invalidate_local_bounds(config.process)))


def with_auto_crop_field(config: "WorkspaceConfig", fields: dict) -> "WorkspaceConfig":
    """*config* with a `crop_from_auto` in *fields* applied through with_auto_crop when it
    changes, popping it so the caller overlays only the rest."""
    if "crop_from_auto" in fields:
        on = bool(fields.pop("crop_from_auto"))
        if on != config.geometry.crop_from_auto:
            config = with_auto_crop(config, on)
    return config
