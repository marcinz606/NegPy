"""Named social-media crop templates: aspect ratio, forced orientation and target dimensions."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CropTemplate:
    """A social crop: the ratio is applied with its own orientation, not auto-flipped."""

    id: str
    label: str
    ratio: str
    width_px: int
    height_px: int


# The current Instagram delivery sizes. The crop is resolution-independent; the pixel sizes are
# the standard upload dimensions shown beside each template.
CROP_TEMPLATES: tuple[CropTemplate, ...] = (
    CropTemplate("instagram-feed", "Instagram Feed", "4:5", 1080, 1350),
    CropTemplate("instagram-feed-square", "Instagram Feed", "1:1", 1080, 1080),
    CropTemplate("instagram-story", "Instagram Story", "9:16", 1080, 1920),
)
