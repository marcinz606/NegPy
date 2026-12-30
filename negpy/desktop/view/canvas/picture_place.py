"""Where the canvas puts the soft picture of a drag. A crop ends on whole pixels, which the soft and the sharp source
do not share, so each picture at its own size would sit in a slightly different place."""

from dataclasses import dataclass
from typing import Optional, Tuple

from negpy.domain.models import WorkspaceConfig
from negpy.features.geometry.logic import crop_roi
from negpy.kernel.system.config import render_scale_factor
from negpy.services.rendering.gpu_engine import GPUEngine

Size = Tuple[float, float]
Rect = Tuple[float, float, float, float]  # x, y, w, h


@dataclass(frozen=True)
class PicturePlace:
    """The layout of the sharp picture, in pixels of the soft one."""

    size: Size  # with its border
    rect: Rect  # the photo inside it
    crop: Rect  # where the soft picture's photo lies, which may reach past `rect` or end before it
    frame_crop: Rect = (0.0, 0.0, 1.0, 1.0)  # the sharp picture's crop in the 0..1 coordinates of the turned photo

    @property
    def part(self) -> Rect:
        """`rect` in the 0..1 coordinates of the soft picture's photo."""
        (x, y, w, h), (cx, cy, cw, ch) = self.rect, self.crop
        return (x - cx) / cw, (y - cy) / ch, w / cw, h / ch


def _layout(
    config: WorkspaceConfig, shape: Tuple[int, ...], long_edge: float, bare: bool = False
) -> Optional[Tuple[Rect, Tuple[int, int], tuple]]:
    """(crop in the turned frame's 0..1 coordinates, size, photo rect) of a render, or None for a crop too small to lay
    out. `bare`: the crop alone, pixel for pixel."""
    h, w = shape[:2] if config.geometry.rotation % 2 == 0 else (shape[1], shape[0])
    y1, y2, x1, x2 = crop_roi(config.geometry, (h, w), render_scale_factor((h, w))) or (0, h, 0, w)
    if min(x2 - x1, y2 - y1) < 1 or max(x2 - x1, y2 - y1) < 10:
        return None
    if bare:
        size = x2 - x1, y2 - y1
        return (x1 / w, y1 / h, size[0] / w, size[1] / h), size, (0, 0, *size)
    paper_w, paper_h, content_w, content_h, left, top, _dpi = GPUEngine.layout_dims(config, x2 - x1, y2 - y1, long_edge)
    return (x1 / w, y1 / h, (x2 - x1) / w, (y2 - y1) / h), (paper_w, paper_h), (left, top, content_w, content_h)


def sharp_place(
    config: WorkspaceConfig, soft: Tuple[Tuple[int, ...], float], sharp: Tuple[Tuple[int, ...], float], shown: tuple, bare: bool = False
) -> Optional[PicturePlace]:
    """The place for the picture `shown`, (size, photo rect), rendered from the source `soft`, until the one from
    `sharp` lands. Each source is (shape, long edge of its preview). None where `shown` is laid out another way. `bare`:
    a picture without the paper of a print, as Flat Scan and the Negative view are."""
    a, b = _layout(config, *soft, bare), _layout(config, *sharp, bare)
    if a is None or b is None or a[1:] != shown:
        return None
    (ax, ay, aw, ah), (bx, by, bw, bh) = a[0], b[0]
    k = max(soft[0][:2]) / max(sharp[0][:2])
    x, y, w, h = (v * k for v in b[2])
    # The two crops lie on one frame, so the soft one follows from the sharp one's place.
    crop = x + (ax - bx) / bw * w, y + (ay - by) / bh * h, aw / bw * w, ah / bh * h
    return PicturePlace((b[1][0] * k, b[1][1] * k), (x, y, w, h), crop, b[0])
