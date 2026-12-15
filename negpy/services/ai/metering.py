"""The metering region the AI analysis found.

The analysis finds the subject of a frame and the faces in it. This module turns
those into a mask the meters can read: the subject's outline and each face's box,
grown outwards by a distance transform so the region reaches past the object into
the tone around it.

The mask is in the analyzed picture's own pixels. The caller maps it to the frame
the meters read.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import negpy_core
import numpy as np

from negpy.services.ai.subject import DetectedObject

# The distance transform's metric: L2 with a 3x3 mask. It reads as a true distance
# in pixels, so the expansion does not look square.
DISTANCE_METRIC = 2
DISTANCE_MASK_SIZE = 3

# The smallest region the meters read. A region thinner than this holds too few
# pixels to measure, so it is treated as no region at all.
MIN_REGION_PIXELS = 64


def metering_mask(
    subjects: Sequence[DetectedObject],
    faces: Sequence,
    expand_ratio: float,
    frame_size: Optional[Tuple[int, int]] = None,
) -> Optional[np.ndarray]:
    """The metering region of a frame, as a mask in the analyzed picture's pixels.

    The faces come first in the mask and the subject's outline joins them: a face is
    the reference a camera meters by, and the body around it carries the tone the
    face sits in. `expand_ratio` is the share of the picture's short edge the region
    grows by, so the same setting reads the same on a thumbnail and on a scan.

    None when the frame has nothing to measure: no face, no subject, or a region too
    small to hold a reading.
    """
    width, height = _frame_size(subjects, faces, frame_size)
    if width <= 0 or height <= 0:
        return None

    shapes = _region_shapes(subjects, faces)
    if not shapes:
        return None

    mask = np.zeros((height, width), dtype=np.uint8)
    for points in shapes:
        filled = negpy_core.fill_poly((height, width), np.ascontiguousarray(points, dtype=np.int32))
        np.maximum(mask, filled, out=mask)
    if not mask.any():
        return None

    if expand_ratio > 0.0:
        mask = _expand(mask, expand_ratio)
    if int(mask.sum()) < MIN_REGION_PIXELS:
        return None
    return mask


def _frame_size(
    subjects: Sequence[DetectedObject],
    faces: Sequence,
    frame_size: Optional[Tuple[int, int]],
) -> Tuple[int, int]:
    """The size of the analyzed picture, in its own pixels."""
    if frame_size is not None and frame_size[0] > 0 and frame_size[1] > 0:
        return int(frame_size[0]), int(frame_size[1])
    for obj in subjects:
        if obj.frame_size[0] > 0 and obj.frame_size[1] > 0:
            return int(obj.frame_size[0]), int(obj.frame_size[1])
    for face in faces:
        if face.frame_size[0] > 0 and face.frame_size[1] > 0:
            return int(face.frame_size[0]), int(face.frame_size[1])
    return 0, 0


def _region_shapes(subjects: Sequence[DetectedObject], faces: Sequence) -> List[np.ndarray]:
    """The polygons the region is built from: every face's box and every subject's outline."""
    shapes: List[np.ndarray] = []
    for face in faces:
        box = _face_box(face)
        if box is not None:
            shapes.append(box)
    for obj in subjects:
        outline = obj.outer
        if outline is None or len(outline) < 3:
            continue
        shapes.append(np.asarray(outline, dtype=np.float64))
    return shapes


def face_mask(
    faces: Sequence,
    frame_size: Optional[Tuple[int, int]] = None,
) -> Optional[np.ndarray]:
    """The faces of a frame as a mask in the analyzed picture's pixels.

    The mask holds each face's box alone: no subject outline and no expansion, because the
    faces are a reading beside the region the meters read, not a region of their own. It
    carries no smallest-region floor either: a face too small for the meters' region
    threshold is still the reference a camera meters by.

    None when the frame holds no face.
    """
    width, height = _frame_size([], faces, frame_size)
    if width <= 0 or height <= 0:
        return None

    shapes = _region_shapes([], faces)
    if not shapes:
        return None

    mask = np.zeros((height, width), dtype=np.uint8)
    for points in shapes:
        filled = negpy_core.fill_poly((height, width), np.ascontiguousarray(points, dtype=np.int32))
        np.maximum(mask, filled, out=mask)
    if not mask.any():
        return None
    return mask


def _face_box(face) -> Optional[np.ndarray]:
    """A face's box as a rectangle polygon."""
    width, height = face.frame_size
    if width <= 0 or height <= 0:
        return None
    left, top, box_width, box_height = face.bounds
    if box_width <= 0 or box_height <= 0:
        return None
    return np.array(
        [
            [left, top],
            [left + box_width, top],
            [left + box_width, top + box_height],
            [left, top + box_height],
        ],
        dtype=np.float64,
    )


def _expand(mask: np.ndarray, expand_ratio: float) -> np.ndarray:
    """The mask grown outwards by `expand_ratio` of the picture's short edge.

    The distance transform reads the distance from every pixel to the nearest pixel
    outside it, so the region itself is turned around: the region becomes the
    background and the distance grows from its edge.
    """
    height, width = mask.shape[:2]
    reach = expand_ratio * min(width, height)
    if reach <= 0.0:
        return mask
    outside = np.ascontiguousarray((mask == 0).astype(np.uint8))
    distances = negpy_core.distance_transform(
        outside,
        DISTANCE_METRIC,
        DISTANCE_MASK_SIZE,
    )
    grown = (mask != 0) | (distances <= reach)
    return np.ascontiguousarray(grown.astype(np.uint8))


def mask_to_frame(
    mask: Optional[np.ndarray],
    analysis_size: Tuple[int, int],
    frame_size: Tuple[int, int],
    crop_roi: Optional[Tuple[int, int, int, int]] = None,
) -> Optional[np.ndarray]:
    """The metering region on the frame the meters read.

    The analysis reads the printed picture, so its mask sits in that picture's pixels:
    the picture the crop left. The meters read the whole transformed frame, so the
    region is placed back on it by the crop's own offset. Without a crop the two
    pictures are the same and the mask only changes size.

    `crop_roi` is the crop's pixel box in the transformed frame, as `(y1, y2, x1, x2)`.
    """
    if mask is None:
        return None
    analysis_width, analysis_height = analysis_size
    frame_width, frame_height = frame_size
    if analysis_width <= 0 or analysis_height <= 0 or frame_width <= 0 or frame_height <= 0:
        return None
    if crop_roi is None:
        # The picture is the whole frame: the region only changes size.
        scale_x = frame_width / analysis_width
        scale_y = frame_height / analysis_height
        out = _resize_mask(mask, scale_x, scale_y)
        return out
    y1, y2, x1, x2 = crop_roi
    crop_width = x2 - x1
    crop_height = y2 - y1
    if crop_width <= 0 or crop_height <= 0:
        return None
    # The mask's place in the crop, in the crop's own pixels.
    scale_x = crop_width / analysis_width
    scale_y = crop_height / analysis_height
    placed = _resize_mask(mask, scale_x, scale_y)
    if placed is None:
        return None
    out = np.zeros((frame_height, frame_width), dtype=np.uint8)
    # The crop's box may reach past the frame's edge, so the paste is clipped.
    src_y1 = max(0, -y1)
    src_x1 = max(0, -x1)
    dst_y1 = max(0, y1)
    dst_x1 = max(0, x1)
    height = min(placed.shape[0] - src_y1, frame_height - dst_y1)
    width = min(placed.shape[1] - src_x1, frame_width - dst_x1)
    if height <= 0 or width <= 0:
        return None
    out[dst_y1 : dst_y1 + height, dst_x1 : dst_x1 + width] = placed[src_y1 : src_y1 + height, src_x1 : src_x1 + width]
    return out


def mask_fingerprint(mask: Optional[np.ndarray]) -> str:
    """The region's identity, for the cache key of the measurement it takes part in.

    The region decides what the meters read, so a measurement taken with one region
    must not be handed to a render that reads another. The mask's own bytes are the
    identity: the same region always hashes the same way, and a different region
    never does.
    """
    if mask is None:
        return ""
    import hashlib

    return hashlib.md5(np.ascontiguousarray(mask).tobytes()).hexdigest()[:12]


def _resize_mask(mask: np.ndarray, scale_x: float, scale_y: float) -> Optional[np.ndarray]:
    """The mask at a new size.

    The area of each source pixel is shared out over the target pixels that cover it, so
    a region's edge follows the picture's own geometry. Nearest neighbour cannot do
    that: its target pixels pick their source by rounding, so a quarter turn moves the
    region's edge onto different content, and the metering region reads a different
    part of the picture than it did before the turn.
    """
    height, width = mask.shape[:2]
    target_height = max(1, int(round(height * scale_y)))
    target_width = max(1, int(round(width * scale_x)))
    if target_height == height and target_width == width:
        return np.ascontiguousarray(mask)
    rows = (np.arange(target_height, dtype=np.float32) + 0.5) / scale_y - 0.5
    cols = (np.arange(target_width, dtype=np.float32) + 0.5) / scale_x - 0.5
    row0 = np.floor(rows).astype(np.int64)
    col0 = np.floor(cols).astype(np.int64)
    row_frac = (rows - row0)[:, None]
    col_frac = (cols - col0)[None, :]
    row0 = np.clip(row0, 0, height - 1)
    row1 = np.clip(row0 + 1, 0, height - 1)
    col0 = np.clip(col0, 0, width - 1)
    col1 = np.clip(col0 + 1, 0, width - 1)
    top = mask[row0[:, None], col0[None, :]] * (1.0 - col_frac) + mask[row0[:, None], col1[None, :]] * col_frac
    bottom = mask[row1[:, None], col0[None, :]] * (1.0 - col_frac) + mask[row1[:, None], col1[None, :]] * col_frac
    return np.ascontiguousarray(((top * (1.0 - row_frac) + bottom * row_frac) >= 0.5).astype(np.uint8))
