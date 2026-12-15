"""The faces of a frame: their boxes, their keypoints and the way they point.

A face is its own entry next to the person it belongs to. The segmentation gives the
person's box and outline, which are coarse; the face model gives a tight box on the face
itself, which is what a meter reads.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

# The way a face points, as the Rust core names it.
FACING_FRONT = "front"
FACING_PROFILE_LEFT = "profile_left"
FACING_PROFILE_RIGHT = "profile_right"
FACING_UNKNOWN = "unknown"


@dataclass(frozen=True)
class FaceKeypoint:
    """One facial keypoint in analysis-frame pixels."""

    index: int
    x: float
    y: float
    confidence: float


@dataclass(frozen=True)
class DetectedFace:
    """One face, with its box and the facing its keypoints imply."""

    confidence: float
    # The box in analysis-frame pixels: (left, top, width, height).
    bounds: Tuple[float, float, float, float]
    keypoints: List[FaceKeypoint]
    # One of the FACING_* names.
    facing: str
    # The size of the analyzed picture: (width, height) in its own pixels.
    frame_size: Tuple[int, int] = (0, 0)


def faces_from_detections(detections: Sequence[dict]) -> List[DetectedFace]:
    """The faces the Rust core found, as objects."""
    faces: List[DetectedFace] = []
    for found in detections:
        keypoints = [
            FaceKeypoint(
                index=int(point["index"]),
                x=float(point["x"]),
                y=float(point["y"]),
                confidence=float(point["confidence"]),
            )
            for point in found["keypoints"]
        ]
        faces.append(
            DetectedFace(
                confidence=float(found["confidence"]),
                bounds=tuple(float(value) for value in found["bounds"]),
                keypoints=keypoints,
                facing=str(found["facing"]),
                frame_size=tuple(int(value) for value in found["frame_size"]),
            )
        )
    return faces


def turn_back(faces: Sequence[DetectedFace], turns: int, width: int, height: int) -> List[DetectedFace]:
    """The faces of a turned picture, in the picture's own orientation."""
    if turns % 4 == 0:
        return list(faces)
    from dataclasses import replace

    from negpy.services.ai.analysis import _back_point as back_point

    turned: List[DetectedFace] = []
    for face in faces:
        corners = [
            back_point(turns, face.bounds[0], face.bounds[1], width, height),
            back_point(turns, face.bounds[0] + face.bounds[2], face.bounds[1] + face.bounds[3], width, height),
        ]
        left = min(corners[0][0], corners[1][0])
        top = min(corners[0][1], corners[1][1])
        right = max(corners[0][0], corners[1][0])
        bottom = max(corners[0][1], corners[1][1])
        keypoints = []
        for point in face.keypoints:
            x, y = back_point(turns, point.x, point.y, width, height)
            keypoints.append(replace(point, x=x, y=y))
        turned.append(
            replace(
                face,
                bounds=(left, top, right - left, bottom - top),
                keypoints=keypoints,
                frame_size=(width, height),
            )
        )
    return turned
