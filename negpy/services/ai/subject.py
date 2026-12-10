"""Which detections count as the subject of a frame.

Only things with a metering meaning can be the subject: people, animals and large
man-made objects. Sky, ground, grass, water and mountains are the background. They
cover the most area and score high, so a rule that takes the largest reliable
detection would always pick the background and meter the picture by its brightness.

Three rules decide:

1. a class allowlist,
2. people win over anything else, because a face and its skin are the metering
   reference a camera uses,
3. a minimum area, so a confident cup does not pull the metering onto itself.

When nothing qualifies there is no subject. The caller falls back to the whole
frame rather than passing the background off as the subject.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

# The classes that can be the subject of a frame (a subset of the COCO 80).
#
# People and animals are what the photographer meant to shoot. Large man-made
# objects (a car, a bus, a boat) cover enough of the frame to carry their own
# tone. Sky, ground, grass, water and mountains are not subjects: they are the
# background, and metering by them either crushes the subject or blows it out.
#
# Buildings are missing because the COCO 80 has no building class; the ADE20K
# semantic model has one, but this model does not.
SUBJECT_CLASSES = frozenset(
    {
        "person",
        "cat",
        "dog",
        "horse",
        "sheep",
        "cow",
        "elephant",
        "bear",
        "zebra",
        "giraffe",
        "car",
        "bus",
    }
)

# The lowest confidence a detection may have.
MIN_CONFIDENCE = 0.45

# The smallest share of the frame a candidate may cover.
#
# Below it the metering would follow a small object: a confident cup on a table
# would set the exposure for the cup.
MIN_COVERAGE = 0.03


@dataclass(frozen=True)
class DetectedObject:
    """One detection, with its outline."""

    class_name: str
    confidence: float
    # The box in analysis-frame pixels: (left, top, width, height).
    bounds: tuple
    # The outer ring in analysis-frame pixels, as an (N, 2) array.
    outer: np.ndarray
    # The holes in the outline, each an (N, 2) array.
    holes: List[np.ndarray]
    # The share of the frame the object covers.
    coverage: float
    # The size of the analyzed picture: (width, height) in its own pixels. The
    # outline sits in that picture's coordinates, not the canvas' ones.
    frame_size: Tuple[int, int] = (0, 0)

    @property
    def is_subject_class(self) -> bool:
        """The class is on the allowlist."""
        return self.class_name in SUBJECT_CLASSES

    @property
    def is_subject(self) -> bool:
        """The detection can act as the subject."""
        return self.is_subject_class and self.confidence >= MIN_CONFIDENCE and self.coverage >= MIN_COVERAGE


def objects_from_instances(instances: Sequence[dict]) -> List[DetectedObject]:
    """The detections of one frame, as objects."""
    objects: List[DetectedObject] = []
    for instance in instances:
        outer = np.asarray(instance["outer"], dtype=np.float64)
        holes = [np.asarray(hole, dtype=np.float64) for hole in instance["holes"]]
        objects.append(
            DetectedObject(
                class_name=str(instance["class_name"]),
                confidence=float(instance["confidence"]),
                bounds=tuple(float(value) for value in instance["bounds"]),
                outer=outer,
                holes=holes,
                coverage=float(instance["coverage"]),
                frame_size=tuple(int(value) for value in instance["frame_size"]),
            )
        )
    return objects


def select_subject(objects: Sequence[DetectedObject]) -> Optional[List[DetectedObject]]:
    """The objects that make up the subject.

    `None` when the frame has no subject (a landscape, say): the caller then
    meters the whole frame rather than passing the background off as the subject.
    """
    candidates = [obj for obj in objects if obj.is_subject]
    if not candidates:
        return None
    people = [obj for obj in candidates if obj.class_name == "person"]
    if people:
        return people
    # Without a person the largest candidate wins: the allowlist already keeps
    # the background out, so this cannot pick the sky or the ground.
    best = max(candidates, key=lambda obj: obj.coverage * obj.confidence)
    return [best]


def display_label(class_name: str) -> str:
    """The class name as the panel shows it."""
    return class_name.replace("_", " ").capitalize()
