"""Which detections count as the subject of a frame.

The subject is the thing the photographer meant to shoot, so it is the thing the
meters read. Any detected object can be it: a toy on a table is as much a subject
as a person. A frame with people in it is metered by the people, because a face
and its skin are the metering reference a camera uses.

Three rules decide:

1. the background never counts. Sky, ground, grass and water cover the most area
   and score high, so a rule that took the largest reliable detection would
   always pick the background and meter the picture by its brightness,
2. people win over anything else,
3. a detection needs a minimum confidence and a minimum area, so a confident cup
   does not pull the metering onto itself.

The area rule does not apply to the only person in a frame: a person alone in a
wide shot is what the photographer came for, so its size does not decide.

Without a person the object that scores highest becomes the subject. The score
weighs how much of the frame it covers, how sure the model is and how near the
center of the frame it sits, because that is where the subject of a picture
usually is.

When nothing qualifies there is no subject. The caller falls back to the whole
frame rather than passing the background off as the subject.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

# The classes that are never the subject of a frame: the background.
#
# The model predicts the COCO 80, and none of them is a landscape class, so this
# list is a guard rather than a filter that runs on every frame. It names the
# classes a segmentation of any kind may report, so a background that reaches
# the pipeline by another route still cannot be metered by.
BACKGROUND_CLASSES = frozenset(
    {
        "sky",
        "ground",
        "grass",
        "water",
        "mountain",
        "sea",
        "river",
        "snow",
        "sand",
        "field",
        "road",
        "street",
        "tree",
        "forest",
        "wall",
        "floor",
        "building",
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
    def is_background(self) -> bool:
        """The class is the background of the frame."""
        return self.class_name in BACKGROUND_CLASSES

    @property
    def is_subject(self) -> bool:
        """The detection can act as the subject."""
        return not self.is_background and self.confidence >= MIN_CONFIDENCE and self.coverage >= MIN_COVERAGE

    @property
    def center_distance(self) -> float:
        """How far the object's center sits from the center of the frame.

        The distance runs from 0 for an object in the middle of the frame to
        about 0.71 for one in a corner. The frame size is the picture the
        analysis read, so the distance is the same whatever size that picture
        had.
        """
        width, height = self.frame_size
        if width <= 0 or height <= 0:
            return 0.0
        left, top, box_width, box_height = self.bounds
        center_x = (left + box_width * 0.5) / width
        center_y = (top + box_height * 0.5) / height
        return float(np.hypot(center_x - 0.5, center_y - 0.5))

    @property
    def score(self) -> float:
        """How well the object fits as the subject of the frame.

        The score weighs three things: how much of the frame the object covers,
        how sure the model is that it is there, and how near the center of the
        frame it sits. The center carries the least weight of the three, because
        the size of the object says more about the subject than its place does.
        """
        return self.coverage * self.confidence / (1.0 + self.center_distance)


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

    The only person in a frame is its subject whatever its size. In a crowd every
    person has to pass the area rule, so a small figure at the back stays out.
    """
    people = [obj for obj in objects if obj.class_name == "person" and obj.confidence >= MIN_CONFIDENCE]
    if len(people) == 1:
        return people
    people = [obj for obj in people if obj.coverage >= MIN_COVERAGE]
    if people:
        return people
    candidates = [obj for obj in objects if obj.is_subject]
    if not candidates:
        return None
    # Without a person the best-scoring candidate wins. The background is out, so
    # this cannot pick the sky or the ground.
    best = max(candidates, key=lambda obj: obj.score)
    return [best]


def display_label(class_name: str) -> str:
    """The class name as the panel shows it."""
    return class_name.replace("_", " ").capitalize()
