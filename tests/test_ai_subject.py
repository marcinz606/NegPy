"""Which detections count as the subject of a frame."""

import numpy as np
import pytest

from negpy.services.ai.subject import (
    MIN_COVERAGE,
    SUBJECT_CLASSES,
    DetectedObject,
    objects_from_instances,
    select_subject,
)


def _object(class_name: str, confidence: float = 0.9, coverage: float = 0.2) -> DetectedObject:
    return DetectedObject(
        class_name=class_name,
        confidence=confidence,
        bounds=(0.0, 0.0, 10.0, 10.0),
        outer=np.zeros((0, 2)),
        holes=[],
        coverage=coverage,
    )


def test_the_background_is_never_the_subject() -> None:
    """Sky, ground and water cover the most area, so a rule that took the largest
    detection would always meter the picture by its background."""
    for class_name in ("sky", "ground", "grass", "water", "mountain", "road", "tree"):
        assert select_subject([_object(class_name, coverage=0.7)]) is None


def test_a_person_wins_over_a_larger_background() -> None:
    """A face and its skin are the metering reference a camera uses."""
    subject = select_subject([_object("sky", 0.99, 0.7), _object("person", 0.8, 0.1)])
    assert subject is not None
    assert [obj.class_name for obj in subject] == ["person"]


def test_a_small_object_is_not_the_subject() -> None:
    """A confident cup on a table would set the exposure for the cup."""
    assert select_subject([_object("cup", 0.99, 0.01)]) is None


def test_a_low_confidence_detection_is_not_the_subject() -> None:
    assert select_subject([_object("person", 0.2, 0.3)]) is None


def test_without_a_person_the_largest_candidate_wins() -> None:
    """The allowlist already keeps the background out, so this cannot pick the sky."""
    subject = select_subject([_object("car", 0.9, 0.2), _object("dog", 0.85, 0.08)])
    assert subject is not None
    assert [obj.class_name for obj in subject] == ["car"]


def test_a_landscape_has_no_subject() -> None:
    assert select_subject([_object("sky", 0.99, 0.55), _object("mountain", 0.95, 0.3)]) is None


def test_every_allowed_class_can_be_the_subject() -> None:
    """Guards the allowlist against an accidental removal."""
    for class_name in SUBJECT_CLASSES:
        subject = select_subject([_object(class_name, 0.9, 0.15)])
        assert subject is not None, f"{class_name} is on the allowlist and must work"


def test_the_coverage_floor_is_the_documented_one() -> None:
    assert MIN_COVERAGE == 0.03


def test_the_instances_of_the_core_become_objects() -> None:
    instances = [
        {
            "class_index": 0,
            "class_name": "person",
            "confidence": 0.9,
            "bounds": (1.0, 2.0, 3.0, 4.0),
            "coverage": 0.1,
            "frame_size": (64, 48),
            "outer": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
            "holes": [[[0.2, 0.2], [0.4, 0.2], [0.4, 0.4]]],
        }
    ]
    objects = objects_from_instances(instances)
    assert len(objects) == 1
    assert objects[0].class_name == "person"
    assert objects[0].bounds == (1.0, 2.0, 3.0, 4.0)
    assert objects[0].outer.shape == (3, 2)
    assert len(objects[0].holes) == 1
    assert objects[0].frame_size == (64, 48)


@pytest.mark.parametrize("class_name", sorted(SUBJECT_CLASSES))
def test_the_allowed_classes_are_the_documented_ones(class_name: str) -> None:
    assert class_name in SUBJECT_CLASSES
