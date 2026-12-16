"""Which detections count as the subject of a frame."""

import numpy as np
import pytest

from negpy.services.ai.subject import (
    BACKGROUND_CLASSES,
    MIN_COVERAGE,
    DetectedObject,
    objects_from_instances,
    select_subject,
)


def _object(
    class_name: str,
    confidence: float = 0.9,
    coverage: float = 0.2,
    bounds: tuple = (0.0, 0.0, 10.0, 10.0),
    frame_size: tuple = (100, 100),
) -> DetectedObject:
    return DetectedObject(
        class_name=class_name,
        confidence=confidence,
        bounds=bounds,
        outer=np.zeros((0, 2)),
        holes=[],
        coverage=coverage,
        frame_size=frame_size,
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


def test_any_class_can_be_the_subject() -> None:
    """A toy on a table is as much a subject as a person."""
    for class_name in ("teddy bear", "keyboard", "book", "bicycle", "potted plant"):
        subject = select_subject([_object(class_name, 0.9, 0.15)])
        assert subject is not None, f"{class_name} can be the subject"
        assert [obj.class_name for obj in subject] == [class_name]


def test_the_object_near_the_center_wins() -> None:
    """The subject of a picture usually sits in the middle of it."""
    center = _object("teddy bear", 0.9, 0.2, bounds=(45.0, 45.0, 10.0, 10.0))
    corner = _object("keyboard", 0.9, 0.2, bounds=(0.0, 0.0, 10.0, 10.0))
    subject = select_subject([corner, center])
    assert subject is not None
    assert [obj.class_name for obj in subject] == ["teddy bear"]


def test_the_sure_object_wins_when_the_place_and_the_size_agree() -> None:
    """Two objects can sit on each other. Then the model's confidence decides."""
    bear = _object("teddy bear", 0.56, 0.068, bounds=(304.0, 312.0, 60.0, 60.0))
    cake = _object("cake", 0.53, 0.068, bounds=(303.0, 311.0, 60.0, 60.0))
    subject = select_subject([cake, bear])
    assert subject is not None
    assert [obj.class_name for obj in subject] == ["teddy bear"]


def test_a_person_wins_over_a_bigger_object() -> None:
    """A face and its skin are the metering reference a camera uses."""
    person = _object("person", 0.6, 0.05, bounds=(45.0, 45.0, 10.0, 10.0))
    teddy = _object("teddy bear", 0.95, 0.4, bounds=(0.0, 0.0, 60.0, 60.0))
    subject = select_subject([teddy, person])
    assert subject is not None
    assert [obj.class_name for obj in subject] == ["person"]


def test_the_only_person_is_the_subject_however_small() -> None:
    """A person alone in a wide shot is what the photographer came for, so its size
    does not keep it out."""
    subject = select_subject([_object("person", 0.6, 0.01), _object("teddy bear", 0.9, 0.2)])
    assert subject is not None
    assert [obj.class_name for obj in subject] == ["person"]


def test_a_person_too_small_to_measure_leaves_the_other_person_as_the_subject() -> None:
    """A person far in the background of a group does not carry the exposure of the frame."""
    small_person = _object("person", 0.6, 0.01, bounds=(45.0, 45.0, 5.0, 5.0))
    other_person = _object("person", 0.9, 0.2, bounds=(45.0, 45.0, 10.0, 10.0))
    subject = select_subject([small_person, other_person])
    assert subject is not None
    assert [obj.coverage for obj in subject] == [0.2]


def test_a_crowd_of_small_people_leaves_another_object_as_the_subject() -> None:
    """Every person of a group has to pass the area rule, so two small ones stay out."""
    small_person = _object("person", 0.6, 0.01, bounds=(45.0, 45.0, 5.0, 5.0))
    other_small_person = _object("person", 0.9, 0.02, bounds=(50.0, 50.0, 5.0, 5.0))
    teddy = _object("teddy bear", 0.9, 0.2, bounds=(45.0, 45.0, 10.0, 10.0))
    subject = select_subject([small_person, other_small_person, teddy])
    assert subject is not None
    assert [obj.class_name for obj in subject] == ["teddy bear"]


def test_every_person_counts_as_the_subject() -> None:
    """A group of people is metered by all of them."""
    subject = select_subject([_object("person", 0.9, 0.1), _object("teddy bear", 0.9, 0.3), _object("person", 0.8, 0.05)])
    assert subject is not None
    assert [obj.class_name for obj in subject] == ["person", "person"]


def test_an_object_in_the_middle_has_no_distance() -> None:
    middle = _object("teddy bear", bounds=(45.0, 45.0, 10.0, 10.0))
    assert middle.center_distance == pytest.approx(0.0)


def test_an_object_in_a_corner_is_far_from_the_middle() -> None:
    corner = _object("teddy bear", bounds=(0.0, 0.0, 10.0, 10.0))
    # The box's center sits at 5% across and down, so it is 0.45 from the
    # middle in both directions.
    assert corner.center_distance == pytest.approx(0.6364, abs=1e-4)


def test_a_detection_without_a_frame_size_sits_in_the_middle() -> None:
    """The distance is unknown, so it does not weigh against the object."""
    obj = _object("teddy bear", frame_size=(0, 0))
    assert obj.center_distance == 0.0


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


@pytest.mark.parametrize("class_name", sorted(BACKGROUND_CLASSES))
def test_the_background_classes_are_the_documented_ones(class_name: str) -> None:
    assert class_name in BACKGROUND_CLASSES
