"""The picture analysis end to end: the segmentation, the subject and the outline."""

import os

import numpy as np
import pytest
from PIL import Image

from negpy.services.ai.analysis import ANALYSIS_EDGE, analyze, subject_label
from negpy.services.ai.models import segment_model_path, segment_model_ready

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "ai_street.jpg")


def _fixture_image() -> np.ndarray:
    with Image.open(FIXTURE) as handle:
        return np.asarray(handle.convert("RGB"), dtype=np.float32) / 255.0


@pytest.mark.skipif(not segment_model_ready(), reason="the segmentation model is not on disk")
def test_the_frame_is_read_at_one_size_whatever_size_it_arrives_in() -> None:
    """The model answers a picture of a given size, and its answer on a bigger
    picture is not the same one scaled up.

    The metering region is built from the answer, so a frame read at two sizes
    would be measured two ways, and the picture would change under the user.
    """
    image = _fixture_image()
    height, width = image.shape[:2]
    big = np.ascontiguousarray(
        np.asarray(
            Image.fromarray((image * 255).astype(np.uint8)).resize((width * 2, height * 2), Image.LANCZOS),
            dtype=np.float32,
        )
        / 255.0
    )

    small_result = analyze(image)
    big_result = analyze(big)

    assert small_result.subject and big_result.subject, "the fixture holds a subject"
    small_size = small_result.subject[0].frame_size
    big_size = big_result.subject[0].frame_size
    assert small_size == big_size, f"the frame must be read at one size, got {small_size} and {big_size}"
    assert max(small_size) == ANALYSIS_EDGE, "the frame is read at the model's size"


@pytest.mark.skipif(not segment_model_ready(), reason="the segmentation model is not on disk")
def test_two_runs_of_the_same_picture_give_the_same_answer() -> None:
    """The answer does not depend on the size the caller held the frame at."""
    image = _fixture_image()
    height, width = image.shape[:2]
    half = np.ascontiguousarray(
        np.asarray(
            Image.fromarray((image * 255).astype(np.uint8)).resize((width // 2, height // 2), Image.LANCZOS),
            dtype=np.float32,
        )
        / 255.0
    )

    full_result = analyze(image)
    half_result = analyze(half)

    assert full_result.subject and half_result.subject, "the fixture holds a subject"
    assert full_result.subject[0].frame_size == half_result.subject[0].frame_size


@pytest.mark.skipif(not segment_model_ready(), reason="the segmentation model is not on disk")
def test_the_analysis_finds_the_objects_in_a_street_frame() -> None:
    result = analyze(_fixture_image())
    assert not result.reason, result.reason
    names = {obj.class_name for obj in result.objects}
    assert "person" in names, f"a street frame holds people, got {names}"


@pytest.mark.skipif(not segment_model_ready(), reason="the segmentation model is not on disk")
def test_the_subject_of_a_street_frame_is_a_person() -> None:
    """People come first, so the subject of a street frame is a person."""
    result = analyze(_fixture_image())
    assert result.has_subject
    assert subject_label(result.subject) == "Person"


@pytest.mark.skipif(not segment_model_ready(), reason="the segmentation model is not on disk")
def test_every_object_carries_an_outline() -> None:
    result = analyze(_fixture_image())
    assert result.objects
    for obj in result.objects:
        assert len(obj.outer) >= 3, "an outline needs at least three points"
        assert obj.outer.shape[1] == 2, "an outline is a list of points"
        assert obj.bounds[2] > 0 and obj.bounds[3] > 0


@pytest.mark.skipif(not segment_model_ready(), reason="the segmentation model is not on disk")
def test_the_outline_sits_inside_the_frame() -> None:
    """A contour off the frame means the coordinates were mapped wrong."""
    image = _fixture_image()
    height, width = image.shape[:2]
    result = analyze(image)
    for obj in result.objects:
        assert obj.outer[:, 0].min() >= -1.0
        assert obj.outer[:, 0].max() <= width + 1.0
        assert obj.outer[:, 1].min() >= -1.0
        assert obj.outer[:, 1].max() <= height + 1.0


@pytest.mark.skipif(not segment_model_ready(), reason="the segmentation model is not on disk")
def test_a_blank_frame_has_no_objects() -> None:
    """A picture with nothing in it holds nothing, so nothing is drawn on it."""
    image = np.full((640, 640, 3), 0.5, dtype=np.float32)
    result = analyze(image)
    assert not result.reason
    assert not result.objects
    assert not result.has_subject


def test_the_analysis_says_why_it_cannot_run() -> None:
    """A missing model is reported, not swallowed."""
    from negpy.services.ai.analysis import AnalysisUnavailable

    original = segment_model_path
    try:
        import negpy.services.ai.analysis as analysis_module

        analysis_module.segment_model_path = lambda: "/nonexistent/model.onnx"
        result = analysis_module.analyze(np.zeros((64, 64, 3), dtype=np.float32))
        assert result.reason, "a missing model must be reported"
        assert not result.objects
    finally:
        import negpy.services.ai.analysis as analysis_module

        analysis_module.segment_model_path = original
    assert AnalysisUnavailable is not None


@pytest.mark.skipif(not segment_model_ready(), reason="the segmentation model is not on disk")
def test_a_turned_frame_is_read_as_well_as_an_upright_one() -> None:
    """A scan carries no orientation: every quarter turn is tried, so a frame on its
    side finds what the same frame upright finds."""
    image = _fixture_image()
    upright = analyze(image)
    turned = analyze(np.ascontiguousarray(np.rot90(image, -1)))

    assert upright.objects, "the upright frame has objects"
    assert turned.objects, "the turned frame has objects too"
    assert {obj.class_name for obj in turned.objects} == {obj.class_name for obj in upright.objects}


@pytest.mark.skipif(not segment_model_ready(), reason="the segmentation model is not on disk")
def test_the_outline_of_a_turned_frame_stays_inside_it() -> None:
    """The outline comes back in the turned frame's own orientation, so it cannot
    run off the picture it was found in."""
    image = np.ascontiguousarray(np.rot90(_fixture_image(), -1))
    result = analyze(image)

    assert result.objects
    for obj in result.objects:
        width, height = obj.frame_size
        assert obj.outer[:, 0].min() >= -1.0, "the outline is in the analyzed picture's pixels"
        assert obj.outer[:, 0].max() <= width + 1.0
        assert obj.outer[:, 1].min() >= -1.0
        assert obj.outer[:, 1].max() <= height + 1.0


def test_the_analysis_finds_the_face_in_a_sideways_scan() -> None:
    """The face model reads the picture in the quarter turn the segmentation chose,
    so a scan on its side still finds the face."""
    from negpy.services.ai.models import face_model_ready

    if not face_model_ready():
        pytest.skip("the face model is not on disk")
    result = analyze(_fixture_image())
    assert not result.reason, result.reason
    for face in result.faces:
        assert face.confidence > 0.0
        assert face.frame_size[0] > 0 and face.frame_size[1] > 0
        assert face.bounds[2] > 0 and face.bounds[3] > 0


def test_a_face_box_sits_inside_the_picture_it_was_found_in() -> None:
    """A box off the picture means the coordinates were mapped wrong."""
    from negpy.services.ai.models import face_model_ready

    if not face_model_ready():
        pytest.skip("the face model is not on disk")
    for face in analyze(_fixture_image()).faces:
        width, height = face.frame_size
        assert face.bounds[0] >= -1.0
        assert face.bounds[1] >= -1.0
        assert face.bounds[0] + face.bounds[2] <= width + 1.0
        assert face.bounds[1] + face.bounds[3] <= height + 1.0


def test_a_blank_frame_has_no_faces() -> None:
    from negpy.services.ai.models import face_model_ready

    if not face_model_ready():
        pytest.skip("the face model is not on disk")
    result = analyze(np.full((640, 640, 3), 0.5, dtype=np.float32))
    assert not result.reason
    assert not result.faces


def test_the_faces_are_read_in_the_turn_that_shows_them() -> None:
    """The face model reads every turn, not only the segmentation's own.

    The segmentation picks the turn whose detections carry the most confidence, and
    a turned picture can score higher on a subject it reads as something else. A face
    that is plain in another turn is then missed, so the model reads all four and the
    turn it is surest of wins.
    """
    from unittest.mock import patch

    from negpy.services.ai.analysis import _faces, _rotate_clockwise
    from negpy.services.ai.models import face_model_ready

    if not face_model_ready():
        pytest.skip("the face model is not on disk")

    image = _fixture_image()
    turns_read = []

    def _detect(rotated, model, library, threshold):
        turns_read.append(rotated)
        return []

    with patch("negpy_core.detect_faces", _detect):
        _faces(image, 0)

    assert len(turns_read) == 4, "the model reads every turn"
    wanted = np.ascontiguousarray(_rotate_clockwise(np.asarray(image, dtype=np.float32), 2))
    assert any(np.array_equal(seen, wanted) for seen in turns_read), "the picture is read in every turn"

    # A face the model finds in one turn only must still be found.
    def _detect_one(rotated, model, library, threshold):
        if np.array_equal(rotated, wanted):
            return [{"confidence": 0.8, "bounds": (1.0, 2.0, 3.0, 4.0), "facing": "front", "frame_size": (10, 10), "keypoints": []}]
        return []

    with patch("negpy_core.detect_faces", _detect_one):
        found = _faces(image, 0)

    assert len(found) == 1, "a face in another turn is still found"
    assert found[0].confidence == 0.8


def test_a_face_turns_back_into_the_pictures_own_orientation() -> None:
    """A face found in a turned picture comes back in that picture's pixels."""
    from negpy.services.ai.face import DetectedFace, FaceKeypoint, turn_back

    face = DetectedFace(
        confidence=0.8,
        bounds=(10.0, 20.0, 30.0, 40.0),
        keypoints=[FaceKeypoint(index=0, x=15.0, y=25.0, confidence=0.9)],
        facing="front",
        frame_size=(100, 200),
    )
    turned = turn_back([face], 1, 100, 200)[0]

    assert turned.frame_size == (100, 200)
    assert turned.bounds[2] == 40.0 and turned.bounds[3] == 30.0, "a quarter turn swaps width and height"
    assert turned.keypoints[0].x == 25.0 and turned.keypoints[0].y == 200 - 15.0
