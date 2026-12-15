"""The picture analysis behind the AI Recognition card: what is in the frame and
what kind of frame it is.

The segmentation runs in the Rust core, which loads the ONNX Runtime the
`onnxruntime` wheel already carries. The scene recognition uses the CLIP model the
app downloads for search by meaning, so no second model is needed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from negpy.kernel.system.logging import get_logger
from negpy.kernel.system.i18n import tr
from negpy.services.ai import scene as scene_service
from negpy.services.ai.models import orientation_model_path, runtime_library_path, segment_model_path
from negpy.services.ai.face import DetectedFace, faces_from_detections, turn_back as faces_turn_back
from negpy.services.ai.models import face_model_path, set_coreml_cache_dir
from negpy.services.ai.orientation import Orientation
from negpy.services.ai.subject import DetectedObject, display_label, objects_from_instances, select_subject

logger = get_logger(__name__)

# The lowest confidence a detection may have.
CONFIDENCE_THRESHOLD = 0.30

# The mask value that counts as part of the object.
MASK_THRESHOLD = 0.5

# How far a contour vertex may sit from the line between its neighbours, in source
# pixels. A hair's breadth keeps the outline readable at any zoom.
CONTOUR_TOLERANCE = 1.0

# The long edge of the picture the model reads. The model answers a picture of a
# given size, and its answer on a bigger picture is not the same one scaled up, so
# every analysis reads a frame of this size. The metering region is built from the
# answer, so two runs that read different sizes would measure the frame differently.
ANALYSIS_EDGE = 640


def read_size(pixels: np.ndarray) -> np.ndarray:
    """The frame at the size the model reads.

    The frame is scaled to the model's edge, up or down, so the model always reads
    a picture of the same size.

    The size follows the frame's shape and not the size it came in, so two runs
    that hold the same picture hold the same picture for the model.
    """
    height, width = pixels.shape[:2]
    if height == 0 or width == 0:
        return pixels
    # The short edge follows the long one, so the shape is the same whatever size
    # the frame came in.
    if width >= height:
        target = (ANALYSIS_EDGE, max(1, int(round(ANALYSIS_EDGE * height / width))))
    else:
        target = (max(1, int(round(ANALYSIS_EDGE * width / height))), ANALYSIS_EDGE)
    import negpy_core

    return negpy_core.resize_area(np.ascontiguousarray(pixels, dtype=np.float32), target)


class AnalysisUnavailable(Exception):
    """The analysis cannot run: the model or the runtime library is missing."""


# The stable keys the panel turns into text. A key keeps the message out of the code that
# fails, so the panel can name it in the user's language.
REASON_RUNTIME_MISSING = "runtime_missing"
REASON_MODEL_MISSING = "model_missing"
REASON_NO_COLORS = "no_colors"


@dataclass
class FrameAnalysis:
    """What the analysis found in one frame."""

    # Every detection, subject or not.
    objects: List[DetectedObject] = field(default_factory=list)
    # The subject of the frame, empty when it has none.
    subject: List[DetectedObject] = field(default_factory=list)
    # The faces in the frame, empty when it has none.
    faces: List[DetectedFace] = field(default_factory=list)
    # How far the frame leans off upright, empty when the model could not tell.
    orientation: Optional[Orientation] = None
    # The scene of the frame.
    scene: scene_service.SceneAssessment = field(default_factory=scene_service.SceneAssessment)
    # Why the analysis could not run, empty when it ran.
    reason: str = ""

    @property
    def has_subject(self) -> bool:
        """The frame has a subject."""
        return bool(self.subject)


def _segment(image: np.ndarray) -> tuple:
    """The detections of a picture and the quarter turn that won, from the Rust core.

    A scan carries no orientation, and the model reads a picture it sees upright
    far better than the same picture turned a quarter: a frame on its side is
    read as a bird, not a person. So every quarter turn is tried and the one whose
    detections carry the most confidence wins; its outlines are turned back to
    the picture's own orientation. The winning turn comes back with them, because
    the face model reads the same turned picture.
    """
    import negpy_core

    # The core names the directory it caches the compiled models in, and it reads it when it
    # builds the first session, so this runs before that.
    set_coreml_cache_dir()
    library = runtime_library_path()
    if library is None:
        raise AnalysisUnavailable(REASON_RUNTIME_MISSING)
    model = segment_model_path()
    if not os.path.isfile(model):
        raise AnalysisUnavailable(REASON_MODEL_MISSING)
    pixels = np.ascontiguousarray(np.asarray(image, dtype=np.float32))
    height, width = pixels.shape[:2]
    best: List[DetectedObject] = []
    best_score = -1.0
    best_turns = 0
    for turns in range(4):
        rotated = _rotate_clockwise(pixels, turns)
        try:
            instances = negpy_core.segment_instances(
                rotated,
                model,
                library,
                CONFIDENCE_THRESHOLD,
                MASK_THRESHOLD,
                CONTOUR_TOLERANCE,
            )
        except RuntimeError as error:
            raise AnalysisUnavailable(REASON_MODEL_MISSING) from error
        objects = objects_from_instances(instances)
        score = sum(obj.confidence for obj in objects)
        # A tie keeps the earlier turn: the unrotated picture is tried first.
        if score > best_score:
            best_score = score
            best_turns = turns
            best = _turn_back(objects, turns, width, height)
    return best, best_turns


def _faces(image: np.ndarray, turns: int) -> List[DetectedFace]:
    """The faces of a picture, read in the quarter turn that shows them best.

    The face model reads an upright face far better than the same face turned a
    quarter, so it runs on the turned picture and its boxes are turned back from
    there. The segmentation's own turn is not the one that shows a face best: it
    picks the turn whose detections carry the most confidence, and a turned picture
    can score higher on a subject it reads as something else. So every turn is read
    and the one whose face the model is surest of wins, with `turns` breaking a tie
    in favour of the segmentation's answer.
    """
    import negpy_core

    library = runtime_library_path()
    if library is None:
        raise AnalysisUnavailable(REASON_RUNTIME_MISSING)
    model = face_model_path()
    if not os.path.isfile(model):
        raise AnalysisUnavailable(REASON_MODEL_MISSING)
    pixels = np.ascontiguousarray(np.asarray(image, dtype=np.float32))
    height, width = pixels.shape[:2]
    best: List[DetectedFace] = []
    best_score = -1.0
    for turn in (turns, (turns + 1) % 4, (turns + 2) % 4, (turns + 3) % 4):
        rotated = _rotate_clockwise(pixels, turn)
        try:
            detections = negpy_core.detect_faces(rotated, model, library, CONFIDENCE_THRESHOLD)
        except RuntimeError as error:
            raise AnalysisUnavailable(REASON_MODEL_MISSING) from error
        if not detections:
            continue
        # The surest face decides the turn: a picture with a face in it outranks one
        # the model is unsure about, whatever else it holds.
        score = max(float(found["confidence"]) for found in detections)
        if score > best_score:
            best_score = score
            best = faces_turn_back(faces_from_detections(detections), turn, width, height)
    return best


def _rotate_clockwise(image: np.ndarray, turns: int) -> np.ndarray:
    """The picture turned a quarter turn clockwise, `turns` times."""
    return np.ascontiguousarray(np.rot90(image, -turns % 4))


def _orientation(image: np.ndarray) -> Optional[Orientation]:
    """How far the picture leans off upright, or None when the model cannot say.

    The orientation model was trained for exactly this, so it answers in one pass
    and gives a real confidence. It is read on the picture as it is shown, so its
    answer already accounts for the rotation the frame carries.
    """
    import negpy_core

    library = runtime_library_path()
    if library is None:
        return None
    model = orientation_model_path()
    if not os.path.isfile(model):
        return None
    # The model reads 0…255, the same scale the engine hands the picture over in.
    pixels = np.ascontiguousarray(np.asarray(image, dtype=np.float32) * 255.0)
    try:
        found = negpy_core.detect_orientation(pixels, model, library)
    except RuntimeError as error:
        logger.warning(f"The orientation model failed: {error}")
        return None
    return Orientation(
        content_angle=float(found["content_angle"]),
        confidence=float(found["confidence"]),
        quarter_turns=int(found["quarter_turns"]),
    )


def _turn_back(objects: List[DetectedObject], turns: int, width: int, height: int) -> List[DetectedObject]:
    """The objects of a turned picture, in the picture's own orientation."""
    if turns % 4 == 0:
        return objects
    from dataclasses import replace

    turned: List[DetectedObject] = []
    for obj in objects:
        outer = np.asarray([_back_point(turns, x, y, width, height) for x, y in obj.outer], dtype=np.float64)
        holes = [np.asarray([_back_point(turns, x, y, width, height) for x, y in hole], dtype=np.float64) for hole in obj.holes]
        corners = [
            _back_point(turns, obj.bounds[0], obj.bounds[1], width, height),
            _back_point(turns, obj.bounds[0] + obj.bounds[2], obj.bounds[1] + obj.bounds[3], width, height),
        ]
        left = min(corners[0][0], corners[1][0])
        top = min(corners[0][1], corners[1][1])
        right = max(corners[0][0], corners[1][0])
        bottom = max(corners[0][1], corners[1][1])
        turned.append(
            replace(
                obj,
                bounds=(left, top, right - left, bottom - top),
                outer=outer,
                holes=holes,
                frame_size=(width, height),
            )
        )
    return turned


def _back_point(turns: int, x: float, y: float, width: int, height: int) -> tuple:
    """A point of the turned picture, back in the picture's own orientation."""
    turns %= 4
    if turns == 1:
        return (y, height - x)
    if turns == 2:
        return (width - x, height - y)
    if turns == 3:
        return (width - y, x)
    return (x, y)


def analyze(image: np.ndarray) -> FrameAnalysis:
    """Analyze one frame.

    The segmentation runs first: when the model is missing there is nothing to
    show, and the panel says why. The faces and the scene run after, and a failure
    there does not lose the objects.

    The frame is read at one fixed size, so the answer does not depend on the size
    the caller had. The model's answer on a bigger picture is not the same one
    scaled up, and the metering region is built from the answer, so a frame read
    at two sizes would be measured two ways.
    """
    pixels = np.asarray(image, dtype=np.float32)
    if pixels.ndim != 3 or pixels.shape[2] != 3:
        raise AnalysisUnavailable(REASON_NO_COLORS)
    pixels = read_size(pixels)
    try:
        objects, turns = _segment(pixels)
    except AnalysisUnavailable as error:
        return FrameAnalysis(reason=str(error))
    subject = select_subject(objects)
    result = FrameAnalysis(objects=objects, subject=subject or [])
    try:
        result.orientation = _orientation(pixels)
    except Exception as error:  # The direction is extra; the objects still stand.
        logger.warning(f"Orientation detection failed: {error}")
    try:
        result.faces = _faces(pixels, turns)
    except Exception as error:  # The faces are extra; the objects still stand.
        logger.warning(f"Face detection failed: {error}")
    try:
        result.scene = scene_service.assess(pixels)
    except Exception as error:  # The scene is extra; the objects still stand.
        logger.warning(f"Scene recognition failed: {error}")
        result.scene = scene_service.SceneAssessment(evidence=[f"Scene recognition failed: {error}"])
    return result


def subject_label(subject: List[DetectedObject]) -> str:
    """The subject of a frame, as the panel shows it."""
    if not subject:
        return tr("No subject found")
    labels = sorted({display_label(obj.class_name) for obj in subject})
    return ", ".join(labels)
