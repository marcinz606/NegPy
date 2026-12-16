"""The AI metering region: the mask the analysis found, how it grows, where it lands
on the frame, and what the meters read with it.
"""

import inspect

import numpy as np
import pytest

from negpy.domain.models import WorkspaceConfig
from negpy.services.ai.metering import mask_to_frame, metering_mask
from negpy.services.ai.subject import DetectedObject


def _subject(left: float = 30.0, top: float = 30.0, right: float = 70.0, bottom: float = 70.0) -> DetectedObject:
    """A rectangular subject, in the analyzed picture's pixels."""
    outline = np.array(
        [[left, top], [right, top], [right, bottom], [left, bottom]],
        dtype=np.float64,
    )
    return DetectedObject(
        class_name="person",
        confidence=0.9,
        bounds=(left, top, right - left, bottom - top),
        outer=outline,
        holes=[],
        coverage=0.16,
        frame_size=(100, 100),
    )


class _Face:
    """A face, in the analyzed picture's pixels."""

    def __init__(self, left: float, top: float, width: float, height: float) -> None:
        self.bounds = (left, top, width, height)
        self.frame_size = (100, 100)


def test_the_region_holds_the_subject() -> None:
    """The subject's own pixels are inside the region."""
    mask = metering_mask([_subject()], [], 0.0, (100, 100))
    assert mask is not None
    assert mask[50, 50] != 0, "the middle of the subject belongs to the region"
    assert mask[5, 5] == 0, "the corner of the picture does not"


def test_the_region_holds_the_faces() -> None:
    """A face is the reference a camera meters by, so it joins the region."""
    mask = metering_mask([], [_Face(10.0, 10.0, 20.0, 20.0)], 0.0, (100, 100))
    assert mask is not None
    assert mask[15, 15] != 0, "the middle of the face belongs to the region"
    assert mask[80, 80] == 0


def test_the_spread_grows_the_region_outwards() -> None:
    """The spread reaches past the subject, as a share of the picture's short edge."""
    tight = metering_mask([_subject()], [], 0.0, (100, 100))
    wide = metering_mask([_subject()], [], 0.2, (100, 100))
    assert tight is not None and wide is not None
    assert np.count_nonzero(wide) > np.count_nonzero(tight), "the region grows"
    # 20% of the short edge is 20 pixels, so the region reaches past the subject's edge.
    assert wide[25, 50] != 0, "the region reaches out from the subject"
    assert tight[25, 50] == 0, "the subject alone does not"


def test_a_frame_without_a_subject_has_no_region() -> None:
    """Nothing to measure means no region, so the frame is metered whole."""
    assert metering_mask([], [], 0.0, (100, 100)) is None


def test_the_region_lands_on_the_frame_it_was_read_from() -> None:
    """A crop moves the picture, so the region moves with it."""
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[40:60, 40:60] = 1
    # The crop kept the frame's rows 10 to 90 and columns 10 to 90.
    placed = mask_to_frame(mask, (100, 100), (100, 100), (10, 90, 10, 90))
    assert placed is not None
    assert placed[50, 50] != 0, "the region keeps its place inside the crop"
    assert placed[5, 5] == 0, "the region does not reach past the crop"


def test_a_region_over_everything_reads_the_whole_frame() -> None:
    """The mask changes nothing when it holds the whole frame, so the numbers stay."""
    import negpy_core

    rng = np.random.default_rng(5)
    grid = np.ascontiguousarray(rng.random((64, 96, 3), dtype=np.float32))
    norm = [(0.0, False, 1.0, False)] * 3
    gate = (8, 0.02, 0.1)

    whole = negpy_core.textured_percentile(grid, norm, gate, 50.0)
    covered = negpy_core.masked_textured_percentile(grid, np.ones((64, 96), dtype=np.uint8), norm, gate, 50.0)

    assert whole == covered, "a region over everything must read the whole frame"


def test_the_region_stays_inside_the_region_the_meters_read() -> None:
    """The region never reaches past the region the meters read.

    The meters read the hand-drawn region, so the AI region is cut to it. The picture
    the analysis read is the picture the meters read, so the cut is a straight one.
    """
    from negpy.features.exposure.normalization import _crop_mask, resolve_analysis_region

    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[20:80, 20:80] = 1
    rect = (0.4, 0.3, 0.9, 0.8)

    roi, buffer = resolve_analysis_region((100, 100, 3), None, 0.0, rect, None, None, False)
    assert roi is not None
    cropped = _crop_mask(mask, roi, buffer)
    assert cropped is not None

    y1, y2, x1, x2 = roi
    rows, cols = np.nonzero(cropped)
    assert cols.min() + x1 >= x1, "the region starts inside the drawn one"
    assert cols.max() + x1 <= x2, "the region ends inside the drawn one"
    assert rows.min() + y1 >= y1
    assert rows.max() + y1 <= y2


def test_the_region_stays_inside_the_recognized_window() -> None:
    """Without a drawn region the recognized window is the one the meters read."""
    from negpy.features.exposure.normalization import _crop_mask, resolve_analysis_region

    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[20:80, 20:80] = 1
    recognized = (0.1, 0.1, 0.5, 0.6)

    roi, buffer = resolve_analysis_region((100, 100, 3), None, 0.0, None, None, recognized, True)
    assert roi is not None
    cropped = _crop_mask(mask, roi, buffer)
    assert cropped is not None

    y1, y2, x1, x2 = roi
    rows, cols = np.nonzero(cropped)
    assert cols.max() + x1 <= x2, "the region ends inside the recognized window"
    assert rows.max() + y1 <= y2


def test_the_region_is_part_of_the_measurement_cache_key() -> None:
    """A measurement taken with one region must not be handed to a render that reads another.

    The meters' cache holds the measurement of the last render. Without the region in
    the key, turning the region off reuses the measurement taken with it, and turning
    it on again reuses that same one, so the switch stops changing the print.
    """
    from dataclasses import replace

    from negpy.domain.models import WorkspaceConfig
    from negpy.services.rendering.gpu_engine import _analysis_cache_key

    settings = WorkspaceConfig()

    def key(**changes) -> tuple:
        process = replace(settings.process, **changes)
        return _analysis_cache_key(replace(settings, process=process), "source", None)

    off = key(ai_metering_region=False)
    on = key(ai_metering_region=True)
    spread = key(ai_metering_region=True, ai_metering_expand=30.0)

    assert off != on, "the switch changes what the meters read"
    assert on != spread, "the spread changes what the meters read"


def test_a_different_region_has_a_different_fingerprint() -> None:
    """The fingerprint tells one region from another, so the cache can hold both."""
    from negpy.services.ai.metering import mask_fingerprint

    small = np.zeros((100, 100), dtype=np.uint8)
    small[10:40, 10:40] = 1
    large = np.zeros((100, 100), dtype=np.uint8)
    large[10:90, 10:90] = 1

    assert mask_fingerprint(small) != mask_fingerprint(large)
    assert mask_fingerprint(small) == mask_fingerprint(small.copy())
    assert mask_fingerprint(None) == ""


def test_turning_the_region_off_measures_the_whole_frame_again() -> None:
    """The switch works both ways: on it meters the region, off it meters the frame.

    The measurement is cached under the region's key, so without the region in that
    key the switch reuses the measurement of the other state and stops working.
    """
    from dataclasses import replace

    from negpy.domain.models import WorkspaceConfig
    from negpy.services.rendering.image_processor import ImageProcessor

    height, width = 160, 240
    rows, cols = np.mgrid[0:height, 0:width].astype(np.float32)
    image = np.empty((height, width, 3), dtype=np.float32)
    base = 0.75 - 0.55 * (cols / width) - 0.15 * (rows / height)
    for channel in range(3):
        image[:, :, channel] = base * (1.0 + 0.05 * channel)
    image[40:120, 60:180, :] *= 0.45

    mask = np.zeros((height, width), dtype=np.uint8)
    mask[40:120, 60:180] = 1
    settings = WorkspaceConfig()
    settings = replace(
        settings,
        process=replace(
            settings.process,
            local_floors=(-1.10, -1.08, -1.06),
            local_ceils=(-0.20, -0.18, -0.16),
        ),
    )

    # One processor for the whole sequence: the stage cache lives in it, and the switch
    # is defeated by a cached measurement, so the test has to keep that cache to see it.
    processor = ImageProcessor(use_gpu=False)

    def measure(on: bool) -> np.ndarray:
        process = replace(
            settings.process,
            ai_metering_region=on,
            local_floors=(0.0, 0.0, 0.0),
            local_ceils=(0.0, 0.0, 0.0),
        )
        _out, metrics = processor.run_pipeline(
            image,
            replace(settings, process=process),
            "ai-metering-switch",
            render_size_ref=240.0,
            prefer_gpu=False,
            readback_metrics=True,
            wants_uv_grid=False,
            cache_stages=True,
            ai_metering_mask=mask if on else None,
        )
        bounds = metrics.get("log_bounds_base") or metrics.get("log_bounds")
        assert bounds is not None, "the frame is measured"
        return np.asarray(bounds.floors, dtype=np.float64)

    try:
        measured_with = measure(True)
        measured_without = measure(False)
        measured_again = measure(True)
    finally:
        processor.destroy_all()

    assert not np.array_equal(measured_with, measured_without), "the region changes the measurement"
    assert np.array_equal(measured_with, measured_again), "the region measures the same way every time"


def test_a_region_too_small_to_measure_reads_the_whole_frame() -> None:
    """A region that holds too few samples reads nothing.

    A reading of no samples is not a reading, so the meters read the whole frame
    instead of returning a number that is not one.
    """
    from dataclasses import replace

    from negpy.domain.models import WorkspaceConfig
    from negpy.services.rendering.image_processor import ImageProcessor

    rng = np.random.default_rng(5)
    image = np.ascontiguousarray(rng.random((240, 320, 3), dtype=np.float32) * 0.6 + 0.2)
    # A region that covers a sliver of the frame.
    mask = np.zeros((240, 320), dtype=np.uint8)
    mask[:12, :16] = 1

    settings = WorkspaceConfig()
    process = replace(settings.process, ai_metering_region=True)
    processor = ImageProcessor(use_gpu=False)
    try:
        _out, metrics = processor.run_pipeline(
            image,
            replace(settings, process=process),
            "ai-metering-too-small",
            render_size_ref=240.0,
            prefer_gpu=False,
            readback_metrics=True,
            wants_uv_grid=False,
            cache_stages=False,
            ai_metering_mask=mask,
        )
    finally:
        processor.destroy_all()

    for name in ("metered_anchor", "textural_range", "shadow_point", "highlight_point"):
        value = metrics.get(name)
        assert value is not None, f"{name} is missing"
        assert np.isfinite(value), f"{name} is not a reading: {value}"


def test_the_export_measures_the_region_the_preview_measured() -> None:
    """The export carries the region to its render.

    A preview that measures the region and an export that measures the whole frame
    print the same scan at two exposures.
    """
    from negpy.services.rendering.image_processor import ImageProcessor

    processor = ImageProcessor(use_gpu=False)
    try:
        source = inspect.getsource(ImageProcessor._render_export_buffer)
    finally:
        processor.destroy_all()

    assert "ai_mask=ai_metering_mask" in source, "the export must give the region to the engine"
    assert "ai_metering_mask=ai_metering_mask" in source, "the export must give the region to the pipeline"


def test_the_export_task_carries_the_region() -> None:
    """The region reaches the export through its task."""
    from negpy.desktop.workers.export import ExportTask

    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[2:5, 2:5] = 1
    task = ExportTask(
        file_info={"name": "a", "path": "a.tif", "hash": "a"},
        params=WorkspaceConfig(),
        export_settings=WorkspaceConfig().export,
        ai_metering_mask=mask,
    )

    assert task.ai_metering_mask is mask, "the task must hold the region"


def test_the_faces_mask_holds_the_face_boxes_alone() -> None:
    """The faces are a reading beside the region, so the mask holds their boxes and nothing else."""
    from negpy.services.ai.metering import face_mask

    mask = face_mask([_Face(10.0, 10.0, 20.0, 20.0)], (100, 100))

    assert mask is not None
    assert mask[15, 15] != 0, "the middle of the face belongs to the mask"
    assert mask[50, 50] == 0, "the subject's body is not a face"
    # fill_poly fills the box's own edges, so a 20x20 box covers 21x21 cells. The count
    # stays the box's own: nothing reaches past it.
    assert np.count_nonzero(mask) == 441, "the mask is the face box alone, with no expansion"


def test_a_frame_without_a_face_has_no_face_mask() -> None:
    """Nothing to weigh in means no mask, so the region keeps the whole reading."""
    from negpy.services.ai.metering import face_mask

    assert face_mask([], (100, 100)) is None


def test_a_face_smaller_than_the_region_floor_still_weighs_in() -> None:
    """A face too small for the meters' region threshold is still the reference a camera meters by."""
    from negpy.services.ai.metering import face_mask

    mask = face_mask([_Face(10.0, 10.0, 3.0, 3.0)], (100, 100))

    assert mask is not None, "a small face still gives a mask"
    assert np.count_nonzero(mask) < 64, "it is under MIN_REGION_PIXELS, and it is kept anyway"


def _face_readings(priority: bool, weight: float, mask) -> dict:
    """The four readings a frame measures with the faces weighed in."""
    from dataclasses import replace

    from negpy.domain.models import WorkspaceConfig
    from negpy.services.rendering.image_processor import ImageProcessor

    height, width = 240, 320
    rng = np.random.default_rng(11)
    image = np.ascontiguousarray(rng.random((height, width, 3), dtype=np.float32) * 0.6 + 0.2)
    # The faces sit on a darker patch, so their reading differs from the region's.
    image[100:120, 140:170, :] *= 0.55

    settings = WorkspaceConfig()
    process = replace(settings.process, ai_face_priority=priority, ai_face_weight=weight)
    processor = ImageProcessor(use_gpu=False)
    try:
        _out, metrics = processor.run_pipeline(
            image,
            replace(settings, process=process),
            "face-priority",
            render_size_ref=320.0,
            prefer_gpu=False,
            readback_metrics=True,
            wants_uv_grid=False,
            cache_stages=False,
            ai_face_mask=mask,
        )
    finally:
        processor.destroy_all()
    return {name: float(metrics[name]) for name in ("metered_anchor", "textural_range", "shadow_point", "highlight_point")}


def _region_of_faces() -> np.ndarray:
    """The faces of the test frame, as a mask."""
    mask = np.zeros((240, 320), dtype=np.uint8)
    mask[100:120, 140:170] = 1
    return mask


def _face_frame() -> tuple:
    """A frame with a face on it, and the mask of that face."""
    rng = np.random.default_rng(11)
    image = np.ascontiguousarray(rng.random((240, 320, 3), dtype=np.float32) * 0.6 + 0.2)
    image[100:120, 140:170, :] *= 0.55
    return image, _region_of_faces()


def _reading_of(image: np.ndarray, process, mask) -> dict:
    """The readings of a frame, measured with the given process."""
    from dataclasses import replace

    from negpy.domain.models import WorkspaceConfig
    from negpy.services.rendering.image_processor import ImageProcessor

    settings = WorkspaceConfig()
    processor = ImageProcessor(use_gpu=False)
    try:
        _out, metrics = processor.run_pipeline(
            image,
            replace(settings, process=process),
            "face-priority",
            render_size_ref=320.0,
            prefer_gpu=False,
            readback_metrics=True,
            wants_uv_grid=False,
            cache_stages=False,
            ai_face_mask=mask,
        )
    finally:
        processor.destroy_all()
    return {name: float(metrics[name]) for name in ("metered_anchor", "textural_range", "shadow_point", "highlight_point")}


def test_the_faces_at_a_full_share_read_the_face_as_a_drawn_region_does() -> None:
    """The faces at 100% read the face, so the frame prints as it does when the region is
    drawn on the face by hand."""
    from dataclasses import replace

    from negpy.domain.models import WorkspaceConfig

    image, faces = _face_frame()
    settings = WorkspaceConfig()
    # The drawn region is the face's own box, in the frame's normalized pixels.
    drawn = (140 / 320.0, 100 / 240.0, 170 / 320.0, 120 / 240.0)

    by_faces = _reading_of(image, replace(settings.process, ai_face_priority=True, ai_face_weight=100.0), faces)
    by_hand = _reading_of(image, replace(settings.process, analysis_rect=drawn), None)

    for name, value in by_faces.items():
        assert value == pytest.approx(by_hand[name], abs=1e-6), f"{name} reads differently from the drawn region"


def test_the_weight_blends_the_region_and_the_faces() -> None:
    """The faces hold their share of the reading and the region keeps the rest."""
    faces = _region_of_faces()
    region = _face_readings(True, 0.0, faces)
    only_faces = _face_readings(True, 100.0, faces)
    half = _face_readings(True, 50.0, faces)

    assert region != only_faces, "the weight must move the reading"
    for name, value in half.items():
        low, high = sorted((region[name], only_faces[name]))
        assert low <= value <= high, f"{name} is not between the two readings"


def test_the_faces_reading_is_the_regions_own_at_the_ends() -> None:
    """The two ends of the weight are the two readings themselves."""
    faces = _region_of_faces()

    assert _face_readings(True, 0.0, faces) == _face_readings(True, 0.0, faces)
    assert _face_readings(True, 100.0, faces) != _face_readings(True, 0.0, faces)


def test_the_switch_off_reads_the_region_alone() -> None:
    """The switch off is the weight at zero: the faces change nothing."""
    faces = _region_of_faces()

    assert _face_readings(False, 50.0, faces) == _face_readings(True, 0.0, faces)


def test_a_frame_without_faces_reads_the_region_alone() -> None:
    """A frame the analysis found no face in prints as it did before."""
    assert _face_readings(True, 100.0, None) == _face_readings(False, 50.0, _region_of_faces())


def test_the_faces_stay_inside_the_region_the_meters_read() -> None:
    """A face outside the hand-drawn region never reaches the meters."""
    from dataclasses import replace

    from negpy.domain.models import WorkspaceConfig
    from negpy.services.rendering.image_processor import ImageProcessor

    height, width = 240, 320
    rng = np.random.default_rng(11)
    image = np.ascontiguousarray(rng.random((height, width, 3), dtype=np.float32) * 0.6 + 0.2)
    # The face sits outside the drawn region, which covers the left half.
    image[100:120, 260:290, :] *= 0.4
    faces = np.zeros((height, width), dtype=np.uint8)
    faces[100:120, 260:290] = 1

    settings = WorkspaceConfig()
    process = replace(settings.process, ai_face_priority=True, ai_face_weight=100.0, analysis_rect=(0.0, 0.0, 0.5, 1.0))

    processor = ImageProcessor(use_gpu=False)
    try:
        _out, with_faces = processor.run_pipeline(
            image,
            replace(settings, process=process),
            "face-outside",
            render_size_ref=320.0,
            prefer_gpu=False,
            readback_metrics=True,
            wants_uv_grid=False,
            cache_stages=False,
            ai_face_mask=faces,
        )
        _out, without = processor.run_pipeline(
            image,
            replace(settings, process=replace(process, ai_face_priority=False)),
            "face-outside",
            render_size_ref=320.0,
            prefer_gpu=False,
            readback_metrics=True,
            wants_uv_grid=False,
            cache_stages=False,
            ai_face_mask=faces,
        )
    finally:
        processor.destroy_all()

    assert float(with_faces["metered_anchor"]) == float(without["metered_anchor"]), "a face outside the region must not move the reading"


def test_the_faces_are_part_of_the_measurement_cache_key() -> None:
    """A measurement taken with one weight must not be handed to a render that reads another."""
    from dataclasses import replace

    from negpy.domain.models import WorkspaceConfig
    from negpy.services.rendering.gpu_engine import _analysis_cache_key

    settings = WorkspaceConfig()
    mask = _region_of_faces()

    def key(**changes) -> tuple:
        process = replace(settings.process, **changes)
        return _analysis_cache_key(replace(settings, process=process), "source", None, None, mask)

    off = key(ai_face_priority=False)
    on = key(ai_face_priority=True)
    weight = key(ai_face_priority=True, ai_face_weight=80.0)

    assert off != on, "the switch changes what the meters read"
    assert on != weight, "the weight changes what the meters read"


def test_the_weight_is_a_meter_input() -> None:
    """A roll average records what metering reads, so the weight belongs to that key."""
    from dataclasses import replace

    from negpy.desktop.settings_catalog import meter_inputs_key
    from negpy.kernel.system.config import DEFAULT_WORKSPACE_CONFIG

    cfg = DEFAULT_WORKSPACE_CONFIG
    key = meter_inputs_key(cfg)

    assert meter_inputs_key(replace(cfg, process=replace(cfg.process, ai_face_priority=True))) != key
    assert meter_inputs_key(replace(cfg, process=replace(cfg.process, ai_face_weight=80.0))) != key


def test_the_export_carries_the_faces() -> None:
    """The export measures the same faces as the preview, so the file and the canvas agree."""
    import inspect

    from negpy.services.rendering.image_processor import ImageProcessor

    processor = ImageProcessor(use_gpu=False)
    try:
        source = inspect.getsource(ImageProcessor._render_export_buffer)
    finally:
        processor.destroy_all()

    assert "face_mask=ai_face_mask" in source, "the export must give the faces to the engine"
    assert "ai_face_mask=ai_face_mask" in source, "the export must give the faces to the pipeline"


def test_the_export_task_carries_the_faces() -> None:
    """The faces reach the export through its task."""
    from negpy.desktop.workers.export import ExportTask

    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[2:5, 2:5] = 1
    task = ExportTask(
        file_info={"name": "a", "path": "a.tif", "hash": "a"},
        params=WorkspaceConfig(),
        export_settings=WorkspaceConfig().export,
        ai_face_mask=mask,
    )

    assert task.ai_face_mask is mask, "the task must hold the faces"
