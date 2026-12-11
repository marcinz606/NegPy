"""The AI metering region: the mask the analysis found, how it grows, where it lands
on the frame, and what the meters read with it.
"""

import numpy as np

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
