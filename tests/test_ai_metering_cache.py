"""The AI metering region's place in the render cache.

The region decides which pixels the meters read, so a measurement taken with one
region must not be handed to a render that reads another. The cache keys carry the
region's identity, and the bounds the region measured are dropped when it changes.
"""

from dataclasses import replace

import numpy as np

from negpy.domain.models import WorkspaceConfig
from negpy.features.process.models import invalidate_local_bounds
from negpy.services.rendering.image_processor import ImageProcessor


def _image() -> np.ndarray:
    """A frame with a gradient, so a region of it measures differently from the whole."""
    rng = np.random.default_rng(11)
    return np.ascontiguousarray(rng.random((240, 320, 3), dtype=np.float32) * 0.6 + 0.2)


def _region() -> np.ndarray:
    """A region over the middle of the frame."""
    mask = np.zeros((240, 320), dtype=np.uint8)
    mask[40:140, 60:200] = 1
    return mask


def _anchor(metrics: dict) -> float:
    """The metered midtone the frame prints from."""
    return float(metrics.get("metered_anchor") or 0.0)


def test_the_region_changes_what_the_frame_measures() -> None:
    """The region is not decoration: it moves the anchor the frame prints from."""
    image = _image()
    mask = _region()
    settings = WorkspaceConfig()
    processor = ImageProcessor(use_gpu=False)
    try:
        _out, whole = processor.run_pipeline(
            image,
            settings,
            "region-whole",
            render_size_ref=320.0,
            prefer_gpu=False,
            readback_metrics=True,
            wants_uv_grid=False,
            cache_stages=False,
        )
        _out, region = processor.run_pipeline(
            image,
            settings,
            "region-masked",
            render_size_ref=320.0,
            prefer_gpu=False,
            readback_metrics=True,
            wants_uv_grid=False,
            cache_stages=False,
            ai_metering_mask=mask,
        )
    finally:
        processor.destroy_all()

    assert _anchor(whole) != _anchor(region), "the region must change what the meters read"


def test_a_measurement_is_not_handed_to_a_render_that_reads_another_region() -> None:
    """The cache key carries the region, so turning it on re-measures the frame.

    Without the region in the key, the base stage is served from the cache and the
    frame keeps the reading of the region it was measured with.
    """
    image = _image()
    mask = _region()
    settings = WorkspaceConfig()
    turned_on = replace(
        settings,
        process=replace(settings.process, ai_metering_region=True, **invalidate_local_bounds(settings.process)),
    )
    processor = ImageProcessor(use_gpu=False)
    try:
        _out, before = processor.run_pipeline(
            image,
            settings,
            "turn-on",
            render_size_ref=320.0,
            prefer_gpu=False,
            readback_metrics=True,
            wants_uv_grid=False,
            cache_stages=True,
        )
        _out, after = processor.run_pipeline(
            image,
            turned_on,
            "turn-on",
            render_size_ref=320.0,
            prefer_gpu=False,
            readback_metrics=True,
            wants_uv_grid=False,
            cache_stages=True,
            ai_metering_mask=mask,
        )
    finally:
        processor.destroy_all()

    assert _anchor(after) != _anchor(before), "turning the region on must re-measure the frame"


def test_the_frame_reads_the_same_way_when_it_is_measured_again() -> None:
    """The region measures the frame the same way every time it is measured.

    The bounds the region measured are written back to the frame's edit, so a later
    render must read the region again rather than the stored bounds.
    """
    image = _image()
    mask = _region()
    settings = WorkspaceConfig()
    turned_on = replace(
        settings,
        process=replace(settings.process, ai_metering_region=True, **invalidate_local_bounds(settings.process)),
    )
    processor = ImageProcessor(use_gpu=False)
    try:
        _out, first = processor.run_pipeline(
            image,
            turned_on,
            "again",
            render_size_ref=320.0,
            prefer_gpu=False,
            readback_metrics=True,
            wants_uv_grid=False,
            cache_stages=True,
            ai_metering_mask=mask,
        )
        bounds = first.get("log_bounds_base")
        assert bounds is not None
        stored = replace(
            turned_on,
            process=replace(turned_on.process, local_floors=bounds.floors, local_ceils=bounds.ceils),
        )
        _out, second = processor.run_pipeline(
            image,
            stored,
            "again",
            render_size_ref=320.0,
            prefer_gpu=False,
            readback_metrics=True,
            wants_uv_grid=False,
            cache_stages=True,
            ai_metering_mask=mask,
        )
    finally:
        processor.destroy_all()

    assert _anchor(second) == _anchor(first), "the same region must measure the same way"


def test_stored_bounds_do_not_survive_a_different_region() -> None:
    """A different region measures different pixels, so the stored bounds are dropped.

    The stored bounds belong to the region that measured them. A render that reads
    another region must measure again, or it prints the first region's reading.
    """
    image = _image()
    small = _region()
    big = np.ones((240, 320), dtype=np.uint8)
    settings = WorkspaceConfig()
    turned_on = replace(
        settings,
        process=replace(settings.process, ai_metering_region=True, **invalidate_local_bounds(settings.process)),
    )
    processor = ImageProcessor(use_gpu=False)
    try:
        _out, first = processor.run_pipeline(
            image,
            turned_on,
            "stored",
            render_size_ref=320.0,
            prefer_gpu=False,
            readback_metrics=True,
            wants_uv_grid=False,
            cache_stages=True,
            ai_metering_mask=small,
        )
        bounds = first.get("log_bounds_base")
        assert bounds is not None
        stored = replace(
            turned_on,
            process=replace(turned_on.process, local_floors=bounds.floors, local_ceils=bounds.ceils),
        )
        # The stored bounds still in place: the frame prints the small region's reading.
        _out, kept = processor.run_pipeline(
            image,
            stored,
            "stored",
            render_size_ref=320.0,
            prefer_gpu=False,
            readback_metrics=True,
            wants_uv_grid=False,
            cache_stages=True,
            ai_metering_mask=big,
        )
        # The stored bounds dropped: the frame measures the big region.
        dropped = replace(stored, process=replace(stored.process, **invalidate_local_bounds(stored.process)))
        _out, measured = processor.run_pipeline(
            image,
            dropped,
            "stored",
            render_size_ref=320.0,
            prefer_gpu=False,
            readback_metrics=True,
            wants_uv_grid=False,
            cache_stages=True,
            ai_metering_mask=big,
        )
    finally:
        processor.destroy_all()

    assert _anchor(measured) != _anchor(kept), "the stored bounds must not stand in for the new region"
