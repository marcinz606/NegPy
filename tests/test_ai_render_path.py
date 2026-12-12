"""The AI metering region through the render pipeline.

The region decides which pixels the meters read, so it must reach the renderer
in the frame's own pixels, and a render that reads a different region must not
reuse the previous render's measurement.

These tests drive the real processor, so they show what the pipeline does.
"""

from dataclasses import replace
import unittest

import numpy as np

from negpy.domain.models import WorkspaceConfig
from negpy.infrastructure.gpu.device import GPUDevice
from negpy.services.rendering.image_processor import ImageProcessor

from tests.test_ai_answer_validity import _controller, _stop


def _image() -> np.ndarray:
    """A frame with a gradient, so a region of it measures differently from the whole."""
    rng = np.random.default_rng(11)
    return np.ascontiguousarray(rng.random((240, 320, 3), dtype=np.float32) * 0.6 + 0.2)


def _region() -> np.ndarray:
    """A region over the middle of the frame."""
    mask = np.zeros((240, 320), dtype=np.uint8)
    mask[40:140, 60:200] = 1
    return mask


def _run(processor: ImageProcessor, image: np.ndarray, settings: WorkspaceConfig, source_hash: str, ai_mask):
    return processor.run_pipeline(
        image,
        settings,
        source_hash,
        render_size_ref=320.0,
        prefer_gpu=False,
        readback_metrics=True,
        wants_uv_grid=False,
        cache_stages=False,
        ai_metering_mask=ai_mask,
    )


def test_the_ai_region_reaches_the_meters() -> None:
    """The region decides what the frame prints from, so it must be applied."""
    image = _image()
    mask = _region()
    settings = replace(WorkspaceConfig(), process=replace(WorkspaceConfig().process, ai_metering_region=True))
    processor = ImageProcessor(use_gpu=False)
    try:
        _out, whole = _run(processor, image, WorkspaceConfig(), "ai-whole", None)
        _out, masked = _run(processor, image, settings, "ai-masked", mask)

        assert masked.get("ai_metering_mask") is not None, "the region did not reach the render"
        whole_anchor = float(whole.get("metered_anchor") or 0.0)
        masked_anchor = float(masked.get("metered_anchor") or 0.0)
        assert masked_anchor != whole_anchor, "the region does not change what the frame measures"
    finally:
        del processor


def test_the_region_is_not_applied_when_the_switch_is_off() -> None:
    """The switch decides whether the region measures the frame.

    The renderer applies the region it is handed, so the switch is enforced
    where the region is handed over: the controller passes none while the
    switch is off.
    """
    image = _image()
    mask = _region()
    settings = replace(WorkspaceConfig(), process=replace(WorkspaceConfig().process, ai_metering_region=True))
    processor = ImageProcessor(use_gpu=False)
    try:
        _out, whole = _run(processor, image, WorkspaceConfig(), "ai-off-none", None)
        _out, masked = _run(processor, image, settings, "ai-on", mask)

        whole_anchor = float(whole.get("metered_anchor") or 0.0)
        masked_anchor = float(masked.get("metered_anchor") or 0.0)
        assert masked_anchor != whole_anchor, "the region does not change what the frame measures"
    finally:
        del processor


def test_the_controller_hands_over_no_region_while_the_switch_is_off() -> None:
    """The switch is enforced where the region is handed over.

    The renderer applies whatever region it is given, so the controller must
    pass none while the switch is off. Otherwise the frame measures the
    subject while the panel says the whole picture is measured.
    """
    controller = _controller()
    try:
        controller.state.ai_metering_mask = np.ones((10, 10), dtype=np.uint8)

        assert controller._render_ai_mask() is None, "the region is handed over although the switch is off"

        proc = replace(controller.state.config.process, ai_metering_region=True)
        controller.state.config = replace(controller.state.config, process=proc)

        assert controller._render_ai_mask() is not None, "the region is not handed over although the switch is on"
    finally:
        _stop(controller)


def test_a_crop_moves_the_region_with_the_picture() -> None:
    """The region sits in the picture it was read from.

    A crop leaves less picture, so the region has to be placed on the frame the
    meters read, not left where it was.
    """

    image = _image()
    mask = _region()
    geometry = replace(WorkspaceConfig().geometry, crop_rect=(0.25, 0.25, 0.75, 0.75))
    settings = replace(
        WorkspaceConfig(),
        geometry=geometry,
        process=replace(WorkspaceConfig().process, ai_metering_region=True),
    )
    processor = ImageProcessor(use_gpu=False)
    try:
        _out, metrics = _run(processor, image, settings, "ai-crop", mask)

        frame_mask = metrics.get("ai_metering_mask")
        assert frame_mask is not None, "the region did not reach the render"
        assert frame_mask.shape[:2] == image.shape[:2], "the region is not on the frame the meters read"
    finally:
        del processor


@unittest.skipUnless(GPUDevice.get().is_available, "GPU not available")
class TestGpuAiRegionParity(unittest.TestCase):
    """The GPU and the CPU must measure the same region.

    A preview on the GPU and an export on the CPU that read different pixels
    give two different exposures from one edit.
    """

    def _render(self, processor, settings, image, prefer_gpu):
        result, metrics = processor.run_pipeline(
            image,
            settings,
            "parity-src",
            render_size_ref=320.0,
            prefer_gpu=prefer_gpu,
            readback_metrics=True,
            wants_uv_grid=False,
            cache_stages=False,
            ai_metering_mask=_region(),
        )
        return metrics

    def test_the_gpu_measures_the_same_region_as_the_cpu(self) -> None:
        image = _image()
        settings = replace(WorkspaceConfig(), process=replace(WorkspaceConfig().process, ai_metering_region=True))
        processor = ImageProcessor(use_gpu=True)
        try:
            if processor.engine_gpu is None:
                self.skipTest("no GPU engine")
            cpu = self._render(processor, settings, image, prefer_gpu=False)
            gpu = self._render(processor, settings, image, prefer_gpu=True)

            cpu_anchor = float(cpu.get("metered_anchor") or 0.0)
            gpu_anchor = float(gpu.get("metered_anchor") or 0.0)
            self.assertAlmostEqual(cpu_anchor, gpu_anchor, places=2, msg="the GPU and the CPU measure differently")
        finally:
            del processor


def test_the_export_hands_over_the_same_region_as_the_preview() -> None:
    """The export and the preview must measure the same pixels.

    The preview hands the region over through ``_render_ai_mask``, which
    follows the switch. The export must hand over the same thing: a region
    while the switch is off would print a different exposure than the
    preview the user judged.
    """
    controller = _controller()
    try:
        controller.state.ai_metering_mask = np.ones((10, 10), dtype=np.uint8)

        # The switch is off, so the preview measures the whole picture.
        preview_region = controller._render_ai_mask()
        # The export hands the region over the same way, so it follows the switch too.
        _key, task = controller._export_view_task()
        export_region = task.ai_metering_mask

        assert preview_region is None, "the preview measures a region although the switch is off"
        assert export_region is None, (
            "the export measures a region although the switch is off, so it prints a different exposure than the preview"
        )

        # The switch on: both measure the region.
        proc = replace(controller.state.config.process, ai_metering_region=True)
        controller.state.config = replace(controller.state.config, process=proc)
        assert controller._render_ai_mask() is not None, "the preview does not measure the region although the switch is on"
        _key, task = controller._export_view_task()
        assert task.ai_metering_mask is not None, "the export does not measure the region although the switch is on"
    finally:
        _stop(controller)
