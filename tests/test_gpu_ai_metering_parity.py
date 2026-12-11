"""The AI metering region on the hardware and on the CPU: both engines read the region
the same way, so the print does not change with the hardware.
"""

import numpy as np

from negpy.domain.models import WorkspaceConfig
from negpy.services.rendering.gpu_engine import GPUDevice
from negpy.services.rendering.image_processor import ImageProcessor


def test_the_hardware_and_the_cpu_read_the_same_region() -> None:
    """The bounds come from the region's cells, and both engines pick the same ones."""
    if not GPUDevice.get().is_available:
        return

    rng = np.random.default_rng(11)
    image = np.ascontiguousarray(rng.random((240, 320, 3), dtype=np.float32) * 0.6 + 0.2)
    mask = np.zeros((240, 320), dtype=np.uint8)
    mask[40:140, 60:200] = 1

    settings = WorkspaceConfig()
    cpu = ImageProcessor(use_gpu=False)
    gpu = ImageProcessor(use_gpu=True)
    try:
        _cpu_out, cpu_metrics = cpu.run_pipeline(
            image,
            settings,
            "ai-metering-cpu",
            render_size_ref=320.0,
            prefer_gpu=False,
            readback_metrics=True,
            wants_uv_grid=False,
            cache_stages=False,
            ai_metering_mask=mask,
        )
        _gpu_out, gpu_metrics = gpu.run_pipeline(
            image,
            settings,
            "ai-metering-gpu",
            render_size_ref=320.0,
            prefer_gpu=True,
            readback_metrics=True,
            wants_uv_grid=False,
            cache_stages=False,
            ai_metering_mask=mask,
        )
    finally:
        cpu.destroy_all()
        gpu.destroy_all()

    cpu_bounds = cpu_metrics.get("final_bounds")
    gpu_bounds = gpu_metrics.get("final_bounds")
    assert cpu_bounds is not None and gpu_bounds is not None
    np.testing.assert_allclose(cpu_bounds.floors, gpu_bounds.floors, atol=2e-3, err_msg="the region reads differently on the hardware")
    np.testing.assert_allclose(cpu_bounds.ceils, gpu_bounds.ceils, atol=2e-3, err_msg="the region reads differently on the hardware")


def test_the_region_changes_what_the_hardware_reads() -> None:
    """The region is not decoration: it moves the bounds the hardware measures."""
    if not GPUDevice.get().is_available:
        return

    rng = np.random.default_rng(11)
    image = np.ascontiguousarray(rng.random((240, 320, 3), dtype=np.float32) * 0.6 + 0.2)
    mask = np.zeros((240, 320), dtype=np.uint8)
    mask[40:140, 60:200] = 1

    settings = WorkspaceConfig()
    gpu = ImageProcessor(use_gpu=True)
    try:
        _out, whole_metrics = gpu.run_pipeline(
            image,
            settings,
            "ai-metering-whole",
            render_size_ref=320.0,
            prefer_gpu=True,
            readback_metrics=True,
            wants_uv_grid=False,
            cache_stages=False,
        )
        _out, region_metrics = gpu.run_pipeline(
            image,
            settings,
            "ai-metering-region",
            render_size_ref=320.0,
            prefer_gpu=True,
            readback_metrics=True,
            wants_uv_grid=False,
            cache_stages=False,
            ai_metering_mask=mask,
        )
    finally:
        gpu.destroy_all()

    whole = whole_metrics.get("final_bounds")
    region = region_metrics.get("final_bounds")
    assert whole is not None and region is not None
    assert not np.allclose(whole.floors, region.floors), "the region must change the bounds"
