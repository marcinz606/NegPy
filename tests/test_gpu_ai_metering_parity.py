"""The AI metering region on the hardware and on the CPU: both engines read the region
the same way, so the print does not change with the hardware.
"""

from dataclasses import replace

import numpy as np
import pytest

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


def test_the_hardware_and_the_cpu_read_the_same_region_under_a_turn() -> None:
    """A turned frame moves the region with it.

    The region arrives in the turned frame's pixels, so the hardware must not turn it
    a second time. It would then read a region that is not where the subject is.
    """
    if not GPUDevice.get().is_available:
        return

    rng = np.random.default_rng(11)
    image = np.ascontiguousarray(rng.random((240, 320, 3), dtype=np.float32) * 0.6 + 0.2)
    mask = np.zeros((240, 320), dtype=np.uint8)
    mask[40:140, 60:200] = 1

    for turn in (1, 2, 3):
        settings = replace(WorkspaceConfig(), geometry=replace(WorkspaceConfig().geometry, rotation=turn))
        measured = {}
        for name, use_gpu in (("cpu", False), ("gpu", True)):
            processor = ImageProcessor(use_gpu=use_gpu)
            try:
                _out, metrics = processor.run_pipeline(
                    image,
                    settings,
                    f"ai-metering-turn-{turn}-{name}",
                    render_size_ref=320.0,
                    prefer_gpu=use_gpu,
                    readback_metrics=True,
                    wants_uv_grid=False,
                    cache_stages=False,
                    ai_metering_mask=mask,
                )
            finally:
                processor.destroy_all()
            bounds = metrics.get("final_bounds")
            assert bounds is not None, "the frame is measured"
            measured[name] = np.asarray(bounds.floors, dtype=np.float64)

        np.testing.assert_allclose(
            measured["cpu"],
            measured["gpu"],
            atol=2e-3,
            err_msg=f"the region reads differently on the hardware under a {turn * 90} degree turn",
        )


def test_the_hardware_and_the_cpu_weigh_the_faces_the_same_way() -> None:
    """The faces pull the reading by the same weight on both engines."""
    if not GPUDevice.get().is_available:
        return

    rng = np.random.default_rng(11)
    image = np.ascontiguousarray(rng.random((240, 320, 3), dtype=np.float32) * 0.6 + 0.2)
    # The faces sit on a darker patch, so their reading differs from the region's.
    image[100:120, 140:170, :] *= 0.55
    faces = np.zeros((240, 320), dtype=np.uint8)
    faces[100:120, 140:170] = 1

    settings = replace(
        WorkspaceConfig(),
        process=replace(WorkspaceConfig().process, ai_face_priority=True, ai_face_weight=60.0),
    )

    measured = {}
    for name, use_gpu in (("cpu", False), ("gpu", True)):
        processor = ImageProcessor(use_gpu=use_gpu)
        try:
            _out, metrics = processor.run_pipeline(
                image,
                settings,
                f"face-priority-{name}",
                render_size_ref=320.0,
                prefer_gpu=use_gpu,
                readback_metrics=True,
                wants_uv_grid=False,
                cache_stages=False,
                ai_face_mask=faces,
            )
        finally:
            processor.destroy_all()
        measured[name] = {key: float(metrics[key]) for key in ("metered_anchor", "textural_range", "shadow_point", "highlight_point")}

    for key, cpu_value in measured["cpu"].items():
        assert measured["gpu"][key] == pytest.approx(cpu_value, abs=2e-3), f"{key} reads differently on the hardware"
