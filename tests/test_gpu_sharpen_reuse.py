"""A lab-only change reuses the sharpen blur; anything upstream recomputes it."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from negpy.domain.models import WorkspaceConfig
from negpy.features.lab.models import SharpenMethod
from negpy.infrastructure.gpu.device import GPUDevice

pytestmark = pytest.mark.skipif(not GPUDevice.get().is_available, reason="GPU not available")


def _cfg(method: SharpenMethod, saturation: float = 1.0, density: float = 0.0) -> WorkspaceConfig:
    cfg = WorkspaceConfig()
    return replace(
        cfg,
        lab=replace(cfg.lab, sharpen=0.8, sharpen_method=method, sharpen_radius=1.5, saturation=saturation),
        exposure=replace(cfg.exposure, density=cfg.exposure.density + density),
    )


def _render(engine, img, cfg):
    tex, _ = engine.process_to_texture(img, cfg, source_hash="s", readback_metrics=False)
    return engine._readback_downsampled(tex)


@pytest.mark.parametrize("method,blurs", [(SharpenMethod.RL, {"rl_blur_h", "chroma_blur_h"}), (SharpenMethod.USM, {"lab_blur_h"})])
def test_a_lab_only_change_skips_the_blur_and_matches_a_fresh_render(method, blurs):
    from negpy.services.rendering.gpu_engine import GPUEngine

    img = np.random.default_rng(1).uniform(0.1, 0.7, (120, 160, 3)).astype(np.float32)
    engine, fresh = GPUEngine(), GPUEngine()
    try:
        with patch.object(GPUEngine, "_dispatch_pass", autospec=True, side_effect=GPUEngine._dispatch_pass) as dispatch:
            _render(engine, img, _cfg(method))
            assert {c.args[2] for c in dispatch.call_args_list if c.args[2].endswith("_blur_h")} == blurs
            dispatch.reset_mock()
            reused = _render(engine, img, _cfg(method, saturation=1.3))
            assert not [c.args[2] for c in dispatch.call_args_list if "blur" in c.args[2]]
        np.testing.assert_array_equal(reused, _render(fresh, img, _cfg(method, saturation=1.3)))

        # Upstream moved, then a lab-only step: the blur follows the new input.
        _render(engine, img, _cfg(method, saturation=1.3, density=0.2))
        moved = _render(engine, img, _cfg(method, saturation=1.1, density=0.2))
        np.testing.assert_array_equal(moved, _render(fresh, img, _cfg(method, saturation=1.1, density=0.2)))
    finally:
        engine.destroy_all()
        fresh.destroy_all()


@pytest.mark.parametrize(
    "change,blur",
    [
        ({"sharpen_radius": 2.5}, "sharpen_blur"),
        ({"chroma_denoise": 4.0}, "chroma_blur"),
        ({"sharpen_radius": 2.5, "chroma_denoise": 4.0}, "lab_blur"),
    ],
)
def test_a_change_to_one_blur_reuses_the_other(change, blur):
    from negpy.services.rendering.gpu_engine import GPUEngine

    img = np.random.default_rng(2).uniform(0.1, 0.7, (120, 160, 3)).astype(np.float32)
    before = _cfg(SharpenMethod.USM)
    after = replace(before, lab=replace(before.lab, **change))
    engine, fresh = GPUEngine(), GPUEngine()
    try:
        unchanged = _render(engine, img, before)
        with patch.object(GPUEngine, "_dispatch_pass", autospec=True, side_effect=GPUEngine._dispatch_pass) as dispatch:
            reused = _render(engine, img, after)
        assert [c.args[2] for c in dispatch.call_args_list if "blur" in c.args[2]] == [f"{blur}_h", f"{blur}_v"]
        assert np.abs(reused - unchanged).max() > 1e-3
        # The tolerance is for drivers that round differently when a blur runs without the other.
        np.testing.assert_allclose(reused, _render(fresh, img, after), rtol=0, atol=1e-5)
    finally:
        engine.destroy_all()
        fresh.destroy_all()
