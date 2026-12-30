"""Per-source auto-exposure analysis cache for the GPU engine.

The GPU preview path recomputed bounds/anchor/textural every frame (the CPU engine
caches them per source). These tests pin the pure cache helpers (no GPU) plus a
GPU-guarded end-to-end check that a creative-slider drag reuses the analysis.
"""

import unittest
from dataclasses import replace

from negpy.domain.models import WorkspaceConfig
from negpy.services.rendering.gpu_engine import (
    _analysis_cache_key,
    _fill_analysis_overrides,
    _update_analysis_cache,
)


class TestAnalysisCacheKey(unittest.TestCase):
    def setUp(self):
        self.cfg = WorkspaceConfig()

    def test_creative_slider_keeps_key(self):
        """density/grade and lab/toning changes must not invalidate the analysis key."""
        k0 = _analysis_cache_key(self.cfg, "src")
        for cfg in (
            replace(self.cfg, exposure=replace(self.cfg.exposure, density=self.cfg.exposure.density + 0.5)),
            replace(self.cfg, exposure=replace(self.cfg.exposure, grade=self.cfg.exposure.grade + 1.0)),
            replace(self.cfg, lab=replace(self.cfg.lab, saturation=0.3)),
            replace(self.cfg, toning=replace(self.cfg.toning, sepia_strength=0.4)),
        ):
            self.assertEqual(k0, _analysis_cache_key(cfg, "src"))

    def test_geometry_warps_change_key(self):
        """Warps move which pixels land in the metered region, so a drag re-meters as the CPU engine does."""
        k0 = _analysis_cache_key(self.cfg, "src")
        for cfg in (
            replace(self.cfg, geometry=replace(self.cfg.geometry, fine_rotation=2.0)),
            replace(self.cfg, geometry=replace(self.cfg.geometry, converge_v=5.0)),
            replace(self.cfg, geometry=replace(self.cfg.geometry, converge_h=5.0)),
            replace(self.cfg, geometry=replace(self.cfg.geometry, distortion_k1=0.1)),
            replace(self.cfg, geometry=replace(self.cfg.geometry, crop_to_valid=not self.cfg.geometry.crop_to_valid)),
        ):
            self.assertNotEqual(k0, _analysis_cache_key(cfg, "src"))

    def test_downstream_process_fields_keep_key(self):
        """White/black point offsets, per-channel trims and hue trim are applied as
        uniform offsets after the meter, so their drags must reuse the analysis."""
        k0 = _analysis_cache_key(self.cfg, "src")
        for cfg in (
            replace(self.cfg, process=replace(self.cfg.process, white_point_offset=0.1)),
            replace(self.cfg, process=replace(self.cfg.process, black_point_offset=-0.05)),
            replace(self.cfg, process=replace(self.cfg.process, white_point_trim_red=0.02)),
            replace(self.cfg, process=replace(self.cfg.process, black_point_trim_blue=0.02)),
            replace(self.cfg, process=replace(self.cfg.process, hue_trim=5.0)),
            replace(self.cfg, process=replace(self.cfg.process, lock_bounds=True)),
        ):
            self.assertEqual(k0, _analysis_cache_key(cfg, "src"))

    def test_analysis_settings_change_key(self):
        """Anything feeding the meter must invalidate the key."""
        k0 = _analysis_cache_key(self.cfg, "src")
        variants = [
            replace(self.cfg, process=replace(self.cfg.process, analysis_buffer=self.cfg.process.analysis_buffer + 0.05)),
            replace(self.cfg, process=replace(self.cfg.process, luma_range_clip=0.05)),
            replace(self.cfg, process=replace(self.cfg.process, color_range_clip=0.05)),
            replace(self.cfg, process=replace(self.cfg.process, crosstalk_strength=0.5)),
            replace(self.cfg, process=replace(self.cfg.process, use_luma_average=True)),
            replace(self.cfg, process=replace(self.cfg.process, locked_floors=(0.1, 0.1, 0.1))),
            replace(self.cfg, process=replace(self.cfg.process, local_floors=(0.1, 0.1, 0.1))),
            replace(self.cfg, geometry=replace(self.cfg.geometry, rotation=1)),
            replace(self.cfg, geometry=replace(self.cfg.geometry, flip_horizontal=True)),
            replace(self.cfg, geometry=replace(self.cfg.geometry, flip_vertical=True)),
            replace(self.cfg, geometry=replace(self.cfg.geometry, crop_rect=(0.1, 0.1, 0.9, 0.9))),
            replace(self.cfg, geometry=replace(self.cfg.geometry, autocrop_offset=5)),
            replace(self.cfg, exposure=replace(self.cfg.exposure, cast_removal_strength=0.0)),
            replace(self.cfg, exposure=replace(self.cfg.exposure, auto_exposure=not self.cfg.exposure.auto_exposure)),
        ]
        for cfg in variants:
            self.assertNotEqual(k0, _analysis_cache_key(cfg, "src"))

    def test_source_identity_changes_key(self):
        self.assertNotEqual(_analysis_cache_key(self.cfg, "a"), _analysis_cache_key(self.cfg, "b"))


class TestFillAndUpdate(unittest.TestCase):
    KEY = ("src", "k")
    # Cache layout: (bounds, anchor, textural, neutral_axis, shadow_point, highlight_point, density).

    def test_empty_cache_is_a_miss(self):
        self.assertEqual(
            _fill_analysis_overrides(None, self.KEY, None, None, None, None, None, None, None),
            (None, None, None, None, None, None, None),
        )

    def test_matching_key_fills_none_overrides(self):
        cache = (self.KEY, "B", 0.5, 2.0, "N", 0.9, 0.1, "D")
        self.assertEqual(
            _fill_analysis_overrides(cache, self.KEY, None, None, None, None, None, None, None),
            ("B", 0.5, 2.0, "N", 0.9, 0.1, "D"),
        )

    def test_caller_overrides_win(self):
        cache = (self.KEY, "B", 0.5, 2.0, "N", 0.9, 0.1, "D")
        self.assertEqual(
            _fill_analysis_overrides(cache, self.KEY, "CALLER", 9.0, None, "N2", None, None, None),
            ("CALLER", 9.0, 2.0, "N2", 0.9, 0.1, "D"),
        )

    def test_key_mismatch_is_a_miss(self):
        cache = (("other", "k"), "B", 0.5, 2.0, "N", 0.9, 0.1, "D")
        self.assertEqual(
            _fill_analysis_overrides(cache, self.KEY, None, None, None, None, None, None, None),
            (None, None, None, None, None, None, None),
        )

    def test_update_stores_under_key(self):
        cache = _update_analysis_cache(None, self.KEY, "B", 0.5, 2.0, "N", 0.9, 0.1)
        self.assertEqual(cache, (self.KEY, "B", 0.5, 2.0, "N", 0.9, 0.1, None))

    def test_update_merges_none_keeps_old(self):
        cache = (self.KEY, "B", 0.5, 2.0, "N", 0.9, 0.1, "D")
        # New frame computed only the anchor; the rest (incl. neutral axis) stay cached.
        merged = _update_analysis_cache(cache, self.KEY, None, 0.7, None, None, None, None)
        self.assertEqual(merged, (self.KEY, "B", 0.7, 2.0, "N", 0.9, 0.1, "D"))

    def test_update_resets_on_key_change(self):
        cache = (self.KEY, "B", 0.5, 2.0, "N", 0.9, 0.1, "D")
        merged = _update_analysis_cache(cache, ("new", "k"), "B2", None, None, None, None, None)
        self.assertEqual(merged, (("new", "k"), "B2", None, None, None, None, None, None))


# --------------------------------------------------------------------------- #
# GPU end-to-end: a creative-slider drag must not re-meter the source.
# --------------------------------------------------------------------------- #


def _gpu_available() -> bool:
    from negpy.infrastructure.gpu.device import GPUDevice

    return GPUDevice.get().is_available


class TestAnalysisReuseOnGPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not _gpu_available():
            raise unittest.SkipTest("GPU not available")
        import numpy as np

        from negpy.services.rendering.gpu_engine import GPUEngine

        cls.GPUEngine = GPUEngine
        rng = np.random.default_rng(0)
        cls.img = rng.random((512, 768, 3), dtype=np.float32) * 0.6 + 0.05

    def _render(self, eng, cfg, **kw):
        return eng.process_to_texture(self.img, cfg, scale_factor=1.0, readback_metrics=True, **kw)

    def test_density_drag_meters_once(self):
        import negpy.services.rendering.gpu_engine as ge

        eng = self.GPUEngine()
        try:
            calls = {"n": 0}
            real = ge.analyze_log_exposure_bounds_from_log

            def spy(*a, **k):
                calls["n"] += 1
                return real(*a, **k)

            ge.analyze_log_exposure_bounds_from_log = spy
            try:
                cfg = WorkspaceConfig()
                self._render(eng, cfg, analysis_source_hash="frame")
                cfg2 = replace(cfg, exposure=replace(cfg.exposure, density=cfg.exposure.density + 0.4))
                self._render(eng, cfg2, analysis_source_hash="frame")
            finally:
                ge.analyze_log_exposure_bounds_from_log = real
            self.assertEqual(calls["n"], 1, "analysis must be cached across a creative-slider change")
        finally:
            eng.destroy_all()

    def test_a_new_target_prints_again_without_metering_again(self):
        from unittest.mock import patch

        import negpy.services.rendering.gpu_engine as ge
        from negpy.features.exposure.models import DEFAULT_TARGETS, apply_targets

        eng = self.GPUEngine()
        self.addCleanup(eng.destroy_all)
        self.addCleanup(apply_targets, dict(DEFAULT_TARGETS))

        def printed():
            return self._render(eng, WorkspaceConfig(), analysis_source_hash="frame")[0].readback()

        meters = ("analyze_log_exposure_bounds_from_log", "measure_midtone_from_log")
        with (
            patch.object(ge, meters[0], wraps=getattr(ge, meters[0])) as bounds,
            patch.object(ge, meters[1], wraps=getattr(ge, meters[1])) as mid,
        ):
            first = printed()
            for key, value in (("anchor_target_density", 1.1), ("anchor_meter_strength", 1.0), ("auto_grade_target", 1.2)):
                apply_targets(dict(DEFAULT_TARGETS, **{key: value}))
                self.assertFalse((printed() == first).all(), key)
            apply_targets(dict(DEFAULT_TARGETS))
            self.assertTrue((printed() == first).all())
        self.assertEqual((bounds.call_count, mid.call_count), (1, 1))

    def test_no_hash_disables_cache(self):
        import negpy.services.rendering.gpu_engine as ge

        eng = self.GPUEngine()
        try:
            calls = {"n": 0}
            real = ge.analyze_log_exposure_bounds_from_log

            def spy(*a, **k):
                calls["n"] += 1
                return real(*a, **k)

            ge.analyze_log_exposure_bounds_from_log = spy
            try:
                cfg = WorkspaceConfig()
                self._render(eng, cfg)  # no analysis_source_hash -> cache off
                self._render(eng, replace(cfg, exposure=replace(cfg.exposure, density=cfg.exposure.density + 0.4)))
            finally:
                ge.analyze_log_exposure_bounds_from_log = real
            self.assertEqual(calls["n"], 2, "without a source hash the cache must stay disabled")
        finally:
            eng.destroy_all()


if __name__ == "__main__":
    unittest.main()
