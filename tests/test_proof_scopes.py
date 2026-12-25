"""Proof Scopes: the print-side scopes bin the soft-proofed print, and clipping reads the
paper's own black and white."""

import unittest

import numpy as np
import pytest

from negpy.features.exposure.analysis import (
    OUTPUT_HIST_BINS,
    PAPER_CLIP_TOLERANCE,
    clip_shares,
    output_clip_fractions,
    output_histogram,
    paper_limits,
    vectorscope_histogram,
    waveform,
)
from negpy.infrastructure.display.icc_lut import apply_lut_f32
from negpy.infrastructure.gpu.device import GPUDevice


def _paper_lut(n: int = 17) -> np.ndarray:
    """A paper that lifts black, dims and warms white: every node lands inside 0.08..0.92."""
    axis = np.linspace(0.0, 1.0, n, dtype=np.float32)
    r, g, b = np.meshgrid(axis, axis, axis, indexing="ij")
    grid = np.stack((r, g, b), axis=-1)
    tint = np.array([0.92, 0.9, 0.86], dtype=np.float32)
    return np.ascontiguousarray(0.08 + (tint - 0.08) * grid**1.1, dtype=np.float32)


def _crushing_paper_lut(n: int = 17) -> np.ndarray:
    """_paper_lut with its ends crushed: every node at or below 0.25 prints paper black, and
    every node at or above 0.75 paper white, so whole regions land exactly on the paper ends."""
    axis = np.clip((np.linspace(0.0, 1.0, n, dtype=np.float32) - 0.25) * 2.0, 0.0, 1.0)
    r, g, b = np.meshgrid(axis, axis, axis, indexing="ij")
    grid = np.stack((r, g, b), axis=-1)
    tint = np.array([0.92, 0.9, 0.86], dtype=np.float32)
    return np.ascontiguousarray(0.08 + (tint - 0.08) * grid**1.1, dtype=np.float32)


def test_paper_limits_are_the_lut_corners_moved_inward() -> None:
    black, white = paper_limits(_paper_lut())
    np.testing.assert_allclose(black, 0.08 + PAPER_CLIP_TOLERANCE, atol=1e-6)
    np.testing.assert_allclose(white, np.array([0.92, 0.9, 0.86]) - PAPER_CLIP_TOLERANCE, atol=1e-6)
    assert paper_limits(None) is None


def test_shadows_a_code_above_paper_black_still_clip() -> None:
    """Without Black Point Compensation crushed shadows print a code or two off the black node."""
    img = np.full((10, 10, 3), 0.5, dtype=np.float32)
    img[:5] = 0.08 + 1.5 / OUTPUT_HIST_BINS
    img[5:] = 0.92 - 1.5 / OUTPUT_HIST_BINS
    lo, hi = clip_shares(output_histogram(img), paper_limits(_paper_lut()))
    np.testing.assert_allclose(lo, 0.5)
    np.testing.assert_allclose(hi[0], 0.5)


def test_clipping_counts_the_bins_at_the_paper_ends() -> None:
    bins = np.zeros((4, OUTPUT_HIST_BINS))
    bins[:3, 20] = 10.0  # at paper black (0.08 * 256 = bin 20)
    bins[:3, 21] = 30.0  # one bin above it
    bins[:3, 200] = 60.0
    limits = (np.full(3, 0.08), np.full(3, 0.78))  # white in bin 199
    low, high = clip_shares(bins, limits)
    np.testing.assert_allclose(low, 0.1)
    np.testing.assert_allclose(high, 0.6)
    # Without limits only the plot's own end bins count.
    assert output_clip_fractions(bins) == (0.0, 0.0)


def test_a_proofed_print_never_clips_at_zero_but_clips_at_its_paper() -> None:
    img = np.zeros((40, 40, 3), dtype=np.float32)
    img[:20] = 1.0
    lut = _paper_lut()
    proofed = apply_lut_f32(img, lut)
    bins = output_histogram(proofed)
    assert output_clip_fractions(bins) == (0.0, 0.0)
    lo, hi = output_clip_fractions(bins, paper_limits(lut))
    assert lo == pytest.approx(0.5)
    assert hi == pytest.approx(0.5)


@unittest.skipUnless(GPUDevice.get().is_available, "GPU not available")
class TestScopeProofParity(unittest.TestCase):
    def test_the_gpu_proof_pass_bins_like_the_cpu(self):
        from negpy.domain.models import WorkspaceConfig
        from negpy.services.rendering.image_processor import ImageProcessor

        rng = np.random.default_rng(5)
        grad = np.linspace(0.02, 0.95, 300, dtype=np.float32)
        img = np.stack([grad, grad[::-1], np.full_like(grad, 0.4)], axis=-1)
        img = np.repeat(img[None], 200, axis=0)
        img = np.ascontiguousarray(img + rng.uniform(0, 0.02, img.shape).astype(np.float32))
        proc = ImageProcessor()
        cfg = WorkspaceConfig()
        lut = _paper_lut()

        cpu_out, _ = proc.run_pipeline(img, cfg, "proof|cpu", render_size_ref=300, prefer_gpu=False, readback_metrics=True)
        _plain, plain = proc.run_pipeline(img, cfg, "proof|gpu0", render_size_ref=300, prefer_gpu=True, readback_metrics=True)
        _gpu, gpu = proc.run_pipeline(img, cfg, "proof|gpu1", render_size_ref=300, prefer_gpu=True, readback_metrics=True, scope_lut=lut)
        if gpu.get("histogram_raw") is None:
            self.skipTest("render fell back to the CPU engine")

        def apart(cpu_bins, gpu_bins) -> float:
            a = np.asarray(cpu_bins, dtype=float)
            b = np.asarray(gpu_bins, dtype=float)
            return float(np.abs(a / a.sum() - b / b.sum()).sum())

        # The engines already bin a few pixels a bin apart; the proof pass may add little to that.
        cpu = np.asarray(cpu_out)[..., :3]
        proofed = apply_lut_f32(cpu, lut)
        for scope, key in ((output_histogram, "histogram_raw"), (waveform, "waveform"), (vectorscope_histogram, "vectorscope")):
            self.assertLess(apart(scope(proofed), gpu[key]), apart(scope(cpu), plain[key]) + 0.01, key)
        self.assertGreater(apart(output_histogram(cpu), gpu["histogram_raw"]), 0.5)
        # The gamut and density bins read the render, never the proof.
        np.testing.assert_array_equal(gpu["histogram_color"], plain["histogram_color"])
        np.testing.assert_array_equal(gpu["histogram_density"], plain["histogram_density"])

    def test_the_gpu_clips_at_the_paper_like_the_cpu(self):
        """A print crushed onto paper black and white clips the same share on both engines."""
        from negpy.domain.models import WorkspaceConfig
        from negpy.services.rendering.image_processor import ImageProcessor

        grad = np.linspace(0.02, 0.95, 300, dtype=np.float32)
        img = np.ascontiguousarray(np.repeat(np.repeat(grad[None, :, None], 3, axis=2), 200, axis=0))
        proc = ImageProcessor()
        cfg = WorkspaceConfig()
        lut = _crushing_paper_lut()
        limits = paper_limits(lut)

        cpu_out, _ = proc.run_pipeline(img, cfg, "clip|cpu", render_size_ref=300, prefer_gpu=False, readback_metrics=True)
        _gpu, gpu = proc.run_pipeline(img, cfg, "clip|gpu", render_size_ref=300, prefer_gpu=True, readback_metrics=True, scope_lut=lut)
        if gpu.get("histogram_raw") is None:
            self.skipTest("render fell back to the CPU engine")

        cpu_low, cpu_high = clip_shares(output_histogram(apply_lut_f32(np.asarray(cpu_out)[..., :3], lut)), limits)
        gpu_low, gpu_high = clip_shares(gpu["histogram_raw"], limits)
        self.assertGreater(cpu_low.min(), 0.05)
        self.assertGreater(cpu_high.min(), 0.05)
        np.testing.assert_allclose(gpu_low, cpu_low, atol=0.01)
        np.testing.assert_allclose(gpu_high, cpu_high, atol=0.01)

    def test_a_tiled_preview_bins_the_proof_too(self):
        from unittest.mock import patch

        from negpy.domain.models import WorkspaceConfig
        from negpy.kernel.system.config import APP_CONFIG
        from negpy.services.rendering.image_processor import ImageProcessor

        grad = np.linspace(0.02, 0.95, 300, dtype=np.float32)
        img = np.ascontiguousarray(np.repeat(np.repeat(grad[None, :, None], 3, axis=2), 200, axis=0))
        proc = ImageProcessor()
        lut = _crushing_paper_lut()

        def outside_the_paper(scope_lut) -> float:
            with patch.object(APP_CONFIG, "max_texture_size", 256):
                _out, metrics = proc.run_pipeline(
                    img, WorkspaceConfig(), "tiled", render_size_ref=300, prefer_gpu=True, readback_metrics=True, scope_lut=scope_lut
                )
            if metrics.get("histogram_raw") is None:
                self.skipTest("render fell back to the CPU engine")
            bins = np.asarray(metrics["histogram_raw"], dtype=float)[1]
            black, white = (int(v * OUTPUT_HIST_BINS) for v in (lut[..., 1].min(), lut[..., 1].max()))
            return (bins[: black - 1].sum() + bins[white + 2 :].sum()) / bins.sum()

        self.assertGreater(outside_the_paper(None), 0.05)
        self.assertEqual(outside_the_paper(lut), 0.0)


def test_the_scope_lut_lands_back_in_the_working_space() -> None:
    """Through an sRGB proof a working-space gray stays gray, and a saturated green the export
    cannot hold comes back clipped, both in working-space numbers."""
    from negpy.domain.models import ProofCondition
    from negpy.infrastructure.display.color_mgmt import get_scope_proof_lut
    from negpy.infrastructure.display.color_spaces import ColorSpaceRegistry, WORKING_COLOR_SPACE

    lut = get_scope_proof_lut(WORKING_COLOR_SPACE, ProofCondition(None, ColorSpaceRegistry.get_icc_path("sRGB")))
    assert lut is not None and lut.shape[-1] == 3
    gray = apply_lut_f32(np.full((1, 1, 3), 0.5, dtype=np.float32), lut)[0, 0]
    assert np.ptp(gray) < 0.01
    assert gray[1] == pytest.approx(0.5, abs=0.02)
    green = apply_lut_f32(np.array([[[0.0, 1.0, 0.0]]], dtype=np.float32), lut)[0, 0]
    assert green[0] > 0.1 or green[2] > 0.1
    assert get_scope_proof_lut(WORKING_COLOR_SPACE, None) is None


def test_the_clip_masks_read_the_paper_ends() -> None:
    from negpy.features.exposure.analysis import clip_masks

    img = np.full((4, 4, 3), 0.5, dtype=np.float32)
    img[0] = 0.08
    img[1] = 0.92
    assert not clip_masks(img)[0].any()
    low, high = clip_masks(img, limits=(np.full(3, 0.08), np.full(3, 0.92)))
    assert low[0].all() and not low[2:].any()
    assert high[1].all() and not high[2:].any()


def test_the_tone_card_clip_strip_reads_the_paper_ends(qapp) -> None:
    from negpy.desktop.view.widgets.charts import MiniHistogramWidget

    bins = np.zeros((4, OUTPUT_HIST_BINS))
    bins[3, 20] = 50.0  # paper black, well above bin 2
    bins[3, 128] = 50.0
    widget = MiniHistogramWidget()
    widget.update_data(bins)
    assert not widget._clip_low
    widget.update_data(bins, (np.full(3, 0.08), np.full(3, 0.92)))
    assert widget._clip_low and not widget._clip_high


def test_the_proof_scopes_key_waits_for_the_soft_proof() -> None:
    from unittest.mock import MagicMock

    from negpy.desktop.controller import AppController

    controller = MagicMock()
    controller.state.soft_proof_enabled = False
    controller.state.proof_scopes = False
    AppController.toggle_proof_scopes(controller)
    controller.set_proof_field.assert_not_called()
    controller.set_status.assert_called_once()
    controller.state.soft_proof_enabled = True
    AppController.toggle_proof_scopes(controller)
    controller.set_proof_field.assert_called_once_with("proof_scopes", True)


def test_a_gray_ramp_stays_flat_through_an_in_gamut_proof() -> None:
    """Every node of the scope table sits on a whole 8-bit code, so a proof that leaves grays alone
    leaves a smooth ramp's histogram without spikes. Below bin 12 the 8-bit sRGB step of the
    proof itself still bunches the darkest codes."""
    from negpy.domain.models import ProofCondition
    from negpy.infrastructure.display.color_mgmt import get_scope_proof_lut
    from negpy.infrastructure.display.color_spaces import ColorSpaceRegistry, WORKING_COLOR_SPACE

    lut = get_scope_proof_lut(WORKING_COLOR_SPACE, ProofCondition(None, ColorSpaceRegistry.get_icc_path("sRGB"), "relative", False))
    ramp = np.repeat(np.linspace(0.0, 1.0, 256 * 64, dtype=np.float32)[:, None], 3, axis=1)[None]
    bins = output_histogram(apply_lut_f32(np.ascontiguousarray(ramp), lut))
    inner = bins[1, 12:248]
    assert inner.max() / inner.mean() < 1.1
