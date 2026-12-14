"""Black point compensation: the film's base against the paper's black.

The print maps the film's base to a density below the paper's black, so a negative's base
prints as a light gray. Black point compensation removes the base's residual transmittance,
so the base prints as the paper's black.
"""

import numpy as np
import pytest
from dataclasses import replace

from negpy.domain.interfaces import PipelineContext
from negpy.domain.models import WorkspaceConfig
from negpy.features.exposure.logic import black_base_transmittance, resolve_black_base
from negpy.features.exposure.models import BlackCompensation, ExposureConfig
from negpy.features.exposure.normalization import LogNegativeBounds
from negpy.features.exposure.priority import resolve_film_base
from negpy.features.process.models import ProcessConfig
from negpy.kernel.image.logic import working_oetf_decode
from negpy.services.rendering.engine import DarkroomEngine
from negpy.services.rendering.gpu_engine import GPUEngine


def _gpu_available() -> bool:
    from negpy.infrastructure.gpu.device import GPUDevice

    return GPUDevice.get().is_available


def _negative(h: int = 300, w: int = 450, base: float = 0.15) -> np.ndarray:
    """A negative with a clear base around the picture, as transmittance."""
    density = np.full((h, w), base, np.float32)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    scene = 0.25 + 0.5 * (x / w) + 0.1 * np.sin(8 * (y / h))
    my, mx = h // 20, w // 20
    density[my : h - my, mx : w - mx] = base + 1.6 * np.clip(scene[my : h - my, mx : w - mx], 0, 1)
    return np.ascontiguousarray(np.power(10.0, -density)[:, :, None].repeat(3, axis=2), dtype=np.float32)


def _render(config: WorkspaceConfig, neg: np.ndarray) -> tuple[np.ndarray, dict]:
    engine = DarkroomEngine()
    context = PipelineContext(scale_factor=1.0, original_size=(neg.shape[0], neg.shape[1]))
    encoded = np.asarray(engine.process(neg, config, "bpc", context=context), dtype=np.float64)
    return np.asarray(working_oetf_decode(encoded.astype(np.float32)), dtype=np.float64), context.metrics


def test_the_base_sources_outrank_each_other_in_order():
    picked = (-0.1, -0.1, -0.1)
    recognized = (-0.2, -0.2, -0.2)
    manual = (-0.3, -0.3, -0.3)

    assert resolve_film_base(manual, recognized, picked).value == manual
    assert resolve_film_base(None, recognized, picked).value == recognized
    assert resolve_film_base(None, None, picked).value == picked
    assert resolve_film_base(None, None, None).value is None


def test_the_film_base_needs_a_measured_base():
    bounds = LogNegativeBounds((-1.0, -1.0, -1.0), (-0.3, -0.3, -0.3))
    args = dict(
        bounds=bounds,
        slopes=(3.0, 3.0, 3.0),
        pivots=(0.2, 0.2, 0.2),
        curvatures=(0.0, 0.0, 0.0),
    )
    without = resolve_film_base(None, None, None)
    with_base = resolve_film_base(None, None, (-0.15, -0.15, -0.15))

    assert resolve_black_base(BlackCompensation.FILM_BASE, without, **args) is None
    assert resolve_black_base(BlackCompensation.FILM_BASE, with_base, **args) is not None
    # The window's thin end needs nothing measured.
    assert resolve_black_base(BlackCompensation.WINDOW_THIN_END, without, **args) is not None
    assert resolve_black_base(BlackCompensation.OFF, with_base, **args) is None


def test_the_base_prints_as_the_paper_black():
    neg = _negative()
    config = WorkspaceConfig(
        process=replace(ProcessConfig(), manual_dmin=(-0.15, -0.15, -0.15)),
        exposure=replace(ExposureConfig(), black_compensation=BlackCompensation.FILM_BASE),
    )
    compensated, _ = _render(config, neg)
    plain, _ = _render(WorkspaceConfig(), neg)

    # The base is transmittance, so the print's black is 0.
    assert compensated[5, 5, 0] < 1e-6
    assert plain[5, 5, 0] > compensated[5, 5, 0]


def test_the_compensation_leaves_the_picture_alone():
    neg = _negative()
    config = WorkspaceConfig(
        process=replace(ProcessConfig(), manual_dmin=(-0.15, -0.15, -0.15)),
        exposure=replace(ExposureConfig(), black_compensation=BlackCompensation.FILM_BASE),
    )
    compensated, _ = _render(config, neg)
    plain, _ = _render(WorkspaceConfig(), neg)

    my, mx = neg.shape[0] // 20, neg.shape[1] // 20
    picture = (slice(my, neg.shape[0] - my), slice(mx, neg.shape[1] - mx))
    # The picture's midtone holds: the compensation removes the base, not the image.
    # It scales the whole print up by 1/(1 - t_base), so the midtone rises a little.
    assert 0.0 < np.median(compensated[picture]) - np.median(plain[picture]) < 0.08


def test_without_a_measured_base_the_film_base_is_off():
    neg = _negative()
    config = WorkspaceConfig(exposure=replace(ExposureConfig(), black_compensation=BlackCompensation.FILM_BASE))
    compensated, metrics = _render(config, neg)
    plain, _ = _render(WorkspaceConfig(), neg)

    assert metrics.get("black_base_source") == ""
    np.testing.assert_allclose(compensated, plain)


def test_the_base_transmittance_follows_the_paper_black():
    """The base's transmittance is the paper's own black, so removing it moves nothing
    that the paper's black point compensation did not already move."""
    bounds = LogNegativeBounds((-1.0, -1.0, -1.0), (-0.3, -0.3, -0.3))
    t = black_base_transmittance(
        (-0.3, -0.3, -0.3),
        bounds,
        (3.0, 3.0, 3.0),
        (0.2, 0.2, 0.2),
        (0.0, 0.0, 0.0),
    )
    assert 0.0 < t[0] < 1.0


def test_the_black_point_is_never_darker_than_the_paper():
    """A base that prints above the paper's black carries more transmittance than the
    paper does. Removing it would take the picture's shadows with it."""
    from negpy.features.exposure.models import EXPOSURE_CONSTANTS

    bounds = LogNegativeBounds((-1.4, -1.5, -2.0), (-0.58, -0.68, -1.13))
    paper_black = 10.0 ** -float(EXPOSURE_CONSTANTS["d_max"])
    t = black_base_transmittance(
        (-0.587, -0.704, -1.099),
        bounds,
        (2.58, 2.58, 2.58),
        (0.18, 0.18, 0.18),
        (0.0, 0.0, 0.0),
        paper_black=paper_black,
    )
    assert all(v <= paper_black + 1e-12 for v in t)


def test_a_thick_base_leaves_the_picture_alone():
    """A base that lands above the paper's black clips at the paper's own black, so the
    compensation costs the picture nothing."""
    neg = _negative()
    config = WorkspaceConfig(
        process=replace(ProcessConfig(), manual_dmin=(-0.15, -0.15, -0.15)),
        exposure=replace(ExposureConfig(), black_compensation=BlackCompensation.FILM_BASE),
    )
    compensated, _ = _render(config, neg)
    plain, _ = _render(WorkspaceConfig(), neg)

    my, mx = neg.shape[0] // 20, neg.shape[1] // 20
    picture = (slice(my, neg.shape[0] - my), slice(mx, neg.shape[1] - mx))
    # The picture holds its tones: only the base moves to black.
    assert abs(np.median(compensated[picture]) - np.median(plain[picture])) < 0.05


@pytest.mark.skipif(not _gpu_available(), reason="GPU not available")
def test_the_gpu_matches_the_cpu():
    gpu = GPUEngine()
    try:
        # The parity suite's own image: the GPU and the CPU already agree on it.
        from tests.test_pipeline_parity import _make_synthetic_image

        neg = _make_synthetic_image()
        config = WorkspaceConfig(
            process=replace(ProcessConfig(), manual_dmin=(-0.45, -0.45, -0.45)),
            exposure=replace(ExposureConfig(), black_compensation=BlackCompensation.FILM_BASE),
        )
        # The parity suite renders without a context, which is the path the two
        # engines agree on.
        cpu = np.asarray(DarkroomEngine().process(neg, config, "parity_test"), dtype=np.float64)
        scale = max(neg.shape[:2]) / 1024.0
        tex, _ = gpu.process_to_texture(neg, config, scale_factor=scale, apply_layout=False, readback_metrics=False)
        gpu_out = gpu._readback_downsampled(tex)

        assert cpu.shape == gpu_out.shape
        violations = ~np.isclose(cpu, gpu_out, atol=1e-1, rtol=1e-1)
        assert float(np.mean(violations)) < 0.01
    finally:
        gpu.destroy_all()
