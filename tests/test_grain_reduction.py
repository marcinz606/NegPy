"""Grain Reduction: the kernel on synthetic film, and where the pipeline applies it."""

from dataclasses import replace
from unittest.mock import patch

import negpy_core
import numpy as np
import pytest

import negpy.services.rendering.image_processor as ip_mod
from negpy.domain.models import WorkspaceConfig
from negpy.features.exposure.models import RenderIntent
from negpy.features.lab.grain import apply_grain_reduction, grain_token, holds_grain
from negpy.services.rendering.image_processor import ImageProcessor

_GRAIN = 0.03


def _film(shared: float, shape=(384, 512)) -> tuple[np.ndarray, np.ndarray]:
    """(clean, grainy) linear film: a density ramp with one hard edge. *shared* is the part of the
    grain all channels have in common, as a camera scan has."""
    h, w = shape
    rng = np.random.default_rng(5)
    density = np.repeat(np.linspace(0.3, 1.2, w)[None], h, 0)
    density[h // 2 :] += 0.5
    density = np.stack([density, density + 0.2, density + 0.4], axis=-1)
    grain = np.sqrt(shared) * rng.standard_normal((h, w, 1)) + np.sqrt(1 - shared) * rng.standard_normal((h, w, 3))
    return (10.0**-density).astype(np.float32), (10.0 ** -(density + _GRAIN * grain)).astype(np.float32)


def _error(img: np.ndarray, clean: np.ndarray) -> np.ndarray:
    return np.log10(clean) - np.log10(img)


@pytest.mark.parametrize("shared", [0.0, 0.95])
def test_it_takes_the_grain_and_keeps_the_edge(shared):
    clean, film = _film(shared)
    out = apply_grain_reduction(film, 1.0)
    error = _error(out, clean)
    assert error[20:150].std() < 0.5 * _GRAIN
    assert np.sqrt((error[190:194] ** 2).mean()) < 1.1 * _GRAIN
    assert abs(error.mean()) < 0.002


def test_the_amount_is_graded():
    clean, film = _film(0.0)
    left = [_error(apply_grain_reduction(film, a), clean)[20:150].std() for a in (0.0, 0.25, 0.5, 1.0)]
    assert left == sorted(left, reverse=True) and left[3] < 0.6 * left[1]


def test_mono_film_stays_gray():
    _, film = _film(0.0)
    gray = np.repeat(film[..., :1], 3, axis=-1)
    out = apply_grain_reduction(gray, 1.0)
    np.testing.assert_allclose(out[..., 0], out[..., 1], rtol=1e-5)
    np.testing.assert_allclose(out[..., 0], out[..., 2], rtol=1e-5)


def test_an_empty_border_stays_empty():
    """A holder margin or the empty corner of a stitch reads zero, under the density floor."""
    _, film = _film(0.0)
    film[:, :40] = 0.0
    out = apply_grain_reduction(film, 1.0)
    assert not out[:, :40].any() and np.isfinite(out).all()


@pytest.mark.parametrize("img", [np.zeros((64, 64, 3), np.float32), np.full((8, 200, 3), 0.2, np.float32)])
def test_nothing_to_measure_returns_the_image(img):
    assert apply_grain_reduction(img, 1.0) is img
    assert apply_grain_reduction(_film(0.0)[1], 0.0) is not None


def test_the_kernel_rejects_a_plane():
    with pytest.raises(ValueError):
        negpy_core.reduce_grain(np.zeros((64, 64), np.float32), 1.0)


def test_a_reduced_preview_holds_no_grain():
    assert holds_grain((4000, 6000, 3), (4000, 6000))
    assert holds_grain((6000, 4000, 3), (4000, 6000))
    assert not holds_grain((1067, 1600, 3), (4000, 6000))
    assert grain_token(0.0) == "" and grain_token(0.5) != grain_token(0.6)


def _config(amount: float) -> WorkspaceConfig:
    config = WorkspaceConfig()
    return replace(config, lab=replace(config.lab, grain_reduction=amount))


def _count(proc: ImageProcessor, img, config, **kwargs) -> int:
    with patch.object(ip_mod, "apply_grain_reduction", side_effect=apply_grain_reduction) as bake:
        proc.run_pipeline(img, config, "grain", 512.0, prefer_gpu=False, readback_metrics=False, **kwargs)
    return bake.call_count


def test_only_a_full_size_render_applies_it_and_a_second_one_reuses_it():
    _, film = _film(0.0, (128, 160))
    proc = ImageProcessor(use_gpu=False)
    assert _count(proc, film, _config(0.5)) == 0
    assert _count(proc, film, _config(0.0), full_size=True) == 0
    assert _count(proc, film, _config(0.5), full_size=True) == 1
    assert _count(proc, film, _config(0.5), full_size=True) == 0
    assert _count(proc, film, _config(0.7), full_size=True) == 1
    assert _count(proc, film, _config(0.7), full_size=True, source_baked=True) == 0


def test_a_proof_prints_from_the_photo_without_its_grain():
    """It takes the canvas's own bake and leaves it there for the frame that comes back."""
    _, film = _film(0.0, (128, 160))
    proc, prints = ImageProcessor(use_gpu=False), {}
    _count(proc, film, _config(1.0), full_size=True)
    with patch.object(ip_mod, "apply_grain_reduction", side_effect=apply_grain_reduction) as bake:
        for full_size in (True, False):
            prints[full_size] = proc.proof_source(film, _config(1.0), "grain", 80.0, full_size=full_size)
            if full_size:
                assert _count(proc, film, _config(1.0), full_size=True) == bake.call_count == 0
    clean = negpy_core.resize_area(apply_grain_reduction(film, 1.0), (80, 64))
    np.testing.assert_array_equal(prints[True].pixels, clean)
    assert not np.array_equal(prints[False].pixels, clean) and prints[True].name != prints[False].name


def test_a_flat_master_keeps_its_grain():
    _, film = _film(0.0, (128, 160))
    config = _config(0.5)
    config = replace(config, exposure=replace(config.exposure, render_intent=RenderIntent.FLAT))
    assert _count(ImageProcessor(use_gpu=False), film, config, full_size=True) == 0


def test_a_new_amount_changes_a_cached_render():
    _, film = _film(0.0, (128, 160))
    proc = ImageProcessor(use_gpu=False)
    render = lambda a: np.asarray(proc.run_pipeline(film, _config(a), "grain", 512.0, prefer_gpu=False, full_size=True)[0]).copy()  # noqa: E731
    off, on = render(0.0), render(1.0)
    assert np.abs(off - on).max() > 0.01
    np.testing.assert_array_equal(render(0.0), off)


def test_an_export_bakes_it_once(tmp_path):
    import tifffile

    _, film = _film(0.0, (128, 160))
    path = tmp_path / "scan.tif"
    tifffile.imwrite(path, (film * 65535).astype(np.uint16), photometric="rgb")
    proc = ImageProcessor(use_gpu=False)
    off, _, plain = proc._prepare_export_source(str(path), _config(0.0), "h")
    on, _, token = proc._prepare_export_source(str(path), _config(1.0), "h")
    assert token == plain + grain_token(1.0)
    np.testing.assert_array_equal(on, apply_grain_reduction(off, 1.0))
