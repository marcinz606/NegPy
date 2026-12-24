"""The HDR, RGB Scan and stitch helpers against the NumPy code they replace."""

import numpy as np
import pytest

import negpy_core
from negpy.features.rgbscan import logic as rgbscan
from negpy.features.stitch import logic as stitch


def _img(seed, shape=(123, 211, 3), dtype=np.float32):
    return np.random.default_rng(seed).uniform(-0.1, 1.3, shape).astype(dtype)


def test_mean_channels_matches_numpy():
    img = _img(1)
    np.testing.assert_array_equal(negpy_core.mean_channels(img), img.mean(axis=2))


@pytest.mark.parametrize("dtype", [np.float32, np.uint16, np.uint8])
def test_pick_channels_matches_numpy(dtype):
    r, g, b = (np.random.default_rng(s).integers(0, 250, (31, 47, 3)).astype(dtype) for s in (2, 3, 4))
    want = np.empty_like(r)
    want[..., 0], want[..., 1], want[..., 2] = r[..., 0], g[..., 1], b[..., 2]
    np.testing.assert_array_equal(negpy_core.pick_channels(r, g, b), want)
    np.testing.assert_array_equal(rgbscan.assemble_rgb(r, g, b, align=False), want)


def test_extract_channel_matches_numpy():
    img = _img(5, (20, 30, 4))
    np.testing.assert_array_equal(negpy_core.extract_channel(img, 2), img[..., 2])


def test_proxy_stretch_matches_numpy():
    gray = _img(6, (600, 900))
    lo, hi = np.percentile(gray, (1.0, 99.0))
    t = np.clip((gray - lo) / max(hi - lo, 1e-9), 0.0, 1.0).astype(np.float32)
    sigma = 900 * negpy_core.PROXY_SIGMA_FRACTION
    d = t - negpy_core.gaussian_blur(t, (0, 0), sigma, 0.0, 4)
    var = negpy_core.gaussian_blur(d * d, (0, 0), sigma, 0.0, 4)
    z = d / np.sqrt(np.maximum(var, 0.0) + np.float32(negpy_core.PROXY_SPREAD_FLOOR) ** 2)
    want = (np.clip(z / 6.0 + 0.5, 0.0, 1.0) * 255.0).astype(np.uint8)
    np.testing.assert_array_equal(negpy_core.proxy_stretch(gray), want)


@pytest.mark.parametrize("shape", [(300, 411, 3), (257, 190, 1), (40, 60, 3)])
def test_multiply_resized_matches_resize_then_multiply(shape):
    img = _img(12, shape)
    gain = _img(13, (shape[0] // 7 + 1, shape[1] // 5 + 1, shape[2]))
    want = img * negpy_core.resize_linear(gain, (shape[1], shape[0])).reshape(shape)
    negpy_core.multiply_resized(img, gain)
    np.testing.assert_array_equal(img, want)


@pytest.mark.parametrize("take_max", [True, False])
def test_ir_blend_matches_numpy(take_max):
    rng = np.random.default_rng(7)
    acc = np.full((40, 50), -1.0, np.float32)
    want = acc.copy()
    for _ in range(3):
        warped = rng.uniform(0, 1, (40, 50)).astype(np.float32)
        sel = rng.uniform(0, 1, (40, 50)) > 0.5
        negpy_core.ir_blend_into(acc, warped, sel, take_max)
        want[sel] = np.maximum(want[sel], warped[sel]) if take_max else warped[sel]
    negpy_core.ir_finish(acc)
    want[want < 0.0] = 1.0
    np.testing.assert_array_equal(acc, want)


def test_mask_overlap_scale_and_clip_match_numpy():
    rng = np.random.default_rng(8)
    a, b = rng.uniform(0, 1, (2, 64, 80)) > 0.4
    assert negpy_core.mask_overlap(a, b) == int((a & b).sum())
    img = _img(9)
    want = img * np.array([0.9, 1.1, 1.3], dtype=np.float32)
    negpy_core.scale_channels(img, [0.9, 1.1, 1.3])
    np.testing.assert_array_equal(img, want)
    want = np.clip(img, 0.0, 1.0)
    negpy_core.clip_unit(img)
    np.testing.assert_array_equal(img, want)


def test_channel_means_match_numpy():
    rng = np.random.default_rng(10)
    mosaic = rng.uniform(0, 4000, (300, 401)).astype(np.float32)
    colors = np.tile(np.array([[0, 1], [3, 2]], np.uint8), (150, 201))[:, :401]

    def mean_of(*idx):
        mask = np.isin(colors, idx)
        return float(mosaic[mask].mean()) - 64.0 if mask.any() else 0.0

    assert rgbscan._channel_means(mosaic, colors, 64.0) == (mean_of(0), mean_of(1, 3), mean_of(2))


def test_build_proxy_keeps_its_contract():
    proxy, scale = stitch.build_proxy(_img(11, (2000, 3000, 3)))
    assert proxy.dtype == np.uint8 and max(proxy.shape) == stitch.PROXY_MAX_EDGE and scale < 1.0


@pytest.mark.parametrize("k1", [0.0, 0.023, -0.04])
def test_warp_affine_radial_is_the_remap_of_its_model(k1):
    """Output pixel x reads the source at c + d f, d = m^-1 x - c, f = 1 + k1 |d|^2 / half-diagonal^2."""
    h, w = 90, 130
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack([np.sin(xx / 7) * np.cos(yy / 9), xx / w, yy / h], -1).astype(np.float32)
    m = np.array([[0.998, 0.061, 7.1], [-0.061, 0.998, 4.2]])
    dw, dh = 150, 112
    inv = np.linalg.inv(np.vstack([m, [0, 0, 1]]))[:2]
    oy, ox = np.mgrid[0:dh, 0:dw].astype(np.float64)
    c = np.array([(w - 1) / 2, (h - 1) / 2])
    dx, dy = inv[0, 0] * ox + inv[0, 1] * oy + inv[0, 2] - c[0], inv[1, 0] * ox + inv[1, 1] * oy + inv[1, 2] - c[1]
    f = 1 + k1 * (dx * dx + dy * dy) * 4 / (w * w + h * h)
    want = negpy_core.remap(img, (c[0] + dx * f).astype(np.float32), (c[1] + dy * f).astype(np.float32), "cubic", "constant")
    got = negpy_core.warp_affine_radial(img, m, (dw, dh), k1)
    # The remap's float32 map can round a coordinate to the neighbouring 1/32 px, which at the
    # zero border moves a whole tap, so only samples clear of it are held to a bound.
    sx, sy = c[0] + dx * f, c[1] + dy * f
    inside = (sx > 2) & (sx < w - 3) & (sy > 2) & (sy < h - 3)
    assert inside.sum() > 5000
    assert np.mean(got == want) > 0.98
    assert np.abs(got - want)[inside].max() < 0.01
    if k1 == 0.0:
        plain = negpy_core.warp_affine(img, m, (dw, dh), interpolation="cubic", border="constant")
        assert np.mean(got == plain) > 0.98
        assert np.abs(got - plain)[inside].max() < 0.01
