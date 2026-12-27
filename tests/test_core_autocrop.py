"""Hash pins of the batch autocrop profile reads and the occupancy window on fixed inputs."""

import numpy as np
import pytest

from core_pin import digest, linux_pin, wave
from negpy.features.geometry.batch_autocrop import CropEvidence, RollCropTemplate, _rect_from_edge_profile, _top_edge_slope
from negpy.features.geometry.logic import (
    _border_inside_occupancy,
    _detect_sprocket_band,
    _picture_occupancy_profiles,
    _place_window_by_occupancy,
    _settle_border_ramps,
)


def _tilted_box(tilt, seed, size=(400, 600)):
    h, w = size
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    top = 100 + tilt * (np.pi / 180) * (x - w / 2)
    lum = np.where(y >= top, 0.8, 0.1) + np.random.default_rng(seed).normal(0, 0.02, (h, w))
    return lum.astype(np.float32)


@pytest.mark.parametrize(
    "tilt, pin",
    [
        (-2.0, "6f6b1f71e2687aa404eae12bd9c885b8de724eb1d843fee446c13a7374718208"),
        (-0.7, "d5855848f5dfcac4cd91e34965c8017d46bd4ea2fe64e3d96acbbf021d6b0950"),
        (0.0, "97814420f219096dce9b7bccdb78ba1ed641971d9bea590bbde014a9b132e4b7"),
        (0.3, "2eed232be67b65aaad7bc6ba4340df423b1ae271366f61fb6a65dd6da01fd06b"),
        (1.6, "7308f002e5bdcc9b81fcd2d68d000b5009c90d5337513d5493f39b843f90ae36"),
    ],
)
@linux_pin
def test_top_edge_slope_pin(tilt, pin):
    got = []
    for seed in range(4):
        lum = _tilted_box(tilt, seed)
        for roi in ((100, 300, 50, 550), (8, 300, 0, 600), (100, 300, 300, 330)):
            got.append(_top_edge_slope(lum, roi))
    assert any(g is not None for g in got)
    assert digest(got) == pin


@linux_pin
def test_rect_from_edge_profile_pin():
    rng = np.random.default_rng(7)
    got = []
    for _ in range(3000):
        n = int(rng.integers(8, 400))
        profile = (rng.random(n) * rng.uniform(0.05, 0.6)).astype(np.float32)
        t = RollCropTemplate(
            width=float(rng.uniform(0.5, 0.95)), fallback_width=float(rng.uniform(0.5, 1.0)), height=0.8, center_x=float(rng.uniform(0.4, 0.6)),
            top=0.1, correction_angle=0.0, width_mad=float(rng.uniform(0, 0.02)), center_mad=float(rng.uniform(0, 0.02)), top_mad=0.0,
            angle_mad=0.0, confidence=0.7, sample_count=5,
        )  # fmt: skip
        for edge in (t.center_x - t.width / 2, t.center_x + t.width / 2):
            if rng.random() < 0.8:
                profile[int(np.clip(round((edge + rng.normal(0, 0.01)) * (n - 1)), 0, n - 1))] = rng.uniform(0.5, 2.0)
        if rng.random() < 0.05:
            profile[int(rng.integers(n))] = np.nan
        item = CropEvidence(
            "k", (100, 150), None, 0.0, 0.0, vertical_edge_contrast=float(rng.uniform(0, 0.3)), vertical_edge_profile=profile
        )
        got.append(_rect_from_edge_profile(item, t))
    assert sum(g is not None for g in got) > 100
    assert digest(got) == "731ad91f420d1c8e37fd0f7829d18414be15a306a6c8e610489795318aa52451"


@linux_pin
def test_place_window_by_occupancy_pin():
    rng = np.random.default_rng(3)
    got = []
    for _ in range(5000):
        n = int(rng.integers(5, 300))
        occ = (rng.random(n) > rng.random()).astype(np.float32) * rng.choice([1.0, 0.5], n).astype(np.float32)
        scale = float(rng.choice([1.0, 0.5, 0.37, 0.25]))
        end = int(rng.integers(2, int(n / scale) + 2))
        start = int(rng.integers(0, end))
        target = float(rng.uniform(1, end - start + 1)) if rng.random() < 0.5 else float(rng.integers(1, end - start + 1))
        got.append(_place_window_by_occupancy(start, end, target, occ, scale))
    assert digest(got) == "75f380746aba9a674a2c09abdd17af2f602c49165fda7acf891fd48e5f74ad22"


@linux_pin
def test_detect_sprocket_band_pin():
    got = []
    h, w = 240, 360
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for slope in (-0.02, 0.0, 0.025):
        lum = np.full((h, w), 0.22, dtype=np.float32)
        lum += 0.04 * wave(xx / 15.0) * wave(yy / 19.0)
        lum[:20, :] = 0.42
        lum[-20:, :] = 0.42
        pitch = w / 8.0
        hw = int(0.42 * pitch)
        for k in range(8):
            x0 = int(k * pitch + 0.25 * pitch)
            for x in range(x0, min(w, x0 + hw)):
                dy = int(round(slope * (x - w * 0.5)))
                lum[max(0, 5 + dy) : min(h, 13 + dy), x] = 1.25
                lum[max(0, h - 14 + dy) : min(h, h - 6 + dy), x] = 1.25
        got.append(_detect_sprocket_band(lum, (0, h, 0, w)))
    w_lum = np.clip(0.45 + 0.25 * wave(xx / 28.0) * wave(yy / 36.0), 0.0, 1.0).astype(np.float32)
    got.append(_detect_sprocket_band(w_lum, (0, h, 0, w)))
    assert sum(any(r[0]) for r in got) == 3
    assert digest(got) == "f598a5675431d925c0722f7598c073f04f5dd0d92b0358bd0a17a3a64c2f9e14"


@linux_pin
def test_picture_occupancy_profiles_pin():
    got = []
    h, w = 180, 270
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.array([0.58, 0.34, 0.18], dtype=np.float32)
    for mode_idx in range(3):
        rgb = np.broadcast_to(base, (h, w, 3)).copy()
        if mode_idx == 1:
            for x in range(4):
                rgb[:, x, :] = base * ((x + 0.25) / 4.25)
        elif mode_idx == 2:
            rgb[:] = 0.02
        rgb[18:162, 24:246, 0] = 0.16 + 0.05 * wave(xx[:144, :222] / 11.0)
        rgb[18:162, 24:246, 1] = 0.22 + 0.04 * wave(yy[:144, :222] / 13.0)
        rgb[18:162, 24:246, 2] = 0.28
        ro, co, brgb = _picture_occupancy_profiles(rgb, (0, h, 0, w))
        inside = _border_inside_occupancy(ro, co, (0, h, 0, w), (0.10, 0.10, 0.09, 0.09))
        got.append((ro, co, brgb, inside))
    assert digest(got) == "3b0a9a58828c0b443771beef0daa1fccd8f5420037073e118b0dafa38cd25c85"


@linux_pin
def test_settle_border_ramps_pin():
    got = []
    yy, xx = np.mgrid[0:200, 0:300].astype(np.float32)
    lum_n = np.full((200, 300), 0.95, dtype=np.float32)
    lum_n[16:184, 24:276] = 0.35 + 0.03 * wave(xx[:168, :252] / 11.0)
    lum_n[16:184, 274:276] = np.array([0.48, 0.65], dtype=np.float32)
    lum_n[16:34, 24:27] = np.array([0.78, 0.58, 0.44], dtype=np.float32)
    got.append(_settle_border_ramps(lum_n, (0, 200, 0, 300), (16 / 200, 16 / 200, 24 / 300, 24 / 300)))
    lum_p = np.full((200, 300), 0.02, dtype=np.float32)
    lum_p[16:184, 24:276] = 0.75
    lum_p[16:18, 24:276] = np.array([[0.25], [0.55]], dtype=np.float32)
    got.append(_settle_border_ramps(lum_p, (0, 200, 0, 300), (16 / 200, 16 / 200, 24 / 300, 24 / 300)))
    assert digest(got) == "99c07c14aaa07c8a963b323a7e9d0f04224dcc875d726b90bd35c6e60b05d1d9"
