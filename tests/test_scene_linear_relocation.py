"""Characterization guard: pin the default + exposure-only full-engine output so the
look doesn't drift. Goldens are the scene-linear pipeline encoded with the Adobe RGB
working TRC."""

from dataclasses import replace

import numpy as np
import pytest

from negpy.domain.models import WorkspaceConfig
from negpy.features.exposure.models import ExposureConfig
from negpy.features.geometry.models import GeometryConfig
from negpy.features.process.models import ProcessConfig
from negpy.services.rendering.engine import DarkroomEngine

_POINTS = [(0, 0), (8, 8), (20, 30), (32, 32), (50, 50), (60, 10)]

# Golden pixel values (Adobe-RGB-TRC-encoded engine output, scene-linear pipeline,
# default config — paper_dmin off, paper_black off, cast_removal_strength 0.5, sharpen 0.25,
# dye_separation 1.0).
_GOLDEN = {
    "default": [
        (0.051273, 0.984487, 0.979249),
        (0.051931, 0.982035, 0.983118),
        (0.306307, 0.296734, 0.294169),
        (0.207685, 0.213285, 0.211885),
        (0.051804, 0.050167, 0.979325),
        (0.978032, 0.982809, 0.051478),
    ],
    "expo_dark": [
        (0.399633, 0.991707, 0.991414),
        (0.402050, 0.991571, 0.991631),
        (0.794652, 0.787228, 0.785223),
        (0.712878, 0.718000, 0.716732),
        (0.401594, 0.395549, 0.991419),
        (0.991345, 0.991614, 0.400396),
    ],
    "expo_cmy": [
        (0.032490, 0.987142, 0.956243),
        (0.032891, 0.985530, 0.966694),
        (0.237873, 0.345985, 0.191964),
        (0.158334, 0.252686, 0.133413),
        (0.032811, 0.067468, 0.956446),
        (0.965882, 0.986040, 0.025007),
    ],
}


# The same frames as an edit from before the automatic tone was retuned prints them.
_GOLDEN_TONE_1 = {
    "default": [
        (0.041789, 0.967266, 0.952123),
        (0.042292, 0.960008, 0.963172),
        (0.242624, 0.235441, 0.233513),
        (0.166923, 0.171287, 0.170197),
        (0.042193, 0.040941, 0.952334),
        (0.948780, 0.962265, 0.041944),
    ],
    "expo_dark": [
        (0.301616, 0.991504, 0.990502),
        (0.303357, 0.991033, 0.991241),
        (0.636380, 0.626378, 0.623693),
        (0.534611, 0.540121, 0.538741),
        (0.303028, 0.298672, 0.990516),
        (0.990270, 0.991181, 0.302166),
    ],
    "expo_cmy": [
        (0.027556, 0.975550, 0.896051),
        (0.027860, 0.970461, 0.919921),
        (0.190579, 0.272017, 0.154909),
        (0.127848, 0.201632, 0.107702),
        (0.027796, 0.054356, 0.896497),
        (0.917986, 0.972048, 0.021868),
    ],
}


def _synthetic_image(seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((64, 64, 3), dtype=np.float32)
    for y in range(64):
        for x in range(64):
            img[y, x] = 0.1 + 0.8 * ((x + y) / 126.0)
    img[0:16, 0:16] = [0.9, 0.1, 0.1]
    img[0:16, 48:64] = [0.1, 0.9, 0.1]
    img[48:64, 0:16] = [0.1, 0.1, 0.9]
    img[48:64, 48:64] = [0.9, 0.9, 0.1]
    img += rng.normal(0, 0.005, img.shape).astype(np.float32)
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def _base_settings() -> WorkspaceConfig:
    geo = GeometryConfig(
        rotation=0,
        fine_rotation=0.0,
        flip_horizontal=False,
        flip_vertical=False,
        crop_rect=(0.0, 0.0, 1.0, 1.0),
        autocrop_offset=0,
    )
    return replace(
        WorkspaceConfig(),
        geometry=geo,
        process=replace(ProcessConfig(), white_point_offset=0.0, black_point_offset=0.0),
    )


@pytest.mark.parametrize("tone_version, golden", [(1, _GOLDEN_TONE_1), (2, _GOLDEN)])
def test_full_engine_output_preserved_after_relocation(tone_version, golden):
    base = _base_settings()
    configs = {
        "default": base,
        "expo_dark": replace(base, exposure=ExposureConfig(density=-1.0, grade=2.0)),
        "expo_cmy": replace(base, exposure=ExposureConfig(wb_cyan=0.3, wb_magenta=-0.2, wb_yellow=0.5)),
    }
    img = _synthetic_image()
    eng = DarkroomEngine()
    for name, cfg in configs.items():
        cfg = replace(cfg, exposure=replace(cfg.exposure, tone_version=tone_version))
        out = eng.process(img, cfg, f"relocation_{name}")
        got = np.array([out[y, x] for (y, x) in _POINTS], dtype=np.float32)
        want = np.array(golden[name], dtype=np.float32)
        np.testing.assert_allclose(got, want, atol=1e-3, err_msg=f"config={name}")
