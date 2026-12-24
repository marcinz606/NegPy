"""Local filtration: a mask's own C/M/Y, which prints its area as the frame's Filtration would."""

from dataclasses import replace

import numpy as np

from negpy.domain.models import WorkspaceConfig
from negpy.features.local.logic import compute_local_maps, has_filter_planes
from negpy.features.local.models import LocalAdjustmentsConfig, LocalMask, MaskKey
from negpy.features.process.models import ProcessMode
from negpy.services.rendering.engine import DarkroomEngine

FULL = ((-1.0, -1.0), (2.0, -1.0), (2.0, 2.0), (-1.0, 2.0))
LEFT = ((0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0))
DYES = {"cyan": -0.3, "magenta": 0.2, "yellow": 0.7}


def _render(cfg: WorkspaceConfig) -> np.ndarray:
    ramp = np.linspace(0.05, 0.9, 64, dtype=np.float32)
    img = np.repeat(ramp[None, :], 64, axis=0)
    img = np.ascontiguousarray(np.stack([img, img * 0.95, img * 0.9], axis=-1))
    return np.asarray(DarkroomEngine().process(img, cfg, source_hash="local-filter"))


def _with(cfg: WorkspaceConfig, *masks: LocalMask) -> WorkspaceConfig:
    return replace(cfg, local=LocalAdjustmentsConfig(masks=masks))


def _bw(cfg: WorkspaceConfig) -> WorkspaceConfig:
    return replace(cfg, process=replace(cfg.process, process_mode=ProcessMode.BW))


def test_a_full_frame_filter_is_the_frames_filtration():
    base = WorkspaceConfig()
    frame = replace(base, exposure=replace(base.exposure, **{f"wb_{dye}": v for dye, v in DYES.items()}))
    masked = _render(_with(base, LocalMask(vertices=FULL, feather=0.0, **DYES)))
    assert float(np.max(np.abs(masked - _render(base)))) > 0.01
    np.testing.assert_allclose(masked, _render(frame), atol=1e-5)


def test_a_filter_stops_at_the_mask():
    maps = compute_local_maps(LocalAdjustmentsConfig(masks=(LocalMask(vertices=LEFT, feather=0.0, **DYES),)), 64, 64, (64, 64))
    assert maps.shape[2] == 6
    assert np.all(maps[16:48, 8:24, -3:] != 0.0)
    assert not maps[:, 44:].any()


def test_only_an_active_unlimited_filter_takes_planes():
    plain = LocalMask(vertices=FULL, stops=1.0)
    for mask in (plain, replace(plain, yellow=0.5, enabled=False), replace(plain, yellow=0.5, key=MaskKey.SHADOWS)):
        assert not has_filter_planes(LocalAdjustmentsConfig(masks=(mask,)))
    assert has_filter_planes(LocalAdjustmentsConfig(masks=(plain, replace(plain, yellow=0.5))))


def test_limited_and_unlimited_filters_keep_their_own_planes():
    masks = (LocalMask(vertices=FULL, yellow=0.9, key=MaskKey.HIGHLIGHTS), LocalMask(vertices=FULL, cyan=0.5))
    maps = compute_local_maps(LocalAdjustmentsConfig(masks=masks), 16, 16, (16, 16))
    assert maps.shape[2] == 7
    assert np.all(maps[:, :, 3] == 1.0)
    assert np.all(maps[:, :, 4] > 0.0) and not maps[:, :, 5:].any()


def test_black_and_white_drops_the_filter():
    base = _bw(WorkspaceConfig())
    np.testing.assert_array_equal(_render(_with(base, LocalMask(vertices=FULL, **DYES))), _render(_with(base, LocalMask(vertices=FULL))))


def test_a_masks_filter_survives_a_save():
    cfg = _with(WorkspaceConfig(), LocalMask(vertices=LEFT, **DYES))
    assert WorkspaceConfig.from_flat_dict(cfg.to_dict()).local.masks[0] == cfg.local.masks[0]
