"""Dodge and burn on a slide: a mask acts on its area as the slide's own sliders act on the frame."""

import math
import unittest
from dataclasses import replace

import numpy as np
import pytest

from negpy.domain.models import WorkspaceConfig
from negpy.features.exposure.analysis import zone_of_encoded
from negpy.features.exposure.bw_filter import printed_local
from negpy.features.exposure.models import EXPOSURE_CONSTANTS
from negpy.features.local.models import LocalAdjustmentsConfig, LocalMask, MaskKey
from negpy.features.transparency.logic import TRANSFER_CONSTANTS, slide_key_edges, transfer_zones
from negpy.infrastructure.gpu.device import GPUDevice
from negpy.kernel.image.logic import working_oetf_encode
from tests.test_transparency_transfer import _e6_config, _run_stages

FULL = ((-1.0, -1.0), (2.0, -1.0), (2.0, 2.0), (-1.0, 2.0))
LEFT = ((0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0))
DYES = {"cyan": -0.3, "magenta": 0.2, "yellow": 0.7}
AUTOS = {"auto_exposure": True, "auto_normalize_contrast": True}
POINTS = {"white_point_offset": 0.1, "black_point_offset": -0.15}
MOVED = {"density": 1.2, "grade": 90.0, "wb_yellow": 0.2, "toe": 0.3, "dye_separation": 1.4, "separation_damping": 0.5}


def _scene(h: int = 48, w: int = 64) -> np.ndarray:
    tone = np.geomspace(2e-3, 0.7, w, dtype=np.float32)[None, :] * np.linspace(1.0, 0.6, h, dtype=np.float32)[:, None]
    return np.ascontiguousarray(np.stack([tone, tone * 0.8, tone * 0.55], axis=-1).astype(np.float32))


def _slide(positive: bool = False, **exposure) -> WorkspaceConfig:
    return _e6_config(positive_source=positive, **exposure)


def _with(cfg: WorkspaceConfig, *masks: LocalMask) -> WorkspaceConfig:
    return replace(cfg, local=LocalAdjustmentsConfig(masks=masks))


def _full(**values) -> LocalMask:
    return LocalMask(vertices=FULL, feather=0.0, **values)


def _render(cfg: WorkspaceConfig) -> np.ndarray:
    return _run_stages(_scene(), cfg)[0]


def _density(cfg: WorkspaceConfig, stops: float) -> float:
    return cfg.exposure.density + stops / float(TRANSFER_CONSTANTS["transfer_density_stops"])


@pytest.mark.parametrize("positive", [False, True])
@pytest.mark.parametrize("moved", [{}, MOVED])
@pytest.mark.parametrize("stops", [1.0, -0.75])
def test_a_burn_over_the_frame_is_print_density(positive, moved, stops):
    cfg = _slide(positive, **moved)
    masked = _render(_with(cfg, _full(stops=stops)))
    assert (masked.mean() < _render(cfg).mean()) == (stops > 0)
    frame = _slide(positive, **{**moved, "density": _density(cfg, stops)})
    np.testing.assert_allclose(masked, _render(frame), atol=2e-5)


@pytest.mark.parametrize("moved, process", [({}, {}), (MOVED, {}), (AUTOS, {}), ({}, POINTS)])
def test_a_filter_over_the_frame_is_the_frames_filtration(moved, process):
    def slide(**exposure):
        cfg = _slide(**moved | exposure)
        return replace(cfg, process=replace(cfg.process, **process))

    cfg = slide()
    masked = _render(_with(cfg, _full(**DYES)))
    assert float(np.abs(masked - _render(cfg)).max()) > 0.01
    frame = slide(**{f"wb_{dye}": getattr(cfg.exposure, f"wb_{dye}") + v for dye, v in DYES.items()})
    np.testing.assert_allclose(masked, _render(frame), atol=2e-5)


@pytest.mark.parametrize("moved", [{}, MOVED])
@pytest.mark.parametrize("grade", [-25.0, 20.0])
def test_a_grade_over_the_frame_is_the_frames_grade(moved, grade):
    """With the frame's filtration on, which prints the same at every Grade."""
    cfg = _slide(**moved)
    masked = _render(_with(cfg, _full(grade=grade, stops=0.5, **DYES)))
    frame = {
        **moved,
        "grade": cfg.exposure.grade + grade,
        "density": _density(cfg, 0.5),
        **{f"wb_{dye}": getattr(cfg.exposure, f"wb_{dye}") + v for dye, v in DYES.items()},
    }
    np.testing.assert_allclose(masked, _render(_slide(**frame)), atol=2e-5)


@pytest.mark.parametrize("grade, past, end", [(60.0, -60.0, "iso_r_min"), (170.0, 60.0, "iso_r_max")])
def test_a_grade_past_the_ladder_stops_at_its_end(grade, past, end):
    masked = _render(_with(_slide(grade=grade), _full(grade=past)))
    np.testing.assert_allclose(masked, _render(_slide(grade=float(EXPOSURE_CONSTANTS[end]))), atol=2e-5)


@pytest.mark.parametrize("moved", [{}, MOVED])
def test_the_slide_outside_a_mask_keeps_every_bit(moved):
    cfg = _slide(**moved)
    plain, masked = _render(cfg), _render(_with(cfg, LocalMask(vertices=LEFT, feather=0.0, stops=1.0, grade=-20.0, **DYES)))
    np.testing.assert_array_equal(masked[:, 44:], plain[:, 44:])
    assert float(np.abs(masked[:, :28] - plain[:, :28]).max()) > 0.01


@pytest.mark.parametrize("positive", [False, True])
@pytest.mark.parametrize("key", [MaskKey.HIGHLIGHTS, MaskKey.SHADOWS])
def test_a_tone_limit_splits_the_slide_at_its_zone(positive, key):
    """The zone is read off the slide's own render, as the zone strip shows it."""
    cfg = replace(_slide(positive, density=0.9), process=replace(_slide(positive).process, slide_bw=True))
    ramp = np.repeat(np.geomspace(1e-3, 0.95, 256, dtype=np.float32)[None, :, None], 3, axis=2)
    ramp = np.ascontiguousarray(np.repeat(ramp, 8, axis=0))
    plain = _run_stages(ramp, cfg, cam_xyz=None)[0]
    masked = _run_stages(ramp, _with(cfg, _full(stops=1.0, key=key, key_zone=5.0, key_softness=1.0)), cam_xyz=None)[0]
    zones = np.asarray(zone_of_encoded(working_oetf_encode(plain)[4, :, 1]))
    moved = np.abs(masked - plain)[4, :, 1] > 1e-6
    lighter, darker = zones > 5.6, zones < 4.4
    assert lighter.any() and darker.any()
    on, off = (lighter, darker) if key == MaskKey.HIGHLIGHTS else (darker, lighter)
    assert moved[on & (plain[4, :, 1] < 1.0) & (plain[4, :, 1] > 0.0)].all()
    assert not moved[off].any()


def test_a_limited_mask_over_every_tone_is_an_unlimited_one():
    cfg = _slide(**MOVED)
    values = {"stops": 0.75, "grade": -15.0, **DYES}
    limited = _render(_with(cfg, _full(key=MaskKey.HIGHLIGHTS, key_zone=-3.0, **values)))
    np.testing.assert_allclose(limited, _render(_with(cfg, _full(**values))), atol=2e-5)


def test_the_zones_follow_the_frames_sliders():
    vals = np.linspace(0.05, 0.95, 32)
    plain, darker = (transfer_zones(_slide(density=d).exposure, {}, vals) for d in (1.0, 1.5))
    assert np.all(np.diff(plain) <= 0.0) and np.all(darker <= plain) and (plain - darker).max() > 0.5
    mask = _full(stops=1.0, key=MaskKey.HIGHLIGHTS)
    edges = [slide_key_edges(mask, _slide(density=d).exposure, {}) for d in (1.0, 1.5)]
    assert edges[1][0] < edges[0][0] and edges[1][1] < edges[0][1]
    raw, positive = (slide_key_edges(mask, _slide().exposure, {}, p) for p in (False, True))
    assert raw != positive  # a Positive frame has no display rendering


@pytest.mark.parametrize(
    "name, moved",
    [
        ("autos", AUTOS),
        ("sliders", MOVED | {"shadow_density": 0.4, "highlight_density": -0.3, "shoulder": 0.4}),
    ],
)
@pytest.mark.parametrize("positive", [False, True])
def test_the_zones_are_the_ones_the_slide_renders(positive, name, moved):
    """Autos, zone densities, toe and shoulder all move the curve the limit is read from."""
    moved = {k: v for k, v in moved.items() if not k.startswith(("wb_", "dye_", "separation_"))}
    cfg = _slide(positive, **moved)
    cfg = replace(cfg, process=replace(cfg.process, slide_bw=True))
    ramp = np.ascontiguousarray(np.repeat(np.geomspace(4e-3, 0.5, 128, dtype=np.float32)[None, :, None], 3, axis=2))
    out, ctx = _run_stages(np.repeat(ramp, 4, axis=0), cfg, cam_xyz=None)
    rendered = np.asarray(zone_of_encoded(np.asarray(working_oetf_encode(out))[2, :, 1].astype(np.float64)))
    vals = np.asarray(ctx.metrics["normalized_log"])[2, :, 1]
    found = transfer_zones(cfg.exposure, ctx.metrics, vals, positive)
    np.testing.assert_allclose(found, rendered, atol=0.02)
    assert np.abs(found - transfer_zones(_slide(positive).exposure, {}, vals, positive)).max() > 0.3, "nothing moved the curve"


@pytest.mark.parametrize("positive", [False, True])
@pytest.mark.parametrize("density", [1.0, 0.6, 1.6])
@pytest.mark.parametrize("softness", [1.0 / 3.0, 1.0, 3.0])
@pytest.mark.parametrize("key", [MaskKey.HIGHLIGHTS, MaskKey.SHADOWS])
def test_a_limit_near_white_or_black_fades_by_zone(positive, density, softness, key):
    """One step of Tone Zone never turns the mask from full to nothing on the lightest or darkest tone."""
    exposure = _slide(positive, density=density).exposure
    black, white = transfer_zones(exposure, {}, [1.0, 0.0], positive)
    vals = np.linspace(0.0, 1.0, 1001)
    zones = transfer_zones(exposure, {}, vals, positive)
    first_white, last_black = vals[zones >= white - 1e-4].max(), vals[zones <= black + 1e-4].min()
    for step in range(31):
        zone = step / 3.0
        e0, e1 = slide_key_edges(_full(key=key, key_zone=zone, key_softness=softness), exposure, {}, positive)
        for val, tone in ((first_white, white), (last_black, black)):
            by_zone = (tone - zone) / softness + 0.5
            by_zone = by_zone if key == MaskKey.HIGHLIGHTS else 1.0 - by_zone
            assert np.clip((val - e0) / (e1 - e0), 0.0, 1.0) == pytest.approx(np.clip(by_zone, 0.0, 1.0), abs=0.02), (zone, val)


@pytest.mark.parametrize("autos", [False, True])
@pytest.mark.parametrize("key", [MaskKey.HIGHLIGHTS, MaskKey.SHADOWS])
@pytest.mark.parametrize("density, past", [(-1.0, (1.0, 1.4)), (1.8, (-0.35, 0.0))])
def test_a_limit_past_the_scans_black_or_white_follows_the_tones_there(density, past, key, autos):
    """A dense slide, or a moved White or Black Point, has tones past the window, and some limits meet only those."""
    exposure = _slide(density=density, auto_exposure=autos).exposure
    metrics = {"metered_anchor": 0.45} if autos else {}
    vals, ends = np.linspace(*past, 5), np.array([1.0, 0.0])
    zones, (black, white) = transfer_zones(exposure, metrics, vals), transfer_zones(exposure, metrics, ends)
    softness, met, shown = 1.0 / 3.0, 0, (zones > 0.02) & (zones < 9.98)  # pure black and white share one zone
    for step in range(31):
        zone = step / 3.0
        if black < zone + softness / 2 and zone - softness / 2 < white:
            continue
        met += 1
        e0, e1 = slide_key_edges(_full(key=key, key_zone=zone, key_softness=softness), exposure, metrics)
        by_zone = np.clip((zones - zone) / softness + 0.5, 0.0, 1.0)[shown]
        found = np.clip((vals - e0) / (e1 - e0), 0.0, 1.0)[shown]
        np.testing.assert_allclose(found, by_zone if key == MaskKey.HIGHLIGHTS else 1.0 - by_zone, atol=0.2, err_msg=str(zone))
    assert met > 1


@pytest.mark.parametrize("key", [MaskKey.HIGHLIGHTS, MaskKey.SHADOWS])
def test_a_limit_survives_a_curve_that_overflows(key):
    """Auto Grade at its cap and a lifted Shoulder send the scan's white past float32."""
    exposure = _slide(density=-0.5, shoulder=-0.3, auto_normalize_contrast=True).exposure
    metrics = {"textural_range": 0.05, "metered_anchor": 0.25, "shadow_point": 0.6, "highlight_point": 0.2}
    zones = transfer_zones(exposure, metrics, np.linspace(1.0, 0.0, 65))
    assert np.isfinite(zones).all() and zones[-1] == 10.0
    for zone in (0.0, 5.0, 10.0):
        e0, e1 = slide_key_edges(_full(key=key, key_zone=zone), exposure, metrics)
        assert np.isfinite([e0, e1]).all() and (e1 < e0) == (key == MaskKey.HIGHLIGHTS)


def test_an_edited_mask_renders_again_on_the_cpu():
    from negpy.services.rendering.engine import DarkroomEngine

    engine, cfg = DarkroomEngine(), _slide()

    def render(*masks):
        return np.array(engine.process(_scene(), _with(cfg, *masks), source_hash="slide-masks"))

    plain, burned, dodged = render(), render(_full(stops=1.0)), render(_full(stops=-1.0))
    assert burned.mean() < plain.mean() < dodged.mean()
    np.testing.assert_array_equal(render(), plain)


def test_a_slide_drops_flash_and_a_bw_slide_the_filter():
    mask = _full(stops=0.5, flash=0.6, **DYES)
    slide = _with(_slide(), mask)
    assert printed_local(slide.process, slide.local).masks == (replace(mask, flash=0.0),)
    np.testing.assert_array_equal(_render(slide), _render(_with(_slide(), replace(mask, flash=0.0))))

    bw = replace(slide, process=replace(slide.process, slide_bw=True))
    assert printed_local(bw.process, bw.local).masks == (_full(stops=0.5),)
    out = _render(bw)
    np.testing.assert_array_equal(out[..., 0], out[..., 2])


@unittest.skipUnless(GPUDevice.get().is_available, "GPU not available")
class TestGpuParity(unittest.TestCase):
    def setUp(self):
        from negpy.services.rendering.gpu_engine import GPUEngine

        self.engine = GPUEngine()

    def tearDown(self):
        self.engine.destroy_all()

    MASKS = (
        LocalMask(vertices=LEFT, feather=0.05, stops=1.0, grade=-20.0, **DYES),
        LocalMask(vertices=((0.3, 0.1), (0.9, 0.2), (0.7, 0.9)), feather=0.03, stops=-0.8, flash=0.7),
        LocalMask(vertices=FULL, stops=0.6, grade=15.0, magenta=0.4, key=MaskKey.HIGHLIGHTS, key_zone=6.0),
        LocalMask(vertices=FULL, stops=-0.5, yellow=-0.5, key=MaskKey.SHADOWS, key_zone=3.0),
    )

    def _gpu(self, img, cfg):
        tex, _ = self.engine.process_to_texture(
            img, cfg, scale_factor=1.0, apply_layout=False, readback_metrics=False, source_hash="slide-masks"
        )
        return self.engine._readback_downsampled(tex)

    def _cpu(self, img, cfg):
        from negpy.services.rendering.engine import DarkroomEngine

        return np.asarray(DarkroomEngine().process(img, cfg, source_hash="slide-masks"))

    def _configs(self):
        for name, cfg in (
            ("slide", _slide()),
            ("moved", _slide(**MOVED)),
            ("autos", _slide(**AUTOS)),
            ("positive", _slide(True, density=1.1)),
            ("points", replace(_slide(), process=replace(_slide().process, **POINTS))),
        ):
            # The blurs of the Look tab meet the frame's edge a little differently on the two engines.
            cfg = replace(cfg, lab=replace(cfg.lab, sharpen=0.0, chroma_denoise=0.0))
            yield name, cfg
            yield f"{name} bw", replace(cfg, process=replace(cfg.process, slide_bw=True))

    def test_the_engines_agree(self):
        img = _scene(96, 128)
        for name, cfg in self._configs():
            for masks in (self.MASKS, self.MASKS[:2], self.MASKS[1:2], self.MASKS[2:], (_full(grade=-110.0),), (_full(**DYES, stops=0.1),)):
                with self.subTest(name, masks=len(masks)):
                    masked = _with(cfg, *masks)
                    gpu = self._gpu(img, masked)
                    self.assertGreater(float(np.abs(gpu - self._gpu(img, cfg)).mean()), 0.005, "the masks did nothing")
                    self.assertLess(float(np.abs(gpu - self._cpu(img, masked)).max()), 5e-4)

    def test_the_slide_outside_a_mask_keeps_every_bit(self):
        img, left = _scene(96, 128), LocalMask(vertices=LEFT, feather=0.0, stops=1.0, grade=-20.0, **DYES)
        for name, cfg in self._configs():
            with self.subTest(name):
                plain = self._gpu(img, cfg)
                np.testing.assert_array_equal(self._gpu(img, _with(cfg, left))[:, 88:], plain[:, 88:])
                np.testing.assert_array_equal(self._gpu(img, _with(cfg, replace(left, enabled=False))), plain)

    def test_a_tiled_export_burns_the_same(self):
        img = _scene(300, 2400)
        cfg = _with(_slide(**MOVED), *self.MASKS)
        cfg = replace(cfg, export=replace(cfg.export, export_resolution_mode="original"))
        tiled, _ = self.engine._process_tiled(img, cfg, scale_factor=1.0)
        direct = self._gpu(img, cfg)
        self.assertEqual(tiled.shape, direct.shape)
        self.assertLess(float(np.abs(tiled - direct).max()), 2e-3)

    def test_a_mask_that_moves_alone_renders_again(self):
        img, cfg = _scene(96, 128), _slide()
        first = self._gpu(img, _with(cfg, _full(stops=1.0)))
        second = self._gpu(img, _with(cfg, _full(stops=-1.0)))
        self.assertGreater(float((second - first).mean()), 0.05)
        np.testing.assert_allclose(self._gpu(img, cfg), self._gpu(img, _with(cfg, _full())), atol=1e-6)


def test_one_stop_halves_the_light():
    """Under the display rendering's straight part a +1 burn is one stop of capture."""
    img = np.full((8, 8, 3), 0.2, dtype=np.float32)
    burned = _run_stages(img, _with(_slide(True), _full(stops=1.0)), cam_xyz=None)[0]
    plain = _run_stages(img, _slide(True), cam_xyz=None)[0]
    assert math.isclose(float(burned.mean()), 0.5 * float(plain.mean()), rel_tol=1e-5)
