from dataclasses import replace
from types import SimpleNamespace

import negpy_core
import numpy as np
import pytest

from negpy.desktop.session import DesktopSessionManager, _source_effective_bounds
from negpy.domain.models import WorkspaceConfig
from negpy.features.exposure import logic
from negpy.features.exposure.auto_sliders import print_shown_values, print_stored_value
from negpy.features.exposure.logic import curve_params_from_metrics, thin_pivot, thin_slope_factor
from negpy.features.exposure.models import EXPOSURE_CONSTANTS, ThinPrint
from negpy.features.exposure.normalization import LogNegativeBounds, resolve_bounds_detailed, thin_color_bounds
from negpy.features.exposure.papers import effective_constants, effective_paper_profile
from negpy.features.lab.logic import apply_chroma_denoise, apply_shadow_chroma
from negpy.features.process import thin
from negpy.features.process.models import ProcessConfig, ProcessMode, invalidate_local_bounds, with_thin_reference
from negpy.infrastructure.gpu.device import GPUDevice
from negpy.services.assets import rolls
from negpy.services.rendering.gpu_engine import GPUEngine
from negpy.services.rendering.image_processor import ImageProcessor

BASE = np.array([-0.95, -1.0, -1.05])
REFERENCE = (*BASE.tolist(), 1.0, 1.0, 1.0)


def _negative(densest: float, lamp: bool = False) -> np.ndarray:
    """A linear scan of a color negative whose luma density runs from the clear base to *densest*,
    with a small colored lamp far above it."""
    rng = np.random.default_rng(7)
    ramp = np.linspace(0.0, densest, 300)[None, :, None] * np.ones((200, 1, 3))
    density = ramp * np.array([1.05, 1.0, 0.95]) + rng.normal(0.0, 0.003, ramp.shape)
    if lamp:
        density[90:97, 40:47] = np.array([1.6, 1.2, 0.5])
    return (10.0 ** (BASE - density)).astype(np.float32)


def _reading(mid, dense, thin_end=BASE) -> thin.ThinReading:
    mid, dense = BASE - mid, BASE - dense
    return thin.ThinReading(tuple(thin_end), tuple(mid), tuple(dense), float(mid @ thin._LUMA), float(dense @ thin._LUMA))


def _config(**process) -> WorkspaceConfig:
    cfg = WorkspaceConfig()
    return replace(cfg, process=replace(cfg.process, **{"thin_reference": REFERENCE, **process}))


def _render(img, cfg, gpu=False, key="k"):
    out, metrics = ImageProcessor(use_gpu=gpu).run_pipeline(
        img, cfg, key, render_size_ref=float(max(img.shape[:2])), prefer_gpu=gpu, wants_uv_grid=False
    )
    assert not metrics.get("gpu_fallback")
    if not isinstance(out, np.ndarray):
        out = out.readback()
    return np.asarray(out)[..., :3], metrics


def _black_share(img) -> float:
    return float((img.mean(axis=-1) < 0.06).mean())


def test_a_lamp_on_a_thin_negative_does_not_crush_the_picture():
    img = _negative(0.25, lamp=True)
    off, _ = _render(img, _config(thin_correction=0.0))
    on, metrics = _render(img, _config())
    assert _black_share(off) > 0.3
    assert _black_share(on) < 0.1
    assert metrics["thin_lift"][0] == 1.0


def test_an_underexposed_frame_starts_warm():
    lift = _render(_negative(0.25, lamp=True), _config())[1]["thin_lift"]
    assert lift[9] == 1.0


def test_the_film_base_prints_dark():
    out, _ = _render(_negative(0.25, lamp=True), _config())
    assert out[:, 5:15].mean() < 0.2


def test_a_well_exposed_negative_does_not_change():
    img = _negative(1.3)
    off, _ = _render(img, _config(thin_correction=0.0))
    on, metrics = _render(img, _config())
    assert metrics["thin_lift"] is None and metrics["thin_black"] is None
    np.testing.assert_array_equal(on, off)


@pytest.mark.parametrize("mode", [ProcessMode.BW, ProcessMode.E6])
def test_only_a_color_negative_is_corrected(mode):
    _, metrics = _render(_negative(0.25), _config(process_mode=mode))
    assert metrics["thin_lift"] is None


def test_the_saved_lift_and_bounds_print_the_same_frame():
    img = _negative(0.45, lamp=True)
    cfg = _config()
    first, metrics = _render(img, cfg)
    bounds = metrics["log_bounds_base"]
    saved = replace(cfg.process, local_floors=bounds.floors, local_ceils=bounds.ceils, thin_lift=metrics["thin_lift"])
    again, _ = _render(img, replace(cfg, process=saved))
    np.testing.assert_array_equal(first, again)


def test_measured_bounds_without_a_lift_mean_no_lift():
    cfg = _config(local_floors=(-1.4, -1.4, -1.4), local_ceils=tuple(BASE.tolist()))
    _, metrics = _render(_negative(0.25), cfg)
    assert metrics["thin_lift"] is None


def test_the_sliders_still_act_on_a_corrected_frame():
    img, cfg = _negative(0.25, lamp=True), _config()

    def print_with(**exposure):
        return _render(img, replace(cfg, exposure=replace(cfg.exposure, **exposure)))[0]

    normal = print_with()
    assert print_with(density=0.8).mean() > normal.mean() + 0.01 > print_with(density=1.2).mean() + 0.02
    assert print_with(grade=80.0).std() > normal.std() > print_with(grade=150.0).std()


@pytest.mark.parametrize("field", ["density", "grade"])
def test_an_auto_slider_reads_back_what_it_shows(field):
    cfg = _config()
    _, metrics = _render(_negative(0.25, lamp=True), cfg)
    mode = cfg.process.process_mode
    shown = print_shown_values(cfg.exposure, mode, metrics)[field]
    assert print_stored_value(cfg.exposure, mode, metrics, field, shown) == pytest.approx(getattr(cfg.exposure, field), abs=1e-3)


def test_the_shown_density_prints_the_auto_density():
    cfg = _config()
    _, metrics = _render(_negative(0.25, lamp=True), cfg)
    mode = cfg.process.process_mode
    auto = replace(cfg.exposure, auto_normalize_contrast=False, cast_removal_strength=0.0)
    shown = print_shown_values(auto, mode, metrics)["density"]
    manual = replace(auto, auto_exposure=False, density=shown)
    np.testing.assert_allclose(
        curve_params_from_metrics(auto, mode, metrics)[1], curve_params_from_metrics(manual, mode, metrics)[1], atol=1e-6
    )


def test_the_density_readout_is_the_scans_own():
    lift = (1.0, 1.0, *REFERENCE, 0.1, 0.0)
    img = np.array([[(10.0 ** (BASE - 0.4)).tolist()]], dtype=np.float32)
    lifted = float((BASE - np.log10(thin.lift_source(img, lift)[0, 0])).mean())
    assert lifted > 0.8
    assert thin.unlift_density(lifted, lift) == pytest.approx(0.4, abs=1e-4)


@pytest.mark.parametrize("average", [False, True])
def test_the_density_readout_counts_from_its_own_base_and_leaves_a_roll_average(average):
    lift = (1.0, 1.0, *REFERENCE, 0.1, 0.0)
    process = ProcessConfig(thin_lift=lift, use_luma_average=average, locked_floors=(-2.0,) * 3, locked_ceils=(-1.0,) * 3)
    truth = (0.15, 0.2, 1.3)
    raised = [0.1 + thin.lift_density(v - 0.1, lift) for v in truth]
    shown = (truth[0], raised[1], truth[2]) if average else tuple(raised)
    assert thin.scan_readout(process, shown, tuple(BASE + 0.1)) == pytest.approx(truth, abs=1e-4)


def test_a_baked_source_keeps_nothing_under_its_hash():
    """An export's source hash leaves out Grain Reduction and IR Removal, which its buffer holds."""
    processor, cfg = ImageProcessor(use_gpu=False), _config()
    images = _negative(0.25, lamp=True), _negative(0.30, lamp=True)

    def export(owner, img):
        return np.asarray(owner.run_pipeline(img, cfg, "k", 300.0, prefer_gpu=False, cache_stages=False, source_baked=True)[0])

    first, second = (export(processor, img) for img in images)
    assert not np.array_equal(first, second)
    np.testing.assert_array_equal(second, export(ImageProcessor(use_gpu=False), images[1]))


@pytest.mark.parametrize("correction", [0.0, 1.5])
def test_lock_bounds_holds_the_lift_on_both_roll_averages(correction):
    lift = (1.0, 1.0, *REFERENCE, 0.1, 1.0)
    averages = {"use_luma_average": True, "use_color_average": True, "locked_floors": (-2.0,) * 3, "locked_ceils": (-1.0,) * 3}
    held = _config(**averages, lock_bounds=True, thin_lift=lift, thin_correction=correction)
    assert _render(_negative(0.25), held)[1]["thin_lift"] == lift


def test_a_few_flat_scenes_give_no_film_base():
    flat = _reading(0.25, 0.52)
    assert thin.solve_lift(ProcessConfig(), flat) is None
    assert thin.pool_reference([flat] * 3) is None
    exposed = _reading(np.array([0.6, 0.5, 0.4]), np.array([1.2, 1.0, 0.8]))
    assert thin.pool_reference([flat, exposed]) is not None
    assert thin.pool_reference([flat] * 4) is not None


def test_the_correction_reads_the_same_base_as_the_readouts(monkeypatch):
    own, picked = (-0.2, -0.3, -0.4), (-0.5, -0.6, -0.7)
    store = {"r": {"name": "r", "normalization": {"thin": list(REFERENCE)}}}
    monkeypatch.setattr(rolls, "roll_for_id", lambda _repo, roll_id: store.get(roll_id))
    monkeypatch.setattr(rolls, "roll_film_base", lambda _repo, roll_id: store["r"].get("pick"))
    assert rolls.thin_reference(None, "r", own)[:3] == own
    store["r"]["pick"] = picked
    assert rolls.thin_reference(None, "r", own)[:3] == picked
    assert rolls.thin_reference(None, "r", own, own_first=True)[:3] == own
    lift = thin.solve_lift(ProcessConfig(film_base=own, thin_reference=REFERENCE), _reading(0.1, 0.2))
    assert lift[2:5] == REFERENCE[:3]


def test_the_lift_keeps_the_base_and_the_order_of_tones():
    lift = (1.0, 1.5, *REFERENCE, 0.1, 0.0)
    density = np.linspace(-0.1, 2.0, 400)[None, :, None]
    out = thin.lift_source((10.0 ** (BASE - density)).astype(np.float32), lift)
    after = (BASE - np.log10(out)).mean(axis=-1)[0]
    assert np.all(np.diff(after) > 0.0)
    clear = density[0, :, 0] <= 0.0
    np.testing.assert_allclose(after[clear], density[0, clear, 0], atol=1e-5)


def test_the_kernel_refuses_a_wrong_shape():
    img = np.zeros((4, 4, 3), np.float32)
    with pytest.raises(ValueError):
        negpy_core.thin_lift(img, (0.0,) * 3, (0.3, 0.6, 0.1), (1.0, 0.18, 0.25, 1.0, 1.0), 0.01, np.zeros((4, 3, 3), np.float32))


def test_the_roll_pools_its_base_and_its_ratio():
    def reading(dense, thin_end=BASE):
        q = np.array([1.2, 1.0, 0.8]) * dense
        return _reading(q / 2, q, thin_end)

    foggy = BASE - 0.4
    reference = thin.pool_reference([reading(1.2), reading(1.4), reading(0.1), reading(1.3, foggy)])
    np.testing.assert_allclose(reference[:3], BASE, atol=1e-6)
    ratio = np.array(reference[3:])
    np.testing.assert_allclose(ratio / ratio[1], [1.2, 1.0, 0.8], atol=1e-6)
    assert thin.pool_reference([]) is None


def test_a_flat_scene_with_no_known_base_is_left_alone():
    reading = _reading(0.8, 1.1, BASE - 0.5)
    assert thin.solve_lift(ProcessConfig(), reading) is None
    assert thin.solve_lift(ProcessConfig(thin_reference=REFERENCE), reading) is None


def test_the_ratio_keeps_the_luma_range():
    lift = (1.0, 1.0, *BASE.tolist(), 1.1, 1.0, 0.9, 0.1, 0.0)
    auto = LogNegativeBounds((-1.9, -1.4, -1.2), tuple(BASE.tolist()))
    final, base = resolve_bounds_detailed(ProcessConfig(thin_lift=lift), lambda: auto)
    assert base == auto and final.ceils == auto.ceils

    def spans(b):
        return np.array(b.ceils) - np.array(b.floors)

    assert float(spans(final) @ thin._LUMA) == pytest.approx(float(spans(auto) @ thin._LUMA))
    np.testing.assert_allclose(spans(final) / spans(final)[1], [1.1, 1.0, 0.9])


def test_a_saved_edit_without_the_control_keeps_its_look():
    old = WorkspaceConfig().to_dict()
    for name in ("thin_correction", "thin_reference", "thin_lift"):
        old.pop(name)
    assert WorkspaceConfig.from_flat_dict(old).process.thin_correction == 0.0
    assert WorkspaceConfig.from_flat_dict(WorkspaceConfig().to_dict()).process.thin_correction == 1.0


def test_the_lift_goes_with_the_bounds():
    lift = (1.0, 1.0, *REFERENCE, 0.1, 0.0)
    process = ProcessConfig(local_floors=(-1.0,) * 3, local_ceils=(-0.5,) * 3, thin_lift=lift)
    assert replace(process, **invalidate_local_bounds(process)).thin_lift is None
    first = with_thin_reference(process, REFERENCE)
    assert first.thin_lift is None and not first.is_local_initialized
    settled = replace(process, thin_reference=REFERENCE)
    assert with_thin_reference(settled, (*(BASE + 0.1).tolist(), 1.0, 1.0, 1.0)).thin_lift == lift
    locked = replace(process, lock_bounds=True)
    assert with_thin_reference(locked, REFERENCE).thin_lift == lift


class _Repo:
    def __init__(self):
        self.store = {}

    def get_global_setting(self, key, default=None):
        return self.store.get(key, default)

    def save_global_setting(self, key, value):
        self.store[key] = value


def test_a_baseline_from_one_frame_keeps_the_rolls_film_base(monkeypatch):
    repo, store = _Repo(), {"r": {"name": "r"}}
    monkeypatch.setattr(rolls, "_read", lambda _repo: store)
    monkeypatch.setattr(rolls, "_write", lambda _repo, new: store.update(new))
    monkeypatch.setattr(rolls, "roll_for_id", lambda _repo, roll_id: store.get(roll_id))
    assert rolls.thin_reference(repo, "r") is None
    rolls.set_roll_normalization(repo, "r", (0.1,) * 3, (0.9,) * 3, thin=REFERENCE)
    rolls.set_roll_normalization(repo, "r", (0.2,) * 3, (0.8,) * 3)
    assert rolls.thin_reference(repo, "r") == REFERENCE
    rolls.set_roll_film_base(repo, "r", (-0.5, -0.6, -0.7))
    assert rolls.thin_reference(repo, "r") == (-0.5, -0.6, -0.7, 1.0, 1.0, 1.0, 1.0)
    rolls.set_roll_film_base(repo, "r", None)
    assert rolls.thin_reference(repo, "r") == REFERENCE


@pytest.mark.skipif(not GPUDevice.get().is_available, reason="no GPU")
@pytest.mark.parametrize("densest", [0.25, 0.6])
def test_the_gpu_prints_what_the_cpu_prints(densest):
    img = _negative(densest, lamp=True)
    cpu, _ = _render(img, _config())
    gpu, metrics = _render(img, _config(), gpu=True)
    assert metrics["thin_lift"] is not None
    np.testing.assert_allclose(cpu, gpu, atol=0.02)
    assert np.abs(cpu - gpu).mean() < 1e-3


@pytest.mark.skipif(not GPUDevice.get().is_available, reason="no GPU")
def test_a_tiled_export_prints_what_the_preview_prints():
    engine = GPUEngine()
    try:
        img = np.ascontiguousarray(np.tile(_negative(0.25), (1, 8, 1)))
        lift = (1.0, 1.0, *REFERENCE, 0.1, 0.0)
        cfg = _config(thin_lift=lift)
        cfg = replace(cfg, export=replace(cfg.export, export_resolution_mode="original"))
        lifted = thin.lift_source(img, lift)
        tiled, _ = engine._process_tiled(lifted, cfg, scale_factor=1.0)
        texture, _ = engine.process_to_texture(lifted, cfg, scale_factor=1.0, apply_layout=False)
        direct = engine._readback_downsampled(texture)
        assert np.abs(tiled[..., :3] - direct[..., :3]).mean() < 0.004
    finally:
        engine.destroy_all()


@pytest.mark.parametrize(
    ("mid", "dense", "low", "high"),
    [
        (0.06, 0.36, 0.8, 1.0),  # a night frame with a lamp over a twentieth of it
        (0.45, 0.52, 0.0, 0.0),  # a flat scene in full light
        (0.11, 0.70, 0.0, 0.0),  # a well-exposed face against a dark room
    ],
)
def test_the_weight_reads_the_middle_and_the_dense_end(mid, dense, low, high):
    assert low <= thin.thin_weight(mid, dense) <= high


def test_a_large_lamp_does_not_turn_the_correction_off():
    img = _negative(0.25)
    img[:, :21] = 10.0 ** (BASE - np.array([1.6, 1.4, 1.2]))
    _, metrics = _render(img, _config())
    assert metrics["thin_lift"][0] > 0.9


def test_a_thin_scene_with_no_lamp_still_prints_dark():
    """Its middle lies well above the film base, so pinning the base alone would print it as daylight."""
    out, metrics = _render(_negative(0.36), _config())
    assert metrics["thin_lift"][0] > 0.5
    middle = float(np.median(out))
    assert 0.1 < middle < 0.35


def test_the_middle_never_prints_lighter_than_its_limit():
    weight, base, slope = 1.0, 1.0, 3.0
    low = thin_pivot(slope, 1.0, anchor=0.5, thin_black=ThinPrint(weight, base, 0.95))
    high = thin_pivot(slope, 1.0, anchor=0.5, thin_black=ThinPrint(weight, base, 0.40))
    assert low == thin_pivot(slope, 1.0, anchor=0.5, thin_black=ThinPrint(weight, base, 0.90))
    assert high < low


def _with_warm_patch():
    img = _negative(0.25)
    img[80:110, 200:240] = 10.0 ** (BASE - np.array([0.5, 0.3, 0.2]))
    return img


def _spread(img, area) -> float:
    return float((img[area].max(axis=-1) - img[area].min(axis=-1)).mean())


def test_version_b_keeps_more_color_in_a_lamp_and_leaves_the_dark_tones():
    a, _ = _render(_with_warm_patch(), _config(thin_color=0.0))
    b, _ = _render(_with_warm_patch(), _config())
    lamp, dark = np.s_[85:105, 205:235], np.s_[:70, 5:40]
    assert _spread(b, lamp) > _spread(a, lamp) * 1.1
    assert abs(_spread(b, dark) - _spread(a, dark)) < 0.02


LIFT = (1.0, 1.0, *REFERENCE, 0.1, 1.0)


def test_the_lift_holds_the_base_grain_and_keeps_the_order_of_tones():
    grain = 0.003
    assert thin.lift_density(grain, LIFT) / grain < 1.4
    raised = [thin.lift_density(d, LIFT) for d in np.linspace(0.0, 2.0, 400)]
    assert np.all(np.diff(raised) > 0.0)
    assert thin.unlift_density(thin.lift_density(0.2, LIFT), LIFT) == pytest.approx(0.2, abs=1e-6)


@pytest.mark.parametrize("color", [0.0, 0.5, 1.0])
def test_the_kernel_and_its_python_twin_agree(color):
    for d in (0.004, 0.02, 0.1, 0.6):
        img = (10.0 ** (BASE - d)).astype(np.float32).reshape(1, 1, 3)
        out = thin.lift_source(img, (*LIFT[:9], color))[0, 0]
        assert float((BASE - np.log10(out)) @ thin._LUMA) == pytest.approx(thin.lift_density(d, LIFT), abs=1e-4)


def test_a_frame_with_no_roll_ratio_keeps_its_channel_ranges_close():
    spans = {}
    for lift in (None, LIFT):
        process = replace(ProcessConfig(), thin_lift=lift, local_floors=(-1.4, -1.8, -1.5), local_ceils=(-1.0, -1.0, -1.0))
        bounds = resolve_bounds_detailed(process, lambda: None)[0]
        spans[lift] = np.asarray(bounds.ceils) - np.asarray(bounds.floors)
    assert spans[None][0] / spans[None][1] < 0.6
    assert spans[LIFT][0] / spans[LIFT][1] == pytest.approx(0.85, abs=1e-3)
    assert float(spans[LIFT] @ thin._LUMA) == pytest.approx(float(spans[None] @ thin._LUMA), abs=1e-4)


def test_the_grade_eases_into_its_limit(monkeypatch):
    def printed(gamma):
        monkeypatch.setattr(logic, "auto_base_slope", lambda *_: gamma)
        return gamma * thin_slope_factor(ThinPrint(1.0, 1.0, 0.9), 1.0, None, None, None)

    assert printed(2.0) == pytest.approx(2.0)
    assert 2.2 < printed(3.0) < 3.0
    assert printed(3.0) < printed(5.0) < EXPOSURE_CONSTANTS["thin_max_gamma"]


@pytest.mark.parametrize("key", ["neutral", "kodak_endura"])
def test_the_toe_softens_on_an_underexposed_frame_only(key):
    plain = effective_paper_profile(key, ProcessMode.C41)
    assert effective_paper_profile(key, ProcessMode.C41, thin=None) is plain
    soft = effective_constants(effective_paper_profile(key, ProcessMode.C41, thin=ThinPrint(1.0, 1.0, 0.9)))
    hard = effective_constants(plain)
    assert soft["toe_sharpness_base"] == min(hard["toe_sharpness_base"], EXPOSURE_CONSTANTS["thin_toe_sharpness"])
    assert {k: v for k, v in soft.items() if k != "toe_sharpness_base"} == {k: v for k, v in hard.items() if k != "toe_sharpness_base"}


def test_a_deep_black_paper_does_not_crush_a_corrected_frame():
    cfg = _config()
    img, paper = _negative(0.25, lamp=True), replace(cfg.exposure, paper_profile="kodak_endura")
    out, _ = _render(img, replace(cfg, exposure=paper))
    off, _ = _render(img, replace(cfg, exposure=paper, process=replace(cfg.process, thin_correction=0.0)))
    # Clear film, on the left, prints black; the picture beside it does not.
    assert _black_share(off[:, 50:]) > 0.7
    assert _black_share(out[:, 50:]) < 0.01


def test_shadow_chroma_leaves_the_light_tones():
    img = np.array([[[0.004, 0.002, 0.001], [0.5, 0.3, 0.2]]], dtype=np.float32)
    out = apply_shadow_chroma(img, 1.0)
    assert np.ptp(out[0, 0]) < np.ptp(img[0, 0]) * 0.6
    np.testing.assert_allclose(out[0, 1], img[0, 1], atol=2e-4)


def test_the_shadow_blur_lets_go_of_dark_color_edges_only():
    img = np.empty((64, 64, 3), dtype=np.float32)
    img[:, :32], img[:, 32:] = (0.5, 0.3, 0.3), (0.3, 0.3, 0.5)
    img[:32] *= 0.04
    plain, shadow = (apply_chroma_denoise(img, 2.0, 1.0, s) for s in (0.0, 1.0))
    np.testing.assert_array_equal(shadow[40:], plain[40:])
    assert np.abs(shadow[:24] - plain[:24]).max() > 1e-4


def test_a_scene_with_no_tone_near_the_base_is_not_corrected():
    img = (10.0 ** (BASE - np.linspace(0.18, 0.36, 300)[None, :, None] * np.ones((200, 1, 3)))).astype(np.float32)
    assert _render(img, _config())[1]["thin_lift"] is None


@pytest.mark.skipif(not GPUDevice.get().is_available, reason="needs a GPU")
@pytest.mark.parametrize("color", [0.5, 1.0])
@pytest.mark.parametrize("paper", ["neutral", "kodak_endura"])
def test_the_gpu_prints_a_corrected_frame_as_the_cpu_does(color, paper):
    cfg = _config(thin_color=color)
    cfg = replace(cfg, exposure=replace(cfg.exposure, paper_profile=paper))
    img = _with_warm_patch()
    cpu, _ = _render(img, cfg)
    gpu, _ = _render(img, cfg, gpu=True)
    assert np.abs(cpu - gpu).max() < 0.01


@pytest.mark.parametrize("color", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("crosstalk", [0.0, 0.6])
def test_a_color_read_off_the_lifted_source_comes_back_to_the_scan(color, crosstalk):
    process = _config(crosstalk_strength=crosstalk).process
    process = replace(process, thin_lift=(0.8, 1.0, *REFERENCE, 0.1, color))
    for density in ((0.02, 0.03, 0.01), (0.2, 0.15, 0.1), (1.6, 1.2, 0.5)):
        logs = tuple((BASE - np.array(density)).tolist())
        lifted = thin.lifted_logs(process, logs)
        assert max(abs(a - b) for a, b in zip(lifted, logs)) > 1e-3
        np.testing.assert_allclose(thin.scan_logs(process, lifted), logs, atol=2e-3)


@pytest.mark.parametrize("lock", [False, True])
def test_measured_bounds_keep_their_lift_with_the_control_off(lock):
    img = _negative(0.25, lamp=True)
    first, metrics = _render(img, _config())
    bounds = metrics["log_bounds_base"]
    saved = _config(
        thin_correction=0.0,
        lock_bounds=lock,
        local_floors=tuple(bounds.floors),
        local_ceils=tuple(bounds.ceils),
        thin_lift=metrics["thin_lift"],
    )
    again, metrics = _render(img, saved, key="saved")
    assert metrics["thin_lift"] is not None
    np.testing.assert_allclose(first, again, atol=1e-4)


def test_a_blank_corrected_frame_keeps_finite_bounds():
    img = np.full((60, 80, 3), 0.09, dtype=np.float32)
    out, metrics = _render(img, _config(thin_reference=None, film_base=(-0.9, -0.9, -0.9)))
    bounds = metrics["log_bounds_base"]
    assert np.isfinite([*bounds.floors, *bounds.ceils]).all()
    assert np.isfinite(out).all()
    flat = LogNegativeBounds((-1.0,) * 3, (-1.0,) * 3)
    assert thin.clamped_ratio(flat).max() == 0.0
    assert thin_color_bounds(flat, 1.0, thin.clamped_ratio(flat)) == flat


def test_a_picked_dense_end_stays_on_its_film_density_when_the_lift_goes():
    img = _negative(0.25, lamp=True)
    _, metrics = _render(img, _config())
    lifted = replace(_config().process, thin_lift=metrics["thin_lift"])
    picked = thin.scan_logs(lifted, tuple(metrics["log_bounds_base"].floors))
    plain, before = _render(img, _config(thin_correction=0.0), key="off")
    off, after = _render(img, _config(thin_correction=0.0, manual_dmax=picked), key="picked off")
    np.testing.assert_allclose(after["log_bounds_base"].floors, picked, atol=1e-6)
    assert np.abs(np.array(picked) - before["log_bounds_base"].floors).max() < 0.1
    assert abs(_black_share(off) - _black_share(plain)) < 0.1
    first, _ = _render(img, _config())
    on, _ = _render(img, _config(manual_dmax=picked), key="picked on")
    assert np.abs(on - first).mean() < 0.01


def test_a_corrected_frames_bounds_reach_other_frames_without_the_lift():
    img = _negative(0.25, lamp=True)
    _, metrics = _render(img, _config())
    bounds = metrics["log_bounds_base"]
    process = replace(_config().process, local_floors=tuple(bounds.floors), local_ceils=tuple(bounds.ceils), thin_lift=metrics["thin_lift"])
    floors, ceils = _source_effective_bounds(process)
    _, plain = _render(img, _config(thin_correction=0.0), key="off")
    np.testing.assert_allclose(floors, plain["log_bounds_base"].floors, atol=0.1)
    np.testing.assert_allclose(ceils, plain["log_bounds_base"].ceils, atol=0.1)


def test_a_cleared_film_base_leaves_the_frame():
    lift = (1.0, 1.0, *REFERENCE, 0.1, 0.0)
    process = ProcessConfig(local_floors=(-1.0,) * 3, local_ceils=(-0.5,) * 3, thin_lift=lift, thin_reference=REFERENCE)
    cleared = with_thin_reference(process, None)
    assert cleared.thin_reference is None and cleared.thin_lift is None and not cleared.is_local_initialized
    locked = with_thin_reference(replace(process, lock_bounds=True), None)
    assert locked.thin_reference is None and locked.thin_lift == lift


MOVED = tuple((BASE - 0.25).tolist())


@pytest.mark.parametrize(
    ("held", "now", "again"),
    [
        (REFERENCE, (*MOVED, 1.0, 1.0, 1.0, 1.0), True),
        ((*MOVED, 1.0, 1.0, 1.0, 1.0), REFERENCE, True),
        ((*MOVED, 1.0, 1.0, 1.0, 1.0), (*BASE.tolist(), 1.0, 1.0, 1.0, 1.0), True),
        ((*MOVED, 1.0, 1.0, 1.0, 1.0), (*MOVED, 1.1, 1.0, 0.9, 1.0), False),
        (REFERENCE, (*MOVED, 1.0, 1.0, 1.0), False),
    ],
    ids=["picked", "cleared", "changed", "pick kept, roll measured again", "roll measured again"],
)
def test_a_moved_pick_measures_a_saved_frame_again(held, now, again):
    lift = (1.0, 1.0, *held[:6], 0.1, 0.0)
    process = ProcessConfig(local_floors=(-1.0,) * 3, local_ceils=(-0.5,) * 3, thin_lift=lift, thin_reference=held)
    taken = with_thin_reference(process, now)
    assert taken.thin_reference == now
    assert (taken.thin_lift, taken.is_local_initialized) == ((None, False) if again else (lift, True))
    assert with_thin_reference(replace(process, lock_bounds=True), now).thin_lift == lift
    assert with_thin_reference(replace(process, thin_correction=0.0), now).is_local_initialized


@pytest.mark.parametrize(("change", "kept"), [({"thin_color": 0.5}, False), ({"thin_correction": 0.0}, False), ({}, True)])
@pytest.mark.parametrize("lock", [False, True])
def test_a_roll_push_measures_a_frame_again_only_when_the_correction_changes(monkeypatch, change, kept, lock):
    lift = (1.0, 1.0, *REFERENCE, 0.1, 1.0)
    process = ProcessConfig(local_floors=(-1.0,) * 3, local_ceils=(-0.5,) * 3, thin_lift=lift, thin_reference=REFERENCE, lock_bounds=lock)
    config = replace(WorkspaceConfig(), process=process)
    monkeypatch.setattr(rolls, "frame_roll", lambda *_a: "r")
    monkeypatch.setattr(rolls, "resolve_roll_config", lambda _r, _i, _h, c: replace(c, process=replace(c.process, **change)))
    monkeypatch.setattr(rolls, "resolve_roll_baseline", lambda _r, _i, _h, c: c)
    monkeypatch.setattr(rolls, "thin_reference", lambda *_args, **_kwargs: REFERENCE)
    session = SimpleNamespace(repo=None, state=SimpleNamespace(active_roll_id="r"))
    out = DesktopSessionManager._overlay_roll_defaults(session, config, {"hash": "h"}).process
    assert (out.thin_lift == lift and out.is_local_initialized) is (kept or lock)


@pytest.mark.skipif(not GPUDevice.get().is_available, reason="needs a GPU")
def test_a_drag_keeps_the_lift_and_the_frame_after_it_solves_it_again(monkeypatch):
    from negpy.services.rendering import image_processor

    proc, cfg, img = ImageProcessor(), _config(), _negative(0.25, lamp=True)
    reads, read = [], image_processor._thin_reading
    monkeypatch.setattr(image_processor, "_thin_reading", lambda *a: reads.append(1) or read(*a))

    def lift(angle, hold, **process):
        turned = replace(cfg, geometry=replace(cfg.geometry, fine_rotation=angle), process=replace(cfg.process, **process))
        return proc.run_pipeline(img, turned, "k", render_size_ref=300.0, hold_meter=hold)[1]["thin_lift"]

    first = lift(0.0, False)
    assert first is not None and lift(2.0, True) == first and len(reads) == 1
    assert lift(2.0, True, thin_color=0.0)[9] == 0, "another version is another lift"
    count = len(reads)
    lift(3.0, False)
    assert len(reads) == count + 1
    proc.cleanup()


def test_each_step_of_the_warmth_lies_between_its_neighbors():
    """A lit, saturated tone takes more color at each step, and a value above 1 is 1."""
    color = (10.0 ** (BASE - np.array([0.9, 0.6, 0.35]))).astype(np.float32).reshape(1, 1, 3)
    steps = [thin.lift_source(color, (1.0, 1.0, *BASE, 1.0, 1.0, 1.0, 0.1, w)).reshape(3) for w in (*np.linspace(0.0, 1.0, 11), 2.0)]
    logs = np.log10(np.array(steps))
    moves = np.diff(logs[:11], axis=0)
    assert np.all(moves * np.sign(logs[10] - logs[0]) >= -1e-6)
    assert np.abs(moves).max() < 0.05
    np.testing.assert_array_equal(logs[10], logs[11])
