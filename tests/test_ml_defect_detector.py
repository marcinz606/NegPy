import hashlib
import io
import math
import os
import urllib.request
from dataclasses import replace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from negpy.desktop.session import AppState
from negpy.desktop.view.sidebar.controls_panel import ControlsPanel
from negpy.desktop.view.sidebar.retouch import RetouchSidebar
from negpy.desktop.view.widgets import defect_download_dialog as dialog_module
from negpy.desktop.view.widgets.defect_download_dialog import DefectDownloadDialog
from negpy.domain.models import WorkspaceConfig
from negpy.features.retouch import defect_model
from negpy.features.retouch.logic import detect_ml_score, hair_bake_token, luma_bake_token
from negpy.features.retouch.models import DustDetector, RetouchConfig
from negpy.services.rendering.image_processor import ImageProcessor
from conftest import FakeController, FakeRepo


def test_dust_detector_round_trips_and_coerces_unknown_values():
    cfg = replace(WorkspaceConfig(), retouch=RetouchConfig(dust_remove=True, dust_detector=DustDetector.ML))
    flat = cfg.to_dict()
    assert flat["dust_detector"] == "ml"
    restored = WorkspaceConfig.from_flat_dict(flat)
    assert restored.retouch.dust_detector == DustDetector.ML

    fallback = RetouchConfig(dust_detector="retired_detector")  # type: ignore[arg-type]
    assert fallback.dust_detector == DustDetector.STANDARD


def test_bake_tokens_distinguish_standard_and_ml_detectors(monkeypatch):
    monkeypatch.setattr(defect_model, "defect_model_ready", lambda: True)
    std = RetouchConfig(dust_remove=True, dust_detector=DustDetector.STANDARD)
    ml = RetouchConfig(dust_remove=True, dust_detector=DustDetector.ML)
    assert luma_bake_token(std) != luma_bake_token(ml)
    assert hair_bake_token(std) != hair_bake_token(ml)


def test_ml_prob_bar_is_monotonic_and_turns_off_at_one():
    vals = [defect_model.ml_prob_bar(s) for s in (0.01, 0.35, 0.66, 0.90)]
    assert vals == sorted(vals)
    assert abs(defect_model.ml_prob_bar(0.66) - defect_model._PROB_DEFAULT) < 1e-6
    assert math.isinf(defect_model.ml_prob_bar(1.0))


def test_sloped_gap_closing_and_coarse_spine_bridge_tilted_faint_scratches():
    ph = np.zeros((120, 120), dtype=np.float32)
    m = np.zeros((120, 120), dtype=np.uint8)
    for y in range(20, 100):
        x = 60 - int(round((y - 20) * 0.08))
        ph[y, x] = 0.25
        if y < 45 or y > 58:
            m[y, x] = 1
            ph[y, x] = 0.85
    closed = defect_model._close_directional_gaps(m, p_hair=ph)
    assert closed[51, 57:59].any(), "sloped gap closing must bridge tilted 14-px gaps along weak ridges"

    ph_c = np.zeros((80, 80), dtype=np.float32)
    for y in range(10, 65):
        x = 40 - int(round((y - 10) * 0.06))
        ph_c[y, x] = 0.90 if y > 35 else 0.50
    spine = defect_model.project_coarse_hair_ridges(ph_c, 160, 160, seed_bar=0.80, grow_bar=0.38)
    assert spine[30:60, :].any() and spine[80:120, :].any()

    # Twin parallel ridges bridged at coarse scale must project two continuous 3x-upsampled lines
    # without interleaving x-coordinates across the pair.
    ph_twin = np.zeros((80, 80), dtype=np.float32)
    ph_twin[10:65, 30] = 0.90
    ph_twin[10:65, 31] = 0.45
    ph_twin[10:65, 34] = 0.88
    ph_twin[30, 31:34] = 0.50
    twin_up = defect_model.project_coarse_hair_ridges(ph_twin, 240, 240, seed_bar=0.80, grow_bar=0.38)
    assert twin_up[45:180, 90].all() and twin_up[45:180, 102].all()


def test_mask_to_heal_strokes_splits_disjoint_branches_within_component():
    # Build a T-junction (+) where walking to one arm tip forces a jump back to the
    # junction to cover the remaining arm, which must start a separate stroke.
    mask = np.zeros((140, 140), dtype=np.uint8)
    mask[69:71, 15:125] = 1
    mask[15:125, 69:71] = 1
    strokes = defect_model.mask_to_heal_strokes(mask, 140, 140)
    assert len(strokes) >= 2, "jumping from a dead-end branch tip must start a new stroke"


@pytest.mark.skipif(not defect_model.defect_model_ready(), reason="ML defect weights are downloaded on demand")
def test_bundled_ml_model_detects_speck_and_scratch_and_ignores_clean_grain():
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
    clean_dens = (0.35 + 0.8 * (yy / 255.0)[:, :, None] + rng.normal(0.0, 0.012, (256, 256, 3))).astype(np.float32)
    clean_img = np.power(10.0, -clean_dens).astype(np.float32)

    s_clean, h_clean, _ = detect_ml_score(clean_img, 0.66, 0.66)
    assert s_clean is None and h_clean is None

    dmg_dens = clean_dens.copy()
    dmg_dens[69:72, 69:72] += 0.55
    dmg_dens += (0.48 * np.exp(-((xx - 128.2) ** 2) / (2.0 * 0.75**2)))[:, :, None]
    dmg_img = np.power(10.0, -np.clip(dmg_dens, 0.05, 3.5)).astype(np.float32)

    score, hair, probs = detect_ml_score(dmg_img, 0.66, 0.66)
    assert score is not None and score[70, 70] < 0.2
    assert hair is not None and hair[120, 128] > 0

    # Threshold 1.0 turns off spots and hairs independently without recomputing probabilities.
    s_off, h_on, _ = detect_ml_score(dmg_img, 1.0, 0.66, probs=probs)
    assert s_off is None and h_on is not None
    s_on, h_off, _ = detect_ml_score(dmg_img, 0.66, 1.0, probs=probs)
    assert s_on is not None and h_off is None
    assert len(probs) == 7 and probs[4] is not None and probs[6] is not None


def test_parallel_scratch_bundle_masks_unhealed_sibling_donors():
    rng = np.random.default_rng(19)
    clean_d = (0.52 + rng.normal(0.0, 0.014, (192, 192, 3))).astype(np.float32)
    dmg_d = clean_d.copy()
    mask = np.zeros((192, 192), dtype=np.uint8)
    for x in (68, 80, 92, 104):
        dmg_d[20:172, x - 1 : x + 2] += 0.95
        mask[20:172, x - 1 : x + 2] = 1
    trans_dmg = np.power(10.0, -dmg_d).astype(np.float32)

    healed = defect_model.apply_ml_hair_heal(trans_dmg, [mask], refine_flow=False)
    healed_d = -np.log10(np.clip(healed, 1.0e-5, 64.0))
    # No cloned +0.95 D scratch stubs may survive anywhere across the 4-scratch bundle.
    bundle_excess = float((healed_d[24:168, 60:112] - 0.52).max())
    assert bundle_excess < 0.16, f"cloned sibling scratch stub remained (max excess {bundle_excess:.3f} D)"


def test_coherent_radon_tracker_bridges_tilted_subgrain_scratches_and_ignores_step_edges():
    rng = np.random.default_rng(42)
    h, w = 320, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Smooth highlight bokeh orb + architectural vertical step edge at x=200 + grain
    orb = 0.55 * np.exp(-((xx - 92.0) ** 2 + (yy - 160.0) ** 2) / (2.0 * 38.0**2))
    step_edge = np.where(xx >= 200.0, 0.35, 0.0).astype(np.float32)
    dens = (0.50 + orb + step_edge)[:, :, None] + rng.normal(0.0, 0.018, (h, w, 3)).astype(np.float32)

    slope = math.tan(math.radians(-3.0))
    # Primary + sibling tilted (-3 deg) sub-grain scratches (0.010 D ~ 0.55x grain) crossing the highlight orb
    for x_mid in (82.0, 96.0):
        x_line = x_mid + (yy - (h - 1) * 0.5) * slope
        prof = np.exp(-0.5 * ((xx - x_line) / 0.7) ** 2)
        dens += (0.014 * prof)[:, :, None]

    trans = np.power(10.0, -np.clip(dens, 0.05, 3.5)).astype(np.float32)
    ph = np.zeros((h, w), dtype=np.float32)
    mh = np.zeros((h, w), dtype=np.uint8)
    # Seed ML anchors only near top and bottom (leaving a 150-px gap across the bokeh orb) plus false prob on step edge
    for y in list(range(10, 65)) + list(range(235, 305)):
        for x_mid in (82.0, 96.0):
            xi = int(round(x_mid + (y - (h - 1) * 0.5) * slope))
            ph[y, xi] = 0.65
            mh[y, xi] = 1
    ph[:, 199:202] = 0.30

    traced = defect_model.trace_ml_anchored_radon_scratches(trans, mh, ph, None, 0.66)
    x_orb_mid = int(round(96.0 + (160.0 - (h - 1) * 0.5) * slope))
    assert traced[160, x_orb_mid - 2 : x_orb_mid + 3].any(), "sub-grain tilted scratch must bridge across highlight orb"
    assert not traced[:, 196:205].any(), "architectural step edge must be rejected by step-dipole guard"


def test_flow_structure_refiner_runs_on_structured_patch_and_skips_small_buffers(monkeypatch):
    rng = np.random.default_rng(31)
    yy, xx = np.mgrid[0:160, 0:160].astype(np.float32)
    # Sharp diagonal step edge with film grain
    edge = np.tanh((xx - 0.35 * yy - 52.0) * 0.6) * 0.35
    clean_d = (0.55 + edge[:, :, None] + rng.normal(0.0, 0.010, (160, 160, 3))).astype(np.float32)
    dmg_d = clean_d.copy()
    dmg_d[74:84, 50:110] += 0.90
    trans_before = np.power(10.0, -dmg_d).astype(np.float32)
    mask = np.zeros((160, 160), dtype=np.uint8)
    mask[75:83, 52:108] = 1

    if not os.path.isfile(defect_model.flow_refiner_model_path()):
        monkeypatch.setattr(
            defect_model,
            "_get_flow_session",
            lambda: (MagicMock(run=lambda _o, feed: [np.full((feed["inp11"].shape[0], 3, 128, 128), 0.12, np.float32)]), False),
        )

    healed_pm = defect_model.apply_ml_hair_heal(trans_before, [mask], refine_flow=False)
    healed_flow = defect_model.apply_ml_hair_heal(trans_before, [mask], refine_flow=True)
    assert healed_flow.shape == trans_before.shape and healed_flow.dtype == np.float32
    assert not np.allclose(healed_flow[75:83, 52:108], healed_pm[75:83, 52:108])
    # Unmasked region remains identical
    assert np.array_equal(healed_flow[:40, :40], trans_before[:40, :40])
    # Buffers smaller than 128x128 return PatchMatch output unchanged
    tiny = np.full((64, 64, 3), 0.3, dtype=np.float32)
    assert np.array_equal(defect_model.apply_flow_structure_refiner(tiny, tiny * 0.9), tiny * 0.9)


def test_image_processor_caches_ml_probabilities_across_threshold_and_exclusions(monkeypatch):
    rng = np.random.default_rng(11)
    yy, xx = np.mgrid[0:192, 0:192].astype(np.float32)
    dens = (0.40 + 0.7 * (yy / 191.0)[:, :, None] + rng.normal(0.0, 0.01, (192, 192, 3))).astype(np.float32)
    x_curve = 96.2 + 6.0 * np.sin((yy - 15.0) / 45.0)
    hair_prof = 0.85 * np.exp(-((xx - x_curve) ** 2) / (2.0 * 0.85**2)) * ((yy >= 15) & (yy < 177))
    dens += hair_prof[:, :, None].astype(np.float32)
    dens[50:53, 50:53] += 0.55
    img = np.power(10.0, -dens).astype(np.float32)

    calls = []
    if defect_model.defect_model_ready():
        real_pred = defect_model.predict_defect_probabilities
        monkeypatch.setattr(
            defect_model,
            "predict_defect_probabilities",
            lambda *a, **k: (calls.append(1), real_pred(*a, **k))[1],
        )
    else:
        from negpy.services.rendering import image_processor as ip_mod

        monkeypatch.setattr(ip_mod, "defect_model_ready", lambda: True)
        monkeypatch.setattr(defect_model, "_get_session", lambda: MagicMock(get_inputs=lambda: []))
        monkeypatch.setattr(defect_model, "apply_flow_structure_refiner", lambda _b, pm, **k: pm)

        def _fake_pred(inp5, *_a, **_k):
            calls.append(1)
            h, w = inp5.shape[:2]
            ps = np.zeros((h, w), np.float32)
            ph = np.zeros((h, w), np.float32)
            ps[50:53, 50:53] = 0.92
            ph[10:180, 95:98] = 0.92
            return ps, ph, ps.copy(), np.zeros((h, w, 3), np.float32)

        monkeypatch.setattr(defect_model, "predict_defect_probabilities", _fake_pred)

    proc = ImageProcessor(use_gpu=False)
    for thr in (0.50, 0.66, 0.80):
        cfg = replace(
            WorkspaceConfig(),
            retouch=RetouchConfig(dust_remove=True, dust_detector=DustDetector.ML, dust_threshold=thr, dust_hair_threshold=thr),
        )
        out, metrics = proc.run_pipeline(img, cfg, "src-ml-cache", 192.0, prefer_gpu=False)
        assert out is not None
        assert metrics["hair_inpaint_masks"]

    # Adding an exclusion stroke reuses cached ONNX probabilities as well.
    cfg_excl = replace(
        WorkspaceConfig(),
        retouch=RetouchConfig(
            dust_remove=True,
            dust_detector=DustDetector.ML,
            dust_exclusion_strokes=[([[51 / 192, 51 / 192]], 24.0)],
        ),
    )
    proc.run_pipeline(img, cfg_excl, "src-ml-cache", 192.0, prefer_gpu=False)
    assert len(calls) == 1, "ONNX inference must run once per source across threshold drags and exclusions"


def test_retouch_sidebar_switches_detector_and_prompts_download_when_missing(qapp, monkeypatch):
    from negpy.desktop.view.sidebar import retouch as retouch_mod

    controller = MagicMock()
    controller.state = AppState()
    monkeypatch.setattr(retouch_mod, "defect_model_ready", lambda: False)
    sb = RetouchSidebar(controller)

    controller.state.config = replace(
        controller.state.config,
        retouch=RetouchConfig(dust_remove=True, dust_detector=DustDetector.STANDARD),
    )
    sb.sync_ui()
    assert sb.detector_btn.currentIndex() == 0
    assert not sb.auto_size_slider.isHidden()
    assert not sb.ml_download_hint.isHidden()

    # Cancelling the download dialog keeps Standard without persisting an edit.
    monkeypatch.setattr(sb, "_prompt_model_download", lambda: False)
    sb.detector_btn.setCurrentIndex(1)
    assert sb.detector_btn.currentIndex() == 0
    controller.apply_config.assert_not_called()

    # Accepting the download dialog switches to ML and hides Size + the download hint.
    def _accept_and_ready():
        monkeypatch.setattr(retouch_mod, "defect_model_ready", lambda: True)
        return True

    monkeypatch.setattr(sb, "_prompt_model_download", _accept_and_ready)
    sb.detector_btn.setCurrentIndex(1)
    applied = controller.apply_config.call_args.args[0]
    assert applied.retouch.dust_detector == DustDetector.ML
    assert sb.auto_size_slider.isHidden()
    assert sb.ml_download_hint.isHidden()


def test_modified_dots_track_ml_detector_and_ignore_size_in_ml_mode(qapp, monkeypatch):
    from negpy.desktop.view.sidebar import controls_panel as cp_mod

    controller = FakeController(FakeRepo())
    panel = ControlsPanel(controller)
    base = WorkspaceConfig()

    monkeypatch.setattr(cp_mod, "defect_model_ready", lambda: False)
    controller.state.config = replace(base, retouch=RetouchConfig(dust_remove=True, dust_detector=DustDetector.ML, dust_size=4))
    panel._sync_modified_dots()
    assert panel.retouch_section.modified_count == 1, "missing weights fall back to Standard, so ML flag alone is not active"
    controller.state.config = replace(base, retouch=RetouchConfig(dust_remove=True, dust_detector=DustDetector.ML, dust_size=7))
    panel._sync_modified_dots()
    assert panel.retouch_section.modified_count == 2, "dust_size counts while Standard fallback is active"

    monkeypatch.setattr(cp_mod, "defect_model_ready", lambda: True)
    controller.state.config = replace(base, retouch=RetouchConfig(dust_remove=False, dust_detector=DustDetector.ML, dust_size=7))
    panel._sync_modified_dots()
    assert panel.retouch_section.modified_count == 0

    controller.state.config = replace(base, retouch=RetouchConfig(dust_remove=True, dust_detector=DustDetector.ML, dust_size=7))
    panel._sync_modified_dots()
    assert panel.retouch_section.modified_count == 2, "dust_remove + dust_detector count; dust_size is unused in ML mode"


def test_threshold_ml_masks_vetoes_chromatic_scene_peninsula_but_keeps_dark_dust_clump():
    rng = np.random.default_rng(101)
    h, w = 128, 128
    # Pale cyan-blue fabric background in optical density (`R` denser, `B` thinner)
    dens = np.broadcast_to(np.array([0.82, 0.65, 0.54], dtype=np.float32), (h, w, 3)).copy()
    dens += rng.normal(0.0, 0.005, (h, w, 3)).astype(np.float32)

    # Vertical yellow drawstring stem (`y=12..54, x=36..43`) feeding a `16x18` tassel tip (`y=54..72, x=32..48`)
    # that has slightly brighter luma (`d_lum < 0`) and strong yellow chromatic shift (`-R, +B`).
    yellow_d = np.array([0.70, 0.63, 0.72], dtype=np.float32)
    dens[12:54, 36:43] = yellow_d + rng.normal(0.0, 0.004, (42, 7, 3)).astype(np.float32)
    dens[54:72, 32:48] = yellow_d + rng.normal(0.0, 0.004, (18, 16, 3)).astype(np.float32)

    # Isolated `14x14` light-attenuating dust clump (`+0.32 D` across all channels) at `y=55..69, x=88..102`
    dens[55:69, 88:102] += 0.32
    trans = np.power(10.0, -dens).astype(np.float32)

    p_spot = np.zeros((h, w), dtype=np.float32)
    p_hair = np.zeros((h, w), dtype=np.float32)
    p_spot[54:72, 32:48] = 0.90  # False-positive spot-head activation on the yellow tassel tip
    p_spot[55:69, 88:102] = 0.90  # True-positive spot-head activation on the dark dust clump

    only_spot, m_hair = defect_model.threshold_ml_masks(p_spot, p_hair, 0.66, 0.66, trans_rgb=trans)
    assert not only_spot[54:72, 32:48].any() and not m_hair[54:72, 32:48].any(), (
        "non-attenuating chromatic tassel fed by a matching one-sided stem must be vetoed"
    )
    assert m_hair[58:66, 91:99].all(), "isolated light-blocking dust clump must still promote to PatchMatch"


def test_detect_ml_score_skips_radon_continuation_below_min_long_edge(monkeypatch):
    called = []
    monkeypatch.setattr(
        defect_model,
        "trace_ml_anchored_radon_scratches",
        lambda *a, **k: (called.append(1), np.zeros(a[2].shape, dtype=np.uint8))[1],
    )
    probs_low = (np.zeros((200, 300), np.float32), np.zeros((200, 300), np.float32), None, None)
    low_dpi = np.full((800, 1178, 3), 0.25, dtype=np.float32)
    detect_ml_score(low_dpi, 0.66, 0.66, probs=probs_low)
    assert len(called) == 0, "low-DPI (< 1600 px) frames must skip Radon scratch continuation"

    probs_hi = (np.zeros((400, 600), np.float32), np.zeros((400, 600), np.float32), None, None)
    preview_dpi = np.full((1067, 1600, 3), 0.25, dtype=np.float32)
    detect_ml_score(preview_dpi, 0.66, 0.66, probs=probs_hi)
    assert len(called) == 1, "1600 px preview and full-res frames must run Radon scratch continuation"


def test_film_mode_conditioning_and_bake_tokens_distinguish_slide_c41_and_bw(monkeypatch):
    monkeypatch.setattr(defect_model, "defect_model_ready", lambda: True)
    rng = np.random.default_rng(77)
    # C-41 orange-mask density (`D_B > D_G > D_R`)
    c41_d = np.array([0.26, 0.56, 0.88], dtype=np.float32) + rng.uniform(0.0, 0.6, (64, 64, 3)).astype(np.float32)
    # E-6 neutral-base color slide density (`D_R ≈ D_G ≈ D_B` with color chroma)
    e6_d = np.array([0.12, 0.12, 0.13], dtype=np.float32) + rng.uniform(0.0, 1.2, (64, 64, 3)).astype(np.float32)
    # Monochrome B&W density (`R == G == B`)
    bw_d = np.repeat(rng.uniform(0.15, 1.1, (64, 64, 1)).astype(np.float32), 3, axis=2)

    assert defect_model.infer_film_mode_codes(c41_d, None) == (1.0, 1.0)
    assert defect_model.infer_film_mode_codes(e6_d, None) == (-1.0, 0.0)
    assert defect_model.infer_film_mode_codes(bw_d, None) == (1.0, -1.0)
    assert defect_model.infer_film_mode_codes(c41_d, "Transparency") == (-1.0, 0.0)
    assert defect_model.infer_film_mode_codes(e6_d, "B&W Negative") == (1.0, -1.0)

    pos_slide = defect_model.build_positive_dino_frame(np.power(10.0, -e6_d), polarity_code=-1.0, out_size=64)
    assert pos_slide.shape == (3, 64, 64) and 0.0 <= float(pos_slide.min()) <= float(pos_slide.max()) <= 1.0

    ml = RetouchConfig(dust_remove=True, dust_detector=DustDetector.ML)
    assert luma_bake_token(ml, "Color Negative") != luma_bake_token(ml, "Transparency")
    assert hair_bake_token(ml, "Color Negative") != hair_bake_token(ml, "Transparency")


def test_hollow_drying_ring_stays_in_spot_mask_without_promoting_clean_center():
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
    r = np.hypot(xx - 31.5, yy - 31.5)
    ring = (r >= 13.0) & (r <= 15.2)
    p_spot = np.where(ring, np.float32(0.88), np.float32(0.0)).astype(np.float32)
    p_hair = np.zeros((64, 64), dtype=np.float32)

    only_spot, m_hair = defect_model.threshold_ml_masks(p_spot, p_hair, 0.66, 0.66)
    assert only_spot[ring].any() and not m_hair.any(), "thin hollow meniscus ring (dt <= 2.6 px) must heal via local ring support"
    assert only_spot[31, 31] == 0, "clean interior inside hollow drying ring must remain unmasked"


def test_ort_hardware_backend_selection_and_graceful_cpu_fallback(monkeypatch):
    monkeypatch.setenv("NEGPY_ORT_PROVIDER", "cpu")
    monkeypatch.setattr(defect_model, "_hw_fallback_forced", False)
    assert defect_model.active_ml_backend() == "cpu"

    skinny = np.ones((5, 8, 600), dtype=np.float32) * 0.25
    padded = defect_model._pad_chw_to_min_hw(skinny, 512, 600)
    assert padded.shape == (5, 512, 600)

    def _boom(*_args, **_kwargs):
        raise RuntimeError("simulated driver failure")

    monkeypatch.setenv("NEGPY_ORT_PROVIDER", "cuda")
    import onnxruntime as ort

    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    if not os.path.isfile(defect_model.defect_model_path()):
        monkeypatch.setattr(defect_model, "_make_cpu_session", lambda _p: MagicMock(get_inputs=lambda: []))
    monkeypatch.setattr(defect_model, "_make_hw_session", _boom)
    monkeypatch.setattr(defect_model, "_hw_sessions", {})
    assert defect_model.active_ml_backend() == "cuda"
    assert defect_model._get_hw_tile_session(512) is None
    assert defect_model.active_ml_backend() == "cpu"


def test_halo_avoid_excludes_scatter_rim_from_patchmatch_donors():
    yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
    rng = np.random.default_rng(7)
    # Horizontal scene ridge (`y=128`) with a central defect (`x=124..133`) flanked closely along the
    # ridge (`x=114` and `x=142`) by soft sub-threshold smudges (`p=0.25`), while outer ridge is clean.
    clean = np.clip(0.32 + 0.16 * np.exp(-0.5 * ((yy - 128.0) / 5.0) ** 2) + rng.normal(0.0, 0.004, (256, 256)), 0.05, 0.90)
    clean = np.repeat(clean[:, :, None], 3, axis=2).astype(np.float32)
    dmg = clean.copy()
    dmg[124:133, 124:133] = 0.04
    smudge = 0.26 * (
        np.exp(-0.5 * (((xx - 142.0) / 3.2) ** 2 + ((yy - 128.0) / 3.2) ** 2))
        + np.exp(-0.5 * (((xx - 114.0) / 3.2) ** 2 + ((yy - 128.0) / 3.2) ** 2))
    )
    dmg = np.clip(dmg - smudge[:, :, None], 0.02, 0.95).astype(np.float32)

    mask = np.zeros((128, 128), dtype=np.uint8)
    mask[62:67, 62:67] = 1
    p_spot = np.zeros((128, 128), dtype=np.float32)
    p_hair = np.zeros((128, 128), dtype=np.float32)
    p_spot[62:67, 62:67] = 0.92
    p_spot[60:69, 68:75] = 0.25
    p_spot[60:69, 54:60] = 0.25

    halo = defect_model.extract_ml_halo_avoid((p_spot, p_hair, None, None), None, mask)
    assert halo is not None and halo[64, 71] == 1 and halo[10, 10] == 0

    out_no_halo = defect_model.apply_ml_hair_heal(dmg, [mask], refine_flow=False, halo_avoid=None)
    out_with_halo = defect_model.apply_ml_hair_heal(dmg, [mask], refine_flow=False, halo_avoid=halo)

    err_no = float(np.abs(out_no_halo[124:133, 124:133] - clean[124:133, 124:133]).mean())
    err_with = float(np.abs(out_with_halo[124:133, 124:133] - clean[124:133, 124:133]).mean())
    assert err_with < err_no * 0.75, f"halo_avoid must steer PatchMatch past flanking soft smudges: {err_with:.4f} vs {err_no:.4f}"
    assert np.array_equal(out_with_halo[:16, :16], dmg[:16, :16])


def test_translucent_spot_unmix_preserves_underlying_edge_and_skips_opaque_cores():
    from negpy.features.retouch.logic import _mask_to_score, repair_ml_spots

    yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
    rng = np.random.default_rng(19)
    # Sharp diagonal micro-edge + film grain in optical density
    d_clean = 0.55 + 0.14 * np.tanh((xx - yy) * 1.2) + rng.normal(0.0, 0.012, (64, 64))
    d_clean_rgb = np.repeat(d_clean[:, :, None], 3, axis=2).astype(np.float32)

    # Translucent `0D` dust speck (`+0.16 D` Beer-Lambert veil) crossing the micro-edge at `(32, 32)`
    veil = 0.16 * np.exp(-0.5 * (((xx - 32.0) / 2.2) ** 2 + ((yy - 32.0) / 2.2) ** 2)).astype(np.float32)
    d_dmg = d_clean_rgb + veil[:, :, None]
    trans_clean = np.power(10.0, -d_clean_rgb).astype(np.float32)
    trans_dmg = np.power(10.0, -d_dmg).astype(np.float32)

    only_spot = (veil >= 0.05).astype(np.uint8)
    score = _mask_to_score(only_spot, 2.0)
    p_core_trans = np.full((64, 64), 0.12, dtype=np.float32)
    dd_pred = np.repeat(veil[:, :, None], 3, axis=2)

    # Spatial-only fill (`probs=None`) vs translucent Beer-Lambert unmix (`probs` with `p_core=0.12` + `dd_pred`)
    out_spatial = repair_ml_spots(trans_dmg, score, None, floor=False, factor=1.0)
    probs_v1 = (only_spot.astype(np.float32), np.zeros((64, 64), np.float32), None, None, p_core_trans, dd_pred)
    out_unmix = repair_ml_spots(trans_dmg, score, probs_v1, floor=False, factor=1.0)

    err_sp = float(np.abs(out_spatial[only_spot > 0] - trans_clean[only_spot > 0]).mean())
    err_un = float(np.abs(out_unmix[only_spot > 0] - trans_clean[only_spot > 0]).mean())
    assert err_un < err_sp * 0.72, f"0D Beer-Lambert unmix must preserve underlying micro-edge/grain: {err_un:.5f} vs {err_sp:.5f}"

    # Opaque core (`p_core = 0.85 >= 0.48`) must skip unmixing and match spatial fill identically
    probs_opaque = (only_spot.astype(np.float32), np.zeros((64, 64), np.float32), None, None, np.full((64, 64), 0.85, np.float32), dd_pred)
    out_opaque = repair_ml_spots(trans_dmg, score, probs_opaque, floor=False, factor=1.0)
    assert np.allclose(out_opaque, out_spatial, atol=1.0e-7)

    # Dense speck (`+0.55 D`) with low `p_core` and underestimated `dd_pred` (`+0.08 D`) must also fall back to spatial fill
    trans_dense = np.power(10.0, -(d_clean_rgb + (veil * 3.5)[:, :, None])).astype(np.float32)
    out_dense_sp = repair_ml_spots(trans_dense, score, None, floor=False, factor=1.0)
    probs_under = (
        only_spot.astype(np.float32),
        np.zeros((64, 64), np.float32),
        None,
        None,
        p_core_trans,
        np.full((64, 64, 3), 0.08, np.float32),
    )
    out_dense_un = repair_ml_spots(trans_dense, score, probs_under, floor=False, factor=1.0)
    assert np.allclose(out_dense_un[31:34, 31:34], out_dense_sp[31:34, 31:34], atol=1.0e-6)
    # Clean exterior (`score == 1.0`) stays strictly untouched
    assert np.array_equal(out_unmix[:10, :10], trans_dmg[:10, :10])


def test_six_channel_decode_and_meanflow_single_step_default():
    def _fake_v1_batch(inp_bchw: np.ndarray, stats_b811: np.ndarray, _dt=None) -> np.ndarray:
        assert stats_b811.shape == (inp_bchw.shape[0], 8, 1, 1)
        b, _, h, w = inp_bchw.shape
        out = np.zeros((b, 6, h, w), dtype=np.float32)
        out[:, 0] = 2.0
        out[:, 1] = -2.0
        out[:, 2] = 0.0
        out[:, 3:6] = 0.125
        return out

    inp5 = np.full((64, 64, 5), 0.25, dtype=np.float32)
    ps, ph, pc, dd = defect_model.predict_defect_probabilities(
        inp5,
        1.0,
        run_batch_fn=_fake_v1_batch,
        return_core=True,
        return_dd=True,
    )
    assert ps.shape == (64, 64) and ph.shape == (64, 64) and pc.shape == (64, 64)
    assert dd is not None and dd.shape == (64, 64, 3) and np.allclose(dd, 0.125, atol=1.0e-6)
    assert defect_model.flow_default_steps() == 1


def test_sprawling_branch_network_is_not_promoted_as_spot_blob():
    # A compact `24x22` flake (`<= 44 px` span) promotes to `m_hair` for PatchMatch,
    # whereas a sprawling `120x110` silhouette (`> 44 px` span) is vetoed rather than wiping out trees.
    p_spot = np.zeros((200, 200), dtype=np.float32)
    p_hair = np.zeros((200, 200), dtype=np.float32)
    p_spot[20:42, 20:44] = 0.90
    p_spot[60:170, 60:180] = 0.90

    only_spot, m_hair = defect_model.threshold_ml_masks(p_spot, p_hair, 0.66, 0.66)
    assert m_hair[28:35, 28:36].all(), "compact opaque dust flake must promote to PatchMatch"
    assert not m_hair[60:170, 60:180].any() and not only_spot[60:170, 60:180].any(), (
        "sprawling >44*scale shadow/branch silhouette must be vetoed"
    )


def test_statistical_hair_fallback_rejects_ml_vetoed_scene_twigs():
    from negpy.features.retouch.logic import compute_dust_stats

    rng = np.random.default_rng(29)
    # Bright slide snow (`D ~ 0.15`) crossed by a crisp dark twig (`+1.6 D`, 3 px wide) that `DINOv2` vetoes (`p_hair = 0.04`)
    dens = (0.15 + rng.normal(0.0, 0.006, (160, 160, 3))).astype(np.float32)
    dens[20:140, 79:82] += 1.60
    trans = np.power(10.0, -dens).astype(np.float32)
    dstats = compute_dust_stats(trans, 4)

    p_spot = np.zeros((160, 160), dtype=np.float32)
    p_hair_veto = np.full((160, 160), 0.04, dtype=np.float32)
    probs_vetoed = (p_spot, p_hair_veto, dstats, None, p_spot, None)
    _, hair_vetoed, _ = detect_ml_score(trans, 0.66, 0.66, probs=probs_vetoed)
    assert hair_vetoed is None, "statistical hair_hi must not override ML veto on dark scene twigs"

    p_hair_conf = np.zeros((160, 160), dtype=np.float32)
    p_hair_conf[20:140, 79:82] = 0.72
    probs_conf = (p_spot, p_hair_conf, dstats, None, p_spot, None)
    _, hair_conf, _ = detect_ml_score(trans, 0.66, 0.66, probs=probs_conf)
    assert hair_conf is not None and hair_conf[80, 80] > 0


class _FakeHTTPResponse:
    def __init__(self, data: bytes):
        self._buf = io.BytesIO(data)

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False


def test_download_defect_model_atomic_checksum_resume_and_cancel(tmp_path, monkeypatch):
    monkeypatch.setattr(defect_model.APP_CONFIG, "cache_dir", str(tmp_path))
    monkeypatch.delenv("NEGPY_DEFECT_MODEL_DIR", raising=False)
    monkeypatch.delenv("NEGPY_DEFECT_MODEL_PATH", raising=False)
    monkeypatch.delenv("NEGPY_DINO_MODEL_PATH", raising=False)
    monkeypatch.delenv("NEGPY_FLOW_MODEL_PATH", raising=False)

    payloads = {
        defect_model.MASK_FILE: b"mask-onnx-bytes",
        defect_model.DINO_FILE: b"dino-onnx-bytes",
        defect_model.FLOW_FILE: b"flow-onnx-bytes",
    }
    fake_assets = tuple((name, name, len(data), hashlib.sha256(data).hexdigest()) for name, data in payloads.items())
    monkeypatch.setattr(defect_model, "_ASSETS", fake_assets)
    assert not defect_model.defect_model_ready()

    # Checksum mismatch discards .part and leaves model unready.
    with (
        patch.object(urllib.request, "urlopen", return_value=_FakeHTTPResponse(b"corrupt")),
        pytest.raises(defect_model.DefectDownloadError),
    ):
        defect_model.download_defect_model()
    assert not defect_model.defect_model_ready()
    assert not any(f.endswith(".part") for f in os.listdir(defect_model._model_dir()))

    # Cancellation discards .part and leaves model unready.
    with (
        patch.object(
            urllib.request, "urlopen", side_effect=lambda req, timeout=None: _FakeHTTPResponse(payloads[req.full_url.rsplit("/", 1)[-1]])
        ),
        pytest.raises(defect_model.DefectDownloadError),
    ):
        defect_model.download_defect_model(is_cancelled=lambda: True)
    assert not defect_model.defect_model_ready()

    # Pre-existing valid first file is skipped on resume; truncated second file is re-downloaded.
    first_path = defect_model._model_path(defect_model.MASK_FILE)
    second_path = defect_model._model_path(defect_model.DINO_FILE)
    with open(first_path, "wb") as fh:
        fh.write(payloads[defect_model.MASK_FILE])
    with open(second_path, "wb") as fh:
        fh.write(b"trunc")
    assert not defect_model.defect_model_ready()
    requested: list[str] = []
    progress: list[tuple[int, int]] = []

    def _fetch(req, timeout=None):
        requested.append(req.full_url)
        name = req.full_url.rsplit("/", 1)[-1]
        return _FakeHTTPResponse(payloads[name])

    with patch.object(urllib.request, "urlopen", side_effect=_fetch):
        defect_model.download_defect_model(on_progress=lambda d, t: progress.append((d, t)))
    assert defect_model.defect_model_ready()
    assert not any(defect_model.MASK_FILE in u for u in requested)
    assert any(defect_model.DINO_FILE in u for u in requested)
    assert progress[-1][0] == progress[-1][1] == sum(len(v) for v in payloads.values())


def test_defect_download_dialog_lifecycle_and_fallback_render(qapp, monkeypatch):
    from negpy.services.rendering import image_processor as ip_mod

    started = []
    monkeypatch.setattr(dialog_module.DefectDownloadWorker, "start", lambda self: started.append(self))

    dlg = DefectDownloadDialog()
    dlg._on_progress(2 * 1_048_576, 110 * 1_048_576)
    assert "2 MB of 110 MB" in dlg.status.text()

    dlg.download_button.click()
    assert started and not dlg.download_button.isEnabled() and not dlg.bar.isHidden()

    dlg._on_failed("Download failed: offline")
    assert dlg.status.text() == "Download failed: offline" and dlg.download_button.isEnabled() and dlg.bar.isHidden()

    accepted = []
    dlg.accept = lambda: accepted.append(True)
    dlg._on_ready()
    assert accepted == [True]

    dlg._worker = MagicMock()
    dlg._worker.isRunning.return_value = True
    dlg.reject()
    dlg._worker.cancel.assert_called_once_with()
    dlg.close()

    # ImageProcessor gracefully falls back to Standard when config requests ML without downloaded weights.
    monkeypatch.setattr(ip_mod, "defect_model_ready", lambda: False)
    img = np.full((64, 64, 3), 0.35, dtype=np.float32)
    img[30:33, 30:33] = 0.02
    cfg = replace(WorkspaceConfig(), retouch=RetouchConfig(dust_remove=True, dust_detector=DustDetector.ML))
    out, _ = ImageProcessor(use_gpu=False).run_pipeline(img, cfg, "src-fallback", 64.0, prefer_gpu=False)
    assert out is not None


def test_canonical_hw_square_bucketing_high_mp_roi_transplant_and_percent_progress(monkeypatch):
    from negpy.services.rendering import image_processor as ip_mod

    # 1. Hardware backends share a single 1600x1600 square shape across 0 deg, 90 deg TTA, and >1600 tiling.
    seen_shapes: set[tuple[int, int]] = set()
    monkeypatch.setattr(defect_model, "active_ml_backend", lambda: "coreml")
    monkeypatch.setattr(defect_model, "_get_session", lambda: MagicMock(get_inputs=lambda: []))

    def _spy_hw_sess(th, tw=None):
        w = th if tw is None else tw
        seen_shapes.add((int(th), int(w)))
        return MagicMock(
            get_inputs=lambda: [],
            run=lambda _o, feed: [np.full((1, 6, feed["inp5"].shape[2], feed["inp5"].shape[3]), -5.0, dtype=np.float32)],
        )

    monkeypatch.setattr(defect_model, "_get_hw_tile_session", _spy_hw_sess)
    defect_model.predict_defect_probabilities(np.full((896, 1344, 5), 0.3, np.float32), 1.0, rot90_tta=True)
    defect_model.predict_defect_probabilities(np.full((1067, 1600, 5), 0.3, np.float32), 1.0, rot90_tta=True)
    defect_model.predict_defect_probabilities(np.full((1400, 2000, 5), 0.3, np.float32), 1.2, rot90_tta=True)
    assert seen_shapes == {(1600, 1600)}

    # 2. High-MP ROI texture transplant (> 400K px) crosses 512x512 core borders cleanly and leaves clean pixels intact.
    rng = np.random.default_rng(23)
    orig = np.clip(0.32 + rng.normal(0.0, 0.015, (768, 768, 3)), 0.05, 0.90).astype(np.float32)
    pm = orig.copy()
    pm[120:680, 510:515] = 0.32  # Smooth PatchMatch corridor straddling the x=512, y=512 tile boundaries
    tx = defect_model.transplant_clean_film_texture(orig, pm)
    assert np.array_equal(tx[:100, :100], orig[:100, :100])
    assert float(np.std(tx[200:640, 511:514])) > 0.004

    # 3. ImageProcessor emits monotonic 0-100% progress labels during ML dust removal.
    monkeypatch.setattr(ip_mod, "defect_model_ready", lambda: True)
    monkeypatch.setattr(defect_model, "defect_model_ready", lambda: True)
    monkeypatch.setattr(defect_model, "apply_flow_structure_refiner", lambda _b, p, **k: p)

    def _fake_pred(inp5, *_a, on_fraction=None, **_k):
        if on_fraction is not None:
            on_fraction(0.5)
            on_fraction(1.0)
        h, w = inp5.shape[:2]
        ps = np.zeros((h, w), np.float32)
        ph = np.zeros((h, w), np.float32)
        ps[40:43, 40:43] = 0.92
        ph[15:170, 90:92] = 0.92
        return ps, ph, ps.copy(), np.zeros((h, w, 3), np.float32)

    monkeypatch.setattr(defect_model, "predict_defect_probabilities", _fake_pred)
    steps: list[str] = []
    proc = ImageProcessor(use_gpu=False)
    proc.on_slow_step = steps.append
    frame = np.clip(0.30 + rng.normal(0.0, 0.012, (192, 192, 3)), 0.05, 0.90).astype(np.float32)
    frame[40:43, 40:43] = 0.04
    frame[15:170, 90:92] = 0.05
    cfg = replace(WorkspaceConfig(), retouch=RetouchConfig(dust_remove=True, dust_detector=DustDetector.ML))
    proc.run_pipeline(frame, cfg, "src-ml-pct", 192.0, prefer_gpu=False)
    pcts = [int(s.split("(")[1].rstrip("%)")) for s in steps]
    assert steps[0] == "repairing dust (0%)" and steps[-1] == "repairing dust (100%)"
    assert pcts == sorted(pcts)


def test_high_mp_roi_only_healing_matches_full_frame():
    import negpy_core
    from negpy.features.retouch import logic as rl

    rng = np.random.default_rng(19)
    h, w = 1800, 2400  # 4.32 MP (> 4 MP ROI threshold)
    dh, dw = 600, 800
    img = np.clip(0.32 + rng.normal(0.0, 0.015, (h, w, 3)), 0.04, 0.90).astype(np.float32)

    score_det = np.ones((dh, dw), np.float32)
    p_core = np.zeros((dh, dw), np.float32)
    dd_det = np.zeros((dh, dw, 3), np.float32)
    hair_det = np.zeros((dh, dw), np.uint8)

    # One opaque speck, one translucent speck, and one scratch
    img[596:606, 796:806] *= 0.25
    score_det[198:203, 265:270] = 0.08
    p_core[198:203, 265:270] = 0.90

    img[1196:1206, 1496:1506] *= 0.72
    score_det[398:403, 498:503] = 0.50
    p_core[398:403, 498:503] = 0.16
    dd_det[398:403, 498:503] = [0.11, 0.10, 0.09]

    img[300:1200, 1798:1803] *= 0.25
    hair_det[100:400, 599:602] = 1
    probs = (1.0 - score_det, hair_det.astype(np.float32), None, None, p_core, dd_det)

    out_rc_roi = np.asarray(rl.repair_components(img, score_det, floor=False))
    sc_full = negpy_core.resize_linear(score_det, (w, h))
    out_rc_ref = np.asarray(rl.repair_components(img, sc_full, floor=False, factor=max(h / dh, w / dw)))
    np.testing.assert_allclose(out_rc_roi, out_rc_ref, atol=1e-4)
    assert np.array_equal(out_rc_roi[:100, :100], img[:100, :100])

    out_spot_roi = rl.repair_ml_spots(img, score_det, probs, floor=False)
    assert float(out_spot_roi[1200, 1500].mean()) > float(img[1200, 1500].mean()) + 0.02
    assert not np.allclose(out_spot_roi[1196:1206, 1496:1506], out_rc_roi[1196:1206, 1496:1506])

    dirty: list[tuple[int, int, int, int]] = []
    pm = defect_model._heal_ml_strokes(out_spot_roi, defect_model.mask_to_heal_strokes(hair_det, h, w), out_dirty_boxes=dirty)
    assert dirty
    fl_ref = defect_model.apply_flow_structure_refiner(out_spot_roi, pm, dirty_boxes=None, in_place=False)
    tx_ref = defect_model.transplant_clean_film_texture(out_spot_roi, fl_ref, dirty_boxes=None, in_place=False)
    out_hair_roi = defect_model.apply_ml_hair_heal(out_spot_roi, [hair_det])
    np.testing.assert_allclose(out_hair_roi, tx_ref, atol=1e-5)
    assert np.array_equal(out_hair_roi[:100, :100], img[:100, :100])


def test_live_film_roi_excludes_opaque_holder_and_fuses_coarse_spots(monkeypatch):
    rng = np.random.default_rng(73)
    h, w = 1800, 2700
    # Cropped slide scan stays untouched `(0, h, 0, w)`
    slide = np.clip(0.04 + rng.normal(0.0, 0.004, (h, w, 3)), 0.012, 0.55).astype(np.float32)
    slide[200:1600, :] += np.linspace(0.0, 0.25, w, dtype=np.float32)[None, :, None]
    assert defect_model.detect_live_film_rois(slide) == ((0, h, 0, w), (0, h, 0, w))

    # Uniform dark synthetic buffer hits max_trim without a boundary and stays untouched
    uniform_dark = np.full((300, 400, 3), 0.001, dtype=np.float32)
    assert defect_model.detect_live_film_rois(uniform_dark) == ((0, 300, 0, 400), (0, 300, 0, 400))

    # Camera-scanned slide inside an opaque black plastic holder (`15%` left/right, `11%` top/bottom)
    mounted = slide.copy()
    my, mx = int(0.11 * h), int(0.15 * w)
    mounted[:my, :] = 0.0001
    mounted[h - my :, :] = 0.0001
    mounted[:, :mx] = 0.0001
    mounted[:, w - mx :] = 0.0001

    stats_roi, active_roi = defect_model.detect_live_film_rois(mounted)
    sy0, sy1, sx0, sx1 = stats_roi
    ay0, ay1, ax0, ax1 = active_roi
    assert sy0 >= my and sy1 <= h - my and sx0 >= mx and sx1 <= w - mx
    assert (ay1 - ay0) * (ax1 - ax0) < int(0.80 * h * w)

    inp5_m = defect_model.prepare_inp5(mounted, target_long_edge=w)
    svec_unmasked = defect_model.compute_frame_stats_vec(inp5_m, process_mode="Transparency")
    svec_live = defect_model.compute_frame_stats_vec(inp5_m, process_mode="Transparency", stats_roi=stats_roi)
    assert float(svec_live[3]) > float(svec_unmasked[3]) * 1.8

    # Exercise sub-ROI `detect_ml_score` + coarse-to-fine spot consistency at >1800 px
    class _FakeInput:
        name = "inp5"

    class _FakeSession:
        def get_inputs(self):
            return [_FakeInput()]

    calls: list[tuple[int, int]] = []

    def _fake_pred(inp_sub, *_a, return_core=False, return_dd=False, **_kw):
        sh, sw = inp_sub.shape[:2]
        calls.append((sh, sw))
        ps = np.zeros((sh, sw), np.float32)
        ph = np.zeros((sh, sw), np.float32)
        cy, cx = sh // 2, sw // 2
        if max(sh, sw) > 1800:
            # Fine pass sees exact 2px C-hook spine at sub-threshold 0.36
            ps[cy - 2 : cy + 3, cx - 1 : cx + 1] = 0.36
        else:
            # Coarse pass strongly detects the compact spot at 0.82
            ps[max(0, cy - 3) : cy + 4, max(0, cx - 3) : cx + 4] = 0.82
        if return_dd:
            return ps, ph, ps.copy(), np.zeros((sh, sw, 3), np.float32)
        return (ps, ph, ps.copy()) if return_core else (ps, ph)

    monkeypatch.setattr(defect_model, "_get_session", lambda: _FakeSession())
    monkeypatch.setattr(defect_model, "predict_defect_probabilities", _fake_pred)
    score, _, probs = detect_ml_score(mounted, 0.66, 0.66, target_long_edge=w, process_mode="Transparency")
    assert len(calls) == 2 and calls[0][1] < w, "UNet must tile strictly inside live active_roi"
    assert probs[0].shape == (h, w)
    mid_y, mid_x = (ay0 + ay1) // 2, (ax0 + ax1) // 2
    assert float(probs[0][mid_y - 3 : mid_y + 4, mid_x - 3 : mid_x + 4].max()) >= 0.54
    assert score is not None and float(score[mid_y - 3 : mid_y + 4, mid_x - 3 : mid_x + 4].min()) < 0.20

    # Multi-pixel dual-supported curved U-hook (`p_spot ~ 0.44, p_hair ~ 0.20`) promotes to `m_hair`,
    # whereas an isolated 2-pixel sub-`thr_spot` grain blip stays rejected.
    ps_hook = np.zeros((128, 128), np.float32)
    ph_hook = np.zeros((128, 128), np.float32)
    for k in range(10):
        ps_hook[40 + k, 50] = 0.43
        ph_hook[40 + k, 50] = 0.21
        ps_hook[49, 50 + k] = 0.43
        ph_hook[49, 50 + k] = 0.21
    ps_hook[90, 90:92] = 0.44
    ph_hook[90, 90:92] = 0.21
    only_s, m_h = defect_model.threshold_ml_masks(ps_hook, ph_hook, 0.66, 0.66)
    assert m_h[45, 50] == 1 and m_h[49, 55] == 1
    assert only_s[90, 90:92].sum() == 0 and m_h[90, 90:92].sum() == 0


def test_coarse_hair_ridge_projection_requires_fine_scale_confirmation():
    p_spot = np.zeros((160, 160), dtype=np.float32)
    p_hair = np.full((160, 160), 0.01, dtype=np.float32)
    p_hair_coarse = np.zeros((80, 80), dtype=np.float32)

    # Ridge A (y_coarse=20): blurry cloud wisp firing at coarse scale only (fine p_hair == 0.01) -> rejected
    p_hair_coarse[20, 12:48] = 0.86
    # Ridge B (y_coarse=56 -> y_fine ~ 112): out-of-focus fiber with fine p_hair confirmation (0.24) -> kept
    p_hair_coarse[56, 12:48] = 0.86
    p_hair[111:114, 24:96] = 0.24

    _, m_hair = defect_model.threshold_ml_masks(p_spot, p_hair, 0.66, 0.66, p_hair_coarse=p_hair_coarse)
    assert not m_hair[34:46, 20:100].any(), "coarse-only cloud ridge without fine p_hair support must be rejected"
    assert m_hair[110:115, 30:90].any(), "coarse ridge backed by fine p_hair support must project into m_hair"


def test_cached_and_uncached_ml_detection_trace_identical_radon_plane_and_preserve_halo(monkeypatch):
    from negpy.services.rendering import image_processor as ip_mod

    class _FakeInput:
        name = "inp5"

    class _FakeSession:
        def get_inputs(self):
            return [_FakeInput()]

    def _fake_pred(inp_sub, *_a, return_core=False, return_dd=False, **_kw):
        sh, sw = inp_sub.shape[:2]
        ps = np.zeros((sh, sw), np.float32)
        ph = np.zeros((sh, sw), np.float32)
        ps[20:25, 20:25] = 0.88
        ps[20:25, 26:30] = 0.25
        if return_dd:
            return ps, ph, ps.copy(), np.full((sh, sw, 3), 0.08, np.float32)
        return (ps, ph, ps.copy()) if return_core else (ps, ph)

    seen_radon_srcs: list[np.ndarray] = []

    def _spy_radon(radon_src, m_hair, *_a, **_kw):
        seen_radon_srcs.append(np.array(radon_src, copy=True))
        return np.zeros_like(m_hair)

    monkeypatch.setattr(defect_model, "_get_session", lambda: _FakeSession())
    monkeypatch.setattr(defect_model, "predict_defect_probabilities", _fake_pred)
    monkeypatch.setattr(defect_model, "trace_ml_anchored_radon_scratches", _spy_radon)
    monkeypatch.setattr(ip_mod, "defect_model_ready", lambda: True)

    big = np.full((1400, 2100, 3), 0.30, dtype=np.float32)
    _, _, probs = detect_ml_score(big, 0.66, 0.66, target_long_edge=2100)
    detect_ml_score(big, 0.66, 0.55, probs=probs, target_long_edge=2100)
    assert len(seen_radon_srcs) == 2
    assert seen_radon_srcs[0].shape[1] == defect_model.ML_COARSE_HAIR_EDGE
    assert np.array_equal(seen_radon_srcs[0], seen_radon_srcs[1]), "cached threshold runs must trace the same Radon source plane"

    proc = ImageProcessor(use_gpu=False)
    cfg = WorkspaceConfig(retouch=RetouchConfig(dust_remove=True, dust_detector=DustDetector.ML))
    proc._detect_luma(cfg, big, "src-evict")
    assert proc._ml_last_probs is not None and proc._ml_halo_avoid is not None
    proc._ml_probs_cache.clear()
    proc._detect_luma(cfg, big, "src-evict")
    assert proc._ml_last_probs is not None and proc._ml_halo_avoid is not None, "detection cache hit must retain probs and halo mask"


def test_bake_tokens_reflect_ml_readiness_and_backend_cap(monkeypatch):
    ret_ml = RetouchConfig(dust_remove=True, dust_detector=DustDetector.ML, dust_size=7)
    ret_std = RetouchConfig(dust_remove=True, dust_detector=DustDetector.STANDARD, dust_size=7)

    monkeypatch.setattr(defect_model, "defect_model_ready", lambda: False)
    assert luma_bake_token(ret_ml, "Color Negative") == luma_bake_token(ret_std, "Color Negative")
    assert hair_bake_token(ret_ml, "Color Negative") == hair_bake_token(ret_std, "Color Negative")

    monkeypatch.setattr(defect_model, "defect_model_ready", lambda: True)
    monkeypatch.setattr(defect_model, "active_ml_backend", lambda: "coreml")
    tok_hw = luma_bake_token(ret_ml, "Color Negative")
    htok_hw = hair_bake_token(ret_ml, "Color Negative")
    assert "_ml_coreml4096" in tok_hw and tok_hw != luma_bake_token(ret_std, "Color Negative")
    assert "_ml_coreml4096" in htok_hw

    monkeypatch.setattr(defect_model, "active_ml_backend", lambda: "cpu")
    tok_cpu = luma_bake_token(ret_ml, "Color Negative")
    assert "_ml_cpu2240" in tok_cpu and tok_cpu != tok_hw


def test_background_ml_thread_budget_and_busy_toast_backstop(qapp, monkeypatch):
    from negpy.desktop.controller import _BUSY_TOAST_MS, AppController

    monkeypatch.setattr(os, "cpu_count", lambda: 12)
    try:
        defect_model.set_background_ml_thread(False)
        assert defect_model._cpu_session_threads(background=defect_model.is_background_ml_thread()) == 8
        defect_model.set_background_ml_thread(True)
        assert defect_model._cpu_session_threads(background=defect_model.is_background_ml_thread()) == 3
    finally:
        defect_model.set_background_ml_thread(False)

    dummy = MagicMock()
    dummy._thumbnails_paused_for_foreground = True
    dummy._foreground_preview_generation = None
    AppController._on_render_busy(dummy, "repairing dust (50%)")
    dummy.set_status.assert_called_once_with("repairing dust (50%)", _BUSY_TOAST_MS)
    assert _BUSY_TOAST_MS >= 60000
    dummy.generate_missing_thumbnails.assert_called_once_with(reuse_stamps=True)


def test_hdr_superwhite_transmittance_and_nan_sanitization():
    rng = np.random.default_rng(13)
    # HDR / flat-fielded transmittance T ~ 2.0 (> 1.0) must not clamp below 1.0 after repair.
    hdr_clean = (2.0 + rng.normal(0.0, 0.04, (160, 160, 3))).astype(np.float32)
    hdr_dmg = hdr_clean.copy()
    hdr_dmg[75:82, 30:130] = 0.25
    mask = np.zeros((160, 160), dtype=np.uint8)
    mask[75:82, 30:130] = 1
    healed = defect_model.apply_ml_hair_heal(hdr_dmg, [mask], refine_flow=False)
    assert float(healed[77:80, 45:115].mean()) > 1.75, "T > 1.0 HDR film base must not clamp to <= 1.0"

    # Single NaN pixel must not poison frame conditioning stats or DINOv2 input.
    nan_img = hdr_clean.copy()
    nan_img[0, 0, 1] = np.nan
    nan_img[10, 10, 2] = np.inf
    inp5 = defect_model.prepare_inp5(nan_img, target_long_edge=160)
    svec = defect_model.compute_frame_stats_vec(inp5)
    pos = defect_model.build_positive_dino_frame(nan_img, polarity_code=1.0, out_size=64)
    assert np.isfinite(inp5).all() and np.isfinite(svec).all() and np.isfinite(pos).all()


def test_seeded_curved_hair_continuation_bridges_arch_and_ignores_wide_crevice():
    rng = np.random.default_rng(31)
    h, w = 220, 220
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    trans = np.clip(0.45 + rng.normal(0.0, 0.008, (h, w, 3)), 0.08, 0.95).astype(np.float32)

    # 1. Sharp 1.8-px curved U-arch hair centered at (70, 75), radius 22: only the two bottom legs have high `p_hair`.
    rr = np.hypot(xx - 70.0, yy - 75.0)
    arch = (np.abs(rr - 22.0) <= 1.1) & (yy <= 82.0)
    trans[arch] = 0.16
    p_spot = np.zeros((h, w), dtype=np.float32)
    p_hair = np.zeros((h, w), dtype=np.float32)
    p_hair[arch & (yy >= 72.0)] = 0.78
    p_hair[arch & (yy < 72.0)] = 0.03

    # 2. Soft-walled 10-px wide dark rock crevice adjacent to a small seed at y=160: wide trough must NOT flood-fill.
    crevice = np.exp(-0.5 * ((yy - 160.0) / 4.8) ** 2) * ((xx >= 50.0) & (xx <= 170.0))
    trans *= (1.0 - 0.55 * crevice[:, :, None]).astype(np.float32)
    p_hair[159:162, 52:57] = 0.75
    p_hair[156:165, 57:165] = 0.03

    _, m_hair = defect_model.threshold_ml_masks(p_spot, p_hair, 0.50, 0.50, trans_rgb=trans)
    # Top apex of the thin U-arch around (x=70, y=53) is bridged into `m_hair`:
    assert bool(m_hair[51:56, 67:74].any()), "thin U-arch apex was not reconnected from leg seeds"
    # Wide soft-walled crevice interior (x in 90..150, y in 156..165) stays untouched:
    assert int(m_hair[155:166, 95:155].sum()) == 0, "wide soft-walled crevice expanded as a hair"
