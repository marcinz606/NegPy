from dataclasses import replace

import numpy as np
import pytest

from negpy.desktop.session import AppState
from negpy.desktop.view.canvas.overlay import feathered_mask_image, tone_weight
from negpy.features.local.logic import rasterise
from negpy.features.local.models import MaskShape
from negpy.features.process.models import ProcessMode
from PyQt6.QtGui import QColor, QImage

DODGE = QColor(232, 200, 74)
SQUARE = [(20.0, 20.0), (80.0, 20.0), (80.0, 80.0), (20.0, 80.0)]
W = H = 100


def _to_array(img: QImage) -> np.ndarray:
    bits = img.bits()
    bits.setsize(img.sizeInBytes())
    # Copy the data. The view points to Qt memory that the QImage releases.
    return np.frombuffer(bits, np.uint8).reshape(img.height(), img.bytesPerLine() // 4, 4)[:, : img.width()].copy()


def _tint(shape: MaskShape = MaskShape.POLYGON, pts=None, sigma: float = 6.0, invert: bool = False) -> np.ndarray:
    img = feathered_mask_image(shape, pts or SQUARE, W, H, sigma_px=sigma, color=DODGE, max_alpha=70, invert=invert)
    return _to_array(img)


def test_interior_fully_tinted():
    center = _tint()[50, 50]
    assert center[3] == 70
    expected = [int(c * 70 / 255) for c in (DODGE.red(), DODGE.green(), DODGE.blue())]
    assert list(center[:3]) == expected


def test_edge_is_feathered():
    alpha = _tint()[..., 3]
    # The smooth outline goes out past its control points. The edge is near x=12.
    inside, edge, outside = int(alpha[50, 30]), int(alpha[50, 12]), int(alpha[50, 0])
    assert inside > edge > outside
    assert abs(edge - 35) <= 10


def test_zero_sigma_hard_edge():
    alpha = _tint(sigma=0.0)[..., 3]
    assert alpha[50, 50] == 70
    assert alpha[50, 5] == 0


def test_invert_tints_outside_instead():
    alpha = _tint(sigma=0.0, invert=True)[..., 3]
    assert alpha[50, 50] == 0
    assert alpha[50, 5] == 70


def test_oval_tint_is_round():
    # Centre and both axis ends. The area in the axes is tinted, the box corner is not.
    alpha = _tint(MaskShape.OVAL, [(50.0, 50.0), (90.0, 50.0), (50.0, 90.0)], sigma=0.0)[..., 3]
    assert alpha[50, 85] == 70
    assert alpha[85, 85] == 0


def test_gradient_tint_ramps_along_its_axis():
    alpha = _tint(MaskShape.GRADIENT, [(20.0, 50.0), (80.0, 50.0)], sigma=0.0)[..., 3]
    assert alpha[50, 10] == 70  # behind the full-exposure edge
    assert alpha[50, 90] == 0  # past the fade-out edge
    assert 20 < int(alpha[50, 50]) < 50


def test_parity_with_pipeline_rasteriser():
    sigma = 4.0
    alpha = _tint(sigma=sigma)[..., 3]
    norm = [(x / W, y / H) for x, y in SQUARE]
    expected = (rasterise(MaskShape.POLYGON, norm, H, W, sigma) * 70).astype(np.uint8)
    assert np.array_equal(alpha, expected)


# Three masks in a 100x100 view: the one being edited, one crossing it, and one clear of
# both. Each is quoted by the centre pixel that only its own tint reaches.
_SELECTED = [(10.0, 10.0), (45.0, 10.0), (45.0, 45.0), (10.0, 45.0)]
_CROSSING = [(35.0, 35.0), (75.0, 35.0), (75.0, 75.0), (35.0, 75.0)]
_CLEAR = [(75.0, 5.0), (95.0, 5.0), (95.0, 25.0), (75.0, 25.0)]
_CENTRES = {"selected": (20, 20), "crossing": (65, 65), "clear": (85, 15)}


def _overlay_with_three_masks():
    """A 100x100 view with mask 0 selected, ready for _draw_local_masks."""
    from PyQt6.QtCore import QRectF
    from negpy.desktop.view.canvas.overlay import CanvasOverlay
    from negpy.features.local.models import LocalAdjustmentsConfig, LocalMask
    from negpy.services.view.coordinate_mapping import CoordinateMapping

    overlay = CanvasOverlay(AppState())
    overlay._view_rect = QRectF(0, 0, W, H)
    overlay.state.last_metrics["uv_grid"] = CoordinateMapping.create_uv_grid(W, H, 0, 0.0)
    overlay.state.local_selected_mask = 0
    masks = tuple(LocalMask(vertices=tuple((x / W, y / H) for x, y in pts), stops=-1.0) for pts in (_SELECTED, _CROSSING, _CLEAR))
    overlay.state.config = replace(overlay.state.config, local=LocalAdjustmentsConfig(masks=masks))
    return overlay


def _tint_alphas(overlay) -> dict:
    """The alpha each mask's tint puts at its own centre, clear of every outline."""
    from PyQt6.QtGui import QPainter

    img = QImage(W, H, QImage.Format.Format_ARGB32)
    img.fill(0)
    painter = QPainter(img)
    overlay._draw_local_masks(painter)
    painter.end()
    painted = _to_array(img)
    return {name: int(painted[y, x][3]) for name, (x, y) in _CENTRES.items()}


def test_every_mask_is_tinted_when_idle(qapp):
    assert all(a > 0 for a in _tint_alphas(_overlay_with_three_masks()).values())


def test_every_mask_is_tinted_on_a_slide_too(qapp):
    overlay = _overlay_with_three_masks()
    cfg = overlay.state.config
    overlay.state.config = replace(cfg, process=replace(cfg.process, process_mode=ProcessMode.E6))
    assert all(a > 0 for a in _tint_alphas(overlay).values())


def test_slider_drag_holds_off_the_selected_tint_and_the_ones_it_crosses(qapp):
    overlay = _overlay_with_three_masks()
    overlay.set_local_slider_drag(True)
    during = _tint_alphas(overlay)

    assert during["selected"] == 0
    assert during["crossing"] == 0
    assert during["clear"] > 0  # nowhere near the area being judged

    overlay.set_local_slider_drag(False)
    assert all(a > 0 for a in _tint_alphas(overlay).values())


def test_a_vertex_drag_holds_off_the_crossing_tint_too(qapp):
    """The selected mask's own fill already sits out a vertex drag; its neighbour joins it."""
    from PyQt6.QtCore import QPointF

    overlay = _overlay_with_three_masks()
    overlay._local_mask_screen_ctrl = [[QPointF(x, y) for x, y in _SELECTED]]
    assert overlay._try_start_vertex_edit(QPointF(10, 10)) is True

    during = _tint_alphas(overlay)
    assert during["selected"] == 0 and during["crossing"] == 0
    assert during["clear"] > 0

    overlay._end_local_edit()
    assert all(a > 0 for a in _tint_alphas(overlay).values())


def test_a_tone_weight_scales_the_tint():
    weight = np.ones((H, W), dtype=np.float32)
    weight[:, 50:] = 0.0
    img = feathered_mask_image(MaskShape.POLYGON, SQUARE, W, H, sigma_px=0.0, color=DODGE, max_alpha=70, weight=weight)
    alpha = _to_array(img)[..., 3]
    assert alpha[50, 30] == 70
    assert alpha[50, 70] == 0


def test_the_tone_weight_keys_the_tone_under_each_pixel():
    """Left half light (0.2), right half dark (0.9); Highlights edges 0 at 0.6, 1 at 0.4."""
    lum = np.full((10, 20), 0.9, dtype=np.float32)
    lum[:, :10] = 0.2
    u = (np.arange(4) + 0.5) / 4
    v = np.array([0.5])
    np.testing.assert_array_equal(tone_weight(lum, (0.6, 0.4), u, v, roi=None, crop_full=False), [[1.0, 1.0, 0.0, 0.0]])


def test_the_tone_weight_reads_through_the_crop():
    lum = np.full((10, 20), 0.9, dtype=np.float32)
    lum[:, :10] = 0.2
    u = (np.arange(4) + 0.5) / 4
    v = np.array([0.5])
    # (y1, y2, x1, x2): the right half only, so every tint pixel sits on the dark tone.
    np.testing.assert_array_equal(tone_weight(lum, (0.6, 0.4), u, v, roi=(0, 10, 10, 20), crop_full=False), [[0.0] * 4])
    np.testing.assert_array_equal(tone_weight(lum, (0.6, 0.4), u, v, roi=(0, 10, 10, 20), crop_full=True), [[1.0, 1.0, 0.0, 0.0]])


def test_the_tone_weight_is_zero_off_the_frame():
    lum = np.full((10, 20), 0.2, dtype=np.float32)
    w = tone_weight(lum, (0.6, 0.4), np.array([-0.1, 0.5, 1.2]), np.array([0.5]), roi=None, crop_full=False)
    np.testing.assert_array_equal(w, [[0.0, 1.0, 0.0]])


@pytest.mark.parametrize(
    "process_mode, changes, exposure",
    [
        (ProcessMode.E6, {"slide_bw": True}, {}),
        (ProcessMode.E6, {}, {}),
        (ProcessMode.E6, {"positive_source": True}, {"density": 1.2}),
        (ProcessMode.E6, {}, {"auto_exposure": True, "auto_normalize_contrast": True}),
        (ProcessMode.BW, {}, {}),
    ],
)
def test_the_tint_marks_the_tones_the_render_burns(qapp, process_mode, changes, exposure):
    """The same curve, metered values and B&W filter decide both, so the tint names no tone the burn leaves alone."""
    from negpy.features.exposure.models import BwFilter
    from negpy.features.local.models import LocalAdjustmentsConfig, LocalMask, MaskKey
    from tests.test_transparency_transfer import _e6_config, _run_stages

    cfg = _e6_config()
    process = replace(cfg.process, process_mode=process_mode, source_color=True, **changes)
    cfg = replace(cfg, process=process, exposure=replace(cfg.exposure, bw_filter=BwFilter.RED_25, **exposure))
    grays = np.geomspace(0.004, 0.9, 60)
    colors = [(0.08, 0.2, 0.04), (0.5, 0.05, 0.05), (0.12, 0.28, 0.62), (0.3, 0.25, 0.1), *((g, g, g) for g in grays)]
    img = np.ascontiguousarray(np.repeat(np.array(colors, dtype=np.float32)[None], 8, axis=0))
    mask = LocalMask(vertices=((-1, -1), (2, -1), (2, 2), (-1, 2)), feather=0.0, stops=1.0, key=MaskKey.HIGHLIGHTS, key_zone=5.0)
    plain, ctx = _run_stages(img, cfg, cam_xyz=None)
    burned = _run_stages(img, replace(cfg, local=LocalAdjustmentsConfig(masks=(mask,))), cam_xyz=None)[0]

    overlay = _overlay_with_three_masks()
    overlay.state.config = cfg
    _key, build = overlay._tone_tint(mask, {**ctx.metrics, "render_serial": 1}, 0.0, 0.0, W, H)
    weight = build(len(colors), 1)[0]
    moved = np.abs(burned - plain)[4].max(axis=-1) > 1e-5
    assert moved[weight > 0.01].all() and not moved[weight == 0.0].any()
    assert moved.any() and not moved.all()


def test_the_tint_reads_color_and_gray_scans_without_a_filter(qapp):
    from negpy.features.exposure.bw_filter import collapse_weights
    from negpy.features.exposure.models import BwFilter
    from negpy.kernel.image.logic import LUMA_B, LUMA_G, LUMA_R

    luma = (LUMA_R, LUMA_G, LUMA_B)
    gray = collapse_weights(replace(AppState().config.process, process_mode=ProcessMode.BW, source_color=False), AppState().config.exposure)

    values = np.array([0.1, 0.5, 0.9], dtype=np.float32)
    metrics = {"normalized_log": values[None, None], "render_serial": 1}
    overlay = _overlay_with_three_masks()
    cfg = overlay.state.config
    for mode, source_color, weights in ((ProcessMode.C41, True, luma), (ProcessMode.E6, True, luma), (ProcessMode.BW, False, gray)):
        process = replace(cfg.process, process_mode=mode, source_color=source_color)
        overlay.state.config = replace(cfg, process=process, exposure=replace(cfg.exposure, bw_filter=BwFilter.RED_25))
        overlay._tone_luma_cache = None
        assert float(overlay._tone_luma(metrics)[0, 0]) == pytest.approx(float(values @ weights), abs=1e-6), mode


def test_another_bw_filter_reads_the_tint_again(qapp):
    from negpy.features.exposure.models import BwFilter

    overlay = _overlay_with_three_masks()
    cfg = overlay.state.config
    metrics = {"normalized_log": np.array([[[0.1, 0.5, 0.9]]], dtype=np.float32), "render_serial": 1}
    seen = []
    for bw_filter in (BwFilter.NONE, BwFilter.RED_25):
        process = replace(cfg.process, process_mode=ProcessMode.BW, source_color=True)
        overlay.state.config = replace(cfg, process=process, exposure=replace(cfg.exposure, bw_filter=bw_filter))
        seen.append(float(overlay._tone_luma(metrics)[0, 0]))
    assert seen[0] != pytest.approx(seen[1], abs=0.05)
