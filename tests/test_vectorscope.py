"""The Analysis vectorscope: polar a*b* binning on both engines, the display lookup, and the
chroma scale that is kept apart per film mode."""

import unittest
from dataclasses import replace
from unittest.mock import MagicMock

import numpy as np
import pytest

from negpy.desktop.session import AppState
from negpy.domain.models import WorkspaceConfig
from negpy.features.exposure.analysis import (
    SCOPE_CHROMA_BINS,
    SCOPE_HUE_BINS,
    scope_chroma,
    scope_radius,
    vectorscope_density,
    vectorscope_histogram,
    vectorscope_image,
)
from negpy.features.process.models import ProcessMode
from negpy.kernel.image.logic import rgb_to_lab_working, working_oetf_decode
from negpy.infrastructure.gpu.device import GPUDevice


def _scope_bins(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The NumPy polar binning vectorscope_histogram copies."""
    hue = np.floor((np.arctan2(b, a) + np.pi) / (2 * np.pi) * SCOPE_HUE_BINS).astype(np.int64) % SCOPE_HUE_BINS
    radius = scope_radius(np.hypot(a, b), log=True)
    chroma = np.clip(np.floor(radius * SCOPE_CHROMA_BINS), 0, SCOPE_CHROMA_BINS - 1).astype(np.int64)
    return hue * SCOPE_CHROMA_BINS + chroma


def test_counts_match_the_numpy_binning() -> None:
    rng = np.random.default_rng(3)
    frame = rng.random((300, 400, 3), dtype=np.float32) * 1.2 - 0.1
    frame[0, :4] = np.array([np.nan, np.inf, -np.inf, 0.5], np.float32)[:, None]
    lab = rgb_to_lab_working(working_oetf_decode(np.clip(np.nan_to_num(frame), 0.0, 1.0)))
    flat = _scope_bins(lab[..., 1].ravel().astype(np.float64), lab[..., 2].ravel().astype(np.float64))
    want = np.bincount(flat, minlength=SCOPE_HUE_BINS * SCOPE_CHROMA_BINS).reshape(SCOPE_HUE_BINS, SCOPE_CHROMA_BINS)
    assert np.abs(vectorscope_histogram(frame) - want).sum() <= 2


def test_a_gray_frame_lands_in_the_first_chroma_bin() -> None:
    counts = vectorscope_histogram(np.full((20, 30, 3), 0.5, dtype=np.float32))

    assert counts.shape == (SCOPE_HUE_BINS, SCOPE_CHROMA_BINS)
    assert counts.sum() == 600
    assert counts[:, 0].sum() == 600


def test_a_saturated_red_sits_far_out_at_the_red_hue() -> None:
    from negpy.kernel.image.logic import rgb_to_lab_working

    counts = vectorscope_histogram(np.tile(np.array([[[0.9, 0.1, 0.1]]], dtype=np.float32), (4, 4, 1)))
    hue_bin, chroma_bin = np.unravel_index(int(counts.argmax()), counts.shape)

    lab = rgb_to_lab_working(np.array([[0.9, 0.1, 0.1]], dtype=np.float32) ** 2.19921875)[0]
    expected_hue = int((np.arctan2(lab[2], lab[1]) + np.pi) / (2 * np.pi) * SCOPE_HUE_BINS)
    assert abs(int(hue_bin) - expected_hue) <= 1
    assert chroma_bin > SCOPE_CHROMA_BINS // 2


def test_the_chroma_scale_round_trips() -> None:
    for log in (False, True):
        c = np.array([0.0, 2.0, 5.0, 20.0, 60.0])
        assert np.allclose(scope_chroma(scope_radius(c, log), log), c)


def test_the_display_keeps_every_pixel_and_puts_neutral_at_the_center() -> None:
    rng = np.random.default_rng(1)
    counts = vectorscope_histogram(rng.random((80, 80, 3)).astype(np.float32))
    gray = vectorscope_histogram(np.full((10, 10, 3), 0.4, dtype=np.float32))

    for log in (False, True):
        assert abs(vectorscope_density(counts, 255, log).sum() - 6400) < 6400 * 0.03
        density = vectorscope_density(gray, 160, log)
        row, col = np.unravel_index(int(density.argmax()), density.shape)
        assert {int(row), int(col)} <= {79, 80}


def _lobe(hue_deg: float, chroma: float, count: float) -> np.ndarray:
    counts = np.zeros((SCOPE_HUE_BINS, SCOPE_CHROMA_BINS))
    hue = int((np.deg2rad(hue_deg) + np.pi) / (2 * np.pi) * SCOPE_HUE_BINS)
    counts[hue, int(scope_radius(chroma, log=True) * SCOPE_CHROMA_BINS)] = count
    return counts


def _image(counts: np.ndarray, log: bool, size: int = 256) -> np.ndarray:
    faint = np.full((size, size, 3), 100, dtype=np.uint8)
    dense = np.full((size, size, 3), 240, dtype=np.uint8)
    return vectorscope_image(counts, faint, dense, log)


def test_the_trace_has_no_steps_between_bins() -> None:
    """An even field drawn at the rim, where a bin is many display pixels wide, stays smooth."""
    counts = np.zeros((SCOPE_HUE_BINS, SCOPE_CHROMA_BINS))
    counts[:, 40:] = 1.0
    counts[90, 50] = 40.0

    for log in (False, True):
        density = vectorscope_density(counts, 512, log)
        steps = max(np.abs(np.diff(density, axis=axis)).max() for axis in (0, 1))
        assert steps < 0.25 * density.max(), f"log={log}"


def test_a_rare_color_stays_visible_beside_a_common_one() -> None:
    counts = _lobe(-110.0, 30.0, 100_000.0) + _lobe(40.0, 30.0, 500.0)

    for log in (False, True):
        alpha = _image(counts, log)[..., 3]
        common, rare = alpha[128:, :128].max(), alpha[:128, 128:].max()
        assert common == 255
        assert 60 < rare < 200, f"log={log}"


def test_denser_colors_move_to_the_dense_tint() -> None:
    counts = _lobe(-110.0, 30.0, 100_000.0) + _lobe(40.0, 30.0, 500.0)
    image = _image(counts, True).astype(float)
    tint = image[..., 0] / np.maximum(image[..., 3], 1.0) * 255.0

    assert tint[128:, :128][image[128:, :128, 3] == 255].max() > 235
    rare = image[:128, 128:, 3]
    assert tint[:128, 128:][rare == rare.max()].max() < 150


def test_the_picture_does_not_depend_on_the_photo_size() -> None:
    counts = _lobe(-110.0, 30.0, 900.0) + _lobe(40.0, 10.0, 60.0)

    assert np.abs(_image(counts, True).astype(int) - _image(counts * 64.0, True)).max() <= 1


def test_an_empty_scope_and_wrong_shapes() -> None:
    assert not _image(np.zeros((SCOPE_HUE_BINS, SCOPE_CHROMA_BINS)), True).any()
    color = np.zeros((64, 64, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        vectorscope_image(np.ones((4, 4)), color, color, True)
    with pytest.raises(ValueError):
        vectorscope_image(np.ones((SCOPE_HUE_BINS, SCOPE_CHROMA_BINS)), color, color[:32], True)
    for size in (8, 40):  # every bin is narrower than a pixel
        assert _image(np.ones((SCOPE_HUE_BINS, SCOPE_CHROMA_BINS)), False, size).any()


@unittest.skipUnless(GPUDevice.get().is_available, "GPU not available")
class TestVectorscopeParity(unittest.TestCase):
    def test_wgsl_bins_match_the_cpu(self):
        from negpy.services.rendering.image_processor import ImageProcessor

        rng = np.random.default_rng(5)
        img = rng.random((200, 300, 3)).astype(np.float32) * 0.85 + 0.05
        proc = ImageProcessor()
        cfg = WorkspaceConfig()

        cpu_out, _ = proc.run_pipeline(img, cfg, "scope|cpu", render_size_ref=300, prefer_gpu=False, readback_metrics=True)
        _gpu_out, gpu_metrics = proc.run_pipeline(img, cfg, "scope|gpu", render_size_ref=300, prefer_gpu=True, readback_metrics=True)

        gpu_scope = gpu_metrics.get("vectorscope")
        if gpu_scope is None:
            self.skipTest("render fell back to the CPU engine")
        cpu_scope = vectorscope_histogram(cpu_out)
        self.assertEqual(cpu_scope.sum(), gpu_scope.sum())
        a = cpu_scope / cpu_scope.sum()
        b = gpu_scope / gpu_scope.sum()
        self.assertLess(float(np.abs(a - b).sum()), 0.01)


def test_vectorscope_widget_paints_both_scales(qapp) -> None:
    from negpy.desktop.view.widgets.charts import VectorscopeWidget

    widget = VectorscopeWidget()
    widget.resize(200, 160)
    rng = np.random.default_rng(2)
    widget.set_data(vectorscope_histogram(rng.random((40, 40, 3)).astype(np.float32)))
    widget.grab()
    assert widget._image is not None

    widget.set_log_scale(True)
    assert widget._image is None
    widget.grab()
    widget.set_data(None)
    widget.grab()


def _scope_picture(counts: np.ndarray, log: bool = True) -> tuple[np.ndarray, float]:
    """(H, W, RGB) of a 300 x 300 scope, and its rim radius."""
    from PyQt6.QtGui import QImage

    from negpy.desktop.view.widgets.charts import VectorscopeWidget

    widget = VectorscopeWidget()
    widget.resize(300, 300)
    widget.set_log_scale(log)
    widget.set_data(counts)
    image = widget.grab().toImage().convertToFormat(QImage.Format.Format_RGB888)
    data = image.constBits()
    data.setsize(image.sizeInBytes())
    rows = np.frombuffer(data, np.uint8).reshape(image.height(), image.bytesPerLine())
    pixels = rows[:, : image.width() * 3].reshape(image.height(), image.width(), 3)
    scale = image.width() // 300
    return pixels[::scale, ::scale].astype(int), (300 - widget._LABEL_ROOM) / 2.0


def test_a_neutral_print_is_a_gray_dot_and_a_toner_shows_its_hue(qapp) -> None:
    gray, _rim = _scope_picture(vectorscope_histogram(np.full((50, 50, 3), 0.5, dtype=np.float32)))
    core = gray[145:155, 145:155].reshape(-1, 3)
    brightest = core[core.sum(axis=1).argmax()]
    assert brightest.min() > 180
    assert np.ptp(brightest) < 12

    toned, rim = _scope_picture(_lobe(70.0, 8.0, 5000.0))
    r = float(scope_radius(8.0, True)) * rim
    x, y = int(150 + r * np.cos(np.deg2rad(70.0))), int(150 - r * np.sin(np.deg2rad(70.0)))
    red, _green, blue = toned[y - 2 : y + 3, x - 2 : x + 3].reshape(-1, 3).max(axis=0)
    assert red > 200 and red - blue > 60


def test_each_lobe_is_drawn_in_its_own_hue(qapp) -> None:
    """The trace's bytes reach Qt in its channel order."""
    for hue, channel in ((40.0, 0), (136.0, 1), (-60.0, 2)):
        pixels, rim = _scope_picture(_lobe(hue, 30.0, 5000.0))
        r = float(scope_radius(30.0, True)) * rim
        x, y = int(150 + r * np.cos(np.deg2rad(hue))), int(150 - r * np.sin(np.deg2rad(hue)))
        assert int(pixels[y, x].argmax()) == channel, f"hue {hue}: {pixels[y, x]}"


def test_the_trace_colors_keep_their_hue(qapp) -> None:
    """A bright tint past the gamut must not turn a sky blue into cyan."""
    from negpy.desktop.view.widgets.charts import VectorscopeWidget

    widget = VectorscopeWidget()
    u = (np.arange(widget._SIZE) + 0.5) / widget._SIZE * 2.0 - 1.0
    x, y = np.meshgrid(u, u[::-1])
    colored = (np.hypot(x, y) > 0.1) & (np.hypot(x, y) < 1.0)

    for log in (False, True):
        widget.set_log_scale(log)
        for bgr in widget._trace_colors():
            lab = rgb_to_lab_working(working_oetf_decode(np.ascontiguousarray(bgr[..., ::-1], dtype=np.float32) / 255.0))
            turn = np.angle(np.exp(1j * (np.arctan2(lab[..., 2], lab[..., 1]) - np.arctan2(y, x))))
            assert np.rad2deg(np.abs(turn[colored]).max()) < 8.0


def test_a_ring_value_reads_over_a_bright_trace(qapp) -> None:
    """The value 20 lies between green and cyan. A trace under it stays dark behind the figures only."""
    counts = np.zeros((SCOPE_HUE_BINS, SCOPE_CHROMA_BINS))
    counts[165:180] = 1.0
    counts[:3] = 1.0
    pixels, rim = _scope_picture(counts)
    r = float(scope_radius(20.0, True)) * rim
    x, y = int(150 + r * np.cos(np.deg2rad(170.0))), int(150 - r * np.sin(np.deg2rad(170.0)))
    label = pixels[y - 6 : y + 7, x - 9 : x + 10].sum(axis=2)
    beside = pixels[y - 6 : y + 7, x + 14 : x + 20].sum(axis=2)

    assert label.min() < 150 < 450 < label.max()
    assert beside.min() > 250


def _panel(view: str, mode: ProcessMode, saved: dict) -> MagicMock:
    from negpy.desktop.view.sidebar.right_panel import RightPanel

    panel = MagicMock()
    panel.view_btn.currentData.return_value = view
    panel.controller.state = AppState(config=replace(WorkspaceConfig(), process=replace(WorkspaceConfig().process, process_mode=mode)))
    panel.controller.session.repo.get_global_setting.side_effect = lambda key, default=None: saved.get(key, default)
    panel._scope_scale_key = lambda: RightPanel._scope_scale_key(panel)
    panel._scope_log = lambda: RightPanel._scope_log(panel)
    return panel


def test_the_vectorscope_scale_defaults_to_log_for_bw_and_lin_for_color() -> None:
    from negpy.desktop.view.sidebar.right_panel import RightPanel

    bw = _panel("vectorscope", ProcessMode.BW, {"histogram_log_scale": False})
    RightPanel._sync_scale_btn(bw)
    bw.scale_btn.setChecked.assert_called_once_with(True)
    bw.vectorscope_widget.set_log_scale.assert_called_once_with(True)

    color = _panel("vectorscope", ProcessMode.C41, {"histogram_log_scale": True})
    RightPanel._sync_scale_btn(color)
    color.scale_btn.setChecked.assert_called_once_with(False)

    curve = _panel("curve", ProcessMode.BW, {"histogram_log_scale": False})
    RightPanel._sync_scale_btn(curve)
    curve.scale_btn.setChecked.assert_called_once_with(False)


def test_log_on_the_vectorscope_saves_the_film_modes_own_scale() -> None:
    from negpy.desktop.view.sidebar.right_panel import RightPanel

    panel = _panel("vectorscope", ProcessMode.BW, {})

    RightPanel._on_histogram_scale(panel, False)

    panel.controller.session.repo.save_global_setting.assert_called_once_with("vectorscope_log_bw", False)
    panel.vectorscope_widget.set_log_scale.assert_called_once_with(False)
    panel.curve_widget.set_log_scale.assert_not_called()


def _scope_pixels(widget) -> np.ndarray:
    from PyQt6.QtGui import QImage

    image = widget.grab().toImage().convertToFormat(QImage.Format.Format_RGB32)
    bits = image.constBits()
    bits.setsize(image.sizeInBytes())
    return np.frombuffer(bits, np.uint8).reshape(image.height(), -1).copy()


def test_a_kept_backdrop_never_shows_an_older_scope(qapp) -> None:
    """The rings and their values are kept between paints, so each change must look as on a new widget."""
    from negpy.desktop.view.widgets.charts import VectorscopeWidget

    first, second = (np.zeros((SCOPE_HUE_BINS, SCOPE_CHROMA_BINS)) for _ in range(2))
    first[20:40, 5:40] = 90.0
    second[100:130, 10:60] = 40.0
    states = [((300, 260), False, first), ((300, 260), False, second), ((300, 260), True, second), ((420, 200), True, second)]
    states += [((420, 200), True, None), ((300, 260), False, first)]

    def paint(widget, size, log, counts) -> np.ndarray:
        widget.resize(*size)
        widget.set_log_scale(log)
        widget.set_data(counts)
        return _scope_pixels(widget)

    # On Linux, Qt moves a figure's outline by up to 1/64 px when it first draws the figure at a new
    # quarter of a pixel. With every ring value drawn once before, the pictures below can be compared exactly.
    for state in states:
        paint(VectorscopeWidget(), *state)
    used = VectorscopeWidget()
    for state in states:
        assert np.array_equal(paint(used, *state), paint(VectorscopeWidget(), *state)), state[:2]


def test_an_update_draws_the_rings_and_their_values_once(qapp, monkeypatch) -> None:
    from negpy.desktop.view.widgets import charts

    drawn = []
    layers, value = charts.VectorscopeWidget._draw_backdrop_layers, charts._draw_edged_text
    monkeypatch.setattr(charts.VectorscopeWidget, "_draw_backdrop_layers", lambda *a: (drawn.append("rings"), layers(*a)))
    monkeypatch.setattr(charts, "_draw_edged_text", lambda *a: (drawn.append(a[2]), value(*a)))
    widget = charts.VectorscopeWidget()
    widget.resize(300, 260)
    pictures = []
    for hue in (20, 90, 150):
        counts = np.zeros((SCOPE_HUE_BINS, SCOPE_CHROMA_BINS))
        counts[hue, 10:50] = 100.0
        widget.set_data(counts)
        pictures.append(_scope_pixels(widget))
    assert drawn == ["rings", "20", "40"]
    assert not np.array_equal(pictures[0], pictures[1]) and not np.array_equal(pictures[1], pictures[2])


def test_the_photo_behind_the_plate_is_not_kept(qapp) -> None:
    """On the canvas the photo shows through the scope, and it changes while the scope stays."""
    from PyQt6.QtWidgets import QWidget

    from negpy.desktop.view.widgets.charts import ON_PLATE, VectorscopeWidget

    photo = QWidget()
    photo.resize(300, 260)
    scope = VectorscopeWidget(photo)
    scope.setProperty(ON_PLATE, True)
    scope.setGeometry(photo.rect())
    shown = []
    for color in ("#204060", "#a08040"):
        photo.setStyleSheet(f"background: {color}")
        shown.append(_scope_pixels(photo)[5, 40:43])
    assert not np.array_equal(*shown)
