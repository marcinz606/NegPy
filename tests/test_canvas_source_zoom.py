"""Zoom is quoted against source pixels, whatever resolution the frame rendered at."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from negpy.desktop.session import AppState
from negpy.desktop.sharp_viewer import _ENLARGED
from negpy.desktop.view.canvas.widget import ImageCanvas
from negpy.desktop.workers.render import _printed_long_edge
from negpy.infrastructure.gpu.resources import GPUTexture


class _Canvas:
    """Enough of ImageCanvas for the zoom math: the fit scale is supplied directly."""

    _source_scale = ImageCanvas._source_scale
    _photo_scale = ImageCanvas._photo_scale
    _zoom_level_for_percent = ImageCanvas._zoom_level_for_percent
    toggle_zoom_at = ImageCanvas.toggle_zoom_at
    current_zoom_percent = ImageCanvas.current_zoom_percent
    zoom_to_percent = ImageCanvas.zoom_to_percent
    zoom_to_original = ImageCanvas.zoom_to_original
    zoom_note = ImageCanvas.zoom_note

    def __init__(self, fit_scale: float, render_long_edge: int, original_res: tuple[int, int]) -> None:
        self.zoom_level = 1.0
        self.pan_offset = None
        self._fs = fit_scale
        self.photo = None
        self.film = self._last_buffer = None
        self.proof_view = SimpleNamespace(isHidden=lambda: True)
        self._zoom_glide = SimpleNamespace(stop=lambda: None)
        self.state = AppState(
            last_metrics={"render_long_edge": render_long_edge},
            original_res=original_res,
        )

    def _photo_on_canvas(self, _view):
        return self.photo

    def _fit_scale(self):
        return self._fs

    def set_zoom(self, z):
        self.zoom_level = z

    def _sync_transform(self):
        pass

    def fit_to_window(self):
        self.zoom_level = 1.0

    def _commit_anchored_zoom(self, zoom, anchor):
        self.zoom_level = zoom
        self.anchor = anchor


def test_full_res_buffer_is_one_to_one():
    c = _Canvas(fit_scale=0.25, render_long_edge=6000, original_res=(6000, 4000))
    c.zoom_to_original()
    assert round(c.zoom_level, 6) == 4.0
    assert c.current_zoom_percent() == 100


def test_downscaled_preview_still_reaches_source_pixels():
    """A preview-size buffer needs 3.75x more zoom for one scan pixel per screen pixel."""
    c = _Canvas(fit_scale=0.25, render_long_edge=1600, original_res=(6000, 4000))
    c.zoom_to_original()
    assert round(c.zoom_level, 6) == 15.0
    assert c.current_zoom_percent() == 100


def test_readout_is_invariant_to_the_buffer_swap():
    """Swapping a proxy frame for a full-res one changes neither the view nor the readout."""
    proxy = _Canvas(fit_scale=1.0, render_long_edge=1600, original_res=(6400, 4000))
    proxy.zoom_level = 2.0
    full = _Canvas(fit_scale=0.25, render_long_edge=6400, original_res=(6400, 4000))
    full.zoom_level = 2.0
    assert proxy.current_zoom_percent() == full.current_zoom_percent() == 50


def test_small_source_needs_no_correction():
    c = _Canvas(fit_scale=0.5, render_long_edge=1200, original_res=(1200, 800))
    c.zoom_to_original()
    assert round(c.zoom_level, 6) == 2.0


def test_missing_metrics_fall_back_to_buffer_pixels():
    c = _Canvas(fit_scale=0.5, render_long_edge=0, original_res=(0, 0))
    assert c._source_scale() == 1.0
    c.zoom_to_original()
    assert round(c.zoom_level, 6) == 2.0


def _note(fit_scale, render_long_edge, original_res, zoom_level, sharp_view=True, **state):
    c = _Canvas(fit_scale=fit_scale, render_long_edge=render_long_edge, original_res=original_res)
    c.zoom_level = zoom_level
    c.state.gpu_enabled = True
    for name, value in state.items():
        if name == "picture":
            c._last_buffer = value
        else:
            setattr(c.state, name, value)
    return c.zoom_note(sharp_view)


_ON_GPU = GPUTexture.__new__(GPUTexture)


@pytest.mark.parametrize(
    "state",
    [
        {"picture": np.zeros((2, 2, 3))},  # drawn on the CPU, as without a GPU or by the crop tool in Flat Scan
        {"picture": _ON_GPU, "gpu_viewport_failed": True},
        {"picture": _ON_GPU, "sharp_view": False},  # a pair, or a scan that could not be read again
        {"picture": _ON_GPU, "sharp_view": False, "preview_raw": np.zeros((4000, 5000, 3), dtype=np.uint8)},  # reduced for the GPU
    ],
)
def test_note_marks_an_upscaled_preview_at_one_to_one(state):
    assert _note(0.25, 1600, (6000, 4000), 15.0, **state) == "preview res"


def test_note_is_silent_below_one_to_one():
    """Fit view on a preview buffer says nothing, however large the display."""
    assert _note(2.0, 1600, (6000, 4000), 1.0) == ""


def test_note_is_silent_where_the_scans_own_pixels_follow():
    assert _note(0.25, 1600, (6000, 4000), 15.0, picture=_ON_GPU) == ""


def test_note_is_silent_on_a_photo_loaded_at_full_size():
    """An interactive proxy frame of a half-frame pair renders small; the settled frame does not."""
    whole = np.zeros((4000, 6000, 3), dtype=np.uint8)
    assert _note(0.25, 1600, (6000, 4000), 15.0, sharp_view=False, preview_raw=whole) == ""


@pytest.mark.parametrize("zoom, enlarged", [(1.0, False), (3.9, False), (4.0, False), (4.1, True)])
def test_a_print_is_enlarged_once_its_pixels_outgrow_those_of_the_screen(zoom, enlarged):
    c = _Canvas(fit_scale=0.25, render_long_edge=1600, original_res=(6000, 4000))
    c.zoom_level = zoom
    assert (ImageCanvas.enlargement(c) > _ENLARGED) is enlarged


@pytest.mark.parametrize(
    "source, metrics, edge",
    [
        ((1066, 1600), {}, 1600),
        ((1066, 1600), {"print_scale": 1.0}, 1600),
        ((1130, 2824), {"print_scale": 1600 / 2824}, 1600),  # a stitch
        ((1066, 1600), {"print_scale": 1500 / 1600}, 1500),  # a border
    ],
)
def test_the_zoom_is_quoted_against_what_was_printed(source, metrics, edge):
    assert _printed_long_edge(np.zeros((*source, 3), dtype=np.float32), metrics) == edge
    assert _printed_long_edge(object(), metrics) == 0


def test_one_hundred_percent_goes_by_where_the_photo_lies():
    """The small print of a crop with a border ends on pixels of its own: its size alone is up to 0.3% off."""
    c = _Canvas(fit_scale=0.9012, render_long_edge=1597, original_res=(4000, 6000))
    c.photo = (10.0, 20.0, 1441.5, 961.0)
    c.zoom_to_percent(100.0)
    assert c.zoom_level * 1441.5 == pytest.approx(6000) and c.current_zoom_percent() == 100
    c.photo = None  # a picture without a place
    c.zoom_to_percent(100.0)
    assert c.zoom_level == pytest.approx(6000 / 1597 / 0.9012)


def test_note_is_silent_when_the_source_fits_the_preview_budget():
    assert _note(0.5, 1200, (1200, 800), 2.0) == ""


def test_double_click_at_fit_goes_to_one_to_one_at_the_click():
    c = _Canvas(fit_scale=0.25, render_long_edge=6000, original_res=(6000, 4000))
    c.toggle_zoom_at("click")
    assert c.current_zoom_percent() == 100
    assert c.anchor == "click"


def test_double_click_while_zoomed_returns_to_fit():
    c = _Canvas(fit_scale=0.25, render_long_edge=6000, original_res=(6000, 4000))
    c.zoom_level = 2.5
    c.toggle_zoom_at("click")
    assert c.zoom_level == 1.0
