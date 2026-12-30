from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from negpy.desktop.view.canvas.widget import (
    WHEEL_ZOOM_NOTCH,
    ZOOM_MAX_PERCENT,
    ImageCanvas,
    apply_wheel_zoom_notches,
    clamp_canvas_zoom_level,
)

from negpy.kernel.system.config import APP_CONFIG


def test_clamp_canvas_zoom_level_uses_config() -> None:
    fake = SimpleNamespace(canvas_zoom_min=0.25, canvas_zoom_max=8.0)
    with patch("negpy.desktop.view.canvas.widget.APP_CONFIG", fake):
        assert clamp_canvas_zoom_level(9.0) == 8.0
        assert clamp_canvas_zoom_level(0.01) == 0.25
        assert clamp_canvas_zoom_level(2.0) == 2.0


def test_toolbar_range_matches_clamp_extremes() -> None:
    from negpy.kernel.system.config import APP_CONFIG

    zminp = int(APP_CONFIG.canvas_zoom_min * 100)
    zmaxp = int(APP_CONFIG.canvas_zoom_max * 100)
    assert clamp_canvas_zoom_level(zminp / 100.0) == APP_CONFIG.canvas_zoom_min
    assert clamp_canvas_zoom_level(zmaxp / 100.0) == APP_CONFIG.canvas_zoom_max


def test_a_large_scan_zooms_past_the_limit_to_1600_percent() -> None:
    """The limit is a multiple of the fit view, which for a 61 MP scan is less than 200%."""
    canvas = SimpleNamespace(_zoom_level_for_percent=lambda percent: percent / 23.0)
    zmax = ImageCanvas._zoom_max(canvas)
    assert zmax == ZOOM_MAX_PERCENT / 23.0 > APP_CONFIG.canvas_zoom_max
    assert clamp_canvas_zoom_level(500.0, zmax) == zmax
    assert apply_wheel_zoom_notches(400 / 23.0, -1.0, zmax) == pytest.approx(400 / 23.0 / WHEEL_ZOOM_NOTCH)
    canvas._zoom_level_for_percent = lambda _percent: None  # nothing open
    assert ImageCanvas._zoom_max(canvas) == APP_CONFIG.canvas_zoom_max
