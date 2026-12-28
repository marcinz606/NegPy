"""The Curve chart's Negative, Print and Both views: each puts a histogram on the axis of the
strip below it, the step wedge for the negative and the zone strip for the print."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from negpy.desktop.view.sidebar.right_panel import RightPanel
from negpy.desktop.view.widgets.charts import CURVE_VIEWS, PhotometricCurveWidget, StepWedgeWidget
from negpy.features.exposure.analysis import OUTPUT_HIST_BINS, ZONE_COUNT, encoded_of_zone


def test_print_tones_run_black_to_white_on_the_zone_scale() -> None:
    assert PhotometricCurveWidget._zone_x(0.0) == pytest.approx(0.0)
    assert PhotometricCurveWidget._zone_x(1.0) == pytest.approx(1.0)
    for zone in range(ZONE_COUNT + 1):
        assert PhotometricCurveWidget._zone_x(encoded_of_zone(zone)) == pytest.approx(zone / ZONE_COUNT)


def test_the_zone_strip_is_to_scale_with_half_cells_at_the_ends(qapp) -> None:
    from negpy.desktop.view.widgets.charts import ZoneStripWidget

    strip = ZoneStripWidget()
    strip.resize(200, 26)
    bounds = strip._cell_bounds()
    assert bounds[0] == (0, 10) and bounds[5] == (90, 110) and bounds[-1] == (190, 200)
    assert all(a[1] == b[0] for a, b in zip(bounds, bounds[1:]))
    assert [strip._cell_at(x) for x in (0, 9, 11, 100, 191, 199)] == [0, 0, 1, 5, 10, 10]


def test_the_zone_strip_insets_to_the_chart_axis(qapp) -> None:
    from negpy.desktop.view.widgets.charts import ZoneStripWidget

    strip = ZoneStripWidget()
    strip.resize(1200, 26)
    strip.set_axis((-0.1, 1.1))
    bounds = strip._cell_bounds()
    assert bounds[0][0] == 100 and bounds[-1][1] == 1100
    assert strip._cell_at(600) == 5 and strip._cell_at(10) == 0 and strip._cell_at(1190) == 10


def test_a_peek_draws_the_negative_view(qapp) -> None:
    widget = PhotometricCurveWidget()
    widget.set_view("print")
    assert widget.view() == "print"
    widget.set_show_print(False)
    assert widget.view() == "negative"
    widget.set_view("nonsense")
    widget.set_show_print(True)
    assert widget.view() == "both"


def test_the_flat_master_draws_the_negative_view_with_its_curve(qapp) -> None:
    from negpy.domain.models import WorkspaceConfig

    widget = PhotometricCurveWidget()
    widget.set_view("print")
    params = WorkspaceConfig().exposure
    widget.update_curve(params, slope=0.5, pivot=0.2, flat=True)
    assert widget.view() == "negative"
    assert widget.curves()[0]
    widget.update_curve(params)
    assert widget.view() == "print"


@pytest.mark.parametrize("view", CURVE_VIEWS)
def test_every_view_paints(qapp, view) -> None:
    widget = PhotometricCurveWidget()
    widget.resize(220, 120)
    widget._curve_pts = [(0.0, 0.0), (1.0, 1.0)]
    bins = np.zeros((4, OUTPUT_HIST_BINS))
    bins[:, 10] = 5.0
    widget.set_output_histogram(bins)
    widget.set_usable_span((6, 20), 21)
    widget.set_view(view)
    assert not widget.grab().isNull()


def test_the_usable_span_is_on_the_wedge_steps() -> None:
    widget = PhotometricCurveWidget()
    widget.set_usable_span((6, 20), 21)
    assert widget._usable_x == pytest.approx((0.3, 1.0))
    widget.set_usable_span(None, 21)
    assert widget._usable_x is None


def test_the_wedge_steps_sit_under_the_chart_axis(qapp) -> None:
    wedge = StepWedgeWidget()
    wedge.resize(1200, 26)
    wedge.update_data(np.linspace(0.0, 1.0, 21), 0.08, "sRGB")
    wedge.set_axis((-0.1, 1.1))
    assert wedge._plot_to_x(0.0, 21) == pytest.approx(100.0)
    assert wedge._plot_to_x(1.0, 21) == pytest.approx(1100.0)
    bounds = wedge._patch_bounds()
    # Half a step past steps 0 and 20: plot x -0.025 and 1.025.
    assert bounds[0][0] == 75 and bounds[-1][1] == 1125
    from PyQt6.QtGui import QColor

    from negpy.desktop.view.styles.theme import THEME

    image = wedge.grab().toImage()
    assert image.pixel(40, 13) == QColor(THEME.bg_well).rgb() and image.pixel(1160, 13) == QColor(THEME.bg_well).rgb()
    assert all(a[1] == b[0] for a, b in zip(bounds, bounds[1:]))
    for i, (x0, x1) in enumerate(bounds):
        assert x0 <= wedge._plot_to_x(i / 20, 21) <= x1


def _panel(view: str, sub: str) -> MagicMock:
    panel = MagicMock()
    panel.view_btn.currentData.return_value = view
    panel.curve_view_btn.currentData.return_value = sub
    panel._wedge_available = True
    panel._zones_available = True
    return panel


@pytest.mark.parametrize(
    ("view", "sub", "wedge", "zones"),
    [
        ("curve", "negative", True, False),
        ("curve", "print", False, True),
        ("curve", "both", True, True),
        ("waveform", "negative", True, True),
    ],
)
def test_the_curve_view_picks_the_strip_on_its_axis(view, sub, wedge, zones) -> None:
    panel = _panel(view, sub)
    RightPanel._sync_curve_view(panel)
    panel.step_wedge.setVisible.assert_called_once_with(wedge)
    panel.zone_strip.setVisible.assert_called_once_with(zones)
    inset = view == "curve" and sub == "both"
    panel.zone_strip.set_axis.assert_called_once_with((PhotometricCurveWidget._X_MIN, PhotometricCurveWidget._X_MAX) if inset else None)
    panel.curve_view_btn.setVisible.assert_called_once_with(view == "curve")


def test_the_inset_zone_strip_shows_where_the_scale_ends(qapp) -> None:
    from PyQt6.QtGui import QColor

    from negpy.desktop.view.styles.theme import THEME
    from negpy.desktop.view.widgets.charts import ZoneStripWidget

    strip = ZoneStripWidget()
    strip.resize(1200, 26)
    strip.update_data(np.zeros(11))
    strip.set_axis((-0.1, 1.1))
    image = strip.grab().toImage()
    well, cell = QColor(THEME.bg_well).rgb(), QColor(THEME.bg_inset).rgb()
    assert image.pixel(50, 13) == well and image.pixel(1150, 13) == well
    assert image.pixel(102, 2) == cell and image.pixel(1098, 2) == cell


def test_a_click_in_the_inset_margin_picks_no_zone(qapp) -> None:
    from PyQt6.QtCore import QEvent, QPointF, Qt
    from PyQt6.QtGui import QMouseEvent

    from negpy.desktop.view.widgets.charts import ZoneStripWidget

    strip = ZoneStripWidget()
    strip.resize(1200, 26)
    strip.update_data(np.full(11, 0.1))
    strip.set_axis((-0.1, 1.1))

    def press(x: float) -> None:
        strip.mousePressEvent(
            QMouseEvent(
                QEvent.Type.MouseButtonPress,
                QPointF(x, 12.0),
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
        )

    press(40.0)
    assert strip._pending is None
    press(105.0)
    assert strip._pending == 0


def test_the_negative_view_drops_a_waiting_zone_pick() -> None:
    panel = _panel("curve", "negative")
    panel.controller.state.zone_arm_target = 3.0
    RightPanel._sync_curve_view(panel)
    panel.controller.disarm_zone_target.assert_called_once()
    panel = _panel("curve", "print")
    panel.controller.state.zone_arm_target = 3.0
    RightPanel._sync_curve_view(panel)
    panel.controller.disarm_zone_target.assert_not_called()


def test_the_curve_view_key_shows_the_curve_chart_first() -> None:
    panel = _panel("waveform", "both")
    RightPanel.cycle_curve_view(panel)
    panel.set_analysis_view.assert_called_once_with("curve")
    panel = _panel("curve", "both")
    panel.curve_view_btn.currentIndex.return_value = 2
    panel.curve_view_btn.count.return_value = 3
    RightPanel.cycle_curve_view(panel)
    panel.curve_view_btn.setCurrentIndex.assert_called_once_with(0)


def test_zone_strip_numerals_flip_to_keep_contrast_above_4_5(qapp) -> None:
    from negpy.desktop.view.widgets.charts import ZoneStripWidget

    def rel_luma(c) -> float:
        vals = [c.redF(), c.greenF(), c.blueF()]
        lin = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in vals]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    def contrast(a, b) -> float:
        la, lb = sorted((rel_luma(a), rel_luma(b)))
        return (lb + 0.05) / (la + 0.05)

    from PyQt6.QtGui import QImage

    strip = ZoneStripWidget()
    strip.resize(440, 26)
    for occ in (np.zeros(11), np.full(11, 0.25), np.ones(11)):
        strip.update_data(occ)
        img = QImage(880, 52, QImage.Format.Format_ARGB32)
        img.setDevicePixelRatio(2.0)
        strip.render(img)
        for x0, x1 in strip._cell_bounds():
            bg = img.pixelColor(2 * (x0 + 1), 2)
            best = max(contrast(bg, img.pixelColor(x, y)) for x in range(2 * (x0 + 2), 2 * (x1 - 2)) for y in range(8, 44))
            assert best >= 4.5, (bg.name(), best)
