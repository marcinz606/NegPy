"""The Analysis charts share two axes with their strips: the negative runs across, over the step
wedge, and the print runs up, beside the zone strip. The Curve chart's Print view lays the print across."""

from unittest.mock import MagicMock

import numpy as np
import pytest
from PyQt6.QtCore import QEvent, QPointF, QRect, Qt
from PyQt6.QtGui import QColor, QImage, QMouseEvent

from negpy.desktop.view.sidebar.right_panel import RightPanel
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.charts import (
    CURVE_VIEWS,
    STEP_WEDGE_HEIGHT,
    ZONE_STRIP_WIDTH,
    PhotometricCurveWidget,
    ScopeRow,
    StepWedgeWidget,
    WaveformWidget,
    ZoneStripWidget,
    _tone_x,
)
from negpy.features.exposure.analysis import OUTPUT_HIST_BINS, encoded_of_zone


def _curve(bins_at: int = 128) -> PhotometricCurveWidget:
    widget = PhotometricCurveWidget()
    widget.resize(240, 220)
    xs = np.linspace(-0.1, 1.1, 121)
    widget._curve_pts = np.column_stack((xs, xs.clip(0.0, 1.0)))
    bins = np.zeros((4, OUTPUT_HIST_BINS))
    bins[:, bins_at] = 5.0
    widget.set_output_histogram(bins)
    return widget


def _hover(widget, x: float, y: float = 100.0) -> None:
    widget.mouseMoveEvent(
        QMouseEvent(QEvent.Type.MouseMove, QPointF(x, y), Qt.MouseButton.NoButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
    )


def test_every_chart_puts_a_zone_at_the_height_of_its_cell(qapp) -> None:
    strip, curve, waveform = ZoneStripWidget(), PhotometricCurveWidget(), WaveformWidget()
    strip.resize(ZONE_STRIP_WIDTH, 220)
    bounds = strip._cell_bounds()
    assert bounds[0][1] == 220 and bounds[-1][0] == 0
    assert all(lower[0] == upper[1] for lower, upper in zip(bounds, bounds[1:]))
    for zone, (top, bottom) in enumerate(bounds):
        y = curve._wy(encoded_of_zone(zone), 220)
        assert top <= y <= bottom and waveform._y(encoded_of_zone(zone), 220) == y
        assert strip._cell_at((top + bottom) / 2) == zone


def test_the_end_zones_are_as_easy_to_hit_as_the_others(qapp) -> None:
    strip = ZoneStripWidget()
    strip.resize(ZONE_STRIP_WIDTH, 190)
    heights = [bottom - top for top, bottom in strip._cell_bounds()]
    assert min(heights[0], heights[-1]) >= min(heights[1:-1]) - 1
    assert strip._cell_at(0) == 10 and strip._cell_at(189.9) == 0


def test_the_print_histogram_stands_on_the_right_edge_at_its_tone(qapp) -> None:
    widget = _curve(bins_at=128)
    image = widget.grab().toImage()
    y = round(widget._wy(128.5 / OUTPUT_HIST_BINS, 220))
    # The peak reaches the band's width; the row a quarter of the height below holds nothing.
    peak = [QColor(image.pixel(182, row)).lightness() for row in range(y - 2, y + 3)]
    assert max(peak) > QColor(image.pixel(182, y + 40)).lightness() + 30


def test_hover_traces_a_negative_tone_to_its_zone(qapp) -> None:
    widget = _curve()
    zones: list = []
    widget.zone_traced.connect(zones.append)
    _hover(widget, widget._wx(encoded_of_zone(5), 240))
    assert zones == [5]
    lit = widget.grab().toImage()
    widget.leaveEvent(QEvent(QEvent.Type.Leave))
    assert zones == [5, None] and lit != widget.grab().toImage()


@pytest.mark.parametrize("off", ["peek", "flat", "slide"])
def test_hover_names_no_zone_without_a_print_curve(qapp, off) -> None:
    widget = _curve()
    zones: list = []
    widget.zone_traced.connect(zones.append)
    if off == "peek":
        widget.set_show_print(False)
    elif off == "flat":
        widget._flat = True
    else:
        widget.set_traceable(False)
    _hover(widget, 120.0)
    assert zones == [] and not widget.grab().isNull()


def test_a_traced_zone_is_outlined_on_the_strip(qapp) -> None:
    strip = ZoneStripWidget()
    strip.resize(ZONE_STRIP_WIDTH, 220)
    strip.update_data(np.zeros(11))
    strip.set_traced(5)
    top, _bottom = strip._cell_bounds()[5]
    assert strip.grab().toImage().pixelColor(15, top).name() == QColor(THEME.mark_photo).name()


def test_clip_marks_sit_at_the_ends_of_the_print_axis(qapp) -> None:
    widget = PhotometricCurveWidget()
    widget.resize(240, 220)
    widget._curve_pts = np.array([(0.0, 0.5), (1.0, 0.5)])
    plain = widget.grab().toImage()

    def changed(rows) -> bool:
        image = widget.grab().toImage()
        return any(image.pixel(x, y) != plain.pixel(x, y) for x in range(214, 240) for y in rows)

    widget._clip_low = {0: True}
    assert changed(range(210, 220)) and not changed(range(0, 10))
    widget._clip_low, widget._clip_high = {}, {2: True}
    assert changed(range(0, 10)) and not changed(range(210, 220))


def test_the_usable_span_is_on_the_wedge_steps() -> None:
    widget = PhotometricCurveWidget()
    widget.set_usable_span((6, 20), 21)
    assert widget._usable_x == pytest.approx((0.3, 1.0))
    widget.set_usable_span(None, 21)
    assert widget._usable_x is None


def test_the_wedge_steps_sit_under_the_chart_axis(qapp) -> None:
    wedge = StepWedgeWidget()
    wedge.setContentsMargins(0, 0, ZONE_STRIP_WIDTH + 1, 0)
    wedge.resize(1200 + ZONE_STRIP_WIDTH + 1, 26)
    wedge.update_data(np.linspace(0.0, 1.0, 21), 0.08, "sRGB")
    assert wedge._plot_to_x(0.0) == pytest.approx(100.0)
    assert wedge._plot_to_x(1.0) == pytest.approx(1100.0)
    bounds = wedge._patch_bounds()
    # Half a step past steps 0 and 20: plot x -0.025 and 1.025.
    assert bounds[0][0] == 75 and bounds[-1][1] == 1125
    image = wedge.grab().toImage()
    assert image.pixel(40, 13) == QColor(THEME.bg_well).rgb() and image.pixel(1160, 13) == QColor(THEME.bg_well).rgb()


def _lying_strip(width: int = 440) -> ZoneStripWidget:
    strip = ZoneStripWidget()
    strip.set_upright(False)
    strip.resize(width, STEP_WEDGE_HEIGHT)
    return strip


def test_a_lying_strip_puts_each_zone_under_its_tone(qapp) -> None:
    strip = _lying_strip()
    bounds = strip._cell_bounds()
    assert bounds[0][0] == 0 and bounds[-1][1] == 440
    assert all(a[1] == b[0] for a, b in zip(bounds, bounds[1:]))
    for zone, (left, right) in enumerate(bounds):
        assert left <= _tone_x(encoded_of_zone(zone), 440) <= right
        assert strip._cell_at((left + right) / 2) == zone
    assert strip._cell_at(0) == 0 and strip._cell_at(439.9) == 10


def test_the_strip_turns_with_the_row(qapp) -> None:
    chart, strip = PhotometricCurveWidget(), ZoneStripWidget()
    row = ScopeRow(chart, strip)
    row.resize(300, 200)

    def laid_out() -> tuple[int, int, int, int]:
        row.layout().activate()
        return strip.geometry().getRect()

    upright = (300 - ZONE_STRIP_WIDTH, 0, ZONE_STRIP_WIDTH, 200)
    assert laid_out() == upright
    row.set_strip_under(True)
    assert laid_out() == (0, 200 - STEP_WEDGE_HEIGHT, 300, STEP_WEDGE_HEIGHT) and chart.width() == 300
    row.set_strip_under(False)
    assert laid_out() == upright


def test_the_print_view_stands_the_histogram_on_the_lying_strip(qapp) -> None:
    widget = _curve(bins_at=128)
    widget.set_view("print")
    image = widget.grab().toImage()
    x = round(_tone_x(128.5 / OUTPUT_HIST_BINS, 240))
    peak = [QColor(image.pixel(column, 40)).lightness() for column in range(x - 2, x + 3)]
    assert max(peak) > QColor(image.pixel(x + 40, 40)).lightness() + 30


def test_the_negative_view_draws_no_print_histogram(qapp) -> None:
    widget = _curve(bins_at=128)
    widget.set_view("negative")
    with_print = widget.grab().toImage()
    widget.set_output_histogram(None)
    assert widget.grab().toImage() == with_print
    widget.set_view("both")
    assert widget.grab().toImage() != with_print


@pytest.mark.parametrize("view", CURVE_VIEWS)
def test_without_a_print_every_view_is_the_negative(qapp, view) -> None:
    widget = _curve()
    widget.set_view(view)
    assert widget.view() == view
    widget.set_show_print(False)
    assert widget.view() == "negative"
    widget.set_show_print(True)
    widget._flat = True
    assert widget.view() == "negative"


@pytest.mark.parametrize(("view", "zones"), [("negative", [5]), ("print", []), ("both", [5])])
def test_hover_traces_only_over_the_negative_axis(qapp, view, zones) -> None:
    widget = _curve()
    widget.set_view(view)
    traced: list = []
    widget.zone_traced.connect(traced.append)
    _hover(widget, widget._wx(encoded_of_zone(5), 240))
    assert traced == zones


def test_the_print_view_marks_clipping_at_the_ends_of_its_axis(qapp) -> None:
    widget = PhotometricCurveWidget()
    widget.resize(240, 220)
    widget.set_view("print")
    plain = widget.grab().toImage()

    def changed(columns) -> bool:
        image = widget.grab().toImage()
        return any(image.pixel(x, y) != plain.pixel(x, y) for x in columns for y in range(0, 30))

    widget._clip_low = {0: True}
    assert changed(range(0, 10)) and not changed(range(230, 240))
    widget._clip_low, widget._clip_high = {}, {2: True}
    assert changed(range(230, 240)) and not changed(range(0, 10))


def _panel(view: str, picked: str = "both", drawn: str | None = None) -> MagicMock:
    panel = MagicMock()
    panel.view_btn.currentData.return_value = view
    panel.curve_view_btn.currentData.return_value = picked
    panel.curve_widget.view.return_value = drawn or picked
    panel._wedge_available = True
    panel._zones_available = True
    return panel


@pytest.mark.parametrize(
    ("view", "picked", "drawn", "wedge", "zones", "under"),
    [
        ("curve", "both", "both", True, True, False),
        ("curve", "negative", "negative", True, False, False),
        ("curve", "print", "print", False, True, True),
        ("curve", "print", "negative", True, False, False),  # a peek has no print to draw
        ("waveform", "negative", "negative", False, True, False),
        ("parade", "print", "print", False, True, False),
        ("vectorscope", "both", "both", False, False, False),
    ],
)
def test_each_strip_shows_beside_the_charts_with_its_axis(view, picked, drawn, wedge, zones, under) -> None:
    panel = _panel(view, picked, drawn)
    RightPanel._sync_strips(panel)
    panel.step_wedge.setVisible.assert_called_once_with(wedge)
    panel.zone_strip.setVisible.assert_called_once_with(zones)
    panel.chart_row.set_strip_under.assert_called_once_with(under)
    panel.step_wedge.setContentsMargins.assert_called_once_with(0, 0, ZONE_STRIP_WIDTH + 1 if zones else 0, 0)
    panel.curve_view_btn.setVisible.assert_called_once_with(view == "curve")


@pytest.mark.parametrize(
    ("view", "picked", "drawn", "dropped"),
    [
        ("vectorscope", "both", "both", True),
        ("curve", "negative", "negative", True),
        ("curve", "print", "print", False),
        ("curve", "both", "negative", False),  # the strip comes back when the peek ends
        ("waveform", "negative", "negative", False),
    ],
)
def test_a_view_without_the_zone_strip_drops_a_waiting_zone_pick(view, picked, drawn, dropped) -> None:
    panel = _panel(view, picked, drawn)
    panel.controller.state.zone_arm_target = 3.0
    RightPanel._sync_strips(panel)
    assert panel.controller.disarm_zone_target.called == dropped


def test_the_curve_view_key_shows_the_curve_chart_first() -> None:
    panel = _panel("waveform")
    RightPanel.cycle_curve_view(panel)
    panel.set_analysis_view.assert_called_once_with("curve")
    panel.curve_view_btn.setCurrentIndex.assert_not_called()
    panel = _panel("curve")
    panel.curve_view_btn.currentIndex.return_value = 2
    panel.curve_view_btn.count.return_value = 3
    RightPanel.cycle_curve_view(panel)
    panel.curve_view_btn.setCurrentIndex.assert_called_once_with(0)


def test_a_chart_shows_its_name_in_its_corner(qapp) -> None:
    from negpy.desktop.view.widgets.charts import VectorscopeWidget, WaveformWidget

    def corner(chart) -> QImage:
        chart.resize(400, 240)
        return chart.grab(QRect(0, 0, 90, 20)).toImage()

    for make in (PhotometricCurveWidget, WaveformWidget, lambda: WaveformWidget(parade=True), VectorscopeWidget):
        chart = make()
        bare = corner(chart)
        chart.setAccessibleName("Name")
        assert corner(chart) != bare


def test_a_low_zone_strip_leaves_out_the_numerals_that_would_overlap(qapp) -> None:
    def has_numerals(height: int) -> bool:
        strip = ZoneStripWidget()
        strip.resize(ZONE_STRIP_WIDTH, height)
        strip.update_data(np.zeros(11))
        image = strip.grab().toImage()
        return any(image.pixelColor(x, y) != image.pixelColor(3, y) for y in range(2, height - 2) for x in range(8, 24))

    assert has_numerals(170) and not has_numerals(40)


def test_zone_strip_numerals_flip_to_keep_contrast_above_4_5(qapp) -> None:
    def rel_luma(c) -> float:
        vals = [c.redF(), c.greenF(), c.blueF()]
        lin = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in vals]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    def contrast(a, b) -> float:
        la, lb = sorted((rel_luma(a), rel_luma(b)))
        return (lb + 0.05) / (la + 0.05)

    strip = ZoneStripWidget()
    strip.resize(ZONE_STRIP_WIDTH, 260)
    for occ in (np.zeros(11), np.full(11, 0.25), np.ones(11)):
        strip.update_data(occ)
        img = QImage(60, 520, QImage.Format.Format_ARGB32)
        img.setDevicePixelRatio(2.0)
        strip.render(img)
        for y0, y1 in strip._cell_bounds():
            bg = img.pixelColor(2, 2 * (y0 + 1))
            best = max(contrast(bg, img.pixelColor(x, y)) for x in range(8, 52) for y in range(2 * (y0 + 2), 2 * (y1 - 2)))
            assert best >= 4.5, (bg.name(), best)
