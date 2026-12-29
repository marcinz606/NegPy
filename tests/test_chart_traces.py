"""The charts' shortcuts for speed: traces painted in strips and a kept backdrop. The picture must not show them."""

import numpy as np
import pytest
from PyQt6.QtCore import QPoint, QPointF, Qt
from PyQt6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QWidget

from negpy.desktop.view.widgets.charts import ON_PLATE, PhotometricCurveWidget, _draw_histogram_trace
from negpy.features.exposure.models import ExposureConfig

_W, _H = 200, 90
_LINE, _FILL = QColor(200, 60, 60, 170), QColor(200, 60, 60, 60)


def _painted(draw, scale: float) -> np.ndarray:
    image = QImage(round(_W * scale), round(_H * scale), QImage.Format.Format_RGB32)
    image.setDevicePixelRatio(scale)
    image.fill(0xFF202020)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    draw(painter)
    painter.end()
    bits = image.constBits()
    bits.setsize(image.sizeInBytes())
    return np.frombuffer(bytes(bits), np.uint8).reshape(image.height(), image.width(), 4)[..., :3]


def _path(xs, ys, floor=None, sideways=False) -> QPainterPath:
    points = [QPointF(x, y) for x, y in zip(xs, ys)]
    if floor is not None:
        ends = [QPointF(floor, y) if sideways else QPointF(x, floor) for x, y in ((xs[0], ys[0]), (xs[-1], ys[-1]))]
        points = [ends[0], *points, ends[1]]
    path = QPainterPath(points[0])
    for point in points[1:]:
        path.lineTo(point)
    return path


def _spikes(bins: int, sideways: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """A trace down to _H, or a sideways one across to _W."""
    rng = np.random.default_rng(bins)
    along, floor = (_H, _W) if sideways else (_W, _H)
    # Uneven steps, as on a scale that is not linear.
    steps, values = np.linspace(0.1, 1.0, bins) ** 1.5 * (along - 8) + 3, floor - rng.random(bins) ** 4 * (floor - 4)
    return (values, steps) if sideways else (steps, values)


@pytest.mark.parametrize("scale", [1.0, 1.25, 1.5, 2.0, 3.0])
@pytest.mark.parametrize("bins", [3, 40, 256, 900])
@pytest.mark.parametrize("step", [1, -1])
@pytest.mark.parametrize("sideways", [False, True])
def test_strips_paint_what_the_whole_shape_does(qapp, scale, bins, step, sideways):
    xs, ys = (values[::step] for values in _spikes(bins, sideways))
    floor = _W if sideways else _H

    def line(draw):
        def go(painter):
            painter.setPen(QPen(_LINE, 1.0))
            draw(painter)

        return go

    def fill(draw):
        def go(painter):
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(_FILL)
            draw(painter)

        return go

    whole = _painted(line(lambda p: p.drawPath(_path(xs, ys))), scale)
    np.testing.assert_array_equal(_painted(line(lambda p: _draw_histogram_trace(p, xs, ys, sideways=sideways)), scale), whole)
    whole = _painted(fill(lambda p: p.drawPath(_path(xs, ys, floor, sideways))), scale)
    np.testing.assert_array_equal(_painted(fill(lambda p: _draw_histogram_trace(p, xs, ys, floor=floor, sideways=sideways)), scale), whole)


def test_a_span_fills_only_its_part(qapp):
    xs, ys = _spikes(256)

    def fill(span):
        def go(painter):
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(_FILL)
            _draw_histogram_trace(painter, xs, ys, floor=_H, span=span)

        return go

    whole, part, blank = _painted(fill(None), 2.0), _painted(fill((50, 120)), 2.0), _painted(fill((60, 60)), 2.0)
    np.testing.assert_array_equal(part[:, 100:240], whole[:, 100:240])
    np.testing.assert_array_equal(part[:, :100], blank[:, :100])
    np.testing.assert_array_equal(part[:, 240:], blank[:, 240:])
    assert (whole[:, 100:240] != blank[:, 100:240]).any()


def test_the_zone_tint_follows_its_mask_under_the_curve(qapp):
    chart = PhotometricCurveWidget()
    chart._curve_pts = np.array([(x, 0.5) for x in np.linspace(chart._X_MIN, chart._X_MAX, 300)])
    under = QPainterPath()
    under.addRect(0.0, _H / 2, float(_W), _H / 2)
    mask = np.linspace(1.0, 0.0, 300)
    tinted = _painted(lambda p: chart._draw_zone_shading(p, under, _W, mask, 1.0, QColor(255, 0, 0)), 1.0)[..., 2].astype(int) - 0x20
    assert not tinted[: _H // 2].any()
    row = tinted[-5]
    assert (np.diff(row) <= 0).all()
    # The tint is 70 of 255 at full strength.
    assert row[0] == pytest.approx((255 - 0x20) * 70 / 255, abs=2) and row[_W // 2] == pytest.approx(row[0] / 2, abs=2) and row[-1] <= 1


def _chart(scale: float = 2.0) -> PhotometricCurveWidget:
    chart = PhotometricCurveWidget()
    chart.devicePixelRatioF = lambda: scale
    chart.resize(300, 180)
    chart.set_density_histogram(np.random.default_rng(1).random((4, 120)))
    chart.set_usable_span((3, 17), 21)
    chart.update_curve(ExposureConfig())
    return chart


def _pixels(chart, scale: float = 2.0) -> np.ndarray:
    image = QImage(round(chart.width() * scale), round(chart.height() * scale), QImage.Format.Format_RGB32)
    image.setDevicePixelRatio(scale)
    image.fill(0xFF305070)
    chart.render(image, QPoint())
    bits = image.constBits()
    bits.setsize(image.sizeInBytes())
    return np.frombuffer(bytes(bits), np.uint8).reshape(image.height(), image.width(), 4)[..., :3]


@pytest.mark.parametrize(
    "change",
    [
        lambda chart: chart.set_density_histogram(np.random.default_rng(2).random((4, 120))),
        lambda chart: chart.set_log_scale(True),
        lambda chart: chart.set_channel_density(True),
        lambda chart: chart.set_usable_span((6, 12), 21),
        lambda chart: chart.set_clip_colors("#00ff00", "#ff00ff"),
        lambda chart: chart.resize(340, 200),
    ],
    ids=["histogram", "log scale", "channels", "usable span", "clip colors", "size"],
)
def test_the_kept_backdrop_follows_what_it_shows(qapp, monkeypatch, change):
    chart = _chart()
    before = _pixels(chart)
    assert chart._backdrop is not None
    change(chart)
    after = _pixels(chart)
    monkeypatch.setattr(chart, "_draw_backdrop", chart._draw_backdrop_layers)
    np.testing.assert_array_equal(after, _pixels(chart))
    assert after.shape != before.shape or (after != before).any()


def test_the_kept_backdrop_follows_the_screen(qapp, monkeypatch):
    chart = _chart()
    _pixels(chart)
    chart.devicePixelRatioF = lambda: 3.0
    after = _pixels(chart, 3.0)
    assert chart._backdrop is not None
    monkeypatch.setattr(chart, "_draw_backdrop", chart._draw_backdrop_layers)
    np.testing.assert_array_equal(after, _pixels(chart, 3.0))


@pytest.mark.parametrize("screen, device, on_plate", [(1.0, 1.0, False), (1.5, 1.5, False), (2.0, 1.0, False), (2.0, 2.0, True)])
def test_the_backdrop_is_drawn_where_a_copy_could_differ(qapp, screen, device, on_plate):
    """The canvas plate shows through the chart, which a copy would cover."""
    chart = _chart(screen)
    chart.setProperty(ON_PLATE, on_plate)
    chart.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, on_plate)
    painted = _pixels(chart, device)
    assert chart._backdrop is None
    assert (painted[1, 1] == (0x70, 0x50, 0x30)).all() == on_plate


def test_at_scale_1_a_chart_paints_the_same_anywhere_in_the_window(qapp, monkeypatch):
    """Qt places thin lines by the window's pixels, so a picture made at 0, 0 differs from one drawn in place."""
    page = QWidget()
    page.resize(700, 420)
    chart = _chart(1.0)
    chart.set_channel_density(True)
    chart.setParent(page)
    chart.move(231, 97)
    painted = _pixels(page, 1.0)
    monkeypatch.setattr(chart, "_draw_backdrop", chart._draw_backdrop_layers)
    np.testing.assert_array_equal(painted, _pixels(page, 1.0))


def test_a_new_curve_keeps_the_backdrop(qapp, monkeypatch):
    chart, drawn = _chart(), []
    draw = chart._draw_backdrop_layers
    monkeypatch.setattr(chart, "_draw_backdrop_layers", lambda *args: (drawn.append(1), draw(*args)))
    before = _pixels(chart)
    for density in (1.1, 1.2, 1.3):
        chart.update_curve(ExposureConfig(density=density))
        after = _pixels(chart)
        assert (after != before).any()
        before = after
    assert len(drawn) == 1
