"""The charts' shortcuts for speed: traces drawn by negpy_core and a kept backdrop. The picture must not show them."""

import numpy as np
import pytest
from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QRegion
from PyQt6.QtWidgets import QApplication, QWidget

from negpy.desktop.view.widgets import charts
from negpy.desktop.view.widgets.charts import (
    ON_PLATE,
    MiniCurveWidget,
    MiniHistogramWidget,
    MiniRGBHistogramWidget,
    PhotometricCurveWidget,
    _ChartPainter,
)
from negpy.features.exposure.models import ExposureConfig

_W, _H = 200, 90
_LINE, _FILL = QColor(200, 60, 60, 170), QColor(200, 60, 60, 60)
_SCALES = [1.0, 1.25, 1.5, 2.0, 3.0]


def _pixels(widget, scale: float = 2.0, image_format=QImage.Format.Format_RGB32) -> np.ndarray:
    image = QImage(round(widget.width() * scale), round(widget.height() * scale), image_format)
    image.setDevicePixelRatio(scale)
    image.fill(0xFF305070)
    widget.render(image, QPoint())
    image = image.convertToFormat(QImage.Format.Format_ARGB32_Premultiplied)
    bits = image.constBits()
    bits.setsize(image.sizeInBytes())
    return np.frombuffer(bytes(bits), np.uint8).reshape(image.height(), image.width(), 4)


class _Canvas(QWidget):
    """A widget that paints with `draw(painter)`."""

    def __init__(self, draw) -> None:
        super().__init__()
        self.draw, self.failed = draw, None
        self.resize(_W, _H)

    def paintEvent(self, event) -> None:
        try:
            self.draw(_ChartPainter(self, event.region()))
        except Exception as error:  # one that leaves a paint event ends the process
            self.failed = error


def _painted(draw, scale: float = 2.0, **options) -> np.ndarray:
    canvas = _Canvas(draw)
    painted = _pixels(canvas, scale, **options)
    if canvas.failed:
        raise canvas.failed
    return painted


@pytest.fixture
def core(monkeypatch) -> list[str]:
    """The names of the shapes that negpy_core drew, and "refused" for those it left to Qt."""
    drawn: list[str] = []
    for name in ("chart_fill", "chart_stroke"):

        def count(*args, name=name, draw=getattr(charts.negpy_core, name)) -> bool:
            done = draw(*args)
            drawn.append(name if done else "refused")
            return done

        monkeypatch.setattr(charts.negpy_core, name, count)
    return drawn


@pytest.fixture
def by_qt(monkeypatch):
    """Pixels of a widget that Qt paints alone."""

    def pixels(widget, *args) -> np.ndarray:
        with monkeypatch.context() as patch:
            patch.setattr(_ChartPainter, "_open_picture", lambda *_: None)
            return _pixels(widget, *args)

    return pixels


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


def _with(draw, pen=None, brush=None, mode=QPainter.CompositionMode.CompositionMode_SourceOver):
    def go(painter):
        painter.setPen(pen or QPen(Qt.PenStyle.NoPen))
        if brush is not None:
            painter.setBrush(brush)
        painter.setCompositionMode(mode)
        draw(painter)

    return go


@pytest.mark.parametrize("scale", _SCALES)
@pytest.mark.parametrize("bins", [3, 40, 256, 900])
@pytest.mark.parametrize("step", [1, -1])
@pytest.mark.parametrize("sideways", [False, True])
def test_traces_and_fills_have_qts_pixels(qapp, core, scale, bins, step, sideways):
    xs, ys = (values[::step] for values in _spikes(bins, sideways))
    floor = _W if sideways else _H
    pen = QPen(_LINE, 1.0)
    whole = _painted(_with(lambda p: p.drawPath(_path(xs, ys)), pen), scale)
    np.testing.assert_array_equal(_painted(_with(lambda p: p.stroke_line(xs, ys), pen), scale), whole)
    whole = _painted(_with(lambda p: p.drawPath(_path(xs, ys, floor, sideways)), brush=_FILL), scale)
    np.testing.assert_array_equal(_painted(_with(lambda p: p.fill_under(xs, ys, floor, sideways=sideways), brush=_FILL), scale), whole)
    # At a scale of 1 the trace is so thin that Qt draws it another way.
    assert core == ["chart_stroke"] * (scale > 1.0) + ["chart_fill"]


@pytest.mark.parametrize("scale", _SCALES)
@pytest.mark.parametrize("bins", [3, 40, 256, 900])
@pytest.mark.parametrize("step", [1, -1])
@pytest.mark.parametrize("sideways", [False, True])
def test_strips_paint_what_the_whole_shape_does(qapp, core, monkeypatch, scale, bins, step, sideways):
    """Where Qt draws the traces."""
    monkeypatch.setattr(_ChartPainter, "_open_picture", lambda *_: None)
    xs, ys = (values[::step] for values in _spikes(bins, sideways))
    floor = _W if sideways else _H
    pen = QPen(_LINE, 1.0)
    whole = _painted(_with(lambda p: p.drawPath(_path(xs, ys)), pen), scale)
    np.testing.assert_array_equal(_painted(_with(lambda p: p.stroke_line(xs, ys, spiky=True, sideways=sideways), pen), scale), whole)
    whole = _painted(_with(lambda p: p.drawPath(_path(xs, ys, floor, sideways)), brush=_FILL), scale)
    np.testing.assert_array_equal(_painted(_with(lambda p: p.fill_under(xs, ys, floor, sideways=sideways), brush=_FILL), scale), whole)
    assert core == []


@pytest.mark.parametrize("scale", _SCALES)
@pytest.mark.parametrize("style", [Qt.PenStyle.SolidLine, Qt.PenStyle.DashLine, Qt.PenStyle.DotLine])
@pytest.mark.parametrize("mode", [QPainter.CompositionMode.CompositionMode_SourceOver, QPainter.CompositionMode.CompositionMode_Plus])
def test_a_curve_has_qts_pixels(qapp, core, scale, style, mode):
    xs = np.linspace(-10.0, _W + 10.0, 300)
    for steepness in (0.02, 0.2, 40.0):
        ys = _H / (1.0 + np.exp(((xs - _W / 2) * steepness).clip(-20.0, 20.0))) * 1.2 - 5.0
        pen = QPen(QColor(90, 220, 120), 1.5, style)
        whole = _painted(_with(lambda p: p.drawPath(_path(xs, ys)), pen, mode=mode), scale)
        np.testing.assert_array_equal(_painted(_with(lambda p: p.stroke_line(xs, ys), pen, mode=mode), scale), whole)
    assert core == ["chart_stroke"] * 3


def test_a_line_that_turns_back_or_ends_where_it_starts_has_qts_pixels(qapp, core):
    ring = np.array([(40, 20), (90, 20), (90, 70), (40, 70), (40, 20)], dtype=float)
    back = np.array([(20, 45), (120, 45), (60, 45), (60, 45), (60, 80), (62, 10)], dtype=float)
    for points in (ring, back):
        xs, ys = np.ascontiguousarray(points[:, 0]), np.ascontiguousarray(points[:, 1])
        pen = QPen(_LINE, 7.0)
        whole = _painted(_with(lambda p: p.drawPath(_path(xs, ys)), pen))
        np.testing.assert_array_equal(_painted(_with(lambda p: p.stroke_line(xs, ys), pen)), whole)
    assert core == ["chart_stroke"] * 2


def test_a_line_of_two_points_is_left_to_qt(qapp, core):
    """Which draws it in its own way."""
    xs, ys = np.array([12.3, 170.9]), np.array([80.2, 9.4])
    pen = QPen(_LINE, 1.5)
    whole = _painted(_with(lambda p: p.drawPolyline(QPointF(xs[0], ys[0]), QPointF(xs[1], ys[1])), pen))
    np.testing.assert_array_equal(_painted(_with(lambda p: p.stroke_line(xs, ys), pen)), whole)
    assert core == []


@pytest.mark.parametrize(
    "image_format, by_core",
    [
        (QImage.Format.Format_ARGB32_Premultiplied, True),
        (QImage.Format.Format_RGB32, True),
        (QImage.Format.Format_BGR30, False),
        (QImage.Format.Format_RGBA8888_Premultiplied, False),
        (QImage.Format.Format_RGBA64_Premultiplied, False),
        (QImage.Format.Format_RGB16, False),
    ],
)
def test_only_the_pictures_negpy_core_knows_go_to_it(qapp, core, image_format, by_core):
    xs, ys = _spikes(256)
    whole = _painted(_with(lambda p: p.drawPath(_path(xs, ys, _H)), brush=_FILL), image_format=image_format)
    drawn = _painted(_with(lambda p: p.fill_under(xs, ys, _H), brush=_FILL), image_format=image_format)
    np.testing.assert_array_equal(drawn, whole)
    assert bool(core) == by_core


@pytest.mark.parametrize("bad", [np.nan, np.inf, 1e12])
def test_a_point_out_of_reach_is_left_to_qt(qapp, core, by_qt, bad):
    xs, ys = _spikes(40)
    ys[7] = bad
    canvas = _Canvas(_with(lambda p: (p.stroke_line(xs, ys), p.fill_under(xs, ys, _H)), QPen(_LINE, 1.0), _FILL))
    drawn = _pixels(canvas)
    np.testing.assert_array_equal(drawn, by_qt(canvas))
    assert set(core) == {"refused"} and canvas.failed is None
    if bad == 1e12:
        assert (drawn != _painted(lambda p: None)).any()


@pytest.mark.parametrize("scale", _SCALES)
def test_a_span_fills_only_its_part(qapp, core, by_qt, scale):
    xs, ys = _spikes(256)
    fills = [
        _Canvas(_with(lambda p, span=span: p.fill_under(xs, ys, _H, span), brush=_FILL)) for span in (None, (52, 120), (60, 60), (51, 121))
    ]
    whole, part, blank, halfway = (_pixels(fill, scale) for fill in fills)
    left, right = round(52 * scale), round(120 * scale)
    np.testing.assert_array_equal(part[:, left:right], whole[:, left:right])
    np.testing.assert_array_equal(part[:, :left], blank[:, :left])
    np.testing.assert_array_equal(part[:, right:], blank[:, right:])
    assert (whole[:, left:right] != blank[:, left:right]).any()
    np.testing.assert_array_equal(halfway, by_qt(fills[3], scale))


def test_a_partial_repaint_changes_only_its_part(qapp, core):
    """Also where the part is not one rectangle, which goes to Qt."""
    xs, ys = _spikes(256)
    canvas = _Canvas(_with(lambda p: p.fill_under(xs, ys, _H), brush=_FILL))
    corner = QRegion(20, 10, 30, 70)
    whole, blank = _pixels(canvas), _painted(lambda p: None)
    for region, by_core in ((corner, 1), (corner.united(QRegion(90, 40, 50, 50)), 0)):
        core.clear()
        image = QImage(_W * 2, _H * 2, QImage.Format.Format_RGB32)
        image.setDevicePixelRatio(2.0)
        image.fill(0xFF305070)
        canvas.render(image, region.boundingRect().topLeft(), region)
        assert len(core) == by_core
        for y in range(5, _H, 10):
            for x in range(5, _W, 10):
                expected = whole if region.contains(QPoint(x, y)) else None
                pixel = image.pixelColor(x * 2, y * 2).getRgb()[2::-1]
                assert pixel == (tuple(expected[y * 2, x * 2, :3]) if expected is not None else (0x70, 0x50, 0x30)), (x, y)
    assert (whole != blank).any()


def test_the_zone_tint_follows_its_mask_under_the_curve(qapp):
    chart = PhotometricCurveWidget()
    chart._curve_pts = np.array([(x, 0.5) for x in np.linspace(chart._X_MIN, chart._X_MAX, 300)])
    under = QPainterPath()
    under.addRect(0.0, _H / 2, float(_W), _H / 2)
    mask = np.linspace(1.0, 0.0, 300)
    draw = _with(
        lambda p: (p.fillRect(0, 0, _W, _H, QColor("#202020")), chart._draw_zone_shading(p, under, _W, mask, 1.0, QColor(255, 0, 0)))
    )
    tinted = _painted(draw, 1.0)[..., 2].astype(int) - 0x20
    assert not tinted[: _H // 2].any()
    row = tinted[-5]
    assert (np.diff(row) <= 0).all()
    # The tint is 70 of 255 at full strength.
    assert row[0] == pytest.approx((255 - 0x20) * 70 / 255, abs=2) and row[_W // 2] == pytest.approx(row[0] / 2, abs=2) and row[-1] <= 1


def _chart() -> PhotometricCurveWidget:
    chart = PhotometricCurveWidget()
    chart.resize(300, 180)
    chart.set_density_histogram(np.random.default_rng(1).random((4, 120)))
    chart.set_output_histogram(np.random.default_rng(3).random((4, 256)))
    chart.set_usable_span((3, 17), 21)
    chart.update_curve(ExposureConfig())
    return chart


def _dragged(chart) -> PhotometricCurveWidget:
    """With the ghost curve of a drag, the mask's band and a curve for each channel."""
    chart.set_active_param("density")
    options = dict(slopes=(2.0, 2.2, 1.8), pivots=(0.5, 0.53, 0.48), mask=(0.5, 1.3, (0.0, 0.0, 0.0)))
    chart.update_curve(ExposureConfig(contrast_mask_strength=1.0), slope=2.4, pivot=0.45, **options)
    return chart


def _show(chart, view: str) -> None:
    """The negative alone, as Peek Negative shows it, with the print, with a tone traced from one to the other, or the
    print alone."""
    chart.set_show_print(view != "negative")
    chart.set_view("print" if view == "print" else "both")
    if view == "traced":
        chart._set_probe(0.4)


def _mini(kind) -> QWidget:
    chart = kind()
    chart.resize(260, 38)
    if kind is MiniCurveWidget:
        chart.set_curves(*_dragged(_chart()).curves())
    else:
        chart.update_data(np.random.default_rng(5).random((4, 256)))
    return chart


@pytest.mark.parametrize("scale", _SCALES)
@pytest.mark.parametrize("view", ["negative", "both", "traced", "print"])
@pytest.mark.parametrize("on_plate", [False, True])
def test_a_chart_has_qts_pixels_anywhere_in_a_window(qapp, core, by_qt, scale, view, on_plate):
    page = QWidget()
    page.resize(700, 420)
    chart = _dragged(_chart())
    chart.resize(302, 181)  # at 1.25 its place and size round to another edge than the edge itself
    _show(chart, view)
    chart.setProperty(ON_PLATE, on_plate)
    chart.setParent(page)
    chart.move(231, 97)
    painted = _pixels(page, scale)
    assert core
    np.testing.assert_array_equal(painted, by_qt(page, scale))


@pytest.mark.parametrize("scale", _SCALES)
@pytest.mark.parametrize("view", ["negative", "both", "traced", "print"])
def test_a_chart_that_its_window_cuts_off_still_paints(qapp, core, by_qt, scale, view):
    """At every width, so that the usable span also ends in the part that is cut off."""
    page = QWidget()
    chart = _chart()
    _show(chart, view)
    chart.setParent(page)
    for width in (1, 40, 90, 200, 310, 500):
        for at in (10, -120):
            page.resize(width, 150)
            chart.move(at, 10)
            painted, expected = _pixels(page, scale).astype(int), by_qt(page, scale).astype(int)
            # Qt itself draws a curve a little differently where a window cuts it off.
            assert np.abs(painted - expected).max() <= 2
    assert core and "refused" not in core


def test_negpy_core_refuses_what_it_cannot_draw():
    """An error in a paint would end the app."""
    px, xs = np.zeros((20, 30), np.uint32), np.array([2.0, 9.0, 15.0])

    def drawn(clip=(0, 0, 30, 20), ys=xs) -> list[bool]:
        place = (px, clip, (1.0, 1.0), (0.0, 0.0), xs, ys)
        return [charts.negpy_core.chart_fill(*place, 0xFFFFFFFF, False), charts.negpy_core.chart_stroke(*place, 2.0, [], 0xFFFFFFFF, False)]

    for clip in ((31, 0, 31, 20), (0, 0, 31, 20), (0, 0, 30, 21), (9, 0, 8, 20), (0, 9, 30, 8)):
        assert drawn(clip) == [False, False]
    assert drawn(ys=xs[:2]) == [False, False]
    assert not px.any()
    assert drawn(ys=xs**1.2) == [True, True] and px.any()


def test_a_painter_with_its_own_clip_or_turned_is_left_to_qt(qapp, core):
    chart = _chart()
    for turned in (False, True):
        image = QImage(600, 400, QImage.Format.Format_RGB32)
        image.fill(0xFF305070)
        painter = QPainter(image)
        if turned:
            painter.translate(600, 0)
            painter.scale(-1.0, 1.0)
        else:
            painter.setClipRect(20, 30, 60, 60)
        chart.render(painter, QPoint(0, 0))
        painter.end()
        bits = image.constBits()
        bits.setsize(image.sizeInBytes())
        changed = (np.frombuffer(bytes(bits), np.uint32).reshape(400, 600) != 0xFF305070).nonzero()
        ys, xs = changed
        assert (xs.min(), xs.max(), ys.min(), ys.max()) == ((300, 599, 0, 179) if turned else (20, 79, 30, 89))
    assert core == []


@pytest.mark.parametrize("scale", _SCALES)
def test_a_picture_with_padded_rows_has_the_same_pixels(qapp, core, scale):
    """As a window's picture on macOS."""
    chart = _dragged(_chart())
    w, h = round(chart.width() * scale), round(chart.height() * scale)
    memory = np.full((h, w + 13), 0xFF305070, np.uint32)
    image = QImage(memory.ctypes.data, w, h, (w + 13) * 4, QImage.Format.Format_ARGB32_Premultiplied)
    image.setDevicePixelRatio(scale)
    for _ in range(2):  # the second time with the kept backdrop
        memory[:] = 0xFF305070
        chart.render(image, QPoint())
        assert core
        expected = _pixels(_dragged(_chart()), scale, QImage.Format.Format_ARGB32_Premultiplied)
        np.testing.assert_array_equal(memory[:, :w].copy().view(np.uint8).reshape(h, w, 4), expected)
        assert (memory[:, w:] == 0xFF305070).all()


@pytest.mark.parametrize("kind", [MiniHistogramWidget, MiniRGBHistogramWidget, MiniCurveWidget])
def test_the_small_charts_have_qts_pixels(qapp, core, by_qt, kind):
    page = QWidget()
    page.resize(400, 100)
    chart = _mini(kind)
    chart.setParent(page)
    chart.move(33, 21)
    for scale in _SCALES:
        np.testing.assert_array_equal(_pixels(page, scale), by_qt(page, scale))
    assert len(core) >= len(_SCALES)


@pytest.mark.parametrize(
    "change",
    [
        lambda chart: chart.set_density_histogram(np.random.default_rng(2).random((4, 120))),
        lambda chart: chart.set_log_scale(True),
        lambda chart: chart.set_channel_density(True),
        lambda chart: chart.set_usable_span((6, 12), 21),
        lambda chart: chart.set_clip_colors("#00ff00", "#ff00ff"),
        lambda chart: chart.resize(340, 200),
        lambda chart: chart.setProperty(ON_PLATE, True),
    ],
    ids=["histogram", "log scale", "channels", "usable span", "clip colors", "size", "plate"],
)
def test_the_kept_backdrop_follows_what_it_shows(qapp, by_qt, change):
    chart = _chart()
    before = _pixels(chart)
    assert chart._backdrop is not None
    change(chart)
    after = _pixels(chart)
    np.testing.assert_array_equal(after, by_qt(chart))
    assert after.shape != before.shape or (after != before).any()


@pytest.mark.parametrize("image_format", [QImage.Format.Format_RGB32, QImage.Format.Format_BGR30, QImage.Format.Format_RGB16])
def test_the_kept_backdrop_follows_the_place(qapp, by_qt, image_format):
    """Another scale, another spot in the window, and only a part of the chart."""
    page = QWidget()
    page.resize(400, 300)
    chart = _chart()
    _pixels(chart)
    np.testing.assert_array_equal(_pixels(chart, 3.0), by_qt(chart, 3.0))
    chart.setParent(page)
    for scale in (1.0, 1.25):
        for at in ((0, 0), (31, 17), (-20, 250)):
            chart.move(*at)
            expected = by_qt(page, scale, image_format)
            for _ in range(2):  # drawn, then kept
                np.testing.assert_array_equal(_pixels(page, scale, image_format), expected)


@pytest.mark.parametrize("image_format", [QImage.Format.Format_RGB32, QImage.Format.Format_BGR30])
def test_a_new_curve_keeps_the_backdrop(qapp, by_qt, monkeypatch, image_format):
    chart, drawn = _chart(), []
    draw = chart._draw_backdrop_layers
    monkeypatch.setattr(chart, "_draw_backdrop_layers", lambda *args: (drawn.append(1), draw(*args)))
    before = _pixels(chart, 2.0, image_format)
    for density in (1.1, 1.2, 1.3):
        chart.update_curve(ExposureConfig(density=density))
        after = _pixels(chart, 2.0, image_format)
        assert (after != before).any()
        before = after
    assert len(drawn) == 1
    np.testing.assert_array_equal(before, by_qt(chart, 2.0, image_format))


def test_the_plate_shows_through_a_chart(qapp):
    chart = _chart()
    chart.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
    chart.setProperty(ON_PLATE, True)
    assert _pixels(chart)[1, 1, :3].tolist() == [0x70, 0x50, 0x30]
    chart.setProperty(ON_PLATE, False)
    assert _pixels(chart)[1, 1, :3].tolist() != [0x70, 0x50, 0x30]


def test_only_a_chart_that_covers_its_place_skips_the_backgrounds(qapp, monkeypatch):
    chart, opaque = _chart(), Qt.WidgetAttribute.WA_OpaquePaintEvent
    monkeypatch.setattr(chart, "devicePixelRatioF", lambda: 2.0)
    chart.show()
    assert chart.testAttribute(opaque)
    chart.setProperty(ON_PLATE, True)
    assert not chart.testAttribute(opaque)
    chart.setProperty(ON_PLATE, False)
    assert chart.testAttribute(opaque)
    for scale in (1.25, 3.0, 1.5):
        monkeypatch.setattr(chart, "devicePixelRatioF", lambda: scale)
        QApplication.sendEvent(chart, QEvent(QEvent.Type.DevicePixelRatioChange))
        assert chart.testAttribute(opaque) == (scale == 3.0)
    chart.hide()
    monkeypatch.setattr(chart, "devicePixelRatioF", lambda: 1.0)
    chart.show()
    assert chart.testAttribute(opaque)


def test_a_chart_without_a_curve_paints_its_ground(qapp):
    """Nothing else does, now that it skips the backgrounds."""
    chart = PhotometricCurveWidget()
    chart.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
    chart.resize(60, 40)
    ground = QColor(charts.THEME.bg_well)
    assert (_pixels(chart)[..., :3] == (ground.blue(), ground.green(), ground.red())).all()
