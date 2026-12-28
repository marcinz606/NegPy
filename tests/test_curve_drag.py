"""A drag on the Curve chart moves the Tone slider that owns the held tone's zone."""

from dataclasses import replace
from unittest.mock import MagicMock

import numpy as np
import pytest
from PyQt6.QtCore import QEvent, QPointF, Qt
from PyQt6.QtGui import QMouseEvent

from negpy.desktop.curve_drag import CurveDrag, drag_field, held_zone, measure_drag
from negpy.desktop.session import AppState
from negpy.desktop.view.sidebar.tone import ToneSidebar
from negpy.desktop.view.widgets.charts import ON_PLATE, PhotometricCurveWidget
from negpy.domain.models import WorkspaceConfig
from negpy.features.exposure.analysis import encoded_of_zone

METERS = {"metered_anchor": 0.45, "norm_density_range": 1.4, "textural_range": 0.75, "shadow_point": 0.85, "highlight_point": 0.1}
_LEFT = Qt.MouseButton.LeftButton


def _config(auto: bool) -> WorkspaceConfig:
    config = WorkspaceConfig()
    return replace(config, exposure=replace(config.exposure, auto_exposure=auto, auto_normalize_contrast=auto))


def _mouse(widget, kind: QEvent.Type, x: float, y: float, held: bool = True) -> None:
    button = Qt.MouseButton.NoButton if kind == QEvent.Type.MouseMove else _LEFT
    buttons = _LEFT if held else Qt.MouseButton.NoButton
    event = QMouseEvent(kind, QPointF(x, y), button, buttons, Qt.KeyboardModifier.NoModifier)
    {
        QEvent.Type.MouseButtonPress: widget.mousePressEvent,
        QEvent.Type.MouseMove: widget.mouseMoveEvent,
        QEvent.Type.MouseButtonRelease: widget.mouseReleaseEvent,
    }[kind](event)


def _chart() -> tuple[PhotometricCurveWidget, list]:
    widget = PhotometricCurveWidget()
    widget.resize(240, 220)
    widget._curve_pts = [(x, min(max(x, 0.0), 1.0)) for x in np.linspace(-0.1, 1.1, 121).tolist()]
    events: list = []
    widget.tone_drag_started.connect(lambda v: events.append(("start", v)))
    widget.tone_dragged.connect(lambda v: events.append(("tone", v)))
    widget.tone_drag_ended.connect(lambda: events.append(("end", None)))
    return widget, events


def _sidebar(config: WorkspaceConfig | None = None, metrics: dict | None = None) -> ToneSidebar:
    controller = MagicMock()
    controller.state = AppState()
    controller.state.config = config or _config(auto=False)
    controller.state.last_metrics = metrics or {}
    if metrics:
        controller.state.current_file_hash = "h"
        controller.state.auto_meters = {"h": metrics}

    def apply(new, persist=False, readback_metrics=True):
        controller.state.config = new

    controller.apply_config.side_effect = apply
    sidebar = ToneSidebar(controller)
    sidebar.sync_ui()
    return sidebar


def _zone(sidebar: ToneSidebar, val: float) -> float:
    return held_zone(sidebar.state.config, sidebar.state.last_metrics, val)


@pytest.mark.parametrize(
    ("zone", "field"),
    [
        (0.0, "shadow_density"),
        (2.4, "shadow_density"),
        (2.5, "density"),
        (6.4, "density"),
        (6.5, "highlight_density"),
        (10.0, "highlight_density"),
    ],
)
def test_the_zone_picks_the_slider(zone, field) -> None:
    assert drag_field(zone) == field


@pytest.mark.parametrize("auto", [False, True])
@pytest.mark.parametrize(("val", "shift"), [(0.85, 0.5), (0.85, -0.3), (0.5, 0.8), (0.5, -0.8), (0.2, 0.4), (0.2, -0.8)])
def test_the_held_tone_prints_where_it_was_dragged(qapp, auto, val, shift) -> None:
    sidebar = _sidebar(_config(auto), METERS)
    target = _zone(sidebar, val) + shift
    sidebar.begin_curve_drag(val)
    sidebar.curve_drag_to(encoded_of_zone(target))
    sidebar.end_curve_drag()
    assert _zone(sidebar, val) == pytest.approx(target, abs=0.05)
    exposure = sidebar.state.config.exposure
    assert (exposure.auto_exposure, exposure.auto_normalize_contrast) == (auto, auto)


def test_a_drag_past_the_slider_stops_at_its_end(qapp) -> None:
    sidebar = _sidebar()
    sidebar.begin_curve_drag(0.85)
    sidebar.curve_drag_to(1.0)
    sidebar.end_curve_drag()
    assert sidebar.state.config.exposure.shadow_density == pytest.approx(-1.0)


def test_a_turn_in_the_response_keeps_the_value_order() -> None:
    drag = CurveDrag(np.linspace(0.0, 4.0, 5), np.minimum.accumulate([8.0, 6.0, 6.5, 5.0, 3.0]))
    values = [drag.value_at(encoded_of_zone(z)) for z in (7.9, 6.5, 5.5, 4.0)]
    assert values == sorted(values)


def test_highlight_hold_gives_a_falling_response() -> None:
    drag = measure_drag(_config(auto=True), METERS, METERS, "density", 0.35, (-1.0, 3.0))
    assert np.all(np.diff(drag.zones) <= 0.0)


def test_a_drag_commits_once_and_shows_the_ghost(qapp) -> None:
    sidebar = _sidebar()
    committed: list[float] = []
    sidebar.density_slider.valueCommitted.connect(committed.append)
    sidebar.begin_curve_drag(0.5)
    for zone in (4.5, 4.8, 5.2):
        sidebar.curve_drag_to(encoded_of_zone(zone))
    assert committed == []
    sidebar.end_curve_drag()
    assert len(committed) == 1
    assert [c.args[0] for c in sidebar.controller.tone_drag_changed.emit.call_args_list] == ["density", ""]


def test_a_drag_opens_the_global_page(qapp) -> None:
    sidebar = _sidebar()
    sidebar.ch_btn.setCurrentIndex(1)
    sidebar.begin_curve_drag(0.5)
    assert sidebar.ch_btn.currentIndex() == 0 and sidebar.density_slider.isEnabled()


def test_a_drag_ends_when_the_sliders_turn_to_another_photo(qapp) -> None:
    sidebar = _sidebar()
    sidebar.begin_curve_drag(0.5)
    sidebar.end_curve_drag()  # what slider_values_due calls
    before = sidebar.state.config
    sidebar.curve_drag_to(encoded_of_zone(8.0))
    sidebar.end_curve_drag()
    assert sidebar.state.config is before
    sidebar.controller.session.slider_values_due.connect.assert_any_call(sidebar.end_curve_drag)


def test_no_drag_without_a_print_curve(qapp) -> None:
    sidebar = _sidebar()
    sidebar.controller.zone_placement_available.return_value = False
    sidebar.begin_curve_drag(0.5)
    sidebar.curve_drag_to(0.9)
    sidebar.end_curve_drag()
    sidebar.controller.apply_config.assert_not_called()


def test_the_chart_holds_one_tone_and_follows_the_pointer(qapp) -> None:
    widget, events = _chart()
    x = widget._wx(0.5, 240)
    _mouse(widget, QEvent.Type.MouseButtonPress, x, 110)
    _mouse(widget, QEvent.Type.MouseMove, x, 90)
    assert events == [("start", pytest.approx(0.5, abs=0.01))]
    _mouse(widget, QEvent.Type.MouseMove, x + 60, 90 - (widget._wy(0.5, 220) - widget._wy(0.6, 220)))
    _mouse(widget, QEvent.Type.MouseButtonRelease, x + 60, 60)
    assert events[1:] == [("tone", pytest.approx(0.6, abs=0.01)), ("end", None)]


def test_a_shaky_click_changes_nothing(qapp) -> None:
    widget, events = _chart()
    _mouse(widget, QEvent.Type.MouseButtonPress, 120, 110)
    _mouse(widget, QEvent.Type.MouseMove, 121, 112)
    _mouse(widget, QEvent.Type.MouseButtonRelease, 121, 112)
    assert events == []


def test_a_lost_release_ends_the_drag(qapp) -> None:
    widget, events = _chart()
    _mouse(widget, QEvent.Type.MouseButtonPress, 120, 110)
    _mouse(widget, QEvent.Type.MouseMove, 120, 80)
    _mouse(widget, QEvent.Type.MouseMove, 120, 40, held=False)
    assert [kind for kind, _v in events] == ["start", "end"]


@pytest.mark.parametrize("off", ["slide", "flat", "peek", "plate"])
def test_the_chart_takes_no_drag_where_it_is_not_the_print(qapp, off) -> None:
    widget, events = _chart()
    if off == "slide":
        widget.set_traceable(False)
    elif off == "flat":
        widget._flat = True
    elif off == "peek":
        widget.set_show_print(False)
    else:
        widget.setProperty(ON_PLATE, True)
    _mouse(widget, QEvent.Type.MouseButtonPress, 120, 110)
    _mouse(widget, QEvent.Type.MouseMove, 120, 60)
    assert events == [] and not widget.testAttribute(Qt.WidgetAttribute.WA_SetCursor)


def test_the_traced_zone_follows_the_curve_under_a_still_pointer(qapp) -> None:
    from negpy.features.exposure.models import ExposureConfig

    widget, _events = _chart()
    widget.update_curve(ExposureConfig())
    zones: list = []
    widget.zone_traced.connect(zones.append)
    _mouse(widget, QEvent.Type.MouseMove, 120, 110, held=False)
    widget.update_curve(ExposureConfig(density=0.0))
    assert len(zones) == 2 and zones[1] > zones[0]
