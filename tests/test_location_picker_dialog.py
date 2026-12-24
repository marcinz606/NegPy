"""Offline tests for the capture-location picker. Every network call is patched."""

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QEvent, QModelIndex, Qt  # noqa: E402
from PyQt6.QtGui import QFocusEvent  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from negpy.desktop.view.widgets.location_picker_dialog import LocationPickerDialog  # noqa: E402

if not QApplication.instance():
    _app = QApplication(sys.argv)


_TOKYO = {
    "display_name": "Tokyo, Japan",
    "lat": "35.6762",
    "lon": "139.6503",
    "address": {"city": "Tokyo", "state": "Tokyo", "country": "Japan"},
}


def _dialog(monkeypatch, **kwargs) -> LocationPickerDialog:
    """Lookups run inline: no thread may outlive the test and reach the network."""
    monkeypatch.setattr("negpy.services.maps.reverse_place", lambda *a, **k: None)
    monkeypatch.setattr("negpy.desktop.view.widgets.slippy_map.fetch_tile", lambda *a, **k: None)
    monkeypatch.setattr(
        "negpy.desktop.view.widgets.location_picker_dialog.reverse_place",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(
        "negpy.desktop.view.widgets.location_picker_dialog._run_lookup",
        lambda signals, lookup, done: None if signals.stopped else done(lookup()),
    )
    return LocationPickerDialog(**kwargs)


def test_opens_with_the_existing_location(monkeypatch) -> None:
    dlg = _dialog(monkeypatch, lat=35.6586, lon=139.7454, city="Tokyo", country="Japan")
    assert dlg.location() == (35.6586, 139.7454, "Tokyo", "", "Japan")
    assert dlg.map_view.pin() == (35.6586, 139.7454)


def _suggestions(dlg: LocationPickerDialog) -> list[str]:
    return dlg._suggestions.stringList()


def _choose(dlg: LocationPickerDialog, row: int) -> None:
    dlg._on_suggestion_chosen(dlg._suggestions.index(row, 0))


def test_search_result_sets_pin_and_place(monkeypatch) -> None:
    dlg = _dialog(monkeypatch)
    dlg._on_search_done([_TOKYO])
    assert _suggestions(dlg) == ["Tokyo, Japan"]
    _choose(dlg, 0)
    lat, lon, city, state, country = dlg.location()
    assert (round(lat, 4), round(lon, 4)) == (35.6762, 139.6503)
    assert (city, state, country) == ("Tokyo", "Tokyo", "Japan")


def test_empty_search_result_clears_the_suggestions(monkeypatch) -> None:
    dlg = _dialog(monkeypatch)
    dlg._on_search_done([_TOKYO])
    dlg._on_search_done([])
    assert _suggestions(dlg) == []
    assert "No place matched" in dlg.status_label.text()


def test_typing_searches_after_a_pause_and_not_per_keystroke(monkeypatch) -> None:
    """Nominatim allows one request a second, so the timer must absorb the keystrokes."""
    queries: list[str] = []
    monkeypatch.setattr(
        "negpy.desktop.view.widgets.location_picker_dialog.search_places",
        lambda query, **_kwargs: queries.append(query) or [],
    )
    dlg = _dialog(monkeypatch)

    for text in ("t", "to", "tok"):
        dlg.search_edit.setText(text)
        dlg._on_search_text_edited(text)

    assert queries == []
    assert dlg._search_timer.isActive() is True

    dlg._search_timer.timeout.emit()
    assert queries == ["tok"]


def test_a_too_short_query_never_searches(monkeypatch) -> None:
    queries: list[str] = []
    monkeypatch.setattr(
        "negpy.desktop.view.widgets.location_picker_dialog.search_places",
        lambda query, **_kwargs: queries.append(query) or [],
    )
    dlg = _dialog(monkeypatch)
    dlg.search_edit.setText("to")
    dlg._on_search_text_edited("to")
    assert dlg._search_timer.isActive() is False

    dlg._on_search()
    assert queries == []


def test_duplicate_display_names_collapse_to_one_suggestion(monkeypatch) -> None:
    dlg = _dialog(monkeypatch)
    dlg._on_search_done([_TOKYO, dict(_TOKYO)])
    assert _suggestions(dlg) == ["Tokyo, Japan"]


def test_choosing_nothing_leaves_the_place_alone(monkeypatch) -> None:
    dlg = _dialog(monkeypatch, city="Kyoto")
    dlg._on_search_done([_TOKYO])
    dlg._on_suggestion_chosen(QModelIndex())
    assert dlg.location()[2] == "Kyoto"


def test_pasted_map_link_moves_the_pin(monkeypatch) -> None:
    dlg = _dialog(monkeypatch)
    dlg.coords_edit.setText("https://www.openstreetmap.org/#map=13/49.5/19.5")
    dlg._on_coords_edited()
    assert dlg.map_view.pin() == (49.5, 19.5)
    assert dlg.location()[:2] == (49.5, 19.5)


def test_unparsable_coordinates_are_reported_and_not_applied(monkeypatch) -> None:
    dlg = _dialog(monkeypatch)
    dlg.coords_edit.setText("somewhere nice")
    dlg._on_coords_edited()
    assert dlg.location()[:2] == (None, None)
    assert "not recognized" in dlg.status_label.text()


def test_clicking_the_map_fills_place_from_reverse_lookup(monkeypatch) -> None:
    dlg = _dialog(monkeypatch)
    dlg._on_pin_moved(35.6762, 139.6503)
    dlg._on_reverse_done(dlg._reverse_token, _TOKYO)
    assert dlg.location()[2:] == ("Tokyo", "Tokyo", "Japan")


def test_stale_reverse_lookup_is_ignored(monkeypatch) -> None:
    dlg = _dialog(monkeypatch, city="Kyoto")
    dlg._on_pin_moved(35.6762, 139.6503)
    dlg._on_reverse_done(dlg._reverse_token - 1, _TOKYO)
    assert dlg.location()[2] == "Kyoto"


def test_reverse_failure_keeps_the_coordinates(monkeypatch) -> None:
    dlg = _dialog(monkeypatch)
    dlg._on_pin_moved(35.6762, 139.6503)
    dlg._on_reverse_done(dlg._reverse_token, None)
    assert dlg.location()[:2] == (35.6762, 139.6503)
    assert "unavailable" in dlg.status_label.text()


def test_centre_frames_the_view_without_claiming_the_place(monkeypatch) -> None:
    """A scan file's coordinates say where it was digitized, not where it was shot."""
    dlg = _dialog(monkeypatch, center=(35.6762, 139.6503))
    assert dlg.map_view.pin() is None
    assert dlg.location() == (None, None, "", "", "")
    assert dlg.map_view._center == (35.6762, 139.6503)
    assert "scan file" in dlg.status_label.text()


def test_an_existing_place_wins_over_the_centre(monkeypatch) -> None:
    dlg = _dialog(monkeypatch, lat=35.6586, lon=139.7454, center=(0.0, 0.0))
    assert dlg.map_view.pin() == (35.6586, 139.7454)


def _press_return(dlg: LocationPickerDialog) -> None:
    QTest.keyClick(dlg.search_edit, Qt.Key.Key_Return)


def test_return_in_the_search_field_searches_and_keeps_the_dialog_open(monkeypatch) -> None:
    queries: list[str] = []
    monkeypatch.setattr(
        "negpy.desktop.view.widgets.location_picker_dialog.search_places",
        lambda query: queries.append(query) or [_TOKYO],
    )
    dlg = _dialog(monkeypatch)
    dlg.show()
    dlg.search_edit.setText("Tokyo")

    _press_return(dlg)

    assert queries == ["Tokyo"]
    assert dlg.isVisible()
    assert _suggestions(dlg) == ["Tokyo, Japan"]
    dlg.close()


def test_the_top_hit_is_highlighted_for_the_next_return(monkeypatch) -> None:
    dlg = _dialog(monkeypatch)
    dlg.show()
    dlg._on_search_done([_TOKYO, dict(_TOKYO, display_name="Tokyo, Ohio")])

    assert dlg._completer.popup().currentIndex().row() == 0
    dlg.close()


def test_closing_never_waits_on_a_stalled_lookup(monkeypatch) -> None:
    import threading
    import time

    release = threading.Event()
    monkeypatch.setattr(
        "negpy.desktop.view.widgets.location_picker_dialog.search_places",
        lambda q: release.wait(10) and [],
    )
    monkeypatch.setattr("negpy.desktop.view.widgets.slippy_map.fetch_tile", lambda *a, **k: None)
    dlg = LocationPickerDialog()
    dlg.search_edit.setText("Tokyo")
    dlg._on_search()

    t0 = time.monotonic()
    dlg.reject()
    assert time.monotonic() - t0 < 1.0
    release.set()


def test_the_map_requests_tiles_again_after_hide_and_show(monkeypatch) -> None:
    import time

    from negpy.desktop.view.widgets import slippy_map

    started: list = []
    monkeypatch.setattr(slippy_map, "_fetch_tile_job", lambda signals, *key: started.append(key))
    view = slippy_map.SlippyMapWidget()
    view._request((3, 1, 1))
    view.shutdown()  # The fetch lands while hidden and is dropped.
    view._signals.stopped = False
    view._request((3, 1, 1))
    deadline = time.monotonic() + 2.0
    while len(started) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert started == [(3, 1, 1), (3, 1, 1)]


def test_the_search_filter_lets_events_pass_while_the_collector_tears_the_dialog_down(monkeypatch):
    # A collected dialog loses its attributes before Qt destroys the children that still
    # send it events. An exception here would make PyQt6 abort the process.
    dlg = _dialog(monkeypatch)
    edit = dlg.search_edit
    vars(dlg).clear()

    assert dlg.eventFilter(edit, QFocusEvent(QEvent.Type.FocusOut)) is False
