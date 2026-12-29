"""The proof view on a real canvas: one zoom for every cell, clicks, drags and the frame's own zoom."""

from dataclasses import replace
from unittest.mock import MagicMock

import numpy as np
import pytest
from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt6.QtGui import QColor, QKeyEvent, QWheelEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from negpy.desktop.proof_session import ProofSession
from negpy.desktop.session import AppState
from negpy.desktop.view.canvas.widget import ImageCanvas
from negpy.desktop.view.keyboard_shortcuts import _step_file
from negpy.desktop.view.styles.templates import contrast
from negpy.desktop.view.styles.theme import THEME
from negpy.features.exposure.models import ExposureConfig
from negpy.features.proof.logic import MEDIUM, ProofKind, ring_cells, source_window, tone_cells
from negpy.kernel.system.config import APP_CONFIG

_LEFT = Qt.MouseButton.LeftButton


def _frame(level: float) -> np.ndarray:
    frame = np.full((80, 120, 3), level, np.float32)
    frame[:, 60:] = level / 2  # a vertical edge in the middle of the picture
    return frame


@pytest.fixture
def canvas(qapp):
    state = AppState()
    c = ImageCanvas(state)
    c.resize(900, 620)
    c.show()
    c.update_buffer(_frame(0.5), "Adobe RGB", content_rect=(0, 0, 120, 80))
    yield c
    c.close()
    c.deleteLater()


def _open(canvas, printed=9) -> ProofSession:
    proof = ProofSession(ProofKind.TONE, cells=tone_cells(ExposureConfig(), MEDIUM))
    for i, cell in enumerate(proof.cells[:printed]):
        proof.frames[cell.exposure] = _frame(0.3 + 0.07 * i)
    canvas.state.proof = proof
    canvas.proof_view.sync()
    return proof


def _center(view, index) -> QPoint:
    return view._rects()[index].center().toPoint()


def _wheel(canvas, pos: QPointF, notches: int) -> None:
    """Negative notches zoom in, as on a trackpad. Sent to the canvas: Qt passes only real wheel events up from the view."""
    view = canvas.proof_view
    QApplication.sendEvent(
        canvas,
        QWheelEvent(
            view.mapTo(canvas, pos),
            view.mapToGlobal(pos),
            QPoint(),
            QPoint(0, 120 * notches),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        ),
    )


def test_it_covers_the_canvas_while_a_proof_is_up_and_goes_with_it(canvas):
    view = canvas.proof_view
    assert view.isHidden()
    _open(canvas)
    assert view.isVisible() and view.size() == canvas.overlay.size()
    canvas.resize(700, 500)
    QApplication.processEvents()
    assert view.size() == canvas.overlay.size()
    canvas.state.proof = None
    view.sync()
    assert view.isHidden() and not view._images


def test_it_waits_for_the_center(canvas):
    _open(canvas, printed=0)
    assert canvas.proof_view.isHidden()


def test_a_click_picks_its_cell_and_the_center_takes_none(canvas):
    _open(canvas)
    picked: list = []
    canvas.proof_picked.connect(picked.append)
    view = canvas.proof_view
    for index in (0, 3, 8):
        QTest.mouseClick(view, _LEFT, pos=_center(view, index))
    QTest.mouseClick(view, _LEFT, pos=QPoint(1, 1))
    assert picked == [3, 8]


def test_a_cell_still_printing_takes_no_click(canvas):
    _open(canvas, printed=2)
    picked: list = []
    canvas.proof_picked.connect(picked.append)
    view = canvas.proof_view
    QTest.mouseClick(view, _LEFT, pos=_center(view, 5))
    QTest.mouseClick(view, _LEFT, pos=_center(view, 1))
    assert picked == [1]


def test_a_drag_moves_every_picture_and_picks_none(canvas):
    _open(canvas)
    picked: list = []
    canvas.proof_picked.connect(picked.append)
    view = canvas.proof_view
    view.zoom_at(4.0)
    start = _center(view, 2)
    QTest.mousePress(view, _LEFT, pos=start)
    QTest.mouseMove(view, start + QPoint(30, 0))
    QTest.mouseMove(view, start + QPoint(40, 12))
    QTest.mouseRelease(view, _LEFT, pos=start + QPoint(40, 12))
    rect = view._rects()[0]
    assert view._pan == pytest.approx((40 / rect.width(), 12 / rect.height()))
    assert picked == []


def test_the_wheel_zooms_all_cells_about_the_point_under_the_pointer(canvas):
    _open(canvas)
    view = canvas.proof_view
    rect = view._rects()[4]
    pos = QPointF(rect.x() + rect.width() * 0.25, rect.y() + rect.height() * 0.75)

    def under() -> tuple:
        x, y, w, h = source_window(view.zoom, *view._pan)
        return x + 0.25 * w, y + 0.75 * h

    before, canvas_zoom = under(), canvas.zoom_level
    _wheel(canvas, pos, -2)
    assert view.zoom > 1.0 and under() == pytest.approx(before)
    assert canvas.zoom_level == canvas_zoom


def test_zoom_and_pan_leave_the_tiles_where_they_are(canvas):
    _open(canvas)
    view = canvas.proof_view
    tiles = view._rects()
    view.zoom_at(4.0, tiles[2].center())
    start = _center(view, 2)
    QTest.mousePress(view, _LEFT, pos=start)
    QTest.mouseMove(view, start + QPoint(50, 20))
    QTest.mouseRelease(view, _LEFT, pos=start + QPoint(50, 20))
    assert view._pan != (0.0, 0.0)
    assert view._rects() == tiles


def test_zoom_stops_at_fit_and_at_the_canvas_maximum(canvas):
    _open(canvas)
    view = canvas.proof_view
    view.zoom_at(1000.0)
    assert view.zoom == APP_CONFIG.canvas_zoom_max
    view.zoom_at(0.1)
    assert view.zoom == 1.0 and view._pan == (0.0, 0.0)


def test_it_opens_on_what_the_canvas_showed_and_leaves_that_alone(canvas):
    canvas._commit_anchored_zoom(3.0, QPointF(380.0, 260.0))
    seen = canvas.overlay.visible_content()
    _open(canvas)
    view = canvas.proof_view
    x, y, w, h = source_window(view.zoom, *view._pan)
    assert view.zoom == pytest.approx(3.0, rel=0.05)
    assert (x + w / 2, y + h / 2) == pytest.approx((seen.center().x(), seen.center().y()))
    view.zoom_at(1.0)
    canvas.state.proof = None
    view.sync()
    assert canvas.zoom_level == 3.0


def test_the_zoom_menu_drives_the_view_and_reads_it(canvas):
    _open(canvas)
    seen: list = []
    canvas.zoom_changed.connect(seen.append)
    canvas.zoom_to_percent(400)
    assert canvas.current_zoom_percent() == 400
    assert seen == [canvas.proof_view.zoom]
    canvas.fit_to_window()
    assert canvas.proof_view.zoom == 1.0


def test_the_cells_show_the_same_part_of_their_own_picture(canvas):
    proof = _open(canvas)
    view = canvas.proof_view
    view.zoom_at(4.0)
    shot = view.grab().toImage()
    scale = shot.width() / view.width()

    def at(index, fx) -> QColor:
        rect = view._rects()[index]
        return shot.pixelColor(int((rect.x() + fx * rect.width()) * scale), int((rect.y() + 0.7 * rect.height()) * scale))

    for i in range(len(proof.cells)):
        assert at(i, 0.45).lightness() > at(i, 0.55).lightness(), "the edge stands in the middle of every cell"
    assert at(8, 0.3).lightness() > at(1, 0.3).lightness()


def test_a_cell_still_printing_shows_a_plain_tile(canvas):
    """A faded picture under the label Harder reads as a soft print."""
    _open(canvas, printed=1)
    view = canvas.proof_view
    shot = view.grab().toImage()
    scale = shot.width() / view.width()

    def across(index) -> set:
        rect = view._rects()[index]
        y = int((rect.bottom() - 12) * scale)
        return {shot.pixelColor(int((rect.x() + fx * rect.width()) * scale), y).name() for fx in (0.2, 0.5, 0.8)}

    assert len(across(0)) > 1 and len(across(5)) == 1


@pytest.mark.parametrize("size", [(900, 620), (460, 420), (1400, 500)])
@pytest.mark.parametrize("kind", [ProofKind.TONE, ProofKind.COLOR])
def test_the_words_lie_outside_the_pictures(canvas, kind, size):
    proof = _open(canvas)
    canvas.proof_view.resize(*size)
    if kind is ProofKind.COLOR:
        proof.kind, proof.cells = kind, ring_cells(ExposureConfig(), MEDIUM, 0)
        proof.frames = {cell.exposure: _frame(0.5) for cell in proof.cells}
        canvas.proof_view.sync()
    view = canvas.proof_view
    rects, lines = view._place()
    assert lines
    shot = view.grab().toImage()
    scale = shot.width() / view.width()
    ground = view._background().name()

    def colors(x0, y0, x1, y1) -> set:
        steps = [i / 40 for i in range(41)]
        return {shot.pixelColor(int((x0 + (x1 - x0) * u) * scale), int((y0 + (y1 - y0) * v) * scale)).name() for u in steps for v in steps}

    for r in rects:
        assert len(colors(r.x() + 4, r.y() + 4, r.x() + r.width() * 0.4, r.bottom() - 4)) == 1
    if kind is ProofKind.TONE:
        left, top = min(r.x() for r in rects), min(r.y() for r in rects)
        assert len(colors(left, 0, max(r.right() for r in rects), top - 4)) > 1, "column headings"
        assert len(colors(0, top, left - 4, max(r.bottom() for r in rects))) > 1, "row headings"
    else:
        for r in rects:
            assert len(colors(r.x(), r.bottom() + 6, r.right(), r.bottom() + 22)) > 1
    edges = (
        colors(0, 0, view.width() - 1, 1)
        | colors(0, 0, 1, view.height() - 1)
        | colors(view.width() - 2, 0, view.width() - 1, view.height() - 1)
    )
    assert edges == {ground}


def test_the_headings_name_the_controls_with_their_value_now(canvas):
    proof = _open(canvas)
    view = canvas.proof_view
    canvas.state.config = replace(canvas.state.config, exposure=replace(ExposureConfig(), grade=103.0, density=0.89))
    view.sync()
    at = [cell.slot for cell in proof.cells]
    assert {at[i]: words for i, *words in view._columns} == {
        (0, 0): ["ISO-R Grade", "103"],
        (-1, 0): ["Softer", "+10"],
        (1, 0): ["Harder", "-10"],
    }
    assert {at[i]: words for i, *words in view._rows} == {
        (0, 0): ["Print Density", "0.89"],
        (0, -1): ["Lighter", "-0.2"],
        (0, 1): ["Darker", "+0.2"],
    }
    proof.cells = [cell for cell in proof.cells if cell.slot[0] <= 0]
    view.sync()
    assert [name for _, name, _ in view._columns] == ["ISO-R Grade", "Softer"], "no heading for a column that a slider's end removes"


def _pick(canvas, **moved) -> None:
    """A pick moves these fields of the edit."""
    state = canvas.state
    state.proof.picks.append((state.config.exposure, None))
    state.config = replace(state.config, exposure=replace(state.config.exposure, **moved))


def test_the_picks_are_told_as_a_distance_from_the_start(canvas):
    _open(canvas)
    overlay = canvas.overlay
    assert overlay.proof_moves() == []
    grade = canvas.state.config.exposure.grade
    _pick(canvas, grade=grade - 10)
    _pick(canvas, grade=grade - 20, shadow_magenta=0.1)
    assert overlay.proof_moves() == [f"ISO-R Grade {grade:g} → {grade - 20:g}", "Shadows CMY C0 M0 Y0 → C0 M0.1 Y0"]
    _pick(canvas, grade=grade, shadow_magenta=0.0)
    assert overlay.proof_moves() == []


def test_the_distance_gives_the_values_the_sliders_show_and_only_of_what_was_picked(canvas, monkeypatch):
    """Under an auto the sliders show the metered value, which moves with other settings."""
    _open(canvas)
    exposure = canvas.state.config.exposure
    monkeypatch.setattr(
        "negpy.desktop.view.canvas.overlay.shown_values",
        lambda conf, _meters: {"density": conf.exposure.density - 0.1062, "shadow_density": conf.exposure.density / 10},
    )
    _pick(canvas, density=exposure.density + 0.2)
    was, now = exposure.density - 0.1062, exposure.density + 0.0938
    assert canvas.overlay.proof_moves() == [f"Print Density {round(was, 2):g} → {round(now, 2):g}"]


def test_no_words_where_the_pictures_are_small(canvas):
    _open(canvas)
    canvas.proof_view.resize(200, 180)
    assert canvas.proof_view._place()[1] == 0


@pytest.mark.parametrize("ground", ["black", "dark_grey", "mid_grey", "light_grey", "white"])
def test_the_center_marks_read_on_every_canvas_background(canvas, ground):
    _open(canvas)
    view, bg = canvas.proof_view, getattr(THEME, f"canvas_bg_{ground}")
    canvas.set_background_color(*QColor(bg).getRgbF()[:3])
    shot = view.grab().toImage()
    scale = shot.width() / view.width()
    center = view._rects()[0]
    for corner, dx, dy in ((center.topLeft(), 1, -1), (center.bottomRight(), -1, 1)):
        # Down through the horizontal arm, in the gap beside the print.
        column = [shot.pixelColor(round((corner.x() + 6 * dx) * scale), round((corner.y() + i / 4 * dy) * scale)) for i in range(4, 24)]
        assert max(contrast(c.name(), bg) for c in column) >= 3
        assert all(c.hsvSaturation() < 20 for c in column), "a colored mark shifts how the print reads"


def test_the_spinner_turns_only_while_a_cell_prints(canvas):
    proof = _open(canvas, printed=1)
    view = canvas.proof_view
    assert view._spin_timer.isActive()
    view._advance_spinner()
    assert view._spin_angle > 0
    for cell in proof.cells:
        proof.frames[cell.exposure] = _frame(0.5)
    view.sync()
    assert not view._spin_timer.isActive()
    proof.frames.clear()  # a turned photo prints the center again too
    view.sync()
    assert view._spin_timer.isActive()
    canvas.state.proof = None
    view.sync()
    assert not view._spin_timer.isActive()


def _open_away_from_the_pointer(canvas, printed=9) -> ProofSession:
    """The frame starts under the pointer when it rests on a version."""
    proof = _open(canvas, printed)
    canvas.proof_view.leaveEvent(QEvent(QEvent.Type.Leave))
    return proof


def _key(canvas, *keys) -> None:
    for key in keys:
        QApplication.sendEvent(canvas.proof_view, QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier))


def test_the_arrows_frame_a_version_space_picks_it_and_enter_keeps(canvas):
    proof = _open_away_from_the_pointer(canvas)
    picked, kept = [], []
    canvas.proof_picked.connect(picked.append)
    canvas.proof_kept.connect(lambda: kept.append(True))
    _key(canvas, Qt.Key.Key_Space)
    assert picked == [], "the center takes no pick"
    _key(canvas, Qt.Key.Key_Right, Qt.Key.Key_Up)
    assert picked == []
    _key(canvas, Qt.Key.Key_Space, Qt.Key.Key_Return)
    assert [proof.cells[i].slot for i in picked] == [(1, -1)] and kept == [True]


def test_the_frame_keeps_its_place_through_a_round_until_the_pointer_moves(canvas):
    proof = _open_away_from_the_pointer(canvas)
    view = canvas.proof_view
    _key(canvas, Qt.Key.Key_Down)
    proof.cells = [proof.cells[0], *reversed(proof.cells[1:])]
    view.sync()
    assert proof.cells[view._hover].slot == (0, 1)
    QTest.mouseMove(view, _center(view, 2))
    assert view._hover == 2


def test_the_file_step_keys_move_the_frame_while_a_proof_is_open(canvas):
    """Left and Right are the previous and next photo, and a shortcut takes the key before the view."""
    proof = _open_away_from_the_pointer(canvas)
    window, controller = MagicMock(canvas=canvas), MagicMock(state=canvas.state)
    _step_file(window, controller, 1)
    assert proof.cells[canvas.proof_view._hover].slot == (1, 0)
    controller.session.next_file.assert_not_called()
    canvas.state.proof = None
    _step_file(window, controller, 1)
    controller.session.next_file.assert_called_once_with()


def test_a_version_that_still_prints_can_be_framed_and_not_picked(canvas):
    _open_away_from_the_pointer(canvas, printed=1)
    picked: list = []
    canvas.proof_picked.connect(picked.append)
    _key(canvas, Qt.Key.Key_Left, Qt.Key.Key_Space)
    assert canvas.proof_view._hover and picked == []


def test_a_tiny_window_paints_and_takes_clicks(canvas):
    _open(canvas)
    canvas.setMinimumSize(1, 1)
    for size in ((40, 30), (8, 8)):
        canvas.resize(*size)
        QApplication.processEvents()
        canvas.proof_view.grab()
        QTest.mouseClick(canvas.proof_view, _LEFT, pos=QPoint(4, 4))


def test_a_new_round_replaces_the_pictures_it_does_not_reuse(canvas):
    proof = _open(canvas)
    view = canvas.proof_view
    view.grab()
    kept = proof.cells[1].exposure
    proof.frames = {kept: proof.frames[kept]}
    view.sync()
    assert set(view._images) == {kept}
    assert view.isVisible() and view._rects(), "the last center holds the layout until the next one is printed"


def test_closing_gives_the_keyboard_back_to_the_canvas(canvas):
    canvas.activateWindow()
    _open(canvas)
    QApplication.processEvents()
    assert canvas.proof_view.hasFocus()
    canvas.state.proof = None
    canvas.proof_view.sync()
    assert canvas.overlay.hasFocus()
