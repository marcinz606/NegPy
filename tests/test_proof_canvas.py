"""The proof view on a real canvas: one zoom for every cell, clicks, drags and the frame's own zoom."""

import re
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PyQt6.QtCore import QEvent, QPoint, QPointF, QRect, Qt
from PyQt6.QtGui import QColor, QKeyEvent, QMouseEvent, QWheelEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QWidget

from negpy.desktop.converters import ImageConverter
from negpy.desktop.proof_session import ProofSession
from negpy.desktop.session import AppState
from negpy.desktop.view.canvas.proof_view import _GLIDE_MS
from negpy.desktop.view.canvas.widget import ImageCanvas
from negpy.desktop.view.keyboard_shortcuts import _context_cancel, _step_file
from negpy.desktop.view.styles.templates import bar_inks, contrast
from negpy.desktop.view.styles.theme import THEME
from negpy.features.exposure.models import ExposureConfig
from negpy.features.proof.logic import (
    MEDIUM,
    ProofKind,
    in_order,
    paper_cells,
    paper_order,
    ring_cells,
    source_window,
    tone_cells,
)
from negpy.kernel.system.config import APP_CONFIG

_LEFT = Qt.MouseButton.LeftButton


def _frame(level: float) -> np.ndarray:
    frame = np.full((80, 120, 3), level, np.float32)
    frame[:, 60:] = level / 2  # a vertical edge in the middle of the picture
    return frame


def _picture(level: float) -> list:
    return [ImageConverter.to_qimage(_frame(level), "Adobe RGB")]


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
    # Qt goes on counting a button that a test left pressed, and the pointer of a later test would seem to drag.
    hand = QWidget()
    for button in (_LEFT, Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
        QTest.mouseRelease(hand, button)


def _open(canvas, printed=9) -> ProofSession:
    proof = ProofSession(ProofKind.TONE, cells=tone_cells(ExposureConfig(), MEDIUM))
    for i, cell in enumerate(proof.cells[:printed]):
        proof.frames[cell.exposure] = _picture(0.3 + 0.07 * i)
    canvas.state.proof = proof
    canvas.proof_view.sync()
    return proof


def _center(view, index) -> QPoint:
    return view._rects()[index].center().toPoint()


def _wheel(
    canvas, pos: QPointF, notches: float, held=Qt.KeyboardModifier.NoModifier, phase=Qt.ScrollPhase.NoScrollPhase, sideways=False
) -> None:
    """Negative notches zoom in, as on a trackpad. Sent to the canvas: Qt passes only real wheel events up from the view."""
    view = canvas.proof_view
    QApplication.sendEvent(
        canvas,
        QWheelEvent(
            view.mapTo(canvas, pos),
            view.mapToGlobal(pos),
            QPoint(),
            QPoint(round(120 * notches), 0) if sideways else QPoint(0, round(120 * notches)),
            Qt.MouseButton.NoButton,
            held,
            phase,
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
    assert view.isHidden() and not view._drawn and not view._drawn_cells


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


_PAPERS = (("Digital", (("neutral", "Neutral"), ("frontier", "Frontier"))), ("Paper", (("ektacolor", "Ektacolor"), ("portra", "Portra"))))


@pytest.fixture
def paper_page(canvas):
    """The print stocks, with the picks and the closing the controller does."""
    proof = ProofSession(ProofKind.PAPER, cells=paper_cells(ExposureConfig(paper_profile="neutral"), _PAPERS))
    for i, cell in enumerate(proof.cells[:3]):
        proof.frames[cell.exposure] = _picture(0.3 + 0.1 * i)
    canvas.state.proof, done = proof, []

    def pick(index):
        done.append(proof.cells[index].exposure.paper_profile)
        proof.cells = paper_cells(proof.cells[index].exposure, _PAPERS)
        canvas.proof_view.sync()

    def keep():
        done.append("keep")
        canvas.state.proof = None
        canvas.proof_view.sync()

    canvas.proof_picked.connect(pick)
    canvas.proof_kept.connect(keep)
    canvas.proof_view.sync()
    return done


def _double_click(view, pos, end=None) -> None:
    QTest.mouseClick(view, _LEFT, pos=pos)
    QTest.mouseDClick(view, _LEFT, pos=pos)
    if end is not None:
        QTest.mouseMove(view, end)
    QTest.mouseRelease(view, _LEFT, pos=end or pos)


def test_a_double_click_on_a_paper_picks_it_and_closes_the_page(canvas, paper_page):
    view = canvas.proof_view
    paper = canvas.state.proof.cells[2].exposure.paper_profile
    _double_click(view, _center(view, 2))
    assert paper_page == [paper, "keep"] and view.isHidden()


def test_a_double_click_on_the_marked_paper_closes_the_page(canvas, paper_page):
    _double_click(canvas.proof_view, _center(canvas.proof_view, 0))
    assert paper_page == ["keep"]


def test_only_a_double_click_on_a_printed_paper_closes_the_page(canvas, paper_page):
    view = canvas.proof_view
    for _ in range(2):
        QTest.mouseClick(view, _LEFT, pos=_center(view, 0))
    _double_click(view, _center(view, 3))
    _double_click(view, QPoint(1, 1))
    _double_click(view, _center(view, 0), end=_center(view, 0) + QPoint(40, 0))
    QTest.mouseDClick(view, Qt.MouseButton.MiddleButton, pos=_center(view, 0))
    QTest.mouseRelease(view, Qt.MouseButton.MiddleButton, pos=_center(view, 0))
    QTest.mouseClick(view, _LEFT, pos=_center(view, 0))
    assert paper_page == [] and not view.isHidden()


def test_a_paper_printed_between_the_two_clicks_is_picked_alone(canvas, paper_page):
    view, proof = canvas.proof_view, canvas.state.proof
    cell = proof.cells[3].exposure
    QTest.mouseClick(view, _LEFT, pos=_center(view, 3))
    proof.frames[cell] = _picture(0.6)
    QTest.mouseDClick(view, _LEFT, pos=_center(view, 3))
    QTest.mouseRelease(view, _LEFT, pos=_center(view, 3))
    assert paper_page == [cell.paper_profile] and not view.isHidden()


def test_the_second_click_of_a_quick_pair_is_a_click_like_any_other_in_the_other_proofs(canvas):
    proof = _open(canvas)
    picked, kept = [], []
    canvas.proof_picked.connect(picked.append)
    canvas.proof_kept.connect(lambda: kept.append(True))
    view = canvas.proof_view
    _double_click(view, _center(view, 0))
    assert picked == []
    _double_click(view, _center(view, 3))
    proof.kind, proof.progress = ProofKind.PICK, object()
    _double_click(view, _center(view, 0))
    assert picked == [3, 3, 0, 0] and kept == []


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


def test_every_cell_still_printing_looks_the_same(canvas):
    """The name of the center is bold, the words on the tiles are not."""
    _open(canvas, printed=1)
    view = canvas.proof_view
    view._sync_hover(QPointF(-1, -1))
    shot, k = view.grab().toImage(), view.devicePixelRatioF()
    tiles = [shot.copy(QRect(*(int(v * k) for v in (r.x() + 2, r.y() + 2, r.width() - 4, r.height() - 4)))) for r in view._rects()[1:]]
    dark = [sum(tile.pixelColor(x, y).value() for x in range(tile.width()) for y in range(tile.height())) for tile in tiles]
    assert max(dark) - min(dark) < 0.001 * dark[0]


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
        proof.frames = {cell.exposure: _picture(0.5) for cell in proof.cells}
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
    state.proof.picks.append((state.config.exposure, None, ()))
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
        proof.frames[cell.exposure] = _picture(0.5)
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


def _key(canvas, *keys, held=Qt.KeyboardModifier.NoModifier) -> None:
    for key in keys:
        QApplication.sendEvent(canvas.proof_view, QKeyEvent(QEvent.Type.KeyPress, key, held))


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
    assert view.isVisible() and view._rects(), "the last center holds the layout until the next one is printed"
    shot = view.grab().toImage()
    scale = shot.width() / view.width()
    # Away from the middle, where the spinner turns.
    corners = [r.topLeft() + QPointF(r.width() / 8, r.height() / 8) for r in view._rects()]
    shown = [shot.pixelColor(int(c.x() * scale), int(c.y() * scale)).rgb() for c in corners]
    assert shown[1] != shown[0] and set(shown[2:]) == {shown[0]}, "its own picture, and plain tiles"


def test_closing_gives_the_keyboard_back_to_the_canvas(canvas):
    canvas.activateWindow()
    _open(canvas)
    QApplication.processEvents()
    assert canvas.proof_view.hasFocus()
    canvas.state.proof = None
    canvas.proof_view.sync()
    assert canvas.overlay.hasFocus()


def _asked(view, monkeypatch) -> list:
    asked: list = []
    monkeypatch.setattr(view, "update", lambda *a: asked.append(a[0] if a else view.rect()))
    return asked


@pytest.mark.parametrize("under_the_pointer", [False, True])
def test_a_picture_that_comes_repaints_its_own_cell(canvas, monkeypatch, under_the_pointer):
    view = canvas.proof_view
    proof = _open(canvas, printed=3)
    # Under the pointer it gets its frame with its picture, and that reaches past the cell.
    at = _center(view, 3) if under_the_pointer else QPoint(-500, -500)
    monkeypatch.setattr(view, "cursor", lambda: SimpleNamespace(pos=lambda: view.mapToGlobal(at)))
    view.sync()
    before = view.grab().toImage()
    asked = _asked(view, monkeypatch)
    proof.frames[proof.cells[3].exposure] = _picture(0.9)
    view.sync()
    cells = [rect.toAlignedRect() for rect in view._rects()]
    assert len(asked) == 1 and [i for i, cell in enumerate(cells) if asked[0].intersects(cell)] == [3]
    assert asked[0].contains(cells[3])
    # What lies outside the area it asked for did not change.
    after, k = view.grab().toImage(), before.devicePixelRatio()
    near = [int(v * k) for v in asked[0].adjusted(-30, -30, 30, 30).intersected(view.rect()).getRect()]
    every = [(x, y) for x in range(0, after.width(), 3) for y in range(0, after.height(), 3)]
    every += [(x, y) for x in range(near[0], near[0] + near[2]) for y in range(near[1], near[1] + near[3])]
    changed = [(x, y) for x, y in every if after.pixel(x, y) != before.pixel(x, y)]
    assert changed and all(asked[0].contains(int(x / k), int(y / k)) for x, y in changed)
    asked.clear()
    view.sync()
    assert not asked


def test_a_view_too_small_for_its_cells_takes_a_picture(canvas, monkeypatch):
    view = canvas.proof_view
    proof = _open(canvas, printed=3)
    monkeypatch.setattr(view, "cursor", lambda: SimpleNamespace(pos=lambda: QPoint(-500, -500)))
    view.sync()  # no frame that could move
    monkeypatch.setattr(view, "_place", lambda *_cells: ([], 0))
    proof.frames[proof.cells[3].exposure] = _picture(0.9)
    view.sync()
    view.grab()


def test_a_new_center_or_a_new_round_repaints_every_cell(canvas, monkeypatch):
    view = canvas.proof_view
    proof = _open(canvas, printed=1)
    asked = _asked(view, monkeypatch)
    center = proof.frames.pop(proof.cells[0].exposure)
    view.sync()
    proof.frames[proof.cells[0].exposure] = center
    view.sync()
    assert asked == [view.rect()]
    proof.cells = list(proof.cells)
    view.sync()
    assert asked == [view.rect()] * 2


def test_a_part_of_the_view_paints_as_the_whole_does(canvas):
    view = canvas.proof_view
    _open(canvas, printed=5)
    whole = view.grab().toImage()
    k = whole.devicePixelRatio()
    # Each cell, then parts of several, as the spinner and other windows ask for.
    areas = [view._reach(rect) for rect in view._rects()] + [view._rects()[8].toAlignedRect(), QRect(200, 150, 400, 300)]
    for area in areas:
        area = area.intersected(view.rect())
        part = view.grab(area).toImage()
        same = whole.copy(int(area.x() * k), int(area.y() * k), part.width(), part.height())
        same.setDevicePixelRatio(k)
        assert part.convertToFormat(same.format()) == same


def test_a_small_cell_draws_from_the_half_that_came_with_the_picture(canvas):
    view = canvas.proof_view
    proof = _open(canvas, printed=0)
    for cell in proof.cells:
        proof.frames[cell.exposure] = [
            ImageConverter.to_qimage(np.full((h, w, 3), v, np.float32)) for h, w, v in ((1066, 1600, 0.2), (533, 800, 0.8))
        ]
    view.sync()
    ratio = view.devicePixelRatioF()
    assert view._rects()[1].width() * ratio * 2 < 1600

    def lightness() -> int:
        shot = view.grab().toImage()
        return shot.pixelColor(int(_center(view, 1).x() * ratio), int(_center(view, 1).y() * ratio)).lightness()

    small = lightness()
    view.zoom_at(8.0)
    assert small > lightness()


def test_headings_that_change_repaint_the_whole_view(canvas, monkeypatch):
    view = canvas.proof_view
    _open(canvas)
    view.sync()  # takes the frame to the pointer, wherever that rests
    asked = _asked(view, monkeypatch)
    view.sync()
    assert not asked
    # The headings give the edit's own values.
    config = canvas.state.config
    canvas.state.config = replace(config, exposure=replace(config.exposure, density=config.exposure.density + 0.3))
    view.sync()
    assert asked == [view.rect()]


def test_a_frame_that_moves_to_another_version_repaints_the_whole_view(canvas, monkeypatch):
    """The keys hold a place, and a version can come to lie there."""
    view = canvas.proof_view
    proof = ProofSession(ProofKind.COLOR, cells=ring_cells(ExposureConfig(), MEDIUM, 0))
    proof.frames = {cell.exposure: _picture(0.5) for cell in proof.cells}
    canvas.state.proof = proof
    view.sync()
    view.leaveEvent(QEvent(QEvent.Type.Leave))
    _key(canvas, Qt.Key.Key_Right)
    held = view._hover
    asked = _asked(view, monkeypatch)
    other = next(i for i in range(1, len(proof.cells)) if i != held)
    proof.cells[held], proof.cells[other] = proof.cells[other], proof.cells[held]
    view.sync()
    assert view._hover == other and asked == [view.rect()]


# Paper Test Strip: page sizes and the order of the papers.

_LETTERS = [("Digital", "abcd"), ("Paper", "efghijk"), ("Print film", "lm")]
_CTRL, _ALT, _SHIFT = Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.AltModifier, Qt.KeyboardModifier.ShiftModifier


@pytest.fixture
def papers(canvas, monkeypatch):
    """A page of 13 papers, each named by a letter, with the pointer elsewhere and the controller's part of a new order."""
    view = canvas.proof_view
    monkeypatch.setattr(view, "cursor", lambda: SimpleNamespace(pos=lambda: view.mapToGlobal(QPoint(-500, -500))))
    groups = [(name, [(key, key.upper()) for key in keys]) for name, keys in _LETTERS]
    proof = ProofSession(ProofKind.PAPER, cells=paper_cells(replace(ExposureConfig(), paper_profile="a"), groups))
    proof.frames = {cell.exposure: _picture(0.3 + 0.04 * i) for i, cell in enumerate(proof.cells)}
    canvas.state.proof = proof
    proof.asked = []

    def reorder(order) -> None:
        proof.asked.append("".join(order))
        cells = paper_cells(replace(ExposureConfig(), paper_profile="a"), groups)
        proof.cells = cells if order == paper_order(cells) else in_order(cells, order)
        view.sync()

    canvas.proof_reordered.connect(reorder)
    view.sync()
    return proof


def _at(proof, paper) -> int:
    return next(i for i, cell in enumerate(proof.cells) if cell.exposure.paper_profile == paper)


def _middle(canvas, paper) -> QPoint:
    return _center(canvas.proof_view, _at(canvas.state.proof, paper))


def _rest(view) -> None:
    """Let everything that moves arrive."""
    for _ in range(200):
        if not view._frames.isActive():
            return
        view._advance(20)
    raise AssertionError("it never comes to rest")


def _lift(canvas, start: QPoint) -> None:
    QTest.mousePress(canvas.proof_view, _LEFT, pos=start)
    _drag(canvas, start + QPoint(12, 0))


def _drag(canvas, to: QPoint, held=_LEFT) -> None:
    view, pos = canvas.proof_view, QPointF(to)
    QApplication.sendEvent(
        view, QMouseEvent(QEvent.Type.MouseMove, pos, view.mapToGlobal(pos), Qt.MouseButton.NoButton, held, Qt.KeyboardModifier.NoModifier)
    )


def _slot(view, place: int) -> QPoint:
    """The middle of a place in one run of all papers."""
    cells = in_order(view.state.proof.cells, ())
    return view._place(cells)[0][next(i for i, cell in enumerate(cells) if cell.slot[0] == place)].center().toPoint()


def test_a_larger_page_scrolls_and_the_smallest_one_fits(canvas, papers):
    view = canvas.proof_view
    widths = [view._rects()[0].width()]
    assert view._bar.isHidden()
    for _ in range(20):
        view.enlarge(1)
        widths.append(view._rects()[0].width())
    grown = sorted(set(widths))
    assert len(grown) > 2 and widths == grown + [grown[-1]] * (len(widths) - len(grown))
    assert view._bar.isVisible() and view._bar.maximum() > 0
    view._bar.setValue(view._bar.maximum())
    last = view._rects()[_at(papers, "m")]
    assert view.height() - 40 < view._name_rect(last).bottom() <= view.height(), "the end of the page shows the last name"
    for _ in range(20):
        view.enlarge(-1)
    assert view._rects()[0].width() == widths[0] and view._bar.isHidden() and view._bar.value() == 0


def test_the_scroll_bar_takes_the_canvas_background(canvas, papers):
    view = canvas.proof_view
    view.enlarge(2)
    _rest(view)
    for ground in (THEME.canvas_bg_white, THEME.canvas_bg_black, THEME.canvas_bg_mid_grey):
        canvas.set_background_color(*QColor(ground).getRgbF()[:3])
        ground, handle = re.findall(r"background: (#\w{6})", view._bar.styleSheet())
        assert ground == view._background().name() and contrast(handle, ground) > 1.5


def test_the_other_proofs_have_one_page_size(canvas, papers):
    view = canvas.proof_view
    view.enlarge(2)
    canvas.state.proof = None
    view.sync()
    _open(canvas)
    rects = view._rects()
    assert view._bar.isHidden() and view._bar.maximum() == 0
    view.enlarge(1)
    assert view._rects() == rects
    canvas.state.proof = None
    view.enlarge(1)


def test_a_page_size_stays_for_the_next_photo_and_opens_on_the_marked_paper(canvas, papers):
    view = canvas.proof_view
    view.enlarge(2)
    width = view._rects()[0].width()
    canvas.state.proof = None
    view.sync()
    papers.cells = sorted(papers.cells, key=lambda cell: cell.exposure.paper_profile != "m")
    canvas.state.proof = papers
    view.sync()
    marked = view._rects()[0]
    assert marked.width() == width and marked.top() >= 0 and view._name_rect(marked).bottom() <= view.height()


def test_the_page_grows_about_the_framed_print(canvas, papers):
    view = canvas.proof_view
    _key(canvas, Qt.Key.Key_Down, Qt.Key.Key_Down)
    held = view._hover
    y = view._rects()[held].center().y()
    view.enlarge(1)
    assert view._hover == held and view._rects()[held].center().y() == pytest.approx(y, abs=view._rects()[held].height() / 2)
    for _ in range(4):
        view.enlarge(1)
        rect = view._rects()[held]
        assert rect.top() >= 0 and rect.bottom() <= view.height(), "still in view"


@pytest.mark.parametrize("steps", [1, -1])
def test_the_keys_choose_what_the_page_grows_about_each_time(canvas, papers, steps):
    view = canvas.proof_view
    _key(canvas, Qt.Key.Key_Right)
    view.enlarge(2)
    for _ in range(5):
        _key(canvas, Qt.Key.Key_Down)
    _rest(view)
    framed = view._hover
    view.enlarge(steps)
    assert framed == view._hover != 1 and _in_view(view, framed)


@pytest.mark.parametrize("by", ["keys", "pointer"])
def test_the_page_grows_about_another_print_in_view(canvas, papers, by):
    """Nothing scrolls between the two sizes."""
    view = canvas.proof_view
    view.enlarge(1)
    _rest(view)
    start, last = view._bar.value(), max(i for i in range(13) if _in_view(view, i))
    if by == "keys":
        view._hover = last - 1
        _key(canvas, Qt.Key.Key_Right)
    else:
        QTest.mouseMove(view, _center(view, last))
    assert view._hover == last and view._bar.value() == start
    view.enlarge(3)
    assert _in_view(view, last)


@pytest.mark.parametrize("by", ["round", "zoom", "print"])
def test_a_new_round_or_a_zoom_lets_the_page_grow_about_another_print(canvas, papers, monkeypatch, by):
    view = canvas.proof_view
    _point(view, monkeypatch, _middle(canvas, "c"))
    view.enlarge(2)
    _rest(view)
    framed = view._hover
    assert framed not in (None, _at(papers, "c")), "the page moved another print under the pointer"
    if by == "round":
        papers.cells = list(papers.cells)
    elif by == "zoom":
        view.zoom_at(1.1, QPointF(view.mapFromGlobal(view.cursor().pos())))
    view.sync()
    view.enlarge(2)
    assert _in_view(view, framed) == (by != "print"), "a print that arrives changes nothing"


def test_a_print_that_arrives_does_not_scroll_the_page_back(canvas, papers):
    view = canvas.proof_view
    view.enlarge(3)
    _key(canvas, Qt.Key.Key_Down)
    _rest(view)
    view._bar.setValue(view._bar.maximum())
    papers.frames = dict(papers.frames)
    view.sync()
    assert not view._frames.isActive() and view._bar.value() == view._bar.maximum()


def test_a_click_that_picks_nothing_lets_the_page_grow_about_its_print(canvas, papers):
    view = canvas.proof_view
    _key(canvas, Qt.Key.Key_Right)
    view.enlarge(1)
    _rest(view)
    last = max(i for i in range(13) if _in_view(view, i))
    QTest.mouseClick(view, Qt.MouseButton.RightButton, pos=_center(view, last))
    assert view._hover == last != 1
    view.enlarge(3)
    assert _in_view(view, last)


@pytest.mark.parametrize("y", [-40, 700])
def test_a_pointer_beside_the_view_frames_nothing(canvas, papers, monkeypatch, y):
    """The page goes on above and below the view."""
    view = canvas.proof_view
    view.enlarge(2)
    _rest(view)
    view._bar.setValue(300)
    at = QPoint(int(view._rects()[0].center().x()), y)
    assert any(rect.contains(QPointF(at)) for rect in view._rects())
    monkeypatch.setattr(view, "cursor", lambda: SimpleNamespace(pos=lambda: view.mapToGlobal(at)))
    view.enlarge(1)
    _rest(view)
    assert view._hover is None
    _key(canvas, Qt.Key.Key_Down)
    assert view._hover == view._beside(0, 0, 1) > 0, "the keys start from the marked print"


def test_the_page_follows_the_framed_print_through_an_undo(canvas, papers):
    view, orders = canvas.proof_view, [paper_order(papers.cells)]
    view.enlarge(3)
    _rest(view)
    for _ in range(4):
        _key(canvas, Qt.Key.Key_Down, held=_ALT)
        _rest(view)
        orders.append(paper_order(papers.cells))
    for order in orders[-2::-1]:
        canvas.proof_reordered.emit(order)
        _rest(view)
        assert papers.cells[view._hover].exposure.paper_profile == "a" and _in_view(view, view._hover)


def test_a_marked_print_at_the_edge_of_the_view_does_not_take_the_page_along(canvas, papers):
    view = canvas.proof_view
    view.enlarge(2)
    _rest(view)
    view._bar.setValue(int(view._rects()[0].bottom()) - 2)
    assert 0 < view._rects()[0].bottom() < 4
    view.enlarge(1)
    assert view._rects()[0].bottom() < 0


def test_with_no_print_framed_the_page_keeps_its_place(canvas, papers):
    view = canvas.proof_view
    view.enlarge(1)
    assert _in_view(view, 0), "about the marked print while that is in view"
    view._bar.setValue(view._bar.maximum())
    assert view._hover is None and view._rects()[0].bottom() < 0
    view.enlarge(1)
    assert view._bar.value() > view._bar.maximum() / 2


def test_the_pointers_print_stays_the_one_it_grows_about(canvas, papers, monkeypatch):
    """The first step takes the print away from under a resting pointer."""
    view = canvas.proof_view
    at = _middle(canvas, "k")
    monkeypatch.setattr(view, "cursor", lambda: SimpleNamespace(pos=lambda: view.mapToGlobal(at)))
    QTest.mouseMove(view, at)
    for _ in range(4):
        view.enlarge(1)
        _rest(view)
    rect = view._rects()[_at(papers, "k")]
    assert rect.top() >= 0 and rect.bottom() <= view.height()


def test_the_wheel_scrolls_the_page_and_zooms_the_photo_with_shift(canvas, papers, monkeypatch):
    view, pos = canvas.proof_view, QPointF(300, 300)
    for phase in (Qt.ScrollPhase.NoScrollPhase, Qt.ScrollPhase.ScrollUpdate):
        _wheel(canvas, pos, -1, phase=phase)
        assert view.zoom == 1.0 and view._bar.value() == 0
    _wheel(canvas, pos, -1, held=_SHIFT)
    assert view.zoom > 1.0, "also on a page that fits"
    view.zoom_at(1.0)
    _rest(view)
    view.enlarge(2)
    _rest(view)
    start, asked = view._bar.value(), _asked(view, monkeypatch)
    _wheel(canvas, pos, -1)
    assert view._bar.value() == start and not asked, "a notch glides"
    view._advance(16)
    assert start < view._bar.value() < start + 60 and view.rect() in asked
    _wheel(canvas, pos, -1)
    _rest(view)
    assert view._bar.value() == start + 2 * 60 and view.zoom == 1.0
    for held, sideways in ((_SHIFT, False), (_SHIFT, True)):
        view.zoom_at(1.0)
        _wheel(canvas, pos, -1, held=held, sideways=sideways)
        assert view.zoom > 1.0 and view._bar.value() == start + 2 * 60
    view.zoom_at(1.0)
    _wheel(canvas, pos, -1, sideways=True)
    assert view.zoom == 1.0 and view._bar.value() == start + 2 * 60


def test_ctrl_and_the_wheel_change_the_size_the_way_the_photo_zooms(canvas, papers, monkeypatch):
    view, pos = canvas.proof_view, QPointF(300, 300)
    _wheel(canvas, pos, -1, held=_CTRL)
    assert view._page()[3] == 1
    for _ in range(3):
        _wheel(canvas, pos, -0.25, held=_CTRL, phase=Qt.ScrollPhase.ScrollUpdate)
    assert view._page()[3] == 1
    _wheel(canvas, pos, -0.25, held=_CTRL, phase=Qt.ScrollPhase.ScrollUpdate)
    assert view._page()[3] == 2
    _wheel(canvas, pos, 2, held=_CTRL)
    assert view._page()[3] == 0
    monkeypatch.setattr(canvas.state, "invert_zoom_scroll", True, raising=False)
    _wheel(canvas, pos, 1, held=_CTRL)
    assert view._page()[3] == 1 and view.zoom == 1.0


def test_ctrl_and_the_wheel_zoom_the_photo_in_the_other_proofs(canvas):
    _open(canvas)
    _wheel(canvas, QPointF(300, 300), -1, sideways=True)
    assert canvas.proof_view.zoom == 1.0
    _wheel(canvas, QPointF(300, 300), -1, held=_CTRL)
    assert canvas.proof_view.zoom > 1.0


def test_a_sideways_wheel_with_shift_leaves_the_canvas_alone(canvas):
    before = canvas.zoom_level
    _wheel(canvas, QPointF(300, 300), -1, held=_SHIFT, sideways=True)
    assert canvas.zoom_level == before


def test_the_view_tells_which_page_sizes_are_left(canvas, papers):
    view, told = canvas.proof_view, []
    view.sizes_changed.connect(lambda *left: told.append(left))
    view.sync()
    assert told[-1] == (False, True)
    view.enlarge(1)
    assert told[-1] == (True, True)
    view.enlarge(9)
    assert told[-1] == (True, False)
    canvas.resize(2 * canvas.width(), 2 * canvas.height())
    QApplication.processEvents()
    assert view._page()[3] < len(view._page()[2]) - 1 and told[-1][1], "a larger window has room for larger pictures"
    canvas.state.proof = ProofSession(ProofKind.TONE, cells=tone_cells(ExposureConfig(), MEDIUM))
    view.sync()
    assert told[-1] == (False, False)


def test_a_trackpad_moves_the_page_with_the_fingers(canvas, papers):
    view, pos = canvas.proof_view, QPointF(300, 300)
    view.enlarge(2)
    _rest(view)
    start = view._bar.value()
    for _ in range(10):
        _wheel(canvas, pos, -0.05, phase=Qt.ScrollPhase.ScrollUpdate)
    assert view._bar.value() == start + 30 and not view._frames.isActive()


@pytest.mark.parametrize("steps", [(-1, -0.25), (-1, -0.25, -1, -0.25)])
def test_a_wheel_that_mixes_whole_and_partial_notches_loses_nothing(canvas, papers, steps):
    view = canvas.proof_view
    view.enlarge(3)
    _rest(view)
    view._bar.setValue(0)
    for notches in steps:
        _wheel(canvas, QPointF(300, 300), notches)
        view._advance(8)
    _rest(view)
    assert view._bar.value() == round(-sum(steps) * 60)


def test_the_reversed_wheel_reverses_the_zoom_alone(canvas, papers):
    view = canvas.proof_view
    canvas.state.invert_zoom_scroll = True
    view.enlarge(2)
    _rest(view)
    start = view._bar.value()
    _wheel(canvas, QPointF(300, 300), -1)
    _rest(view)
    assert view._bar.value() == start + 60


def test_the_scroll_bar_has_the_last_word_over_a_running_glide(canvas, papers):
    view = canvas.proof_view
    view.enlarge(3)
    _rest(view)
    _wheel(canvas, QPointF(300, 300), -3)
    view._advance(16)
    view._bar.setValue(5)
    _rest(view)
    assert view._bar.value() == 5


def test_a_dragged_print_makes_room_and_lands_where_it_is_dropped(canvas, papers):
    view = canvas.proof_view
    _lift(canvas, _middle(canvas, "f"))
    assert view._carry.order is None and view._rows, "over its own place nothing moves"
    to = _slot(view, 1)
    _drag(canvas, to)
    assert "".join(view._carry.order) == "afbcdeghijklm" and not view._rows, "one run without groups"
    assert view._shown()[_at(papers, "f")].contains(QPointF(to))
    assert not papers.asked
    QTest.mouseRelease(view, _LEFT, pos=to)
    assert papers.asked == ["afbcdeghijklm"] and view._carry is None
    landing = view._shown()[_at(papers, "f")]
    assert landing.contains(QPointF(to)) and landing != view._rects()[_at(papers, "f")], "it glides from the pointer"
    _rest(view)
    assert view._shown() == view._rects()


def test_a_drag_can_go_on_and_come_back(canvas, papers):
    view = canvas.proof_view
    home = _middle(canvas, "f")
    _lift(canvas, home)
    for place, order in ((0, "fabcdeghijklm"), (12, "abcdeghijklmf"), (7, "abcdeghfijklm"), (5, "abcdefghijklm")):
        _drag(canvas, _slot(view, place))
        assert "".join(view._carry.order) == order
    QTest.mouseRelease(view, _LEFT, pos=_slot(view, 5))
    assert papers.asked == [] and view._carry is None and view._rows, "the groups come back with the old order"


def test_a_print_glides_from_where_it_was_and_ends_at_its_place(canvas, papers):
    view = canvas.proof_view
    before = view._shown()
    _lift(canvas, _middle(canvas, "f"))
    _drag(canvas, _slot(view, 0))
    after = view._rects()
    moved = [i for i, (a, b) in enumerate(zip(before, after)) if a != b and i != _at(papers, "f")]
    assert len(moved) > 5
    assert all(view._shown()[i] == before[i] for i in moved)
    view._advance(60)
    for i in moved:
        x = view._shown()[i].x()
        assert min(before[i].x(), after[i].x()) - 1e-6 <= x <= max(before[i].x(), after[i].x()) + 1e-6
        assert view._shown()[i] not in (before[i], after[i])
    view._advance(200)
    assert all(view._shown()[i] == after[i] for i in moved) and not view._frames.isActive()


def test_a_drag_picks_nothing_and_a_click_still_does(canvas, papers):
    view, picked = canvas.proof_view, []
    canvas.proof_picked.connect(picked.append)
    _lift(canvas, _middle(canvas, "f"))
    _drag(canvas, _slot(view, 9))
    QTest.mouseRelease(view, _LEFT, pos=_slot(view, 9))
    _rest(view)
    assert picked == []
    QTest.mouseClick(view, _LEFT, pos=_middle(canvas, "c"))
    assert picked == [_at(papers, "c")]


@pytest.mark.parametrize("by_name", [False, True])
def test_zoomed_in_shift_and_a_drag_pan_and_a_drag_alone_moves_the_print(canvas, papers, by_name):
    view = canvas.proof_view
    view.zoom_at(3.0)
    start = _middle(canvas, "f")
    if by_name:
        start = view._name_rect(view._rects()[_at(papers, "f")]).center().toPoint()
    QTest.mousePress(view, _LEFT, _SHIFT, start)
    _drag(canvas, start + QPoint(30, 0))
    assert view._carry is None and view._pan[0] > 0
    QTest.mouseRelease(view, _LEFT, _SHIFT, start + QPoint(30, 0))
    assert papers.asked == []
    pan = view._pan
    _lift(canvas, start)
    _drag(canvas, _slot(view, 0))
    QTest.mouseRelease(view, _LEFT, pos=_slot(view, 0))
    assert papers.asked == ["fabcdeghijklm"] and view._pan == pan


def test_the_hand_tells_what_shift_and_a_drag_do(canvas, papers, monkeypatch):
    view, over = canvas.proof_view, _middle(canvas, "f")
    shapes, shown = {}, []
    monkeypatch.setattr(view, "setCursor", shown.append)
    for held in (Qt.KeyboardModifier.NoModifier, _SHIFT):
        monkeypatch.setattr(QApplication, "keyboardModifiers", lambda held=held: held)
        for zoom in (1.0, 3.0):
            view.zoom_at(zoom)
            _drag(canvas, over, held=Qt.MouseButton.NoButton)
            shapes[held, zoom] = shown[-1]
    assert shapes.pop((_SHIFT, 3.0)) == Qt.CursorShape.OpenHandCursor
    assert set(shapes.values()) == {Qt.CursorShape.PointingHandCursor}
    canvas.state.proof = proof = ProofSession(ProofKind.TONE, cells=tone_cells(ExposureConfig(), MEDIUM))
    proof.frames = {cell.exposure: _picture(0.5) for cell in proof.cells}
    view.sync()
    _drag(canvas, _center(view, 1), held=Qt.MouseButton.NoButton)
    assert view.zoom == 3.0 and shown[-1] == Qt.CursorShape.PointingHandCursor, "in the other proofs every drag pans"


def test_outside_the_view_and_with_esc_the_print_goes_home(canvas, papers, monkeypatch):
    view = canvas.proof_view
    window, controller = MagicMock(canvas=canvas), MagicMock(state=canvas.state)
    window.light_table_active.return_value = False
    shapes = []
    monkeypatch.setattr(view, "setCursor", shapes.append)
    _lift(canvas, _middle(canvas, "f"))
    _drag(canvas, _slot(view, 0))
    _rest(view)
    _drag(canvas, QPoint(-30, 200))
    assert view._carry.order is None and view._rows and view._faded == 0, "the group names fade in again"
    QTest.mouseRelease(view, _LEFT, pos=QPoint(-30, 200))
    assert papers.asked == []
    _rest(view)
    _lift(canvas, _middle(canvas, "f"))
    _drag(canvas, _slot(view, 0))
    _context_cancel(controller, window)
    controller.cancel_proof.assert_not_called()
    assert view._carry is None and shapes[-1] != Qt.CursorShape.ClosedHandCursor
    _rest(view)
    _drag(canvas, _slot(view, 4))
    QTest.mouseRelease(view, _LEFT, pos=_slot(view, 4))
    assert papers.asked == [] and view._carry is None, "the rest of that press drags nothing"
    _context_cancel(controller, window)
    controller.cancel_proof.assert_called_once_with()


def test_a_release_that_another_window_took_ends_the_drag(canvas, papers):
    view = canvas.proof_view
    _lift(canvas, _middle(canvas, "f"))
    _drag(canvas, _slot(view, 0))
    _drag(canvas, _slot(view, 3), held=Qt.MouseButton.NoButton)
    assert view._carry is None and papers.asked == []


@pytest.mark.parametrize("end", ["close", "round"])
def test_a_drag_ends_with_its_page_or_its_round(canvas, papers, end):
    view = canvas.proof_view
    _lift(canvas, _middle(canvas, "f"))
    _drag(canvas, _slot(view, 0))
    if end == "close":
        canvas.state.proof = None
    else:
        papers.cells = sorted(papers.cells, key=lambda cell: cell.exposure.paper_profile != "c")
    view.sync()
    assert view._carry is None
    _drag(canvas, _slot(view, 2) if end == "round" else QPoint(50, 50))
    assert view._carry is None and view._drag is None and papers.asked == []


def test_a_picture_that_comes_during_a_drag_joins_the_page(canvas, papers):
    view = canvas.proof_view
    late = papers.frames.pop(papers.cells[_at(papers, "f")].exposure)
    view.sync()
    _lift(canvas, _middle(canvas, "f"))
    _drag(canvas, _slot(view, 0))
    papers.frames[papers.cells[_at(papers, "f")].exposure] = late
    view.sync()
    assert view._carry is not None and "".join(view._carry.order).startswith("fa")
    view.grab()


def test_a_print_held_at_the_edge_scrolls_the_page(canvas, papers):
    view = canvas.proof_view
    view.enlarge(3)
    _rest(view)
    view._bar.setValue(0)
    _lift(canvas, _middle(canvas, "a"))
    low = QPoint(300, view.height() - 5)
    _drag(canvas, low)
    for _ in range(400):
        view._advance(20)
    assert view._bar.value() == view._bar.maximum()
    assert view._carry.order[-3:].count("a") == 1, "the page brought its end under the print"
    _drag(canvas, QPoint(300, 200))
    view._advance(300)
    assert not view._frames.isActive()


def test_the_wheel_scrolls_the_page_under_a_held_print(canvas, papers):
    view = canvas.proof_view
    view.enlarge(3)
    _rest(view)
    view._bar.setValue(0)
    _lift(canvas, _middle(canvas, "a"))
    at = QPoint(300, view.height() // 2)
    _drag(canvas, at)
    before = "".join(view._carry.order or "abcdefghijklm")
    _wheel(canvas, QPointF(at), -8)
    _rest(view)
    assert view._bar.value() == min(480, view._bar.maximum()) and "".join(view._carry.order) != before


def test_a_larger_page_takes_the_same_drag(canvas, papers):
    view = canvas.proof_view
    view.enlarge(1)
    _rest(view)
    _lift(canvas, _middle(canvas, "a"))
    _drag(canvas, _slot(view, 2))
    view.enlarge(1)
    _drag(canvas, _slot(view, 2))
    QTest.mouseRelease(view, _LEFT, pos=_slot(view, 2))
    assert papers.asked == ["bcadefghijklm"]


def test_a_print_dropped_where_the_groups_come_back_stays_in_view(canvas, papers):
    view = canvas.proof_view
    view.enlarge(2)
    canvas.proof_reordered.emit(list("abcdegfhijklm"))
    _rest(view)
    both = view._rects()[_at(papers, "f")] | view._rects()[_at(papers, "g")]
    view._bar.setValue(view._bar.value() + round(both.center().y() - view.height() / 2))
    to = _middle(canvas, "g")
    _lift(canvas, _middle(canvas, "f"))
    _drag(canvas, to)
    QTest.mouseRelease(view, _LEFT, pos=to)
    assert papers.asked[-1] == "abcdefghijklm" and view._rows
    _rest(view)
    assert _in_view(view, _at(papers, "f"))


def test_alt_and_the_arrows_move_the_framed_print(canvas, papers):
    view = canvas.proof_view
    _key(canvas, Qt.Key.Key_Right)
    assert papers.cells[view._hover].exposure.paper_profile == "b"
    _key(canvas, Qt.Key.Key_Right, held=_ALT)
    _key(canvas, Qt.Key.Key_Right, held=_ALT)
    assert papers.asked == ["acbdefghijklm", "acdbefghijklm"]
    assert papers.cells[view._hover].exposure.paper_profile == "b", "the frame goes along"
    _rest(view)
    _key(canvas, Qt.Key.Key_Down, held=_ALT)
    assert paper_order(papers.cells).index("b") > 4
    _key(canvas, Qt.Key.Key_Up, held=_ALT)
    assert paper_order(papers.cells).index("b") == 3
    for _ in range(3):
        _key(canvas, Qt.Key.Key_Left, held=_ALT)
    asked = len(papers.asked)
    _key(canvas, Qt.Key.Key_Left, Qt.Key.Key_Up, held=_ALT)
    assert paper_order(papers.cells)[0] == "b" and len(papers.asked) == asked, "it stops at the start"


def test_alt_and_an_arrow_move_nothing_in_the_other_proofs(canvas):
    proof = _open_away_from_the_pointer(canvas)
    asked: list = []
    canvas.proof_reordered.connect(asked.append)
    cells = list(proof.cells)
    _key(canvas, Qt.Key.Key_Right, held=_ALT)
    assert asked == [] and proof.cells == cells and canvas.proof_view._hover, "it frames a version, as without Alt"


def test_the_arrows_bring_a_print_into_view(canvas, papers):
    view = canvas.proof_view
    view.enlarge(3)
    _rest(view)
    for key in [Qt.Key.Key_Down] * 8 + [Qt.Key.Key_Up] * 8:
        _key(canvas, key)
        _rest(view)
        rect = view._rects()[view._hover]
        assert rect.top() >= 0 and view._name_rect(rect).bottom() <= view.height()


def test_a_page_at_rest_paints_the_same_however_it_got_there(canvas, papers):
    view = canvas.proof_view
    _lift(canvas, _middle(canvas, "f"))
    _drag(canvas, _slot(view, 1))
    QTest.mouseRelease(view, _LEFT, pos=_slot(view, 1))
    _rest(view)
    QTest.mouseMove(view, QPoint(1, view.height() - 1))
    moved = view.grab().toImage()
    canvas.state.proof = None
    view.sync()
    canvas.state.proof = papers
    view.sync()
    assert view.grab().toImage() == moved


@pytest.mark.parametrize("paper", ["f", "a"])
def test_what_a_drag_asks_to_repaint_is_all_that_changes(canvas, papers, monkeypatch, paper):
    """The marked paper takes its corner marks along."""
    view = canvas.proof_view
    _lift(canvas, _middle(canvas, paper))
    _drag(canvas, _slot(view, 1))
    _rest(view)
    before = view.grab().toImage()
    asked = _asked(view, monkeypatch)
    _drag(canvas, _slot(view, 1) + QPoint(6, 9))
    assert len(asked) == 1 and asked[0] != view.rect()
    after, k = view.grab().toImage(), before.devicePixelRatio()
    changed = [(x, y) for x in range(0, after.width(), 2) for y in range(0, after.height(), 2) if after.pixel(x, y) != before.pixel(x, y)]
    assert changed and all(asked[0].contains(int(x / k), int(y / k)) for x, y in changed)


def _groups() -> list:
    return [(name, [(key, key.upper()) for key in keys]) for name, keys in _LETTERS]


@pytest.mark.parametrize("size", [(1383, 714), (1200, 800), (900, 620), (700, 1100)])
def test_the_pictures_keep_their_size_when_the_groups_go(canvas, papers, size):
    """The page without groups comes in other sizes, with other numbers of pictures to a row."""
    view, grouped = canvas.proof_view, papers.cells
    view.resize(*size)
    for _ in range(6):
        view.enlarge(1)
        _rest(view)
        before = view._rects()[0].width()
        papers.cells = in_order(grouped, paper_order(grouped))
        view.sync()
        assert 0.75 < view._rects()[0].width() / before < 1.3
        papers.cells = grouped
        view.sync()
        assert view._rects()[0].width() == before


def test_the_page_that_fits_still_fits_a_smaller_window(canvas, papers):
    view = canvas.proof_view
    view.enlarge(1)
    view.enlarge(-1)
    view.resize(600, 420)
    assert view._bar.isHidden() and view._page()[3] == 0


def test_a_portrait_comes_as_large_as_the_landscape_before_it(canvas, papers):
    view = canvas.proof_view
    view.enlarge(2)
    edge = view._rects()[0].width()
    view._aspect = 1 / view._aspect
    assert 0.8 < view._rects()[0].height() / edge < 1.25


def test_the_page_grows_about_a_print_in_the_hand(canvas, papers):
    view = canvas.proof_view
    QTest.mouseMove(view, _middle(canvas, "h"))
    view.enlarge(1)
    pointed = view._bar.value()
    view.enlarge(-1)
    _rest(view)
    _lift(canvas, _middle(canvas, "h"))
    view.enlarge(1)
    assert view._bar.value() == pointed > 0, "as about the print under the pointer"
    for _ in range(2):
        view.enlarge(1)
    assert _in_view(view, _at(papers, "h"))


def test_the_wheel_over_the_scroll_bar_goes_to_the_page(canvas, papers):
    view = canvas.proof_view
    view.enlarge(2)
    _rest(view)
    pos, start = QPointF(5, 100), view._bar.value()
    none = Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase
    event = QWheelEvent(pos, view._bar.mapToGlobal(pos), QPoint(), QPoint(0, -120), *none, False)
    view._bar.wheelEvent(event)
    assert not event.isAccepted() and view._bar.value() == start


def test_a_double_click_that_turns_into_a_drag_moves_the_print(canvas, papers):
    view, picked, kept = canvas.proof_view, [], []
    canvas.proof_picked.connect(picked.append)
    canvas.proof_kept.connect(lambda: kept.append(True))
    start = _middle(canvas, "a")
    QTest.mouseClick(view, _LEFT, pos=start)
    QTest.mouseDClick(view, _LEFT, pos=start)
    _drag(canvas, start + QPoint(12, 0))
    _drag(canvas, _slot(view, 4))
    QTest.mouseRelease(view, _LEFT, pos=_slot(view, 4))
    assert papers.asked == ["bcdeafghijklm"] and picked == kept == []
    _rest(view)
    QTest.mouseClick(view, _LEFT, pos=_middle(canvas, "a"))
    assert kept == []


def test_a_double_click_closes_a_page_in_the_users_own_order(canvas, papers):
    view, kept = canvas.proof_view, []
    canvas.proof_kept.connect(lambda: kept.append(True))
    canvas.proof_reordered.emit(list("mlkjihgfedcba"))
    view.enlarge(2)
    _rest(view)
    at = _middle(canvas, "a")
    assert view.cell_at(QPointF(at)) == 0
    QTest.mouseDClick(view, _LEFT, pos=at)
    QTest.mouseRelease(view, _LEFT, pos=at)
    assert kept == [True]


@pytest.mark.parametrize("paper", ["g", "l"])
def test_a_drag_takes_the_print_it_was_pressed_on(canvas, papers, paper):
    view = canvas.proof_view
    _lift(canvas, _middle(canvas, "f"))
    _drag(canvas, _slot(view, 12))
    QTest.mouseRelease(view, _LEFT, pos=_slot(view, 12))
    view._advance(20)
    at = view._shown()[_at(papers, paper)].center().toPoint()
    QTest.mousePress(view, _LEFT, pos=at)
    pressed = papers.cells[view.cell_at(QPointF(at))].exposure.paper_profile
    view._advance(60)
    _drag(canvas, at + QPoint(12, 0))
    assert view._carry.paper == pressed


def test_a_drag_takes_its_print_from_a_page_that_still_scrolls(canvas, papers):
    view = canvas.proof_view
    view.enlarge(2)
    _rest(view)
    view._bar.setValue(0)
    rect = view._rects()[_at(papers, "b")]
    at = QPointF(rect.center().x(), rect.bottom() - 20).toPoint()
    _wheel(canvas, QPointF(at), -3)
    QTest.mousePress(view, _LEFT, pos=at)
    _rest(view)
    assert view.cell_at(QPointF(at)) != _at(papers, "b")
    _drag(canvas, at + QPoint(12, 0))
    assert view._carry.paper == "b"
    held = view._shown()[_at(papers, "b")]
    assert held.contains(QPointF(at)) and held.bottom() - at.y() < 30, "by the point that was pressed"


def test_a_drag_from_a_gap_leaves_a_zoomed_photo_in_place(canvas, papers):
    view, picked = canvas.proof_view, []
    canvas.proof_picked.connect(picked.append)
    view.zoom_at(3.0)
    rects = view._rects()
    gap = QPoint(round((rects[_at(papers, "f")].right() + rects[_at(papers, "g")].left()) / 2), round(rects[_at(papers, "f")].center().y()))
    pan = view._pan
    assert view.cell_at(QPointF(gap)) is None
    QTest.mousePress(view, _LEFT, pos=gap)
    _drag(canvas, gap + QPoint(30, 0))
    QTest.mouseRelease(view, _LEFT, pos=gap + QPoint(30, 0))
    assert view._pan == pan and picked == [] and papers.asked == []


@pytest.mark.parametrize("how", ["esc", "own place"])
def test_a_print_put_back_on_a_page_with_groups_is_in_view(canvas, papers, how):
    view = canvas.proof_view
    view.enlarge(1)
    _rest(view)
    view._bar.setValue(view._bar.maximum())
    start = _middle(canvas, "m")
    _lift(canvas, start)
    _drag(canvas, QPoint(start.x(), 2))
    assert view._carry.order and not view._rows
    if how == "esc":
        assert view.put_back()
        QTest.mouseRelease(view, _LEFT, pos=start)
    else:
        view._bar.setValue(view._bar.maximum())
        _drag(canvas, _slot(view, 12))
        assert view._carry.order == paper_order(papers.cells)
        QTest.mouseRelease(view, _LEFT, pos=_slot(view, 12))
    assert papers.asked == [] and view._rows
    _rest(view)
    assert _in_view(view, _at(papers, "m"))


def test_a_press_before_a_new_round_lifts_nothing(canvas, papers):
    view, start = canvas.proof_view, _middle(canvas, "f")
    QTest.mousePress(view, _LEFT, pos=start)
    papers.cells = [papers.cells[5], *papers.cells[:5], *papers.cells[6:]]
    view.sync()
    _drag(canvas, start + QPoint(12, 0))
    assert view._carry is None


def test_a_hand_that_trembles_still_clicks(canvas, papers):
    view, picked = canvas.proof_view, []
    canvas.proof_picked.connect(picked.append)
    start = _middle(canvas, "f")
    QTest.mousePress(view, _LEFT, pos=start)
    _drag(canvas, start + QPoint(QApplication.startDragDistance() - 1, 0))
    QTest.mouseRelease(view, _LEFT, pos=start)
    assert picked == [_at(papers, "f")] and papers.asked == []


def test_a_photo_a_hair_above_fit_still_lets_its_prints_move(canvas, papers):
    canvas.proof_view.zoom_at(1.005)
    _lift(canvas, _middle(canvas, "f"))
    assert canvas.proof_view._carry is not None


def test_enter_during_a_drag_keeps_the_order_as_it_was(canvas, papers):
    view, kept = canvas.proof_view, []
    canvas.proof_kept.connect(lambda: kept.append(True))
    _hold(canvas, "f")
    _key(canvas, Qt.Key.Key_Return)
    canvas.state.proof = None
    view.sync()
    assert kept == [True] and papers.asked == [] and view._carry is None


def test_a_double_click_closes_the_page_while_its_prints_glide(canvas, papers):
    view, kept = canvas.proof_view, []
    canvas.proof_kept.connect(lambda: kept.append(True))
    canvas.proof_reordered.emit(list("mlkjihgfedcba"))
    view._advance(20)
    at = view._shown()[0].center().toPoint()
    assert view._frames.isActive() and view.cell_at(QPointF(at)) == 0
    QTest.mouseDClick(view, _LEFT, pos=at)
    QTest.mouseRelease(view, _LEFT, pos=at)
    assert kept == [True]


def test_a_click_takes_the_print_it_was_pressed_on(canvas, papers):
    view, picked = canvas.proof_view, []
    canvas.proof_picked.connect(picked.append)
    view.enlarge(3)
    _rest(view)
    at = _middle(canvas, "a")
    QTest.mousePress(view, _LEFT, pos=at)
    view._bar.setValue(int(view._rects()[_at(papers, "m")].top()))
    assert view.cell_at(QPointF(at)) not in (None, 0)
    QTest.mouseRelease(view, _LEFT, pos=at)
    assert picked == []


def _names(view, left=None) -> int:
    """How much of the group names shows left of the pictures. Compared with the page without them, as a print
    can pass there on its way."""
    shot, k = view.grab().toImage(), view.devicePixelRatioF()
    with patch.object(view, "_draw_headings"):
        bare = view.grab().toImage()
    left = int(((left or min(r.x() for r in view._rects())) - 8) * k)
    spots = [(x, y) for x in range(0, left, 2) for y in range(0, shot.height(), 2)]
    return sum(abs(shot.pixelColor(x, y).value() - bare.pixelColor(x, y).value()) for x, y in spots)


def test_the_group_names_stay_while_the_groups_do(canvas, papers):
    view = canvas.proof_view
    there = _names(view)
    _lift(canvas, _middle(canvas, "f"))
    QTest.mouseRelease(view, _LEFT, pos=_middle(canvas, "f"))
    assert view._from and _names(view) == there > 0
    _rest(view)
    left = view._rects()[0].x()
    view.enlarge(1)
    assert _names(view, left) == pytest.approx(there, rel=0.02), "they move with the pictures"


def test_the_group_names_fade_in_with_the_groups(canvas, papers):
    view = canvas.proof_view
    there = _names(view)
    _lift(canvas, _middle(canvas, "f"))
    _drag(canvas, _slot(view, 0))
    assert not view._rows
    _rest(view)
    view.put_back()
    assert _names(view) == 0
    view._advance(100)
    view.enlarge(1)
    assert view._faded == 100, "a glide on the way does not start them over"
    view.enlarge(-1)
    _rest(view)
    assert _names(view) == there
    _lift(canvas, _middle(canvas, "f"))
    _drag(canvas, _slot(view, 0))
    view.put_back()
    view.resize(view.width() + 1, view.height())
    assert not view._frames.isActive() and view._faded >= _GLIDE_MS, "a new window size ends every motion"


def test_the_first_move_makes_room_where_the_pointer_is(canvas, papers):
    """The group names take room at the left, which the page has back once they go."""
    view = canvas.proof_view
    view.resize(1200, 800)
    view._aspect = 2 / 3
    for paper, x, y in (("f", 180, 200), ("b", 420, 420), ("k", 700, 180), ("c", 60, 300)):
        _lift(canvas, _middle(canvas, paper))
        _drag(canvas, QPoint(x, y))
        first = view._carry.order
        _drag(canvas, QPoint(x, y))
        assert first is not None and view._carry.order == first
        view.put_back()
        QTest.mouseRelease(view, _LEFT, pos=QPoint(x, y))
        _rest(view)


@pytest.mark.parametrize("paper, place", [("a", 7), ("m", 4)])
def test_a_print_just_dropped_lies_over_the_others(canvas, papers, paper, place):
    view = canvas.proof_view
    _lift(canvas, _middle(canvas, paper))
    to = _slot(view, place)
    _drag(canvas, to)
    QTest.mouseRelease(view, _LEFT, pos=to)
    assert sum(rect.contains(QPointF(to)) for rect in view._shown()) > 1, "others still pass here"
    assert view.cell_at(QPointF(to)) == _at(papers, paper) == view._hover


def test_a_print_is_lifted_where_it_is_drawn(canvas, papers):
    view = canvas.proof_view
    _lift(canvas, _middle(canvas, "f"))
    _drag(canvas, _slot(view, 0))
    QTest.mouseRelease(view, _LEFT, pos=_slot(view, 0))
    drawn = view._shown()[_at(papers, "b")].center()
    assert not view._rects()[_at(papers, "b")].contains(drawn)
    assert view._shown()[view._grip_at(drawn)].contains(drawn)


def test_the_frame_stays_on_its_print_when_a_move_is_undone(canvas, papers):
    view, before = canvas.proof_view, papers.cells
    _key(canvas, Qt.Key.Key_Down, Qt.Key.Key_Right)
    framed = papers.cells[view._hover].exposure.paper_profile
    _key(canvas, Qt.Key.Key_Right, held=_ALT)
    papers.cells = before
    view.sync()
    assert papers.cells[view._hover].exposure.paper_profile == framed
    _key(canvas, Qt.Key.Key_Right, held=_ALT)
    assert len(papers.asked) == 2 and papers.asked[0] == papers.asked[1]


def test_a_window_that_gets_too_small_during_a_drag(canvas, papers):
    canvas.setMinimumSize(1, 1)
    view = canvas.proof_view
    _lift(canvas, _middle(canvas, "f"))
    view.resize(12, 10)
    assert not view._rects()
    _drag(canvas, QPoint(5, 5))
    QTest.mouseRelease(view, _LEFT, pos=QPoint(5, 5))
    assert view._carry is None


def _bar_fits(view) -> bool:
    """The scroll bar ends where the last name does."""
    end = max(view._name_rect(r).bottom() for r in view._rects()) + view._bar.value() - view.height()
    return 0 <= view._bar.maximum() - end < 8 or (end <= 0 and view._bar.maximum() == 0)


def _point(view, monkeypatch, at: QPoint) -> None:
    """Rest the pointer here, also for what asks where it is."""
    monkeypatch.setattr(view, "cursor", lambda: SimpleNamespace(pos=lambda: view.mapToGlobal(at)))
    QTest.mouseMove(view, at)


def _in_view(view, index: int) -> bool:
    rect = view._rects()[index]
    return rect.top() >= 0 and view._name_rect(rect).bottom() <= view.height()


def test_a_low_window_gives_the_other_proofs_no_scroll_bar(canvas, papers):
    view = canvas.proof_view
    view.enlarge(2)
    canvas.state.proof = None
    view.sync()
    canvas.resize(900, 330)
    QApplication.processEvents()
    _open(canvas)
    assert view._bar.maximum() == 0


def test_the_scroll_bar_shows_beside_the_pictures_in_the_colors_of_the_canvas(canvas, papers):
    view = canvas.proof_view
    for _ in range(6):
        view.enlarge(1)
        assert max(r.right() for r in view._rects()) <= view._bar.x()
    assert view._background().name() in view._bar.styleSheet()


def test_a_new_page_size_tells_the_zoom_and_moves_a_held_print(canvas, papers):
    view, told = canvas.proof_view, []
    canvas.zoom_changed.connect(told.append)
    view.enlarge(1)
    assert told
    view.enlarge(-1)
    _lift(canvas, _middle(canvas, "f"))
    _drag(canvas, _slot(view, 4))
    for step in (1, 1, -1, 1, 1, -1, -1, -1):
        view.enlarge(step)
        assert view._carry.order == view._order_at(view._carry.pos)


def test_a_new_page_size_starts_from_what_is_on_screen(canvas, papers):
    view = canvas.proof_view
    _key(canvas, Qt.Key.Key_Down, Qt.Key.Key_Down)
    for _ in range(3):
        before = [r.getRect() for r in view._shown()]
        view.enlarge(1)
        assert [r.getRect() for r in view._shown()] == [pytest.approx(rect) for rect in before]
        view._advance(60)
        assert all(r.width() / r.height() == pytest.approx(1.5) for r in view._shown())
        _rest(view)
        assert view._shown() == view._rects() != before


def test_fast_arrow_keys_scroll_as_far_as_slow_ones(canvas, papers):
    view, ends = canvas.proof_view, []
    view.enlarge(3)
    _rest(view)
    for slow in (True, False):
        view._bar.setValue(0)
        view._hover = view._key_slot = None
        for _ in range(4):
            _key(canvas, Qt.Key.Key_Down)
            if slow:
                _rest(view)
        _rest(view)
        ends.append((view._hover, view._bar.value()))
    assert ends[0] == ends[1]


def test_a_notch_scrolls_a_page_at_most(canvas, papers):
    view = canvas.proof_view
    view.enlarge(9)
    _rest(view)
    view._bar.setValue(0)
    lines = QApplication.wheelScrollLines()
    try:
        QApplication.setWheelScrollLines(100)
        _wheel(canvas, QPointF(300, 300), -1)
        _rest(view)
    finally:
        QApplication.setWheelScrollLines(lines)
    assert view._bar.value() == view.height()


def test_a_slow_finger_scrolls_too(canvas, papers):
    """Each step is less than a pixel."""
    view = canvas.proof_view
    view.enlarge(2)
    _rest(view)
    start = view._bar.value()
    for _ in range(20):
        _wheel(canvas, QPointF(300, 300), -1 / 120, phase=Qt.ScrollPhase.ScrollUpdate)
    assert view._bar.value() == start + 10


@pytest.mark.parametrize("by", ["wheel", "pointer"])
def test_the_page_grows_about_what_the_pointer_is_on_now(canvas, papers, monkeypatch, by):
    view = canvas.proof_view
    at = _middle(canvas, "b")
    _point(view, monkeypatch, at)
    view.enlarge(2)
    _rest(view)
    if by == "wheel":
        for _ in range(12):
            _wheel(canvas, QPointF(at), -1)
        _rest(view)
    else:
        view._bar.setValue(view._bar.maximum())
        _point(view, monkeypatch, _middle(canvas, "m"))
    framed = view._hover
    assert framed is not None and papers.cells[framed].exposure.paper_profile != "b"
    view.enlarge(1)
    _rest(view)
    assert _in_view(view, framed)


def test_the_frame_follows_a_page_that_moves_under_the_pointer(canvas, papers, monkeypatch):
    view, seen = canvas.proof_view, set()
    at = _middle(canvas, "f")
    _point(view, monkeypatch, at)
    view.enlarge(2)
    _rest(view)
    asked = _asked(view, monkeypatch)
    for value in range(0, view._bar.maximum(), 40):
        view._bar.setValue(value)
        assert view._hover == view.cell_at(QPointF(at))
        seen.add(view._hover)
    assert len(seen) > 2 and view.rect() in asked


def test_the_frame_stays_on_its_print_while_the_page_grows(canvas, papers, monkeypatch):
    view = canvas.proof_view
    for paper in "fkm":
        at = _middle(canvas, paper)
        _point(view, monkeypatch, at)
        view.enlarge(1)
        assert view._hover == view.cell_at(QPointF(at)) == _at(papers, paper)
        _rest(view)
        assert view._hover == view.cell_at(QPointF(at))
        view.enlarge(-1)
        _rest(view)


def test_a_new_window_size_keeps_the_place_on_the_page(canvas, papers):
    view = canvas.proof_view
    view.enlarge(2)
    _rest(view)
    view._bar.setValue(view._bar.maximum())
    canvas.resize(800, 500)
    QApplication.processEvents()
    assert 0 < view._bar.value() == view._bar.maximum() and _bar_fits(view)
    assert view._bar.geometry().right() == view.rect().right()
    view._bar.setValue(view._bar.maximum() // 2)
    canvas.resize(900, 600)
    QApplication.processEvents()
    assert view._bar.value() / view._bar.maximum() == pytest.approx(0.5, abs=0.01)


def test_a_motion_after_a_pause_starts_at_its_start(canvas, papers):
    view = canvas.proof_view
    view.enlarge(2)
    _rest(view)
    QTest.qWait(250)
    _wheel(canvas, QPointF(300, 300), -1)
    view._on_frame()
    assert view._spring.moving


def test_a_glide_repaints_and_leaves_the_frame_under_the_pointer(canvas, papers, monkeypatch):
    view = canvas.proof_view
    at = _middle(canvas, "c")
    _point(view, monkeypatch, at)
    canvas.proof_reordered.emit(list("mlkjihgfedcba"))
    asked = _asked(view, monkeypatch)
    view._advance(16)
    assert view.rect() in asked
    _rest(view)
    assert view._hover == view.cell_at(QPointF(at)) != _at(papers, "c")


def test_a_drag_in_the_other_proofs_only_pans(canvas):
    _open(canvas)
    view = canvas.proof_view
    _lift(canvas, _center(view, 3))
    assert view._carry is None and view._drag is not None


def test_a_print_stays_where_the_pointer_took_it(canvas, papers):
    view = canvas.proof_view
    before = view._rects()[_at(papers, "f")]
    _lift(canvas, (before.topLeft() + QPointF(9, 9)).toPoint())
    held = view._shown()[_at(papers, "f")]
    assert abs(held.x() - before.x() - 12) < 1 and abs(held.y() - before.y()) < 1


def test_a_print_taken_by_its_name_moves_nothing_yet(canvas, papers):
    view = canvas.proof_view
    _lift(canvas, view._name_rect(view._rects()[_at(papers, "f")]).center().toPoint())
    assert view._carry.order is None


def test_the_page_scrolls_as_soon_as_a_print_comes_near_its_edge(canvas, papers):
    view = canvas.proof_view
    _lift(canvas, _middle(canvas, "f"))
    _drag(canvas, QPoint(300, view.height() - 3))
    view._advance(300)
    assert not view._frames.isActive(), "nothing to scroll on the page that fits"
    view.put_back()
    QTest.mouseRelease(view, _LEFT, pos=QPoint(300, view.height() - 3))
    view.enlarge(1)
    _rest(view)
    view._bar.setValue(0)
    _lift(canvas, _middle(canvas, "a"))
    for y in range(view.height() - 60, view.height() - 46, 2):
        _drag(canvas, QPoint(300, y))
    _rest(view)
    order = view._carry.order
    _drag(canvas, QPoint(300, view.height() - 46))
    assert view._carry.order == order and view._frames.isActive()


def test_the_scroll_bar_fits_the_page_during_and_after_a_drag(canvas, papers):
    view = canvas.proof_view
    for _ in range(4):
        view.enlarge(1)
        _rest(view)
        view._bar.setValue(0)
        _lift(canvas, _middle(canvas, "a"))
        _drag(canvas, QPoint(300, view.height() - 60))
        assert _bar_fits(view)
        assert view.put_back() and _bar_fits(view)
        QTest.mouseRelease(view, _LEFT, pos=QPoint(2, 2))
        _rest(view)


def _hold(canvas, paper: str) -> QPoint:
    """Hold a print over another one."""
    _lift(canvas, _middle(canvas, paper))
    to = _slot(canvas.proof_view, 6)
    _drag(canvas, to)
    return to


@pytest.mark.parametrize("end", ["esc", "drop"])
def test_a_print_on_its_way_from_the_hand_is_drawn_last(canvas, papers, monkeypatch, end):
    view, drawn = canvas.proof_view, []
    to, draw = _hold(canvas, "b"), view._draw_cell
    monkeypatch.setattr(view, "_draw_cell", lambda painter, i, rect: (drawn.append(i), draw(painter, i, rect)))
    if end == "esc":
        view.put_back()
    QTest.mouseRelease(view, _LEFT, pos=to)
    view.grab()
    assert drawn[-1] == _at(papers, "b")


def test_a_held_print_leaves_a_tile_and_takes_its_marks(canvas, papers, monkeypatch):
    view, drawn, marks = canvas.proof_view, [], []
    _lift(canvas, _middle(canvas, "a"))
    _drag(canvas, _slot(view, 7) + QPoint(20, 20))
    _rest(view)
    draw, mark, frames = view._draw_cell, view._draw_marks, []
    monkeypatch.setattr(view, "_draw_cell", lambda painter, i, rect: (drawn.append(i), draw(painter, i, rect)))
    monkeypatch.setattr(view, "_draw_marks", lambda painter, rect: (marks.append(rect), mark(painter, rect)))
    monkeypatch.setattr(view, "_draw_frame", lambda painter, rect: frames.append(rect))
    image = view.grab().toImage()
    spot = ((view._rects()[0].topLeft() + QPointF(3, 3)) * image.devicePixelRatio()).toPoint()
    assert image.pixelColor(spot).name() == bar_inks(view._background().name()).track
    assert sorted(drawn) == list(range(13)) and drawn[-1] == 0
    assert marks == frames == [view._shown()[0]]


def test_a_print_is_see_through_in_the_hand_alone(canvas, papers, monkeypatch):
    view, seen = canvas.proof_view, []
    draw = view._draw_cell
    monkeypatch.setattr(view, "_draw_cell", lambda painter, i, rect: (seen.append(painter.opacity()), draw(painter, i, rect)))
    to = _hold(canvas, "f")
    view.grab()
    assert seen[-1] < 1 and set(seen[:-1]) == {1.0}
    QTest.mouseRelease(view, _LEFT, pos=to)
    seen.clear()
    view.grab()
    assert set(seen) == {1.0}


def test_the_page_scrolls_to_its_end_after_a_reset(canvas, papers):
    view = canvas.proof_view
    canvas.proof_reordered.emit(list("dabcefghijklm"))
    view.enlarge(2)
    _rest(view)
    end = view._bar.maximum()
    canvas.proof_reordered.emit(list("abcdefghijklm"))
    assert view._rows and view._bar.maximum() > end and _bar_fits(view)


def test_the_frame_is_under_the_pointer_after_the_page_moves_a_print_there(canvas, papers, monkeypatch):
    view = canvas.proof_view
    at = _middle(canvas, "f")
    _point(view, monkeypatch, at)
    papers.cells = in_order(papers.cells, list("mlkjihgfedcba"))
    view.sync()
    view._advance(10_000)
    assert papers.cells[view._hover].exposure.paper_profile != "f" and view._hover == view.cell_at(QPointF(at))
    papers.cells = [replace(cell, label=cell.label + "x") for cell in papers.cells]
    view._hover = None
    view.sync()
    assert view._hover == view.cell_at(QPointF(at))


def test_only_the_left_button_and_esc_end_a_drag(canvas, papers):
    view = canvas.proof_view
    to = _hold(canvas, "f")
    _key(canvas, Qt.Key.Key_Right, held=_ALT)
    _key(canvas, Qt.Key.Key_Right, Qt.Key.Key_Space)
    assert view._hover is None
    for button in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
        QTest.mousePress(view, button, pos=to)
        QTest.mouseRelease(view, button, pos=to)
        assert view._carry is not None and view._drag is None and papers.asked == []
    QTest.mousePress(view, Qt.MouseButton.MiddleButton, pos=to)
    QTest.mouseRelease(view, _LEFT, pos=to)
    assert view._drag is None and view._carry is None and len(papers.asked) == 1


def test_the_print_the_keys_move_stays_in_view(canvas, papers):
    view = canvas.proof_view
    view.enlarge(3)
    _rest(view)
    for _ in range(5):
        _key(canvas, Qt.Key.Key_Down, held=_ALT)
        _rest(view)
        assert _in_view(view, view._hover)


def test_an_open_hand_shows_what_can_be_dragged(canvas, papers, monkeypatch):
    view, shapes = canvas.proof_view, []
    monkeypatch.setattr(view, "setCursor", shapes.append)
    rect = view._rects()[_at(papers, "f")]
    QTest.mouseMove(view, view._name_rect(rect).center().toPoint())
    QTest.mouseMove(view, rect.center().toPoint())
    assert shapes[-2:] == [Qt.CursorShape.OpenHandCursor, Qt.CursorShape.PointingHandCursor]


def test_a_page_that_closes_stops_what_moves(canvas, papers):
    view = canvas.proof_view
    QTest.mouseRelease(view, _LEFT, pos=_hold(canvas, "f"))
    assert view._from and view._frames.isActive()
    canvas.state.proof = None
    view.sync()
    assert not view._from and not view._frames.isActive()


def test_a_tiny_window_takes_every_page_action(canvas, papers):
    canvas.setMinimumSize(1, 1)
    view = canvas.proof_view
    view.enlarge(2)
    for size in ((40, 30), (8, 8), (900, 620)):
        canvas.resize(*size)
        QApplication.processEvents()
        view.enlarge(1)
        _lift(canvas, QPoint(4, 4))
        _drag(canvas, QPoint(2, 2))
        _key(canvas, Qt.Key.Key_Right, held=_ALT)
        view.grab()
        QTest.mouseRelease(view, _LEFT, pos=QPoint(2, 2))
        _wheel(canvas, QPointF(3, 3), -1)
        view.enlarge(-1)
    view.grab()
