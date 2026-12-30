from dataclasses import replace

import numpy as np
import pytest
from PyQt6.QtCore import QEvent, QObject, QPointF, Qt, pyqtSignal
from PyQt6.QtGui import QKeyEvent, QMouseEvent
from PyQt6.QtWidgets import QApplication, QDialog

from negpy.desktop.view.widgets.contact_sheet_dialog import ContactSheetDialog
from negpy.desktop.view.widgets.frame_crop_dialog import FrameCropDialog
from negpy.domain.models import WorkspaceConfig
from negpy.services.export.contact_sheet_layout import DEFAULT_PAPER, ContactSheetSettings
from negpy.services.export.contact_sheet_marks import BOX, CIRCLE, CROSS, MARKS_KEY, SheetMark
from negpy.services.film_edge.geometry import SheetFormat
from negpy.services.export.contact_sheet_roll import PROOF_GRADE, FrameFacts, SheetFrame, SheetLook, StraightProof, straight_proof_config


class FakeTiles(QObject):
    tile_ready = pyqtSignal(int, int, object, object)

    def __init__(self):
        super().__init__()
        self.requests = []
        self.large = []
        self.cancelled = []

    def render(self, frames):
        self.requests.append(frames)
        return len(self.requests)

    def render_large(self, frame):
        self.large.append(frame)
        return 100 + len(self.large)

    def cancel(self, generation):
        self.cancelled.append(generation)


def _frames(n=38, size=(3000, 2000), rejected=()):
    return [
        SheetFrame(
            {"path": f"/r/{i}.tif", "name": f"{i}.tif", "hash": str(i), "excluded": i in rejected},
            WorkspaceConfig(),
            FrameFacts(scan_size=size),
        )
        for i in range(n)
    ]


@pytest.fixture
def dialog():
    made = []

    def make(
        n=38,
        film=SheetFormat.FULL_FRAME,
        frame_size="6×6",
        settings=None,
        tiles=None,
        lane_busy=None,
        rejected=(),
        proof=None,
        scene_proof=None,
        frames=None,
        repo=None,
    ):
        d = ContactSheetDialog(
            frames if frames is not None else _frames(n, rejected=rejected),
            film,
            frame_size,
            settings or ContactSheetSettings(),
            lambda fmt: SheetLook(),
            "ROLL 1",
            "/out",
            tiles=tiles,
            lane_busy=lane_busy,
            proof=proof,
            scene_proof=scene_proof,
            repo=repo,
        )
        d.resize(1000, 700)
        d.canvas.resize(600, 600)
        made.append(d)
        return d

    yield make
    for d in made:
        d.reject()


def _mouse(kind, pos, buttons=Qt.MouseButton.LeftButton):
    button = Qt.MouseButton.LeftButton if kind != QEvent.Type.MouseMove else Qt.MouseButton.NoButton
    return QMouseEvent(kind, pos, button, buttons, Qt.KeyboardModifier.NoModifier)


def _drag(canvas, start, end):
    canvas.mousePressEvent(_mouse(QEvent.Type.MouseButtonPress, start))
    canvas.mouseMoveEvent(_mouse(QEvent.Type.MouseMove, end))
    canvas.mouseReleaseEvent(_mouse(QEvent.Type.MouseButtonRelease, end, Qt.MouseButton.NoButton))


def test_opens_on_the_saved_paper(dialog):
    d = dialog()
    assert d.settings() == ContactSheetSettings()
    assert d.paper_btn.currentText() == DEFAULT_PAPER.label
    plan = d.plan()
    assert (plan.frames_per_strip, len(plan.pages)) == (6, 1)


def test_dragging_the_right_edge_widens_the_paper_about_its_center(dialog):
    d = dialog()
    canvas = d.canvas
    rect = canvas.sheet_rect()
    scale = canvas.px_per_mm()
    _drag(canvas, QPointF(rect.right(), rect.center().y()), QPointF(rect.right() + 40 * scale / 2, rect.center().y()))
    width, height = d.settings().paper_width, d.settings().paper_height
    assert width == pytest.approx(DEFAULT_PAPER.width + 40, abs=1.0)
    assert height == DEFAULT_PAPER.height
    assert d.plan().frames_per_strip == 7
    assert d.paper_btn.currentText() == "Custom"


def test_a_drag_near_an_ilford_size_snaps_to_it(dialog):
    d = dialog(settings=ContactSheetSettings(paper_width=250.0, paper_height=300.0))
    canvas = d.canvas
    rect = canvas.sheet_rect()
    scale = canvas.px_per_mm()
    target = QPointF(
        rect.center().x() + (DEFAULT_PAPER.width / 2 + 0.6) * scale, rect.center().y() + (DEFAULT_PAPER.height / 2 - 0.7) * scale
    )
    _drag(canvas, rect.bottomRight(), target)
    assert (d.settings().paper_width, d.settings().paper_height) == (DEFAULT_PAPER.width, DEFAULT_PAPER.height)


def test_hovering_a_handle_shows_its_resize_cursor(dialog):
    d = dialog()
    canvas = d.canvas
    rect = canvas.sheet_rect()
    canvas.mouseMoveEvent(_mouse(QEvent.Type.MouseMove, QPointF(rect.left(), rect.center().y()), Qt.MouseButton.NoButton))
    assert canvas.cursor().shape() == Qt.CursorShape.SizeHorCursor
    canvas.mouseMoveEvent(_mouse(QEvent.Type.MouseMove, rect.topLeft(), Qt.MouseButton.NoButton))
    assert canvas.cursor().shape() == Qt.CursorShape.SizeFDiagCursor


def test_return_in_a_size_box_commits_without_exporting(dialog):
    d = dialog()
    accepted = []
    d.accepted.connect(lambda: accepted.append(True))
    spin = d.width_slider.spin
    spin.setFocus()
    spin.lineEdit().setText("260.0 mm")
    QApplication.sendEvent(spin, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier))
    assert accepted == []
    assert d.settings().paper_width == 260.0


def test_a_new_format_turns_the_paper_when_that_needs_fewer_sheets(dialog):
    d = dialog(n=9, film=SheetFormat.MEDIUM, frame_size="6×6")
    d.frame_size_btn.setCurrentIndex(3)  # 6×8
    assert d.film() == (SheetFormat.MEDIUM, "6×8")
    assert (d.settings().paper_width, d.settings().paper_height) == (DEFAULT_PAPER.height, DEFAULT_PAPER.width)
    assert len(d.plan().pages) == 1


def test_frame_size_only_shows_for_120(dialog):
    d = dialog()
    d.show()
    assert not d.frame_size_rail.isVisible()
    d.format_btn.setCurrentIndex(2)
    assert d.frame_size_rail.isVisible()


def test_resolution_over_the_pixel_budget_steps_down(dialog):
    d = dialog(settings=ContactSheetSettings(dpi=600))
    assert d.settings().dpi == 600
    d.paper_btn.setCurrentIndex(9)  # 40.6 × 50.8 cm
    assert d.settings().dpi == 300
    assert not d.dpi_btn.is_item_enabled(2)


def test_a_paper_that_holds_no_frame_disables_export(dialog):
    d = dialog(n=4, film=SheetFormat.MEDIUM, frame_size="6×17")
    assert not d.paper_btn.is_item_enabled(0)
    d._render()
    assert d.export_btn.isEnabled()


def test_export_stays_open_while_another_batch_runs(dialog):
    d = dialog(lane_busy=lambda: "Export is running; export once it finishes.")
    accepted = []
    d.accepted.connect(lambda: accepted.append(True))
    d.export_btn.click()
    assert accepted == []
    assert "running" in d.summary_label.text()


def test_tiles_fill_in_and_closing_cancels_them(dialog):
    tiles = FakeTiles()
    d = dialog(n=3, tiles=tiles)
    assert len(tiles.requests) == 1
    tiles.tile_ready.emit(1, 0, np.full((200, 300, 3), 90, np.uint8), 0)
    tiles.tile_ready.emit(99, 1, np.full((200, 300, 3), 90, np.uint8), 0)  # a stale generation
    assert d._tiles[0] is not None and d._tiles[1] is None
    d.reject()
    assert tiles.cancelled == [1]
    tiles.tile_ready.emit(1, 2, np.full((200, 300, 3), 90, np.uint8), 0)
    assert d._tiles[2] is None


def test_roll_label_toggle_reaches_the_settings(dialog):
    d = dialog()
    d.label_btn.setChecked(False)
    assert d.settings().roll_label is False
    assert d.look().label == ""
    assert not d.label_edit.isEnabled()


def test_label_text_replaces_the_roll_label(dialog):
    d = dialog()
    assert d.label_edit.placeholderText() == "ROLL 1"
    d.label_edit.setText("  Summer in Lisbon ")
    assert d.look().label == "Summer in Lisbon"
    d.label_edit.setText("")
    assert d.look().label == "ROLL 1"


def test_rejected_frames_start_left_out(dialog):
    d = dialog(n=8, rejected=(2, 5))
    assert [f.name for f in d.kept_frames()] == ["0.tif", "1.tif", "3.tif", "4.tif", "6.tif", "7.tif"]
    assert d.numbers() == (0, 1, 3, 4, 6, 7)
    d._render()
    assert "2 left out" in d.summary_label.text()


def test_picking_shows_every_frame_and_a_click_toggles_it(dialog):
    d = dialog(n=8, rejected=(2,))
    d.pick_btn.setChecked(True)
    d._render()
    canvas = d.canvas
    windows = dict(canvas._frames)
    assert set(windows) == set(range(8))
    center = canvas._frame_rect(windows[4]).center()
    canvas.mousePressEvent(_mouse(QEvent.Type.MouseButtonPress, center))
    canvas.mousePressEvent(_mouse(QEvent.Type.MouseButtonPress, canvas._frame_rect(windows[2]).center()))
    assert d.numbers() == (0, 1, 2, 3, 5, 6, 7)
    d.pick_btn.setChecked(False)
    d._render()
    assert [index for index, _rect in d.canvas._frames] == [0, 1, 2, 3, 5, 6, 7]


def test_clicks_only_pick_while_picking(dialog):
    d = dialog(n=4)
    d._render()
    rect = d.canvas._frame_rect(dict(d.canvas._frames)[1])
    d.canvas.mousePressEvent(_mouse(QEvent.Type.MouseButtonPress, rect.center()))
    assert d.numbers() == (0, 1, 2, 3)


def test_leaving_every_frame_out_disables_export(dialog):
    d = dialog(n=2, rejected=(0, 1))
    d._render()
    assert not d.export_btn.isEnabled()


def test_white_paper_toggle_reaches_the_look_and_the_settings(dialog):
    d = dialog()
    assert not d.look().white_paper
    d.white_btn.setChecked(True)
    assert d.look().white_paper
    assert d.settings().white_paper is True


def test_edge_print_toggle_reaches_the_look_and_the_settings(dialog):
    d = dialog()
    assert d.look().edge.printed
    d.edge_btn.setChecked(False)
    assert not d.look().edge.printed
    assert d.settings().edge_print is False


def test_straight_proof_is_offered_only_when_it_can_be_made(dialog):
    d = dialog(proof=StraightProof(reason="Run Roll Analysis on this roll first."))
    assert not d.print_btn.is_item_enabled(1)
    assert "Roll Analysis" in d.proof_label.text()


def test_straight_proof_prints_its_own_configs_and_tiles(dialog):
    tiles = FakeTiles()
    frames = _frames(3)
    proofed = tuple(replace(f, config=straight_proof_config(f.config, (-2.0,) * 3, (-0.5,) * 3)) for f in frames)
    d = dialog(n=3, tiles=tiles, proof=StraightProof(proofed, "", "Assumes every frame was scanned at one exposure."))
    tiles.tile_ready.emit(1, 0, np.full((200, 300, 3), 90, np.uint8), 0)
    d.print_btn.setCurrentIndex(1)
    assert len(tiles.requests) == 2 and tiles.requests[1] == proofed
    assert d.straight_proof()
    assert d._tiles[0] is None
    tiles.tile_ready.emit(2, 0, np.full((200, 300, 3), 40, np.uint8), 0)
    assert int(d._tiles[0][0, 0, 0]) == 40
    assert all(f.config.exposure.grade == PROOF_GRADE for f in d.kept_frames())
    assert "one exposure" in d.proof_label.text()
    d.print_btn.setCurrentIndex(0)
    assert int(d._tiles[0][0, 0, 0]) == 90
    assert len(tiles.requests) == 2
    d.reject()
    assert tiles.cancelled == [1, 2]


def _scened(frames, scenes):
    return [
        replace(f, asset={**f.asset, "scene": (ordinal, f"s{ordinal}", f"Scene {ordinal}")}) if ordinal else f
        for f, ordinal in zip(frames, scenes)
    ]


def test_scene_order_needs_scenes(dialog):
    d = dialog(n=4)
    assert not d.order_btn.is_item_enabled(2)
    assert dialog(n=4, settings=ContactSheetSettings(order="scene")).order_btn.currentIndex() == 0


def test_date_order_follows_the_capture_time_and_keeps_roll_numbers(dialog):
    frames = [replace(f, facts=FrameFacts(scan_size=f.facts.scan_size, birth_time=t)) for f, t in zip(_frames(3), (30, 10, 20))]
    d = dialog(frames=frames)
    assert d.order_btn.currentIndex() == 0 and d.numbers() == (0, 1, 2)
    d.order_btn.setCurrentIndex(1)
    assert d.numbers() == (1, 2, 0)
    assert d.settings().order == "date"


def test_scene_order_groups_frames_and_starts_each_scene_on_a_new_strip(dialog):
    frames = _scened(_frames(8), [2, 1, 1, 0, 2, 1, 0, 2])
    d = dialog(frames=frames)
    d.order_btn.setCurrentIndex(2)
    assert d.numbers() == (1, 2, 5, 0, 4, 7, 3, 6)
    assert d.breaks() == (3, 6)
    assert [(s.first, s.count) for s in d.plan().pages[0].strips] == [(0, 3), (3, 3), (6, 2)]
    assert [f.name for f in d.kept_frames()] == ["1.tif", "2.tif", "5.tif", "0.tif", "4.tif", "7.tif", "3.tif", "6.tif"]
    assert d.settings().order == "scene"
    d.order_btn.setCurrentIndex(0)
    assert d.numbers() == tuple(range(8)) and d.breaks() == ()


def test_scene_order_proofs_each_scene_at_its_own_metering(dialog):
    tiles = FakeTiles()
    frames = _scened(_frames(3), [1, 1, 2])
    roll_proof = tuple(replace(f, config=straight_proof_config(f.config, (-2.0,) * 3, (-0.5,) * 3)) for f in frames)
    scene_proofed = tuple(replace(f, config=straight_proof_config(f.config, (-3.0,) * 3, (-1.0,) * 3)) for f in frames)
    d = dialog(
        frames=frames,
        tiles=tiles,
        proof=StraightProof(roll_proof, "", "roll"),
        scene_proof=StraightProof(scene_proofed, "", "Each scene prints at its own metering."),
    )
    d.print_btn.setCurrentIndex(1)
    assert d.kept_frames()[0].config.process.locked_floors == (-2.0,) * 3
    d.order_btn.setCurrentIndex(2)
    assert d.kept_frames()[0].config.process.locked_floors == (-3.0,) * 3
    assert tiles.requests[-1] == scene_proofed
    assert "own metering" in d.proof_label.text()


def test_a_proof_unavailable_in_scene_order_falls_back_to_as_edited(dialog):
    frames = _scened(_frames(3), [1, 1, 2])
    roll_proof = tuple(replace(f, config=straight_proof_config(f.config, (-2.0,) * 3, (-0.5,) * 3)) for f in frames)
    d = dialog(frames=frames, proof=StraightProof(roll_proof, "", "roll"), scene_proof=StraightProof(reason="Run Scene Analysis first."))
    d.print_btn.setCurrentIndex(1)
    d.order_btn.setCurrentIndex(2)
    assert d.print_btn.currentIndex() == 0 and not d.straight_proof()
    assert "Scene Analysis" in d.proof_label.text()


def test_the_preview_keeps_its_size_when_the_roll_spills_onto_a_second_sheet(dialog):
    d = dialog(n=38)
    d.show()
    d._render()
    QApplication.processEvents()
    before = d.canvas.size()
    d._set_paper(DEFAULT_PAPER.width, 260.0, snap=False)
    d._render()
    QApplication.processEvents()
    assert len(d.plan().pages) == 2
    assert d.canvas.size() == before


def test_a_drag_measures_from_where_the_sheet_was_when_it_began(dialog):
    d = dialog()
    d.show()
    QApplication.processEvents()
    canvas = d.canvas
    rect = canvas.sheet_rect()
    scale = canvas.px_per_mm()
    canvas.mousePressEvent(_mouse(QEvent.Type.MouseButtonPress, QPointF(rect.center().x(), rect.bottom())))
    canvas.resize(canvas.width(), canvas.height() - 40)
    canvas.mouseMoveEvent(_mouse(QEvent.Type.MouseMove, QPointF(rect.center().x(), rect.bottom() + 5 * scale)))
    canvas.mouseReleaseEvent(_mouse(QEvent.Type.MouseButtonRelease, QPointF(rect.center().x(), rect.bottom()), Qt.MouseButton.NoButton))
    assert d.settings().paper_height == pytest.approx(DEFAULT_PAPER.height + 10, abs=1.0)


def test_a_tile_that_auto_orient_turned_goes_back_on_the_strip_the_way_it_was_scanned(dialog):
    """Orient After Crop turns a frame while it renders, which its edit does not say yet."""
    tiles = FakeTiles()
    d = dialog(n=3, tiles=tiles)
    portrait = np.full((300, 200, 3), 90, np.uint8)
    for index, rotation in enumerate((1, 3, None)):
        tiles.tile_ready.emit(1, index, portrait, rotation)
    assert d._turns == [3, 1, 0]
    d._on_order_changed(0)  # works them out again
    assert d._turns == [3, 1, 0]
    d._on_format_changed(0)
    assert d._turns == [3, 1, 0]


def test_a_straight_proof_keeps_its_own_turns(dialog):
    tiles = FakeTiles()
    d = dialog(n=2, tiles=tiles, proof=StraightProof(_frames(2), "", "note"))
    portrait = np.full((300, 200, 3), 90, np.uint8)
    d.print_btn.setCurrentIndex(1)
    tiles.tile_ready.emit(2, 0, portrait, 1)
    assert d._turns == [3, 0]
    d.print_btn.setCurrentIndex(0)
    tiles.tile_ready.emit(1, 0, portrait, 3)
    assert d._turns == [1, 0]
    d.print_btn.setCurrentIndex(1)
    assert d._turns == [3, 0]


def test_rows_wait_for_the_shape_of_a_print_that_orient_after_crop_turns(dialog):
    tiles = FakeTiles()
    frames = list(_frames(2))
    armed = replace(frames[0].config.geometry, crop_from_auto=True, autocrop_orient=True)
    frames[0] = replace(frames[0], config=replace(frames[0].config, geometry=armed))
    d = dialog(frames=tuple(frames), tiles=tiles, settings=ContactSheetSettings(film_edges=False))
    d._render()
    assert not d.export_btn.isEnabled()
    d.film_edges_btn.setChecked(True)  # a strip holds every frame the same
    d._render()
    assert d.export_btn.isEnabled()
    d.film_edges_btn.setChecked(False)
    d._on_frame_clicked(0)  # left out, it holds up nothing
    d._render()
    assert d.export_btn.isEnabled()
    d._on_frame_clicked(0)
    d._render()
    assert not d.export_btn.isEnabled()
    for index in range(2):
        tiles.tile_ready.emit(1, index, None if index else np.full((300, 200, 3), 90, np.uint8), 1)
    d._render()
    assert d.export_btn.isEnabled() and d.aspects()[0] == pytest.approx(200 / 300)


@pytest.mark.parametrize("film_edges", [False, True])
@pytest.mark.parametrize("by_hand", [False, True])
def test_a_sheet_without_orient_after_crop_waits_for_no_tile(dialog, film_edges, by_hand):
    """Nor one where it is on for a crop drawn by hand, which it leaves alone."""
    frames = list(_frames(2))
    if by_hand:
        drawn = replace(frames[0].config.geometry, crop_rect=(0.1, 0.1, 0.9, 0.9), autocrop_orient=True)
        frames[0] = replace(frames[0], config=replace(frames[0].config, geometry=drawn))
    d = dialog(frames=tuple(frames), tiles=FakeTiles(), settings=ContactSheetSettings(film_edges=film_edges))
    d._render()
    assert d.export_btn.isEnabled()


def test_film_edges_off_lays_upright_rows_and_grays_out_edge_print(dialog):
    d = dialog(n=10)
    assert d.film_edges_btn.isEnabled() and d.edge_btn.isEnabled()
    assert d.plan().pages[0].strips

    d.film_edges_btn.setChecked(False)
    d._render()
    page = d.plan().pages[0]
    assert page.rows and not page.strips
    assert not d.edge_btn.isEnabled()
    assert d.settings().film_edges is False
    assert "row" in d.summary_label.text()


def test_film_edges_off_takes_each_frames_aspect_from_its_tile(dialog):
    tiles = FakeTiles()
    d = dialog(n=3, tiles=tiles, settings=ContactSheetSettings(film_edges=False))
    assert d.aspects() == pytest.approx((1.5, 1.5, 1.5))  # from the scan size until a tile arrives
    tiles.tile_ready.emit(1, 1, np.full((300, 200, 3), 90, np.uint8), 0)
    assert d.aspects()[1] == pytest.approx(200 / 300)

    d.pick_btn.setChecked(True)
    d._render()
    windows = dict(d.canvas._frames)
    assert windows[1].width() / windows[1].height() == pytest.approx(200 / 300)


def test_the_folder_field_starts_on_the_sheet_folder_and_trims_its_text(dialog):
    d = dialog()
    assert d.folder() == "/out"
    d.folder_edit.setText("  /elsewhere  ")
    assert d.folder() == "/elsewhere"


class MarkRepo:
    def __init__(self):
        self.data = {MARKS_KEY: {"elsewhere": {"symbol": "box", "crop": None}}}

    def get_global_setting(self, key, default=None):
        return self.data.get(key, default)

    def save_global_setting(self, key, value):
        self.data[key] = value


def _at(d, index, fx=0.5, fy=0.5):
    d._render()
    rect = d.canvas._frame_rect(dict(d.canvas._frames)[index])
    return QPointF(rect.x() + fx * rect.width(), rect.y() + fy * rect.height())


def _tool(d, tool):
    d.mark_btn.setChecked(True)
    d.symbol_btn.setCurrentIndex(d.symbol_btn.findData(tool))


def _symbols(d):
    return {i: mark.symbol for i, mark in enumerate(d.marks()) if mark}


def test_a_click_adds_replaces_and_removes_a_mark(dialog):
    d = dialog(4)
    _tool(d, BOX)
    _drag(d.canvas, _at(d, 1), _at(d, 1))
    assert _symbols(d) == {1: BOX}
    _tool(d, CROSS)
    _drag(d.canvas, _at(d, 1), _at(d, 1))
    assert _symbols(d) == {1: CROSS}
    _drag(d.canvas, _at(d, 1), _at(d, 1))
    assert _symbols(d) == {}
    assert d.kept_frames() == d._frames


def test_a_drag_draws_crop_lines_and_a_click_removes_them(dialog):
    tiles = FakeTiles()
    d = dialog(4, tiles=tiles)
    _tool(d, "crop")
    _drag(d.canvas, _at(d, 0, 0.2, 0.2), _at(d, 0, 0.6, 0.7))
    assert not any(d.marks())
    tiles.tile_ready.emit(1, 0, np.zeros((200, 300, 3), np.uint8), 0)
    _drag(d.canvas, _at(d, 0, 0.2, 0.2), _at(d, 0, 0.6, 0.7))
    assert d.marks()[0].crop == pytest.approx((0.2, 0.2, 0.6, 0.7), abs=0.02)
    _drag(d.canvas, _at(d, 0), _at(d, 0))
    assert not any(d.marks())


def test_crop_lines_keep_their_place_on_a_frame_that_orient_after_crop_turned(dialog):
    tiles = FakeTiles()
    d = dialog(4, tiles=tiles)
    tiles.tile_ready.emit(1, 0, np.zeros((300, 200, 3), np.uint8), 1)
    _tool(d, "crop")
    _drag(d.canvas, _at(d, 0, 0.1, 0.2), _at(d, 0, 0.4, 0.8))
    # The strip shows the scan, so the upright print is a quarter turn counterclockwise from it.
    assert d.marks()[0].crop == pytest.approx((0.2, 0.6, 0.8, 0.9), abs=0.02)


def test_a_crop_past_the_frame_stops_at_its_edge(dialog):
    tiles = FakeTiles()
    d = dialog(4, tiles=tiles)
    tiles.tile_ready.emit(1, 0, np.zeros((200, 300, 3), np.uint8), 0)
    _tool(d, "crop")
    _drag(d.canvas, _at(d, 0, 0.5, 0.5), _at(d, 0, 1.8, 1.8))
    assert d.marks()[0].crop == pytest.approx((0.5, 0.5, 1.0, 1.0), abs=0.02)


def test_picking_and_marking_exclude_each_other(dialog):
    d = dialog(4)
    d.pick_btn.setChecked(True)
    d.mark_btn.setChecked(True)
    assert not d.pick_btn.isChecked() and not d.symbol_rail.isHidden()
    d.pick_btn.setChecked(True)
    assert not d.mark_btn.isChecked() and d.symbol_rail.isHidden()


def test_marks_follow_their_frame_into_another_order(dialog):
    frames = [replace(f, facts=FrameFacts(capture_time=f"2026-01-0{3 - i} 00:00:00")) for i, f in enumerate(_frames(3))]
    d = dialog(frames=frames)
    _tool(d, CIRCLE)
    d._on_frame_clicked(0)
    d.order_btn.setCurrentIndex(1)
    assert d.numbers() == (2, 1, 0)
    assert _symbols(d) == {2: CIRCLE}


def test_marks_return_after_cancel_and_leave_other_frames_and_rejects_alone(dialog):
    repo = MarkRepo()
    d = dialog(4, rejected=(3,), repo=repo)
    _tool(d, BOX)
    d._on_frame_clicked(2)
    d.reject()
    assert set(repo.data[MARKS_KEY]) == {"elsewhere", "2"}
    again = dialog(4, rejected=(3,), repo=repo)
    assert _symbols(again) == {2: BOX}
    assert [f.asset["excluded"] for f in again._frames] == [False, False, False, True]


def test_pencil_marks_off_prints_clean_and_keeps_the_marks(dialog):
    repo = MarkRepo()
    d = dialog(4, repo=repo)
    _tool(d, BOX)
    d._on_frame_clicked(0)
    d.pencil_btn.setChecked(False)
    assert d.marks() == () and not d.mark_btn.isEnabled() and not d.mark_btn.isChecked()
    assert d.settings().pencil_marks is False
    d.reject()
    assert "0" in repo.data[MARKS_KEY]


@pytest.mark.parametrize("answer", [True, False])
def test_clearing_the_marks_asks_first(dialog, monkeypatch, answer):
    monkeypatch.setattr("negpy.desktop.view.widgets.contact_sheet_dialog.confirm_action", lambda *_a, **_k: answer)
    d = dialog(4)
    _tool(d, BOX)
    d._on_frame_clicked(0)
    d.mark_btn.clear_btn.click()
    assert bool(_symbols(d)) is not answer
    assert d.mark_btn.clear_btn.isHidden() is answer


def _double_click(d, index):
    pos = _at(d, index)
    _drag(d.canvas, pos, pos)
    d.canvas.mouseDoubleClickEvent(_mouse(QEvent.Type.MouseButtonDblClick, pos))
    d.canvas.mouseReleaseEvent(_mouse(QEvent.Type.MouseButtonRelease, pos, Qt.MouseButton.NoButton))


def _answer(monkeypatch, crop, code=QDialog.DialogCode.Accepted, seen=None):
    def run(self):
        if seen is not None:
            seen.append(self)
        self.canvas.set_crop(crop)
        return code

    monkeypatch.setattr(FrameCropDialog, "exec", run)


@pytest.mark.parametrize("tool", [None, BOX, CROSS, "crop"])
def test_a_double_click_sets_the_crop_and_keeps_the_symbol(dialog, monkeypatch, tool):
    tiles = FakeTiles()
    d = dialog(4, tiles=tiles)
    d._set_mark(1, SheetMark(BOX))
    if tool:
        _tool(d, tool)
    _answer(monkeypatch, (0.1, 0.2, 0.6, 0.7))
    _double_click(d, 1)
    assert d.marks()[1] == SheetMark(BOX, (0.1, 0.2, 0.6, 0.7))
    assert tiles.large == [d._frames[1]] and tiles.cancelled == [101]


def test_a_double_click_while_picking_leaves_the_frame_in(dialog, monkeypatch):
    d = dialog(4)
    d.pick_btn.setChecked(True)
    _answer(monkeypatch, None)
    _double_click(d, 1)
    assert d.numbers() == (0, 1, 2, 3)


def test_cancel_in_the_large_view_keeps_the_old_crop(dialog, monkeypatch):
    d = dialog(4)
    d._set_mark(1, SheetMark(crop=(0.1, 0.1, 0.5, 0.5)))
    _answer(monkeypatch, None, QDialog.DialogCode.Rejected)
    _double_click(d, 1)
    assert d.marks()[1].crop == (0.1, 0.1, 0.5, 0.5)
    _answer(monkeypatch, None)
    _double_click(d, 1)
    assert not any(d.marks())


def test_a_new_crop_turns_the_pencil_marks_on(dialog, monkeypatch):
    d = dialog(4)
    d.pencil_btn.setChecked(False)
    _answer(monkeypatch, (0.1, 0.1, 0.5, 0.5))
    _double_click(d, 0)
    assert d.marks()[0].crop == (0.1, 0.1, 0.5, 0.5)


def test_a_shaky_double_click_with_the_crop_tool_changes_nothing(dialog, monkeypatch):
    tiles = FakeTiles()
    d = dialog(4, tiles=tiles)
    tiles.tile_ready.emit(1, 1, np.zeros((200, 300, 3), np.uint8), 0)
    _tool(d, BOX)
    _drag(d.canvas, _at(d, 1), _at(d, 1))
    _tool(d, "crop")
    _drag(d.canvas, _at(d, 1, 0.2, 0.2), _at(d, 1, 0.6, 0.7))
    before = d.marks()[1]
    assert before.symbol == BOX and before.crop
    _answer(monkeypatch, None, QDialog.DialogCode.Rejected)
    start = _at(d, 1)
    _drag(d.canvas, start, QPointF(start.x() + 5, start.y() + 5))
    d.canvas.mouseDoubleClickEvent(_mouse(QEvent.Type.MouseButtonDblClick, start))
    assert d.marks()[1] == before


def test_a_failed_save_of_the_marks_still_closes_the_dialog(dialog):
    class LockedRepo(MarkRepo):
        def save_global_setting(self, key, value):
            raise OSError("database is locked")

    tiles = FakeTiles()
    d = dialog(4, repo=LockedRepo(), tiles=tiles)
    d.show()
    d._set_mark(1, SheetMark(BOX))
    d.cancel_btn.click()
    assert not d.isVisible() and tiles.cancelled == [1]


def _turned(frames, **geometry):
    return [replace(f, config=replace(f.config, geometry=replace(f.config.geometry, **geometry))) for f in frames]


def test_crop_lines_go_when_the_photo_is_turned_and_the_symbol_stays(dialog):
    repo = MarkRepo()
    d = dialog(2, repo=repo)
    d._set_mark(0, SheetMark(BOX, (0.1, 0.1, 0.5, 0.5)))
    d.reject()
    assert dialog(2, repo=repo).marks()[0].crop == (0.1, 0.1, 0.5, 0.5)
    assert dialog(frames=_turned(_frames(2), rotation=1), repo=repo).marks()[0] == SheetMark(BOX)


def test_clearing_the_marks_also_forgets_crop_lines_of_a_turned_photo(dialog, monkeypatch):
    monkeypatch.setattr("negpy.desktop.view.widgets.contact_sheet_dialog.confirm_action", lambda *_a, **_k: True)
    repo = MarkRepo()
    d = dialog(2, repo=repo)
    d._set_mark(0, SheetMark(crop=(0.1, 0.1, 0.5, 0.5)))
    d.reject()
    turned = dialog(frames=_turned(_frames(2), rotation=1), repo=repo)
    turned._set_mark(1, SheetMark(BOX))
    turned.mark_btn.clear_btn.click()
    turned.reject()
    assert set(repo.data[MARKS_KEY]) == {"elsewhere"}
