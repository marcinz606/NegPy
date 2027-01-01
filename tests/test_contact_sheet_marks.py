import numpy as np
import pytest

from negpy.desktop.view.widgets.contact_sheet_dialog import ContactSheetDialog
from negpy.domain.models import WorkspaceConfig
from negpy.services.export.contact_sheet import ContactSheetService
from negpy.services.export.contact_sheet_layout import DEFAULT_PAPER, ContactSheetSettings, plan_rows, plan_sheets
from negpy.services.export.contact_sheet_marks import (
    GREASE_COLORS,
    MARK_KINDS,
    FrameAnnotation,
    FrameMark,
)
from negpy.services.export.contact_sheet_roll import FrameFacts, SheetFrame, SheetLook
from negpy.services.film_edge.edge import EdgeStyle
from negpy.services.film_edge.geometry import SheetFormat, film_geometry


def _look(white_paper: bool = False) -> SheetLook:
    return SheetLook(
        palette="bw",
        black=20,
        edge=EdgeStyle("kodak", "KODAK", "TRI-X 400", dx=False),
        label="",
        white_paper=white_paper,
    )


def _dark_tiles(n: int = 6) -> list[np.ndarray]:
    return [np.full((80, 120, 3), 40, dtype=np.uint8) for _ in range(n)]


@pytest.mark.parametrize("kind", MARK_KINDS)
def test_render_sheet_with_each_mark_kind(kind: str) -> None:
    geo = film_geometry(SheetFormat.FULL_FRAME, "6×6")
    plan = plan_sheets(DEFAULT_PAPER.width, DEFAULT_PAPER.height, geo, 6, label=False)
    tiles = _dark_tiles(6)
    turns = [0] * 6
    look = _look()

    base = ContactSheetService.render_sheet(plan, 0, tiles, turns, 4.0, look, draft=True)
    mark = FrameMark(
        kind=kind,
        color="red",
        rect=(0.15, 0.2, 0.85, 0.8) if kind == "crop" else None,
        strokes=(((0.2, 0.2), (0.5, 0.6), (0.8, 0.3)),) if kind == "freehand" else (),
    )
    ann = FrameAnnotation(marks=(mark,), note="+1/2" if kind == "circle" else "", note_color="yellow")
    marked = ContactSheetService.render_sheet(plan, 0, tiles, turns, 4.0, look, draft=True, annotations=[ann, None, None, None, None, None])
    assert marked.shape == base.shape
    assert not np.array_equal(marked, base)

    # Deterministic rendering: rendering twice produces identical pixels.
    marked_again = ContactSheetService.render_sheet(
        plan, 0, tiles, turns, 4.0, look, draft=True, annotations=[ann, None, None, None, None, None]
    )
    assert np.array_equal(marked, marked_again)


def test_render_sheet_row_mode_with_notes_and_colors() -> None:
    geo = film_geometry(SheetFormat.FULL_FRAME, "6×6")
    aspects = [1.5] * 4
    plan = plan_rows(DEFAULT_PAPER.width, DEFAULT_PAPER.height, geo, aspects, label=False)
    tiles = _dark_tiles(4)
    turns = [0] * 4
    look = _look(white_paper=True)

    base = ContactSheetService.render_sheet(plan, 0, tiles, turns, 4.0, look, draft=True)
    annotations = [
        FrameAnnotation(marks=(FrameMark("circle", color=color),), note="PRINT", note_color=color) for color in list(GREASE_COLORS)[:4]
    ]
    marked = ContactSheetService.render_sheet(plan, 0, tiles, turns, 4.0, look, draft=True, annotations=annotations)
    assert not np.array_equal(marked, base)


def test_dialog_mark_tools_and_annotations_alignment(qapp) -> None:
    _ = qapp
    frames = [
        SheetFrame(
            {"path": f"/r/{i}.tif", "name": f"frame_{i:02d}.tif", "hash": str(i), "excluded": False},
            WorkspaceConfig(),
            FrameFacts(scan_size=(3000, 2000)),
        )
        for i in range(6)
    ]
    dlg = ContactSheetDialog(
        frames,
        SheetFormat.FULL_FRAME,
        "6×6",
        ContactSheetSettings(),
        lambda _fmt: _look(),
        "ROLL 1",
        "",
    )

    # Select Circle tool (index 1) and Yellow color.
    dlg.mark_tool_btn.setCurrentIndex(1)
    dlg._set_mark_color("yellow")
    assert dlg.canvas._mark_tool == "circle"

    # Mark frame 0 and frame 2; toggle frame 0 off then back on.
    dlg._on_frame_marked(0)
    assert 0 in dlg._annotations
    dlg._on_frame_marked(0)
    assert 0 not in dlg._annotations
    dlg._on_frame_marked(0)
    dlg._on_frame_marked(2)

    # Draw custom crop box on frame 2 and freehand stroke on frame 1.
    dlg._on_frame_crop_drawn(2, (0.2, 0.2, 0.8, 0.8))
    dlg._on_frame_stroke_drawn(1, ((0.1, 0.1), (0.9, 0.9)))
    assert len(dlg._annotations[2].marks) == 2
    assert dlg._annotations[1].marks[0].kind == "freehand"

    # Excluding frame 1 keeps annotations aligned to kept_frames / numbers.
    dlg._left_out.add(1)
    anns = dlg.annotations()
    nums = dlg.numbers()
    assert len(anns) == len(nums) == 5
    assert anns[nums.index(0)] is not None
    assert anns[nums.index(2)] is not None
    assert anns[nums.index(3)] is None

    # Pick Frames and Mark tools are mutually exclusive.
    dlg.pick_btn.setChecked(True)
    assert dlg._mark_tool is None
    assert dlg.mark_tool_btn.currentIndex() == 0

    dlg.mark_tool_btn.setCurrentIndex(2)
    assert not dlg.pick_btn.isChecked()

    # Clear all wipes annotations.
    dlg._on_clear_all_marks()
    assert dlg._annotations == {}
    dlg.close()


def test_dialog_zoom_view_navigation_and_controls(qapp) -> None:
    _ = qapp
    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QKeyEvent

    frames = [
        SheetFrame(
            {"path": f"/r/{i}.tif", "name": f"frame_{i:02d}.tif", "hash": str(i), "excluded": False},
            WorkspaceConfig(),
            FrameFacts(scan_size=(3000, 2000)),
        )
        for i in range(6)
    ]
    dlg = ContactSheetDialog(
        frames,
        SheetFormat.FULL_FRAME,
        "6×6",
        ContactSheetSettings(),
        lambda _fmt: _look(),
        "ROLL 1",
        "",
    )
    dlg._tiles = [np.full((60, 90, 3), 80 + i * 10, dtype=np.uint8) for i in range(6)]

    # Enter zoom view on frame 1.
    dlg.enter_zoom(1)
    assert dlg._zoom_index == 1
    assert dlg._view_stack.currentIndex() == 1
    assert dlg._mini_canvas._focus_frame == 1
    assert dlg._sheet_top_controls.isHidden()
    assert dlg._sheet_bottom_controls.isHidden()
    assert not dlg._zoom_header.isHidden()

    # Right arrow moves to frame 2, Left arrow moves back to frame 1.
    dlg.keyPressEvent(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Right, Qt.KeyboardModifier.NoModifier))
    assert dlg._zoom_index == 2
    dlg.keyPressEvent(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Left, Qt.KeyboardModifier.NoModifier))
    assert dlg._zoom_index == 1

    # Clicking frame 3 on miniature switches zoom view to frame 3.
    dlg._mini_canvas.frame_clicked.emit(3)
    assert dlg._zoom_index == 3

    # Marking works inside zoom view.
    dlg.mark_tool_btn.setCurrentIndex(1)
    dlg._on_frame_marked(3)
    assert 3 in dlg._annotations

    # Esc exits zoom view without closing the dialog.
    dlg.keyPressEvent(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier))
    assert dlg._zoom_index is None
    assert dlg._view_stack.currentIndex() == 0
    assert not dlg._sheet_top_controls.isHidden()
    assert not dlg._sheet_bottom_controls.isHidden()

    # Double-clicking miniature also exits zoom view.
    dlg.enter_zoom(0)
    assert dlg._zoom_index == 0
    dlg._mini_canvas.mini_double_clicked.emit()
    assert dlg._zoom_index is None
    dlg.close()


def test_hit_test_move_and_selective_erase(qapp) -> None:
    _ = qapp
    from negpy.services.export.contact_sheet_marks import hit_test_annotation, paint_frame_annotation

    ann = FrameAnnotation(
        marks=(FrameMark("circle", color="red"), FrameMark("star", color="yellow")),
        note="PRINT",
        note_color="white",
    )
    # Star in top-right corner hits before the larger circle.
    assert hit_test_annotation(ann, 0.80, 0.22) == "mark:1"
    # Note at bottom-center hits as "note".
    assert hit_test_annotation(ann, 0.50, 0.88) == "note"
    # Moving the star updates its bounds and hit-test location.
    moved_canvas = np.full((120, 180, 3), 30, dtype=np.uint8)
    base_canvas = moved_canvas.copy()
    paint_frame_annotation(base_canvas, (0.0, 0.0, 180.0, 120.0), ann, slot=0, s=4.0)
    moved_ann = FrameAnnotation(
        marks=(ann.marks[0], FrameMark("star", color="yellow", offset=(-0.55, 0.35))),
        note="PRINT",
        note_color="white",
        note_offset=(0.0, -0.45),
    )
    paint_frame_annotation(moved_canvas, (0.0, 0.0, 180.0, 120.0), moved_ann, slot=0, s=4.0)
    assert not np.array_equal(moved_canvas, base_canvas)
    assert hit_test_annotation(moved_ann, 0.25, 0.57) == "mark:1"
    assert hit_test_annotation(moved_ann, 0.50, 0.43) == "note"

    frames = [
        SheetFrame(
            {"path": f"/r/{i}.tif", "name": f"frame_{i:02d}.tif", "hash": str(i), "excluded": False},
            WorkspaceConfig(),
            FrameFacts(scan_size=(3000, 2000)),
        )
        for i in range(4)
    ]
    dlg = ContactSheetDialog(
        frames,
        SheetFormat.FULL_FRAME,
        "6×6",
        ContactSheetSettings(),
        lambda _fmt: _look(),
        "ROLL 1",
        "",
    )
    dlg._set_annotation(0, ann)
    # Move mark:1 and note via dialog handlers.
    dlg._on_frame_mark_moved(0, "mark:1", -0.2, 0.1)
    assert dlg._annotations[0].marks[1].offset == (-0.2, 0.1)
    dlg._on_frame_mark_moved(0, "note", 0.1, -0.3)
    assert dlg._annotations[0].note_offset == (0.1, -0.3)
    # Selective erase removes only mark:1, leaving circle and note intact.
    dlg._on_frame_mark_deleted(0, "mark:1")
    assert len(dlg._annotations[0].marks) == 1
    assert dlg._annotations[0].marks[0].kind == "circle"
    assert dlg._annotations[0].note == "PRINT"
    # Selective erase removes the note.
    dlg._on_frame_mark_deleted(0, "note")
    assert dlg._annotations[0].note == ""
    assert len(dlg._annotations[0].marks) == 1
    dlg.close()


def test_batch_select_and_paper_marks(qapp, monkeypatch) -> None:
    _ = qapp
    from PyQt6.QtWidgets import QInputDialog
    from negpy.services.export.contact_sheet_marks import PaperMark, hit_test_paper_marks

    frames = [
        SheetFrame(
            {"path": f"/r/{i}.tif", "name": f"frame_{i:02d}.tif", "hash": str(i), "excluded": False},
            WorkspaceConfig(),
            FrameFacts(scan_size=(3000, 2000)),
        )
        for i in range(6)
    ]
    dlg = ContactSheetDialog(
        frames,
        SheetFormat.FULL_FRAME,
        "6×6",
        ContactSheetSettings(),
        lambda _fmt: _look(),
        "ROLL 1",
        "",
    )

    # Batch select is off (unchecked) by default.
    assert not dlg.batch_btn.isChecked()
    assert dlg._batch_bar.isHidden()

    # Toggle batch select on and click frames 1 and 3.
    dlg.batch_btn.setChecked(True)
    assert not dlg._batch_bar.isHidden()
    dlg._on_frame_clicked(1)
    dlg._on_frame_clicked(3)
    assert dlg._batch_selected == {1, 3}

    # Apply "Star" to selected frames via mocked QInputDialog.getItem.
    monkeypatch.setattr(QInputDialog, "getItem", staticmethod(lambda *_args, **_kw: ("Star", True)))
    dlg._apply_batch()
    assert dlg._annotations[1].marks[0].kind == "star"
    assert dlg._annotations[3].marks[0].kind == "star"
    assert not dlg.batch_btn.isChecked()

    # Batch reject (Pick Frames) on frame 0 and 2.
    dlg.batch_btn.setChecked(True)
    dlg._on_frame_clicked(0)
    dlg._on_frame_clicked(2)
    monkeypatch.setattr(QInputDialog, "getItem", staticmethod(lambda *_args, **_kw: ("Reject / Restore (Pick Frames)", True)))
    dlg._apply_batch()
    assert {0, 2}.issubset(dlg._left_out)

    # Paper notes/marks controls are hidden when inactive and empty.
    assert dlg._paper_controls_widget.isHidden()

    # Toggling Paper Notes/Marks shows its independent Mark and Mark tools/options rows.
    dlg.paper_notes_btn.setChecked(True)
    assert not dlg._paper_controls_widget.isHidden()
    assert dlg._paper_tool == "note"
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *_args, **_kw: ("ROLL 1 TEST", True)))
    dlg._on_paper_marked(0.5, 0.94)
    dlg._on_paper_stroke_drawn(((0.1, 0.92), (0.2, 0.94)))
    assert len(dlg.paper_marks()) == 2
    assert hit_test_paper_marks(dlg.paper_marks(), 0, 0.5, 0.94) == 0

    # Unchecking keeps controls visible because paper marks still exist.
    dlg.paper_notes_btn.setChecked(False)
    assert not dlg._paper_controls_widget.isHidden()

    dlg._on_paper_mark_moved(0, -0.1, -0.02)
    assert dlg.paper_marks()[0].pos == (0.4, 0.92)

    geo = film_geometry(SheetFormat.FULL_FRAME, "6×6")
    plan = plan_sheets(DEFAULT_PAPER.width, DEFAULT_PAPER.height, geo, 6, label=False)
    tiles = _dark_tiles(6)
    base = ContactSheetService.render_sheet(plan, 0, tiles, [0] * 6, 4.0, _look(), draft=True)
    with_paper = ContactSheetService.render_sheet(plan, 0, tiles, [0] * 6, 4.0, _look(), draft=True, paper_marks=dlg.paper_marks())
    assert not np.array_equal(with_paper, base)

    dlg._on_paper_mark_deleted(1)
    assert len(dlg.paper_marks()) == 1
    assert isinstance(dlg.paper_marks()[0], PaperMark)

    # On White Paper, white paper marks automatically render in black for visibility.
    white_pm = (PaperMark(page=0, kind="note", color="white", pos=(0.5, 0.92), note="TEST"),)
    white_base = ContactSheetService.render_sheet(plan, 0, tiles, [0] * 6, 4.0, _look(white_paper=True), draft=True)
    white_with_note = ContactSheetService.render_sheet(
        plan, 0, tiles, [0] * 6, 4.0, _look(white_paper=True), draft=True, paper_marks=white_pm
    )
    assert not np.array_equal(white_with_note, white_base)
    diff_mask = np.any(white_with_note != white_base, axis=2)
    assert white_with_note[diff_mask].mean() < 160

    # Deleting the last paper mark while inactive hides the controls again.
    dlg._on_paper_mark_deleted(0)
    assert dlg._paper_controls_widget.isHidden()
    dlg.close()
