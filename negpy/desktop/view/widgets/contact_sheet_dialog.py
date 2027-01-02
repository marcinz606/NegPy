from negpy.kernel.system.i18n import mark, tr
from negpy.kernel.system.text import plural
from dataclasses import replace
from typing import Callable, Optional, Protocol, Sequence

import numpy as np
from PyQt6.QtCore import QEvent, QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from negpy.desktop.view.canvas.overlay import draw_resize_handles, draw_view_badge, hit_resize_handle, resize_cursor, view_badge_width
from negpy.desktop.view.styles.templates import (
    field_row,
    hint_label,
    icon_button,
    labeled_toggle,
    pin_dialog_default,
    set_hint_kind,
    tool_toggle,
    with_alpha,
    wrap_tooltip,
)
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.dialog_geometry import remember_dialog_geometry
from negpy.desktop.view.widgets.marks import draw_mark_badge
from negpy.desktop.view.widgets.section_help_dialog import SectionHelpDialog, has_guide
from negpy.desktop.view.widgets.sliders import CompactSlider, SliderGroup, align_slider_columns
from negpy.desktop.view.widgets.step_combo import StepCombo
from negpy.domain.interfaces import IRepository
from negpy.features.geometry.models import orients_on_arm
from negpy.services.export.contact_sheet import ContactSheetService
from negpy.services.export.contact_sheet_marks import (
    DEFAULT_CROP_RECT,
    GREASE_COLORS,
    FrameAnnotation,
    FrameMark,
    PaperMark,
    grease_rgb,
    hit_test_annotation,
    hit_test_paper_marks,
    paint_frame_annotation,
    paper_mark_norm_bounds,
    target_norm_bounds,
)
from negpy.services.export.contact_sheet_layout import (
    DEFAULT_PAPER,
    DPI_CHOICES,
    ILFORD_PAPERS,
    PAPER_MAX,
    PAPER_MIN,
    SHEET_ORDERS,
    ContactSheetSettings,
    SheetPlan,
    best_dpi,
    better_orientation,
    clamp_paper,
    dpi_allowed,
    paper_preset,
    plan_capacity,
    plan_rows,
    plan_sheets,
    snap_paper,
)
from negpy.services.film_edge.geometry import FRAME_SIZES_120, FilmGeometry, SheetFormat, film_geometry
from negpy.services.export.contact_sheet_roll import (
    SheetFrame,
    SheetLook,
    StraightProof,
    creation_order,
    frame_order,
    print_aspect,
    scene_breaks,
    scene_of,
    scene_order,
    turns_for,
)

_GUIDE_KEY = "contact_sheet"
_FORMATS: tuple[SheetFormat, ...] = (SheetFormat.FULL_FRAME, SheetFormat.HALF_FRAME, SheetFormat.MEDIUM)
_FRAME_SIZES: tuple[str, ...] = tuple(FRAME_SIZES_120)
_CUSTOM_PAPER = len(ILFORD_PAPERS)
_PRINTS = (tr("As Edited"), tr("Straight Proof"))
_AS_EDITED, _STRAIGHT_PROOF = 0, 1
_ORDERS = (mark("Name"), mark("Date"), mark("Scene"), mark("Frame No."))
_BY_NAME, _BY_DATE, _BY_SCENE, _BY_FRAME = 0, 1, 2, 3
_EDITED_TILES, _PROOF_TILES, _SCENE_PROOF_TILES = 0, 1, 2
_CANVAS_PAD = 28.0
_TILE_REPAINT_MS = 120
_MARK_TOOLS: tuple[tuple[Optional[str], str], ...] = (
    (None, mark("Off")),
    ("circle", mark("Circle")),
    ("crop", mark("Crop Box")),
    ("cross", mark("Cross (X)")),
    ("check", mark("Check")),
    ("star", mark("Star")),
    ("freehand", mark("Freehand")),
    ("note", mark("Print Note")),
)
_MARK_EDIT_TOOLS: tuple[tuple[Optional[str], str], ...] = (
    (None, mark("Off")),
    ("move", mark("Move Mark")),
    ("erase_mark", mark("Erase Mark")),
    ("erase", mark("Erase Frame")),
)
_PENCIL_COLORS: tuple[tuple[str, str], ...] = (
    ("red", mark("Red")),
    ("yellow", mark("Yellow")),
    ("white", mark("White")),
    ("blue", mark("Blue")),
    ("black", mark("Black")),
)


class PreviewTiles(Protocol):
    tile_ready: object

    def render(self, frames: tuple[SheetFrame, ...]) -> int: ...

    def cancel(self, generation: int) -> None: ...


def _mm(value: float) -> str:
    return f"{value:.1f}".rstrip("0").rstrip(".")


def _draw_target_highlight(
    painter: QPainter,
    win: QRectF,
    ann: Optional[FrameAnnotation],
    target: Optional[str],
    *,
    erase: bool = False,
    offset_px: tuple[float, float] = (0.0, 0.0),
) -> None:
    """Draw a clear hover/drag highlight around one mark or print note inside `win`."""
    bounds = target_norm_bounds(ann, target)
    if bounds is None:
        return
    nx0, ny0, nx1, ny1 = bounds
    dx, dy = offset_px
    r = QRectF(
        win.left() + nx0 * win.width() + dx,
        win.top() + ny0 * win.height() + dy,
        (nx1 - nx0) * win.width(),
        (ny1 - ny0) * win.height(),
    )
    color = QColor(255, 86, 70) if erase else QColor(THEME.text_primary)
    fill = QColor(255, 86, 70, 42) if erase else QColor(255, 255, 255, 28)
    painter.setBrush(fill)
    painter.setPen(QPen(color, 2, Qt.PenStyle.DashLine if erase else Qt.PenStyle.SolidLine))
    painter.drawRect(r)


class SheetCanvas(QWidget):
    paper_dragged = pyqtSignal(float, float)
    paper_released = pyqtSignal()
    frame_clicked = pyqtSignal(int)
    frame_double_clicked = pyqtSignal(int)
    mini_double_clicked = pyqtSignal()
    frame_marked = pyqtSignal(int)
    frame_mark_deleted = pyqtSignal(int, str)
    frame_mark_moved = pyqtSignal(int, str, float, float)
    frame_crop_drawn = pyqtSignal(int, tuple)
    frame_stroke_drawn = pyqtSignal(int, tuple)
    frame_cleared = pyqtSignal(int)
    paper_marked = pyqtSignal(float, float)
    paper_stroke_drawn = pyqtSignal(tuple)
    paper_mark_deleted = pyqtSignal(int)
    paper_mark_moved = pyqtSignal(int, float, float)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        # Taking focus on press commits a half-typed size box.
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setMinimumSize(420, 420)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._paper = (1.0, 1.0)
        self._image: Optional[QImage] = None
        self._drag: Optional[str] = None
        self._held_scale: Optional[float] = None
        self._held_center: Optional[QPointF] = None
        self._readout = ""
        self._frames: list[tuple[int, QRectF]] = []
        self._left_out: set[int] = set()
        self._picking = False
        self._batch_mode = False
        self._batch_selected: set[int] = set()
        self._paper_mode = False
        self._paper_tool: Optional[str] = None
        self._paper_marks_list: list[PaperMark] = []
        self._paper_page = 0
        self._paper_stroke_drag: Optional[list[QPointF]] = None
        self._paper_move_drag: Optional[tuple[int, QPointF, QPointF]] = None
        self._hover_paper_idx: Optional[int] = None
        self._mark_tool: Optional[str] = None
        self._mark_color = "red"
        self._annotations_map: dict[int, FrameAnnotation] = {}
        self._crop_drag: Optional[tuple[int, QPointF, QPointF]] = None
        self._stroke_drag: Optional[tuple[int, list[QPointF]]] = None
        self._move_drag: Optional[tuple[int, str, QPointF, QPointF]] = None
        self._hover_target: Optional[tuple[int, str]] = None
        self._hover: Optional[int] = None
        self._focus_frame: Optional[int] = None
        self._mini_mode = False

    def set_paper(self, width: float, height: float, readout: str = "") -> None:
        self._paper = (width, height)
        self._readout = readout
        self.update()

    def set_image(self, image: Optional[QImage]) -> None:
        self._image = image
        self.update()

    def set_frames(
        self,
        frames: list[tuple[int, QRectF]],
        left_out: set[int],
        picking: bool,
        batch_mode: bool = False,
        batch_selected: Optional[set[int]] = None,
    ) -> None:
        """`frames` are (frame index, window in paper mm)."""
        self._frames = frames
        self._left_out = set(left_out)
        self._picking = picking
        self._batch_mode = batch_mode
        self._batch_selected = set(batch_selected or ())
        if not self._interactive():
            self._hover = None
        self.update()

    def set_paper_marking(
        self,
        enabled: bool,
        page: int,
        paper_marks: Sequence[PaperMark],
        tool: Optional[str] = None,
    ) -> None:
        """Configure blank-paper marking mode, active paper tool, and current page marks."""
        self._paper_mode = enabled
        self._paper_tool = tool
        self._paper_page = page
        self._paper_marks_list = list(paper_marks)
        self._paper_stroke_drag = None
        self._paper_move_drag = None
        self._hover_paper_idx = None
        self.update()

    def set_marking(self, tool: Optional[str], color: str) -> None:
        """Set active grease-pencil marking tool and color."""
        self._mark_tool = tool
        self._mark_color = color
        self._crop_drag = None
        self._stroke_drag = None
        self._move_drag = None
        self._hover_target = None
        if not self._interactive():
            self._hover = None
        self.update()

    def set_annotations(self, annotations: dict[int, FrameAnnotation]) -> None:
        """Provide current frame annotations for mark hover hit-testing."""
        self._annotations_map = dict(annotations)
        self.update()

    def _hit_target(self, frame: int, pos: QPointF) -> Optional[str]:
        win = self._frame_window(frame)
        if win is None or win.width() <= 0 or win.height() <= 0:
            return None
        nx = (pos.x() - win.left()) / win.width()
        ny = (pos.y() - win.top()) / win.height()
        return hit_test_annotation(self._annotations_map.get(frame), nx, ny)

    def set_focus_frame(self, index: Optional[int], mini: bool = False) -> None:
        """Enable miniature loupe navigation mode highlighting `index`."""
        self._focus_frame = index
        self._mini_mode = mini
        if mini:
            self.setMinimumSize(180, 180)
        self.update()

    def _interactive(self) -> bool:
        return self._picking or self._batch_mode or self._mark_tool is not None or self._mini_mode

    def dragging(self) -> bool:
        return self._drag is not None

    def _frame_rect(self, rect_mm: QRectF) -> QRectF:
        s = self.px_per_mm()
        origin = self.sheet_rect().topLeft()
        return QRectF(origin.x() + rect_mm.x() * s, origin.y() + rect_mm.y() * s, rect_mm.width() * s, rect_mm.height() * s)

    def _frame_window(self, index: int) -> Optional[QRectF]:
        for frame_idx, rect_mm in self._frames:
            if frame_idx == index:
                return self._frame_rect(rect_mm)
        return None

    def _any_frame_at(self, pos: QPointF) -> Optional[int]:
        for index, rect_mm in self._frames:
            if self._frame_rect(rect_mm).contains(pos):
                return index
        return None

    def _frame_at(self, pos: QPointF) -> Optional[int]:
        if not self._interactive():
            return None
        return self._any_frame_at(pos)

    def px_per_mm(self) -> float:
        if self._held_scale is not None:
            return self._held_scale
        w, h = self._paper
        pad = 12.0 if self._mini_mode else _CANVAS_PAD
        avail_w = max(1.0, self.width() - 2 * pad)
        avail_h = max(1.0, self.height() - 2 * pad)
        return max(0.05, min(avail_w / w, avail_h / h))

    def _center(self) -> QPointF:
        return self._held_center if self._held_center is not None else QPointF(self.width() / 2, self.height() / 2)

    def sheet_rect(self) -> QRectF:
        s = self.px_per_mm()
        w, h = self._paper[0] * s, self._paper[1] * s
        center = self._center()
        return QRectF(center.x() - w / 2, center.y() - h / 2, w, h)

    def _handles(self) -> tuple[dict[str, QPointF], dict[str, QPointF]]:
        r = self.sheet_rect()
        corners = {"tl": r.topLeft(), "tr": r.topRight(), "br": r.bottomRight(), "bl": r.bottomLeft()}
        edges = {
            "top": QPointF(r.center().x(), r.top()),
            "bottom": QPointF(r.center().x(), r.bottom()),
            "left": QPointF(r.left(), r.center().y()),
            "right": QPointF(r.right(), r.center().y()),
        }
        return corners, edges

    def _handle_at(self, pos: QPointF) -> Optional[str]:
        if self._mini_mode:
            return None
        corners, edges = self._handles()
        return hit_resize_handle(pos, corners) or hit_resize_handle(pos, edges)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(THEME.canvas_bg_dark_grey))
        rect = self.sheet_rect()
        if self._image is not None:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawImage(rect, self._image)
        if self._mini_mode:
            for index, rect_mm in self._frames:
                r = self._frame_rect(rect_mm)
                if index != self._focus_frame:
                    painter.fillRect(r, with_alpha(THEME.mark_shadow, 170))
                if index == self._focus_frame:
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.setPen(QPen(QColor(THEME.text_primary), 2))
                    painter.drawRect(r)
                elif index == self._hover:
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.setPen(QPen(QColor(THEME.text_hint), 1.5))
                    painter.drawRect(r)
        elif self._batch_mode:
            for index, rect_mm in self._frames:
                r = self._frame_rect(rect_mm)
                if index in self._left_out:
                    painter.fillRect(r, with_alpha(THEME.mark_shadow, 170))
                    draw_mark_badge(painter, r, check=False)
                if index in self._batch_selected:
                    painter.fillRect(r, QColor(80, 165, 255, 65))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.setPen(QPen(QColor(80, 165, 255), 2.5))
                    painter.drawRect(r)
                    draw_mark_badge(painter, r, check=True)
                elif index == self._hover:
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.setPen(QPen(QColor(THEME.text_hint), 2))
                    painter.drawRect(r)
        elif self._picking:
            for index, rect_mm in self._frames:
                rect = self._frame_rect(rect_mm)
                if index in self._left_out:
                    painter.fillRect(rect, with_alpha(THEME.mark_shadow, 170))
                    draw_mark_badge(painter, rect, check=False)
                if index == self._hover:
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.setPen(QPen(QColor(THEME.text_hint), 2))
                    painter.drawRect(rect)
        elif self._mark_tool is not None:
            r_c, g_c, b_c = grease_rgb(self._mark_color)
            pencil = QColor(r_c, g_c, b_c)
            if self._mark_tool in ("move", "erase_mark"):
                if self._move_drag is not None:
                    f_idx, tgt, p0, p1 = self._move_drag
                    win = self._frame_window(f_idx)
                    if win is not None:
                        _draw_target_highlight(
                            painter,
                            win,
                            self._annotations_map.get(f_idx),
                            tgt,
                            erase=False,
                            offset_px=(p1.x() - p0.x(), p1.y() - p0.y()),
                        )
                elif self._hover_target is not None:
                    f_idx, tgt = self._hover_target
                    win = self._frame_window(f_idx)
                    if win is not None:
                        _draw_target_highlight(
                            painter,
                            win,
                            self._annotations_map.get(f_idx),
                            tgt,
                            erase=self._mark_tool == "erase_mark",
                        )
            elif self._hover is not None:
                hover_rect = self._frame_window(self._hover)
                if hover_rect is not None:
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.setPen(QPen(pencil, 2))
                    painter.drawRect(hover_rect)
            if self._crop_drag is not None:
                frame_idx, p0, p1 = self._crop_drag
                win = self._frame_window(frame_idx)
                if win is not None:
                    x0 = max(win.left(), min(win.right(), min(p0.x(), p1.x())))
                    y0 = max(win.top(), min(win.bottom(), min(p0.y(), p1.y())))
                    x1 = max(win.left(), min(win.right(), max(p0.x(), p1.x())))
                    y1 = max(win.top(), min(win.bottom(), max(p0.y(), p1.y())))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.setPen(QPen(pencil, 2, Qt.PenStyle.DashLine))
                    painter.drawRect(QRectF(x0, y0, x1 - x0, y1 - y0))
            if self._stroke_drag is not None:
                _, pts = self._stroke_drag
                if len(pts) >= 2:
                    path = QPainterPath(pts[0])
                    for pt in pts[1:]:
                        path.lineTo(pt)
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.setPen(QPen(pencil, 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
                    painter.drawPath(path)
        if self._paper_mode or (self._paper_tool in ("move", "erase_mark") and self._paper_marks_list):
            r_c, g_c, b_c = grease_rgb(self._mark_color)
            pencil = QColor(r_c, g_c, b_c)
            if self._paper_stroke_drag is not None and len(self._paper_stroke_drag) >= 2:
                path = QPainterPath(self._paper_stroke_drag[0])
                for pt in self._paper_stroke_drag[1:]:
                    path.lineTo(pt)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(pencil, 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
                painter.drawPath(path)
            if self._paper_move_drag is not None:
                pm_idx, p0, p1 = self._paper_move_drag
                if 0 <= pm_idx < len(self._paper_marks_list):
                    nx0, ny0, nx1, ny1 = paper_mark_norm_bounds(self._paper_marks_list[pm_idx])
                    sr = self.sheet_rect()
                    pr = QRectF(
                        sr.left() + nx0 * sr.width() + (p1.x() - p0.x()),
                        sr.top() + ny0 * sr.height() + (p1.y() - p0.y()),
                        (nx1 - nx0) * sr.width(),
                        (ny1 - ny0) * sr.height(),
                    )
                    painter.setBrush(QColor(255, 255, 255, 28))
                    painter.setPen(QPen(QColor(THEME.text_primary), 2))
                    painter.drawRect(pr)
            elif self._hover_paper_idx is not None and 0 <= self._hover_paper_idx < len(self._paper_marks_list):
                nx0, ny0, nx1, ny1 = paper_mark_norm_bounds(self._paper_marks_list[self._hover_paper_idx])
                sr = self.sheet_rect()
                pr = QRectF(
                    sr.left() + nx0 * sr.width(),
                    sr.top() + ny0 * sr.height(),
                    (nx1 - nx0) * sr.width(),
                    (ny1 - ny0) * sr.height(),
                )
                is_erase = self._paper_tool == "erase_mark"
                painter.setBrush(QColor(255, 86, 70, 42) if is_erase else QColor(255, 255, 255, 28))
                painter.setPen(
                    QPen(
                        QColor(255, 86, 70) if is_erase else QColor(THEME.text_primary),
                        2,
                        Qt.PenStyle.DashLine if is_erase else Qt.PenStyle.SolidLine,
                    )
                )
                painter.drawRect(pr)
        if not self._mini_mode:
            corners, edges = self._handles()
            draw_resize_handles(painter, corners, edges)
            if self._drag is not None and self._readout:
                width = view_badge_width(painter, self._readout, dot=False)
                draw_view_badge(painter, self._readout, (self.width() - width) / 2, THEME.space_lg, width, dot=False)
        painter.end()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if self._mini_mode:
            if event.button() == Qt.MouseButton.LeftButton:
                frame = self._any_frame_at(event.position())
                if frame is not None:
                    self.frame_clicked.emit(frame)
                    event.accept()
                    return
            super().mousePressEvent(event)
            return
        handle = self._handle_at(event.position())
        if event.button() == Qt.MouseButton.LeftButton and handle is not None:
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            # Scale and center hold for the drag; a layout change would otherwise feed back into the size.
            self._held_scale = self.px_per_mm()
            self._held_center = self._center()
            self._drag = handle
            event.accept()
            return
        frame = self._frame_at(event.position())
        if frame is not None and self._mark_tool is not None:
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            if event.button() == Qt.MouseButton.RightButton:
                self.frame_cleared.emit(frame)
                event.accept()
                return
            if event.button() == Qt.MouseButton.LeftButton:
                if self._mark_tool == "move":
                    target = self._hit_target(frame, event.position())
                    if target is not None:
                        self._move_drag = (frame, target, event.position(), event.position())
                        self.update()
                elif self._mark_tool == "erase_mark":
                    target = self._hit_target(frame, event.position())
                    if target is not None:
                        self.frame_mark_deleted.emit(frame, target)
                        self._hover_target = None
                        self.update()
                elif self._mark_tool == "crop":
                    self._crop_drag = (frame, event.position(), event.position())
                    self.update()
                elif self._mark_tool == "freehand":
                    self._stroke_drag = (frame, [event.position()])
                    self.update()
                else:
                    self.frame_marked.emit(frame)
                event.accept()
                return
        if event.button() == Qt.MouseButton.LeftButton and frame is not None:
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            self.frame_clicked.emit(frame)
            event.accept()
            return
        sr = self.sheet_rect()
        if (
            event.button() == Qt.MouseButton.LeftButton
            and sr.contains(event.position())
            and (self._paper_mode or (frame is None and self._paper_tool in ("move", "erase_mark")))
        ):
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            nx = (event.position().x() - sr.left()) / max(1.0, sr.width())
            ny = (event.position().y() - sr.top()) / max(1.0, sr.height())
            if self._paper_tool == "move":
                pm_idx = hit_test_paper_marks(self._paper_marks_list, self._paper_page, nx, ny)
                if pm_idx is not None:
                    self._paper_move_drag = (pm_idx, event.position(), event.position())
                    self.update()
                    event.accept()
                    return
            elif self._paper_tool == "erase_mark":
                pm_idx = hit_test_paper_marks(self._paper_marks_list, self._paper_page, nx, ny)
                if pm_idx is not None:
                    self.paper_mark_deleted.emit(pm_idx)
                    self._hover_paper_idx = None
                    self.update()
                    event.accept()
                    return
            if self._paper_mode and self._any_frame_at(event.position()) is None:
                if self._paper_tool == "freehand":
                    self._paper_stroke_drag = [event.position()]
                    self.update()
                elif self._paper_tool is not None and self._paper_tool not in ("move", "erase_mark", "erase"):
                    self.paper_marked.emit(nx, ny)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        if self._paper_move_drag is not None:
            pm_idx, p0, _ = self._paper_move_drag
            self._paper_move_drag = (pm_idx, p0, pos)
            self.update()
            return
        if self._paper_stroke_drag is not None:
            if not self._paper_stroke_drag or (pos - self._paper_stroke_drag[-1]).manhattanLength() >= 2.0:
                self._paper_stroke_drag.append(pos)
                self.update()
            return
        if self._move_drag is not None:
            f_idx, tgt, p0, _ = self._move_drag
            self._move_drag = (f_idx, tgt, p0, pos)
            self.update()
            return
        if self._crop_drag is not None:
            frame_idx, p0, _ = self._crop_drag
            self._crop_drag = (frame_idx, p0, pos)
            self.update()
            return
        if self._stroke_drag is not None:
            _, pts = self._stroke_drag
            if not pts or (pos - pts[-1]).manhattanLength() >= 2.0:
                pts.append(pos)
                self.update()
            return
        if self._drag is None:
            handle = self._handle_at(pos)
            frame = None if handle is not None else self._frame_at(pos)
            new_target: Optional[tuple[int, str]] = None
            new_paper_idx: Optional[int] = None
            if frame is not None and self._mark_tool in ("move", "erase_mark"):
                hit = self._hit_target(frame, pos)
                if hit is not None:
                    new_target = (frame, hit)
            elif frame is None and self._paper_tool in ("move", "erase_mark") and self.sheet_rect().contains(pos):
                sr = self.sheet_rect()
                new_paper_idx = hit_test_paper_marks(
                    self._paper_marks_list,
                    self._paper_page,
                    (pos.x() - sr.left()) / max(1.0, sr.width()),
                    (pos.y() - sr.top()) / max(1.0, sr.height()),
                )
            if frame != self._hover or new_target != self._hover_target or new_paper_idx != self._hover_paper_idx:
                self._hover = frame
                self._hover_target = new_target
                self._hover_paper_idx = new_paper_idx
                self.update()
            if handle is not None:
                self.setCursor(resize_cursor(handle))
            elif new_target is not None:
                self.setCursor(Qt.CursorShape.OpenHandCursor if self._mark_tool == "move" else Qt.CursorShape.PointingHandCursor)
            elif new_paper_idx is not None:
                self.setCursor(Qt.CursorShape.OpenHandCursor if self._paper_tool == "move" else Qt.CursorShape.PointingHandCursor)
            elif self._paper_mode and self._any_frame_at(pos) is None and self.sheet_rect().contains(pos):
                self.setCursor(Qt.CursorShape.CrossCursor if self._paper_tool == "freehand" else Qt.CursorShape.PointingHandCursor)
            elif frame is not None:
                if self._mark_tool in ("crop", "freehand"):
                    self.setCursor(Qt.CursorShape.CrossCursor)
                else:
                    self.setCursor(Qt.CursorShape.PointingHandCursor)
            else:
                self.unsetCursor()
            return
        s = self.px_per_mm()
        width, height = self._paper
        center = self._center()
        cx, cy = center.x(), center.y()
        if self._drag in ("left", "right", "tl", "tr", "bl", "br"):
            width = 2 * abs(pos.x() - cx) / s
        if self._drag in ("top", "bottom", "tl", "tr", "bl", "br"):
            height = 2 * abs(pos.y() - cy) / s
        self.paper_dragged.emit(width, height)

    def leaveEvent(self, event) -> None:  # noqa: N802
        if self._hover is not None:
            self._hover = None
            self.update()
        super().leaveEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            if self._mini_mode:
                self.mini_double_clicked.emit()
                event.accept()
                return
            frame = self._any_frame_at(event.position())
            if frame is not None:
                self.frame_double_clicked.emit(frame)
                event.accept()
                return
        super().mouseDoubleClickEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._paper_move_drag is not None and event.button() == Qt.MouseButton.LeftButton:
            pm_idx, p0, p1 = self._paper_move_drag
            self._paper_move_drag = None
            sr = self.sheet_rect()
            if sr.width() > 0 and sr.height() > 0:
                dx = (p1.x() - p0.x()) / sr.width()
                dy = (p1.y() - p0.y()) / sr.height()
                if abs(dx) >= 0.004 or abs(dy) >= 0.004:
                    self.paper_mark_moved.emit(pm_idx, dx, dy)
            self.update()
            return
        if self._paper_stroke_drag is not None and event.button() == Qt.MouseButton.LeftButton:
            pts = self._paper_stroke_drag
            self._paper_stroke_drag = None
            sr = self.sheet_rect()
            if sr.width() > 0 and sr.height() > 0 and len(pts) >= 2:
                norm_pts = tuple(
                    (
                        round(max(0.0, min(1.0, (pt.x() - sr.left()) / sr.width())), 4),
                        round(max(0.0, min(1.0, (pt.y() - sr.top()) / sr.height())), 4),
                    )
                    for pt in pts
                )
                self.paper_stroke_drawn.emit(norm_pts)
            self.update()
            return
        if self._move_drag is not None and event.button() == Qt.MouseButton.LeftButton:
            f_idx, tgt, p0, p1 = self._move_drag
            self._move_drag = None
            win = self._frame_window(f_idx)
            if win is not None and win.width() > 0 and win.height() > 0:
                dx = (p1.x() - p0.x()) / win.width()
                dy = (p1.y() - p0.y()) / win.height()
                if abs(dx) >= 0.005 or abs(dy) >= 0.005:
                    self.frame_mark_moved.emit(f_idx, tgt, dx, dy)
            self.update()
            return
        if self._crop_drag is not None and event.button() == Qt.MouseButton.LeftButton:
            frame_idx, p0, p1 = self._crop_drag
            self._crop_drag = None
            win = self._frame_window(frame_idx)
            if win is not None and win.width() > 0 and win.height() > 0:
                if (p1 - p0).manhattanLength() < 6.0:
                    self.frame_marked.emit(frame_idx)
                else:
                    nx0 = max(0.0, min(1.0, (min(p0.x(), p1.x()) - win.left()) / win.width()))
                    ny0 = max(0.0, min(1.0, (min(p0.y(), p1.y()) - win.top()) / win.height()))
                    nx1 = max(0.0, min(1.0, (max(p0.x(), p1.x()) - win.left()) / win.width()))
                    ny1 = max(0.0, min(1.0, (max(p0.y(), p1.y()) - win.top()) / win.height()))
                    if nx1 - nx0 >= 0.04 and ny1 - ny0 >= 0.04:
                        self.frame_crop_drawn.emit(frame_idx, (round(nx0, 4), round(ny0, 4), round(nx1, 4), round(ny1, 4)))
            self.update()
            return
        if self._stroke_drag is not None and event.button() == Qt.MouseButton.LeftButton:
            frame_idx, pts = self._stroke_drag
            self._stroke_drag = None
            win = self._frame_window(frame_idx)
            if win is not None and win.width() > 0 and win.height() > 0 and len(pts) >= 2:
                norm_pts = tuple(
                    (
                        round(max(-0.15, min(1.15, (pt.x() - win.left()) / win.width())), 4),
                        round(max(-0.15, min(1.15, (pt.y() - win.top()) / win.height())), 4),
                    )
                    for pt in pts
                )
                self.frame_stroke_drawn.emit(frame_idx, norm_pts)
            self.update()
            return
        if self._drag is None:
            super().mouseReleaseEvent(event)
            return
        self._drag = None
        self._held_scale = None
        self._held_center = None
        self.paper_released.emit()
        self.update()


class FrameCanvas(QWidget):
    """Zoomed-in single-frame canvas using only the SD preview tile."""

    frame_clicked = pyqtSignal(int)
    frame_marked = pyqtSignal(int)
    frame_mark_deleted = pyqtSignal(int, str)
    frame_mark_moved = pyqtSignal(int, str, float, float)
    frame_crop_drawn = pyqtSignal(int, tuple)
    frame_stroke_drawn = pyqtSignal(int, tuple)
    frame_cleared = pyqtSignal(int)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setMinimumSize(320, 320)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._frame_index: Optional[int] = None
        self._image: Optional[QImage] = None
        self._aspect = 1.5
        self._inner_norm: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
        self._left_out = False
        self._picking = False
        self._mark_tool: Optional[str] = None
        self._mark_color = "red"
        self._annotation: Optional[FrameAnnotation] = None
        self._crop_drag: Optional[tuple[QPointF, QPointF]] = None
        self._stroke_drag: Optional[list[QPointF]] = None
        self._move_drag: Optional[tuple[str, QPointF, QPointF]] = None
        self._hover_target: Optional[str] = None

    def set_frame(
        self,
        index: int,
        tile: Optional[np.ndarray],
        turn: int,
        annotation: Optional[FrameAnnotation],
        left_out: bool,
        picking: bool,
        mark_tool: Optional[str],
        mark_color: str,
        *,
        rendered_slice: Optional[tuple[np.ndarray, tuple[float, float, float, float]]] = None,
    ) -> None:
        self._frame_index = index
        self._left_out = left_out
        self._picking = picking
        self._mark_tool = mark_tool
        self._mark_color = mark_color
        self._annotation = annotation
        self._crop_drag = None
        self._stroke_drag = None
        self._move_drag = None
        self._hover_target = None
        if rendered_slice is not None:
            arr, inner_norm = rendered_slice
            arr = np.ascontiguousarray(arr[..., :3], dtype=np.uint8)
            h, w = arr.shape[:2]
            self._inner_norm = inner_norm
            self._aspect = w / h if h > 0 else 1.5
            self._image = QImage(arr.data, w, h, arr.strides[0], QImage.Format.Format_RGB888).copy()
        elif tile is None:
            self._inner_norm = (0.0, 0.0, 1.0, 1.0)
            self._image = None
        else:
            self._inner_norm = (0.0, 0.0, 1.0, 1.0)
            arr = np.ascontiguousarray(tile[..., :3], dtype=np.uint8)
            if turn % 4:
                arr = np.ascontiguousarray(np.rot90(arr, turn))
            if annotation is not None and not annotation.is_empty():
                arr = arr.copy()
                h, w = arr.shape[:2]
                paint_frame_annotation(arr, (0.0, 0.0, float(w), float(h)), annotation, slot=index, s=max(2.0, min(w, h) / 24.0))
            h, w = arr.shape[:2]
            self._aspect = w / h if h > 0 else 1.5
            self._image = QImage(arr.data, w, h, arr.strides[0], QImage.Format.Format_RGB888).copy()
        self.update()

    def _frame_rect(self) -> QRectF:
        pad = 12.0
        avail_w = max(1.0, self.width() - 2 * pad)
        avail_h = max(1.0, self.height() - 2 * pad)
        if self._image is not None and self._image.height() > 0:
            aspect = self._image.width() / self._image.height()
        else:
            aspect = self._aspect
        if avail_w / avail_h > aspect:
            h = avail_h
            w = h * aspect
        else:
            w = avail_w
            h = w / aspect
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def _inner_rect(self) -> QRectF:
        r = self._frame_rect()
        nx0, ny0, nx1, ny1 = self._inner_norm
        return QRectF(r.left() + nx0 * r.width(), r.top() + ny0 * r.height(), (nx1 - nx0) * r.width(), (ny1 - ny0) * r.height())

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(THEME.canvas_bg_dark_grey))
        rect = self._frame_rect()
        inner = self._inner_rect()
        if self._image is not None:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawImage(rect, self._image)
        else:
            painter.fillRect(rect, QColor(THEME.mark_shadow))
            painter.setPen(QColor(THEME.text_hint))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, tr("Loading preview…"))
        if self._left_out:
            painter.fillRect(inner, with_alpha(THEME.mark_shadow, 170))
            draw_mark_badge(painter, inner, check=False)
        if self._mark_tool is not None:
            r_c, g_c, b_c = grease_rgb(self._mark_color)
            pencil = QColor(r_c, g_c, b_c)
            if self._mark_tool in ("move", "erase_mark"):
                if self._move_drag is not None:
                    tgt, p0, p1 = self._move_drag
                    _draw_target_highlight(
                        painter,
                        inner,
                        self._annotation,
                        tgt,
                        erase=False,
                        offset_px=(p1.x() - p0.x(), p1.y() - p0.y()),
                    )
                elif self._hover_target is not None:
                    _draw_target_highlight(
                        painter,
                        inner,
                        self._annotation,
                        self._hover_target,
                        erase=self._mark_tool == "erase_mark",
                    )
            if self._crop_drag is not None:
                p0, p1 = self._crop_drag
                x0 = max(inner.left(), min(inner.right(), min(p0.x(), p1.x())))
                y0 = max(inner.top(), min(inner.bottom(), min(p0.y(), p1.y())))
                x1 = max(inner.left(), min(inner.right(), max(p0.x(), p1.x())))
                y1 = max(inner.top(), min(inner.bottom(), max(p0.y(), p1.y())))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(pencil, 2, Qt.PenStyle.DashLine))
                painter.drawRect(QRectF(x0, y0, x1 - x0, y1 - y0))
            if self._stroke_drag is not None and len(self._stroke_drag) >= 2:
                path = QPainterPath(self._stroke_drag[0])
                for pt in self._stroke_drag[1:]:
                    path.lineTo(pt)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(pencil, 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
                painter.drawPath(path)
        painter.end()

    def _hit_target(self, pos: QPointF) -> Optional[str]:
        inner = self._inner_rect()
        if inner.width() <= 0 or inner.height() <= 0:
            return None
        return hit_test_annotation(
            self._annotation,
            (pos.x() - inner.left()) / inner.width(),
            (pos.y() - inner.top()) / inner.height(),
        )

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if self._frame_index is None or not self._inner_rect().contains(event.position()):
            super().mousePressEvent(event)
            return
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        if event.button() == Qt.MouseButton.RightButton and self._mark_tool is not None:
            self.frame_cleared.emit(self._frame_index)
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            if self._picking:
                self.frame_clicked.emit(self._frame_index)
                event.accept()
                return
            if self._mark_tool == "move":
                target = self._hit_target(event.position())
                if target is not None:
                    self._move_drag = (target, event.position(), event.position())
                    self.update()
                event.accept()
                return
            if self._mark_tool == "erase_mark":
                target = self._hit_target(event.position())
                if target is not None:
                    self.frame_mark_deleted.emit(self._frame_index, target)
                    self._hover_target = None
                    self.update()
                event.accept()
                return
            if self._mark_tool == "crop":
                self._crop_drag = (event.position(), event.position())
                self.update()
                event.accept()
                return
            if self._mark_tool == "freehand":
                self._stroke_drag = [event.position()]
                self.update()
                event.accept()
                return
            if self._mark_tool is not None:
                self.frame_marked.emit(self._frame_index)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        if self._move_drag is not None:
            tgt, p0, _ = self._move_drag
            self._move_drag = (tgt, p0, pos)
            self.update()
            return
        if self._crop_drag is not None:
            self._crop_drag = (self._crop_drag[0], pos)
            self.update()
            return
        if self._stroke_drag is not None:
            if not self._stroke_drag or (pos - self._stroke_drag[-1]).manhattanLength() >= 2.0:
                self._stroke_drag.append(pos)
                self.update()
            return
        if self._inner_rect().contains(pos) and self._mark_tool in ("move", "erase_mark"):
            new_target = self._hit_target(pos)
            if new_target != self._hover_target:
                self._hover_target = new_target
                self.update()
            if new_target is not None:
                self.setCursor(Qt.CursorShape.OpenHandCursor if self._mark_tool == "move" else Qt.CursorShape.PointingHandCursor)
            else:
                self.unsetCursor()
            return
        if self._hover_target is not None:
            self._hover_target = None
            self.update()
        if self._inner_rect().contains(pos) and (self._picking or self._mark_tool is not None):
            self.setCursor(Qt.CursorShape.CrossCursor if self._mark_tool in ("crop", "freehand") else Qt.CursorShape.PointingHandCursor)
        else:
            self.unsetCursor()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._frame_index is None:
            super().mouseReleaseEvent(event)
            return
        rect = self._inner_rect()
        if self._move_drag is not None and event.button() == Qt.MouseButton.LeftButton:
            tgt, p0, p1 = self._move_drag
            self._move_drag = None
            if rect.width() > 0 and rect.height() > 0:
                dx = (p1.x() - p0.x()) / rect.width()
                dy = (p1.y() - p0.y()) / rect.height()
                if abs(dx) >= 0.005 or abs(dy) >= 0.005:
                    self.frame_mark_moved.emit(self._frame_index, tgt, dx, dy)
            self.update()
            return
        if self._crop_drag is not None and event.button() == Qt.MouseButton.LeftButton:
            p0, p1 = self._crop_drag
            self._crop_drag = None
            if rect.width() > 0 and rect.height() > 0:
                if (p1 - p0).manhattanLength() < 6.0:
                    self.frame_marked.emit(self._frame_index)
                else:
                    nx0 = max(0.0, min(1.0, (min(p0.x(), p1.x()) - rect.left()) / rect.width()))
                    ny0 = max(0.0, min(1.0, (min(p0.y(), p1.y()) - rect.top()) / rect.height()))
                    nx1 = max(0.0, min(1.0, (max(p0.x(), p1.x()) - rect.left()) / rect.width()))
                    ny1 = max(0.0, min(1.0, (max(p0.y(), p1.y()) - rect.top()) / rect.height()))
                    if nx1 - nx0 >= 0.04 and ny1 - ny0 >= 0.04:
                        self.frame_crop_drawn.emit(self._frame_index, (round(nx0, 4), round(ny0, 4), round(nx1, 4), round(ny1, 4)))
            self.update()
            return
        if self._stroke_drag is not None and event.button() == Qt.MouseButton.LeftButton:
            pts = self._stroke_drag
            self._stroke_drag = None
            if rect.width() > 0 and rect.height() > 0 and len(pts) >= 2:
                norm_pts = tuple(
                    (
                        round(max(-0.15, min(1.15, (pt.x() - rect.left()) / rect.width())), 4),
                        round(max(-0.15, min(1.15, (pt.y() - rect.top()) / rect.height())), 4),
                    )
                    for pt in pts
                )
                self.frame_stroke_drawn.emit(self._frame_index, norm_pts)
            self.update()
            return
        super().mouseReleaseEvent(event)


class ContactSheetDialog(QDialog):
    """The frames arrive sorted and resolved."""

    def __init__(
        self,
        frames: Sequence[SheetFrame],
        film_format: SheetFormat,
        frame_size: str,
        settings: ContactSheetSettings,
        look_for: Callable[[SheetFormat], SheetLook],
        label_text: str,
        out_dir: str,
        tiles: Optional[PreviewTiles] = None,
        lane_busy: Optional[Callable[[], str]] = None,
        proof: Optional[StraightProof] = None,
        scene_proof: Optional[StraightProof] = None,
        parent: Optional[QWidget] = None,
        *,
        repo: Optional[IRepository] = None,
        default_dir: str = "",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("Contact Sheet"))
        self.setModal(True)
        self.resize(1080, 760)

        self._frames = tuple(frames)
        self._format = film_format
        self._frame_size = frame_size if frame_size in FRAME_SIZES_120 else _FRAME_SIZES[1]
        self._look_for = look_for
        self._label_text = label_text
        self._out_dir = out_dir
        self._default_dir = default_dir
        self._source = tiles
        self._lane_busy = lane_busy
        self._repo = repo
        self._paper = (settings.paper_width, settings.paper_height)
        self._dpi = settings.dpi
        # Every print variant keeps the frames' order, so one index serves all tile sets.
        self._proof = proof if proof is not None else StraightProof(reason="")
        self._scene_proof = scene_proof if scene_proof is not None else StraightProof(reason="")
        self._variant_frames: list[Optional[tuple[SheetFrame, ...]]] = [
            self._frames,
            self._proof.frames if self._proof.available else None,
            self._scene_proof.frames if self._scene_proof.available else None,
        ]
        self._variant = _EDITED_TILES
        self._tile_sets: list[list[Optional[np.ndarray]]] = [[None] * len(self._frames) for _ in self._variant_frames]
        self._shape_sets: list[list[Optional[tuple[int, int]]]] = [[None] * len(self._frames) for _ in self._variant_frames]
        self._rotation_sets: list[list[Optional[int]]] = [[None] * len(self._frames) for _ in self._variant_frames]  # as drawn
        self._tiles_done = [0] * len(self._variant_frames)
        self._generations: dict[int, int] = {}
        self._tiles = self._tile_sets[_EDITED_TILES]
        self._tile_shapes = self._shape_sets[_EDITED_TILES]
        self._turns = [0] * len(self._frames)
        self._has_scenes = any(scene_of(frame) for frame in self._frames)
        order = SHEET_ORDERS.index(settings.order)
        self._order = _BY_NAME if order == _BY_SCENE and not self._has_scenes else order
        self._by_scene = self._order == _BY_SCENE
        self._display = self._order_indices(self._order)
        self._page = 0
        self._plan: Optional[SheetPlan] = None
        self._look = look_for(film_format)
        self._left_out: set[int] = {i for i, frame in enumerate(self._frames) if frame.asset.get("excluded")}
        self._annotations: dict[int, FrameAnnotation] = {}
        self._paper_marks: list[PaperMark] = []
        self._paper_tool: Optional[str] = None
        self._batch_selected: set[int] = set()
        self._mark_tool: Optional[str] = None
        self._mark_color = "red"
        self._zoom_index: Optional[int] = None

        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.timeout.connect(self._render)

        root = QHBoxLayout(self)
        root.setContentsMargins(THEME.space_2xl, THEME.space_2xl, THEME.space_2xl, THEME.space_2xl)
        root.setSpacing(THEME.space_2xl)

        self._view_stack = QStackedWidget()

        sheet_page = QWidget()
        left = QVBoxLayout(sheet_page)
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(THEME.space_md)
        self.canvas = SheetCanvas()
        self.canvas.paper_dragged.connect(self._on_paper_dragged)
        self.canvas.paper_released.connect(self._on_paper_released)
        self.canvas.frame_clicked.connect(self._on_frame_clicked)
        self.canvas.frame_double_clicked.connect(self.enter_zoom)
        self.canvas.frame_marked.connect(self._on_frame_marked)
        self.canvas.frame_mark_deleted.connect(self._on_frame_mark_deleted)
        self.canvas.frame_mark_moved.connect(self._on_frame_mark_moved)
        self.canvas.frame_crop_drawn.connect(self._on_frame_crop_drawn)
        self.canvas.frame_stroke_drawn.connect(self._on_frame_stroke_drawn)
        self.canvas.frame_cleared.connect(self._on_frame_cleared)
        self.canvas.paper_marked.connect(self._on_paper_marked)
        self.canvas.paper_stroke_drawn.connect(self._on_paper_stroke_drawn)
        self.canvas.paper_mark_deleted.connect(self._on_paper_mark_deleted)
        self.canvas.paper_mark_moved.connect(self._on_paper_mark_moved)
        left.addWidget(self.canvas, 1)
        nav = QHBoxLayout()
        nav.addStretch()
        self.prev_btn = icon_button("ph.caret-left", tr("Previous sheet"))
        self.prev_btn.clicked.connect(lambda: self._set_page(self._page - 1))
        self.page_label = hint_label()
        self.next_btn = icon_button("ph.caret-right", tr("Next sheet"))
        self.next_btn.clicked.connect(lambda: self._set_page(self._page + 1))
        for widget in (self.prev_btn, self.page_label, self.next_btn):
            # Keeps its height when hidden, so a drag into a second sheet does not resize the preview.
            policy = widget.sizePolicy()
            policy.setRetainSizeWhenHidden(True)
            widget.setSizePolicy(policy)
            nav.addWidget(widget)
        nav.addStretch()
        left.addLayout(nav)
        self._view_stack.addWidget(sheet_page)

        zoom_page = QWidget()
        zoom_layout = QHBoxLayout(zoom_page)
        zoom_layout.setContentsMargins(0, 0, 0, 0)
        zoom_layout.setSpacing(THEME.space_lg)

        mini_col = QVBoxLayout()
        mini_col.setContentsMargins(0, 0, 0, 0)
        mini_col.setSpacing(THEME.space_md)
        self._mini_canvas = SheetCanvas()
        self._mini_canvas.set_focus_frame(None, mini=True)
        self._mini_canvas.frame_clicked.connect(self.enter_zoom)
        self._mini_canvas.mini_double_clicked.connect(self.exit_zoom)
        mini_col.addWidget(self._mini_canvas, 1)
        mini_hint = hint_label(tr("Click frame · Double-click to return"))
        mini_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        mini_hint.setFixedHeight(self.prev_btn.sizeHint().height())
        mini_col.addWidget(mini_hint)
        zoom_layout.addLayout(mini_col, 2)

        frame_col = QVBoxLayout()
        frame_col.setContentsMargins(0, 0, 0, 0)
        frame_col.setSpacing(THEME.space_md)
        self.frame_canvas = FrameCanvas()
        self.frame_canvas.frame_clicked.connect(self._on_frame_clicked)
        self.frame_canvas.frame_marked.connect(self._on_frame_marked)
        self.frame_canvas.frame_mark_deleted.connect(self._on_frame_mark_deleted)
        self.frame_canvas.frame_mark_moved.connect(self._on_frame_mark_moved)
        self.frame_canvas.frame_crop_drawn.connect(self._on_frame_crop_drawn)
        self.frame_canvas.frame_stroke_drawn.connect(self._on_frame_stroke_drawn)
        self.frame_canvas.frame_cleared.connect(self._on_frame_cleared)
        frame_col.addWidget(self.frame_canvas, 1)

        frame_nav = QHBoxLayout()
        frame_nav.addStretch()
        self.frame_prev_btn = icon_button("ph.caret-left", tr("Previous frame (Left arrow)"))
        self.frame_prev_btn.clicked.connect(lambda: self._step_zoom(-1))
        self.frame_pos_label = hint_label()
        self.frame_next_btn = icon_button("ph.caret-right", tr("Next frame (Right arrow)"))
        self.frame_next_btn.clicked.connect(lambda: self._step_zoom(1))
        frame_nav.addWidget(self.frame_prev_btn)
        frame_nav.addWidget(self.frame_pos_label)
        frame_nav.addWidget(self.frame_next_btn)
        frame_nav.addStretch()
        frame_col.addLayout(frame_nav)
        zoom_layout.addLayout(frame_col, 3)

        self._view_stack.addWidget(zoom_page)
        root.addWidget(self._view_stack, 1)

        root.addWidget(self._build_controls(settings))

        self._set_paper(*self._paper, snap=False)
        pin_dialog_default(self.export_btn, scope=self)
        align_slider_columns(self)

        if self._source is not None and self._frames:
            self._source.tile_ready.connect(self._on_tile_ready)
        self._apply_variant()
        remember_dialog_geometry(self, repo, "contact_sheet")

    def _build_controls(self, settings: ContactSheetSettings) -> QWidget:
        panel = QWidget()
        self._controls_panel = panel
        panel.setFixedWidth(340)
        col = QVBoxLayout(panel)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(THEME.space_lg)

        self._sheet_top_controls = QWidget()
        top_col = QVBoxLayout(self._sheet_top_controls)
        top_col.setContentsMargins(0, 0, 0, 0)
        top_col.setSpacing(THEME.space_lg)

        self.format_btn = StepCombo.of(
            [fmt.value for fmt in _FORMATS],
            tr("Film format, read from the frames' Format metadata and the roll's Half Frame mode"),
        )
        self.format_btn.setCurrentIndex(_FORMATS.index(self._format))
        self.format_btn.currentIndexChanged.connect(self._on_format_changed)
        top_col.addLayout(field_row(tr("Film format"), self.format_btn))

        self.frame_size_btn = StepCombo.of(list(_FRAME_SIZES), tr("The 120 camera's frame size"))
        self.frame_size_btn.setCurrentIndex(_FRAME_SIZES.index(self._frame_size))
        self.frame_size_btn.currentIndexChanged.connect(self._on_frame_size_changed)
        self.frame_size_rail = SliderGroup(field_row(tr("Frame size"), self.frame_size_btn))
        top_col.addWidget(self.frame_size_rail)

        self.paper_btn = StepCombo.of(
            [paper.label for paper in ILFORD_PAPERS] + [tr("Custom")],
            tr("Ilford sheet size, or Custom for a size dragged or typed"),
        )
        # Custom names a dragged or typed size; it is shown, never picked or stepped to.
        self.paper_btn.set_item_enabled(_CUSTOM_PAPER, False)
        self.paper_btn.currentIndexChanged.connect(self._on_paper_choice)
        self.turn_btn = icon_button("ph.arrows-clockwise", tr("Turn the paper (swap width and height)"))
        self.turn_btn.clicked.connect(lambda: self._set_paper(self._paper[1], self._paper[0], snap=False))
        top_col.addLayout(field_row(tr("Paper"), self.paper_btn, self.turn_btn))

        self.width_slider = CompactSlider(tr("Width"), PAPER_MIN, PAPER_MAX, DEFAULT_PAPER.width, step=0.1, precision=10, unit=" mm")
        self.width_slider.setToolTip(tr("Paper width; drag the sheet's left or right edge to change it"))
        self.height_slider = CompactSlider(tr("Height"), PAPER_MIN, PAPER_MAX, DEFAULT_PAPER.height, step=0.1, precision=10, unit=" mm")
        self.height_slider.setToolTip(tr("Paper height; drag the sheet's top or bottom edge to change it"))
        for slider in (self.width_slider, self.height_slider):
            slider.valueChanged.connect(self._on_size_slider)
            # Return commits the size box instead of pressing Export.
            slider.spin.installEventFilter(self)
        top_col.addWidget(SliderGroup(self.width_slider, self.height_slider))

        self.dpi_btn = StepCombo.of(
            [str(dpi) for dpi in DPI_CHOICES],
            tr("Resolution of the exported sheet; the file prints at its true size at this DPI"),
        )
        self.dpi_btn.setCurrentIndex(DPI_CHOICES.index(self._dpi) if self._dpi in DPI_CHOICES else 1)
        self.dpi_btn.currentIndexChanged.connect(self._on_dpi_changed)
        top_col.addLayout(field_row(tr("DPI"), self.dpi_btn))

        self.order_btn = StepCombo.of(
            [tr(order) for order in _ORDERS],
            tr("Lay the frames out by file name, by the order they were taken, by roll and frame number, or by scene."),
        )
        self.order_btn.set_item_enabled(_BY_SCENE, self._has_scenes)
        if not self._has_scenes:
            self.order_btn.set_item_tooltip(_BY_SCENE, tr("No frame of this roll is in a scene"))
        self.order_btn.setCurrentIndex(self._order)
        self.order_btn.currentIndexChanged.connect(self._on_order_changed)
        top_col.addLayout(field_row(tr("Order"), self.order_btn))

        self.print_btn = StepCombo.of(
            list(_PRINTS),
            tr("Print each frame with its own edit, or print the whole roll at one exposure and grade as a straight proof."),
        )
        self.print_btn.currentIndexChanged.connect(lambda _index: self._apply_variant())
        top_col.addLayout(field_row(tr("Print"), self.print_btn))
        self.proof_label = hint_label()
        self.proof_label.setWordWrap(True)
        top_col.addWidget(self.proof_label)

        col.addWidget(self._sheet_top_controls)

        self._zoom_header = QWidget()
        zoom_hdr = QVBoxLayout(self._zoom_header)
        zoom_hdr.setContentsMargins(0, 0, 0, 0)
        zoom_hdr.setSpacing(THEME.space_sm)
        zoom_hdr_row = QHBoxLayout()
        zoom_hdr_row.setContentsMargins(0, 0, 0, 0)
        self._zoom_title = hint_label()
        self._zoom_back_btn = QPushButton(tr("Back to Sheet"))
        self._zoom_back_btn.setToolTip(wrap_tooltip(tr("Return to the full contact sheet (Esc)")))
        self._zoom_back_btn.clicked.connect(self.exit_zoom)
        zoom_hdr_row.addWidget(self._zoom_title, 1)
        zoom_hdr_row.addWidget(self._zoom_back_btn)
        zoom_hdr.addLayout(zoom_hdr_row)
        self._zoom_edges_btn = labeled_toggle(
            "np.film-strip",
            tr("Film Edges"),
            True,
            tr("Show this frame with the exact film strip perforations and edge print from the contact sheet"),
        )
        self._zoom_edges_btn.toggled.connect(lambda _checked: self._update_zoom_view())
        zoom_hdr.addWidget(self._zoom_edges_btn)
        self._zoom_header.setVisible(False)
        col.addWidget(self._zoom_header)

        self.batch_btn = tool_toggle(
            "ph.selection-plus",
            tr("Batch select: Pick / Mark several frames at once"),
            tr("Select multiple frames on the sheet, then reject them or apply a marking to all of them at once."),
        )
        self.batch_btn.toggled.connect(self._on_batch_toggled)
        col.addWidget(self.batch_btn)

        self._batch_bar = QWidget()
        batch_row = QHBoxLayout(self._batch_bar)
        batch_row.setContentsMargins(0, 0, 0, 0)
        batch_row.setSpacing(THEME.space_sm)
        self._batch_apply_btn = QPushButton(tr("Apply to Selected (0)"))
        self._batch_apply_btn.clicked.connect(self._apply_batch)
        self._batch_clear_btn = QPushButton(tr("Clear"))
        self._batch_clear_btn.clicked.connect(self._clear_batch)
        batch_row.addWidget(self._batch_apply_btn, 1)
        batch_row.addWidget(self._batch_clear_btn)
        self._batch_bar.setVisible(False)
        col.addWidget(self._batch_bar)

        self.pick_btn = tool_toggle(
            "ph.x-circle",
            tr("Pick Frames"),
            tr("Show every frame, and click one to leave it out or put it back."),
        )
        self.pick_btn.toggled.connect(self._on_pick_toggled)
        # Kept off-layout: Batch select supersedes Pick Frames in the UI while preserving internal pick state.
        self.pick_btn.setVisible(False)

        self.mark_tool_btn = StepCombo.of(
            [tr(label) for _kind, label in _MARK_TOOLS],
            tr(
                "Classic darkroom style grease-pencil markings: click a frame to mark, drag for Crop Box or Freehand, right-click to clear."
            ),
        )
        self.mark_tool_btn.currentIndexChanged.connect(self._on_mark_tool_changed)
        col.addLayout(field_row(tr("Frame Marks"), self.mark_tool_btn))

        self.mark_edit_btn = StepCombo.of(
            [tr(label) for _kind, label in _MARK_EDIT_TOOLS],
            tr("Move or remove markings on a frame"),
        )
        self.mark_edit_btn.currentIndexChanged.connect(self._on_mark_edit_changed)
        self.clear_marks_btn = icon_button("ph.eraser", tr("Clear all grease-pencil markings from this contact sheet"))
        self.clear_marks_btn.clicked.connect(self._on_clear_all_marks)
        col.addLayout(field_row(tr("Mark tools/options"), self.mark_edit_btn, self.clear_marks_btn))

        self._color_btns: dict[str, QPushButton] = {}
        color_widget = QWidget()
        color_row = QHBoxLayout(color_widget)
        color_row.setContentsMargins(0, 0, 0, 0)
        color_row.setSpacing(THEME.space_sm)
        for color_key, color_label in _PENCIL_COLORS:
            btn = QPushButton()
            btn.setCheckable(True)
            btn.setFixedSize(22, 22)
            btn.setToolTip(wrap_tooltip(tr("Grease pencil color: {color}", color=tr(color_label))))
            btn.clicked.connect(lambda _checked, c=color_key: self._set_mark_color(c))
            self._color_btns[color_key] = btn
            color_row.addWidget(btn)
        color_row.addStretch()
        col.addLayout(field_row(tr("Pencil"), color_widget))
        self._refresh_color_buttons()

        paper_row = QHBoxLayout()
        paper_row.setContentsMargins(0, 0, 0, 0)
        paper_row.setSpacing(THEME.space_sm)

        self.paper_notes_btn = tool_toggle(
            "ph.note-pencil",
            tr("Paper Notes/Marks"),
            tr("Add grease-pencil notes or markings on the blank paper space outside the picture area."),
        )
        self.paper_notes_btn.toggled.connect(self._on_paper_notes_toggled)
        paper_row.addWidget(self.paper_notes_btn, 1, Qt.AlignmentFlag.AlignTop)

        self._paper_controls_widget = QWidget()
        paper_col = QVBoxLayout(self._paper_controls_widget)
        paper_col.setContentsMargins(0, 0, 0, 0)
        paper_col.setSpacing(THEME.space_sm)

        self.paper_mark_tool_btn = StepCombo.of(
            [tr(label) for _kind, label in _MARK_TOOLS],
            tr("Choose a marking or note to place on the blank paper area."),
        )
        self.paper_mark_tool_btn.currentIndexChanged.connect(self._on_paper_mark_tool_changed)
        paper_col.addLayout(field_row(tr("Mark"), self.paper_mark_tool_btn))

        self.paper_mark_edit_btn = StepCombo.of(
            [tr(label) for _kind, label in _MARK_EDIT_TOOLS],
            tr("Move or remove markings on the blank paper area"),
        )
        self.paper_mark_edit_btn.currentIndexChanged.connect(self._on_paper_mark_edit_changed)
        self.clear_paper_marks_btn = icon_button("ph.eraser", tr("Clear all markings from the blank paper area"))
        self.clear_paper_marks_btn.clicked.connect(self._on_clear_paper_marks)
        paper_col.addLayout(field_row(tr("Mark tools/options"), self.paper_mark_edit_btn, self.clear_paper_marks_btn))

        self._paper_controls_widget.setVisible(False)
        paper_row.addWidget(self._paper_controls_widget, 2)
        col.addLayout(paper_row)

        self._sheet_bottom_controls = QWidget()
        bot_col = QVBoxLayout(self._sheet_bottom_controls)
        bot_col.setContentsMargins(0, 0, 0, 0)
        bot_col.setSpacing(THEME.space_lg)

        self.film_edges_btn = labeled_toggle(
            "np.film-strip",
            tr("Film Edges"),
            settings.film_edges,
            tr(
                "Print the frames on film strips with their perforations and edge print; off lays them upright in rows, as on the Light Table"
            ),
        )
        self.film_edges_btn.toggled.connect(self._on_film_edges_toggled)
        self.edge_btn = labeled_toggle(
            "np.barcode",
            tr("Edge Print"),
            settings.edge_print,
            tr("Print the maker's edge markings: stock name, frame numbers and the DX barcode"),
        )
        self.edge_btn.setEnabled(settings.film_edges)
        self.edge_btn.toggled.connect(lambda _checked: self._restyle())
        self.white_btn = labeled_toggle(
            "ph.printer",
            tr("White Paper"),
            settings.white_paper,
            tr("Print on white paper with dark labels, to save ink on a home printer"),
        )
        self.white_btn.toggled.connect(lambda _checked: self._schedule_render())
        self.label_btn = labeled_toggle(
            "ph.tag", tr("Roll Label"), settings.roll_label, tr("Print the roll name, film, developer, camera and date above the strips")
        )
        self.label_btn.toggled.connect(self._on_label_toggled)
        for pair in ((self.film_edges_btn, self.edge_btn), (self.white_btn, self.label_btn)):
            row = QHBoxLayout()
            row.setSpacing(THEME.space_md)
            for button in pair:
                row.addWidget(button, 1)
            bot_col.addLayout(row)
        self.label_edit = QLineEdit()
        self.label_edit.setPlaceholderText(self._label_text)
        self.label_edit.setToolTip(
            wrap_tooltip(tr("Your own text for the roll label, or the roll name, film, camera and date when this is empty."))
        )
        self.label_edit.textChanged.connect(lambda _text: self._schedule_render())
        # Return commits the text instead of pressing Export.
        self.label_edit.installEventFilter(self)
        self.label_edit.setEnabled(settings.roll_label)
        bot_col.addLayout(field_row(tr("Label text"), self.label_edit))

        self.summary_label = hint_label()
        self.summary_label.setWordWrap(True)
        bot_col.addWidget(self.summary_label)
        self.folder_edit = QLineEdit(self._out_dir)
        self.folder_edit.setPlaceholderText(self._default_dir or tr("Uses export destination"))
        self.folder_edit.setToolTip(wrap_tooltip(tr("The folder for contact sheets, or the export folder when this is empty.")))
        self.folder_edit.installEventFilter(self)
        browse_btn = icon_button("ph.folder-open", tr("Choose contact sheet output folder"))
        browse_btn.clicked.connect(self._browse_folder)
        bot_col.addLayout(field_row(tr("Folder"), self.folder_edit, browse_btn))

        col.addWidget(self._sheet_bottom_controls)
        col.addStretch()

        self._footer_widget = QWidget()
        footer = QHBoxLayout(self._footer_widget)
        footer.setContentsMargins(0, 0, 0, 0)
        self.info_btn = icon_button("ph.info", tr("How the contact sheet is laid out"))
        self.info_btn.setVisible(has_guide(_GUIDE_KEY))
        self.info_btn.clicked.connect(lambda: SectionHelpDialog(_GUIDE_KEY, tr("Contact Sheet"), self, repo=self._repo).exec())
        footer.addWidget(self.info_btn)
        footer.addStretch()
        self.cancel_btn = QPushButton(tr("Cancel"))
        self.cancel_btn.clicked.connect(self.reject)
        self.export_btn = QPushButton(tr("Export"))
        self.export_btn.clicked.connect(self._on_export)
        footer.addWidget(self.cancel_btn)
        footer.addWidget(self.export_btn)
        col.addWidget(self._footer_widget)

        self.frame_size_rail.setVisible(self._format == SheetFormat.MEDIUM)
        combos = (
            self.format_btn,
            self.frame_size_btn,
            self.paper_btn,
            self.dpi_btn,
            self.order_btn,
            self.print_btn,
            self.mark_tool_btn,
            self.mark_edit_btn,
        )
        # One width, the widest choice's, so no choice elides and the column keeps one right edge.
        width = max(combo.minimumSizeHint().width() for combo in combos)
        for field in (*combos, self.label_edit, self.folder_edit):
            field.setMinimumWidth(width)
        return panel

    def _geometry(self):
        return film_geometry(self._format, self._frame_size)

    def _label_on(self) -> bool:
        return self.label_btn.isChecked()

    def _set_paper(self, width: float, height: float, snap: bool) -> None:
        if snap:
            snapped = snap_paper(width, height)
            if paper_preset(*snapped) is None:
                # Off an Ilford size only the dragged side moves; the other keeps its exact value.
                snapped = (
                    snapped[0] if width != self._paper[0] else width,
                    snapped[1] if height != self._paper[1] else height,
                )
            width, height = snapped
        width, height = clamp_paper(width, height, self._geometry(), self._label_on())
        self._paper = (round(width, 1), round(height, 1))
        for slider, value in ((self.width_slider, self._paper[0]), (self.height_slider, self._paper[1])):
            slider.blockSignals(True)
            slider.setValue(value)
            slider.blockSignals(False)
        preset = paper_preset(*self._paper)
        self.paper_btn.blockSignals(True)
        self.paper_btn.setCurrentIndex(ILFORD_PAPERS.index(preset) if preset else _CUSTOM_PAPER)
        self.paper_btn.blockSignals(False)
        self._refresh_choices()
        readout = f"{_mm(self._paper[0])} × {_mm(self._paper[1])} mm" + (f" · {preset.label}" if preset else "")
        self.canvas.set_paper(*self._paper, readout)
        self._schedule_render()

    def _refresh_choices(self) -> None:
        geometry = self._geometry()
        landscape = self._paper[0] > self._paper[1]
        for i, paper in enumerate(ILFORD_PAPERS):
            w, h = (paper.height, paper.width) if landscape else (paper.width, paper.height)
            per_strip, strips = plan_capacity(w, h, geometry, self._label_on())
            self.paper_btn.set_item_enabled(i, per_strip > 0 and strips > 0)
        for i, dpi in enumerate(DPI_CHOICES):
            self.dpi_btn.set_item_enabled(i, dpi_allowed(*self._paper, dpi))
        allowed = best_dpi(*self._paper, self._dpi)
        if allowed != self._dpi:
            self._dpi = allowed
        self.dpi_btn.blockSignals(True)
        self.dpi_btn.setCurrentIndex(DPI_CHOICES.index(self._dpi))
        self.dpi_btn.blockSignals(False)

    def _on_paper_dragged(self, width: float, height: float) -> None:
        self._set_paper(width, height, snap=True)

    def _on_paper_released(self) -> None:
        self._schedule_render()

    def _on_size_slider(self, _value: float) -> None:
        self._set_paper(self.width_slider.value(), self.height_slider.value(), snap=False)

    def _on_paper_choice(self, index: int) -> None:
        if index >= len(ILFORD_PAPERS):
            return
        paper = ILFORD_PAPERS[index]
        if self._paper[0] > self._paper[1]:
            self._set_paper(paper.height, paper.width, snap=False)
        else:
            self._set_paper(paper.width, paper.height, snap=False)

    def _on_format_changed(self, index: int) -> None:
        self._format = _FORMATS[index]
        self.frame_size_rail.setVisible(self._format == SheetFormat.MEDIUM)
        self._film_changed()

    def _on_frame_size_changed(self, index: int) -> None:
        self._frame_size = _FRAME_SIZES[index]
        self._film_changed()

    def _restyle(self) -> None:
        self._look = self._look_for(self._format)
        self._schedule_render()

    def _on_film_edges_toggled(self, on: bool) -> None:
        self.edge_btn.setEnabled(on)
        self._schedule_render()

    def _on_frame_clicked(self, index: int) -> None:
        if self.batch_btn.isChecked() and self._zoom_index is None:
            self._batch_selected ^= {index}
            self._update_batch_ui()
            self._schedule_render()
            return
        self._left_out ^= {index}
        self._schedule_render()

    def _update_batch_ui(self) -> None:
        count = len(self._batch_selected)
        self._batch_apply_btn.setText(tr("Apply to Selected ({count})", count=count))
        self._batch_apply_btn.setEnabled(count > 0)
        self._batch_clear_btn.setEnabled(count > 0)

    def _on_batch_toggled(self, checked: bool) -> None:
        self._batch_bar.setVisible(checked)
        if checked:
            for btn in (self.pick_btn, self.paper_notes_btn):
                if btn.isChecked():
                    btn.blockSignals(True)
                    btn.setChecked(False)
                    btn.blockSignals(False)
            self._reset_mark_tools()
        else:
            self._batch_selected.clear()
        self._update_batch_ui()
        self._schedule_render()

    def _clear_batch(self) -> None:
        if self._batch_selected:
            self._batch_selected.clear()
            self._update_batch_ui()
            self._schedule_render()

    def _apply_batch(self) -> None:
        if not self._batch_selected:
            return
        choices = [
            tr("Reject / Restore (Pick Frames)"),
            tr("Circle"),
            tr("Crop Box"),
            tr("Cross (X)"),
            tr("Check"),
            tr("Star"),
            tr("Print Note"),
            tr("Erase Frame Marks"),
        ]
        count = len(self._batch_selected)
        choice, ok = QInputDialog.getItem(
            self,
            tr("Batch Action"),
            tr("Apply to {count} selected {frame_word}:", count=count, frame_word=plural(count, "frame")),
            choices,
            0,
            False,
        )
        if not ok or not choice:
            return
        action_idx = choices.index(choice)
        targets = sorted(self._batch_selected)
        if action_idx == 0:
            for idx in targets:
                self._left_out ^= {idx}
        elif action_idx == 6:
            text, text_ok = QInputDialog.getText(
                self,
                tr("Print Note"),
                tr("Darkroom note for selected frames (leave empty to clear):"),
            )
            if not text_ok:
                return
            for idx in targets:
                ann = self._annotations.get(idx, FrameAnnotation())
                self._annotations[idx] = replace(ann, note=text.strip(), note_color=self._mark_color)
                if self._annotations[idx].is_empty():
                    self._annotations.pop(idx, None)
        elif action_idx == 7:
            for idx in targets:
                self._annotations.pop(idx, None)
        else:
            kind_map = {1: "circle", 2: "crop", 3: "cross", 4: "check", 5: "star"}
            kind = kind_map[action_idx]
            for idx in targets:
                ann = self._annotations.get(idx, FrameAnnotation())
                if not any(m.kind == kind for m in ann.marks):
                    mark_obj = FrameMark(
                        kind=kind,
                        color=self._mark_color,
                        rect=DEFAULT_CROP_RECT if kind == "crop" else None,
                    )
                    self._annotations[idx] = replace(ann, marks=(*ann.marks, mark_obj))
        self.canvas.set_annotations(self._annotations)
        self._batch_selected.clear()
        self.batch_btn.setChecked(False)
        self._schedule_render()

    def _reset_mark_tools(self) -> None:
        self.mark_tool_btn.blockSignals(True)
        self.mark_tool_btn.setCurrentIndex(0)
        self.mark_tool_btn.blockSignals(False)
        self.mark_edit_btn.blockSignals(True)
        self.mark_edit_btn.setCurrentIndex(0)
        self.mark_edit_btn.blockSignals(False)
        self._mark_tool = None
        self.canvas.set_marking(None, self._mark_color)

    def _reset_paper_tools(self) -> None:
        self.paper_mark_tool_btn.blockSignals(True)
        self.paper_mark_tool_btn.setCurrentIndex(0)
        self.paper_mark_tool_btn.blockSignals(False)
        self.paper_mark_edit_btn.blockSignals(True)
        self.paper_mark_edit_btn.setCurrentIndex(0)
        self.paper_mark_edit_btn.blockSignals(False)
        self._paper_tool = None

    def _refresh_paper_controls(self) -> None:
        show = self._zoom_index is None and (self.paper_notes_btn.isChecked() or bool(self._paper_marks))
        self._paper_controls_widget.setVisible(show)
        self._controls_panel.setFixedWidth(580 if show else 340)

    def _on_paper_notes_toggled(self, checked: bool) -> None:
        if checked:
            for btn in (self.pick_btn, self.batch_btn):
                if btn.isChecked():
                    btn.blockSignals(True)
                    btn.setChecked(False)
                    btn.blockSignals(False)
            self._batch_bar.setVisible(False)
            self._batch_selected.clear()
            self._reset_mark_tools()
            if self._paper_tool is None:
                # Default to Print Note when Paper Notes/Marks is first toggled on.
                self.paper_mark_tool_btn.blockSignals(True)
                self.paper_mark_tool_btn.setCurrentIndex(len(_MARK_TOOLS) - 1)
                self.paper_mark_tool_btn.blockSignals(False)
                self._paper_tool = "note"
        else:
            self._reset_paper_tools()
        self._refresh_paper_controls()
        self._schedule_render()

    def _on_paper_mark_tool_changed(self, index: int) -> None:
        tool = _MARK_TOOLS[index][0] if 0 <= index < len(_MARK_TOOLS) else None
        if tool is not None:
            self.paper_mark_edit_btn.blockSignals(True)
            self.paper_mark_edit_btn.setCurrentIndex(0)
            self.paper_mark_edit_btn.blockSignals(False)
            self._reset_mark_tools()
            if not self.paper_notes_btn.isChecked():
                self.paper_notes_btn.blockSignals(True)
                self.paper_notes_btn.setChecked(True)
                self.paper_notes_btn.blockSignals(False)
        self._paper_tool = tool
        self._refresh_paper_controls()
        self._schedule_render()

    def _on_paper_mark_edit_changed(self, index: int) -> None:
        tool = _MARK_EDIT_TOOLS[index][0] if 0 <= index < len(_MARK_EDIT_TOOLS) else None
        if tool == "erase":
            self._on_clear_paper_marks()
            self.paper_mark_edit_btn.blockSignals(True)
            self.paper_mark_edit_btn.setCurrentIndex(0)
            self.paper_mark_edit_btn.blockSignals(False)
            self._paper_tool = None
            self._refresh_paper_controls()
            self._schedule_render()
            return
        if tool is not None:
            self.paper_mark_tool_btn.blockSignals(True)
            self.paper_mark_tool_btn.setCurrentIndex(0)
            self.paper_mark_tool_btn.blockSignals(False)
            self._reset_mark_tools()
        self._paper_tool = tool
        self._refresh_paper_controls()
        self._schedule_render()

    def _on_clear_paper_marks(self) -> None:
        if self._paper_marks:
            self._paper_marks.clear()
        self._refresh_paper_controls()
        self._schedule_render()

    def _on_paper_marked(self, nx: float, ny: float) -> None:
        tool = self._paper_tool if self._paper_tool in ("circle", "crop", "cross", "check", "star", "note") else "note"
        if tool == "note":
            text, ok = QInputDialog.getText(
                self,
                tr("Paper Note"),
                tr("Darkroom note for blank paper area:"),
            )
            if not ok or not text.strip():
                return
            self._paper_marks.append(
                PaperMark(page=self._page, kind="note", color=self._mark_color, pos=(round(nx, 4), round(ny, 4)), note=text.strip())
            )
        else:
            self._paper_marks.append(PaperMark(page=self._page, kind=tool, color=self._mark_color, pos=(round(nx, 4), round(ny, 4))))
        self._refresh_paper_controls()
        self._schedule_render()

    def _on_paper_stroke_drawn(self, pts: tuple[tuple[float, float], ...]) -> None:
        self._paper_marks.append(PaperMark(page=self._page, kind="freehand", color=self._mark_color, strokes=(pts,)))
        self._refresh_paper_controls()
        self._schedule_render()

    def _on_paper_mark_deleted(self, idx: int) -> None:
        if 0 <= idx < len(self._paper_marks):
            self._paper_marks.pop(idx)
            self._refresh_paper_controls()
            self._schedule_render()

    def _on_paper_mark_moved(self, idx: int, dx: float, dy: float) -> None:
        if not 0 <= idx < len(self._paper_marks):
            return
        pm = self._paper_marks[idx]
        if pm.kind == "freehand":
            moved_strokes = tuple(
                tuple((round(max(0.0, min(1.0, px + dx)), 4), round(max(0.0, min(1.0, py + dy)), 4)) for px, py in stroke)
                for stroke in pm.strokes
            )
            self._paper_marks[idx] = replace(pm, strokes=moved_strokes)
        else:
            px, py = pm.pos
            self._paper_marks[idx] = replace(pm, pos=(round(max(0.02, min(0.98, px + dx)), 4), round(max(0.02, min(0.98, py + dy)), 4)))
        self._schedule_render()

    def _on_pick_toggled(self, checked: bool) -> None:
        if checked:
            if self.batch_btn.isChecked():
                self.batch_btn.blockSignals(True)
                self.batch_btn.setChecked(False)
                self.batch_btn.blockSignals(False)
                self._batch_bar.setVisible(False)
                self._batch_selected.clear()
            if self.paper_notes_btn.isChecked():
                self.paper_notes_btn.blockSignals(True)
                self.paper_notes_btn.setChecked(False)
                self.paper_notes_btn.blockSignals(False)
            if self._mark_tool is not None:
                self._reset_mark_tools()
        self._schedule_render()

    def _on_mark_tool_changed(self, index: int) -> None:
        tool = _MARK_TOOLS[index][0] if 0 <= index < len(_MARK_TOOLS) else None
        if tool is not None:
            self.mark_edit_btn.blockSignals(True)
            self.mark_edit_btn.setCurrentIndex(0)
            self.mark_edit_btn.blockSignals(False)
            self._reset_paper_tools()
            if self.paper_notes_btn.isChecked():
                self.paper_notes_btn.blockSignals(True)
                self.paper_notes_btn.setChecked(False)
                self.paper_notes_btn.blockSignals(False)
            self._refresh_paper_controls()
            if self.batch_btn.isChecked():
                self.batch_btn.blockSignals(True)
                self.batch_btn.setChecked(False)
                self.batch_btn.blockSignals(False)
                self._batch_bar.setVisible(False)
                self._batch_selected.clear()
        self._mark_tool = tool
        if self._mark_tool is not None and self.pick_btn.isChecked():
            self.pick_btn.blockSignals(True)
            self.pick_btn.setChecked(False)
            self.pick_btn.blockSignals(False)
            self._schedule_render()
        self.canvas.set_marking(self._mark_tool, self._mark_color)
        if self._zoom_index is not None:
            self._update_zoom_view()

    def _on_mark_edit_changed(self, index: int) -> None:
        tool = _MARK_EDIT_TOOLS[index][0] if 0 <= index < len(_MARK_EDIT_TOOLS) else None
        if tool is not None:
            self.mark_tool_btn.blockSignals(True)
            self.mark_tool_btn.setCurrentIndex(0)
            self.mark_tool_btn.blockSignals(False)
            self._reset_paper_tools()
            if self.batch_btn.isChecked():
                self.batch_btn.blockSignals(True)
                self.batch_btn.setChecked(False)
                self.batch_btn.blockSignals(False)
                self._batch_bar.setVisible(False)
                self._batch_selected.clear()
            if self.paper_notes_btn.isChecked():
                self.paper_notes_btn.blockSignals(True)
                self.paper_notes_btn.setChecked(False)
                self.paper_notes_btn.blockSignals(False)
        self._mark_tool = tool
        if self._mark_tool is not None and self.pick_btn.isChecked():
            self.pick_btn.blockSignals(True)
            self.pick_btn.setChecked(False)
            self.pick_btn.blockSignals(False)
            self._schedule_render()
        self.canvas.set_marking(self._mark_tool, self._mark_color)
        if self._zoom_index is not None:
            self._update_zoom_view()

    def _set_mark_color(self, color: str) -> None:
        self._mark_color = color
        self._refresh_color_buttons()
        self.canvas.set_marking(self._mark_tool, self._mark_color)
        if self._zoom_index is not None:
            self._update_zoom_view()

    def _refresh_color_buttons(self) -> None:
        for key, btn in self._color_btns.items():
            r, g, b = GREASE_COLORS[key]
            selected = key == self._mark_color
            btn.blockSignals(True)
            btn.setChecked(selected)
            btn.blockSignals(False)
            ring = THEME.text_primary if selected else THEME.text_hint
            ring_w = 2 if selected else 1
            btn.setStyleSheet(
                f"QPushButton {{ background-color: rgb({r},{g},{b}); border: {ring_w}px solid {ring}; border-radius: 11px; padding: 0px; }}"
            )

    def _set_annotation(self, index: int, ann: FrameAnnotation) -> None:
        if ann.is_empty():
            self._annotations.pop(index, None)
        else:
            self._annotations[index] = ann
        self.canvas.set_annotations(self._annotations)
        self._schedule_render()

    def _on_frame_mark_deleted(self, index: int, target: str) -> None:
        ann = self._annotations.get(index)
        if ann is None:
            return
        if target == "note":
            self._set_annotation(index, replace(ann, note="", note_offset=(0.0, 0.0)))
            return
        if target.startswith("mark:"):
            try:
                mark_idx = int(target.split(":", 1)[1])
            except ValueError:
                return
            if 0 <= mark_idx < len(ann.marks):
                remaining = ann.marks[:mark_idx] + ann.marks[mark_idx + 1 :]
                self._set_annotation(index, replace(ann, marks=remaining))

    def _on_frame_mark_moved(self, index: int, target: str, dx: float, dy: float) -> None:
        ann = self._annotations.get(index)
        if ann is None:
            return
        if target == "note":
            ox, oy = ann.note_offset
            new_off = (round(max(-0.85, min(0.85, ox + dx)), 4), round(max(-0.85, min(0.85, oy + dy)), 4))
            self._set_annotation(index, replace(ann, note_offset=new_off))
            return
        if target.startswith("mark:"):
            try:
                mark_idx = int(target.split(":", 1)[1])
            except ValueError:
                return
            if 0 <= mark_idx < len(ann.marks):
                m = ann.marks[mark_idx]
                ox, oy = m.offset
                new_off = (round(max(-0.85, min(0.85, ox + dx)), 4), round(max(-0.85, min(0.85, oy + dy)), 4))
                updated = ann.marks[:mark_idx] + (replace(m, offset=new_off),) + ann.marks[mark_idx + 1 :]
                self._set_annotation(index, replace(ann, marks=updated))

    def _on_frame_marked(self, index: int) -> None:
        tool = self._mark_tool
        if tool is None:
            return
        ann = self._annotations.get(index, FrameAnnotation())
        if tool == "erase":
            self._on_frame_cleared(index)
            return
        if tool == "note":
            text, ok = QInputDialog.getText(
                self,
                tr("Print Note"),
                tr("Darkroom note for frame (leave empty to clear):"),
                QLineEdit.EchoMode.Normal,
                ann.note,
            )
            if not ok:
                return
            self._set_annotation(index, replace(ann, note=text.strip(), note_color=self._mark_color))
            return
        if tool == "crop":
            existing = [m for m in ann.marks if m.kind == "crop"]
            if existing:
                remaining = tuple(m for m in ann.marks if m.kind != "crop")
                self._set_annotation(index, replace(ann, marks=remaining))
            else:
                mark_obj = FrameMark(kind="crop", color=self._mark_color, rect=DEFAULT_CROP_RECT)
                self._set_annotation(index, replace(ann, marks=(*ann.marks, mark_obj)))
            return
        # Toggle mark kind on/off (circle, cross, check, star).
        if any(m.kind == tool for m in ann.marks):
            remaining = tuple(m for m in ann.marks if m.kind != tool)
            self._set_annotation(index, replace(ann, marks=remaining))
        else:
            mark_obj = FrameMark(kind=tool, color=self._mark_color)
            self._set_annotation(index, replace(ann, marks=(*ann.marks, mark_obj)))

    def _on_frame_crop_drawn(self, index: int, rect: tuple[float, float, float, float]) -> None:
        ann = self._annotations.get(index, FrameAnnotation())
        remaining = tuple(m for m in ann.marks if m.kind != "crop")
        mark_obj = FrameMark(kind="crop", color=self._mark_color, rect=rect)
        self._set_annotation(index, replace(ann, marks=(*remaining, mark_obj)))

    def _on_frame_stroke_drawn(self, index: int, pts: tuple[tuple[float, float], ...]) -> None:
        ann = self._annotations.get(index, FrameAnnotation())
        other_marks = [m for m in ann.marks if not (m.kind == "freehand" and m.color == self._mark_color)]
        prev_strokes = tuple(s for m in ann.marks if m.kind == "freehand" and m.color == self._mark_color for s in m.strokes)
        merged = FrameMark(kind="freehand", color=self._mark_color, strokes=(*prev_strokes, pts))
        self._set_annotation(index, replace(ann, marks=(*other_marks, merged)))

    def _on_frame_cleared(self, index: int) -> None:
        if index in self._annotations:
            self._annotations.pop(index, None)
            self.canvas.set_annotations(self._annotations)
            self._schedule_render()

    def _on_clear_all_marks(self) -> None:
        if self._annotations or self._paper_marks:
            self._annotations.clear()
            self._paper_marks.clear()
            self.canvas.set_annotations(self._annotations)
            self._refresh_paper_controls()
            self._schedule_render()

    def _shown(self) -> list[int]:
        if self.pick_btn.isChecked() or self.batch_btn.isChecked():
            return list(self._display)
        return [i for i in self._display if i not in self._left_out]

    def _breaks(self, indices: Sequence[int]) -> list[int]:
        return scene_breaks([self._frames[i] for i in indices]) if self._by_scene else []

    def _aspects(self, indices: Sequence[int]) -> list[float]:
        """Each frame's upright print aspect, from its preview tile once that has arrived."""
        fallback = self._geometry().window_aspect
        return [print_aspect(self._frames[i], self._tile_shapes[i]) or fallback for i in indices]

    def _plan_for(self, indices: Sequence[int]) -> SheetPlan:
        if self.film_edges_btn.isChecked():
            return plan_sheets(*self._paper, self._geometry(), len(indices), self._label_on(), self._breaks(indices))
        return plan_rows(*self._paper, self._geometry(), self._aspects(indices), self._label_on(), self._breaks(indices))

    def _film_changed(self) -> None:
        geometry = self._geometry()
        self._look = self._look_for(self._format)
        self._turns = self._turns_on(geometry)
        aspects = None if self.film_edges_btn.isChecked() else self._aspects(self.numbers())
        width, height = better_orientation(*self._paper, geometry, len(self.kept_frames()), self._label_on(), aspects)
        self._set_paper(width, height, snap=False)

    def _on_dpi_changed(self, index: int) -> None:
        self._dpi = DPI_CHOICES[index]

    def _on_label_toggled(self, checked: bool) -> None:
        self.label_edit.setEnabled(checked)
        self._set_paper(*self._paper, snap=False)

    def _set_page(self, page: int) -> None:
        self._page = page
        self._schedule_render()

    def _request_tiles(self, variant: int) -> None:
        frames = self._variant_frames[variant]
        if self._source is None or frames is None or variant in self._generations.values():
            return
        self._generations[self._source.render(frames)] = variant

    def _order_indices(self, order: int) -> list[int]:
        if order == _BY_SCENE:
            return scene_order(self._frames)
        if order == _BY_DATE:
            return creation_order(self._frames)
        if order == _BY_FRAME:
            return frame_order(self._frames)
        return list(range(len(self._frames)))

    def _on_order_changed(self, index: int) -> None:
        self._order = index
        self._by_scene = index == _BY_SCENE
        self._display = self._order_indices(index)
        self._apply_variant()

    def _apply_variant(self) -> None:
        proof = self._scene_proof if self._by_scene else self._proof
        self.print_btn.set_item_enabled(_STRAIGHT_PROOF, proof.available)
        self.print_btn.set_item_tooltip(_STRAIGHT_PROOF, proof.reason)
        proofing = self.print_btn.currentIndex() == _STRAIGHT_PROOF
        if proofing and not proof.available:
            self.print_btn.blockSignals(True)
            self.print_btn.setCurrentIndex(_AS_EDITED)
            self.print_btn.blockSignals(False)
            proofing = False
        if not proofing:
            variant = _EDITED_TILES
        else:
            variant = _SCENE_PROOF_TILES if self._by_scene else _PROOF_TILES
        self._variant = variant
        self._tiles = self._tile_sets[variant]
        self._tile_shapes = self._shape_sets[variant]
        geometry = self._geometry()
        self._turns = self._turns_on(geometry)
        self.proof_label.setText(proof.note if proofing else proof.reason)
        self.proof_label.setVisible(bool(self.proof_label.text()))
        self._request_tiles(variant)
        self._schedule_render()

    def _turns_on(self, geometry: FilmGeometry) -> list[int]:
        drawn = zip(self._frames, self._tile_shapes, self._rotation_sets[self._variant])
        return [turns_for(frame, geometry, shape, rotation) if shape else 0 for frame, shape, rotation in drawn]

    def _on_tile_ready(self, generation: int, index: int, tile, rotation: Optional[int] = None) -> None:
        variant = self._generations.get(generation)
        if variant is None or not 0 <= index < len(self._frames):
            return
        self._tiles_done[variant] += 1
        if tile is not None:
            self._tile_sets[variant][index] = tile
            self._shape_sets[variant][index] = tile.shape[:2]
            self._rotation_sets[variant][index] = rotation
        if variant != self._variant:
            return
        if tile is not None:
            self._turns[index] = turns_for(self._frames[index], self._geometry(), tile.shape[:2], rotation)
        if not self._render_timer.isActive():
            self._render_timer.start(_TILE_REPAINT_MS)

    def _schedule_render(self) -> None:
        self._render_timer.start(0)

    def plan(self) -> SheetPlan:
        """The exported plan, without the left-out frames."""
        return self._plan_for(self.numbers())

    def _render(self) -> None:
        shown = self._shown()
        plan = self._plan_for(shown)
        self._plan = plan
        pages = len(plan.pages)
        self._page = max(0, min(self._page, pages - 1)) if pages else 0
        self._refresh_summary(plan)
        dpr = self.canvas.devicePixelRatioF() or 1.0
        px_per_mm = self.canvas.px_per_mm() * dpr
        tiles = [self._tiles[i] for i in shown]
        turns = [self._turns[i] for i in shown]
        annotations = [self._annotations.get(i) for i in shown]
        sheet = ContactSheetService.render_sheet(
            plan,
            self._page,
            tiles,
            turns,
            px_per_mm,
            self.look(),
            draft=True,
            numbers=shown,
            annotations=annotations if any(annotations) else None,
            paper_marks=self._paper_marks or None,
        )
        sheet = np.ascontiguousarray(sheet)
        image = QImage(sheet.data, sheet.shape[1], sheet.shape[0], sheet.strides[0], QImage.Format.Format_RGB888).copy()
        image.setDevicePixelRatio(dpr)
        self.canvas.set_image(image)
        windows = self._frame_windows(plan, shown)
        self.canvas.set_frames(
            windows,
            self._left_out,
            self.pick_btn.isChecked(),
            batch_mode=self.batch_btn.isChecked(),
            batch_selected=self._batch_selected,
        )
        self.canvas.set_paper_marking(
            self.paper_notes_btn.isChecked(),
            self._page,
            self._paper_marks,
            tool=self._paper_tool,
        )
        if self._zoom_index is not None:
            self._mini_canvas.set_paper(*self._paper)
            self._mini_canvas.set_image(image)
            self._mini_canvas.set_frames(windows, self._left_out, False)
            self._mini_canvas.set_focus_frame(self._zoom_index, mini=True)
            self._update_zoom_view()

    def enter_zoom(self, index: int) -> None:
        """Open the zoomed-in SD preview view for frame `index`."""
        if not 0 <= index < len(self._frames):
            return
        self._zoom_index = index
        self._sheet_top_controls.setVisible(False)
        self._sheet_bottom_controls.setVisible(False)
        self._footer_widget.setVisible(False)
        self.batch_btn.setVisible(False)
        self._batch_bar.setVisible(False)
        self.paper_notes_btn.setVisible(False)
        self._paper_controls_widget.setVisible(False)
        self._zoom_header.setVisible(True)
        self._view_stack.setCurrentIndex(1)
        self._render()

    def exit_zoom(self) -> None:
        """Return from the zoomed-in frame view to the full contact sheet."""
        if self._zoom_index is None:
            return
        self._zoom_index = None
        self._zoom_header.setVisible(False)
        self._sheet_top_controls.setVisible(True)
        self._sheet_bottom_controls.setVisible(True)
        self._footer_widget.setVisible(True)
        self.batch_btn.setVisible(True)
        self._batch_bar.setVisible(self.batch_btn.isChecked())
        self.paper_notes_btn.setVisible(True)
        self._refresh_paper_controls()
        self._view_stack.setCurrentIndex(0)
        self._schedule_render()

    def _step_zoom(self, delta: int) -> None:
        if self._zoom_index is None:
            return
        shown = self._shown()
        if not shown:
            return
        try:
            pos = shown.index(self._zoom_index)
        except ValueError:
            pos = 0
        new_pos = max(0, min(len(shown) - 1, pos + delta))
        if shown[new_pos] != self._zoom_index:
            self.enter_zoom(shown[new_pos])

    def _update_zoom_view(self) -> None:
        if self._zoom_index is None:
            return
        idx = self._zoom_index
        shown = self._shown()
        pos = shown.index(idx) if idx in shown else 0
        name = self._frames[idx].asset.get("name") or f"Frame {idx + 1}"
        self._zoom_title.setText(name)
        self.frame_pos_label.setText(tr("Frame {value} of {total}", value=pos + 1, total=len(shown)))
        self.frame_prev_btn.setEnabled(pos > 0)
        self.frame_next_btn.setEnabled(pos < len(shown) - 1)
        tile = self._tiles[idx]
        turn = self._turns[idx] if self.film_edges_btn.isChecked() else 0
        show_edges_opt = self.film_edges_btn.isChecked()
        self._zoom_edges_btn.setVisible(show_edges_opt)
        rendered_slice: Optional[tuple[np.ndarray, tuple[float, float, float, float]]] = None
        if show_edges_opt and self._zoom_edges_btn.isChecked() and self._plan is not None:
            geo = self._plan.geometry
            slot = shown.index(idx) if idx in shown else 0
            px_per_mm = max(6.0, 480.0 / max(10.0, geo.width))
            rendered_slice = ContactSheetService.render_frame_with_edges(
                self._plan,
                slot,
                tile,
                turn,
                px_per_mm,
                self.look(),
                draft=True,
                numbers=shown,
                annotation=self._annotations.get(idx),
            )
        self.frame_canvas.set_frame(
            idx,
            tile,
            turn,
            self._annotations.get(idx),
            idx in self._left_out,
            self.pick_btn.isChecked(),
            self._mark_tool,
            self._mark_color,
            rendered_slice=rendered_slice,
        )

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if self._zoom_index is not None:
            if event.key() == Qt.Key.Key_Escape:
                self.exit_zoom()
                event.accept()
                return
            if event.key() == Qt.Key.Key_Left:
                self._step_zoom(-1)
                event.accept()
                return
            if event.key() == Qt.Key.Key_Right:
                self._step_zoom(1)
                event.accept()
                return
        super().keyPressEvent(event)

    def _frame_windows(self, plan: SheetPlan, shown: list[int]) -> list[tuple[int, QRectF]]:
        if not plan.pages:
            return []
        page = plan.pages[self._page]
        if page.rows:
            return [(shown[f.slot], QRectF(f.x, f.y, f.width, f.height)) for row in page.rows for f in row.frames]
        geometry = plan.geometry
        windows = []
        for strip in page.strips:
            for slot in range(strip.first, strip.first + strip.count):
                left = strip.x + geometry.frame_center(slot) - strip.roll_start - geometry.frame_along / 2
                rect = QRectF(left, strip.y + geometry.image_top, geometry.frame_along, geometry.frame_across)
                windows.append((shown[slot], rect))
        return windows

    def _refresh_summary(self, plan: SheetPlan) -> None:
        pages = len(plan.pages)
        self.prev_btn.setVisible(pages > 1)
        self.next_btn.setVisible(pages > 1)
        self.page_label.setVisible(pages > 1)
        self.prev_btn.setEnabled(self._page > 0)
        self.next_btn.setEnabled(self._page < pages - 1)
        self.page_label.setText(tr("Sheet {value} of {pages}", value=self._page + 1, pages=pages))
        final = plan if not self.pick_btn.isChecked() else self.plan()
        done = self._tiles_done[self._variant]
        drawing = self._source is not None and done < len(self._frames)
        # Orient After Crop decides while a tile is drawn how wide that frame prints.
        waits = drawing and any(g.crop_from_auto and orients_on_arm(g) for g in (f.config.geometry for f in self.kept_frames()))
        self.export_btn.setEnabled(bool(final.pages) and (self.film_edges_btn.isChecked() or not waits))
        if not final.pages:
            self.summary_label.setText(final.reason)
            set_hint_kind(self.summary_label, "warning")
            return
        set_hint_kind(self.summary_label, "muted")
        count = len(self.kept_frames())
        frames = plural(count, "frame")
        sheets = plural(len(final.pages), "sheet")
        if final.pages[0].rows:
            rows = sum(len(page.rows) for page in final.pages)
            text = tr(
                "{count} {frames} · {rows} {row_word} · {value1} {sheets}",
                count=count,
                frames=frames,
                rows=rows,
                row_word=plural(rows, "row"),
                value1=len(final.pages),
                sheets=sheets,
            )
        else:
            strips = sum(len(page.strips) for page in final.pages)
            text = tr(
                "{count} {frames} · {strips} {strip_word} of {value} · {value1} {sheets}",
                count=count,
                frames=frames,
                strips=strips,
                strip_word=plural(strips, "strip"),
                value=min(final.frames_per_strip, count),
                value1=len(final.pages),
                sheets=sheets,
            )
        if self._left_out:
            text = tr("{summary} · {value} left out", summary=text, value=len(self._left_out))
        if drawing:
            text = tr("{summary} · preview {value}/{total}", summary=text, value=done, total=len(self._frames))
        self.summary_label.setText(text)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if not self.canvas.dragging():
            self._schedule_render()

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if event.type() == QEvent.Type.KeyPress and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if obj in (self.label_edit, self.folder_edit):
                obj.clearFocus()
                return True
            if obj in (self.width_slider.spin, self.height_slider.spin):
                obj.interpretText()
                obj.clearFocus()
                self._set_paper(self.width_slider.value(), self.height_slider.value(), snap=False)
                return True
        return super().eventFilter(obj, event)

    def _browse_folder(self) -> None:
        start = self.folder() or self._default_dir
        path = QFileDialog.getExistingDirectory(self, tr("Select Contact Sheet Output Folder"), start)
        if path:
            self.folder_edit.setText(path)

    def folder(self) -> str:
        return self.folder_edit.text().strip()

    def _on_export(self) -> None:
        busy = self._lane_busy() if self._lane_busy else ""
        if busy:
            self.summary_label.setText(busy)
            set_hint_kind(self.summary_label, "warning")
            return
        self.accept()

    def done(self, result: int) -> None:
        self._render_timer.stop()
        if self._source is not None:
            for generation in self._generations:
                self._source.cancel(generation)
            try:
                self._source.tile_ready.disconnect(self._on_tile_ready)
            except (TypeError, RuntimeError):
                pass
        super().done(result)

    def settings(self) -> ContactSheetSettings:
        return ContactSheetSettings(
            self._paper[0],
            self._paper[1],
            self._dpi,
            self._label_on(),
            self.edge_btn.isChecked(),
            SHEET_ORDERS[self._order],
            self.white_btn.isChecked(),
            self.film_edges_btn.isChecked(),
        )

    def kept_frames(self) -> tuple[SheetFrame, ...]:
        """In sheet order, with the chosen print's configs."""
        frames = self._variant_frames[self._variant] or self._frames
        return tuple(frames[i] for i in self.numbers())

    def straight_proof(self) -> bool:
        return self._variant != _EDITED_TILES

    def aspects(self) -> tuple[float, ...]:
        """Each kept frame's upright print aspect, in sheet order: the export lays its rows out with these."""
        return tuple(self._aspects(self.numbers()))

    def numbers(self) -> tuple[int, ...]:
        """Each kept frame's place on the roll, in sheet order."""
        return tuple(i for i in self._display if i not in self._left_out)

    def annotations(self) -> tuple[Optional[FrameAnnotation], ...]:
        """Grease-pencil annotations for kept frames, in sheet order."""
        return tuple(self._annotations.get(i) for i in self.numbers())

    def paper_marks(self) -> tuple[PaperMark, ...]:
        """Grease-pencil marks and notes placed on the blank paper area."""
        return tuple(self._paper_marks)

    def breaks(self) -> tuple[int, ...]:
        return tuple(self._breaks(self.numbers()))

    def film(self) -> tuple[SheetFormat, str]:
        return self._format, self._frame_size

    def look(self) -> SheetLook:
        edge = replace(self._look.edge, printed=self.edge_btn.isChecked())
        return replace(
            self._look,
            edge=edge,
            label=(self.label_edit.text().strip() or self._label_text) if self._label_on() else "",
            white_paper=self.white_btn.isChecked(),
        )
