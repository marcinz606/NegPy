from negpy.kernel.system.i18n import mark, tr
from negpy.kernel.system.text import plural
from dataclasses import replace
from typing import Callable, Optional, Protocol, Sequence

import numpy as np
from PyQt6.QtCore import QEvent, QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPen
from PyQt6.QtWidgets import QDialog, QFileDialog, QHBoxLayout, QLineEdit, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from negpy.desktop.view.confirm import confirm_action
from negpy.desktop.view.canvas.overlay import draw_resize_handles, draw_view_badge, hit_resize_handle, resize_cursor, view_badge_width
from negpy.desktop.view.styles.templates import (
    clearable_tool_toggle,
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
from negpy.desktop.view.widgets.frame_crop_dialog import FrameCropDialog, paint_pencil_rectangle
from negpy.desktop.view.widgets.marks import draw_mark_badge
from negpy.desktop.view.widgets.section_help_dialog import SectionHelpDialog, has_guide
from negpy.desktop.view.widgets.segmented_choice import SegmentedChoice
from negpy.desktop.view.widgets.sliders import CompactSlider, SliderGroup, align_slider_columns
from negpy.desktop.view.widgets.step_combo import StepCombo
from negpy.domain.interfaces import IRepository
from negpy.features.geometry.models import orients_on_arm
from negpy.kernel.system.logging import get_logger
from negpy.services.export.contact_sheet import ContactSheetService, frame_windows, tile_rect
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
from negpy.services.export.contact_sheet_marks import (
    BOX,
    CIRCLE,
    CROSS,
    Rect,
    SheetMark,
    load_marks,
    mark_seed,
    save_marks,
    turn_edges,
    valid_crop,
)
from negpy.services.film_edge.geometry import FRAME_SIZES_120, FilmGeometry, SheetFormat, film_geometry
from negpy.services.export.contact_sheet_roll import (
    SheetFrame,
    SheetLook,
    StraightProof,
    creation_order,
    frame_order,
    print_aspect,
    print_token,
    scene_breaks,
    scene_of,
    scene_order,
    turns_for,
)

logger = get_logger(__name__)

_GUIDE_KEY = "contact_sheet"
_FORMATS: tuple[SheetFormat, ...] = (SheetFormat.FULL_FRAME, SheetFormat.HALF_FRAME, SheetFormat.MEDIUM)
_FRAME_SIZES: tuple[str, ...] = tuple(FRAME_SIZES_120)
_CUSTOM_PAPER = len(ILFORD_PAPERS)
_PRINTS = (tr("As Edited"), tr("Straight Proof"))
_AS_EDITED, _STRAIGHT_PROOF = 0, 1
_ORDERS = (mark("Name"), mark("Date"), mark("Scene"), mark("Frame No."))
_BY_NAME, _BY_DATE, _BY_SCENE, _BY_FRAME = 0, 1, 2, 3
_EDITED_TILES, _PROOF_TILES, _SCENE_PROOF_TILES = 0, 1, 2
_CROP = "crop"
_CANVAS_PAD = 28.0
# A press that moves less than this is a click.
_DRAG_PX = 4.0
_REPAINT_MS = 120


class PreviewTiles(Protocol):
    tile_ready: object

    def render(self, frames: tuple[SheetFrame, ...]) -> int: ...

    def render_large(self, frame: SheetFrame) -> int: ...

    def cancel(self, generation: int) -> None: ...


def _mm(value: float) -> str:
    return f"{value:.1f}".rstrip("0").rstrip(".")


class SheetCanvas(QWidget):
    paper_dragged = pyqtSignal(float, float)
    paper_released = pyqtSignal()
    frame_clicked = pyqtSignal(int)
    frame_opened = pyqtSignal(int)
    crop_dragged = pyqtSignal(int, QRectF)  # frame index, rectangle in paper mm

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
        self._marking = False
        self._cropping = False
        self._crop_press: Optional[tuple[int, QPointF]] = None
        self._crop_rect: Optional[QRectF] = None
        self._hover: Optional[int] = None

    def set_paper(self, width: float, height: float, readout: str = "") -> None:
        self._paper = (width, height)
        self._readout = readout
        self.update()

    def set_image(self, image: Optional[QImage]) -> None:
        self._image = image
        self.update()

    def set_frames(self, frames: list[tuple[int, QRectF]], left_out: set[int], picking: bool, marking: bool = False) -> None:
        """`frames` are (frame index, window in paper mm)."""
        self._frames = frames
        self._left_out = set(left_out)
        self._picking = picking
        self._marking = marking
        if not (picking or marking):
            self._hover = None
        self.update()

    def set_cropping(self, on: bool) -> None:
        """A drag inside a frame draws a crop instead of a click marking it."""
        self._cropping = on
        self._crop_press = self._crop_rect = None
        self.update()

    def dragging(self) -> bool:
        return self._drag is not None

    def _frame_rect(self, rect_mm: QRectF) -> QRectF:
        s = self.px_per_mm()
        origin = self.sheet_rect().topLeft()
        return QRectF(origin.x() + rect_mm.x() * s, origin.y() + rect_mm.y() * s, rect_mm.width() * s, rect_mm.height() * s)

    def _frame_at(self, pos: QPointF) -> Optional[int]:
        return self._any_frame_at(pos) if self._picking or self._marking else None

    def _any_frame_at(self, pos: QPointF) -> Optional[int]:
        for index, rect_mm in self._frames:
            if self._frame_rect(rect_mm).contains(pos):
                return index
        return None

    def px_per_mm(self) -> float:
        if self._held_scale is not None:
            return self._held_scale
        w, h = self._paper
        avail_w = max(1.0, self.width() - 2 * _CANVAS_PAD)
        avail_h = max(1.0, self.height() - 2 * _CANVAS_PAD)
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
        corners, edges = self._handles()
        return hit_resize_handle(pos, corners) or hit_resize_handle(pos, edges)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(THEME.canvas_bg_dark_grey))
        rect = self.sheet_rect()
        if self._image is not None:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawImage(rect, self._image)
        if self._picking or self._marking:
            for index, rect_mm in self._frames:
                rect = self._frame_rect(rect_mm)
                if self._picking and index in self._left_out:
                    painter.fillRect(rect, with_alpha(THEME.mark_shadow, 170))
                    draw_mark_badge(painter, rect, check=False)
                if index == self._hover:
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.setPen(QPen(QColor(THEME.text_hint), 2))
                    painter.drawRect(rect)
        if self._crop_rect is not None:
            paint_pencil_rectangle(painter, self._crop_rect, 0, self.px_per_mm())
        corners, edges = self._handles()
        draw_resize_handles(painter, corners, edges)
        if self._drag is not None and self._readout:
            width = view_badge_width(painter, self._readout, dot=False)
            draw_view_badge(painter, self._readout, (self.width() - width) / 2, THEME.space_lg, width, dot=False)
        painter.end()

    def mousePressEvent(self, event) -> None:  # noqa: N802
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
        if event.button() == Qt.MouseButton.LeftButton and frame is not None:
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            if self._cropping:
                self._crop_press = (frame, event.position())
            else:
                self.frame_clicked.emit(frame)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        frame = self._any_frame_at(event.position()) if self._handle_at(event.position()) is None else None
        if event.button() != Qt.MouseButton.LeftButton or frame is None:
            super().mouseDoubleClickEvent(event)
            return
        event.accept()
        self.frame_opened.emit(frame)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        if self._crop_press is not None:
            self._drag_crop(pos)
            return
        if self._drag is None:
            handle = self._handle_at(pos)
            frame = None if handle is not None else self._frame_at(pos)
            if frame != self._hover:
                self._hover = frame
                self.update()
            if handle is not None:
                self.setCursor(resize_cursor(handle))
            elif frame is not None:
                self.setCursor(Qt.CursorShape.CrossCursor if self._cropping else Qt.CursorShape.PointingHandCursor)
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

    def _drag_crop(self, pos: QPointF) -> None:
        if self._crop_press is None:
            return
        frame, start = self._crop_press
        moved = max(abs(pos.x() - start.x()), abs(pos.y() - start.y()))
        window = next((self._frame_rect(rect) for index, rect in self._frames if index == frame), None)
        if window is None or (self._crop_rect is None and moved < _DRAG_PX):
            return
        self._crop_rect = QRectF(start, pos).normalized().intersected(window)
        self.update()

    def _release_crop(self) -> None:
        if self._crop_press is None:
            return
        frame, rect = self._crop_press[0], self._crop_rect
        self._crop_press = self._crop_rect = None
        self.update()
        if rect is None:
            self.frame_clicked.emit(frame)
            return
        s, origin = self.px_per_mm(), self.sheet_rect().topLeft()
        self.crop_dragged.emit(frame, QRectF((rect.x() - origin.x()) / s, (rect.y() - origin.y()) / s, rect.width() / s, rect.height() / s))

    def leaveEvent(self, event) -> None:  # noqa: N802
        if self._hover is not None:
            self._hover = None
            self.update()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._crop_press is not None:
            self._release_crop()
            return
        if self._drag is None:
            super().mouseReleaseEvent(event)
            return
        self._drag = None
        self._held_scale = None
        self._held_center = None
        self.paper_released.emit()
        self.update()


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
        self._prints = {self._hash(i): print_token(frame.config) for i, frame in enumerate(self._frames)}
        saved = load_marks(repo, self._prints) if repo is not None else {}
        self._marks: dict[int, SheetMark] = {i: saved[self._hash(i)] for i in range(len(self._frames)) if self._hash(i) in saved}
        self._saved_marks = dict(self._marks)
        self._windows: dict[int, Rect] = {}
        # (frame, its mark, whether it was left out) before the last click: a double-click takes the click back.
        self._before_click: Optional[tuple[int, Optional[SheetMark], bool]] = None

        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.timeout.connect(self._render)

        root = QHBoxLayout(self)
        root.setContentsMargins(THEME.space_2xl, THEME.space_2xl, THEME.space_2xl, THEME.space_2xl)
        root.setSpacing(THEME.space_2xl)

        left = QVBoxLayout()
        left.setSpacing(THEME.space_md)
        self.canvas = SheetCanvas()
        self.canvas.paper_dragged.connect(self._on_paper_dragged)
        self.canvas.paper_released.connect(self._on_paper_released)
        self.canvas.frame_clicked.connect(self._on_frame_clicked)
        self.canvas.crop_dragged.connect(self._on_crop_dragged)
        self.canvas.frame_opened.connect(self._open_frame)
        self.canvas.setToolTip(wrap_tooltip(tr("Double-click a frame to see it large and set its crop.")))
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
        root.addLayout(left, 1)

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
        panel.setFixedWidth(340)
        col = QVBoxLayout(panel)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(THEME.space_lg)

        self.format_btn = StepCombo.of(
            [fmt.value for fmt in _FORMATS],
            tr("Film format, read from the frames' Format metadata and the roll's Half Frame mode"),
        )
        self.format_btn.setCurrentIndex(_FORMATS.index(self._format))
        self.format_btn.currentIndexChanged.connect(self._on_format_changed)
        col.addLayout(field_row(tr("Film format"), self.format_btn))

        self.frame_size_btn = StepCombo.of(list(_FRAME_SIZES), tr("The 120 camera's frame size"))
        self.frame_size_btn.setCurrentIndex(_FRAME_SIZES.index(self._frame_size))
        self.frame_size_btn.currentIndexChanged.connect(self._on_frame_size_changed)
        self.frame_size_rail = SliderGroup(field_row(tr("Frame size"), self.frame_size_btn))
        col.addWidget(self.frame_size_rail)

        self.paper_btn = StepCombo.of(
            [paper.label for paper in ILFORD_PAPERS] + [tr("Custom")],
            tr("Ilford sheet size, or Custom for a size dragged or typed"),
        )
        # Custom names a dragged or typed size; it is shown, never picked or stepped to.
        self.paper_btn.set_item_enabled(_CUSTOM_PAPER, False)
        self.paper_btn.currentIndexChanged.connect(self._on_paper_choice)
        self.turn_btn = icon_button("ph.arrows-clockwise", tr("Turn the paper (swap width and height)"))
        self.turn_btn.clicked.connect(lambda: self._set_paper(self._paper[1], self._paper[0], snap=False))
        col.addLayout(field_row(tr("Paper"), self.paper_btn, self.turn_btn))

        self.width_slider = CompactSlider(tr("Width"), PAPER_MIN, PAPER_MAX, DEFAULT_PAPER.width, step=0.1, precision=10, unit=" mm")
        self.width_slider.setToolTip(tr("Paper width; drag the sheet's left or right edge to change it"))
        self.height_slider = CompactSlider(tr("Height"), PAPER_MIN, PAPER_MAX, DEFAULT_PAPER.height, step=0.1, precision=10, unit=" mm")
        self.height_slider.setToolTip(tr("Paper height; drag the sheet's top or bottom edge to change it"))
        for slider in (self.width_slider, self.height_slider):
            slider.valueChanged.connect(self._on_size_slider)
            # Return commits the size box instead of pressing Export.
            slider.spin.installEventFilter(self)
        col.addWidget(SliderGroup(self.width_slider, self.height_slider))

        self.dpi_btn = StepCombo.of(
            [str(dpi) for dpi in DPI_CHOICES],
            tr("Resolution of the exported sheet; the file prints at its true size at this DPI"),
        )
        self.dpi_btn.setCurrentIndex(DPI_CHOICES.index(self._dpi) if self._dpi in DPI_CHOICES else 1)
        self.dpi_btn.currentIndexChanged.connect(self._on_dpi_changed)
        col.addLayout(field_row(tr("DPI"), self.dpi_btn))

        self.order_btn = StepCombo.of(
            [tr(order) for order in _ORDERS],
            tr("Lay the frames out by file name, by the order they were taken, by roll and frame number, or by scene."),
        )
        self.order_btn.set_item_enabled(_BY_SCENE, self._has_scenes)
        if not self._has_scenes:
            self.order_btn.set_item_tooltip(_BY_SCENE, tr("No frame of this roll is in a scene"))
        self.order_btn.setCurrentIndex(self._order)
        self.order_btn.currentIndexChanged.connect(self._on_order_changed)
        col.addLayout(field_row(tr("Order"), self.order_btn))

        self.print_btn = StepCombo.of(
            list(_PRINTS),
            tr("Print each frame with its own edit, or print the whole roll at one exposure and grade as a straight proof."),
        )
        self.print_btn.currentIndexChanged.connect(lambda _index: self._apply_variant())
        col.addLayout(field_row(tr("Print"), self.print_btn))
        self.proof_label = hint_label()
        self.proof_label.setWordWrap(True)
        col.addWidget(self.proof_label)

        self.pick_btn = tool_toggle(
            "ph.x-circle",
            tr("Pick Frames"),
            tr("Show every frame, and click one to leave it out or put it back."),
        )
        self.pick_btn.toggled.connect(self._on_pick_toggled)
        self.mark_btn = clearable_tool_toggle(
            "ph.pencil",
            tr("Mark Frames"),
            tr("Mark the frames on the sheet with a grease pencil, as on a darkroom contact print."),
            tr("Clear every pencil mark on these frames"),
        )
        self.mark_btn.setEnabled(settings.pencil_marks)
        self.mark_btn.clear_btn.setVisible(bool(self._marks))
        self.mark_btn.toggled.connect(self._on_mark_toggled)
        self.mark_btn.clear_btn.clicked.connect(self._clear_marks)
        tools = QHBoxLayout()
        tools.setSpacing(THEME.space_md)
        tools.addWidget(self.pick_btn, 1)
        tools.addWidget(self.mark_btn, 1)
        col.addLayout(tools)
        self.symbol_btn = SegmentedChoice(
            (("", tr("Box")), ("", tr("Circle")), ("", tr("Cross")), ("", tr("Crop"))),
            tr("Click a frame to add or remove the mark. For a crop, drag inside the frame or double-click it."),
            data=(BOX, CIRCLE, CROSS, _CROP),
        )
        self.symbol_btn.currentChanged.connect(lambda _index: self._sync_crop_tool())
        self.symbol_rail = SliderGroup(self.symbol_btn)
        self.symbol_rail.setVisible(False)
        col.addWidget(self.symbol_rail)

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
            col.addLayout(row)
        self.pencil_btn = labeled_toggle(
            "ph.highlighter-circle",
            tr("Pencil Marks"),
            settings.pencil_marks,
            tr("Print the pencil marks on the sheet; off prints a clean sheet and keeps the marks"),
        )
        self.pencil_btn.toggled.connect(self._on_pencil_toggled)
        col.addWidget(self.pencil_btn)
        self.label_edit = QLineEdit()
        self.label_edit.setPlaceholderText(self._label_text)
        self.label_edit.setToolTip(
            wrap_tooltip(tr("Your own text for the roll label, or the roll name, film, camera and date when this is empty."))
        )
        self.label_edit.textChanged.connect(lambda _text: self._schedule_render())
        # Return commits the text instead of pressing Export.
        self.label_edit.installEventFilter(self)
        self.label_edit.setEnabled(settings.roll_label)
        col.addLayout(field_row(tr("Label text"), self.label_edit))

        self.summary_label = hint_label()
        self.summary_label.setWordWrap(True)
        col.addWidget(self.summary_label)
        self.folder_edit = QLineEdit(self._out_dir)
        self.folder_edit.setPlaceholderText(self._default_dir or tr("Uses export destination"))
        self.folder_edit.setToolTip(wrap_tooltip(tr("The folder for contact sheets, or the export folder when this is empty.")))
        self.folder_edit.installEventFilter(self)
        browse_btn = icon_button("ph.folder-open", tr("Choose contact sheet output folder"))
        browse_btn.clicked.connect(self._browse_folder)
        col.addLayout(field_row(tr("Folder"), self.folder_edit, browse_btn))
        col.addStretch()

        footer = QHBoxLayout()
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
        col.addLayout(footer)

        self.frame_size_rail.setVisible(self._format == SheetFormat.MEDIUM)
        combos = (self.format_btn, self.frame_size_btn, self.paper_btn, self.dpi_btn, self.order_btn, self.print_btn)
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

    def _hash(self, index: int) -> str:
        return str(self._frames[index].asset.get("hash", ""))

    def _on_pick_toggled(self, on: bool) -> None:
        self._before_click = None
        if on:
            self.mark_btn.setChecked(False)
        self._schedule_render()

    def _on_mark_toggled(self, on: bool) -> None:
        self._before_click = None
        if on:
            self.pick_btn.setChecked(False)
        self.symbol_rail.setVisible(on)
        self._sync_crop_tool()
        self._schedule_render()

    def _on_pencil_toggled(self, on: bool) -> None:
        if not on:
            self.mark_btn.setChecked(False)
        self.mark_btn.setEnabled(on)
        self._schedule_render()

    def _sync_crop_tool(self) -> None:
        self.canvas.set_cropping(self.mark_btn.isChecked() and self.symbol_btn.currentData() == _CROP)

    def _set_mark(self, index: int, mark: SheetMark) -> None:
        if mark:
            self._marks[index] = mark
        else:
            self._marks.pop(index, None)
        self.mark_btn.clear_btn.setVisible(bool(self._marks))
        self._schedule_render()

    def _mark_of(self, index: int) -> SheetMark:
        return self._marks.get(index) or SheetMark(seed=mark_seed(self._hash(index)))

    def _on_crop_dragged(self, index: int, rect: QRectF) -> None:
        # The first press of a double-click can move far enough to count as a drag.
        self._before_click = (index, self._marks.get(index), index in self._left_out)
        shape, window = self._tile_shapes[index], self._windows.get(index)
        if shape is None or window is None:
            return
        k = self._turns[index] if self.film_edges_btn.isChecked() else 0
        x, y, w, h = tile_rect(shape, k, window)
        edges = ((rect.left() - x) / w, (rect.top() - y) / h, (rect.right() - x) / w, (rect.bottom() - y) / h)
        crop = valid_crop(turn_edges(edges, -k))
        if crop is not None:
            self._set_mark(index, replace(self._mark_of(index), crop=crop))

    def _clear_marks(self) -> None:
        if confirm_action(self, tr("Clear Pencil Marks"), tr("Remove every pencil mark from these frames?"), tr("Clear")):
            self._marks.clear()
            # Every frame then differs, so the save also forgets crop lines that load_marks left out.
            self._saved_marks = dict.fromkeys(range(len(self._frames)), SheetMark())
            self.mark_btn.clear_btn.hide()
            self._schedule_render()

    def _save_marks(self) -> None:
        changed = {i for i in self._marks.keys() | self._saved_marks.keys() if self._marks.get(i) != self._saved_marks.get(i)}
        if self._repo is not None and changed:
            try:
                save_marks(self._repo, {self._hash(i): self._marks.get(i) for i in changed}, self._prints)
            except Exception:
                # done() saves, so an error here would keep the modal dialog open.
                logger.exception("Failed to save the contact sheet pencil marks")
                return
            self._saved_marks = dict(self._marks)

    def _undo_click(self, index: int) -> None:
        before, self._before_click = self._before_click, None
        if before is None or before[0] != index:
            return
        self._set_mark(index, before[1] or SheetMark())
        self._left_out = self._left_out | {index} if before[2] else self._left_out - {index}

    def _open_frame(self, index: int) -> None:
        self._undo_click(index)
        mark = self._mark_of(index)
        frame = (self._variant_frames[self._variant] or self._frames)[index]
        dialog = FrameCropDialog(frame.name, self._tiles[index], mark.crop, self, repo=self._repo, seed=mark.seed)
        source, generation = self._source, None

        def on_tile(ready: int, _index: int, tile, _rotation: Optional[int] = None) -> None:
            if ready == generation and tile is not None:
                dialog.set_tile(tile)

        if source is not None:
            source.tile_ready.connect(on_tile)
            generation = source.render_large(frame)
        try:
            accepted = dialog.exec() == QDialog.DialogCode.Accepted
        finally:
            if source is not None and generation is not None:
                source.tile_ready.disconnect(on_tile)
                source.cancel(generation)
        crop = dialog.crop()
        dialog.deleteLater()
        if accepted and crop != mark.crop:
            self._set_mark(index, replace(mark, crop=crop))
            if crop is not None:
                self.pencil_btn.setChecked(True)

    def _on_frame_clicked(self, index: int) -> None:
        self._before_click = (index, self._marks.get(index), index in self._left_out)
        if self.mark_btn.isChecked():
            tool = self.symbol_btn.currentData()
            mark = self._mark_of(index)
            self._set_mark(index, replace(mark, crop=None) if tool == _CROP else mark.toggled(tool))
            return
        self._left_out ^= {index}
        self._schedule_render()

    def _shown(self) -> list[int]:
        if self.pick_btn.isChecked():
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
            self._render_timer.start(_REPAINT_MS)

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
        sheet = ContactSheetService.render_sheet(
            plan, self._page, tiles, turns, px_per_mm, self.look(), draft=True, numbers=shown, marks=self._marks_for(shown)
        )
        sheet = np.ascontiguousarray(sheet)
        image = QImage(sheet.data, sheet.shape[1], sheet.shape[0], sheet.strides[0], QImage.Format.Format_RGB888).copy()
        image.setDevicePixelRatio(dpr)
        self.canvas.set_image(image)
        self._windows = {shown[slot]: window for slot, window in frame_windows(plan, self._page)} if plan.pages else {}
        frames = [(index, QRectF(*window)) for index, window in self._windows.items()]
        self.canvas.set_frames(frames, self._left_out, self.pick_btn.isChecked(), self.mark_btn.isChecked())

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
            # Each size draws every mark again, so a resize repaints once it pauses; the canvas scales the old image.
            self._render_timer.start(0 if self._plan is None else _REPAINT_MS)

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
        self._save_marks()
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
            self.pencil_btn.isChecked(),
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

    def _marks_for(self, indices: Sequence[int]) -> tuple[Optional[SheetMark], ...]:
        return tuple(self._marks.get(i) for i in indices) if self.pencil_btn.isChecked() else ()

    def marks(self) -> tuple[Optional[SheetMark], ...]:
        """Each kept frame's pencil mark, in sheet order; empty when Pencil Marks is off."""
        return self._marks_for(self.numbers())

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
