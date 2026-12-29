"""Modal pop-up: preview each frame of a strip, set a per-frame window and pick
which frames to scan.

Read after ``exec()`` via ``selected_frames()`` / ``frame_windows()`` /
``frame_offset()``.
"""

from negpy.kernel.system.i18n import tr

from collections.abc import Callable

import qtawesome as qta
from PyQt6.QtCore import Qt, QTimer, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QPixmap, QTransform
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLayout,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from negpy.kernel.system.text import count_of, plural
from negpy.desktop.converters import ImageConverter
from negpy.desktop.view.confirm import confirm_action
from negpy.desktop.view.styles.templates import (
    CARD_RAIL,
    COMPACT_BUTTON_HEIGHT,
    StatusStrip,
    compact_button,
    field_label,
    field_row,
    guide_button,
    header_row,
    hint_label,
    icon_button,
    icon_text,
    labeled_action,
    labeled_toggle,
    pin_dialog_default,
    section_subheader,
    tool_toggle,
    wrap_tooltip,
)
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.collapsible import headless_card
from negpy.desktop.view.widgets.dialog_geometry import remember_dialog_geometry
from negpy.desktop.view.widgets.scan_preview_common import RollPreviewSignalsMixin, preview_positive
from negpy.desktop.view.widgets.section_help_dialog import SectionHelpDialog, has_guide
from negpy.desktop.view.widgets.sliders import _RESET_HINT, BaseSlider, CompactSlider, PillSlider, align_slider_columns, slider_rows
from negpy.desktop.view.widgets.scan_window_label import ScanWindowLabel
from negpy.desktop.view.widgets.step_combo import StepCombo
from negpy.desktop.workers.scan_worker import RollPreviewRequest
from negpy.infrastructure.scanners.base import ScannerDevice
from negpy.infrastructure.scanners.params import clamp_frame_offset_mm
from negpy.infrastructure.scanners.roll import RollPreview, effective_pitch_mm
from negpy.infrastructure.scanners.settings import format_frame_spec

_GUIDE_KEY = "scan_strip"  # the <!-- panel: --> marker its ⓘ reads out of the user guide
# On a measured strip, a frame is held when it stops this far or more from the offset asked for.
_HELD_MM = 0.5
# 135 full frame. Delivery ends one pitch past the frame start, so an offset beyond
# (pitch - frame) discards that much picture off the frame tail.
_FRAME_LEN_MM = 36.0
_PREVIEW_FALLBACK_DPI = 500  # only when the device reports no DPI list at all
# How far a feeder moves a frame, and the span of any offset slider when the pitch is not known.
_MAX_FEEDER_OFFSET_MM = 10.0
_TILE_H = 140  # default tile height; width follows the device aspect
_TILE_H_MIN, _TILE_H_MAX = 90, 340  # what the size slider spans
_MAT = THEME.space_sm  # round a tile's picture; the mats of two tiles are the gap between them
_LINE = _MAT // 2  # the current frame's line, in the middle of the mat as on the Film Strip
_LINE_GAP = (_MAT - _LINE) // 2  # on each side of that line
_MIN_CELL_W = 120  # a frame number and its offset, side by side
_DEFAULT_COLS, _DEFAULT_ROWS = 4, 4  # tiles in view when the dialog first opens on a roll
_DEFAULT_CHROME_H = 104  # the default height's part above and below the grid
_VIEW_W, _VIEW_H_MAX = 372, 248  # the current frame's picture
# A measuring transport reports its frame count only as previews arrive, so ask for a roll's
# worth (80 half frames on a 40-exposure roll) and keep the tiles it answers with.
_DISCOVERY_SLOTS = 100
# Pause after an offset moves before its tiles are re-cut, so one drag makes one request.
_RECUT_DELAY_MS = 250

# A coolscan3 raster is portrait, with the feed axis vertical, so rotate each preview -90°
# and the frame reads landscape. QTransform().rotate(-90) maps a scan point (fx, fy) to
# display (fy, 1 - fx), pinned against Qt, so crop rects round-trip exactly and the
# feed-axis start lands on the display's LEFT edge. Tiles 1..N laid left to right then
# read continuously, like the physical strip. +90 mirrors the feed axis within each tile.
_DISPLAY_ROTATION_DEG = -90


def _frame_list(frames: list[int]) -> str:
    return format_frame_spec(frames).replace(",", ", ")


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))


def _order(a: float, b: float) -> tuple[float, float]:
    return (a, b) if a <= b else (b, a)


def _scan_to_display_rect(rect):
    """Scan-space window (fx, fy) → the rotated (landscape) display's coordinates."""
    sx1, sy1, sx2, sy2 = rect
    dx1, dx2 = _order(sy1, sy2)
    dy1, dy2 = _order(1 - sx1, 1 - sx2)
    return (_clamp01(dx1), _clamp01(dy1), _clamp01(dx2), _clamp01(dy2))


def _display_to_scan_rect(rect):
    """Rotated (landscape) display window → scan-space (what the backend crops with)."""
    dx1, dy1, dx2, dy2 = rect
    sx1, sx2 = _order(1 - dy1, 1 - dy2)
    sy1, sy2 = _order(dx1, dx2)
    return (_clamp01(sx1), _clamp01(sy1), _clamp01(sx2), _clamp01(sy2))


_OFFSET_TIP = tr("Moves every frame along the film to line it up with the pictures.")
_FEEDER_OFFSET_TIP = tr("Moves every frame forward along the film to line it up with the pictures, as this transport cannot back up.")
_DRIFT_TIP = tr("Adds progressively more (or less) offset per frame position, for a strip whose gaps creep.")
_FRAME_OFFSET_TIP = tr("Moves this frame alone, on top of the Offset and Drift of the whole strip.")
_SIZE_TIP = tr("Tile size: the grid reflows to fit the dialog.")


class _SizeSlider(PillSlider):
    """A PillSlider without the CompactSlider row round it: a press beside the handle steps it and a double-click on the handle resets it."""

    def __init__(self, default: int) -> None:
        super().__init__(default)
        self.stepPressed.connect(self._on_step)

    def _on_step(self, direction: int) -> None:
        count = 10 if QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier else 1
        self.setValue(self.value() + direction * count * self.singleStep())

    def mouseDoubleClickEvent(self, event) -> None:
        if self.resets_at(event.position().x()):
            self.setValue(self.default)
        else:
            self.mousePressEvent(event)


_DISCOVERY_EMPTY = tr("Finding the frames on the strip…")


class _Tile(QWidget):
    """One strip position in the grid: its picture, with its scan toggle and own offset under it."""

    picked = pyqtSignal(int)

    def __init__(self, frame: int, checked: bool, offset: float) -> None:
        super().__init__()
        self.frame = frame
        self.offset = offset  # this frame's own correction, mm
        self.previewed_offset: float | None = None  # offset the shown preview was scanned at
        self.held = False  # the transport held this frame short of the offset that the dialog asked for
        self.cut: Callable[[float], RollPreview | None] | None = None  # cuts the tile again from the strip pass

        self._mat = QFrame()
        self._mat.setObjectName("stripMat")
        self.label = ScanWindowLabel(editable=False)
        mat = QVBoxLayout(self._mat)
        mat.setContentsMargins(_LINE_GAP, _LINE_GAP, _LINE_GAP, _LINE_GAP)
        mat.addWidget(self.label)

        self.toggle = compact_button(tool_toggle("fa5s.check", str(frame), tr("Scan frame {frame}", frame=frame)))
        self.toggle.setAccessibleName(tr("Scan frame {frame}", frame=frame))
        self.toggle.setMinimumWidth(self.toggle.sizeHint().width())  # below it, the button drops its number
        self.toggle.setChecked(checked)
        self.toggle.toggled.connect(lambda on: self.label.set_dimmed(not on))
        self.label.set_dimmed(not checked)
        self.offset_value = QLabel()
        self.offset_value.setStyleSheet(f"color: {THEME.text_primary}; font-size: {THEME.font_size_small}px;")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._mat, 0, Qt.AlignmentFlag.AlignLeft)
        row = QHBoxLayout()
        row.setContentsMargins(_MAT, THEME.space_xs, _MAT, _MAT)
        row.setSpacing(THEME.space_md)
        row.addWidget(self.toggle)
        row.addWidget(self.offset_value)
        row.addStretch()
        layout.addLayout(row)
        self.set_offset(offset)
        self.set_current(False)

    def set_offset(self, offset: float) -> None:
        self.offset = offset
        self.offset_value.setText(tr("{value:+.1f} mm", value=offset))
        self.offset_value.setVisible(bool(offset))

    def set_current(self, current: bool) -> None:
        color = THEME.border_open if current else "transparent"
        self._mat.setStyleSheet(
            f"#stripMat {{ margin: {_LINE_GAP}px; border: {_LINE}px solid {color}; border-radius: {THEME.radius_md}px; }}"
        )

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.picked.emit(self.frame)


class _Grid(QScrollArea):
    """Reports its own resize, because a scroll bar that comes or goes changes the room for columns, and the
    keys that move through the frames."""

    resized = pyqtSignal()
    stepped = pyqtSignal(int)  # the key: an arrow, or Space

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.resized.emit()

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down, Qt.Key.Key_Space):
            self.stepped.emit(event.key())
        else:
            super().keyPressEvent(event)


class StripPreviewDialog(RollPreviewSignalsMixin, QDialog):
    """Preview each frame of a strip; set a per-frame window, offset and frame selection. The strip is on
    the left; the current frame is on the right, large, with the controls that act on it alone."""

    def __init__(
        self,
        controller,
        device: ScannerDevice,
        initial_windows=None,
        initial_selected=None,
        initial_offset: float = 0.0,
        initial_offset_modifier: float = 0.0,
        initial_frame_offsets: dict[int, float] | None = None,
        initial_tile_height: int = _TILE_H,
        film_format: str | None = None,
        film_type: str = "negative",
        parent=None,
        *,
        repo=None,
    ) -> None:
        super().__init__(parent)
        self._controller = controller
        self._repo = repo
        self._device = device
        self._film_format = film_format
        self._film_type = film_type
        self._caps = device.capabilities
        # A measured strip has no capacity: tiles grow from what the preview finds.
        self._requested: dict[int, float] = {}  # the offset asked for each frame in the last preview
        self._discovers = self._caps.adapter_frame_capacity is None and self._caps.roll_discovery
        # A measured strip arrives feed-axis-horizontal already, so only a portrait raster turns.
        self._rotation = 0 if self._discovers else _DISPLAY_ROTATION_DEG
        self._capacity = 0 if self._discovers else max(1, self._caps.adapter_frame_capacity or 1)
        # Landscape tile aspect (W/H) from the rotated raster: the feed axis (max_area_mm[1])
        # becomes horizontal. Every tile keeps this aspect; the size slider drives the height.
        mm = self._caps.max_area_mm
        self._tile_aspect = (mm[1] / mm[0]) if (mm and len(mm) > 1 and mm[0]) else 1.5
        self._previewing = False
        self._stopping = False  # Stop Preview was asked for and the transport has not answered
        self._detected_on_open = False
        # On a measured strip a moved offset re-cuts the tile from the strip pass, not slides its pixels.
        self._recutting = False
        self._recut = QTimer(self)
        self._recut.setSingleShot(True)
        self._recut.setInterval(_RECUT_DELAY_MS)
        self._recut.timeout.connect(self._recut_moved_tiles)
        self._failed_frames: list[int] = []
        self._scan_now = False  # set when the user chooses Scan over Apply Framing
        self._touched = False  # the user changed something that Cancel would lose
        self._initial_windows = initial_windows or {}
        self._initial_selected = tuple(initial_selected or ())
        self._initial_frame_offsets = dict(initial_frame_offsets or {})
        self._tile_h = max(_TILE_H_MIN, min(_TILE_H_MAX, int(initial_tile_height)))
        self._tiles: dict[int, _Tile] = {}
        self._current: int | None = None  # the frame that the frame card shows
        self._cols = 0
        self.setWindowTitle(tr("Strip Preview"))
        self.setModal(True)

        layout = QVBoxLayout(self)
        layout.setSpacing(THEME.space_lg)
        body = QHBoxLayout()
        body.setSpacing(THEME.space_xl)
        left = QVBoxLayout()
        left.addLayout(self._build_frames_row())
        left.addWidget(self._build_grid(), 1)
        body.addLayout(left, 1)
        side = QVBoxLayout()
        side.setSpacing(THEME.space_md)
        self.frame_card = self._build_frame_card()
        for card in (self.frame_card, self._build_strip_card(float(initial_offset), float(initial_offset_modifier))):
            align_slider_columns(card)
            card.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            side.addWidget(card)
        side.addStretch()
        body.addLayout(side)
        layout.addLayout(body, 1)
        layout.addLayout(self._build_footer())
        pin_dialog_default(None, scope=self)

        for frame in range(1, self._capacity + 1):
            self._ensure_tile(frame)
        for slider, changed in (
            (self.offset_slider, self._on_strip_offset_changed),
            (self.drift_slider, self._on_strip_offset_changed),
            (self.frame_offset_slider, self._on_frame_offset_changed),
        ):
            # Both: a typed or released value can arrive as a commit alone.
            slider.valueChanged.connect(changed)
            slider.valueCommitted.connect(changed)
        self._show_current()
        self._refresh_offset_indicators()
        self._update_ok_enabled()

        cols = min(self._capacity, 3) if 0 < self._capacity <= 6 else _DEFAULT_COLS
        rows = min(_DEFAULT_ROWS, -(-self._capacity // cols)) if self._capacity else _DEFAULT_ROWS
        tile_w, tile_h = self._cell_size()
        screen = self.screen()
        height = rows * tile_h + _DEFAULT_CHROME_H
        self.resize(cols * tile_w + self._beside_grid(), min(height, screen.availableGeometry().height() * 9 // 10) if screen else height)
        self._relayout(force=True)
        self._scroll.setFocus()

        self._connect_preview_signals()
        remember_dialog_geometry(self, repo, "strip_frames")

    # ── building ──────────────────────────────────────────────────────

    def _build_frames_row(self) -> QHBoxLayout:
        self.selection_label = QLabel()
        self.selection_label.setStyleSheet(f"color: {THEME.text_secondary}; font-size: {THEME.font_size_small}px;")
        self.select_all_btn = labeled_action("", tr("All"), tr("Scan every frame on the strip"))
        self.select_all_btn.clicked.connect(lambda: self._set_all_checked(True))
        self.select_none_btn = labeled_action("", tr("None"), tr("Turn every frame off"))
        self.select_none_btn.clicked.connect(lambda: self._set_all_checked(False))
        # Not "Clear All…": it clears crops, and it sits next to the selection buttons.
        self.clear_btn = labeled_action("", tr("Clear Crops"), tr("Remove every window (scan full frames)"))
        self.clear_btn.clicked.connect(self._on_clear_all)
        self.size_slider = _SizeSlider(_TILE_H)
        self.size_slider.setRange(_TILE_H_MIN, _TILE_H_MAX)
        self.size_slider.setSingleStep(10)
        self.size_slider.setPageStep(40)
        self.size_slider.setFixedWidth(120)
        self.size_slider.setValue(self._tile_h)
        self.size_slider.setToolTip(wrap_tooltip(_SIZE_TIP, _RESET_HINT))
        self.size_slider.setAccessibleName(tr("Size"))
        self.size_slider.valueChanged.connect(self._on_tile_size_changed)
        self.help_btn = guide_button(tr("Offset, Drift and cropping, in full"))
        self.help_btn.setVisible(has_guide(_GUIDE_KEY))
        self.help_btn.clicked.connect(lambda: SectionHelpDialog(_GUIDE_KEY, tr("Strip Preview"), self, repo=self._repo).exec())

        row = QHBoxLayout()
        row.setContentsMargins(_MAT, 0, _MAT, 0)
        row.setSpacing(THEME.space_md)
        header = section_subheader(tr("Frames"), top=1)
        header.setWordWrap(False)
        row.addWidget(header)
        row.addWidget(self.selection_label)
        for btn in (self.select_all_btn, self.select_none_btn, self.clear_btn):
            row.addWidget(compact_button(btn))
        row.addStretch()
        row.addWidget(field_label(tr("Size")))
        row.addWidget(self.size_slider)
        row.addWidget(self.help_btn)
        return row

    def _build_grid(self) -> _Grid:
        self._scroll = _Grid()
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setAccessibleName(tr("Frames"))
        self._scroll.resized.connect(self._relayout)
        self._scroll.stepped.connect(self._on_grid_key)
        container = QWidget()
        self._strip = QGridLayout(container)
        self._strip.setContentsMargins(0, 0, 0, 0)
        self._strip.setSpacing(0)
        self._empty_hint = QLabel(_DISCOVERY_EMPTY)
        self._empty_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_hint.setStyleSheet(f"color: {THEME.text_hint}; font-size: {THEME.font_size_base}px; padding: 48px;")
        self._scroll.setWidget(container)
        return self._scroll

    def _build_frame_card(self) -> QWidget:
        """The current frame, large, and what acts on it alone."""
        self.frame_title = section_subheader(tr("Frame"), top=1)
        self.prev_btn = icon_button("fa5s.chevron-left", tr("Previous Frame"))
        self.prev_btn.clicked.connect(lambda: self._step_frame(-1))
        self.next_btn = icon_button("fa5s.chevron-right", tr("Next Frame"))
        self.next_btn.clicked.connect(lambda: self._step_frame(1))
        head = header_row(self.frame_title, self.prev_btn, self.next_btn)
        head.setContentsMargins(0, 0, 0, 0)

        self.frame_view = ScanWindowLabel()
        self.frame_view.setFixedSize(_VIEW_W, min(_VIEW_H_MAX, round(_VIEW_W / self._tile_aspect)))
        self.frame_view.windowChanged.connect(self._on_crop_changed)

        span = self._measured_span()
        self.frame_offset_slider = CompactSlider(tr("Offset"), -span, span, 0.0, step=0.1, precision=10, unit=" mm")
        self.frame_offset_slider.setToolTip(_FRAME_OFFSET_TIP)

        self.frame_toggle = labeled_toggle("fa5s.check", tr("Scan This Frame"), True, tr("Include this frame in the scan"))
        self.frame_toggle.toggled.connect(self._on_frame_toggled)
        self.clear_crop_btn = labeled_action("fa5s.crop", tr("Clear Crop"), tr("Scan the whole frame instead"))
        self.clear_crop_btn.clicked.connect(self.frame_view.clear_window)
        self.preview_frame_btn = icon_button("fa5s.eye", tr("Preview This Frame: scan the preview of this frame again."))
        self.preview_frame_btn.clicked.connect(self._on_preview_current)
        self.preview_frame_btn.setVisible(not self._caps.strip_pass)
        actions = QHBoxLayout()
        actions.setSpacing(THEME.space_md)
        for btn in (self.frame_toggle, self.clear_crop_btn):
            btn.setMinimumWidth(btn.sizeHint().width())  # below it, a labeled button drops its text
            actions.addWidget(btn, 1)
        actions.addWidget(self.preview_frame_btn)
        return self._card(head, self.frame_view, self.frame_offset_slider, actions)

    def _build_strip_card(self, offset: float, drift: float) -> QWidget:
        """What moves or previews every frame."""
        # On a measured strip, a frame moves in the two directions by one frame or less, as in
        # Nikon Scan. The transport keeps each frame on the strip and gives the offset it used.
        # A feeder cannot move back. It gives black data after one pitch from the frame start.
        span = self._measured_span()
        low, high = (-span, span) if self._discovers else (0.0, _MAX_FEEDER_OFFSET_MM)
        self.offset_slider = CompactSlider(tr("Offset"), low, high, 0.0, step=0.1, precision=10, unit=" mm", value=offset)
        self.offset_slider.setToolTip(_OFFSET_TIP if self._discovers else _FEEDER_OFFSET_TIP)
        self.drift_slider = CompactSlider(tr("Drift"), -2.5, 2.5, 0.0, unit=tr(" mm/frame"), value=drift)
        self.drift_slider.setToolTip(_DRIFT_TIP)

        # A measured strip previews out of its own pass, whose resolution nothing chooses.
        self.preview_dpi_combo = StepCombo()
        for dpi in sorted(self._caps.supported_dpi) or [_PREVIEW_FALLBACK_DPI]:
            self.preview_dpi_combo.addItem(str(dpi), dpi)
        self.preview_dpi_combo.setCurrentIndex(0)  # lowest: fastest, framing only
        self.preview_dpi_combo.setToolTip(tr("Resolution used for the preview scans"))
        dpi_row = field_row(tr("Preview DPI"), self.preview_dpi_combo)
        self.preview_dpi_label = dpi_row.itemAt(0).widget()
        self.preview_dpi_label.setVisible(not self._discovers)
        self.preview_dpi_combo.setVisible(not self._discovers)
        if self._discovers:
            self.preview_all_btn = labeled_action("fa5s.eye", tr("Detect Frames"), tr("Find the frames on the strip and preview each one."))
        else:
            self.preview_all_btn = labeled_action(
                "fa5s.eye", tr("Preview All"), tr("Preview every frame position at the preview resolution.")
            )
        self.preview_all_btn.clicked.connect(self._on_preview_all)
        self.warning = hint_label("", "warning")
        self.warning.hide()
        return self._card(
            section_subheader(tr("Whole Strip"), top=1),
            slider_rows(self.offset_slider, self.drift_slider),
            *(() if self._discovers else (dpi_row,)),
            self.preview_all_btn,
            self.warning,
        )

    @staticmethod
    def _card(*items: QWidget | QLayout) -> QWidget:
        body = QWidget()
        body.setFixedWidth(_VIEW_W)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(THEME.space_md)
        for item in items:
            if isinstance(item, QLayout):
                layout.addLayout(item)
            else:
                layout.addWidget(item)
        return headless_card(body)

    def _build_footer(self) -> QHBoxLayout:
        # One reserved row: the pass that is running, or the message it left behind.
        self.status_strip = StatusStrip()
        self.cancel_btn = QPushButton(tr("Cancel"))
        self.cancel_btn.clicked.connect(self.reject)
        self.ok_btn = QPushButton(tr("Apply Framing"))
        self.ok_btn.setToolTip(tr("Keep this framing and selection, and return to the Scan panel"))
        self.ok_btn.clicked.connect(self.accept)
        self.scan_btn = QPushButton(qta.icon("fa5s.play", color=THEME.text_primary), icon_text(tr("Scan")))
        self.scan_btn.setToolTip(tr("Scan the frames that are on now, with the current settings"))
        self.scan_btn.clicked.connect(self._on_scan_clicked)
        row = QHBoxLayout()
        row.addWidget(self.status_strip, 1)
        row.addSpacing(THEME.space_2xl)
        for btn in (self.cancel_btn, self.ok_btn, self.scan_btn):
            row.addWidget(btn)
        return row

    def _ensure_tile(self, frame: int) -> _Tile:
        """The tile for a strip position, built and placed on first sight of it."""
        tile = self._tiles.get(frame)
        if tile is not None:
            return tile
        checked = (frame in self._initial_selected) if self._initial_selected else True
        tile = _Tile(frame, checked, self._initial_frame_offsets.get(frame, 0.0))
        tile.label.setFixedSize(*self._tile_size())
        window = self._initial_windows.get(frame)
        tile.label.set_window(self._to_display(window) if window else None)
        tile.picked.connect(self._on_tile_picked)
        tile.toggle.toggled.connect(lambda on, f=frame: self._on_tile_toggled(f, on))
        self._tiles[frame] = tile
        self._capacity = max(self._capacity, frame)
        self._empty_hint.setVisible(False)
        self._update_ok_enabled()
        self._relayout(force=True)
        if self._current is None:
            self._select(frame)
        else:
            self._sync_steps()
        return tile

    # ── grid ──────────────────────────────────────────────────────────

    def _beside_grid(self) -> int:
        """The width of the dialog that the grid does not get."""
        margins = self.layout().contentsMargins()
        bar = self._scroll.verticalScrollBar().sizeHint().width()
        return margins.left() + margins.right() + THEME.space_xl + _VIEW_W + 2 * CARD_RAIL + bar

    def _fitting_columns(self) -> int:
        """Tiles that fit across the strip area, at least one."""
        # Before show, the viewport has a Qt default width, so measure the dialog instead.
        width = self._scroll.viewport().width() if self.isVisible() else self.width() - self._beside_grid()
        return max(1, width // self._cell_size()[0])

    def _relayout(self, *, force: bool = False) -> None:
        """Re-place every tile at the current column count. A no-op while it has not changed."""
        cols = self._fitting_columns()
        if cols == self._cols and not force:
            return
        # Each column takes an equal part of the spare width; the row under the last one holds the grid at the top.
        for col in range(max(cols, self._cols)):
            self._strip.setColumnStretch(col, 1 if col < cols else 0)
        for row in range(self._strip.rowCount()):
            self._strip.setRowStretch(row, 0)
        self._cols = cols
        for frame, tile in sorted(self._tiles.items()):
            self._strip.removeWidget(tile)
            self._strip.addWidget(tile, (frame - 1) // cols, (frame - 1) % cols, Qt.AlignmentFlag.AlignLeft)
        # Remove first: re-adding a widget the grid holds leaves a second, stale item.
        self._strip.removeWidget(self._empty_hint)
        self._strip.addWidget(self._empty_hint, 0, 0, 1, cols)
        self._strip.setRowStretch(max(1, -(-self._capacity // cols)), 1)

    def showEvent(self, event) -> None:
        """Find the frames once, as the dialog opens: every per-frame control waits for a frame."""
        super().showEvent(event)
        self._relayout()
        if self._discovers and not self._detected_on_open:
            self._detected_on_open = True
            self._on_preview_all()

    def _cell_size(self) -> tuple[int, int]:
        """A whole tile: the picture in its mat, and the toggle under it."""
        w, h = self._tile_size()
        return max(w + 2 * _MAT, _MIN_CELL_W), h + 3 * _MAT + THEME.space_xs + COMPACT_BUTTON_HEIGHT

    # ── the current frame ─────────────────────────────────────────────

    def _tile_in_view(self) -> _Tile | None:
        return self._tiles.get(self._current) if self._current is not None else None

    def _end_edit(self) -> None:
        """Send an offset that still waits, while the frame it belongs to is current."""
        self.frame_offset_slider.spin.clearFocus()
        BaseSlider.end_gesture()

    def _on_tile_picked(self, frame: int) -> None:
        self._select(frame)
        self._scroll.setFocus()

    def _select(self, frame: int) -> None:
        if frame == self._current or frame not in self._tiles:
            return
        self._end_edit()
        before = self._tile_in_view()
        if before is not None:
            before.set_current(False)
        self._current = frame
        self._tiles[frame].set_current(True)
        self._scroll.ensureWidgetVisible(self._tiles[frame], 0, 0)
        self._show_current()

    def _step_frame(self, by: int) -> None:
        if self._current is not None:
            self._select(self._current + by)

    def _on_grid_key(self, key: int) -> None:
        tile = self._tile_in_view()
        if tile is None:
            return
        if key == Qt.Key.Key_Space:
            tile.toggle.toggle()
        else:
            self._step_frame({Qt.Key.Key_Left: -1, Qt.Key.Key_Right: 1, Qt.Key.Key_Up: -self._cols, Qt.Key.Key_Down: self._cols}[key])

    def _sync_steps(self) -> None:
        self.prev_btn.setEnabled(self._current is not None and self._current - 1 in self._tiles)
        self.next_btn.setEnabled(self._current is not None and self._current + 1 in self._tiles)

    def _show_current(self) -> None:
        """Load the current frame into its card."""
        tile = self._tile_in_view()
        self.frame_card.setEnabled(tile is not None)
        self._sync_steps()
        title = tr("Frame {frame}", frame=tile.frame) if tile is not None else tr("Frame")
        self.frame_title.setText(title.upper())
        for part in (self.frame_offset_slider.slider, self.frame_offset_slider.spin):
            part.setAccessibleName(f"{title} · {tr('Offset')}")
        self.frame_offset_slider.replace_value(tile.offset if tile is not None else 0.0)
        self.frame_toggle.setChecked(tile is not None and tile.toggle.isChecked())
        self._sync_view()

    def _sync_view(self) -> None:
        tile = self._tile_in_view()
        self.frame_view.show_same_as(tile.label if tile is not None else ScanWindowLabel(editable=False))
        self.clear_crop_btn.setEnabled(self.frame_view.scan_rect() is not None)

    def _on_crop_changed(self, rect) -> None:
        tile = self._tile_in_view()
        if tile is not None:
            self._touched = True
            tile.label.set_window(rect)
            self._sync_view()

    def _on_frame_offset_changed(self, value: float) -> None:
        tile = self._tile_in_view()
        if tile is not None:
            tile.set_offset(value)
            self._on_strip_offset_changed()

    def _on_frame_toggled(self, on: bool) -> None:
        tile = self._tile_in_view()
        if tile is not None:
            tile.toggle.setChecked(on)

    def _on_tile_toggled(self, frame: int, on: bool) -> None:
        self._touched = True
        if frame == self._current:
            self.frame_toggle.setChecked(on)
        self._refresh_offset_indicators()
        self._update_ok_enabled()

    def _tile_size(self) -> tuple[int, int]:
        return int(self._tile_h * self._tile_aspect), self._tile_h

    # ── result getters ────────────────────────────────────────────────

    def selected_frames(self) -> tuple[int, ...]:
        """Frames that are on, or the saved selection while there are no tiles."""
        if not self._tiles:
            return self._initial_selected
        return tuple(sorted(f for f, t in self._tiles.items() if t.toggle.isChecked()))

    def frame_windows(self) -> dict:
        """Per-frame crops. A frame with no tile keeps its saved crop."""
        merged = dict(self._initial_windows)
        for frame, tile in self._tiles.items():
            window = tile.label.scan_rect()
            if window is None:
                merged.pop(frame, None)
            else:
                merged[frame] = self._to_scan(window)
        return merged

    # Both rasters show the feed along display x and high sensor addresses at the top, so one
    # transform serves both.
    def _to_display(self, rect):
        return _scan_to_display_rect(rect)

    def _to_scan(self, rect):
        return _display_to_scan_rect(rect)

    def tile_height(self) -> int:
        return int(self.size_slider.value())

    def frame_offsets(self) -> dict[int, float]:
        """Non-zero per-frame corrections. A frame with no tile keeps its saved correction."""
        merged = dict(self._initial_frame_offsets)
        for frame, tile in self._tiles.items():
            if tile.offset:
                merged[frame] = tile.offset
            else:
                merged.pop(frame, None)
        return merged

    def frame_offset(self) -> float:
        return self.offset_slider.value()

    def frame_offset_modifier(self) -> float:
        return self.drift_slider.value()

    def _measured_span(self) -> float:
        """The span of an offset slider on a measured strip, in mm. This is one frame pitch."""
        return round(self._frame_pitch(), 1) or _MAX_FEEDER_OFFSET_MM

    def _frame_pitch(self) -> float:
        """Feed-axis frame pitch (mm) — the length a tile represents. 0.0 when unknown."""
        return effective_pitch_mm(self._caps)

    def _frame_delta(self, frame: int) -> float:
        """This frame's own correction. A slot with no tile yet contributes nothing."""
        tile = self._tiles.get(frame)
        return tile.offset if tile else self._initial_frame_offsets.get(frame, 0.0)

    def _raw_offset_for_frame(self, frame: int) -> float:
        return self.frame_offset() + (frame - 1) * self.frame_offset_modifier() + self._frame_delta(frame)

    def _offset_for_frame(self, frame: int) -> float:
        """Effective offset for a frame position: base + (N-1)·drift + the frame's own correction.

        A feeder is floored at 0 and held short of one pitch: it cannot back up, and the scan
        blacks out at the frame boundary. A measured strip re-addresses the frame instead, so
        its offset stands as asked, either way.
        """
        raw = self._raw_offset_for_frame(frame)
        return raw if self._discovers else clamp_frame_offset_mm(raw, self._frame_pitch())

    def scan_requested(self) -> bool:
        """True when the dialog was accepted via Scan (start now), not Apply Framing."""
        return self._scan_now

    # ── ui state ──────────────────────────────────────────────────────

    def _on_scan_clicked(self) -> None:
        self._scan_now = True
        self.accept()

    def reject(self) -> None:
        """Cancel, Esc and the window's close button. The first stops a pass in flight and keeps the frames in
        hand; a second one leaves, in case the transport never answers."""
        if self._previewing and not self._stopping:
            self._stopping = True
            self.stop_preview()
            return
        if self._touched and not confirm_action(
            self,
            tr("Strip Preview"),
            tr("Close without keeping your changes?"),
            tr("Discard Changes"),
            tr("Your changes to the offsets, crops and selected frames are lost."),
        ):
            return
        super().reject()

    def closeEvent(self, ev) -> None:
        # Past the mixin, which stops listening to the transport before reject() can keep the dialog open.
        QDialog.closeEvent(self, ev)

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and isinstance(field := self.focusWidget(), QAbstractSpinBox):
            field.clearFocus()  # Enter takes the typed offset; it must not start the scan
            return
        super().keyPressEvent(event)

    def _update_ok_enabled(self) -> None:
        picked = sum(1 for t in self._tiles.values() if t.toggle.isChecked())
        ready = bool(picked) and not self._previewing
        self.ok_btn.setEnabled(ready)
        self.scan_btn.setEnabled(ready)
        self.scan_btn.setText(icon_text(tr("Scan {value}", value=count_of(picked, "frame")) if picked else tr("Scan")))
        # The filled button and Enter follow the next step: preview the strip, then scan it.
        previewed = any(t.label.has_frame() for t in self._tiles.values())
        for btn, primary in ((self.preview_all_btn, not previewed), (self.scan_btn, previewed)):
            if btn.property("primary") != primary:
                btn.setProperty("primary", primary)
                btn.style().unpolish(btn)
                btn.style().polish(btn)
        target = self.preview_all_btn if not previewed else self.scan_btn if ready else self.ok_btn
        for btn in (self.preview_all_btn, self.scan_btn, self.ok_btn):
            btn.setDefault(btn is target)
        self.selection_label.setText(
            tr("{picked} of {value}", picked=picked, value=count_of(len(self._tiles), "frame")) if self._tiles else tr("none yet")
        )

    def _set_all_checked(self, checked: bool) -> None:
        for tile in self._tiles.values():
            tile.toggle.setChecked(checked)

    def _on_clear_all(self) -> None:
        for tile in self._tiles.values():
            if tile.label.scan_rect() is not None:
                self._touched = True
                tile.label.clear_window()
        self._sync_view()

    def _set_previewing(self, busy: bool) -> None:
        self._stopping = False
        self.preview_all_btn.setEnabled(not busy)
        self.preview_frame_btn.setEnabled(not busy)
        # Committing mid-pass would hand the batch a unit the preview still holds.
        self.cancel_btn.setText(tr("Stop Preview") if busy else tr("Cancel"))
        if busy:
            self.status_strip.start_progress(tr("Previewing… %p%"))
        else:
            self.status_strip.stop_progress()
        self._update_ok_enabled()

    def _on_tile_size_changed(self, value: int) -> None:
        """Resize every tile in place. The label letterboxes its kept pixmap, so nothing rescans."""
        self._tile_h = int(value)
        for tile in self._tiles.values():
            tile.label.setFixedSize(*self._tile_size())
        self._relayout(force=True)

    def _on_strip_offset_changed(self, _value: float = 0.0) -> None:
        self._touched = True
        self._refresh_offset_indicators()
        if self._discovers and self._tiles and self._cut_moved_tiles():
            self._recut.start()

    def _warn(self, text: str) -> None:
        self.warning.setText(text)
        # A wrapped label asks for one line, and the cards above it would give way for the rest.
        self.warning.setMinimumHeight(max(0, self.warning.heightForWidth(_VIEW_W)))
        self.warning.setVisible(bool(text))

    def _warn_held(self, frames: list[int]) -> None:
        self._warn(
            tr(
                "The scanner cannot move {value} {frames} that far. Change the offset or the drift.",
                value=plural(len(frames), "frame"),
                frames=_frame_list(frames),
            )
            if frames
            else ""
        )

    def _tile_coverage(self, tile: _Tile) -> tuple[float, float]:
        """Span a raster previewed at x occupies when the slider reads y: (x − y, 1 − y).
        Tile coords are the next scan's raster, so content slides left as the offset
        grows and every raster ends at the blackout boundary (a fixed film position).

        A measured strip re-addresses the whole frame instead of losing its tail, so its raster
        keeps full length and simply slides: the gap that opens at one edge is the film the next
        scan takes in.
        """
        pitch = self._frame_pitch()
        if self._discovers:
            y = (self._offset_for_frame(tile.frame) / pitch) if pitch else 0.0
            x = tile.previewed_offset or 0.0
            return (x - y, x - y + 1.0)
        y = (self._offset_for_frame(tile.frame) / pitch) if pitch else 0.0
        x = tile.previewed_offset or 0.0
        return (x - y, 1.0 - y)

    def _refresh_offset_indicators(self) -> None:
        if self._discovers:
            # A measured strip cuts the whole frame again, thus there is no line. Until the new
            # tile comes, the old tile moves with the slider.
            for tile in self._tiles.values():
                tile.label.set_offset_indicators([])
                if tile.label.has_frame():
                    tile.label.set_coverage(self._tile_coverage(tile))
            self._warn_held([frame for frame, tile in self._tiles.items() if tile.held and tile.toggle.isChecked()])
            self._sync_view()
            return
        pitch = self._frame_pitch()
        clamped: list[int] = []
        cut: list[tuple[int, float]] = []
        for tile in self._tiles.values():
            # The band is the absolute effective offset, from the RIGHT: film past the frame boundary
            # that the transport cannot deliver at this offset, because the scan blacks out one pitch
            # past every frame start. A frame floored at 0 by negative drift pins the line at the edge
            # so the slider visibly acts. Stale rasters re-place per _tile_coverage, so content slides
            # live while the band stays at the raster end.
            indicators: list[tuple[float, str]] = []
            if pitch:
                raw = self._raw_offset_for_frame(tile.frame)
                offset = self._offset_for_frame(tile.frame)
                on = tile.toggle.isChecked()
                if on and offset != raw:
                    clamped.append(tile.frame)
                loss = offset - (pitch - _FRAME_LEN_MM)
                if on and loss > 0.05:
                    cut.append((tile.frame, loss))
                if offset > 0 or raw < 0:
                    indicators.append((offset / pitch, "right"))
            tile.label.set_offset_indicators(indicators)
            if tile.label.has_frame():
                tile.label.set_coverage(self._tile_coverage(tile))
        self._warn_held(clamped)
        if cut and not clamped:
            self._warn(
                tr(
                    "Offset cuts up to {worst:.1f} mm off the end of {value} {frames}. Lower it, or feed the strip again.",
                    worst=max(loss for _, loss in cut),
                    value=plural(len(cut), "frame"),
                    frames=_frame_list([frame for frame, _ in cut]),
                )
            )
        self._sync_view()

    # ── preview flow (single-flight chain) ────────────────────────────

    def _preview_dpi(self) -> int:
        return int(self.preview_dpi_combo.currentData() or _PREVIEW_FALLBACK_DPI)

    def _on_preview_current(self) -> None:
        if self._current is not None:
            self._start_preview((self._current,))

    def _on_preview_all(self) -> None:
        if self._discovers:
            self._empty_hint.setText(_DISCOVERY_EMPTY)
        # A measured strip answers with the frames it found and ignores the rest.
        slots = _DISCOVERY_SLOTS if self._discovers else self._capacity
        self._start_preview(tuple(range(1, slots + 1)))

    def _preview_signal_pairs(self):
        return (*super()._preview_signal_pairs(), (self._controller.scan_strip_returned, self._on_strip_returned))

    @pyqtSlot(bool)
    def _on_strip_returned(self, loaded: bool) -> None:
        """The unit returned the strip by itself: drop what was measured on it, and measure again once it is in."""
        self._end_edit()
        self._recut.stop()
        self._initial_selected = ()
        self._initial_windows = {}
        self._initial_frame_offsets = {}
        if self._discovers:
            for tile in self._tiles.values():
                self._strip.removeWidget(tile)
                tile.deleteLater()
            self._tiles.clear()
            self._capacity = 0
            self._current = None
            self._empty_hint.setText(_DISCOVERY_EMPTY if loaded else tr("Insert the strip, then press Detect Frames."))
            self._empty_hint.setVisible(True)
            self._relayout(force=True)
            self._update_ok_enabled()
        else:
            for tile in self._tiles.values():
                tile.toggle.setChecked(True)
                tile.label.clear_window()
                tile.set_offset(0.0)
        self._show_current()
        self._refresh_offset_indicators()
        self._touched = False
        if loaded:
            self._on_preview_all()
            self.status_strip.set_message(tr("The scanner sat idle long enough to return the strip. Measuring it again…"))
        else:
            self.status_strip.set_message(tr("The scanner returned the strip while idle. Insert it again, then press Detect Frames."))

    def done(self, result: int) -> None:
        """Take an offset still in hand, and stop a pending re-cut: its timer holds this dialog."""
        self._end_edit()
        self._recut.stop()
        super().done(result)

    def _cut_moved_tiles(self) -> bool:
        """Cut the moved tiles again from the strip pass, without the worker. True if a moved tile needs a scan."""
        pitch = self._frame_pitch()
        if not pitch:
            return False
        scan = False
        for frame, tile in sorted(self._tiles.items()):
            asked = self._raw_offset_for_frame(frame) / pitch
            if abs(asked - (tile.previewed_offset or 0.0)) <= 1e-4:
                continue
            preview = tile.cut(asked) if tile.cut is not None else None
            if preview is None:
                scan = True
                continue
            self._requested[frame] = asked
            self._on_preview_ready(preview)
        return scan

    def _recut_moved_tiles(self) -> None:
        """Re-cut, from the strip pass, the tiles whose offset no longer matches their pixels."""
        if self._previewing:
            self._recut.start()
            return
        pitch = self._frame_pitch()
        if not pitch:
            return
        moved = tuple(
            frame
            for frame, tile in sorted(self._tiles.items())
            if abs(self._raw_offset_for_frame(frame) / pitch - (tile.previewed_offset or 0.0)) > 1e-4
        )
        if moved:
            self._start_preview(moved, message=tr("Re-cutting {value}…", value=count_of(len(moved), "frame")))

    def _start_preview(self, slots: tuple[int, ...], *, message: str | None = None) -> None:
        if self._previewing:
            return
        self._failed_frames = []
        pitch = self._frame_pitch()
        req = RollPreviewRequest(
            device=self._device,
            slots=slots,
            dpi=self._preview_dpi(),
            # Raw, not clamped: the session holds the transport's own limits and reports back the
            # offset it actually reached.
            offsets={f: (self._raw_offset_for_frame(f) / pitch if pitch else 0.0) for f in slots},
            film_format=self._film_format,
            film_type=self._film_type,
        )
        try:
            self._controller.start_roll_preview(req)
        except Exception as e:
            self.status_strip.set_message(tr("Scanner busy: {e}", e=e))
            return
        self._requested = dict(req.offsets)
        self._previewing = True
        self._recutting = message is not None
        self._set_previewing(True)
        if message is not None:
            self.status_strip.set_message(message)
        elif self._discovers and len(slots) > 1:
            # The slot count asked for is a roll's worth, not what the strip holds.
            self.status_strip.set_message(tr("Measuring the strip…"))
        else:
            self.status_strip.set_message(
                tr("Previewing frame {frame}…", frame=slots[0])
                if len(slots) == 1
                else tr("Previewing {value}…", value=count_of(len(slots), "frame"))
            )

    @pyqtSlot(object)
    def _on_preview_ready(self, preview) -> None:
        """One slot landed. Slot number and effective offset ride on the preview,
        so results need no in-flight bookkeeping and may arrive in any order."""
        tile = self._ensure_tile(preview.slot) if self._discovers else self._tiles.get(preview.slot)
        if tile is None:
            return
        if preview.error is not None:
            # One frame glitched, and the backend already retried it. The rest of the strip is still
            # coming.
            self._failed_frames.append(preview.slot)
            self.status_strip.set_message(tr("Frame {slot} failed. Continuing…", slot=preview.slot))
            return
        try:
            positive = preview_positive(preview.rgb, self._film_type)
            pixmap = QPixmap.fromImage(ImageConverter.to_qimage(positive))
            if self._rotation:
                pixmap = pixmap.transformed(QTransform().rotate(self._rotation))
        except Exception as e:
            self.status_strip.set_message(tr("Could not display frame {slot}: {e}", slot=preview.slot, e=e))
            return
        tile.previewed_offset = preview.offset
        tile.cut = preview.cut
        if self._discovers:
            # A measured strip cuts the whole frame at the offset that the dialog asked for, or
            # holds it at the limit. The tile is that frame, so it fills the window.
            asked = self._requested.get(preview.slot, preview.offset)
            tile.held = abs(asked - preview.offset) * self._frame_pitch() > _HELD_MM
            tile.previewed_offset = asked
        # Anchor the tile to the next scan: a current raster sits flush left and ends at the
        # blackout boundary, so tile fractions are exactly the window fractions the batch
        # applies to an offset scan.
        tile.label.set_frame(pixmap, self._tile_coverage(tile))
        self._refresh_offset_indicators()

    @pyqtSlot()
    def _on_preview_finished(self) -> None:
        self._previewing = False
        self._set_previewing(False)
        recut, self._recutting = self._recutting, False
        if self._discovers and not self._failed_frames and not recut:
            found = len(self._tiles)
            self.status_strip.set_message(
                tr("{value} detected. Check the framing before scanning.", value=count_of(found, "frame"))
                if found
                else tr("No frames were detected on the loaded film.")
            )
            return
        if self._failed_frames:
            failed = _frame_list(self._failed_frames)
            self.status_strip.set_message(
                tr("Preview done. Failed {value}: {failed}", value=plural(len(self._failed_frames), "frame"), failed=failed)
            )
        else:
            self.status_strip.set_message("")

    @pyqtSlot(str)
    def _on_error(self, msg) -> None:
        if not self._previewing:
            return
        self._previewing = False
        self._set_previewing(False)
        self.status_strip.set_message(tr("Preview failed: {msg}", msg=msg))

    @pyqtSlot()
    def _on_cancelled(self) -> None:
        if not self._previewing:
            return
        self._previewing = False
        self._set_previewing(False)
        self.status_strip.set_message(tr("Preview canceled"))
