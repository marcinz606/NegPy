from negpy.kernel.system.i18n import tr
from typing import TYPE_CHECKING, Any, Optional, Sequence, Tuple
import math
import sys
import numpy as np
from PyQt6.QtWidgets import QStackedLayout, QMenu, QWidget, QPinchGesture, QGestureEvent
from PyQt6.QtGui import QCursor, QImage, QMouseEvent, QNativeGestureEvent, QPainter, QColor, QWheelEvent
from PyQt6.QtCore import QEvent, QRectF, QSize, QTimer, pyqtSignal, Qt, QPointF
from negpy.desktop.session import ToolMode, AppState
from negpy.desktop.view.canvas.film_view import FilmView
from negpy.desktop.view.canvas.picture_place import PicturePlace
from negpy.services.rendering.sharp_view import SharpPart
from negpy.desktop.view.canvas.gpu_widget import GPUCanvasWidget
from negpy.desktop.view.canvas.hud import CanvasHud
from negpy.desktop.view.canvas.analysis_plate import AnalysisPlate
from negpy.desktop.view.canvas.navigator import CanvasNavigator, visible_part
from negpy.desktop.view.canvas.overlay import CanvasOverlay
from negpy.desktop.view.canvas.zoom_glide import ZoomGlide
from negpy.desktop.view.widgets.granular_settings_dialog import open_paste_dialog, open_sync_bounds_dialog
from negpy.infrastructure.gpu.device import GPUDevice
from negpy.infrastructure.gpu.resources import GPUTexture, UploadedPicture
from negpy.desktop.view.frame_merge_action import ACTION_IDS, LABELS, SCOPE_FRAME, merge_to_tiff, mergeable_in
from negpy.desktop.view.sidecar_action import LABEL as SIDECAR_LABEL, load_edit_from_sidecar
from negpy.desktop.view.shortcut_registry import display_key, label_with_shortcut
from negpy.desktop.view.styles.theme import THEME
from negpy.kernel.system.config import APP_CONFIG
from negpy.kernel.system.logging import get_logger

if TYPE_CHECKING:
    from negpy.desktop.controller import AppController

logger = get_logger(__name__)

# Inset of the navigator from the canvas corner.
_NAVIGATOR_INSET = THEME.space_xl
# Clear space kept around the frame at fit.
FIT_MARGIN = THEME.space_xl


# How far the wheel and a pinch go into a scan, in percent of its pixels, however small it is at fit.
ZOOM_MAX_PERCENT = 1600.0
_ROUNDED = 1.001  # past the limit by less is a rounded print


def clamp_canvas_zoom_level(zoom: float, zmax: Optional[float] = None) -> float:
    return max(APP_CONFIG.canvas_zoom_min, min(zoom, APP_CONFIG.canvas_zoom_max if zmax is None else zmax))


# One "notch" (typical mouse wheel) ≈ 120/8°; matches prior fixed 1.1 / 0.9 per notch.
WHEEL_ZOOM_NOTCH = 1.1
# Trackpad: map pixel delta to notch-equivalents (tuned for ~smooth steps).
_WHEEL_PIXELS_PER_NOTCH = 64.0
# How much of a pinch is one pixel of brush diameter, as a log scale ratio.
_PINCH_BRUSH_STEP = 0.06

_TOOL_CURSORS: dict[ToolMode, Qt.CursorShape] = {
    ToolMode.NONE: Qt.CursorShape.ArrowCursor,
    ToolMode.WB_PICK: Qt.CursorShape.PointingHandCursor,
    ToolMode.CROP_MANUAL: Qt.CursorShape.CrossCursor,
    ToolMode.DUST_PICK: Qt.CursorShape.BlankCursor,
    ToolMode.CLONE: Qt.CursorShape.BlankCursor,
    ToolMode.SCRATCH_LINE: Qt.CursorShape.CrossCursor,
    ToolMode.LOCAL_DRAW: Qt.CursorShape.CrossCursor,
    ToolMode.LOCAL_OVAL: Qt.CursorShape.CrossCursor,
    ToolMode.LOCAL_GRADIENT: Qt.CursorShape.CrossCursor,
    ToolMode.ANALYSIS_DRAW: Qt.CursorShape.CrossCursor,
    ToolMode.FILM_BASE: Qt.CursorShape.CrossCursor,
    ToolMode.DMIN_PICK: Qt.CursorShape.CrossCursor,
    ToolMode.DMAX_PICK: Qt.CursorShape.CrossCursor,
    ToolMode.STRAIGHTEN: Qt.CursorShape.CrossCursor,
    ToolMode.KEYSTONE_LINES: Qt.CursorShape.CrossCursor,
    ToolMode.ZONE_PLACE: Qt.CursorShape.CrossCursor,
}

_scratch_pen_cursor: Optional[QCursor] = None


def _cursor_for_tool(mode: ToolMode) -> QCursor | Qt.CursorShape:
    """Cursor for a tool mode. The scratch tool gets a pen-nib cursor so it's
    obvious the canvas is in click-points line-drawing mode (built lazily —
    QCursor pixmaps need a live QGuiApplication)."""
    if mode == ToolMode.SCRATCH_PICK:
        global _scratch_pen_cursor
        if _scratch_pen_cursor is None:
            import qtawesome as qta

            # Rotated 90°: the glyph's nib swings from bottom-left to top-left and the tail to
            # lower-right, so it reads like a normal pointer with the tip up-left.
            pix = qta.icon("np.pen-nib-fill", color="white", rotated=90).pixmap(18, 18)
            _scratch_pen_cursor = QCursor(pix, 2, 2)
        return _scratch_pen_cursor
    return _TOOL_CURSORS.get(mode, Qt.CursorShape.ArrowCursor)


# Do not apply more than this many notch-equivalents in a single event (huge flings).
_WHEEL_MAX_NOTCHES = 4.0


def wheel_notch_delta(event: QWheelEvent) -> float:
    """
    Signed "notch" count: >0 = zoom in, 0 = no vertical scroll intent.
    angleDelta preferred; pixelDelta when y-angle is 0. OS ``inverted`` honored.
    Result is negated at the end so a natural trackpad (scroll down) zooms in, matching photo viewers.
    """
    d = int(event.angleDelta().y())
    if d != 0:
        u = float(d) / 120.0
    else:
        pdy = int(event.pixelDelta().y())
        if pdy == 0:
            return 0.0
        u = float(pdy) / _WHEEL_PIXELS_PER_NOTCH
    if event.inverted():
        u = -u
    if u == 0.0:
        return 0.0
    c = _WHEEL_MAX_NOTCHES
    u = max(-c, min(c, u))
    return -u


def apply_wheel_zoom_notches(zoom: float, notch_u: float, zmax: Optional[float] = None) -> float:
    """Clamped zoom after one wheel event (notch_u from ``wheel_notch_delta``)."""
    return clamp_canvas_zoom_level(zoom * (WHEEL_ZOOM_NOTCH**notch_u), zmax)


class ImageCanvas(QWidget):
    """
    Main viewport container using QStackedLayout to layer GPU and UI overlays.
    """

    clicked = pyqtSignal(float, float)
    crop_rect_changed = pyqtSignal(float, float, float, float, bool)
    crop_rotation_changed = pyqtSignal(float, bool)
    crop_confirmed = pyqtSignal()
    analysis_rect_changed = pyqtSignal(float, float, float, float, bool)
    analysis_confirmed = pyqtSignal()
    zoom_changed = pyqtSignal(float)
    view_moved = pyqtSignal()  # zoom, pan or size
    cursor_position_changed = pyqtSignal(float, float)
    cursor_left_canvas = pyqtSignal()
    local_mask_created = pyqtSignal(str, list)
    scratch_completed = pyqtSignal(list)
    clone_stroke_completed = pyqtSignal(list)
    clone_source_picked = pyqtSignal(float, float)
    dust_exclusion_painted = pyqtSignal(list)
    straighten_completed = pyqtSignal(float)
    keystone_line_marked = pyqtSignal(str, float, float, float, float)
    proof_picked = pyqtSignal(int)
    proof_kept = pyqtSignal()
    zone_pin_moved = pyqtSignal(int, float, float, bool)
    zone_placement_confirmed = pyqtSignal()
    local_mask_selected = pyqtSignal(int)
    local_mask_edited = pyqtSignal(int, list)
    local_vertex_deleted = pyqtSignal(int, int)

    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self._controller: Optional["AppController"] = None
        # Carries the sub-pixel remainder of a pinch between its update events.
        self._pinch_accum = 0.0
        self.setMouseTracking(True)

        if sys.platform == "win32":
            self.setAttribute(Qt.WidgetAttribute.WA_NativeWindow)
            self.setAttribute(Qt.WidgetAttribute.WA_StaticContents, False)
            self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        else:
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

        self.zoom_level = 1.0
        self.pan_offset = QPointF(0, 0)
        self._zoom_glide = ZoomGlide(self)
        self._last_mouse_pos = QPointF(0, 0)
        self._is_panning = False
        self._space_pan_held = False
        self._bg_color = QColor(THEME.canvas_bg_black)
        self._last_buffer: Any = None
        self._bitmap_photo: Optional[str] = None  # content hash of the frame last given to the GPU canvas
        self._last_content_rect: Optional[Tuple[int, int, int, int]] = None
        self._preserved_edit_tex: Optional[Any] = None
        self._compare_awaiting_edit: bool = False
        self._gpu_hold_drawn: bool = False
        self._gpu_surface_latched: bool = False
        self._sharp_key: Optional[tuple] = None  # of the print the sharp parts lie on, as SharpViewer.print_key gives it
        self._sharp_made_for: Optional[tuple] = None  # another one while a new repair shows through them

        self.root_layout = QStackedLayout(self)
        self.root_layout.setStackingMode(QStackedLayout.StackingMode.StackAll)
        self.root_layout.setContentsMargins(0, 0, 0, 0)

        # Acceleration layer
        self.gpu_widget = GPUCanvasWidget(self)
        self.gpu_widget.fit_margin = FIT_MARGIN
        gpu = GPUDevice.get()
        if gpu.is_available:
            try:
                self.gpu_widget.initialize_gpu(gpu.device, gpu.adapter)
            except Exception as e:
                logger.error(f"Hardware viewport acceleration failed: {e}")
                self.state.gpu_viewport_failed = str(e) or type(e).__name__
        self.root_layout.addWidget(self.gpu_widget)

        # UI Overlay layer
        self.overlay = CanvasOverlay(state, self)
        self.overlay.fit_margin = FIT_MARGIN
        self.root_layout.addWidget(self.overlay)

        self.overlay.clicked.connect(self.clicked.emit)
        self.overlay.pan_requested.connect(self.pan_by_viewport_delta)
        self.overlay.crop_rect_changed.connect(self.crop_rect_changed.emit)
        self.overlay.crop_rotation_changed.connect(self.crop_rotation_changed.emit)
        self.overlay.crop_confirmed.connect(self.crop_confirmed.emit)
        self.overlay.analysis_rect_changed.connect(self.analysis_rect_changed.emit)
        self.overlay.analysis_confirmed.connect(self.analysis_confirmed.emit)
        self.overlay.cursor_moved.connect(self.cursor_position_changed.emit)
        self.overlay.cursor_left.connect(self.cursor_left_canvas.emit)
        self.overlay.local_mask_created.connect(self.local_mask_created.emit)
        self.overlay.scratch_completed.connect(self.scratch_completed.emit)
        self.overlay.clone_stroke_completed.connect(self.clone_stroke_completed.emit)
        self.overlay.clone_source_picked.connect(self.clone_source_picked.emit)
        self.overlay.dust_exclusion_painted.connect(self.dust_exclusion_painted.emit)
        self.overlay.heal_delete_requested.connect(self._delete_repair)
        self.overlay.straighten_completed.connect(self.straighten_completed.emit)
        self.overlay.keystone_line_marked.connect(self.keystone_line_marked.emit)
        self.proof_view = self.overlay.proof_view
        self.proof_view.picked.connect(self.proof_picked.emit)
        self.proof_view.view_changed.connect(self._on_proof_view_changed)
        self.proof_view.kept.connect(self.proof_kept.emit)
        self.overlay.zone_pin_moved.connect(self.zone_pin_moved.emit)
        self.overlay.zone_placement_confirmed.connect(self.zone_placement_confirmed.emit)
        self.overlay.local_mask_selected.connect(self.local_mask_selected.emit)
        self.overlay.local_mask_edited.connect(self.local_mask_edited.emit)
        self.overlay.local_vertex_deleted.connect(self.local_vertex_deleted.emit)
        self.overlay.zoom_toggle_requested.connect(self.toggle_zoom_at)

        # The window docks the info line below the canvas; parented here only until then.
        self.hud = CanvasHud(self)
        self.navigator = CanvasNavigator(self)
        self.navigator.center_requested.connect(self.center_on)
        self.analysis_plate = AnalysisPlate(self)

        self.grabGesture(Qt.GestureType.PinchGesture)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._layout_floating_widgets()
        self._sync_navigator()
        self.limit_zoom()
        # The fit scale moves with the viewport, so the true-zoom % readout must refresh.
        self.view_moved.emit()
        self.zoom_changed.emit(self.zoom_level)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.view_moved.emit()  # nothing is printed for a hidden canvas

    def _layout_floating_widgets(self) -> None:
        nav = self.navigator.sizeHint()
        self.navigator.setGeometry(
            self.width() - nav.width() - _NAVIGATOR_INSET, self.height() - nav.height() - _NAVIGATOR_INSET, nav.width(), nav.height()
        )
        plate = self.analysis_plate
        plate.move(_NAVIGATOR_INSET, self.height() - plate.height() - _NAVIGATOR_INSET)
        self._raise_floating_widgets()

    def _raise_floating_widgets(self) -> None:
        self.navigator.raise_()
        self.analysis_plate.raise_()

    def _raise_overlay(self) -> None:
        """The overlay above the picture, the floating widgets above both. Each raise repaints the canvas."""
        if self.children()[-3:] != [self.overlay, self.navigator, self.analysis_plate]:
            self.overlay.raise_()
            self._raise_floating_widgets()

    def set_tool_mode(self, mode: ToolMode) -> None:
        if self._is_panning or self._space_pan_held:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        else:
            self.setCursor(_cursor_for_tool(mode))
        self.overlay.set_tool_mode(mode)
        self._sync_gpu_compare(redraw=not self._compare_awaiting_edit)
        # The crop handles reach the corner the plate sits in.
        self.analysis_plate.set_blocked(mode == ToolMode.CROP_MANUAL)

    def clear_keystone_lines(self) -> None:
        self.overlay.clear_keystone_lines()

    def reset_tool_cursor(self) -> None:
        if self._is_panning or self._space_pan_held:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        else:
            self.setCursor(_cursor_for_tool(self.state.active_tool))

    def set_controller(self, controller: "AppController") -> None:
        self._controller = controller
        self.overlay.find_scratch = controller.find_scratch

    def set_zoom(self, zoom: float) -> None:
        """Sets zoom level directly (from toolbar)."""
        if not self.proof_view.isHidden():
            self.proof_view.zoom_at(zoom)
            return
        self._zoom_glide.stop()
        self.zoom_level = clamp_canvas_zoom_level(zoom, self._zoom_max())
        if self.zoom_level <= 1.0:
            self.pan_offset = QPointF(0, 0)
        self._sync_transform()

    def _image_dims(self) -> Optional[Tuple[int, int]]:
        """Current rendered image size as (width, height), or None if nothing is shown."""
        buf = self.state.canvas_value("base_positive")
        if buf is None:
            return None
        import numpy as np

        dims: Optional[Tuple[int, int]] = None
        if isinstance(buf, np.ndarray):
            dims = int(buf.shape[1]), int(buf.shape[0])
        elif isinstance(buf, GPUTexture):
            dims = int(buf.width), int(buf.height)
        if dims is None:
            return None
        turns = self.overlay._display_rotation % 4
        return (dims[1], dims[0]) if turns % 2 == 1 else dims

    def _fit_scale(self) -> Optional[float]:
        """Device-pixel scale the shader applies at zoom_level 1.0 — its fit ratio
        min(viewport / image). True pixel zoom = zoom_level * _fit_scale()."""
        dims = self._image_dims()
        if not dims:
            return None
        img_w, img_h = dims
        dpr = self.devicePixelRatioF()
        vw = max(1.0, self.width() * dpr)
        vh = max(1.0, self.height() * dpr)
        margin = 2.0 * FIT_MARGIN * dpr
        scale = 1.0
        if self.film is not None:
            fit_w, fit_h, _x, _y, pic_w, _h = self.film.placement
            scale, img_w, img_h = pic_w * self.film.covers[0] / max(1, img_w), fit_w, fit_h
        return scale * min(max(1.0, vw - margin) / max(1, img_w), max(1.0, vh - margin) / max(1, img_h))

    def _source_scale(self) -> float:
        """Rendered-buffer pixels per source pixel. Below 1 when the frame rendered
        against a downscaled preview, so zoom stays quoted in scan pixels whatever
        resolution the pipeline was handed."""
        long_edge = float(self.state.canvas_value("render_long_edge") or 0.0)
        source_edge = float(max(self.state.original_res or (0, 0)))
        if long_edge <= 0.0 or source_edge <= 0.0:
            return 1.0
        return long_edge / source_edge

    def _photo_scale(self) -> Optional[float]:
        """The screen's pixels, along an edge, that one of the scan covers at zoom_level 1.0. The small print and its
        border end on whole pixels of their own, a thousandth or two off, so it comes from where the photo is laid."""
        photo, source_edge = self._photo_on_canvas((1.0, 0.0, 0.0)), max(self.state.original_res or (0, 0))
        if photo is not None and source_edge:
            return max(photo[2:]) / source_edge
        fit = self._fit_scale()
        return fit * self._source_scale() if fit else None

    def _on_proof_view_changed(self) -> None:
        self._sync_navigator()
        self.zoom_changed.emit(self.zoom_level if self.proof_view.isHidden() else self.proof_view.zoom)

    def current_zoom_percent(self) -> int:
        """True pixel zoom percentage (100 = 1 source pixel : 1 device pixel)."""
        if not self.proof_view.isHidden():
            return int(round(self.proof_view.zoom * self.proof_view.fit_scale() * 100.0))
        return int(round(self.zoom_level * (self._photo_scale() or 1.0) * 100.0))

    def enlargement(self) -> float:
        """The pixels of the screen, along an edge, that one of the print covers."""
        return self.zoom_level * (self._fit_scale() or 1.0)

    def zoom_note(self, sharp_view: bool = True) -> str:
        """HUD qualifier for a view the preview cannot supply pixels for: inspecting at
        100% or closer while the frame rendered against a downscaled buffer. Empty on the GPU's
        print, where the sharp part of the view lands a moment later, unless `sharp_view` is off."""
        st = self.state
        whole = st.preview_raw is not None and max(st.preview_raw.shape[:2]) >= max(st.original_res)
        printed = isinstance(self._last_buffer, GPUTexture) and self.film is None
        sharpened = sharp_view and printed and st.gpu_enabled and not st.gpu_viewport_failed
        if sharpened or whole or self._source_scale() >= 1.0:
            return ""
        return tr("preview res") if self.current_zoom_percent() >= 100 else ""

    def fit_to_window(self) -> None:
        """Fit the image to the viewport (zoom_level 1.0 is the shader's fit); reset pan."""
        self.set_zoom(1.0)

    def _zoom_max(self) -> float:
        return max(APP_CONFIG.canvas_zoom_max, self._zoom_level_for_percent(ZOOM_MAX_PERCENT) or 0.0)

    def limit_zoom(self) -> None:
        """Back to the closest zoom, around the middle of the view. The zoom is a multiple of the fit view, and the limit
        counts the pixels of the scan, so a smaller scan, a crop or a larger window can leave the view past it."""
        shown, st = self.state.canvas_value, self.state
        if not (shown("render_identity") or shown("override_identity")) or not max(st.original_res or (0, 0)):
            return  # no print of the photo, or its scan is still being read
        zmax = self._zoom_max()
        if self._zoom_glide.zoom() > zmax * _ROUNDED:
            self._zoom_glide.stop()
            if self.zoom_level > zmax:
                self._commit_anchored_zoom(zmax, QPointF(self.width() / 2.0, self.height() / 2.0))

    def _zoom_level_for_percent(self, percent: float) -> Optional[float]:
        scale = self._photo_scale()
        return max(APP_CONFIG.canvas_zoom_min, percent / 100.0 / scale) if scale else None

    def zoom_to_percent(self, percent: float) -> None:
        """Set the true pixel zoom to ``percent`` (100 = 1 source pixel : 1 device pixel)."""
        if not self.proof_view.isHidden():
            self.proof_view.zoom_at(percent / 100.0 / self.proof_view.fit_scale())
            return
        zoom = self._zoom_level_for_percent(percent)
        if zoom is None:
            self.set_zoom(1.0)
            return
        self._zoom_glide.stop()
        self.zoom_level = zoom
        if self.zoom_level <= 1.0:
            self.pan_offset = QPointF(0, 0)
        self._sync_transform()

    def toggle_zoom_at(self, anchor: QPointF) -> None:
        """Double-click: back to fit, or from fit to 100% with the clicked spot kept under the cursor."""
        if abs(self.zoom_level - 1.0) > 1e-3:
            self.fit_to_window()
            return
        zoom = self._zoom_level_for_percent(100.0)
        if zoom is not None:
            self._commit_anchored_zoom(zoom, anchor)

    def center_on(self, nx: float, ny: float) -> None:
        """Pan so the buffer point (nx, ny) sits at the center of the unobstructed view."""
        view = self.overlay._view_rect
        if view.isEmpty():
            return
        if self.film is not None and self.state.active_tool != ToolMode.CROP_MANUAL:  # the map is still the print's
            x1, y1, x2, y2 = self.film.crop if self.film.paper is None else self.film.bounds()
            nx, ny = x1 + nx * (x2 - x1), y1 + ny * (y2 - y1)
        cx, cy = self.width() / 2.0, self.height() / 2.0
        self.pan_by_viewport_delta(cx - (view.x() + nx * view.width()), cy - (view.y() + ny * view.height()))

    def _navigator_image(self) -> Optional[QImage]:
        """The displayed frame on the CPU path; else the frame's film-strip thumbnail, cut out of
        any padding by the frame's shape. A GPU frame has no host copy, and an HQ readback costs far
        more than the map is worth. The thumbnail is the print, so Flat Scan and the Negative view show themselves."""
        if self.overlay._qimage is not None:
            return self.overlay._qimage
        if isinstance(self._last_buffer, UploadedPicture):
            return self.overlay._host_qimage()
        st = self.state
        if not 0 <= st.selected_file_idx < len(st.uploaded_files):
            return None
        from negpy.services.assets.thumbnails import asset_thumbnail_key

        icon = st.thumbnails.get(asset_thumbnail_key(st.uploaded_files[st.selected_file_idx]))
        dims = self.display_size()
        if icon is None or not dims:
            return None
        side = APP_CONFIG.thumbnail_size
        thumb = icon.pixmap(side, side).toImage()
        size = QSize(dims[0], dims[1]).scaled(thumb.size(), Qt.AspectRatioMode.KeepAspectRatio)
        w, h = max(1, size.width()), max(1, size.height())
        return thumb.copy((thumb.width() - w) // 2, (thumb.height() - h) // 2, w, h)

    def _sync_navigator(self) -> None:
        """Shown while part of the frame is off screen, in a view whose geometry the map shares."""
        if self.film is not None and self.state.active_tool != ToolMode.CROP_MANUAL:
            return  # a drag keeps the print's map until the print is back
        view = self.overlay._view_rect
        dims = self.display_size()
        visible = visible_part(view, QRectF(self.rect()))
        shown = (
            dims is not None
            and not visible.isEmpty()
            and (visible.width() < 0.995 or visible.height() < 0.995)
            and self.proof_view.isHidden()
            and not self.state.canvas_value("crop_preview_full")
        )
        if not shown:
            self.navigator.hide()
            return
        assert dims is not None
        self.navigator.set_view(self._navigator_image(), dims[0] / max(1, dims[1]), visible)
        if self.navigator.isHidden():
            self._layout_floating_widgets()
            self.navigator.show()
            self.navigator.wake()

    def refresh_navigator(self) -> None:
        """Redraw the zoom map: the thumbnail it may be drawn from has changed."""
        self._sync_navigator()

    def zoom_to_original(self) -> None:
        """Zoom to one source pixel per device pixel (100%). The preview is
        enlarged to get there, until the sharp part of the view lands on it."""
        self.zoom_to_percent(100.0)

    def set_monitor_profile(self, monitor_icc_bytes: Optional[bytes]) -> None:
        """Forward the detected monitor ICC profile to the GPU display path."""
        self.gpu_widget.set_monitor_profile(monitor_icc_bytes)

    def background_color(self) -> QColor:
        return self._bg_color

    def set_background_color(self, r: float, g: float, b: float) -> None:
        """Update canvas background color (0–1 linear values)."""
        hex_color = "#{:02x}{:02x}{:02x}".format(int(r * 255), int(g * 255), int(b * 255))
        self._bg_color = QColor(hex_color)
        self.gpu_widget.set_background_color(r, g, b)
        self.update()

    def paintEvent(self, event) -> None:
        """Draw background only if GPU is not active to prevent covering it."""
        if not self.gpu_widget.isVisible():
            painter = QPainter(self)
            painter.fillRect(event.rect(), self._bg_color)

    def _drop_preserved_edit(self, keep: Any = None) -> None:
        prev = self._preserved_edit_tex
        self._preserved_edit_tex = None
        if prev is not None and prev is not keep:
            if self.gpu_widget.current_texture_view is prev.view:
                self.gpu_widget.drop_texture()
            if self.overlay._gpu_texture is prev:
                self.overlay.drop_gpu_texture()
            if self._last_buffer is prev:
                self._last_buffer = None
            prev.destroy()

    def _reset_compare_surface(self) -> None:
        """No baseline is on the GPU surface, and the buffer holds the edit."""
        self._compare_awaiting_edit = False
        self._gpu_hold_drawn = False
        self._gpu_surface_latched = False

    def clear(self) -> None:
        """Total viewport reset."""
        self._sharp_key = None
        self._zoom_glide.stop()
        self.zoom_level = 1.0
        self.pan_offset = QPointF(0, 0)
        self._last_buffer = None
        self._last_content_rect = None
        self._reset_compare_surface()
        self._set_film(None)
        self.gpu_widget.clear()
        self.overlay.on_file_changed()
        self.overlay.update_buffer(None, "sRGB", None)
        self._drop_preserved_edit()
        self.navigator.hide()

    def release_gpu_texture(self, for_good: bool = False) -> None:
        """Drop the displayed texture before the engine frees its pool.

        The canvas samples pooled stage textures directly, so a frame drawn after the
        pool is freed fails validation. Zoom and pan survive. The canvas's own upload is in no pool, and stays,
        except where the device failed or goes too (`for_good`).
        """
        if isinstance(self._last_buffer, UploadedPicture) and not for_good:
            return
        self._last_buffer = None
        self._sharp_key = None
        self._reset_compare_surface()
        self._set_film(None)
        self.gpu_widget.clear()
        self.overlay.drop_gpu_texture()
        self._drop_preserved_edit()

    def content_rect(self) -> Optional[Tuple[int, int, int, int]]:
        """Image content rect (off_x, off_y, w, h) inside the displayed buffer; None = no borders."""
        return self.overlay._content_rect

    def display_size(self) -> Optional[Tuple[int, int]]:
        """(w, h) of the displayed buffer (borders included), or None."""
        import numpy as np

        buf = self._last_buffer
        if isinstance(buf, GPUTexture):
            use_gpu = self.state.gpu_enabled and not self.state.gpu_viewport_failed
            rot = (self.gpu_widget.display_rotation if use_gpu else self.overlay._display_rotation) % 4
            return (buf.height, buf.width) if rot % 2 == 1 else (buf.width, buf.height)
        if isinstance(buf, np.ndarray):
            return (buf.shape[1], buf.shape[0])
        return None

    def get_pixel_rgb(self, nx: float, ny: float) -> Optional[Tuple[float, float, float]]:
        """Returns the displayed sRGB triplet in 0..1 at content-normalized coords, or None."""
        import numpy as np

        buf = self._last_buffer
        if buf is None or self._compare_awaiting_edit:
            return None
        rect = self.content_rect()

        def _xy(w: int, h: int) -> Tuple[int, int]:
            if rect is not None:
                off_x, off_y, cw, ch = rect
                fx, fy = off_x + nx * cw, off_y + ny * ch
            else:
                fx, fy = nx * w, ny * h
            return int(max(0, min(w - 1, fx))), int(max(0, min(h - 1, fy)))

        if isinstance(buf, GPUTexture):
            use_gpu = self.state.gpu_enabled and not self.state.gpu_viewport_failed
            rot = (self.gpu_widget.display_rotation if use_gpu else self.overlay._gpu_display_rotation) % 4
            flip_h = self.gpu_widget.display_flip_h if use_gpu else self.overlay._gpu_display_flip_h
            dw, dh = (buf.height, buf.width) if rot % 2 == 1 else (buf.width, buf.height)
            x, y = _xy(dw, dh)
            if flip_h:
                x = dw - 1 - x
            for _ in range((-rot) % 4):
                x, y, dw, dh = y, dw - 1 - x, dh, dw
            try:
                arr = buf.readback_region(x, y, 1, 1)
            except Exception:
                return None
            rgb = np.asarray(arr, dtype=np.float32)[0, :, :3]
            if use_gpu and self.film is not None:
                rgb = self.film.vignetted(rgb, np.array([nx]), np.array([ny]))
            return (float(rgb[0, 0]), float(rgb[0, 1]), float(rgb[0, 2]))
        if isinstance(buf, np.ndarray):
            h, w = buf.shape[:2]
            x, y = _xy(w, h)
            px = buf[y, x]
            scale = 1.0 / 255.0 if buf.dtype == np.uint8 else 1.0
            px = np.atleast_1d(px)
            if px.shape[0] == 1:
                v = float(px[0]) * scale
                return (v, v, v)
            return (float(px[0]) * scale, float(px[1]) * scale, float(px[2]) * scale)
        return None

    @staticmethod
    def _scale_from_native_zoom_value(v: float) -> float | None:
        """Map QNativeGestureEvent (Zoom) ``value`` to a multiplicative scale step."""
        v = float(v)
        if not math.isfinite(v) or abs(v) < 1e-9:
            return None
        if abs(1.0 - v) < 0.15:  # ~0.85–1.15, treat as a direct factor
            k = v
        elif -0.5 < v < 0.5:  # small per-frame delta
            k = 1.0 + v
        else:
            k = 1.0 + v
        if not math.isfinite(k) or k < 0.1:
            return None
        return min(k, 4.0) if k > 1.0 else max(k, 0.25)  # single-event factor bounds

    def _commit_anchored_zoom(self, new_zoom: float, anchor: QPointF) -> None:
        """Applies a zoom level with pan adjusted so `anchor` stays under the same image point."""
        old_zoom = self.zoom_level
        if new_zoom == old_zoom:
            return
        if new_zoom > 1.0 and old_zoom > 0:
            self.pan_offset = self.anchored_pan(self.pan_offset, new_zoom / old_zoom, anchor)
        self.zoom_level = new_zoom
        if self.zoom_level <= 1.0:
            self.pan_offset = QPointF(0, 0)
        self._sync_transform()

    def anchored_pan(self, pan: QPointF, k: float, anchor: QPointF) -> QPointF:
        """`pan` after a zoom by `k` that leaves what lies under `anchor` there."""
        dx = anchor.x() / max(1, self.width()) - 0.5
        dy = anchor.y() / max(1, self.height()) - 0.5
        return QPointF(pan.x() * k - dx * (k - 1.0), pan.y() * k - dy * (k - 1.0))

    def _apply_scale_at(self, scale_k: float, anchor: QPointF) -> bool:
        """
        Multiplies current zoom by ``scale_k`` (e.g. pinch), clamped. Returns True if the view changed.
        """
        if not math.isfinite(scale_k) or scale_k <= 0.0 or abs(scale_k - 1.0) < 1e-6:
            return False
        if not self.proof_view.isHidden():
            self.proof_view.zoom_at(self.proof_view.zoom * scale_k, anchor)
            return True
        zmin = APP_CONFIG.canvas_zoom_min
        old = self.zoom_level
        zmax = max(self._zoom_max(), old)  # from past it the view comes back step by step
        if (old >= zmax and scale_k > 1.0) or (old <= zmin and scale_k < 1.0):
            return False
        new = clamp_canvas_zoom_level(old * scale_k, zmax)
        if new == old:
            return False
        self._commit_anchored_zoom(new, anchor)
        return True

    def event(self, e: QEvent) -> bool:
        t = e.type()
        if t == QEvent.Type.DevicePixelRatioChange:
            QTimer.singleShot(0, self.view_moved.emit)  # once the canvas inside has its new size
        if t == QEvent.Type.Gesture and isinstance(e, QGestureEvent):
            if self._try_pinch_gesture(e):
                return True
        if t == QEvent.Type.NativeGesture and isinstance(e, QNativeGestureEvent):
            if self._try_native_pinch_zoom(e):
                return True
        return super().event(e)

    def _pinch_sizes_brush(self) -> bool:
        """A live brush takes the pinch. The wheel still zooms in that state, so no context
        is left without a zoom route."""
        if self.state.active_tool in (ToolMode.DUST_PICK, ToolMode.SCRATCH_PICK, ToolMode.CLONE):
            return True
        return bool(self.state.config.retouch.dust_remove and self.state.right_click_excludes)

    def _pinch_brush_step(self, k: float) -> None:
        """A pinch reports a scale factor per event; hold the fraction back until it is worth
        a whole pixel of diameter, or a slow pinch would never move the brush."""
        if not math.isfinite(k) or k <= 0.0:
            return
        self._pinch_accum += math.log(k) / _PINCH_BRUSH_STEP
        steps = int(self._pinch_accum)
        if steps:
            self._pinch_accum -= steps
            self._adjust_brush_size(float(steps))

    def _adjust_brush_size(self, notches: float) -> None:
        if self._controller is not None:
            self._controller.adjust_brush_size(notches)

    def _try_pinch_gesture(self, ev: QGestureEvent) -> bool:
        g = ev.gesture(Qt.GestureType.PinchGesture)
        if g is None or not isinstance(g, QPinchGesture):
            return False
        st = g.state()
        if st in (Qt.GestureState.GestureFinished, Qt.GestureState.GestureCanceled):
            ev.setAccepted(g, True)
            return True
        if st == Qt.GestureState.GestureStarted:
            self._pinch_accum = 0.0
            ev.setAccepted(g, True)
            return True
        if st != Qt.GestureState.GestureUpdated:
            return False
        k = float(g.lastScaleFactor())
        if not math.isfinite(k) or k <= 0.0 or abs(k - 1.0) < 1e-6:
            ev.setAccepted(g, True)
            return True
        if self._pinch_sizes_brush():
            self._pinch_brush_step(k)
            ev.setAccepted(g, True)
            return True
        # A touch pinch reports its center in screen coordinates. The macOS trackpad
        # recognizer reports the pointer in widget coordinates, frozen at the gesture start;
        # the live pointer anchors while it is over the canvas, else that frozen center.
        if sys.platform == "darwin":
            anchor = self.mapFromGlobal(QCursor.pos().toPointF())
            if not QRectF(self.rect()).contains(anchor):
                anchor = g.centerPoint()
        else:
            anchor = self.mapFromGlobal(g.centerPoint())
        if self._apply_scale_at(k, anchor):
            ev.setAccepted(g, True)
            return True
        ev.setAccepted(g, True)
        return True

    def _try_native_pinch_zoom(self, n: QNativeGestureEvent) -> bool:
        if n.gestureType() != Qt.NativeGestureType.ZoomNativeGesture:
            return False
        if n.isBeginEvent() or n.isEndEvent():
            self._pinch_accum = 0.0
            n.accept()
            return True
        n.accept()
        if not n.isUpdateEvent():
            return True
        k = self._scale_from_native_zoom_value(n.value())
        if k is not None and abs(k - 1.0) >= 1e-6:
            if self._pinch_sizes_brush():
                self._pinch_brush_step(k)
            else:
                self._apply_scale_at(k, n.position())
        return True

    def wheelEvent(self, event: QWheelEvent) -> None:
        """Handles zooming anchored on the mouse cursor position."""
        u = wheel_notch_delta(event)
        if u == 0.0:
            event.ignore()
            return

        # User preference: reverse scroll-to-zoom direction (set in Customize Shortcuts).
        if getattr(self.state, "invert_zoom_scroll", False):
            u = -u

        # Alt is the brush-size modifier the keyboard already uses (Alt+M), so it sizes the
        # brush here too and the plain wheel keeps zooming everywhere. Downstream of the
        # inversion, so one scroll direction means "more" for both.
        if event.modifiers() & Qt.KeyboardModifier.AltModifier:
            self._adjust_brush_size(u)
            event.accept()
            return

        if not self.proof_view.isHidden():
            self.proof_view.zoom_at(apply_wheel_zoom_notches(self.proof_view.zoom, u), event.position())
            event.accept()
            return

        zmin = APP_CONFIG.canvas_zoom_min
        old_zoom = self._zoom_glide.zoom()
        zmax = max(self._zoom_max(), old_zoom)  # from past it the view comes back step by step
        if (old_zoom >= zmax and u > 0.0) or (old_zoom <= zmin and u < 0.0):
            event.accept()
            return

        new_zoom = apply_wheel_zoom_notches(old_zoom, u, zmax)
        if new_zoom == old_zoom:
            event.accept()
            return

        if self._zoom_glide.takes(event):
            self._zoom_glide.to(new_zoom, event.position())
        else:
            self._zoom_glide.stop()
            self._commit_anchored_zoom(new_zoom, event.position())
        event.accept()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.MiddleButton or (
            event.button() == Qt.MouseButton.LeftButton
            and self.zoom_level > 1.0
            and (self.state.active_tool == ToolMode.NONE or self._space_pan_held)
        ):
            self._is_panning = True
            self._last_mouse_pos = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._is_panning:
            delta = event.position() - self._last_mouse_pos
            self._last_mouse_pos = event.position()
            self.pan_by_viewport_delta(delta.x(), delta.y())
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def pan_by_viewport_delta(self, dx: float, dy: float) -> None:
        if self.width() <= 0 or self.height() <= 0:
            return
        self.pan_offset += QPointF(dx / self.width(), dy / self.height())
        self._sync_transform()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._is_panning:
            self._is_panning = False
            self.reset_tool_cursor()
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def set_space_pan_held(self, held: bool) -> None:
        if self._space_pan_held == held:
            return
        self._space_pan_held = held
        self.reset_tool_cursor()
        self.overlay.sync_retouch_hover()

    def _sync_transform(self) -> None:
        """Propagates zoom/pan to sub-widgets."""
        self.gpu_widget.set_transform(self.zoom_level, self.pan_offset.x(), self.pan_offset.y())
        self.overlay.set_transform(self.zoom_level, self.pan_offset.x(), self.pan_offset.y())
        self._sync_navigator()
        self.view_moved.emit()  # first: what the zoom readout says depends on it
        self.zoom_changed.emit(self.zoom_level)
        self.update()

    def canvas_pixels(self) -> Tuple[int, int]:
        size = getattr(self.gpu_widget.canvas, "get_physical_size", None)
        if size is not None:
            return size()
        dpr = self.devicePixelRatioF()
        return round(self.width() * dpr), round(self.height() * dpr)

    def _photo_on_canvas(self, view: Tuple[float, float, float]) -> Optional[Tuple[float, float, float, float]]:
        """Where the whole photo would lie on the canvas at `view` (zoom, pan_x, pan_y), from where its crop does (x, y,
        w, h), or None without a print."""
        place, picture = self.gpu_widget.place, self.gpu_widget.picture_on_canvas(*self.canvas_pixels(), view)
        if place is None or picture is None:
            return None
        x, y, w, h = picture
        (pw, ph), (rx, ry, rw, rh), (cx, cy, cw, ch) = place.size, place.rect, place.frame_crop
        full_w, full_h = rw / pw * w / cw, rh / ph * h / ch
        return x + rx / pw * w - cx * full_w, y + ry / ph * h - cy * full_h, full_w, full_h

    def part_in_view(self, frame: Tuple[int, int]) -> Optional[Tuple[Tuple[float, float, float, float], float]]:
        """The part of the turned photo on the canvas (left, top, right, bottom, 0..1), and its screen pixels per pixel
        of `frame`, the size of that photo (width, height). None where the canvas shows something else than its print.
        While the zoom glides, those of its end."""
        photo = self._photo_on_canvas(self._zoom_glide.end())
        if photo is None or not self.proof_view.isHidden():
            return None
        left, top, full_w, full_h = photo
        ww, wh = self.canvas_pixels()
        x1, y1, x2, y2 = self.crop_in_photo()
        view = max(x1, -left / full_w), max(y1, -top / full_h), min(x2, (ww - left) / full_w), min(y2, (wh - top) / full_h)
        if view[0] >= view[2] or view[1] >= view[3]:
            return None
        return view, full_w / frame[0]

    def crop_in_photo(self) -> Tuple[float, float, float, float]:
        """The crop of the print on the canvas (left, top, right, bottom of the turned photo, 0..1)."""
        x, y, w, h = self.gpu_widget.place.frame_crop if self.gpu_widget.place is not None else (0.0, 0.0, 1.0, 1.0)
        return x, y, x + w, y + h

    def has_sharp(self, edit: bool, before: bool) -> bool:
        return self.gpu_widget.has_sharp(edit, before)

    def show_sharp(self, parts: Sequence[Tuple[Optional[SharpPart], Optional[SharpPart]]], key: tuple) -> None:
        """Lay sharp prints of parts of the photo over the soft ones: of the edit `key`, and of the other print of a
        comparison."""
        place = self.gpu_widget.place
        if place is None:
            return
        (pw, ph), (rx, ry, rw, rh), (cx, cy, cw, ch) = place.size, place.rect, place.frame_crop
        placed: Tuple[list, list] = [], []
        for pair in parts:
            for part, side in zip(pair, placed):
                if part is None:
                    continue
                (fw, fh), (x, y, w, h) = part.frame, part.rect
                left, top = (rx + (x / fw - cx) / cw * rw) / pw, (ry + (y / fh - cy) / ch * rh) / ph
                side.append((part.texture, (left, top, w / fw / cw * rw / pw, h / fh / ch * rh / ph), part.cut, part.scale >= 1.0))
        self._sharp_key = self._sharp_made_for = key
        self.gpu_widget.set_sharp(*placed)

    def sharp_key(self) -> Optional[tuple]:
        return self._sharp_key

    def drop_sharp(self, unless: Optional[tuple] = None, repaired: Optional[Sequence[Tuple[float, float, float, float]]] = None) -> None:
        """Take the sharp parts of the edit away, except where they are of `unless`. `repaired`: the only places where
        that one differs (0..1 of the photo as printed). There its print shows through them until its own are ready."""
        if self._sharp_key is None or self._sharp_key == unless:
            return
        place = self.gpu_widget.place
        if repaired is None or place is None:
            self._sharp_key = None
            self.gpu_widget.drop_sharp()
            return
        self._sharp_key = unless
        if unless == self._sharp_made_for:
            self.gpu_widget.close_sharp()  # the repair was taken back before a part with it was ready
            return
        (pw, ph), (rx, ry, rw, rh) = place.size, place.rect
        self.gpu_widget.open_sharp(
            [((rx + a * rw) / pw, (ry + b * rh) / ph, (rx + c * rw) / pw, (ry + d * rh) / ph) for a, b, c, d in repaired]
        )

    def update_buffer(
        self,
        buffer: Any,
        color_space: str,
        content_rect: Optional[Tuple[int, int, int, int]] = None,
        monitor_icc_bytes: Optional[bytes] = None,
        proof: Optional[tuple] = None,
        film: Optional[FilmView] = None,
        place: Optional[PicturePlace] = None,
    ) -> None:
        """
        Switches between CPU and GPU rendering paths.

        ``monitor_icc_bytes`` and ``proof`` describe the working→display transform for
        this buffer; both paths apply the identical LUT, the GPU one in its shader.
        ``place`` is where a soft picture goes until the sharp one lands.
        """
        self._last_buffer = buffer
        self._last_content_rect = content_rect
        self._reset_compare_surface()
        on_gpu = self.state.gpu_enabled and not self.state.gpu_viewport_failed and isinstance(buffer, GPUTexture)
        # The host path shows the frame as it is.
        film = film if on_gpu else None
        swapped = self._swaps_layout(film)
        self._set_film(film)
        self.gpu_widget.place = self.overlay.place = place if on_gpu else None
        if on_gpu:
            # A shown canvas paints its last bitmap first, which must not be another photo's.
            photo = self.state.current_file_hash
            stale_bitmap = self.gpu_widget.isHidden() and photo != self._bitmap_photo
            self._bitmap_photo = photo
            self.gpu_widget.show()
            self.gpu_widget.set_display_transform(color_space, monitor_icc_bytes, proof)
            if content_rect is None:
                self.gpu_widget.update_texture(buffer)
            else:
                self.gpu_widget.update_texture(buffer, content_rect)
            # The overlay paints at once, and a requested draw comes later: marks of one view over the picture of another.
            if stale_bitmap or swapped:
                self.gpu_widget._draw_now()
            self.overlay.update_buffer(
                None,
                color_space,
                content_rect,
                gpu_size=(buffer.width, buffer.height),
                monitor_icc_bytes=monitor_icc_bytes,
                proof=proof,
                gpu_texture=buffer,
            )
            self._drop_preserved_edit(keep=buffer)
            self._sync_gpu_compare()
            self.overlay.show()
            self.overlay.update_with_picture()
        else:
            self.gpu_widget.display_rotation = 0
            self.gpu_widget.display_flip_h = False
            self.gpu_widget.set_compare_state(None, None, None, self.state.compare_split, 0, redraw=False)
            self.gpu_widget.hide()
            self.gpu_widget.drop_texture()
            # Only the CPU overlay needs host pixels; the GPU branch above never does.
            if isinstance(buffer, GPUTexture):
                try:
                    readback = buffer.readback()
                    buffer = np.ascontiguousarray(readback[:, :, :3]) if readback.ndim == 3 and readback.shape[2] >= 3 else readback
                except Exception:
                    logger.exception("Failed to read back GPU preview for canvas display")
                    self._last_buffer = None
                    self._drop_preserved_edit()
                    return
            self._last_buffer = buffer
            self.overlay.update_buffer(buffer, color_space, content_rect, monitor_icc_bytes=monitor_icc_bytes, proof=proof)
            self._drop_preserved_edit()
            self.overlay.show()
        self._raise_overlay()
        self._sync_navigator()
        # The image resolution can change between renders, for example on turning a half into a pair, which
        # shifts the fit scale. Refresh the true-zoom readout for the new buffer.
        self.zoom_changed.emit(self.zoom_level)

    @property
    def film(self) -> Optional[FilmView]:
        return self.overlay.film

    def _set_film(self, film: Optional[FilmView]) -> None:
        self.gpu_widget.film = self.overlay.film = film

    def _swaps_layout(self, film: Optional[FilmView]) -> bool:
        """Whether `film` changes more than the turn of the picture on screen, and its marks have no place there."""
        held = self.film
        return film is not held and (film is None or held is None or not film.laid_out_as(held))

    def show_film(self, film: FilmView) -> None:
        """Move the whole film on screen, without a new render."""
        swapped = self.film is not None and self._swaps_layout(film)
        self.gpu_widget.show_film(film)
        if swapped:
            self.gpu_widget._draw_now()  # as in update_buffer
        self.overlay.show_film(film)

    def rotate_display(self, direction: int) -> None:
        """Turn the live viewport buffer immediately while the settle render runs."""
        import numpy as np

        turns = direction % 4
        buf = self._last_buffer
        gpu_before = buf is None and isinstance(self.state.compare_before, GPUTexture)
        if not turns or (buf is None and not gpu_before):
            return
        if self.film is not None:
            self._set_film(self.film.rotated(turns))
        if self.state.gpu_enabled and not self.state.gpu_viewport_failed and (isinstance(buf, GPUTexture) or gpu_before):
            if isinstance(buf, GPUTexture):
                self.preserve_gpu_edit(mark_awaiting_on_fail=False)
            self.gpu_widget.rotate_display(turns)
        elif isinstance(buf, np.ndarray):
            self._last_buffer = np.rot90(buf, k=turns)
        self.overlay.rotate_display(direction)
        self._sync_navigator()
        self.zoom_changed.emit(self.zoom_level)

    def flip_display(self, horizontal: bool) -> None:
        """Mirror the live viewport buffer immediately while the settle render runs."""
        import numpy as np

        buf = self._last_buffer
        gpu_before = buf is None and isinstance(self.state.compare_before, GPUTexture)
        if buf is None and not gpu_before:
            return
        if self.film is not None:
            self._set_film(self.film.flipped(horizontal))
        if self.state.gpu_enabled and not self.state.gpu_viewport_failed and (isinstance(buf, GPUTexture) or gpu_before):
            if isinstance(buf, GPUTexture):
                self.preserve_gpu_edit(mark_awaiting_on_fail=False)
            self.gpu_widget.flip_display(horizontal)
        elif isinstance(buf, np.ndarray):
            self._last_buffer = np.fliplr(buf) if horizontal else np.flipud(buf)
        self.overlay.flip_display(horizontal)
        self._sync_navigator()

    def hold_latched(self) -> bool:
        """True while hold is pressed, or after hold painted BEFORE onto the GPU surface
        while the shared pool texture still awaits the follow-up edit render."""
        return bool(self.state.compare_hold or (self._compare_awaiting_edit and self._gpu_hold_drawn))

    def _sync_gpu_compare(self, *, redraw: bool = True) -> None:
        before = self.state.compare_before
        aligned = self.overlay.content_aligned()
        if not isinstance(before, GPUTexture):
            self._gpu_hold_drawn = False
        latched = self.hold_latched()
        if aligned and latched and isinstance(before, GPUTexture):
            mode_code = 2
        elif aligned and not self._compare_awaiting_edit and self.state.compare_mode and isinstance(before, GPUTexture):
            mode_code = 1
        else:
            mode_code = 0
            self._gpu_hold_drawn = False
        if mode_code == 2 and redraw:
            self._gpu_hold_drawn = True
            self._gpu_surface_latched = True
        elif redraw:
            self._gpu_surface_latched = False
        self.gpu_widget.set_compare_state(
            before if mode_code else None,
            self.state.compare_before_rect,
            self._last_content_rect,
            self.state.compare_split,
            mode_code,
            redraw=redraw,
        )

    def _edit_is_kept(self) -> bool:
        """The edit on screen is in memory no compare render writes into: a clone, or an HQ frame."""
        buf = self._last_buffer
        return self._preserved_edit_tex is not None or (isinstance(buf, GPUTexture) and not buf.pooled)

    def preserve_gpu_edit(
        self,
        can_clone_pool: bool = True,
        can_keep_preserved: bool = True,
        *,
        mark_awaiting_on_fail: bool = True,
    ) -> None:
        """Clone the displayed GPU pool texture before a compare render overwrites it."""
        if self._edit_is_kept():
            if not can_keep_preserved:
                self._compare_awaiting_edit = True
            return
        buf = self._last_buffer
        if (
            can_clone_pool
            and not self._compare_awaiting_edit
            and self.state.gpu_enabled
            and not self.state.gpu_viewport_failed
            and isinstance(buf, GPUTexture)
        ):
            try:
                cloned = buf.clone_gpu()
                self._preserved_edit_tex = cloned
                self._last_buffer = cloned
                self.gpu_widget.swap_texture(cloned)
                self.overlay._gpu_texture = cloned
                return
            except Exception:
                logger.debug("Failed to preserve edit texture before compare render", exc_info=True)
        if mark_awaiting_on_fail and isinstance(buf, GPUTexture):
            self._compare_awaiting_edit = True

    def stage_compare_before(self, pool_overwritten: bool = False) -> None:
        """Stage a GPU baseline (or drop one). Full-frame hold can draw immediately; split waits
        for the follow-up edit render only if the displayed pool texture was not preserved."""
        if pool_overwritten and not self._edit_is_kept():
            self._compare_awaiting_edit = True
        is_gpu = isinstance(self.state.compare_before, GPUTexture)
        if not is_gpu:
            self._gpu_hold_drawn = False
        redraw = not self._compare_awaiting_edit or (is_gpu and self.hold_latched())
        self._sync_gpu_compare(redraw=redraw)
        if redraw:
            self.overlay.refresh_compare()

    def refresh_compare(self) -> None:
        """Repaint the before/after split (its baseline frame landed or was dropped)."""
        if not isinstance(self.state.compare_before, GPUTexture):
            self._gpu_hold_drawn = False
        self._sync_gpu_compare(redraw=not self._compare_awaiting_edit or self.hold_latched())
        self.overlay.refresh_compare()

    def update_overlay(self, filename: str, res: str, colorspace: str, extra: str, edits: int = 0) -> None:
        self.overlay.update_overlay(filename, res, colorspace, extra, edits)

    def contextMenuEvent(self, event) -> None:
        self.show_canvas_menu(QPointF(event.pos()), event.globalPos())

    def show_canvas_menu(self, pos: QPointF, global_pos) -> None:
        """The canvas menu at ``pos`` (widget coordinates). Also called by the overlay, which
        holds the menu back until a right press turns out not to be an exclusion drag."""
        if self.state.selected_file_idx < 0 or self._controller is None:
            return

        # While a heal tool is live the menu serves that tool: the general settings menu would
        # be noise mid-retouch.
        if self.state.active_tool in (ToolMode.DUST_PICK, ToolMode.SCRATCH_PICK, ToolMode.SCRATCH_LINE):
            self._exec_retouch_menu(pos, global_pos)
            return
        if self.state.active_tool == ToolMode.CLONE:
            self._exec_clone_menu(pos, global_pos)
            return

        # Right-click on a selected mask's vertex deletes that point (no menu).
        if self.state.active_tool in (ToolMode.NONE, ToolMode.LOCAL_DRAW) and self.overlay.try_delete_local_vertex(pos):
            return

        menu = QMenu(self)
        act_wb = menu.addAction(label_with_shortcut(tr("WB Picker"), "pick_wb"))
        act_wb.triggered.connect(lambda: self._controller.set_active_tool(ToolMode.WB_PICK))  # type: ignore[union-attr]
        act_dust = menu.addAction(label_with_shortcut(tr("Heal"), "pick_dust"))
        act_dust.triggered.connect(lambda: self._controller.set_active_tool(ToolMode.DUST_PICK))  # type: ignore[union-attr]
        self._add_exclude_action(menu, pos)
        menu.addSeparator()
        act_copy = menu.addAction(label_with_shortcut(tr("Copy Settings"), "copy"))
        act_copy.triggered.connect(self._controller.session.copy_settings)  # type: ignore[union-attr]
        act_copy_bounds = menu.addAction(label_with_shortcut(tr("Copy Settings + Bounds"), "copy_with_bounds"))
        act_copy_bounds.triggered.connect(self._controller.session.copy_settings_with_bounds)  # type: ignore[union-attr]
        act_paste = menu.addAction(label_with_shortcut(tr("Paste Settings…"), "paste"))
        act_paste.triggered.connect(lambda: open_paste_dialog(self, self._controller))  # type: ignore[arg-type]
        act_paste.setEnabled(self.state.clipboard is not None)
        act_sync_bounds = menu.addAction(label_with_shortcut(tr("Sync Bounds…"), "sync_bounds"))
        act_sync_bounds.triggered.connect(lambda: open_sync_bounds_dialog(self, self._controller.session))  # type: ignore[union-attr]
        menu.addSeparator()
        self._add_reset_actions(menu)
        menu.addSeparator()
        act_fit = menu.addAction(label_with_shortcut(tr("Fit to Window"), "fit_view"))
        act_fit.triggered.connect(self.fit_to_window)
        act_sticky_zoom = menu.addAction(tr("Sticky Zoom"))
        act_sticky_zoom.setCheckable(True)
        act_sticky_zoom.setChecked(self.state.sticky_zoom)
        act_sticky_zoom.toggled.connect(self._controller.session.set_sticky_zoom)  # type: ignore[union-attr]
        menu.addSeparator()
        self._add_merge_to_tiff_action(menu)
        act_unload = menu.addAction(tr("Unload…"))
        act_unload.triggered.connect(self._unload_current_file)
        self._exec_pinned_menu(menu, pos, global_pos)

    def _add_merge_to_tiff_action(self, menu: QMenu) -> None:
        """Frame scope only: a selection-scoped item here would act on frames the user cannot see."""
        if self._controller is None or not mergeable_in(self.state, SCOPE_FRAME):
            return
        menu.addAction(label_with_shortcut(LABELS[SCOPE_FRAME], ACTION_IDS[SCOPE_FRAME])).triggered.connect(
            lambda: merge_to_tiff(self, self._controller, SCOPE_FRAME)
        )

    def _add_reset_actions(self, menu: QMenu) -> None:
        """The Film Strip's frame resets, for the frame on the canvas."""
        controller = self._controller
        assert controller is not None
        menu.addAction(tr("Reset Settings")).triggered.connect(controller.session.reset_settings)
        act_roll = menu.addAction(label_with_shortcut(tr("Reset to Roll Settings"), "reset_to_roll"))
        act_roll.triggered.connect(controller.revert_frame_to_roll)
        act_roll.setEnabled(controller.can_revert_frame_to_roll())
        menu.addAction(label_with_shortcut(SIDECAR_LABEL, "load_sidecar")).triggered.connect(
            lambda: load_edit_from_sidecar(self, controller)
        )

    def _add_exclude_action(self, menu: QMenu, pos: QPointF) -> None:
        """Adds the exclude item for the patch under the cursor, on the menus a right-click
        reaches while the detector is running."""
        if not self.state.config.retouch.dust_remove or self._controller is None or not self.overlay._retouch_repairs_visible(pos):
            return
        coords = self.overlay.image_coords_at(pos)
        if coords is None:
            return
        act = menu.addAction(tr("Exclude from Optical Removal"))
        act.triggered.connect(lambda _=False, c=coords: self._controller.handle_dust_exclusion_painted([c]))  # type: ignore[union-attr]

    def _unload_current_file(self) -> None:
        """Removes the current image from the session (its saved edit is kept)."""
        from negpy.desktop.view.confirm import confirm_unload

        if self._controller is None:
            return
        if confirm_unload(self):
            self._controller.session.remove_current_file()

    def _delete_repair(self, kind: str, index: int) -> None:
        if self._controller is None:
            return
        if kind == "clone":
            self._controller.delete_clone(index)
        else:
            self._controller.delete_heal(kind, index)

    def _delete_repair_label(self, kind: str) -> str:
        text = tr("Delete This Clone") if kind == "clone" else tr("Delete This Heal")
        key = display_key("Backspace" if sys.platform == "darwin" else "Delete")
        return f"{text}  {key}" if key else text

    def _exec_pinned_menu(self, menu: QMenu, pos: QPointF, global_pos) -> None:
        self.overlay.set_menu_pos(pos)
        try:
            menu.exec(global_pos)
        finally:
            self.overlay.set_menu_pos(None)

    def _exec_clone_menu(self, pos: QPointF, global_pos) -> None:
        controller = self._controller
        assert controller is not None
        count = len(self.state.config.retouch.clone_strokes)
        menu = QMenu(self)
        act_source = menu.addAction(tr("Pick New Source"))
        act_source.triggered.connect(lambda: controller.arm_clone_source(True))
        menu.addSeparator()
        hit = self.overlay.retouch_hit_at(pos)
        if hit is not None:
            kind, index = hit
            act_delete = menu.addAction(self._delete_repair_label(kind))
            act_delete.triggered.connect(lambda _=False, k=kind, i=index: self._delete_repair(k, i))
            menu.addSeparator()
        act_undo = menu.addAction(tr("Undo Last Clone"))
        act_undo.triggered.connect(controller.undo_last_clone)
        act_undo.setEnabled(count > 0)
        act_redo = menu.addAction(label_with_shortcut(tr("Redo"), "redo"))
        act_redo.triggered.connect(controller.session.redo)
        act_redo.setEnabled(self.state.undo_index < self.state.max_history_index)
        act_clear = menu.addAction(tr("Clear All Clones…"))
        act_clear.triggered.connect(controller.clear_clones)
        act_clear.setEnabled(count > 0)
        self._exec_pinned_menu(menu, pos, global_pos)

    def _exec_retouch_menu(self, pos: QPointF, global_pos) -> None:
        """Context menu while a manual heal tool is active."""
        controller = self._controller
        assert controller is not None
        conf = self.state.config.retouch
        num_heals = len(conf.manual_dust_spots) + len(conf.manual_heal_strokes) + len(conf.scratch_lines)

        menu = QMenu(self)

        if self.state.active_tool == ToolMode.SCRATCH_PICK:
            act_confirm = menu.addAction(tr("Confirm Scratch  Enter"))
            act_confirm.triggered.connect(self.overlay.confirm_scratch)
            act_confirm.setEnabled(self.overlay.has_scratch_points())
            act_point = menu.addAction(tr("Undo Last Point  Backspace"))
            act_point.triggered.connect(self.overlay.undo_last_scratch_point)
            act_point.setEnabled(self.overlay.has_scratch_points())
            menu.addSeparator()

        hit = self.overlay.retouch_hit_at(pos)
        if hit is not None:
            kind, index = hit
            act_delete = menu.addAction(self._delete_repair_label(kind))
            act_delete.triggered.connect(lambda _=False, k=kind, i=index: self._delete_repair(k, i))
            menu.addSeparator()

        self._add_exclude_action(menu, pos)
        act_undo = menu.addAction(tr("Undo Last Heal"))
        act_undo.triggered.connect(controller.undo_last_retouch)
        act_undo.setEnabled(num_heals > 0)
        act_redo = menu.addAction(label_with_shortcut(tr("Redo"), "redo"))
        act_redo.triggered.connect(controller.session.redo)
        act_redo.setEnabled(self.state.undo_index < self.state.max_history_index)
        act_clear = menu.addAction(tr("Clear All Heals…"))
        act_clear.triggered.connect(controller.clear_retouch)
        act_clear.setEnabled(num_heals > 0)
        self._exec_pinned_menu(menu, pos, global_pos)
