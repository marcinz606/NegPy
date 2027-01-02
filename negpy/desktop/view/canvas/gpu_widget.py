import math
import struct
import sys
import weakref
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import wgpu  # type: ignore
from PyQt6.QtCore import QEvent, Qt, QTimer
from PyQt6.QtGui import QColor, QImage, QPalette
from PyQt6.QtWidgets import QVBoxLayout, QWidget
from negpy.desktop.view.canvas.film_view import FilmView
from negpy.desktop.view.canvas.picture_place import PicturePlace
from negpy.desktop.view.canvas.sharp_layer import SharpLayer, same_size
from negpy.desktop.view.styles.theme import THEME
from rendercanvas.pyqt6 import RenderCanvas
from rendercanvas.qt import BITMAP_FORMAT_MAP

from negpy.infrastructure.display.color_mgmt import get_display_lut
from negpy.infrastructure.display.color_spaces import WORKING_COLOR_SPACE
from negpy.infrastructure.display.icc_lut import DEFAULT_LUT_SIZE
from negpy.infrastructure.gpu.display_lut import display_lut_texture
from negpy.kernel.image.logic import WORKING_INV_GAMMA
from negpy.kernel.system.logging import get_logger

logger = get_logger(__name__)

# The canvas draws opaque pixels only. With an alpha channel, Qt blends each one instead of copying it.
BITMAP_FORMAT_MAP["rgba-u8"] = QImage.Format.Format_RGBX8888

_UNIFORM_FLOATS = 64

# A texture, where it lies in the picture (x, y, w, h, 0..1), and its pixels left out at each edge.
SharpPlaced = Tuple[Any, Tuple[float, float, float, float], Tuple[int, int, int, int], bool]


def _fits(part: SharpPlaced) -> float:
    """How well a part suits its size on the canvas, best last, so that it is drawn on top: one printed for that size,
    then the least shrunk, then the least enlarged."""
    enlarged = part[1][2] / part[0].width
    return -enlarged if enlarged > 1.01 else 10.0 + enlarged


class GPUCanvasWidget(QWidget):
    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setLayout(QVBoxLayout())
        self.layout().setContentsMargins(0, 0, 0, 0)

        self.canvas = RenderCanvas(parent=self, max_fps=60.0)
        self.canvas.setStyleSheet(f"background-color: {THEME.canvas_bg_black};")
        self.layout().addWidget(self.canvas)

        pal = self.palette()
        pal.setColor(QPalette.ColorRole.Window, QColor(THEME.canvas_bg_black))
        self.setPalette(pal)
        self.setAutoFillBackground(True)

        self.device: Optional[Any] = None
        self.context: Optional[Any] = None
        self.render_pipeline: Optional[Any] = None
        self._current_texture: Optional[Any] = None
        self.current_texture_view: Optional[Any] = None
        self.uniform_buffer: Optional[Any] = None
        self.image_size: Tuple[int, int] = (1, 1)
        self.after_content_rect: Optional[Tuple[int, int, int, int]] = None
        self.place: Optional[PicturePlace] = None  # of a soft picture
        # The sharp prints of the part in view: of the edit, and of the other print of a comparison.
        self._sharp: Tuple[Sequence[SharpPlaced], Sequence[SharpPlaced]] = ((), ())
        self._sharp_open: List[Tuple[float, float, float, float]] = []  # where the picture shows through those of the edit
        self._sharp_on: Tuple[Optional[PicturePlace], Any] = (None, None)  # the place and the other print they are for
        self._sharp_layer: Optional[SharpLayer] = None
        self.before_texture_view: Optional[Any] = None
        self.before_image_size: Tuple[int, int] = (1, 1)
        self.before_content_rect: Optional[Tuple[int, int, int, int]] = None
        self.compare_mode_code: int = 0  # 0: off, 1: split, 2: full-frame hold
        self._drawn_compare_mode: int = 0
        self.compare_split: float = 0.5
        self._dummy_before_tex: Optional[Any] = None
        self._dummy_before_view: Optional[Any] = None
        self._no_frame: Optional[Any] = None
        self.format: str = ""

        # Working-space to display-profile LUT (3D texture plus linear sampler). Re-uploaded when
        # the monitor profile changes, for example when the window moves to another screen. None
        # monitor bytes means an sRGB display.
        self.lut_view: Optional[Any] = None
        self.lut_sampler: Optional[Any] = None
        self._monitor_icc_bytes: Optional[bytes] = None
        self._working_color_space: str = WORKING_COLOR_SPACE
        self._proof: Optional[tuple] = None
        # Identity of the LUT currently uploaded, so a settled frame re-uploads nothing.
        self._lut_key: Optional[tuple] = None
        # Grid size of that LUT; the proof and display LUTs do not share one.
        self._lut_n: int = DEFAULT_LUT_SIZE

        self.zoom: float = 1.0
        self.pan_x: float = 0.0
        self.pan_y: float = 0.0
        self.display_rotation: int = 0
        self.display_flip_h: bool = False
        self._bg: Tuple[float, float, float] = (0.02, 0.02, 0.02)
        # Logical px kept clear on every side of the fit area.
        self.fit_margin: float = 0.0

        # Debounce resize to prevent context thrashing
        self.resize_timer = QTimer()
        self.resize_timer.setSingleShot(True)
        self.resize_timer.setInterval(50)
        self.resize_timer.timeout.connect(self._perform_resize)
        self._force_drawing = False
        self._needs_sync_present = True
        # Fine Rotation of the texture on screen, the point it turns about (uv), and the slider's angle.
        self._shown_angle: Optional[float] = None
        self._pivot: Tuple[float, float] = (0.5, 0.5)
        self._hand_angle: Optional[float] = None
        self._turning = False
        # Set while the texture is the whole film, which this view turns and places.
        self.film: Optional[FilmView] = None
        self._film_on_screen: Optional[FilmView] = None
        # The film of a draw on its way, and the bitmap that its own replaces.
        self._film_drawn: Optional[Tuple[Optional[FilmView], Any]] = None
        self._draw_asked = False
        self._spare_bitmap: Optional[np.ndarray] = None

    def film_on_screen(self) -> Optional[FilmView]:
        """The film as the canvas paints it: a draw behind `film`, until the bitmap is back from the GPU."""
        if self._film_drawn is not None and self._bitmap() is not self._film_drawn[1]:
            self._film_on_screen, self._film_drawn = self._film_drawn[0], None
        return self._film_on_screen

    def film_coming(self) -> bool:
        """Whether a draw of the film is on its way."""
        return self.film is not None and self.picture_coming()

    def picture_coming(self) -> bool:
        """Whether a draw of the newest picture is on its way. Its bitmap paints the overlay again too."""
        if self.presents_to_screen() or not self.isVisible():
            return False
        self.film_on_screen()
        return self._draw_asked or self._film_drawn is not None

    def _bitmap(self) -> Optional[weakref.ref]:
        """The bitmap on screen, one object for each. A strong reference would keep its memory from the next one, and
        an id can come back with another bitmap."""
        shown = getattr(getattr(self.canvas, "_subwidget", None), "_last_image", None)
        return None if shown is None else weakref.ref(shown[0])

    def turn_to(self, angle: float) -> None:
        """Show the texture turned to `angle` until the render at that angle arrives."""
        self._turning = True
        self._hand_angle = angle
        self.canvas.request_draw(self._draw_frame)

    def show_film(self, film: FilmView) -> None:
        self.film = film
        self._draw_asked = True
        self.canvas.request_draw(self._draw_frame)

    def keep_ready(self) -> None:
        """Draw the same picture again. With no draw for a second, macOS puts the GPU memory of an app away, and the
        next draw has to wait for it."""
        if self._has_drawable_texture():
            self.canvas.request_draw(self._draw_frame)

    def end_turn(self) -> None:
        self._turning = False

    def set_shown_rotation(self, angle: Optional[float], pivot: Tuple[float, float]) -> None:
        self._shown_angle, self._pivot = angle, pivot
        if not self._turning:
            self._hand_angle = None

    def displayed_angle(self) -> Optional[float]:
        """Fine Rotation of the picture as it is on screen, or None when only a render can turn it."""
        return self._shown_angle if self._hand_angle is None or self._shown_angle is None else self._hand_angle

    def _turn(self) -> float:
        """Radians the shader turns the texture by. A quarter turn or flip shown ahead of its render waits for it."""
        angle = self.displayed_angle()
        if angle is None or self._shown_angle is None or self.display_rotation or self.display_flip_h:
            return 0.0
        return math.radians(angle - self._shown_angle)

    def _configure_context(self) -> None:
        """
        Helper to configure the WebGPU context, trying available alpha modes
        to handle platform-specific constraints (e.g. 'opaque' vs 'premultiplied').
        """
        if not self.context or not self.device:
            return

        modes = ["premultiplied", "opaque"]
        last_error = None

        for mode in modes:
            try:
                self.context.configure(device=self.device, format=self.format, alpha_mode=mode)
                return
            except Exception as e:
                last_error = e

        if last_error:
            raise last_error

    def initialize_gpu(self, device: Any, adapter: Any) -> None:
        self.device = device
        self.context = self.canvas.get_context("wgpu")
        if not self.presents_to_screen() and hasattr(self.context, "_rc_set_present_params"):
            self.canvas._subwidget._pending_present_params = None  # the default copy
            widget = weakref.ref(self)  # the context would keep a closed canvas and its bitmaps
            self.context._rc_set_present_params(submethod="callback", copy_bitmap=lambda *bitmap: widget()._copy_bitmap(*bitmap))

        self.format = self.context.get_preferred_format(adapter).replace("-srgb", "")
        self._configure_context()

        self.uniform_buffer = self.device.create_buffer(
            size=4 * _UNIFORM_FLOATS, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
        )
        self._dummy_before_tex = self.device.create_texture(
            size=(1, 1, 1),
            format=wgpu.TextureFormat.rgba32float,
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
        )
        self._dummy_before_view = self._dummy_before_tex.create_view()
        self._upload_display_lut()
        self._create_render_pipeline(self.format)

        # Initial clear
        self.canvas.request_draw(self._draw_frame)

    def set_monitor_profile(self, monitor_icc_bytes: Optional[bytes]) -> None:
        """Update the display profile and re-upload the working→display LUT.

        Called when the monitor profile is first detected or changes (screen move).
        No-op until the GPU device exists; `initialize_gpu` builds the first LUT.
        """
        if monitor_icc_bytes == self._monitor_icc_bytes:
            return
        self._monitor_icc_bytes = monitor_icc_bytes
        if self.device is not None:
            self._upload_display_lut()
            self._lut_key = (self._working_color_space, monitor_icc_bytes, self._proof)
            self.canvas.request_draw(self._draw_frame)

    def set_display_transform(self, working_color_space: str, monitor_icc_bytes: Optional[bytes], proof: Optional[tuple]) -> None:
        """Point the shader at the LUT for the current display state.

        ``proof`` folds the preview soft proof into the same LUT, so a rendered
        texture reaches the screen without ever coming back to the host.
        """
        key = (working_color_space, monitor_icc_bytes, proof)
        if key == self._lut_key:
            return
        self._lut_key = key
        self._working_color_space = working_color_space
        self._monitor_icc_bytes = monitor_icc_bytes
        self._proof = proof
        if self.device is not None:
            self._upload_display_lut()

    def _upload_display_lut(self) -> None:
        """Build and upload the working-space → display-profile 3D LUT used at
        display time.

        The destination is the monitor profile (`self._monitor_icc_bytes`, or sRGB
        when None), with the soft proof folded in when one is active. On any failure
        an identity LUT is uploaded so the binding always exists and display is a
        pass-through.
        """
        try:
            lut = get_display_lut(self._working_color_space, self._monitor_icc_bytes, self._proof)
        except Exception as e:
            logger.warning("Display LUT build failed, using identity: %s", e)
            lut = None

        lut_tex, self._lut_n = display_lut_texture(self.device, lut)
        self.lut_view = lut_tex.create_view(dimension=wgpu.TextureViewDimension.d3)
        self.lut_sampler = self.device.create_sampler(
            mag_filter=wgpu.FilterMode.linear,
            min_filter=wgpu.FilterMode.linear,
            address_mode_u=wgpu.AddressMode.clamp_to_edge,
            address_mode_v=wgpu.AddressMode.clamp_to_edge,
            address_mode_w=wgpu.AddressMode.clamp_to_edge,
        )

    def _copy_bitmap(self, mapped: Any, dtype: Any, shape: Tuple[int, int, int], stride: int, channels: int) -> np.ndarray:
        """The drawn picture out of the GPU's buffer, into the array of the picture before the one on screen. The
        pages of a new array take several times longer than the copy."""
        source = np.frombuffer(mapped, dtype).reshape(shape[0], stride, channels)[:, : shape[1]]
        shown = getattr(getattr(self.canvas, "_subwidget", None), "_last_image", None)
        shown = None if shown is None else shown[1]
        target, self._spare_bitmap = self._spare_bitmap, shown
        if target is None or target is shown or target.shape != shape or target.dtype != source.dtype:
            return source.copy()
        np.copyto(target, source)
        return target

    def presents_to_screen(self) -> bool:
        """True when the frame goes to a native surface of its own, which the overlay
        must punch an alpha hole to reveal.

        rendercanvas picks a *bitmap* present on Qt: the frame is blitted into the
        shared backing store by the widget's own paintEvent, and a hole punched over
        it erases the frame instead of revealing anything.
        """
        sub = getattr(self.canvas, "_subwidget", self.canvas)
        return bool(getattr(sub, "_present_to_screen", False))

    def follow_screen(self, hertz: float) -> None:
        """Draw as often as the screen shows a picture, where that is more than 60 times a second."""
        self.canvas.set_update_mode("ondemand", max_fps=max(60.0, hertz))

    def set_transform(self, zoom: float, px: float, py: float) -> None:
        self.zoom = zoom
        self.pan_x = px
        self.pan_y = py
        self.canvas.request_draw(self._draw_frame)

    def hideEvent(self, event) -> None:
        self._needs_sync_present = True
        super().hideEvent(event)

    def update_texture(self, tex_wrapper: Any, content_rect: Optional[Tuple[int, int, int, int]] = None) -> None:
        self._current_texture = tex_wrapper
        self.current_texture_view = tex_wrapper.view
        self.image_size = (tex_wrapper.width, tex_wrapper.height)
        self.after_content_rect = content_rect
        self.display_rotation = 0
        self.display_flip_h = False
        self._drawn_compare_mode = self.compare_mode_code
        self._draw_asked = True
        self.canvas.request_draw(self._draw_frame)
        sub = getattr(self.canvas, "_subwidget", None)
        need_first_bitmap = (
            not self.presents_to_screen() and sub is not None and (self._needs_sync_present or getattr(sub, "_last_image", None) is None)
        )
        self._needs_sync_present = False
        if need_first_bitmap and self.device is not None and self.context is not None and not self._force_drawing:
            self._force_drawing = True
            try:
                self._draw_now()
            finally:
                self._force_drawing = False
            sub.update()
        self._sync_opaque()

    def _sync_opaque(self) -> None:
        """Skip the backgrounds under the bitmap once there is one. At a fractional scale it may leave part of an edge
        pixel to them."""
        sub = getattr(self.canvas, "_subwidget", None)
        if sub is not None and not self.presents_to_screen():
            covers = getattr(sub, "_last_image", None) is not None and self.devicePixelRatioF().is_integer()
            sub.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, covers)

    def set_sharp(self, edit: Sequence[SharpPlaced], before: Sequence[SharpPlaced] = ()) -> None:
        """The sharp parts to draw over the picture, each with its place on it (0..1)."""
        self._sharp, self._sharp_open = (edit, before), []
        self._sharp_on = self.place, self.before_texture_view
        self.canvas.request_draw(self._draw_frame)

    def has_sharp(self, edit: bool, before: bool) -> bool:
        """Whether sharp parts lie on the picture where it is now, of the `edit` and of the other print of a comparison
        as asked."""
        (on_edit, on_before), (place, before_view) = map(bool, self._sharp), self._sharp_on
        return place == self.place and (on_edit or not edit) and (not before or (on_before and before_view is self.before_texture_view))

    def drop_sharp(self) -> None:
        """The edit moved on. The other print of a comparison stays while it is the same one."""
        self._sharp, self._sharp_open = ((), self._sharp[1]), []

    def open_sharp(self, boxes: Sequence[Tuple[float, float, float, float]]) -> None:
        """Let the picture show through the sharp parts of the edit in `boxes` (left, top, right, bottom, 0..1 of it)."""
        self._sharp_open = [*self._sharp_open, *boxes]
        self.canvas.request_draw(self._draw_frame)

    def close_sharp(self) -> None:
        self._sharp_open = []
        self.canvas.request_draw(self._draw_frame)

    def picture_on_canvas(
        self, ww: float, wh: float, view: Optional[Tuple[float, float, float]] = None
    ) -> Optional[Tuple[float, float, float, float]]:
        """Where the picture lies on a canvas of ww x wh pixels (x, y, w, h), or None while it is turned or a film.
        `view`: another (zoom, pan_x, pan_y) than the canvas has."""
        zoom, pan_x, pan_y = view or (self.zoom, self.pan_x, self.pan_y)
        if self.current_texture_view is None or self.film is not None or self.display_rotation % 4 or self.display_flip_h:
            return None
        iw, ih = (float(max(1, v)) for v in (self.image_size if self.place is None else self.place.size))
        margin = 2.0 * self.fit_margin * self.devicePixelRatioF()
        r = min(max(1.0, ww - margin) / iw, max(1.0, wh - margin) / ih) * zoom
        x, y = ww * (0.5 + pan_x) - iw * r / 2.0, wh * (0.5 + pan_y) - ih * r / 2.0
        return x, y, iw * r, ih * r

    def _prepare_sharp(self, ww: float, wh: float) -> bool:
        """Whether this frame draws a sharp part: over the settled print, or over each side of a comparison."""
        place, before_view = self._sharp_on
        edit, before = self._sharp
        picture = self.picture_on_canvas(ww, wh)
        if picture is None or place is None or self.place != place or self._turn():
            return False
        before = before if self.compare_mode_code and self.before_texture_view is before_view else ()
        edit = () if self.compare_mode_code == 2 else edit
        x, y, w, h = picture
        placed = [[(t, (x + ax * w, y + ay * h, aw * w, ah * h), *rest) for t, (ax, ay, aw, ah), *rest in side] for side in (edit, before)]
        if w <= self.image_size[0]:
            # The picture has a pixel for each on the screen. It shrinks cleaner than a larger part.
            placed = [[part for part in side if same_size(part[1], (part[0].width, part[0].height))] for side in placed]
        if not any(placed):
            return False
        divider = 0
        if self.compare_mode_code == 1:
            # As the shader below compares the centers of pixels with it.
            divider = math.ceil(x + (place.rect[0] + self.compare_split * place.rect[2]) / place.size[0] * w - 0.5)
        elif self.compare_mode_code == 2:
            divider = int(ww)
        if self._sharp_layer is None:
            self._sharp_layer = SharpLayer(self.device, self.format)
        lut = (self.lut_view, self.lut_sampler, self._lut_n)
        parts = [sorted(side, key=_fits) for side in placed]
        gaps = [
            (math.floor(x + a * w), math.floor(y + b * h), math.ceil(x + c * w), math.ceil(y + d * h)) for a, b, c, d in self._sharp_open
        ]
        self._sharp_layer.prepare(parts, divider, (int(ww), int(wh)), lut, gaps)
        return True

    def swap_texture(self, tex_wrapper: Any) -> None:
        """Draw from a copy of the texture on screen. The draw lock and the view must name one texture."""
        self._current_texture = tex_wrapper
        self.current_texture_view = tex_wrapper.view

    def rotate_display(self, direction: int) -> None:
        turns = direction % 4
        if not turns:
            return
        self.place = None
        if self.display_flip_h:
            self.display_rotation = (self.display_rotation - turns) % 4
        else:
            self.display_rotation = (self.display_rotation + turns) % 4
        if self.current_texture_view is not None:
            self.canvas.request_draw(self._draw_frame)

    def flip_display(self, horizontal: bool) -> None:
        self.place = None
        if not horizontal:
            self.display_rotation = (self.display_rotation + 2) % 4
        self.display_flip_h = not self.display_flip_h
        if self.current_texture_view is not None:
            self.canvas.request_draw(self._draw_frame)

    def set_compare_state(
        self,
        before_tex: Any,
        before_rect: Optional[Tuple[int, int, int, int]],
        after_rect: Optional[Tuple[int, int, int, int]],
        split: float,
        mode_code: int,
        *,
        redraw: bool = True,
    ) -> None:
        if before_tex is not None and getattr(before_tex, "view", None) is not None:
            self.before_texture_view = before_tex.view
            self.before_image_size = (before_tex.width, before_tex.height)
            self.before_content_rect = before_rect
            self.compare_mode_code = int(mode_code)
        else:
            self.before_texture_view = None
            self.compare_mode_code = 0
        self.after_content_rect = after_rect
        self.compare_split = float(split)
        if redraw:
            if self.device and self.context and not (self._drawn_compare_mode == 0 and self.compare_mode_code == 0):
                self.canvas.request_draw(self._draw_frame)
            self._drawn_compare_mode = self.compare_mode_code

    def set_compare_split(self, split: float) -> None:
        self.compare_split = float(split)
        if self.device and self.context and self.compare_mode_code == 1:
            self.canvas.request_draw(self._draw_frame)

    def set_background_color(self, r: float, g: float, b: float) -> None:
        self._bg = (r, g, b)
        hex_color = "#{:02x}{:02x}{:02x}".format(int(r * 255), int(g * 255), int(b * 255))
        self.canvas.setStyleSheet(f"background-color: {hex_color};")
        pal = self.palette()
        pal.setColor(QPalette.ColorRole.Window, QColor(hex_color))
        self.setPalette(pal)
        self.canvas.request_draw(self._draw_frame)

    def clear(self) -> None:
        self._sharp = (), ()
        self._current_texture = None
        self.current_texture_view = None
        self.before_texture_view = None
        self.compare_mode_code = 0
        self._drawn_compare_mode = 0
        self.display_rotation = 0
        self.display_flip_h = False
        self.canvas.request_draw(self._draw_frame)

    def drop_texture(self) -> None:
        """Release the texture without a draw: the last bitmap stays, for the next show to paint."""
        self._sharp = (), ()
        self._current_texture = None
        self.current_texture_view = None

    def _has_drawable_texture(self) -> bool:
        return self.current_texture_view is not None or (self.compare_mode_code == 2 and self.before_texture_view is not None)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        # Bitmap present paints the last frame stretched to the new size until a new one lands.
        if self._has_drawable_texture() and not self._force_drawing:
            self._force_drawing = True
            try:
                self._draw_now()
            finally:
                self._force_drawing = False
        self.resize_timer.start()

    def _draw_now(self) -> None:
        """Draw and present synchronously. On macOS a bitmap present skips force_draw, which pumps
        the event loop there: a resize mid-click then hands the window to a native drag."""
        sub = getattr(self.canvas, "_subwidget", None)
        if sub is None or sys.platform != "darwin" or self.presents_to_screen():
            self.canvas.force_draw()
            return
        sub._draw_and_present(force_sync=True)

    def event(self, event) -> bool:
        if event.type() == QEvent.Type.DevicePixelRatioChange:
            # A move to a screen with another scale factor delivers no resize, and only the render
            # widget's resizeEvent (which ignores its argument) recomputes its physical size.
            subwidget = getattr(self.canvas, "_subwidget", None)
            if subwidget is not None:
                subwidget.resizeEvent(None)
            self._sync_opaque()
            self.resize_timer.start()
        return super().event(event)

    def _perform_resize(self) -> None:
        if self.device and self.context:
            try:
                self._configure_context()

                if self._has_drawable_texture():
                    self.canvas.request_draw(self._draw_frame)
            except Exception as e:
                logger.error(f"Failed to reconfigure WebGPU context on resize: {e}")

    def _create_render_pipeline(self, format: str) -> None:
        shader_source = """
        struct RenderUniforms {
            rect: vec4<f32>,
            transform: vec4<f32>,      // x: zoom, y: pan_x, z: pan_y, w: LUT grid size
            filt: vec4<f32>,           // x: after screen px/texel, y: compare_mode (0/1/2), z: split_x, w: before screen px/texel
            after_content: vec4<f32>,  // normalized (x, y, w, h) of picture inside after tex
            before_content: vec4<f32>, // normalized (x, y, w, h) of picture inside before tex
            orient: vec4<f32>,         // x: D4 display orientation (0..7), y, z: width of the frames (RgbFrame) in place of tex and before_tex, 0 for none
            turn: vec4<f32>,           // of the after image, x: radians, yz: its pivot (uv)
            film_x: vec4<f32>,         // rows of the 3x3 map from the quad's uv to the film's uv; film_x.w: 1 with a film
            film_y: vec4<f32>,         // .w: 1 when the film is laid out as its print, with the crop at after_content
            film_z: vec4<f32>,
            bg: vec4<f32>,             // around the film the display color, around the crop the paper before the LUT
            vignette: vec4<f32>,       // of a film, x: stops of the encoded color (0: off), y: size, z: roundness
            vignette_at: vec4<f32>,    // (x, y, w, h) of the crop on the quad
            vignette_px: vec4<f32>,    // xy: the crop's size in pixels
            own_content: vec4<f32>,    // after_content as tex has it, for a soft picture in the place of the sharp one
            place: vec4<f32>           // after_content in the 0..1 coordinates of own_content, 0 for none
        };
        @group(0) @binding(1) var<uniform> params: RenderUniforms;

        struct VertexOutput {
            @builtin(position) pos: vec4<f32>,
            @location(0) uv: vec2<f32>,
        };

        @vertex
        fn vs_main(@builtin(vertex_index) in_vertex_index: u32) -> VertexOutput {
            var positions = array<vec2<f32>, 4>(
                vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, 1.0),
                vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0)
            );
            var uvs = array<vec2<f32>, 4>(
                vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0),
                vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 1.0)
            );

            let ndc_pos = positions[in_vertex_index];
            let zoom = params.transform.x;
            let pan = params.transform.yz;

            // 1. Fit to baseline (Centered)
            let base_pos = vec2<f32>(
                (ndc_pos.x + 1.0) * 0.5 * params.rect.z + params.rect.x,
                (ndc_pos.y - 1.0) * 0.5 * params.rect.w + params.rect.y
            );

            // 2. Zoom and Pan relative to center of viewport
            let final_pos = base_pos * zoom + vec2<f32>(pan.x, -pan.y) * 2.0;

            var out: VertexOutput;
            out.pos = vec4<f32>(final_pos, 0.0, 1.0);
            var uv = uvs[in_vertex_index];
            let orient = i32(round(params.orient.x));
            if (orient >= 4) {
                uv = vec2<f32>(1.0 - uv.x, uv.y);
            }
            let rot = orient % 4;
            if (rot == 1) {
                uv = vec2<f32>(1.0 - uv.y, uv.x);
            } else if (rot == 2) {
                uv = vec2<f32>(1.0 - uv.x, 1.0 - uv.y);
            } else if (rot == 3) {
                uv = vec2<f32>(uv.y, 1.0 - uv.x);
            }
            out.uv = uv;
            return out;
        }

        @group(0) @binding(0) var tex: texture_2d<f32>;
        @group(0) @binding(2) var lut_tex: texture_3d<f32>;
        @group(0) @binding(3) var lut_samp: sampler;
        @group(0) @binding(4) var before_tex: texture_2d<f32>;
        @group(0) @binding(5) var<storage, read> frame: array<f32>;
        @group(0) @binding(6) var<storage, read> before_frame: array<f32>;

        fn image_dims(before: bool) -> vec2<i32> {
            if (before) {
                let width = i32(params.orient.z);
                if (width == 0) { return vec2<i32>(textureDimensions(before_tex)); }
                return vec2<i32>(width, i32(arrayLength(&before_frame)) / (3 * width));
            }
            let width = i32(params.orient.y);
            if (width == 0) { return vec2<i32>(textureDimensions(tex)); }
            return vec2<i32>(width, i32(arrayLength(&frame)) / (3 * width));
        }

        fn texel(before: bool, at: vec2<i32>) -> vec4<f32> {
            if (before) {
                let width = i32(params.orient.z);
                if (width == 0) { return textureLoad(before_tex, at, 0); }
                let i = 3 * (at.y * width + at.x);
                return vec4<f32>(before_frame[i], before_frame[i + 1], before_frame[i + 2], 1.0);
            }
            let width = i32(params.orient.y);
            if (width == 0) { return textureLoad(tex, at, 0); }
            let i = 3 * (at.y * width + at.x);
            return vec4<f32>(frame[i], frame[i + 1], frame[i + 2], 1.0);
        }

        // Working-space → display-profile LUT grid size, uploaded per LUT: the soft
        // proof uses a finer grid than the plain display transform.
        fn lut_coord(v: f32, n: f32) -> f32 {
            // Map a [0,1] value to the texture coord at the matching texel center.
            return (0.5 + clamp(v, 0.0, 1.0) * (n - 1.0)) / n;
        }

        fn cubic(v: f32) -> f32 {
            let x = abs(v);
            if (x < 1.0) {
                return 1.5 * x * x * x - 2.5 * x * x + 1.0;
            } else if (x < 2.0) {
                return -0.5 * x * x * x + 2.5 * x * x - 4.0 * x + 2.0;
            }
            return 0.0;
        }

        // Minification path. Bicubic reads a 4x4 window of a much denser grid, so it
        // is no more correct than bilinear there and costs four times the taps.
        fn sampleBilinear(before: bool, uv: vec2<f32>) -> vec4<f32> {
            let dims = image_dims(before);
            let fdims = vec2<f32>(f32(dims.x), f32(dims.y));
            let pixel = uv * fdims - 0.5;
            let ipos = floor(pixel);
            let fpos = fract(pixel);

            var col = vec4<f32>(0.0);
            for (var y = 0; y <= 1; y++) {
                for (var x = 0; x <= 1; x++) {
                    let coord = clamp(vec2<i32>(ipos + vec2<f32>(f32(x), f32(y))), vec2<i32>(0), dims - 1);
                    let wx = select(1.0 - fpos.x, fpos.x, x == 1);
                    let wy = select(1.0 - fpos.y, fpos.y, y == 1);
                    col += texel(before, coord) * (wx * wy);
                }
            }
            return col;
        }

        fn sampleBicubic(before: bool, uv: vec2<f32>) -> vec4<f32> {
            let dims = image_dims(before);
            let fdims = vec2<f32>(f32(dims.x), f32(dims.y));
            let pixel = uv * fdims - 0.5;
            let ipos = floor(pixel);
            let fpos = fract(pixel);

            var col = vec4<f32>(0.0);
            for (var y = -1; y <= 2; y++) {
                for (var x = -1; x <= 2; x++) {
                    let offset = vec2<f32>(f32(x), f32(y));
                    let c = clamp(vec2<i32>(ipos + offset), vec2<i32>(0), dims - 1);
                    let weight = cubic(f32(x) - fpos.x) * cubic(f32(y) - fpos.y);
                    col += texel(before, c) * weight;
                }
            }
            return col;
        }

        // finish.wgsl's falloff, on the crop as it stands on the canvas.
        fn vignette_gain(quad_uv: vec2<f32>) -> f32 {
            let full = params.vignette_px.xy;
            let center = full * 0.5;
            let px = (quad_uv - params.vignette_at.xy) / params.vignette_at.zw * full - 0.5;
            let off = abs(px - center);
            let d_radial = length(off) / max(length(center), 1.0);
            let d_rect = max(off.x / max(center.x, 1.0), off.y / max(center.y, 1.0));
            let d = mix(d_radial, d_rect, params.vignette.z);
            let midpoint = 1.0 - params.vignette.y;
            let t = clamp((d - midpoint) / max(1e-6, 1.0 - midpoint), 0.0, 1.0);
            return exp2(-params.vignette.x * 0.5 * (1.0 - cos(t * 3.14159265)));
        }

        // The point of a soft picture, whose photo lies at own, to show at the point at of the photo's place.
        fn on_photo(before: bool, own: vec4<f32>, at: vec2<f32>) -> vec2<f32> {
            let half_texel = 0.5 / (own.zw * vec2<f32>(image_dims(before)));
            return own.xy + clamp(params.place.xy + at * params.place.zw, half_texel, 1.0 - half_texel) * own.zw;
        }

        // The point of tex to show at uv. The border stays a border, whichever of the two photo rects is the larger.
        fn placed(uv: vec2<f32>) -> vec2<f32> {
            if (params.place.z == 0.0) {
                return uv;
            }
            let start = params.after_content.xy;
            let end = start + params.after_content.zw;
            let own = params.own_content;
            let photo = on_photo(false, own, (uv - start) / params.after_content.zw);
            let before = uv * own.xy / max(start, vec2<f32>(1e-6));
            let past = 1.0 - (1.0 - uv) * (1.0 - own.xy - own.zw) / max(1.0 - end, vec2<f32>(1e-6));
            return select(select(photo, before, uv < start), past, uv > end);
        }

        @fragment
        fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
            let on_film = params.film_x.w > 0.5;
            let quad = vec3<f32>(in.uv, 1.0);
            let film_uv = vec2<f32>(dot(params.film_x.xyz, quad), dot(params.film_y.xyz, quad)) / dot(params.film_z.xyz, quad);
            // Distance to the film's edge in screen pixels, for a smooth one.
            let inside = min(film_uv, 1.0 - film_uv) / max(fwidth(film_uv), vec2<f32>(1e-9));
            let mode = params.filt.y;
            var use_before = false;
            var b_uv = in.uv;
            if (mode > 0.5) {
                let c_uv = (in.uv - params.after_content.xy) / max(params.after_content.zw, vec2<f32>(1e-6));
                let in_content = c_uv.x >= 0.0 && c_uv.x <= 1.0 && c_uv.y >= 0.0 && c_uv.y <= 1.0;
                let orient = i32(round(params.orient.x));
                let rot = orient % 4;
                var split_u = c_uv.x;
                if (rot == 1) {
                    split_u = c_uv.y;
                } else if (rot == 2) {
                    split_u = 1.0 - c_uv.x;
                } else if (rot == 3) {
                    split_u = 1.0 - c_uv.y;
                }
                if (orient >= 4) {
                    split_u = 1.0 - split_u;
                }
                if (in_content && (mode > 1.5 || split_u < params.filt.z)) {
                    use_before = true;
                    b_uv = params.before_content.xy + c_uv * params.before_content.zw;
                    if (params.place.z != 0.0) {
                        b_uv = on_photo(true, params.before_content, c_uv);
                    }
                }
            }

            // filt.x >= 1 = magnifying, the only regime the extra taps buy anything.
            var col: vec4<f32>;
            if (use_before) {
                if (params.filt.w >= 1.0) {
                    col = sampleBicubic(true, b_uv);
                } else {
                    col = sampleBilinear(true, b_uv);
                }
            } else {
                let size = vec2<f32>(image_dims(false));
                let c = cos(params.turn.x);
                let s = sin(params.turn.x);
                let d = (in.uv - params.turn.yz) * size;
                let turned = params.turn.yz + vec2<f32>(c * d.x - s * d.y, s * d.x + c * d.y) / size;
                var uv = placed(select(in.uv, turned, params.turn.x != 0.0));
                if (on_film) {
                    uv = film_uv;
                }
                if (params.filt.x >= 1.0) {
                    col = sampleBicubic(false, uv);
                } else {
                    col = sampleBilinear(false, uv);
                }
            }
            if (params.vignette.x != 0.0) {
                col = vec4<f32>(col.rgb * vignette_gain(in.uv), col.a);
            }
            let on_paper = params.film_y.w > 0.5;
            if (on_paper) {
                let c_uv = (in.uv - params.after_content.xy) / params.after_content.zw;
                if (any(c_uv < vec2<f32>(0.0)) || any(c_uv > vec2<f32>(1.0))) {
                    col = vec4<f32>(params.bg.rgb, 1.0);
                }
            }
            let n = params.transform.w;
            let coord = vec3<f32>(lut_coord(col.r, n), lut_coord(col.g, n), lut_coord(col.b, n));
            let mapped = textureSampleLevel(lut_tex, lut_samp, coord, 0.0).rgb;
            if (on_film && !on_paper) {
                return vec4<f32>(mix(params.bg.rgb, mapped, clamp(min(inside.x, inside.y) + 0.5, 0.0, 1.0)), 1.0);
            }
            return vec4<f32>(mapped, col.a);
        }
        """
        shader = self.device.create_shader_module(code=shader_source)
        self._no_frame = self.device.create_buffer(size=16, usage=wgpu.BufferUsage.STORAGE)
        self.bind_group_layout = self.device.create_bind_group_layout(
            entries=[
                {
                    "binding": 0,
                    "visibility": wgpu.ShaderStage.FRAGMENT,
                    "texture": {
                        "sample_type": wgpu.TextureSampleType.unfilterable_float,
                        "view_dimension": wgpu.TextureViewDimension.d2,
                    },
                },
                {
                    "binding": 1,
                    "visibility": wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT,
                    "buffer": {
                        "type": wgpu.BufferBindingType.uniform,
                        "min_binding_size": 4 * _UNIFORM_FLOATS,
                    },
                },
                {
                    "binding": 2,
                    "visibility": wgpu.ShaderStage.FRAGMENT,
                    "texture": {
                        "sample_type": wgpu.TextureSampleType.float,
                        "view_dimension": wgpu.TextureViewDimension.d3,
                    },
                },
                {
                    "binding": 3,
                    "visibility": wgpu.ShaderStage.FRAGMENT,
                    "sampler": {"type": wgpu.SamplerBindingType.filtering},
                },
                {
                    "binding": 4,
                    "visibility": wgpu.ShaderStage.FRAGMENT,
                    "texture": {
                        "sample_type": wgpu.TextureSampleType.unfilterable_float,
                        "view_dimension": wgpu.TextureViewDimension.d2,
                    },
                },
                *(
                    {
                        "binding": binding,
                        "visibility": wgpu.ShaderStage.FRAGMENT,
                        "buffer": {"type": wgpu.BufferBindingType.read_only_storage},
                    }
                    for binding in (5, 6)
                ),
            ]
        )
        self.render_pipeline = self.device.create_render_pipeline(
            layout=self.device.create_pipeline_layout(bind_group_layouts=[self.bind_group_layout]),
            vertex={"module": shader, "entry_point": "vs_main"},
            primitive={
                "topology": wgpu.PrimitiveTopology.triangle_strip,
                "strip_index_format": wgpu.IndexFormat.uint32,
            },
            fragment={
                "module": shader,
                "entry_point": "fs_main",
                "targets": [{"format": format}],
            },
        )

    @staticmethod
    def _norm_rect(rect: Optional[Tuple[int, int, int, int]], size: Tuple[int, int]) -> Tuple[float, float, float, float]:
        w, h = float(max(1, size[0])), float(max(1, size[1]))
        if rect is not None and rect[2] > 0 and rect[3] > 0:
            return (rect[0] / w, rect[1] / h, rect[2] / w, rect[3] / h)
        return (0.0, 0.0, 1.0, 1.0)

    def _draw_frame(self) -> None:
        self._draw_asked = False
        if not self.render_pipeline or not self.context:
            return
        if (
            self.current_texture_view is not None
            and getattr(self.parent(), "_compare_awaiting_edit", False)
            and not (self.compare_mode_code == 2 and self.before_texture_view is not None)
        ):
            return
        if self._current_texture is None:
            self._encode_and_submit()
            return
        with self._current_texture.draw_lock:
            self._encode_and_submit()

    def _encode_and_submit(self) -> None:
        try:
            current_tex = self.context.get_current_texture()
        except (RuntimeError, wgpu.GPUError) as exc:
            # Swapchain unavailable during resize, so skip the frame
            logger.debug("swapchain unavailable during resize: %s", exc)
            return

        if current_tex is None:
            return

        self.film_on_screen()
        self._film_drawn = self.film, self._bitmap()
        bind_group, sharp = None, False
        active_mode = float(self.compare_mode_code if self.before_texture_view is not None else 0)
        use_before_geom = active_mode > 1.5 and (
            self.current_texture_view is None or getattr(self.parent(), "_compare_awaiting_edit", False)
        )
        tex_view = self.before_texture_view if use_before_geom else self.current_texture_view
        if tex_view is not None:
            ww, wh = float(current_tex.width), float(current_tex.height)
            rot = self.display_rotation % 4
            flip_h = self.display_flip_h
            orient = float(rot + (4 if flip_h else 0))
            geom_size = texture_size = self.before_image_size if use_before_geom else self.image_size
            geom_rect = self.before_content_rect if use_before_geom else self.after_content_rect
            place = self.place if self.film is None and not use_before_geom else None
            own, part = (0.0,) * 4, (0.0,) * 4
            if place is not None:
                own, part = self._norm_rect(geom_rect, geom_size), place.part
                geom_size, geom_rect = place.size, place.rect
            raw_iw, raw_ih = float(max(1, geom_size[0])), float(max(1, geom_size[1]))
            iw, ih = (raw_ih, raw_iw) if rot % 2 == 1 else (raw_iw, raw_ih)
            fw, fh, fx, fy, pw, ph = (iw, ih, 0.0, 0.0, iw, ih)
            film_rows, around, vignette = (0.0,) * 12, self._bg, (0.0,) * 12
            if self.film is not None:
                fw, fh, fx, fy, pw, ph = self.film.placement
                iw = (raw_ih if self.film.sideways else raw_iw) / self.film.covers[0]

            dpr = self.devicePixelRatioF()
            margin_px = 2.0 * self.fit_margin * dpr
            r = min(max(1.0, ww - margin_px) / fw, max(1.0, wh - margin_px) / fh)
            nw, nh = pw * r, ph * r

            nx = (ww - fw * r) / 2.0 + fx * r
            ny = (wh - fh * r) / 2.0 + fy * r
            if self.film is not None:
                # The quad covers the paper, or the turned film, which reaches past the frame.
                x1, y1, x2, y2 = self.film.bounds()
                nx, ny, nw, nh = nx + x1 * nw, ny + y1 * nh, (x2 - x1) * nw, (y2 - y1) * nh
                m = self.film.to_texture @ self.film.to_film @ np.array([[x2 - x1, 0.0, x1], [0.0, y2 - y1, y1], [0.0, 0.0, 1.0]])
                film_rows = (*m[0], 1.0, *m[1], 0.0 if self.film.paper is None else 1.0, *m[2], 0.0)
                orient = 0.0

            ax, ay, aw, ah = self._norm_rect(geom_rect, geom_size)
            if self.film is not None:
                cx1, cy1, cx2, cy2 = self.film.crop
                crop = (cx1 - x1) / (x2 - x1), (cy1 - y1) / (y2 - y1), (cx2 - cx1) / (x2 - x1), (cy2 - cy1) / (y2 - y1)
                stops, size, roundness = self.film.vignette
                vignette = (stops * WORKING_INV_GAMMA, size, roundness, 0.0, *crop, *self.film.crop_size(), 0.0, 0.0)
                if self.film.paper is not None:
                    around = self.film.paper
                    ax, ay, aw, ah = crop
            bx, by, bw, bh = self._norm_rect(self.before_content_rect, self.before_image_size)
            biw, bih = float(max(1, self.before_image_size[0])), float(max(1, self.before_image_size[1]))
            eff_aw, eff_ah = (ah, aw) if rot % 2 == 1 else (aw, ah)
            eff_bw, eff_bh = (bih * bh, biw * bw) if rot % 2 == 1 else (biw * bw, bih * bh)
            before_scale = min(
                (nw * self.zoom * eff_aw) / max(1.0, eff_bw),
                (nh * self.zoom * eff_ah) / max(1.0, eff_bh),
            )

            before_view = self.before_texture_view if self.before_texture_view is not None else self._dummy_before_view
            # An image comes as a texture view or, from an RgbFrame, as a buffer. The other binding takes a dummy.
            frame, before_frame = (isinstance(view, wgpu.GPUBuffer) for view in (tex_view, before_view))

            self.device.queue.write_buffer(
                self.uniform_buffer,
                0,
                struct.pack(
                    f"{_UNIFORM_FLOATS}f",
                    (nx / ww) * 2.0 - 1.0,
                    1.0 - (ny / wh) * 2.0,
                    (nw / ww) * 2.0,
                    (nh / wh) * 2.0,
                    self.zoom,
                    self.pan_x,
                    self.pan_y,
                    float(self._lut_n),
                    # Screen pixels per image pixel: r fits the image, zoom scales it.
                    r * (pw / iw) * self.zoom,
                    active_mode,
                    self.compare_split,
                    before_scale,
                    ax,
                    ay,
                    aw,
                    ah,
                    bx,
                    by,
                    bw,
                    bh,
                    orient,
                    float(texture_size[0]) if frame else 0.0,
                    float(self.before_image_size[0]) if before_frame else 0.0,
                    0.0,
                    self._turn(),
                    *self._pivot,
                    0.0,
                    *film_rows,
                    *around,
                    1.0,
                    *vignette,
                    *own,
                    *part,
                ),
            )

            try:
                bind_group = self.device.create_bind_group(
                    layout=self.bind_group_layout,
                    entries=[
                        {"binding": 0, "resource": self._dummy_before_view if frame else tex_view},
                        {
                            "binding": 1,
                            "resource": {
                                "buffer": self.uniform_buffer,
                                "offset": 0,
                                "size": 4 * _UNIFORM_FLOATS,
                            },
                        },
                        {"binding": 2, "resource": self.lut_view},
                        {"binding": 3, "resource": self.lut_sampler},
                        {"binding": 4, "resource": self._dummy_before_view if before_frame else before_view},
                        {"binding": 5, "resource": tex_view if frame else self._no_frame},
                        {"binding": 6, "resource": before_view if before_frame else self._no_frame},
                    ],
                )
                sharp = not use_before_geom and self._prepare_sharp(ww, wh)
            except (RuntimeError, wgpu.GPUError) as exc:
                # Skip the whole render pass rather than submitting LoadOp.clear alone,
                # which would overwrite the canvas with a single black frame.
                logger.debug("stale texture view during draw: %s", exc)
                return

        enc = self.device.create_command_encoder()
        pass_enc = enc.begin_render_pass(
            color_attachments=[
                {
                    "view": current_tex.create_view(),
                    "load_op": wgpu.LoadOp.clear,
                    "store_op": wgpu.StoreOp.store,
                    "clear_value": (*self._bg, 1),
                }
            ]
        )
        if bind_group is not None:
            pass_enc.set_pipeline(self.render_pipeline)
            pass_enc.set_bind_group(0, bind_group)
            pass_enc.draw(4, 1, 0, 0)
        if sharp and self._sharp_layer is not None:
            self._sharp_layer.draw(pass_enc)

        try:
            pass_enc.end()
            self.device.queue.submit([enc.finish()])
        except (RuntimeError, wgpu.GPUError) as exc:
            logger.debug("stale texture view during submit: %s", exc)
