"""The whole film while Fine Rotation turns it: the canvas zooms out until the turned film fits, and the crop
box stands upright inside it. The texture holds the film before the turn, and the shader turns it."""

from dataclasses import dataclass, field, fields, replace
from typing import Optional, Tuple

import negpy_core
import numpy as np

from negpy.features.geometry.logic import crop_roi, frame_to_film_matrix
from negpy.features.geometry.models import GeometryConfig
from negpy.domain.models import WorkspaceConfig
from negpy.kernel.image.logic import WORKING_INV_GAMMA
from negpy.kernel.system.config import render_scale_factor
from negpy.services.export.print import PrintService
from negpy.services.rendering.gpu_engine import GPUEngine

# (fit w, fit h, x, y, w, h): the area fitted to the canvas, and the frame's rect inside its units.
Placement = Tuple[float, float, float, float, float, float]
NormRect = Tuple[float, float, float, float]

# The film keeps one size on screen up to this angle, and gets smaller past it.
_STEADY_DEGREES = 3.0


def _map(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    p = np.column_stack([points, np.ones(len(points))]) @ matrix.T
    return p[:, :2] / p[:, 2:]


def _box(points: np.ndarray) -> NormRect:
    (x1, y1), (x2, y2) = points.min(axis=0), points.max(axis=0)
    return float(x1), float(y1), float(x2), float(y2)


def _inside(points: np.ndarray) -> np.ndarray:
    return np.all((points >= -1e-6) & (points <= 1.0 + 1e-6), axis=1)


def _corners(rect: NormRect) -> np.ndarray:
    x1, y1, x2, y2 = rect
    return np.array([(x1, y1), (x2, y1), (x2, y2), (x1, y2)], dtype=float)


_WHOLE: NormRect = (0.0, 0.0, 1.0, 1.0)

# Of a picture, how much can show the edge pixels of an earlier print until its own render lands.
_MOST_LACKING = 0.15

# A counterclockwise quarter turn and the two flips of the 0..1 square, as np.rot90, np.fliplr and np.flipud.
_QUARTER = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
_FLIP_H = np.array([[-1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
_FLIP_V = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 1.0], [0.0, 0.0, 1.0]])


def _oriented(geometry: GeometryConfig) -> np.ndarray:
    """Source -> film as `geometry` stands it, both 0..1."""
    m = np.linalg.matrix_power(_QUARTER, geometry.rotation % 4)
    m = _FLIP_H @ m if geometry.flip_horizontal else m
    return _FLIP_V @ m if geometry.flip_vertical else m


def film_to_texture(geometry: GeometryConfig, rendered: GeometryConfig) -> np.ndarray:
    """Film under `geometry` -> a texture rendered under `rendered`, a quarter turn or flip apart until its render lands."""
    return _oriented(rendered) @ np.linalg.inv(_oriented(geometry))


def print_to_texture(geometry: GeometryConfig, rendered: GeometryConfig, shape: Tuple[int, ...], picture: NormRect) -> np.ndarray:
    """A print under `geometry`, with its picture at `picture` (x, y, w, h) -> a film texture rendered under `rendered`, both 0..1."""
    view = film_view(geometry, shape)
    (x1, y1, x2, y2), (x, y, w, h) = view.crop, picture
    to_frame = np.array([[(x2 - x1) / w, 0.0, x1 - x * (x2 - x1) / w], [0.0, (y2 - y1) / h, y1 - y * (y2 - y1) / h], [0.0, 0.0, 1.0]])
    return film_to_texture(geometry, rendered) @ view.to_film @ to_frame


@dataclass(frozen=True)
class FilmView:
    """`crop` is in the frame's 0..1 coordinates, where the turned film's corners reach past 0 and 1."""

    placement: Placement
    crop: NormRect
    to_film: np.ndarray  # frame (0..1) -> film (0..1), both as the canvas shows them
    to_texture: np.ndarray = field(default_factory=lambda: np.eye(3))  # see film_to_texture
    # The border's color, before the display LUT. Set when the view is the print: the crop on its paper, and no film around it.
    paper: Optional[Tuple[float, float, float]] = None
    # The crop as the crop tool draws it, or None without one.
    rect: Optional[NormRect] = None
    # Of the frame's width and height, what the texture covers: less than 1 when an earlier print stands in for the film.
    covers: Tuple[float, float] = (1.0, 1.0)
    # (stops, size, roundness) of the edit's vignette. The film is rendered without it, and the canvas draws it on the crop.
    vignette: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    @property
    def sideways(self) -> bool:
        return abs(self.to_texture[0, 0]) < 0.5

    @property
    def layout(self) -> tuple:
        """The `print_layout` that `film_view` takes, of the crop as this view has it."""
        (fit_w, fit_h, x, y, w, h), (x1, y1, x2, y2) = self.placement, self.crop
        return (fit_w, fit_h), (x + x1 * w, y + y1 * h, (x2 - x1) * w, (y2 - y1) * h)

    def same_as(self, other: Optional["FilmView"]) -> bool:
        return other is not None and all(np.array_equal(getattr(self, f.name), getattr(other, f.name)) for f in fields(self))

    def laid_out_as(self, other: "FilmView") -> bool:
        """Whether the two differ in their turn only, so that marks for one can be drawn for the other."""
        return self.paper == other.paper and self.covers == other.covers and np.array_equal(self.to_texture, other.to_texture)

    def outline(self) -> np.ndarray:
        """The film's corners, in the frame's 0..1 coordinates."""
        return _map(np.linalg.inv(self.to_film), _corners(_WHOLE))

    def on_film(self, x: float, y: float) -> Tuple[float, float]:
        """A point of the frame, in the film's 0..1 coordinates. Outside the film it is past 0 or 1."""
        ((u, v),) = _map(self.to_film, np.array([(x, y)], dtype=float))
        return float(u), float(v)

    def crop_size(self) -> Tuple[float, float]:
        """Of the crop, in pixels of the frame."""
        (x1, y1, x2, y2), (w, h) = self.crop, self.placement[4:]
        return (x2 - x1) * w, (y2 - y1) * h

    def vignetted(self, colors: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Encoded `colors` of the film at (u, v), with the vignette as the canvas shader draws it (finish.wgsl)."""
        stops, size, roundness = self.vignette
        if stops == 0.0:
            return colors
        x, y = _map(np.linalg.inv(self.to_film), np.column_stack([u, v])).T
        (x1, y1, x2, y2), (cw, ch) = self.crop, self.crop_size()
        half = cw / 2.0, ch / 2.0
        off_x, off_y = np.abs((x - x1) / (x2 - x1) * cw - 0.5 - half[0]), np.abs((y - y1) / (y2 - y1) * ch - 0.5 - half[1])
        radial = np.hypot(off_x, off_y) / max(1.0, float(np.hypot(*half)))
        square = np.maximum(off_x / max(1.0, half[0]), off_y / max(1.0, half[1]))
        d = radial + (square - radial) * roundness
        t = np.clip((d - (1.0 - size)) / max(1e-6, size), 0.0, 1.0)
        gain = np.exp2(-stops * 0.5 * (1.0 - np.cos(t * np.pi)) * WORKING_INV_GAMMA)
        return np.minimum(colors * gain[:, None], 1.0).astype(colors.dtype)

    def vignetted_part(self, part: np.ndarray, left: int, top: int, size: Tuple[int, int]) -> np.ndarray:
        """`part` of the film's pixels, from (left, top) of a film of `size` (w, h), with the vignette."""
        if self.vignette[0] == 0.0:
            return part
        h, w = part.shape[:2]
        v, u = np.mgrid[top : top + h, left : left + w]
        colors = self.vignetted(part.reshape(h * w, -1), (u.ravel() + 0.5) / size[0], (v.ravel() + 0.5) / size[1])
        return colors.reshape(part.shape)

    def turned(self, plane: np.ndarray) -> np.ndarray:
        """A plane over the film, as it lies on the turned frame. Past the film it repeats the edge, as a print does.
        An earlier print that stands in for the film stays as it is."""
        if self.covers != (1.0, 1.0):
            return plane
        h, w = plane.shape[:2]
        return self._laid_out(plane, (w, h), (0.0, 0.0, w, h))

    def _laid_out(self, plane: np.ndarray, size: Tuple[int, int], frame: Tuple[float, float, float, float]) -> np.ndarray:
        """A plane over the film, on a picture of `size` (w, h) where the turned frame has the rect `frame` (x, y, w, h)."""
        (h, w), (x, y, fw, fh) = plane.shape[:2], frame
        to_plane = np.array([[w, 0.0, -0.5], [0.0, h, -0.5], [0.0, 0.0, 1.0]])
        to_picture = np.array([[fw, 0.0, x - 0.5], [0.0, fh, y - 0.5], [0.0, 0.0, 1.0]])
        m = to_picture @ np.linalg.inv(self.to_film) @ np.linalg.inv(to_plane)
        return negpy_core.warp_perspective(np.ascontiguousarray(plane, dtype=np.float32), m, size)

    def picture(self, film: np.ndarray) -> np.ndarray:
        """The film's pixels as the canvas shows them, with the vignette: the turned frame, or the print on its paper."""
        h, w = film.shape[:2]
        pixels = self.vignetted_part(film, 0, 0, (w, h))
        if self.paper is None:
            return self.turned(pixels)
        fit_w, fit_h, x, y, fw, fh = self.placement
        out = np.empty((round(fit_h), round(fit_w), film.shape[2]), np.float32)
        out[..., :3] = self.paper
        x1, y1, x2, y2 = self.crop
        left, top, right, bottom = round(x + x1 * fw), round(y + y1 * fh), round(x + x2 * fw), round(y + y2 * fh)
        out[top:bottom, left:right] = self._laid_out(pixels, (right - left, bottom - top), (x - left, y - top, fw, fh))
        return out

    def shown(self) -> np.ndarray:
        """The corners of the part of the picture on screen, in the frame's 0..1 coordinates."""
        return self.outline() if self.paper is None else _corners(self.crop)

    def bounds(self) -> NormRect:
        """What the canvas draws, in the frame's 0..1 coordinates: the turned film, or the paper."""
        if self.paper is None:
            return _box(self.outline())
        fit_w, fit_h, x, y, w, h = self.placement
        return -x / w, -y / h, (fit_w - x) / w, (fit_h - y) / h

    def _moved(self, m: np.ndarray, swaps: bool) -> "FilmView":
        """The view after a quarter turn or flip `m` of the 0..1 square."""
        fw, fh, x, y, w, h = self.placement
        fit = (fh, fw) if swaps else (fw, fh)
        x1, y1, x2, y2 = _box(_map(m, _corners((x / fw, y / fh, (x + w) / fw, (y + h) / fh))))
        placement = (*fit, x1 * fit[0], y1 * fit[1], (x2 - x1) * fit[0], (y2 - y1) * fit[1])
        return replace(
            self,
            placement=placement,
            crop=_box(_map(m, _corners(self.crop))),
            rect=None if self.rect is None else _box(_map(m, _corners(self.rect))),
            to_film=m @ self.to_film @ np.linalg.inv(m),
            to_texture=self.to_texture @ np.linalg.inv(m),
            covers=self.covers[::-1] if swaps else self.covers,
        )

    def rotated(self, turns: int) -> "FilmView":
        """After `turns` counterclockwise quarter turns, as np.rot90."""
        return self._moved(np.linalg.matrix_power(_QUARTER, turns % 4), turns % 2 == 1)

    def flipped(self, horizontal: bool) -> "FilmView":
        return self._moved(_FLIP_H if horizontal else _FLIP_V, False)


def film_view(geometry: GeometryConfig, shape: Tuple[int, ...], print_layout: Optional[tuple] = None, film_scale: float = 1.0) -> FilmView:
    """The view of a source of `shape` under `geometry`. With `print_layout`, (buffer size, picture rect) of the
    print, the crop keeps the print's place instead, with the film `film_scale` times its size: a zoomed-in canvas."""
    h, w = shape[:2] if geometry.rotation % 2 == 0 else (shape[1], shape[0])
    y1, y2, x1, x2 = crop_roi(geometry, (h, w), render_scale_factor((h, w))) or (0, h, 0, w)
    view = FilmView((w, h, 0.0, 0.0, w, h), (x1 / w, y1 / h, x2 / w, y2 / h), frame_to_film_matrix(geometry, w, h), rect=geometry.crop_rect)
    if print_layout is not None:
        (fit_w, fit_h), (ox, oy, cw, ch) = print_layout
        x, y = ox + cw / 2 - film_scale * (x1 + x2) / 2, oy + ch / 2 - film_scale * (y1 + y2) / 2
        return replace(view, placement=(fit_w, fit_h, x, y, film_scale * w, film_scale * h))
    steady = replace(geometry, fine_rotation=_STEADY_DEGREES, converge_v=0.0, converge_h=0.0)
    reach = np.vstack([view.outline(), replace(view, to_film=frame_to_film_matrix(steady, w, h)).outline(), _corners(_WHOLE)])
    # Even on both sides, so the frame's center stays in the middle of the canvas.
    fit_w, fit_h = 2.0 * np.abs(reach - 0.5).max(axis=0) * (w, h)
    return replace(view, placement=(float(fit_w), float(fit_h), float(fit_w - w) / 2.0, float(fit_h - h) / 2.0, w, h))


def print_view(config: WorkspaceConfig, shape: Tuple[int, ...], long_edge: float) -> FilmView:
    """The view of a source of `shape` that is laid out as its print, for the time until that print is rendered."""
    view = film_view(config.geometry, shape)
    (x1, y1, x2, y2), (w, h) = view.crop, view.placement[4:]
    crop = round((x2 - x1) * w), round((y2 - y1) * h)
    if max(crop) < 10:
        return view  # layout_dims has no paper for a picture this small
    paper_w, paper_h, content_w, content_h, left, top, _dpi = GPUEngine.layout_dims(config, *crop, long_edge)
    w, h = content_w / (x2 - x1), content_h / (y2 - y1)
    color = PrintService.effective_border_color(config.finish, config.toning).lstrip("#")
    paper = (int(color[0:2], 16) / 255.0, int(color[2:4], 16) / 255.0, int(color[4:6], 16) / 255.0)
    return replace(view, placement=(paper_w, paper_h, left - x1 * w, top - y1 * h, w, h), paper=paper)


def print_as(shown: FilmView, coming: FilmView) -> Optional[FilmView]:
    """The print `coming` until it is rendered, from the pixels of the one rendered as `shown`, in place of the film.
    None where these pixels lack much of it, because its crop is wider or in another place."""
    x1, y1, x2, y2 = shown.crop
    from_print = shown.to_film @ np.array([[x2 - x1, 0.0, x1], [0.0, y2 - y1, y1], [0.0, 0.0, 1.0]])
    film = replace(coming, to_film=np.linalg.inv(from_print) @ coming.to_film, covers=(x2 - x1, y2 - y1))
    if film.paper is not None:
        x1, y1, x2, y2 = film.crop
        x, y = np.meshgrid(np.linspace(x1, x2, 25), np.linspace(y1, y2, 25))
        on_photo, on_print = (_inside(_map(m, np.column_stack([x.ravel(), y.ravel()]))) for m in (coming.to_film, film.to_film))
        if np.mean(on_photo & ~on_print) > _MOST_LACKING:
            return None
    return film


def print_film_scale(view: FilmView, print_layout: tuple) -> float:
    """Print pixels per frame pixel."""
    (_size, (_ox, _oy, cw, ch)), (x1, y1, x2, y2) = print_layout, view.crop
    w, h = view.placement[4:]
    return min(cw / ((x2 - x1) * w), ch / ((y2 - y1) * h))
