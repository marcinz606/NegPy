# SPDX-License-Identifier: GPL-3.0-or-later
"""Film scans on the Canon CanoScan 9000F and 9000F Mark II, over SANE's `pixma` backend.

The `pixma` option list does not describe the transparency unit, so these rules replace the
generic SANE path:

- Film is always 16 bits per channel, and there is no `depth` option.
- The options report the flatbed area. The film light ends at 147.6 mm across, and the driver
  cuts a film scan at 250.6 mm along the bed.
- Infrared is a scan `mode` at 600 to 2400 dpi, read in a second pass.
- The lens draws the infrared image a little smaller than the color image, around the middle of
  the bed, so the distance between the two changes across the film.
- The carriage does not stop at the same place twice, and it can slip at the start of a pass, so
  the distance along the film comes from the dust in each scan.
- The unit ends a scan only when the device closes, so each pass opens the device again.

The unit takes a whole film holder and cannot tell when the film changes. A low-resolution pass
finds the frames, and each frame is then a scan of its own rectangle.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable, Iterator
from contextlib import AbstractContextManager
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any

import negpy_core
import numpy as np

from negpy.infrastructure.loaders.coolscan import canoscan_info
from negpy.infrastructure.scanners.base import ScannerCapabilities, ScannerDevice
from negpy.infrastructure.scanners.holder_frames import FrameRect, find_frames
from negpy.infrastructure.scanners.params import FILM_TYPES, ScanParams, film_reads_positive
from negpy.infrastructure.scanners.result import ScanResult
from negpy.infrastructure.scanners.roll import RollPreview
from negpy.kernel.system.i18n import tr
from negpy.kernel.system.logging import get_logger

logger = get_logger(__name__)

_DEVICE_PREFIXES = ("pixma:04a91908", "pixma:04a9190d")

BED_WIDTH_MM = 147.0
BED_HEIGHT_MM = 250.0
PREVIEW_DPI = 300
_IR_DPI = (600, 1200, 2400)
_IR_SHRINK = 0.0067
_IR_CENTER_MM = 107.5
_IR_MARGIN_MM = 0.508  # read beside the frame, a whole number of pixels at every resolution
_FRAME_PITCH_MM = 38.0

_SLIP_REACH_MM = 0.05
_SLIP_BAND_MM = 1.0
_SLIP_EDGE = 0.06  # log step in the infrared that marks the edge of a defect
_SLIP_EDGES_MIN = 50
_SLIP_EDGES_MAX = 200_000
_SLIP_MATCH = 0.2  # a weaker match is film grain or the edge of the film
_SLIP_CHANGE = 0.2  # match that a change of the slip must gain

_SOURCE = "Transparency Unit"
_COLOR = "Color"
_INFRARED = "Infrared"


_OPAQUE = 0.5  # of the infrared through clear film; only a mount or the holder is darker over an area
_OPAQUE_CONTACT = 0.1  # of the outline of the scan, more than a hair at the edge covers
_OPAQUE_BLUR_MM = 0.2


def is_canoscan_9000f(device_id: str) -> bool:
    """`device_id` without a `net:<host>:` prefix."""
    return device_id.lower().startswith(_DEVICE_PREFIXES)


def film_capabilities(caps: ScannerCapabilities) -> ScannerCapabilities:
    """`caps` as the option list gives them, corrected for the transparency unit."""
    return replace(
        caps,
        ir_channel=True,
        supported_depths=(16,),
        dpi_fixed=True,
        max_area_mm=(24.0, 36.0),  # one frame, because every scan is a frame of the holder
        frame_pitch_mm=_FRAME_PITCH_MM,
        roll_discovery=True,
        strip_pass=True,
        manual_holder=True,
        film_types=tuple(FILM_TYPES),
    )


@dataclass
class MeasuredHolder:
    """The frames of one holder, and the pass they were found on."""

    preview: np.ndarray
    frames: list[FrameRect]
    positive: bool
    #: Frames already scanned. A second request for one can mean that the film was changed.
    scanned: set[int] = field(default_factory=set)


def nudged(rect: FrameRect, offset_mm: float) -> FrameRect:
    """`rect` moved along the film and kept on the bed."""
    offset = max(-rect.top, min(offset_mm, BED_HEIGHT_MM - rect.bottom))
    return replace(rect, top=rect.top + offset, bottom=rect.bottom + offset)


def cropped(rect: FrameRect, window: tuple[float, float, float, float] | None) -> FrameRect:
    if window is None:
        return rect
    x1, y1, x2, y2 = window
    return FrameRect(
        left=rect.left + min(x1, x2) * rect.width,
        top=rect.top + min(y1, y2) * rect.height,
        right=rect.left + max(x1, x2) * rect.width,
        bottom=rect.top + max(y1, y2) * rect.height,
    )


def infrared_dpi(dpi: int) -> int:
    """The infrared resolution for a color scan at `dpi`: the same, or the nearest one there is."""
    return max(_IR_DPI[0], min(dpi, _IR_DPI[-1]))


def _infrared_rect(rect: FrameRect) -> FrameRect:
    """`rect` with a margin at the sides, which holds the infrared of the first and last columns."""
    return replace(rect, left=max(0.0, rect.left - _IR_MARGIN_MM), right=min(BED_WIDTH_MM, rect.right + _IR_MARGIN_MM))


def _darkest(plane: np.ndarray, edges: np.ndarray, pixel: float) -> tuple[np.ndarray, np.ndarray]:
    """The minimum of the rows of `plane` between each two `edges`, and which results it covers.
    `pixel` is the size of a result row in rows of `plane`."""
    at = np.floor(edges + min(0.5, pixel / 2)).astype(int)
    first, count = at[:-1], np.maximum(np.diff(at), 1)
    last = len(plane) - 1
    out = plane[np.clip(first, 0, last)]
    for step in range(1, int(count.max())):
        more = np.flatnonzero(count > step)
        out[more] = np.minimum(out[more], plane[np.clip(first[more] + step, 0, last)])
    return out, (first >= 0) & (first <= last)


def infrared_on_color(
    ir: np.ndarray, shape: tuple[int, int], *, dpi: int, ir_dpi: int, left: float, ir_left: float
) -> tuple[np.ndarray, np.ndarray]:
    """The infrared plane on the pixel grid of the color scan, and the mask of pixels it covers.

    `left` and `ir_left` are the left edges of the two scans on the bed, in mm. No pixel is
    interpolated and none is skipped, because both make the dip of a thin defect shallower.
    """
    height, width = shape
    pixel = ir_dpi / dpi
    across = left + np.arange(width + 1) * 25.4 / dpi
    across -= _IR_SHRINK * (_IR_CENTER_MM - across)
    rows, row_ok = _darkest(ir, np.arange(height + 1) * pixel, pixel)
    columns, column_ok = _darkest(rows.T, (across - ir_left) * ir_dpi / 25.4, pixel)
    return np.ascontiguousarray(columns.T), np.outer(row_ok, column_ok)


def _log_step(plane: np.ndarray, rows: np.ndarray | slice, columns: np.ndarray | slice, half: int) -> np.ndarray:
    """The change of log `plane` along the film, from `half` rows before each place to `half` rows after it.
    `rows` counts from row `half`."""
    if isinstance(rows, slice):
        ahead, behind = plane[rows.start + 2 * half : rows.stop + 2 * half, columns], plane[rows, columns]
    else:
        ahead, behind = plane[rows + 2 * half, columns], plane[rows, columns]
    step = np.log(ahead.astype(np.float32) + 1.0) - np.log(behind.astype(np.float32) + 1.0)
    return np.clip(step, -0.5, 0.5)


def carriage_slip(red: np.ndarray, ir: np.ndarray, dpi: int) -> np.ndarray:
    """How many rows each row of `ir` lies before its place in `red`, from the edges of the defects that both show.

    A band without defects takes the value of the band beside it, and a scan without defects gives 0.
    """
    height = len(red)
    half = max(1, round(dpi / 1200))
    reach = max(1, int(np.ceil(_SLIP_REACH_MM * dpi / 25.4)))
    bands = max(1, round(height * 25.4 / dpi / _SLIP_BAND_MM))
    edges = np.linspace(0, height, bands + 1).astype(int)
    slips = np.arange(-reach, reach + 1)
    match = np.zeros((bands, len(slips)))
    for band in range(bands):
        first, last = max(edges[band] - half, reach), min(edges[band + 1] - half, height - 2 * half - reach)
        if last <= first:
            continue
        step = _log_step(ir, slice(first, last), slice(None), half)
        y, x = np.nonzero(np.abs(step) > _SLIP_EDGE)
        if len(y) < _SLIP_EDGES_MIN:
            continue
        thin = slice(None, None, len(y) // _SLIP_EDGES_MAX + 1)
        y, x = y[thin], x[thin]
        defect = step[y, x]
        for at, slip in enumerate(slips):
            seen = _log_step(red, first + y - slip, x, half)
            match[band, at] = float(defect @ seen) / (float(np.sqrt((defect @ defect) * (seen @ seen))) + 1e-9)
    match[match.max(axis=1) < _SLIP_MATCH] = 0.0

    # The path through the bands with the best match, where each change of the slip has a cost.
    change = _SLIP_CHANGE * (slips[:, None] != slips[None, :])
    # Without a match, the path stays at no slip.
    best = match[0] - 1e-6 * np.abs(slips)
    came_from = []
    for row in match[1:]:
        options = best[None, :] - change
        came_from.append(options.argmax(axis=1))
        best = options.max(axis=1) + row
    path = [int(best.argmax())]
    for previous in reversed(came_from):
        path.append(int(previous[path[-1]]))
    return np.repeat(slips[path[::-1]], np.diff(edges))


def without_slip(red: np.ndarray, ir: np.ndarray, covered: np.ndarray, dpi: int) -> tuple[np.ndarray, np.ndarray]:
    """`ir` and its `covered` mask with each row on its place in `red`. It moves whole rows only."""
    slip = carriage_slip(red, ir, dpi)
    if not slip.any():
        return ir, covered
    logger.info("Infrared moved along the film by %s rows", sorted(set(slip.tolist())))
    rows = np.arange(len(ir)) + slip
    inside = (rows >= 0) & (rows < len(ir))
    rows = np.clip(rows, 0, len(ir) - 1)
    return ir[rows], covered[rows] & inside[:, None]


def without_holder(ir: np.ndarray, dpi: int) -> np.ndarray:
    """`ir` with the mount or the holder at its edge at 0, which dust detection reads as no film."""
    step = max(1, dpi // 600)
    small = ir[::step, ::step]
    dark = (small < _OPAQUE * float(np.percentile(small, 95))).astype(np.uint8)
    count, labels, _, _ = negpy_core.connected_components_with_stats(np.ascontiguousarray(dark), 8)
    outline = np.concatenate([labels[0], labels[-1], labels[1:-1, 0], labels[1:-1, -1]])
    contact = np.bincount(outline, minlength=count) / len(outline)
    contact[0] = 0.0
    opaque = (contact > _OPAQUE_CONTACT)[labels]
    if not opaque.any():
        return ir
    blur = _OPAQUE_BLUR_MM * dpi / step / 25.4
    film = negpy_core.distance_transform(np.ascontiguousarray(~opaque, dtype=np.uint8), 2, 5) > blur
    whole = np.repeat(np.repeat(film, step, axis=0), step, axis=1)[: ir.shape[0], : ir.shape[1]]
    return np.where(whole, ir, ir.dtype.type(0))


class CanoScan9000F:
    """The film path of one SaneBackend: it measures a holder and scans its frames.

    `opened(device_id)` gives a device that has run no pass, and `snap(dev, progress)` reads one
    pass from it.
    """

    def __init__(
        self,
        opened: Callable[[str], AbstractContextManager[Any]],
        snap: Callable[[Any, Callable[[float], None]], np.ndarray],
    ) -> None:
        self._opened = opened
        self._snap = snap
        self._holders: dict[str, MeasuredHolder] = {}

    def measure(self, device_id: str, *, film_type: str, progress: Callable[..., None] | None, cancel: threading.Event) -> MeasuredHolder:
        self._holders.pop(device_id, None)
        bed = FrameRect(0.0, 0.0, BED_WIDTH_MM, BED_HEIGHT_MM)
        preview = self._pass(device_id, bed, PREVIEW_DPI, _COLOR, tr("Detecting frames"), progress, cancel)
        positive = film_reads_positive(film_type)
        holder = MeasuredHolder(preview=preview, frames=find_frames(preview, PREVIEW_DPI, positive=positive), positive=positive)
        logger.info("Detected %d frames on %s", len(holder.frames), device_id)
        self._holders[device_id] = holder
        return holder

    def scan(
        self,
        device_id: str,
        model: str,
        params: ScanParams,
        progress: Callable[..., None] | None,
        cancel: threading.Event,
    ) -> ScanResult:
        if cancel.is_set():
            raise RuntimeError(tr("Scan cancelled before start"))
        frame = 1 if params.frame is None else int(params.frame)
        holder = self._holders.get(device_id)
        if holder is None or frame in holder.scanned or holder.positive != film_reads_positive(params.film_type):
            holder = self.measure(device_id, film_type=params.film_type, progress=progress, cancel=cancel)
        if not holder.frames:
            raise RuntimeError(tr("No frames were detected on the loaded film"))
        if not 1 <= frame <= len(holder.frames):
            raise RuntimeError(tr("Frame {value} was not detected on this strip ({value1} found)", value=frame, value1=len(holder.frames)))
        rect = cropped(nudged(holder.frames[frame - 1], params.frame_offset_mm), params.window)
        logger.info("Frame %d at %s", frame, rect)
        dpi = int(params.dpi)
        rgb = self._pass(device_id, rect, dpi, _COLOR, tr("Scanning"), progress, cancel)
        ir = covered = None
        if params.capture_ir:
            ir_dpi = infrared_dpi(dpi)
            ir_rect = _infrared_rect(rect)
            plane = self._pass(device_id, ir_rect, ir_dpi, _INFRARED, tr("Infrared"), progress, cancel)
            plane = plane[:, :, 0] if plane.ndim == 3 else plane
            ir, covered = infrared_on_color(plane, rgb.shape[:2], dpi=dpi, ir_dpi=ir_dpi, left=rect.left, ir_left=ir_rect.left)
            ir, covered = without_slip(rgb[:, :, 0], ir, covered, dpi)
            ir = without_holder(ir, dpi)
        holder.scanned.add(frame)
        # Only a scan with infrared can be cleaned later, which is what reads this.
        info = canoscan_info(params.film_type, dpi) if ir is not None else None
        return ScanResult(rgb=rgb, ir=ir, dpi=dpi, device_model=model, ir_valid_mask=covered, capture_info=info)

    def _pass(
        self,
        device_id: str,
        rect: FrameRect,
        dpi: int,
        mode: str,
        phase: str,
        progress: Callable[..., None] | None,
        cancel: threading.Event,
    ) -> np.ndarray:
        if cancel.is_set():
            raise RuntimeError(tr("Scan cancelled"))

        def report(fraction: float) -> None:
            if progress is not None:
                progress(fraction, phase)

        report(0.0)
        with self._opened(device_id) as dev:
            # The source sets the choice of modes, and the mode sets the choice of resolutions.
            for name, value in (
                ("source", _SOURCE),
                ("mode", mode),
                ("resolution", dpi),
                ("tl_x", rect.left),
                ("tl_y", rect.top),
                ("br_x", rect.right),
                ("br_y", rect.bottom),
            ):
                setattr(dev, name, value)
            image = self._snap(dev, report)
        if cancel.is_set():
            raise RuntimeError(tr("Scan cancelled"))
        return image


class HolderRollSession:
    """RollSession over one holder: one pass finds the frames and gives every preview."""

    offset_range = (-1.0, 1.0)
    supports_single_slot_preview = False

    def __init__(self, device: ScannerDevice, measure: Callable[[threading.Event, Callable[..., None] | None], MeasuredHolder]) -> None:
        self._device = device
        self._measure = measure
        self._holder: MeasuredHolder | None = None
        self._offsets: dict[int, float] = {}
        self.slot_count = 0

    def preview(
        self, slots: Iterable[int], *, cancel: threading.Event, progress: Callable[..., None] | None = None
    ) -> Iterator[RollPreview]:
        if cancel.is_set():
            return
        self._holder = self._measure(cancel, progress)
        self.slot_count = len(self._holder.frames)
        for slot in slots:
            if cancel.is_set() or slot > self.slot_count:
                return
            yield self._cut(slot, self._offsets.get(slot, 0.0))

    def _cut(self, slot: int, offset: float) -> RollPreview:
        assert self._holder is not None
        frame = self._holder.frames[slot - 1]
        rect = nudged(frame, offset * _FRAME_PITCH_MM)
        mm = PREVIEW_DPI / 25.4
        rows = slice(int(rect.top * mm), int(np.ceil(rect.bottom * mm)))
        cols = slice(int(rect.left * mm), int(np.ceil(rect.right * mm)))
        # The strip dialog shows the feed from left to right.
        tile = np.ascontiguousarray(np.rot90(self._holder.preview[rows, cols]))
        reached = (rect.top - frame.top) / _FRAME_PITCH_MM
        return RollPreview(slot=slot, rgb=tile, offset=reached, needs_approval=True, cut=partial(self._cut, slot))

    def set_offset(self, slot: int, offset: float) -> None:
        self._offsets[slot] = max(self.offset_range[0], min(self.offset_range[1], float(offset)))

    def approve(self, slot: int) -> None:
        """No-op: every frame can be scanned."""

    def close(self) -> None:
        """The device is open only during the pass."""
