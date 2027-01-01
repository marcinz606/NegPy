# SPDX-License-Identifier: GPL-3.0-or-later
"""Find the frames in a flatbed film holder from one low-resolution transparency scan.

The holder is opaque, an empty window shows the bare light, and film lies between the two.
A rebate is the unexposed film between two frames: the brightest film on a negative, the
darkest on a slide. One slot can hold both, so each part of a strip follows its own film: the
orange mask marks a color negative, and dark rebates mark a slide.
"""

from __future__ import annotations

from dataclasses import dataclass

import negpy_core
import numpy as np

_SKIP_TOP_MM = 8.0  # the calibration slot of the holder
_MIN_WINDOW_MM = 20.0  # smaller openings are marks and guide slots
_WINDOW_LIT = 0.08  # of the light, for the bright rows or columns of a window
_ROW_LIT = 0.012  # above the bare holder and below the darkest slide
_BRIDGE_MM = 6.0  # dark rows inside one strip; the bars between mounted slides are wider
_EMPTY = 0.8  # of the light in every channel: no film
_EMPTY_MIN_MM = 1.0
_EDGE_MM = 1.0  # the shadow at the side of a window

_STRIP_35_MM = (20.0, 28.0)  # window width across the film
_STRIP_120_MM = (50.0, 64.0)
_FRAME_35_MM = 35.6  # the shortest common 35mm gate; the edges are found after the fit
_SEARCH_MM = 1.6  # how far a frame edge can be from the fit
_FRAME_BONUS_MM = 4.0  # keeps a frame whose own content looks like rebate for half its length
_MIN_FRAME_120_MM = 35.0
_ORANGE = 0.45  # blue over red, both as a part of the light, below which film has the orange mask
_ORANGE_MIN_MM = 37.0  # a shorter orange part between slides is one warm picture
_SMOOTH_MM = 3.0
_SLIDE_REBATE = (0.016, 0.033)  # the light through a slide rebate, from dense to faded film
_REBATE_PROOF_MM = 1.0  # dark rebate that makes a strip a slide strip, whatever film the user set
_MOUNT_LIT = 0.022  # above the dark opening of a mount and below most of a dark slide
_MOUNT_DARK = 0.08  # above the light through the plastic of a mount
_MOUNT_BORDER_MM = (1.0, 5.0)  # dark on all sides of a mounted picture; a frame of a strip has a neighbor here
_MOUNT_SIDE_MM = (15.0, 42.0)
_MOUNT_OPENING_MM = (34.5, 22.5)
_COLUMN_GAP_MM = 20.0
_MARGIN_MM = 0.5  # rebate kept at each end, so that Auto Crop sees the frame edge


@dataclass(frozen=True)
class FrameRect:
    """One frame on the scan bed, in mm from its origin. The film runs along y."""

    left: float
    top: float
    right: float
    bottom: float

    @property
    def width(self) -> float:
        return self.right - self.left

    @property
    def height(self) -> float:
        return self.bottom - self.top


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Half-open index ranges where `mask` is set."""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(np.int8), [0]))))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def _bridged(runs: list[tuple[int, int]], gap: float) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for start, stop in runs:
        if out and start - out[-1][1] < gap:
            out[-1] = (out[-1][0], stop)
        else:
            out.append((start, stop))
    return out


def _bright_rebate(red: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """How much each of `rows` looks like the rebate of a negative, 0..1. A rebate is uniform across
    the film, so one dense part of the picture is enough to rule a row out."""
    out = np.zeros(len(red))
    if not rows.any():
        return out
    low = np.percentile(red[rows], 10, axis=1)
    base = float(np.percentile(low, 98))
    if base > 0:
        out[rows] = np.clip((low / base - 0.6) / 0.3, 0.0, 1.0)
    return out


def _dark_rebate(red: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """How much each of `rows` looks like the rebate of a slide, 0..1. A dark picture is close to it,
    so the level comes from the darkest rows of the strip."""
    out = np.zeros(len(red))
    if not rows.any():
        return out
    high = np.percentile(red[rows], 90, axis=1)
    base = float(np.clip(np.percentile(high, 2), *_SLIDE_REBATE))
    out[rows] = np.clip((1.5 - high / base) / 0.35, 0.0, 1.0)
    return out


def _orange_rows(strip: np.ndarray, mm: float) -> np.ndarray:
    """The rows of `strip` that are color negative film, by its orange mask."""
    red, blue = (np.percentile(strip[:, :, channel], 90, axis=1) for channel in (0, 2))
    orange = blue < _ORANGE * red
    half = int(round(_SMOOTH_MM * mm / 2))
    share = np.convolve(np.pad(orange.astype(np.float32), half, mode="edge"), np.ones(2 * half + 1), "valid")
    orange = share > half
    if not orange.all():
        for start, stop in _runs(orange):
            if stop - start < _ORANGE_MIN_MM * mm:
                orange[start:stop] = False
    return orange


def _rebates(strip: np.ndarray, mm: float, *, positive: bool) -> list[np.ndarray]:
    """The rebate of each row, for every film the strip can be. The likely one comes first.

    Without the orange mask, a black-and-white negative and a slide differ in their rebates only.
    """
    red = strip[:, :, 0]
    orange = _orange_rows(strip, mm)
    masked = _bright_rebate(red, orange)
    slide = _dark_rebate(red, ~orange)
    if positive or orange.all():
        return [masked + slide]
    negative = masked + _bright_rebate(red, ~orange)
    return [negative, masked + slide] if float(slide.sum()) >= _REBATE_PROOF_MM * mm else [negative]


def _fit_35mm(rebate: np.ndarray, mm: float) -> tuple[float, list[tuple[int, int]]]:
    """The best set of fixed-length frames on one strip, with how well it fits.

    Rows between frames should be rebate and rows inside should not, and the fit weighs the
    whole strip at once. A blank frame is all rebate, so the fit leaves it out.
    """
    pad = int(round(_SEARCH_MM * mm))  # film under the edge of the window says nothing
    gain = np.concatenate((np.zeros(pad), rebate - 0.5, np.zeros(pad)))
    length = int(round(_FRAME_35_MM * mm))
    count = len(gain)
    if count < length:
        return 0.0, []
    total = np.concatenate(([0.0], np.cumsum(gain)))
    frame_gain = -(total[length:] - total[:-length]) + _FRAME_BONUS_MM * mm
    best = np.zeros(count + 1)
    framed = np.zeros(count + 1, dtype=bool)
    for row in range(1, count + 1):
        best[row] = best[row - 1] + gain[row - 1]
        if row >= length:
            with_frame = best[row - length] + frame_gain[row - length]
            if with_frame > best[row]:
                best[row], framed[row] = with_frame, True
    frames: list[tuple[int, int]] = []
    row = count
    while row > 0:
        if framed[row]:
            frames.append((row - length - pad, row - pad))
            row -= length
        else:
            row -= 1
    return float(best[count]), frames[::-1]


def _frames_35mm(strip: np.ndarray, mm: float, *, positive: bool) -> list[tuple[int, int]]:
    fits = [(*_fit_35mm(rebate, mm), rebate) for rebate in _rebates(strip, mm, positive=positive)]
    _score, frames, rebate = max(fits, key=lambda fit: fit[0])
    return [_to_edges(frame, rebate, mm) for frame in frames]


def _to_edges(frame: tuple[int, int], rebate: np.ndarray, mm: float) -> tuple[int, int]:
    """`frame` grown or cut to the rebates beside it, where there are any."""
    reach = int(round(_SEARCH_MM * mm))
    start, stop = frame
    before = np.flatnonzero(rebate[max(0, start - reach) : max(0, start + reach)] > 0.5)
    after = np.flatnonzero(rebate[max(0, stop - reach) : max(0, stop + reach)] > 0.5)
    top = max(0, start - reach) + int(before[-1]) + 1 if len(before) else start
    bottom = max(0, stop - reach) + int(after[0]) if len(after) else stop
    return top, bottom


def _frames_120(strip: np.ndarray, mm: float, *, positive: bool) -> list[tuple[int, int]]:
    """Frames of any length, because the camera sets the length on 120 film."""
    cuts = [
        [(a, b) for a, b in _bridged(_runs(rebate <= 0.5), 1.0 * mm) if b - a >= _MIN_FRAME_120_MM * mm]
        for rebate in _rebates(strip, mm, positive=positive)
    ]
    return max(cuts, key=lambda frames: len(frames))


def _film_segments(window: np.ndarray, mm: float) -> list[tuple[int, int]]:
    """Row ranges of `window` that hold film. The rest shows the bare light."""
    empty = np.median(window, axis=1).min(axis=1) > _EMPTY
    for start, stop in _runs(empty):
        if stop - start < _EMPTY_MIN_MM * mm:
            empty[start:stop] = False
    return _runs(~empty)


def _is_mounted(level: np.ndarray, box: tuple[int, int, int, int], mm: float) -> bool:
    """True if the picture in `box` (left, top, right, bottom) has a dark border on all four sides."""
    left, top, right, bottom = box
    near, far = (int(round(v * mm)) for v in _MOUNT_BORDER_MM)
    sides = (
        level[max(0, top - far) : max(0, top - near), left:right],
        level[bottom + near : bottom + far, left:right],
        level[top:bottom, max(0, left - far) : max(0, left - near)],
        level[top:bottom, right + near : right + far],
    )
    return all(side.size > 0 and float(np.percentile(side, 95)) < _MOUNT_DARK for side in sides)


def _mounted_frames(bed: np.ndarray, mm: float) -> list[FrameRect]:
    """The pictures of mounted slides, in any place and direction. Empty if the holder holds strips."""
    level = bed.max(axis=2)
    count, labels, stats, _ = negpy_core.connected_components_with_stats((level > _MOUNT_LIT).astype(np.uint8), 8)
    shortest, longest = (v * mm for v in _MOUNT_SIDE_MM)
    boxes: list[tuple[int, int, int, int]] = []
    mounted = strips = 0
    for label in range(1, count):
        left, top, width, height, area = (int(v) for v in stats[label])
        if min(width, height) < shortest:
            continue
        box = (left, top, left + width, top + height)
        inside = labels[top : box[3], left : box[2]] == label
        picture = bed[top : box[3], left : box[2]][inside]
        if float(np.median(picture, axis=0).min()) > _EMPTY:
            continue
        if max(width, height) <= longest and _is_mounted(level, box, mm):
            boxes.append(box)
            mounted += area
        elif float(np.median(picture.max(axis=1))) > _MOUNT_DARK:
            strips += area
    if mounted <= strips:
        return []

    frames = []
    for left, top, right, bottom in boxes:
        opening = _MOUNT_OPENING_MM if right - left >= bottom - top else _MOUNT_OPENING_MM[::-1]
        # A picture that is black at one side looks too small, and the side is not known.
        across = max(0.0, opening[0] - (right - left) / mm) + _MARGIN_MM
        along = max(0.0, opening[1] - (bottom - top) / mm) + _MARGIN_MM
        frames.append(
            FrameRect(
                left=max(0.0, left / mm - across),
                top=max(0.0, top / mm - along),
                right=min(bed.shape[1] / mm, right / mm + across),
                bottom=min(bed.shape[0] / mm, bottom / mm + along),
            )
        )
    return _by_column(frames)


def _by_column(frames: list[FrameRect]) -> list[FrameRect]:
    """`frames` column by column from the left, each from the top."""
    columns: list[list[FrameRect]] = []
    center = -np.inf
    for frame in sorted(frames, key=lambda f: f.left + f.right):
        middle = (frame.left + frame.right) / 2
        if middle - center > _COLUMN_GAP_MM:
            columns.append([])
        columns[-1].append(frame)
        center = middle
    return [frame for column in columns for frame in sorted(column, key=lambda f: f.top)]


def find_frames(scan: np.ndarray, dpi: int, *, positive: bool = False) -> list[FrameRect]:
    """Every frame in a scan of the whole holder: strip by strip from the left, each from the top.

    Mounted slides are one frame each. 35mm strips and 120 strips are cut into frames, and any other
    window is one frame. `positive` is the film the user set. It decides only where the strip does not show
    what it is.
    """
    if scan.ndim != 3 or scan.shape[2] < 3:
        return []
    mm = dpi / 25.4
    light = np.percentile(scan[::4, ::4, :3].reshape(-1, 3), 99.5, axis=0).astype(np.float32)
    if float(light.min()) <= 0:
        return []
    bed = scan[:, :, :3].astype(np.float32) / light
    if mounted := _mounted_frames(bed, mm):
        return mounted
    skip = int(round(_SKIP_TOP_MM * mm))
    red = bed[skip:, :, 0]  # the color that the base of a color negative passes best

    frames: list[FrameRect] = []
    for x0, x1 in _runs(np.percentile(red, 90, axis=0) > _WINDOW_LIT):
        if x1 - x0 < _MIN_WINDOW_MM * mm:
            continue
        inset = int(round(_EDGE_MM * mm))
        inner = bed[skip:, x0 + inset : x1 - inset]
        lit = np.percentile(inner[:, :, 0], 90, axis=1) > _ROW_LIT
        width = (x1 - x0) / mm
        for y0, y1 in _bridged(_runs(lit), _BRIDGE_MM * mm):
            if y1 - y0 < _MIN_WINDOW_MM * mm:
                continue
            for a, b in _film_segments(inner[y0:y1], mm):
                # The cut end of a film blurs into the light beside it.
                trim = int(round(0.3 * mm))
                first, last = y0 + a + trim, y0 + b - trim
                if last - first < _MIN_WINDOW_MM * mm:
                    continue
                strip = inner[first:last]
                if _STRIP_35_MM[0] <= width <= _STRIP_35_MM[1]:
                    found = _frames_35mm(strip, mm, positive=positive)
                elif _STRIP_120_MM[0] <= width <= _STRIP_120_MM[1]:
                    found = _frames_120(strip, mm, positive=positive)
                else:
                    found = [(0, last - first)]
                margin = _MARGIN_MM * mm
                for top, bottom in found:
                    frames.append(
                        FrameRect(
                            left=x0 / mm,
                            top=(skip + max(first, first + top - margin)) / mm,
                            right=x1 / mm,
                            bottom=(skip + min(last, first + bottom + margin)) / mm,
                        )
                    )
    return frames
