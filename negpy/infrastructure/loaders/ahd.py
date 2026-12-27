"""LibRaw's AHD and half-size decodes run by negpy_core, with the same output. rawpy unpacks the file.

Where rawpy does not expose LibRaw's black levels in full, a half-size decode stays with LibRaw,
and AHD starts from a `half_size`, `four_color_rgb` decode: LibRaw's own balanced mosaic, one
pixel per 2x2 cell, valid only if no black pattern is larger than the cell.
"""

import struct
from pathlib import Path
from typing import Any, BinaryIO, Callable, NamedTuple, Optional, Sequence

import negpy_core
import numpy as np
import rawpy

from negpy.kernel.image.logic import ensure_rgb, uint16_to_float32

_DNG_VERSION_TAG = 50706
_MIN_SIDE = 16
# Classic 32-bit TIFF (42), Olympus ORF (0x4f52, 0x5352) and Panasonic RW2 (0x0055). BigTIFF (43)
# uses 8-byte offsets and 20-byte entries, so it is excluded here.
_TIFF_MAGICS = {42, 0x4F52, 0x5352, 0x0055}
_MAX_IFDS = 64
_MAX_IFD_ENTRIES = 4096
_MAX_SUB_IFDS = 64
# BlackLevelRepeatDim and Fuji's 0xf00a: the only tags that give LibRaw a black level per sensor
# position, which rawpy's `black_level_per_channel` leaves out.
_BLACK_REPEAT_DIM_TAG = 50713
_BLACK_PATTERN_TAGS = {_BLACK_REPEAT_DIM_TAG, 61450}
_SUB_IFD_TAGS = {330, 34665}
# Formats whose black levels `black_level_per_channel` gives in full, absent those tags. Others
# (old headerless raws, CRW) have state rawpy does not show.
_TIFF_RAWS = {".arw", ".cr2", ".dng", ".nef", ".orf", ".pef", ".rw2"}
_KNOWN_RAWS = _TIFF_RAWS | {".cr3"}
# A RAF header points to a TIFF with the sensor data, whose Fuji IFD holds the black levels.
_RAF_CFA_OFFSET = 100
_RAF_IFD_TAG = 0xF000
_RAF_BLACK_TAG = 0xF00A


class _TiffTags(NamedTuple):
    ifd0: set[int]
    all: set[int]
    # A black level pattern that repeats over more than 2x2 pixels, or that could not be read.
    wide_black: bool


# The `postprocess` settings every linear NegPy decode uses, and the ones that must be off.
_FIXED = {
    "gamma": (1, 1),
    "no_auto_bright": True,
    "adjust_maximum_thr": 0.0,
    "output_bps": 16,
    "output_color": rawpy.ColorSpace.raw,
    "user_flip": 0,
}
_CLIP_MODES = {0, rawpy.HighlightMode.Clip}
_OFF_KEYS = {"highlight_mode", "bright"}
_FREE = {"use_camera_wb", "user_wb", "user_sat"}
_METHOD = {"demosaic_algorithm", "half_size"}

# The `demosaic_algorithm` that selects NegPy's own demosaic. It never reaches rawpy.
NEGPY_ALGORITHM = object()


def postprocess(raw: Any, path: str, **settings: Any) -> np.ndarray:
    """`raw.postprocess(**settings)`, the same array, by negpy_core where it can. `path` is the
    file `raw` was opened from.

    `raw.sizes` may or may not describe a half-size decode afterwards: read it before."""
    rgb = _try_negpy(raw, path, settings, as_float32=False)
    if rgb is None:
        rgb = _try_core(raw, path, settings, as_float32=False)
    return rgb if rgb is not None else raw.postprocess(**settings)


def postprocess_f32(raw: Any, path: str, **settings: Any) -> np.ndarray:
    """`uint16_to_float32(ensure_rgb(raw.postprocess(**settings)))`, without allocating the
    intermediate uint16 buffer when negpy_core decodes the file."""
    rgb = _try_negpy(raw, path, settings, as_float32=True)
    if rgb is None:
        rgb = _try_core(raw, path, settings, as_float32=True)
    if rgb is not None:
        return rgb
    return uint16_to_float32(ensure_rgb(raw.postprocess(**settings)))


def _try_negpy(raw: Any, path: str, settings: dict[str, Any], *, as_float32: bool) -> Optional[np.ndarray]:
    """NegPy's demosaic where `settings` ask for it and it can run. Otherwise None, and AHD takes
    its place in `settings`."""
    if settings.get("demosaic_algorithm") is not NEGPY_ALGORITHM:
        return None
    from negpy.infrastructure.loaders.negpy_demosaic import negpy_postprocess

    rgb = negpy_postprocess(raw, path, settings, as_float32=as_float32)
    settings["demosaic_algorithm"] = rawpy.DemosaicAlgorithm.AHD
    return rgb


def _try_core(raw: Any, path: str, settings: dict[str, Any], *, as_float32: bool) -> Optional[np.ndarray]:
    if not _is_plain(settings):
        return None
    free = {k: settings[k] for k in _FREE & settings.keys()}
    if as_float32:
        free["as_float32"] = True
    # A half-size decode has no interpolation, so the demosaic method is not used.
    if settings.get("half_size"):
        return half_postprocess(raw, path, **free)
    if settings.get("demosaic_algorithm") == rawpy.DemosaicAlgorithm.AHD and _ahd_beats_libraw():
        return ahd_postprocess(raw, path, **free)
    return None


def _ahd_beats_libraw() -> bool:
    """The scalar AHD is slower than a LibRaw that uses all cores, as in rawpy's Linux and Windows
    wheels, and faster than one that runs on a single core, as in its macOS builds."""
    return negpy_core.AHD_HAS_SIMD or not (rawpy.flags or {}).get("OPENMP", False)


def _is_linear(settings: dict[str, Any]) -> bool:
    return settings.keys() <= _FIXED.keys() | _OFF_KEYS | _FREE | _METHOD and all(
        k in settings and settings[k] == v for k, v in _FIXED.items()
    )


def _is_plain(settings: dict[str, Any]) -> bool:
    return _is_linear(settings) and settings.get("highlight_mode", 0) in _CLIP_MODES and settings.get("bright", 1.0) == 1.0


def ahd_postprocess(
    raw: Any,
    path: str,
    *,
    use_camera_wb: bool = False,
    user_wb: Optional[Sequence[float]] = None,
    user_sat: Optional[int] = None,
    as_float32: bool = False,
) -> Optional[np.ndarray]:
    """The array `raw.postprocess` returns for AHD with these settings and NegPy's fixed ones
    (linear, 16-bit, output_color raw, user_flip 0, highlight mode Clip, bright 1, no automatic
    brightness or maximum; scaled to unit float32 when `as_float32` is set), or None where that
    is not certain: the caller then uses rawpy."""
    if not _is_bayer(raw):
        return None
    tags = _read_tiff_tags(path)
    rgb_cam = libraw_rgb_cam(raw, path, tags)
    if rgb_cam is None:
        return None
    size, pattern = _layout(raw)
    sensor = _sensor(raw, path, use_camera_wb, user_wb, user_sat, tags)
    if sensor is not None:
        from_sensor = negpy_core.ahd_from_sensor_f32 if as_float32 else negpy_core.ahd_from_sensor
        sensor_args, reject_zero = sensor[:-1], sensor[-1]
        rgb = from_sensor(*sensor_args, rgb_cam, reject_zero)
        if rgb is not None:
            return rgb
    cells = _cells(raw, path, size, use_camera_wb, user_wb, user_sat, tags)
    if cells is None:
        return None
    from_cells = negpy_core.ahd_from_cells_f32 if as_float32 else negpy_core.ahd_from_cells
    return from_cells(cells, size, pattern, rgb_cam)


def _cells(
    raw: Any,
    path: str,
    size: tuple[int, int],
    use_camera_wb: bool,
    user_wb: Optional[Sequence[float]],
    user_sat: Optional[int],
    tags: Optional[_TiffTags],
) -> Optional[np.ndarray]:
    """LibRaw's balanced mosaic, one pixel per 2x2 cell with a channel per color index, or None
    where a black pattern is, or may be, larger than the cell."""
    # LibRaw applies a wider pattern to a half-size image per cell, not per pixel.
    if tags.wide_black if tags is not None else not _is_cr3(path):
        return None
    cells = raw.postprocess(
        half_size=True,
        four_color_rgb=True,
        gamma=(1, 1),
        no_auto_bright=True,
        adjust_maximum_thr=0.0,
        output_bps=16,
        output_color=rawpy.ColorSpace.raw,
        user_flip=0,
        use_camera_wb=use_camera_wb,
        user_wb=None if user_wb is None else list(user_wb),
        user_sat=user_sat,
    )
    # A sensor LibRaw rotates (Fuji SuperCCD) comes back in another shape.
    return cells if cells.shape == ((size[0] + 1) // 2, (size[1] + 1) // 2, 4) else None


def half_postprocess(
    raw: Any,
    path: str,
    *,
    use_camera_wb: bool = False,
    user_wb: Optional[Sequence[float]] = None,
    user_sat: Optional[int] = None,
    as_float32: bool = False,
) -> Optional[np.ndarray]:
    """`ahd_postprocess` for a `half_size` decode: one pixel per 2x2 cell, its greens averaged.
    It needs no colour matrix, and returns None where rawpy does not show the black levels."""
    if not _is_bayer(raw):
        return None
    sensor = _sensor(raw, path, use_camera_wb, user_wb, user_sat)
    if sensor is None:
        return None
    from_sensor = negpy_core.half_from_sensor_f32 if as_float32 else negpy_core.half_from_sensor
    return from_sensor(*sensor)


def half_samples(
    raw: Any,
    path: str,
    window: Callable[[int, int], tuple[slice, slice]],
    *,
    user_wb: Optional[Sequence[float]] = None,
    user_sat: Optional[int] = None,
) -> Optional[np.ndarray]:
    """The `window(height, width)` of LibRaw's `half_size` decode, decoding only the 2x2 cells of those
    pixels and leaving `raw` as it was. None where `half_postprocess` could not tell the levels, and
    where the cells are too few, cut by the edge, all at black or hold a zero that LibRaw repairs."""
    if not _is_bayer(raw):
        return None
    sensor = _sensor(raw, path, False, user_wb, user_sat)
    if sensor is None:
        return None
    mosaic, (top, left), size, *rest = sensor
    halves = [(n + 1) // 2 for n in size]
    rows, cols = (np.arange(n)[at] for n, at in zip(halves, window(*halves)))
    # The last cell of an odd side is not whole.
    if 2 * min(rows.size, cols.size) < _MIN_SIDE or 2 * rows[-1] + 1 >= size[0] or 2 * cols[-1] + 1 >= size[1]:
        return None
    ys, xs = ((first + 2 * at[:, None] + np.arange(2)).ravel() for first, at in ((top, rows), (left, cols)))
    cells = mosaic[np.ix_(ys, xs)]
    return negpy_core.half_from_sensor(cells, (0, 0), cells.shape, *rest)


def _is_bayer(raw: Any) -> bool:
    """True for a three-colour 2x2 Bayer sensor with square pixels, read by rawpy."""
    if type(raw) is not rawpy.RawPy or raw.raw_type != rawpy.RawType.Flat:
        return False
    sizes, pattern = raw.sizes, raw.raw_pattern
    return (
        pattern is not None
        and pattern.shape == (2, 2)
        and sorted(pattern.flat) == [0, 1, 2, 3]
        and {int(pattern[0, 0]), int(pattern[1, 1])} in ({0, 2}, {1, 3})
        and raw.num_colors == 3
        and sizes.pixel_aspect == 1
        and min(sizes.height, sizes.width) >= _MIN_SIDE
    )


def _layout(raw: Any) -> tuple[tuple[int, int], list[list[int]]]:
    """The visible (height, width) and the 2x2 pattern of colour indices."""
    return (raw.sizes.height, raw.sizes.width), raw.raw_pattern.tolist()


def _sensor(
    raw: Any,
    path: str,
    use_camera_wb: bool,
    user_wb: Optional[Sequence[float]],
    user_sat: Optional[int],
    tags: Optional[_TiffTags] = None,
) -> Optional[tuple]:
    """The arguments negpy_core's `*_from_sensor` share, or None where `_levels` is."""
    levels = _levels(raw, path, use_camera_wb, user_wb, user_sat, tags)
    if levels is None:
        return None
    (height, width), pattern = _layout(raw)
    sensor, (top, left) = raw.raw_image, (raw.sizes.top_margin, raw.sizes.left_margin)
    if top + height > sensor.shape[0] or left + width > sensor.shape[1]:
        return None
    # LibRaw repairs zero pixels on some Panasonic bodies before anything else; negpy_core checks
    # for zeros while reading the visible sensor window instead of a separate Python pass.
    reject_zero = Path(path).suffix.lower() == ".rw2"
    return (sensor, (top, left), (height, width), pattern, *levels, reject_zero)


def _levels(
    raw: Any,
    path: str,
    use_camera_wb: bool,
    user_wb: Optional[Sequence[float]],
    user_sat: Optional[int],
    tags: Optional[_TiffTags] = None,
) -> Optional[tuple[list[int], list[float], int]]:
    """The black levels, white balance multipliers and white level above black that LibRaw would
    use, or None where rawpy does not show all of them or LibRaw would do more than apply them."""
    suffix = Path(path).suffix.lower()
    if suffix == ".raf":
        if not _raf_has_one_black(path):
            return None
    elif suffix not in _KNOWN_RAWS or not _without_black_pattern(path, tags):
        return None
    if use_camera_wb:
        multipliers = raw.camera_whitebalance
        # Without a usable as-shot balance LibRaw falls back to others.
        if user_wb is not None or multipliers[0] <= 1e-5 or multipliers[2] <= 1e-5:
            return None
    elif user_wb is not None:
        multipliers = list(user_wb)
        if len(multipliers) != 4 or multipliers[0] == 0:
            return None
    else:
        multipliers = raw.daylight_whitebalance
    black = raw.black_level_per_channel
    if max(black) > 65535:
        return None
    maximum = user_sat if user_sat is not None and user_sat > 0 else raw.white_level - min(black)
    return (black, multipliers, maximum) if maximum > 0 else None


def _read_tiff_tags(path: str) -> Optional[_TiffTags]:
    """The tags of a classic 32-bit TIFF/ORF/RW2 file, or None."""
    try:
        with open(path, "rb") as f:
            return _ifd_tags(f)
    except (OSError, ValueError, struct.error):
        return None


def _without_black_pattern(path: str, tags: Optional[_TiffTags] = None) -> bool:
    """True if `path` is a TIFF-like file and no IFD has a `_BLACK_PATTERN_TAGS` tag, or a CR3."""
    resolved = tags if tags is not None else _read_tiff_tags(path)
    return _is_cr3(path) if resolved is None else not (resolved.all & _BLACK_PATTERN_TAGS)


def _raf_has_one_black(path: str) -> bool:
    """True if the Fuji RAW holds the same black level for every photosite of its CFA cell. rawpy
    shows one level per color, which LibRaw does not follow for a file with a level per photosite."""
    try:
        with open(path, "rb") as f:
            f.seek(_RAF_CFA_OFFSET)
            start = struct.unpack(">I", f.read(4))[0]

            def entries(at: int) -> dict[int, tuple[int, int, int]]:
                f.seek(start + at)
                count = min(struct.unpack("<H", f.read(2))[0], _MAX_IFD_ENTRIES)
                return {tag: (kind, n, value) for tag, kind, n, value in struct.iter_unpack("<HHII", f.read(12 * count))}

            f.seek(start)
            order, magic, first = struct.unpack("<2sHI", f.read(8))
            if (order, magic) != (b"II", 42):
                return False
            fuji = entries(entries(first)[_RAF_IFD_TAG][2])
            kind, count, at = fuji[_RAF_BLACK_TAG]
            if kind != 4 or not 1 < count <= 36:
                return False
            f.seek(start + at)
            return len(set(struct.unpack(f"<{count}I", f.read(4 * count)))) == 1
    except (OSError, KeyError, struct.error):
        return False


def _is_cr3(path: str) -> bool:
    """True for a CR3 by name. It is no TIFF, and holds no black level pattern."""
    return Path(path).suffix.lower() == ".cr3"


def _ifd_tags(f: BinaryIO) -> _TiffTags:
    """The tags of the file's IFDs and their SubIFDs. Reads any 32-bit variant of the TIFF header,
    as ORF and RW2 change its magic number."""
    header = f.read(8)
    if len(header) != 8:
        raise ValueError("not a TIFF")
    order = {b"II": "<", b"MM": ">"}.get(header[:2])
    if order is None:
        raise ValueError("not a TIFF")
    magic, first = struct.unpack(order + "HI", header[2:])
    if magic not in _TIFF_MAGICS or first == 0:
        raise ValueError("unsupported TIFF header")
    todo, seen, ifd0_tags, tags = [first], set(), set(), set()
    is_first, wide_black = True, False
    while todo:
        offset = todo.pop()
        if offset == 0 or offset in seen:
            continue
        if len(seen) >= _MAX_IFDS:
            raise ValueError("too many IFDs")
        seen.add(offset)
        f.seek(offset)
        count_bytes = f.read(2)
        if len(count_bytes) != 2:
            raise ValueError("truncated IFD")
        count = struct.unpack(order + "H", count_bytes)[0]
        if count > _MAX_IFD_ENTRIES:
            raise ValueError("IFD entry count out of range")
        want_len = 12 * count + 4
        entries = f.read(want_len)
        if len(entries) != want_len:
            raise ValueError("truncated IFD entries")
        for tag, kind, n, value in struct.iter_unpack(order + "HHII", entries[:-4]):
            tags.add(tag)
            if tag == _BLACK_REPEAT_DIM_TAG:
                # Two SHORTs, held in the value field itself.
                rows, cols = struct.unpack(order + "HH", struct.pack(order + "I", value))
                wide_black |= (kind, n) != (3, 2) or max(rows, cols) > 2
            if is_first:
                ifd0_tags.add(tag)
            if tag in _SUB_IFD_TAGS:
                if n > _MAX_SUB_IFDS:
                    raise ValueError("too many SubIFDs")
                if n > 1:
                    f.seek(value)
                    sub = f.read(4 * n)
                    if len(sub) != 4 * n:
                        raise ValueError("truncated SubIFD offsets")
                    todo += struct.unpack(f"{order}{n}I", sub)
                elif n == 1:
                    todo.append(value)
        is_first = False
        todo.append(struct.unpack(order + "I", entries[-4:])[0])
    return _TiffTags(ifd0_tags, tags, wide_black)


def libraw_rgb_cam(raw: Any, path: str, tags: Optional[_TiffTags] = None) -> Optional[list[list[float]]]:
    """LibRaw's camera to sRGB matrix (`imgdata.color.rgb_cam`), which rawpy does not expose and
    AHD chooses its direction with, or None where it cannot be told for certain.

    LibRaw takes it from a DNG's own matrix, or computes it from `rgb_xyz_matrix` with the
    daylight multipliers: equal multipliers prove that source, unless all are 1, the default."""
    color_matrix = np.asarray(raw.color_matrix)[:, :3]
    if color_matrix[0, 0] > 0.125 and _is_dng(path, tags):
        return color_matrix.tolist()
    rgb_cam, multipliers = negpy_core.libraw_rgb_cam(np.asarray(raw.rgb_xyz_matrix)[:3].tolist())
    return rgb_cam if list(raw.daylight_whitebalance[:3]) == multipliers != [1.0, 1.0, 1.0] else None


def _is_dng(path: str, tags: Optional[_TiffTags] = None) -> bool:
    if Path(path).suffix.lower() != ".dng":
        return False
    resolved = tags if tags is not None else _read_tiff_tags(path)
    return resolved is not None and _DNG_VERSION_TAG in resolved.ifd0
