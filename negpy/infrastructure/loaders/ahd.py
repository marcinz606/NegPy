"""LibRaw's AHD and half-size decodes run by negpy_core instead of LibRaw, with the same output.

rawpy still unpacks the file. negpy_core does the rest in parallel: black level, white balance
and AHD, or 2x2 binning. Where rawpy does not expose LibRaw's black levels in full, a half-size
decode stays with LibRaw, and for AHD LibRaw subtracts them and applies the white balance itself:
a `half_size`, `four_color_rgb` decode returns that mosaic before any interpolation, one pixel
per 2x2 cell.
"""

import struct
from pathlib import Path
from typing import Any, BinaryIO, Optional, Sequence

import negpy_core
import numpy as np
import rawpy
import tifffile

_DNG_VERSION_TAG = 50706
_MIN_SIDE = 16
# BlackLevelRepeatDim and Fuji's 0xf00a: the only tags that give LibRaw a black level per sensor
# position, which rawpy's `black_level_per_channel` leaves out.
_BLACK_PATTERN_TAGS = {50713, 61450}
_SUB_IFD_TAGS = {330, 34665}
# Formats whose black levels `black_level_per_channel` gives in full, absent those tags. Others
# (old headerless raws, CRW) have state rawpy does not show.
_TIFF_RAWS = {".arw", ".cr2", ".dng", ".nef", ".orf", ".pef", ".rw2"}
_KNOWN_RAWS = _TIFF_RAWS | {".cr3"}


# The `postprocess` settings every linear NegPy decode uses, and the ones that must be off.
_FIXED = {
    "gamma": (1, 1),
    "no_auto_bright": True,
    "adjust_maximum_thr": 0.0,
    "output_bps": 16,
    "output_color": rawpy.ColorSpace.raw,
    "user_flip": 0,
}
_OFF = {"highlight_mode": 0, "bright": 1.0}
_FREE = {"use_camera_wb", "user_wb", "user_sat"}
_METHOD = {"demosaic_algorithm", "half_size"}


def postprocess(raw: Any, path: str, **settings: Any) -> np.ndarray:
    """`raw.postprocess(**settings)`, the same array, by negpy_core where it can. `path` is the
    file `raw` was opened from.

    `raw.sizes` may or may not describe a half-size decode afterwards: read it before."""
    if _is_plain(settings):
        free = {k: settings[k] for k in _FREE & settings.keys()}
        rgb = None
        # A half-size decode has no interpolation, so the demosaic method is not used.
        if settings.get("half_size"):
            rgb = half_postprocess(raw, path, **free)
        # Without SIMD it loses to LibRaw's, which uses all cores in rawpy's Linux and Windows builds.
        elif settings.get("demosaic_algorithm") == rawpy.DemosaicAlgorithm.AHD and negpy_core.AHD_HAS_SIMD:
            rgb = ahd_postprocess(raw, path, **free)
        if rgb is not None:
            return rgb
    return raw.postprocess(**settings)


def _is_plain(settings: dict[str, Any]) -> bool:
    return (
        settings.keys() <= _FIXED.keys() | _OFF.keys() | _FREE | _METHOD
        and all(k in settings and settings[k] == v for k, v in _FIXED.items())
        and all(settings.get(k, v) == v for k, v in _OFF.items())
    )


def ahd_postprocess(
    raw: Any,
    path: str,
    *,
    use_camera_wb: bool = False,
    user_wb: Optional[Sequence[float]] = None,
    user_sat: Optional[int] = None,
) -> Optional[np.ndarray]:
    """The array `raw.postprocess` returns for AHD with these settings and NegPy's fixed ones
    (linear, 16-bit, output_color raw, user_flip 0, highlight mode Clip, bright 1, no automatic
    brightness or maximum), or None where that is not certain: the caller then uses rawpy.
    Settings that need other values are for rawpy as well."""
    if not _is_bayer(raw):
        return None
    rgb_cam = libraw_rgb_cam(raw, path)
    if rgb_cam is None:
        return None
    size, pattern = _layout(raw)
    sensor = _sensor(raw, path, use_camera_wb, user_wb, user_sat)
    if sensor is not None:
        rgb = negpy_core.ahd_from_sensor(*sensor, rgb_cam)
        if rgb is not None:
            return rgb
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
    if cells.shape != ((size[0] + 1) // 2, (size[1] + 1) // 2, 4):
        return None
    return negpy_core.ahd_from_cells(cells, size, pattern, rgb_cam)


def half_postprocess(
    raw: Any,
    path: str,
    *,
    use_camera_wb: bool = False,
    user_wb: Optional[Sequence[float]] = None,
    user_sat: Optional[int] = None,
) -> Optional[np.ndarray]:
    """`ahd_postprocess` for a `half_size` decode: one pixel per 2x2 cell, its greens averaged.
    It needs no colour matrix, and returns None where rawpy does not show the black levels."""
    if not _is_bayer(raw):
        return None
    sensor = _sensor(raw, path, use_camera_wb, user_wb, user_sat)
    return None if sensor is None else negpy_core.half_from_sensor(*sensor)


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


def _sensor(raw: Any, path: str, use_camera_wb: bool, user_wb: Optional[Sequence[float]], user_sat: Optional[int]) -> Optional[tuple]:
    """The arguments negpy_core's `*_from_sensor` share, or None where `_levels` is."""
    levels = _levels(raw, path, use_camera_wb, user_wb, user_sat)
    if levels is None:
        return None
    (height, width), pattern = _layout(raw)
    sensor, (top, left) = raw.raw_image, (raw.sizes.top_margin, raw.sizes.left_margin)
    if top + height > sensor.shape[0] or left + width > sensor.shape[1]:
        return None
    return (sensor, (top, left), (height, width), pattern, *levels)


def _levels(
    raw: Any, path: str, use_camera_wb: bool, user_wb: Optional[Sequence[float]], user_sat: Optional[int]
) -> Optional[tuple[list[int], list[float], int]]:
    """The black levels, white balance multipliers and white level above black that LibRaw would
    use, or None where rawpy does not show all of them or LibRaw would do more than apply them."""
    suffix = Path(path).suffix.lower()
    if suffix not in _KNOWN_RAWS or (suffix in _TIFF_RAWS and not _without_black_pattern(path)):
        return None
    # LibRaw repairs zero pixels on some Panasonic bodies before anything else.
    if suffix == ".rw2" and not raw.raw_image_visible.all():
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


def _without_black_pattern(path: str) -> bool:
    """True if `path` is a TIFF-like file and no IFD has a `_BLACK_PATTERN_TAGS` tag."""
    try:
        with open(path, "rb") as f:
            return not _ifd_tags(f) & _BLACK_PATTERN_TAGS
    except (OSError, ValueError, struct.error):
        return False


def _ifd_tags(f: BinaryIO) -> set[int]:
    """Every tag in the file's IFDs and their SubIFDs. Reads any variant of the TIFF header, as
    ORF and RW2 change its magic number."""
    order = {b"II": "<", b"MM": ">"}.get(f.read(2))
    if order is None:
        raise ValueError("not a TIFF")
    f.seek(4)
    todo, seen, tags = [struct.unpack(order + "I", f.read(4))[0]], set(), set()
    while todo:
        offset = todo.pop()
        if offset == 0 or offset in seen:
            continue
        seen.add(offset)
        f.seek(offset)
        count = struct.unpack(order + "H", f.read(2))[0]
        entries = f.read(12 * count + 4)
        for tag, _, n, value in struct.iter_unpack(order + "HHII", entries[:-4]):
            tags.add(tag)
            if tag in _SUB_IFD_TAGS:
                if n > 1:
                    f.seek(value)
                    todo += struct.unpack(f"{order}{n}I", f.read(4 * n))
                else:
                    todo.append(value)
        todo.append(struct.unpack(order + "I", entries[-4:])[0])
    return tags


def libraw_rgb_cam(raw: Any, path: str) -> Optional[list[list[float]]]:
    """LibRaw's camera to sRGB matrix (`imgdata.color.rgb_cam`), which rawpy does not expose and
    AHD chooses its direction with, or None where it cannot be told for certain.

    LibRaw takes it from a DNG's own matrix (`color_matrix`), or computes it from
    `rgb_xyz_matrix`. The computation also stores the daylight multipliers, so multipliers equal
    to the ones recomputed here, to the last bit, show that the matrix came from it. Not when all
    are 1: LibRaw starts from that, and an empty matrix gives it too."""
    color_matrix = np.asarray(raw.color_matrix)[:, :3]
    if color_matrix[0, 0] > 0.125 and _is_dng(path):
        return color_matrix.tolist()
    rgb_cam, multipliers = negpy_core.libraw_rgb_cam(np.asarray(raw.rgb_xyz_matrix)[:3].tolist())
    return rgb_cam if list(raw.daylight_whitebalance[:3]) == multipliers != [1.0, 1.0, 1.0] else None


def _is_dng(path: str) -> bool:
    if Path(path).suffix.lower() != ".dng":
        return False
    try:
        with tifffile.TiffFile(path) as tif:
            return _DNG_VERSION_TAG in tif.pages[0].tags
    except (tifffile.TiffFileError, OSError, IndexError):
        return False
