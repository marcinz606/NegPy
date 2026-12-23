"""NegPy's own demosaic: AHD, or Markesteijn on X-Trans, on a log code of the sensor values
(`negpy_core/src/ahd/log_code.rs`).

The kernel takes LibRaw's mosaic after black level and white balance, from the first source that
has it: the sensor values, a decode of 2x2 cells (Bayer), or each photosite's own channel of a
LINEAR decode, which bilinear interpolation leaves as measured.
"""

from typing import Any, Optional

import negpy_core
import numpy as np
import rawpy

from negpy.infrastructure.loaders import ahd
from negpy.infrastructure.loaders.xtrans import rgb_pattern
from negpy.kernel.system.logging import get_logger

logger = get_logger(__name__)


def supports(raw: Any) -> bool:
    """Whether the kernel can decode this file at full size."""
    return ahd._is_bayer(raw) or _xtrans_cell(raw) is not None


def _xtrans_cell(raw: Any) -> Optional[list[list[int]]]:
    """The visible 6x6 CFA as RGB indices, or None for another sensor."""
    if type(raw) is not rawpy.RawPy or raw.raw_type != rawpy.RawType.Flat or raw.num_colors != 3:
        return None
    sizes = raw.sizes
    if sizes.pixel_aspect != 1 or min(sizes.height, sizes.width) < negpy_core.XTRANS_MIN_SIDE:
        return None
    pattern = rgb_pattern(raw)
    return pattern.tolist() if pattern is not None and negpy_core.is_xtrans(pattern.tolist()) else None


def negpy_postprocess(raw: Any, path: str, settings: dict[str, Any], *, as_float32: bool = False) -> Optional[np.ndarray]:
    """The full-size decode for these `rawpy.postprocess` settings, or None where the kernel does
    not run. Camera RGB on the scale of an AHD decode: uint16, or unit float32 with `as_float32`."""
    if settings.get("half_size") or not ahd._is_linear(settings) or not supports(raw):
        return None
    cell = _xtrans_cell(raw)
    size, pattern = ahd._layout(raw)
    if ahd._is_plain(settings):
        if cell is not None:
            rgb = _xtrans_from_sensor(raw, path, cell, settings, as_float32)
        else:
            rgb = _from_unscaled(raw, path, size, pattern, settings, as_float32)
        if rgb is not None:
            return rgb
    linear = raw.postprocess(**{**settings, "demosaic_algorithm": rawpy.DemosaicAlgorithm.LINEAR})
    if linear.shape != (*size, 3):
        logger.warning("NegPy demosaic: %s decodes to %s, not %s; using AHD", path, linear.shape[:2], size)
        return None
    if cell is not None:
        from_linear = negpy_core.negpy_xtrans_f32 if as_float32 else negpy_core.negpy_xtrans
        return from_linear(np.ascontiguousarray(linear), cell)
    mosaic = np.empty(size, dtype=np.uint16)
    for y, row in enumerate(pattern):
        for x, color in enumerate(row):
            mosaic[y::2, x::2] = linear[y::2, x::2, 1 if color == 3 else color]
    from_mosaic = negpy_core.negpy_from_mosaic_f32 if as_float32 else negpy_core.negpy_from_mosaic
    return from_mosaic(mosaic, pattern)


def _balance(settings: dict[str, Any]) -> tuple[bool, Any, Any]:
    return settings.get("use_camera_wb", False), settings.get("user_wb"), settings.get("user_sat")


def _xtrans_from_sensor(raw: Any, path: str, cell: list[list[int]], settings: dict[str, Any], as_float32: bool) -> Optional[np.ndarray]:
    sensor = ahd._sensor(raw, path, *_balance(settings))
    if sensor is None:
        return None
    values, origin, size, _, *levels, _ = sensor
    from_sensor = negpy_core.negpy_xtrans_from_sensor_f32 if as_float32 else negpy_core.negpy_xtrans_from_sensor
    return from_sensor(values, origin, size, cell, *levels)


def _from_unscaled(
    raw: Any, path: str, size: tuple[int, int], pattern: list[list[int]], settings: dict[str, Any], as_float32: bool
) -> Optional[np.ndarray]:
    """The decode from the sensor values, else from 2x2 cells, else None."""
    balance = _balance(settings)
    tags = ahd._read_tiff_tags(path)
    sensor = ahd._sensor(raw, path, *balance, tags)
    if sensor is not None:
        from_sensor = negpy_core.ahd_from_sensor_f32 if as_float32 else negpy_core.ahd_from_sensor
        rgb = from_sensor(*sensor[:-1], None, sensor[-1])
        if rgb is not None:
            return rgb
    cells = ahd._cells(raw, path, size, *balance, tags)
    if cells is None:
        return None
    from_cells = negpy_core.ahd_from_cells_f32 if as_float32 else negpy_core.ahd_from_cells
    return from_cells(cells, size, pattern, None)
