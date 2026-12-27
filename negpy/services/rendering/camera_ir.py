"""The infrared exposure a camera scan shoots beside its frame, as the frame's IR plane."""

import os
from typing import Optional

import negpy_core
import numpy as np
import rawpy

from negpy.features.lens.logic import apply_lens
from negpy.features.lens.models import LensCorrections
from negpy.features.retouch.ir_align import align_ir
from negpy.infrastructure.capture.raw_demosaic import _user_sat
from negpy.infrastructure.loaders.constants import camera_ir_path
from negpy.infrastructure.loaders.factory import loader_factory
from negpy.infrastructure.loaders.helpers import NonStandardFileWrapper, fast_postprocess
from negpy.kernel.image.logic import apply_exif_orientation, ensure_rgb, uint16_to_float32
from negpy.kernel.system.logging import get_logger
from negpy.services.rendering.lens import embedded_lens

logger = get_logger(__name__)

# The film's bright end after scaling. Dust detection reads levels near black as holder, so a
# short infrared exposure must not leave the film there.
_FILM_LEVEL = 0.9
_FILM_PERCENTILE = 95.0
# A film level under this fraction of full scale is sensor noise: an IR-cut filter blocks the light.
_MIN_LEVEL = 0.005
# Under this share of the film level a region is the holder, whose lit edge a lens blurs and never blacks out.
_HOLDER_LEVEL = 0.5
# Smallest holder region, as a fraction of the frame.
_HOLDER_MIN_AREA = 0.002
# Long edge the holder is found at, and the widest soft edge there, in px.
_HOLDER_EDGE = 1600
_RIM_MAX_PX = 48
# The soft edge ends where the plane reaches this share of the level farther in.
_RIM_END = 0.97
# Largest difference in aspect ratio between the two shots of one frame.
_ASPECT_TOLERANCE = 0.01


def camera_ir_token(*file_paths: str) -> str:
    """Identity of the infrared RAWs beside *file_paths*, empty without one. A Retake can replace
    one under an unchanged frame hash."""
    token = ""
    for file_path in file_paths:
        path = camera_ir_path(file_path)
        if path is None:
            continue
        try:
            stat = os.stat(path)
        except OSError:
            continue
        token += f"|cir{stat.st_size}_{stat.st_mtime_ns}"
    return token


def _decode(path: str) -> np.ndarray:
    """One plane at the reduced size: every photosite sees infrared, so the channels average."""
    ctx_mgr, _metadata = loader_factory.get_loader(path, linear_raw=True)
    with ctx_mgr as raw:
        rgb = fast_postprocess(
            raw,
            path,
            gamma=(1, 1),
            no_auto_bright=True,
            adjust_maximum_thr=0.0,
            user_sat=None if isinstance(raw, NonStandardFileWrapper) else _user_sat(raw),
            use_camera_wb=False,
            user_wb=[1, 1, 1, 1],
            output_bps=16,
            output_color=rawpy.ColorSpace.raw,
            demosaic_algorithm=rawpy.DemosaicAlgorithm.LINEAR,
            user_flip=0,
        )
    return negpy_core.mean_channels(np.ascontiguousarray(uint16_to_float32(ensure_rgb(rgb))))


def _black_holder(ir: np.ndarray) -> np.ndarray:
    """*ir* with the film holder at the frame's border and its soft edge at 0, which dust detection
    reads as no film. A dim holder or a blurred edge otherwise scores as one large defect."""
    h, w = ir.shape
    shrink = min(1.0, _HOLDER_EDGE / max(h, w))
    size = (max(1, round(w * shrink)), max(1, round(h * shrink)))
    small = negpy_core.resize_area(np.ascontiguousarray(ir), size) if shrink < 1.0 else ir
    dark = np.ascontiguousarray(small < _HOLDER_LEVEL * _FILM_LEVEL, dtype=np.uint8)
    count, labels, stats, _ = negpy_core.connected_components_with_stats(dark, 8)
    rim = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    holder = np.zeros(count, bool)
    holder[np.unique(rim)] = True
    holder &= np.asarray(stats)[:, 4] >= _HOLDER_MIN_AREA * dark.size
    holder[0] = False
    if not holder.any() or holder[labels].all():
        return ir
    distance = np.asarray(negpy_core.distance_transform(np.ascontiguousarray(~holder[labels], dtype=np.uint8), 2, 5))
    # One width for the whole edge, from medians, so dust on it does not widen it.
    levels = [
        float(np.median(small[ring])) if (ring := (distance > d) & (distance <= d + 1)).any() else 0.0 for d in range(_RIM_MAX_PX + 1)
    ]
    width = next((d for d, level in enumerate(levels) if level >= _RIM_END * levels[-1]), _RIM_MAX_PX)
    gone = np.ascontiguousarray(distance <= width + 1, dtype=np.uint8)
    if gone.shape != ir.shape:
        gone = negpy_core.resize_nearest(gone, (w, h))
    return np.where(gone > 0, np.float32(0.0), ir)


def load_camera_ir(file_path: str, visible: np.ndarray, orientation: int = 1) -> Optional[np.ndarray]:
    """The infrared plane [0, 1] of the frame at *file_path*, aligned to *visible* at its shape, or
    None without a usable one. *visible* is the whole frame, turned by EXIF *orientation* and not yet
    warped or cut."""
    path = camera_ir_path(file_path)
    if path is None:
        return None
    try:
        ir = apply_exif_orientation(_decode(path), orientation)
        (h, w), (ih, iw) = visible.shape[:2], ir.shape[:2]
        if abs(iw * h - ih * w) > _ASPECT_TOLERANCE * iw * h:
            logger.warning("Infrared RAW %s does not have the shape of its frame; ignored", path)
            return None
        level = float(negpy_core.percentiles(np.ascontiguousarray(ir).ravel(), [_FILM_PERCENTILE])[0])
        if level < _MIN_LEVEL:
            logger.warning("Infrared RAW %s is black; ignored", path)
            return None
        ir = np.minimum(ir * np.float32(max(1.0, _FILM_LEVEL / level)), np.float32(1.0))
        return _black_holder(align_ir(ir, visible))
    except Exception:
        logger.exception("Infrared RAW could not be read: %s", path)
        return None


def warp_camera_ir(ir: np.ndarray, metadata: dict, corrections: LensCorrections) -> np.ndarray:
    """*ir* through the embedded distortion correction its frame takes. The frame's own *corrections*
    set the fill scale, which CA changes; the green channel carries no CA."""
    if not corrections.distortion:
        return ir
    lens = embedded_lens(metadata, ir.shape, corrections)
    if lens is None:
        return ir
    stacked = np.ascontiguousarray(np.repeat(ir[..., None], 3, axis=2))
    return np.ascontiguousarray(np.clip(apply_lens(stacked, lens, metadata.get("orientation", 1), corrections)[..., 1], 0.0, 1.0))
