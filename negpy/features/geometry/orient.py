"""Auto Orient: which way up a frame stands, from what is in the picture.

The photo_upright package holds the models' inference and the smoothing over a roll; the model chosen in Preferences
downloads on demand (services/assets/orient_model.py). This module turns a frame into the positive the model looks
at: film holder and lightbox cropped away, negatives inverted.
"""

from __future__ import annotations

from dataclasses import replace
from functools import partial
import os
from typing import Any, Callable, Optional, Tuple

import negpy_core
import numpy as np
from photo_upright import MODELS, OrientPrediction, auto_orient

from negpy.domain.interfaces import PipelineContext
from negpy.domain.types import LUMA_B, LUMA_G, LUMA_R
from negpy.features.geometry.logic import resolve_meter_rect
from negpy.features.geometry.models import AutocropMode, GeometryConfig
from negpy.features.geometry.processor import GeometryProcessor
from negpy.features.process.logic import detect_process_mode
from negpy.features.process.models import ProcessMode
from negpy.kernel.system.config import APP_CONFIG
from negpy.kernel.system.logging import get_logger

logger = get_logger(__name__)

ORIENT_PREVIEW_EDGE = 512
_BORDER_INSET = 0.03


def orientation_key(geometry: GeometryConfig) -> Tuple[int, bool, bool]:
    """The coarse rotation and mirrors a prediction's quarter-turns are relative to."""
    return (int(geometry.rotation) % 4, bool(geometry.flip_horizontal), bool(geometry.flip_vertical))


def upright_rotation(geometry: GeometryConfig) -> int:
    """The stored rotation that shows a frame upright without mirrors, for one that stands upright in *geometry*.
    Mirrors act after the rotation: left to right keeps the picture upright, top to bottom puts it on its head."""
    return (geometry.rotation - 2 * geometry.flip_vertical) % 4


def rotation_from_upright(upright: int, geometry: GeometryConfig) -> int:
    """The stored rotation that shows the frame upright under *geometry*'s mirrors; undoes `upright_rotation`."""
    return (upright + 2 * geometry.flip_vertical) % 4


def use_saved_orient_model(get_setting: Callable[[str, Any], Any]) -> None:
    """Run the model chosen in Preferences, unless this version does not know it."""
    saved = get_setting("orient_model", None)
    if saved in MODELS:
        APP_CONFIG.orient_model = saved


def orient_model_path(model: Optional[str] = None) -> str:
    """Where *model* is once downloaded, by default the one in use."""
    found = MODELS[model or APP_CONFIG.orient_model]
    return os.path.join(APP_CONFIG.cache_dir, "orient_model", found.version, found.file)


def orient_model_available(model: Optional[str] = None) -> bool:
    return os.path.isfile(orient_model_path(model))


def _inset_rect(rect: Tuple[float, float, float, float], frac: float) -> Tuple[float, float, float, float]:
    x1, y1, x2, y2 = rect
    dx = (x2 - x1) * frac
    dy = (y2 - y1) * frac
    if x2 - x1 > 4 * dx and y2 - y1 > 4 * dy:
        return (x1 + dx, y1 + dy, x2 - dx, y2 - dy)
    return rect


def _downsample_linear(buf: np.ndarray, max_edge: int = ORIENT_PREVIEW_EDGE) -> np.ndarray:
    h, w = buf.shape[:2]
    long_edge = max(h, w)
    arr = np.ascontiguousarray(buf[:, :, :3], dtype=np.float32)
    if long_edge <= max_edge:
        return arr
    scale = max_edge / long_edge
    nw = max(16, int(round(w * scale)))
    nh = max(16, int(round(h * scale)))
    return negpy_core.resize_area(arr, (nw, nh))


def _slice_normalized_rect(buf: np.ndarray, rect: Tuple[float, float, float, float]) -> np.ndarray:
    h, w = buf.shape[:2]
    x1 = int(np.clip(round(rect[0] * w), 0, max(0, w - 1)))
    y1 = int(np.clip(round(rect[1] * h), 0, max(0, h - 1)))
    x2 = int(np.clip(round(rect[2] * w), x1 + 1, w))
    y2 = int(np.clip(round(rect[3] * h), y1 + 1, h))
    if x2 - x1 < 16 or y2 - y1 < 16:
        return buf
    return buf[y1:y2, x1:x2]


def linear_crop_to_positive_u8(linear: np.ndarray, process_mode: str = "") -> np.ndarray:
    """Turn a cropped linear float32 RGB buffer into an 8-bit display-domain positive `(H, W, 3)`."""
    clipped = np.ascontiguousarray(np.clip(linear[:, :, :3], 0.0, 1.0), dtype=np.float32)
    mode = ProcessMode(process_mode) if process_mode else detect_process_mode(clipped)
    if mode is ProcessMode.E6:
        lo = float(np.percentile(clipped, 0.5))
        hi = float(np.percentile(clipped, 99.5))
        if hi - lo > 1e-4:
            norm = np.clip((clipped - lo) / (hi - lo), 0.0, 1.0)
        else:
            norm = clipped
        encoded = np.power(norm, np.float32(1.0 / 2.2))
        return np.clip(encoded * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)

    u8 = negpy_core.log_stretch_u8(clipped)
    if mode is ProcessMode.BW:
        f = u8.astype(np.float32)
        gray = np.clip(f[:, :, 0] * LUMA_R + f[:, :, 1] * LUMA_G + f[:, :, 2] * LUMA_B + 0.5, 0.0, 255.0).astype(np.uint8)
        return np.repeat(gray[:, :, None], 3, axis=2)
    return u8


def prepare_orient_positive(
    linear_source: np.ndarray,
    geometry: GeometryConfig,
    process_mode: str = "",
    crop_rect: Optional[Tuple[float, float, float, float]] = None,
) -> np.ndarray:
    """Transform `linear_source` into `geometry`'s uncropped display space, isolate the picture
    area, and return an 8-bit positive RGB array ready for `photo_upright.auto_orient`."""
    small = _downsample_linear(linear_source, ORIENT_PREVIEW_EDGE)
    det_geom = replace(geometry, crop_rect=None, crop_from_auto=False, autocrop_offset=0)
    ctx = PipelineContext(original_size=(small.shape[1], small.shape[0]), scale_factor=1.0, process_mode=process_mode or ProcessMode.C41)
    transformed = GeometryProcessor(det_geom).process(small, ctx)

    active_rect = crop_rect if crop_rect is not None else geometry.crop_rect
    if active_rect is not None:
        if geometry.crop_from_auto and geometry.autocrop_mode == AutocropMode.FILM:
            active_rect = _inset_rect(active_rect, _BORDER_INSET)
        picture = _slice_normalized_rect(transformed, active_rect)
    else:
        meter = resolve_meter_rect(small, det_geom, float(ORIENT_PREVIEW_EDGE))
        if meter is not None:
            picture = _slice_normalized_rect(transformed, _inset_rect(meter, _BORDER_INSET))
        else:
            picture = transformed
    return linear_crop_to_positive_u8(picture, process_mode)


def predict_in_film_mode(
    linear: np.ndarray, process_mode: str, to_positive: Callable[[str], np.ndarray], *, run_logits: Any = None
) -> OrientPrediction:
    """The prediction for `to_positive(process_mode)`. The Film Mode may be set wrong, so when that one is
    not sure, the film type detected in `linear` gets a try."""
    model = APP_CONFIG.orient_model
    look = partial(auto_orient, model=model, path=orient_model_path(model), run_logits=run_logits)
    pred = look(to_positive(process_mode))
    if not pred.unsure or not process_mode:
        return pred
    detected = detect_process_mode(linear)
    if detected == process_mode:
        return pred
    second = look(to_positive(detected))
    return pred if second.unsure else second


def predict_upright_linear(
    linear_source: np.ndarray,
    geometry: GeometryConfig,
    process_mode: str = "",
    crop_rect: Optional[Tuple[float, float, float, float]] = None,
    *,
    run_logits: Any = None,
) -> OrientPrediction:
    """The prediction for `linear_source` shown in `geometry`."""
    small = _downsample_linear(linear_source)
    return predict_in_film_mode(
        small, process_mode, lambda mode: prepare_orient_positive(small, geometry, mode, crop_rect), run_logits=run_logits
    )


def orient_prediction_for_linear(
    linear_source: np.ndarray,
    geometry: GeometryConfig,
    process_mode: str = "",
    crop_rect: Optional[Tuple[float, float, float, float]] = None,
    *,
    run_logits: Any = None,
) -> Optional[OrientPrediction]:
    """The prediction for `linear_source` shown in `geometry`, or None when the model is missing or inference fails."""
    if run_logits is None and not orient_model_available():
        logger.warning("The Auto Orient model is not downloaded: %s", orient_model_path())
        return None
    try:
        return predict_upright_linear(linear_source, geometry, process_mode, crop_rect, run_logits=run_logits)
    except Exception:
        logger.exception("Auto Orient inference failed; keeping current orientation")
        return None


def orient_turns_for_linear(
    linear_source: np.ndarray,
    geometry: GeometryConfig,
    process_mode: str = "",
    crop_rect: Optional[Tuple[float, float, float, float]] = None,
    *,
    run_logits: Any = None,
) -> int:
    """Return CCW quarter-turns `0..3` to apply on top of `geometry`, or `0` on abstention or failure."""
    pred = orient_prediction_for_linear(linear_source, geometry, process_mode, crop_rect, run_logits=run_logits)
    return 0 if pred is None else pred.turns_ccw
