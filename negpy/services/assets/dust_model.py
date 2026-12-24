"""AI dust detection: a neural network that reads the visible channels of a scan and gives a dust
confidence per pixel. It replaces only the detector of Optical Removal; the repair is the same.

Model: wgradkowski/film-dust on Hugging Face (NOTICE.md). It takes linear transmission as RGB
0..1 and downloads on demand (download_model). A search takes seconds, so nothing here runs in a
preview render: the result is stored per frame, and a render only reads it.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import os
import tempfile
import zipfile
from typing import TYPE_CHECKING, Callable, Optional, Sequence, Tuple

import numpy as np

from negpy.features.hdr.models import hdr_active, hdr_token
from negpy.features.process.path import is_mono
from negpy.features.retouch.logic import DUST_CONTRAST_STEPS, compute_dust_stats
from negpy.features.rgbscan.logic import rgbscan_token
from negpy.features.rgbscan.models import is_rgb_triplet
from negpy.features.stitch.models import stitch_active, stitch_token
from negpy.kernel.system.config import APP_CONFIG
from negpy.kernel.system.logging import get_logger
from negpy.services.assets.half_frame import base_hash
from negpy.services.assets.model_download import ModelFile, download_files

if TYPE_CHECKING:
    from negpy.domain.models import WorkspaceConfig

logger = get_logger(__name__)

# Names the download directory and the stored results, so a new model never reads an old one's.
MODEL_VERSION = "film-dust-r35-v8"
MODEL_DOWNLOAD_SIZE = "about 12 MB"
_URL = "https://huggingface.co/wgradkowski/film-dust/resolve/d0393389556966055ba4fd74bac60be8b6bd8106/model.onnx"
_SHA256 = "cc800dc64b43312a8f31e89368c708805136e2b28443da5add10ab5d4a4581d2"

# Long edge of the plane the model reads: above it the time grows faster than the dust found.
DETECT_EDGE = 3600
# The model's own input size and overlap.
_TILE = 512
_OVERLAP = 64
# The model was trained on bright scans: a darker one is lifted until this percentile of its
# brightest channel reaches the target.
_LIFT_PERCENTILE = 99.5
_LIFT_TARGET = 0.85
_LIFT_MAX = 8.0
# Optical Size the contrast is measured at, the default of the Standard detector.
_CONTRAST_SIZE = 4
# Confidence under the bottom of the AI Threshold slider is not stored, which keeps a result small.
_CONFIDENCE_FLOOR = 0.05

# (confidence, contrast): uint8 planes, 0..1 over 255 and σ over DUST_CONTRAST_STEPS.
DustMap = Tuple[np.ndarray, np.ndarray]


class DustSearchCancelled(Exception):
    pass


def _model_path() -> str:
    return os.path.join(APP_CONFIG.cache_dir, "dust_model", MODEL_VERSION, "model.onnx")


def model_ready() -> bool:
    return os.path.isfile(_model_path())


def download_model(
    on_progress: Optional[Callable[[int, int], None]] = None,
    is_cancelled: Optional[Callable[[], bool]] = None,
) -> None:
    """Raises ModelDownloadError."""
    download_files([ModelFile(_URL, _model_path(), _SHA256)], on_progress, is_cancelled)


def _tile_starts(length: int) -> list[int]:
    if length <= _TILE:
        return [0]
    return [*range(0, length - _TILE, _TILE - _OVERLAP), length - _TILE]


def _tile_weight(index: int, count: int) -> np.ndarray:
    """Linear ramp on each side a tile shares with a neighbor."""
    weight = np.ones(_TILE, np.float32)
    ramp = np.arange(1, _TILE + 1, dtype=np.float32) / (_OVERLAP + 1)
    if index > 0:
        weight = np.minimum(weight, ramp)
    if index < count - 1:
        weight = np.minimum(weight, ramp[::-1])
    return weight


def run_tiled(
    rgb: np.ndarray,
    infer: Callable[[np.ndarray], np.ndarray],
    on_progress: Optional[Callable[[int], None]] = None,
    is_cancelled: Optional[Callable[[], bool]] = None,
) -> np.ndarray:
    """*infer* (1x3xTxT → TxT) over an HxWx3 image in overlapping tiles, blended into one HxW plane."""
    h, w = rgb.shape[:2]
    padded = np.pad(rgb, ((0, max(0, _TILE - h)), (0, max(0, _TILE - w)), (0, 0)), mode="reflect")
    total = np.zeros(padded.shape[:2], np.float32)
    weights = np.zeros(padded.shape[:2], np.float32)
    rows, cols = _tile_starts(padded.shape[0]), _tile_starts(padded.shape[1])
    for i, y in enumerate(rows):
        for j, x in enumerate(cols):
            if is_cancelled is not None and is_cancelled():
                raise DustSearchCancelled()
            tile = np.ascontiguousarray(padded[y : y + _TILE, x : x + _TILE].transpose(2, 0, 1)[None], dtype=np.float32)
            weight = _tile_weight(i, len(rows))[:, None] * _tile_weight(j, len(cols))[None]
            total[y : y + _TILE, x : x + _TILE] += infer(tile) * weight
            weights[y : y + _TILE, x : x + _TILE] += weight
            if on_progress is not None:
                on_progress(100 * (i * len(cols) + j + 1) // (len(rows) * len(cols)))
    return (total / weights)[:h, :w]


def _model_input(rgb: np.ndarray, mono: bool) -> np.ndarray:
    x = np.clip(rgb[:, :, :3], 0.0, 1.0)
    level = float(np.percentile(x.max(axis=2)[::4, ::4], _LIFT_PERCENTILE))
    if level < _LIFT_TARGET:
        x = np.clip(x * np.float32(min(_LIFT_MAX, _LIFT_TARGET / max(level, 1e-4))), 0.0, 1.0)
    if mono:
        x = np.repeat(x.mean(axis=2, keepdims=True), 3, axis=2)
    return x


def _infer() -> Callable[[np.ndarray], np.ndarray]:
    import onnxruntime as ort

    options = ort.SessionOptions()
    # Half the cores: the preview stays live beside a search.
    options.intra_op_num_threads = max(1, (os.cpu_count() or 2) // 2)
    # A spinning thread takes its core from the render pool.
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(_model_path(), options, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    return lambda tile: np.asarray(session.run(None, {name: tile})[0])[0, 0]


def find_dust(
    rgb: np.ndarray,
    pooled: np.ndarray,
    mono: bool,
    on_progress: Optional[Callable[[int], None]] = None,
    is_cancelled: Optional[Callable[[], bool]] = None,
) -> DustMap:
    """The dust of one frame. *rgb* and *pooled* are its linear source at DETECT_EDGE, area-averaged
    for the model and min-pooled for the grain contrast. Raises DustSearchCancelled."""
    confidence = run_tiled(_model_input(rgb, mono), _infer(), on_progress, is_cancelled)
    contrast = compute_dust_stats(pooled, _CONTRAST_SIZE)[2]
    seen = confidence >= _CONFIDENCE_FLOOR
    return (
        np.where(seen, np.clip(np.round(confidence * 255.0), 0, 255), 0).astype(np.uint8),
        np.where(seen, np.clip(np.round(contrast * DUST_CONTRAST_STEPS), 0, 255), 0).astype(np.uint8),
    )


def _frame_cut(slices: Sequence[tuple]) -> tuple:
    """The ``slice_half`` cuts as one. A diptych takes the crop first and the half after it, which
    is the cut of the split frame itself."""
    if len(slices) == 2:
        (_, split_x, crop_rect, gutter, axis), half = slices[0], slices[1][0]
    elif slices:
        half, split_x, crop_rect, gutter, axis = slices[0]
    else:
        return ()
    return int(half), float(split_x), tuple(float(v) for v in crop_rect) if crop_rect else None, float(gutter), str(axis)


def dust_map_key(source_hash: str, slices: Sequence[tuple], config: "WorkspaceConfig") -> str:
    """Identity of one frame's result: the file, how its picture is assembled and cut, and B&W or
    color. An edit fork of a roll shares it, and no slider changes it."""
    from negpy.services.rendering.lens import metadata_lens_corrections

    parts = (
        base_hash(source_hash),
        _frame_cut(slices),
        metadata_lens_corrections(config),
        # A token is empty when a part is missing, which must not read as the plain frame.
        (is_rgb_triplet(config.rgbscan), stitch_active(config.stitch), hdr_active(config.hdr)),
        rgbscan_token(config.rgbscan),
        stitch_token(config.stitch),
        hdr_token(config.hdr),
        is_mono(config.process),
    )
    return hashlib.sha256(repr(parts).encode()).hexdigest()[:32]


def _map_path(key: str) -> str:
    return os.path.join(APP_CONFIG.cache_dir, "dust_maps", MODEL_VERSION, f"{key}.npz")


def has_map(key: str) -> bool:
    return os.path.isfile(_map_path(key))


def store_map(key: str, found: DustMap) -> None:
    path = _map_path(key)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".part")
    try:
        with os.fdopen(fd, "wb") as out:
            np.savez_compressed(out, confidence=found[0], contrast=found[1])
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise
    _read_map.cache_clear()


def load_map(key: str) -> Optional[DustMap]:
    path = _map_path(key)
    return _read_map(path) if os.path.isfile(path) else None


@functools.lru_cache(maxsize=4)
def _read_map(path: str) -> Optional[DustMap]:
    try:
        with np.load(path) as data:
            return data["confidence"], data["contrast"]
    except (OSError, ValueError, KeyError, zipfile.BadZipFile):
        logger.warning("Dust result %s is unreadable; the frame needs a new search", path)
        with contextlib.suppress(OSError):
            os.unlink(path)
        return None
