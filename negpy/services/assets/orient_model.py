"""Download and ONNX Runtime execution of an Auto Orient model: on demand, never shipped with the app."""

import os
from typing import Callable, Optional

import numpy as np
from photo_upright import MODELS
from photo_upright._predict import IMAGE_SIZE

from negpy.kernel.system.config import APP_CONFIG
from negpy.services.assets.model_download import download_file
from negpy.services.assets.onnx_session import OnnxSession

_ORIENT_BATCH_SHAPE = (4, 6, IMAGE_SIZE, IMAGE_SIZE)
# Two CPU threads per call so worker threads can run several frames side by side on CPU.
_SESSION = OnnxSession("Auto Orient", cpu_threads=2)


def orient_model_path(model: Optional[str] = None) -> str:
    """Where *model* is once downloaded, by default the one in use."""
    found = MODELS[model or APP_CONFIG.orient_model]
    return os.path.join(APP_CONFIG.cache_dir, "orient_model", found.version, found.file)


def run_orient_logits(batch: np.ndarray, *, model: str, path: str) -> np.ndarray:
    """`(N, 4)` logits at *model*'s temperature for an `(N, 6, 288, 288)` float32 batch."""
    temperature = MODELS[model].temperature
    out = _SESSION.run(path, {"pixel_values": batch})[0]
    return np.asarray(out, dtype=np.float32) / temperature


def prepare_orient_gpu_cache(path: str) -> None:
    """Compiles and caches WebGPU shaders for *path* right after download."""
    _SESSION.prepare_gpu_cache(path, {"pixel_values": np.zeros(_ORIENT_BATCH_SHAPE, dtype=np.float32)})


def download_orient_model(
    model: str,
    on_progress: Optional[Callable[[int, int], None]] = None,
    is_cancelled: Optional[Callable[[], bool]] = None,
) -> None:
    """Fetches *model*, a key of photo_upright.MODELS, and builds its GPU shader cache when available.
    `on_progress(done, total)` reports bytes. Raises ModelDownloadError."""
    wanted = MODELS[model]
    path = orient_model_path(model)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    done = 0

    def advance(count: int) -> None:
        nonlocal done
        done += count
        if on_progress is not None:
            on_progress(done, wanted.bytes)

    download_file(wanted.url, path, advance, is_cancelled, wanted.sha256)
    if is_cancelled is None or not is_cancelled():
        prepare_orient_gpu_cache(path)
