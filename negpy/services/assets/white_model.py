"""The model behind ML AWB: it reads the color of the light from a linear picture.

Model: CACM (https://github.com/NothingIknow/CACM), which sits on Meta's DINOv3 backbone, converted
to ONNX. The file downloads on demand after the user accepts Meta's license, never ships with the
app, and loads on the first read."""

import hashlib
import os
import threading
from collections import OrderedDict
from typing import TYPE_CHECKING, Callable, Optional

import numpy as np

from negpy.kernel.system.config import APP_CONFIG
from negpy.kernel.system.logging import get_logger
from negpy.services.assets.model_download import download_file

if TYPE_CHECKING:
    from onnxruntime import InferenceSession

logger = get_logger(__name__)

# ONNX Runtime sends usage data to Microsoft unless this is set before its first import.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

# Names the cache directory, so a retired model's file never passes for the current one.
MODEL_VERSION = "cacm-v1"
MODEL_FILE = "cacm-fp16.onnx"
MODEL_URL = f"https://github.com/woodychow/cacm-onnx/releases/download/v1/{MODEL_FILE}"
MODEL_BYTES = 607008730
MODEL_SHA256 = "4693c066166d9ff04ae8ddfc30a265f3a844f88e9e3785b9432f12f7199978ee"
MODEL_LICENSE = "media/licenses/DINOV3.md"

# CACM's own schedule: each pass reads the picture after the light found so far is divided out.
_PASSES = 3
# A second pass that turns the light by less leaves nothing for the third to correct that a print shows.
_SETTLED_DEGREES = 1.0
_LIGHTS_KEPT = 256
# The weights fill over a gigabyte once loaded, so an idle model leaves memory.
_IDLE_SECONDS = 60.0


def _model_path() -> str:
    return os.path.join(APP_CONFIG.cache_dir, "white_model", MODEL_VERSION, MODEL_FILE)


def white_model_ready() -> bool:
    try:
        return os.path.getsize(_model_path()) == MODEL_BYTES
    except OSError:
        return False


def download_white_model(
    on_progress: Optional[Callable[[int, int], None]] = None,
    is_cancelled: Optional[Callable[[], bool]] = None,
) -> None:
    """Fetches the model. `on_progress(done, total)` reports bytes. Raises ModelDownloadError."""
    os.makedirs(os.path.dirname(_model_path()), exist_ok=True)
    done = 0

    def advance(count: int) -> None:
        nonlocal done
        done += count
        if on_progress is not None:
            on_progress(done, MODEL_BYTES)

    download_file(MODEL_URL, _model_path(), advance, is_cancelled, MODEL_SHA256)


def _degrees_between(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1.0, 1.0))))


class WhiteModel:
    """One shared instance. Threads read at the same time, because one picture is too small to keep every core
    busy. The lock guards the session and the lights, not the reads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._session = None
        self._idle: Optional[threading.Timer] = None
        self._lights: OrderedDict[bytes, np.ndarray] = OrderedDict()
        self.runs = 0

    def forget(self) -> None:
        """The next read of every picture runs the model again."""
        with self._lock:
            self._lights.clear()
            self.runs += 1

    def read_light(self, picture: np.ndarray) -> Optional[np.ndarray]:
        """The light's RGB, summing to 1, for a linear (size, size, 3) float32 picture. None, once
        logged, when the model cannot run."""
        key = hashlib.sha256(picture.tobytes()).digest()
        with self._lock:
            light = self._lights.get(key)
        if light is None:
            try:
                light = self._passes(picture)
            except Exception:
                logger.exception("ML AWB model failed; the metered white stands")
                return None
        with self._lock:
            self._lights[key] = light
            self._lights.move_to_end(key)
            if len(self._lights) > _LIGHTS_KEPT:
                self._lights.popitem(last=False)
        return light

    def _passes(self, picture: np.ndarray) -> np.ndarray:
        left = np.ascontiguousarray(picture.transpose(2, 0, 1)[None], dtype=np.float32)
        light = np.full(3, 1.0 / 3.0)
        for n in range(_PASSES):
            scaled = np.clip(left / max(float(left.max()), 1e-8), 0.0, 1.0).astype(np.float32)
            step = np.maximum(np.asarray(self._run(scaled), dtype=np.float64), 1e-8)
            step /= step.sum()
            before, light = light, light * step
            light /= light.sum()
            if n > 0 and _degrees_between(before, light) < _SETTLED_DEGREES:
                break
            left = np.clip(left / step[None, :, None, None], 0.0, None)
        return light

    def warm(self) -> None:
        """Loads the model on its own thread, so that a photo still being decoded does not wait for it."""
        if self._session is None:
            threading.Thread(target=self._warm, name="white-model", daemon=True).start()

    def _warm(self) -> None:
        with self._lock:
            try:
                self._load()
            except Exception:
                logger.debug("ML AWB model did not load ahead; the read reports it", exc_info=True)
                return
            self._release_when_idle()

    def _load(self) -> "InferenceSession":
        """The session, loaded on first use. Call with the lock held."""
        if self._session is None:
            import onnxruntime as ort

            self._session = ort.InferenceSession(_model_path(), providers=["CPUExecutionProvider"])
        return self._session

    def _run(self, image: np.ndarray) -> np.ndarray:
        with self._lock:
            session = self._load()
            self._release_when_idle()
        return np.asarray(session.run(None, {"image": image})[0])[0]

    def _release_when_idle(self) -> None:
        """Call with the lock held."""
        if self._idle is not None:
            self._idle.cancel()
        self._idle = threading.Timer(_IDLE_SECONDS, self._release)
        self._idle.daemon = True
        self._idle.start()

    def _release(self) -> None:
        with self._lock:
            self._session = None


_MODEL = WhiteModel()


def light_reader() -> Optional[Callable[[np.ndarray], Optional[np.ndarray]]]:
    """The reader the bounds analysis calls, or None while the model is not on this computer."""
    return _MODEL.read_light if white_model_ready() else None


def run_white_model_again() -> None:
    """For a command that the user gave: no photo is answered from an earlier reading."""
    _MODEL.forget()


def white_model_runs() -> int:
    """Part of a render's cache keys, so that a measurement kept from before run_white_model_again is not used."""
    return _MODEL.runs


def warm_white_model() -> None:
    """Loads the model ahead of a photo that needs it. Nothing while it is not on this computer."""
    if white_model_ready():
        _MODEL.warm()
