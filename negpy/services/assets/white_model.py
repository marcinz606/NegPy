"""The model behind ML AWB: it reads the color of the light from a linear picture.

Model: CACM (https://github.com/NothingIknow/CACM), which sits on Meta's DINOv3 backbone, converted
to ONNX. The file downloads on demand after the user accepts Meta's license, never ships with the
app, and loads on the first read."""

import ctypes
import hashlib
import os
import threading
from collections import OrderedDict
from typing import TYPE_CHECKING, Any, Callable, Optional

import numpy as np

from negpy.features.exposure.auto_wb import SCENE_SIZE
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
# The unpacked weights are large in memory, so an idle model releases its session.
_IDLE_SECONDS = 60.0
_MAX_SHADER_KEY_BYTES = 64 * 1024
_MAX_SHADER_BLOB_BYTES = 64 * 1024 * 1024


def _model_path() -> str:
    return os.path.join(APP_CONFIG.cache_dir, "white_model", MODEL_VERSION, MODEL_FILE)


def _shader_cache_dir() -> str:
    return os.path.join(APP_CONFIG.cache_dir, "white_model", "shaders")


def _shader_cache_path(key: bytes) -> str:
    return os.path.join(_shader_cache_dir(), hashlib.sha256(key).hexdigest())


_LOAD_FN = ctypes.CFUNCTYPE(ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
_STORE_FN = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)


class _OrtDawnCacheInterface(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint32),
        ("load", _LOAD_FN),
        ("store", _STORE_FN),
        ("userdata", ctypes.c_void_p),
        ("isolation_key", ctypes.c_char_p),
    ]


def _dawn_load(
    key_ptr: Optional[int],
    key_size: int,
    val_ptr: Optional[int],
    val_size: int,
    _userdata: Optional[int],
) -> int:
    """Dawn shader cache read callback; must not raise across the C boundary."""
    try:
        if not key_ptr or not (0 < key_size <= _MAX_SHADER_KEY_BYTES):
            return 0
        path = _shader_cache_path(ctypes.string_at(key_ptr, key_size))
        if not val_ptr:
            size = os.path.getsize(path)
            return size if 0 < size <= _MAX_SHADER_BLOB_BYTES else 0
        if not (0 < val_size <= _MAX_SHADER_BLOB_BYTES):
            return 0
        with open(path, "rb") as fh:
            data = fh.read(_MAX_SHADER_BLOB_BYTES + 1)
        if len(data) != val_size:
            return 0
        ctypes.memmove(val_ptr, data, val_size)
        return val_size
    except BaseException:
        return 0


def _dawn_store(
    key_ptr: Optional[int],
    key_size: int,
    val_ptr: Optional[int],
    val_size: int,
    _userdata: Optional[int],
) -> None:
    """Dawn shader cache write callback; writes atomically and must not raise across the C boundary."""
    tmp = ""
    try:
        if not key_ptr or not (0 < key_size <= _MAX_SHADER_KEY_BYTES) or not val_ptr or not (0 < val_size <= _MAX_SHADER_BLOB_BYTES):
            return
        dest = _shader_cache_path(ctypes.string_at(key_ptr, key_size))
        data = ctypes.string_at(val_ptr, val_size)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        tmp = f"{dest}.{os.getpid()}.{threading.get_ident()}.part"
        with open(tmp, "wb") as out:
            out.write(data)
        os.replace(tmp, dest)
    except BaseException:
        if tmp:
            try:
                os.remove(tmp)
            except OSError:
                pass


# Kept alive for the lifetime of the process: ORT binds one pointer to its shared WebGPU device.
_SHADER_CACHE_ISOLATION = b"negpy-webgpu-v1"
_DAWN_LOAD_CB = _LOAD_FN(_dawn_load)
_DAWN_STORE_CB = _STORE_FN(_dawn_store)
_DAWN_CACHE = _OrtDawnCacheInterface(1, _DAWN_LOAD_CB, _DAWN_STORE_CB, None, _SHADER_CACHE_ISOLATION)

_webgpu_lock = threading.Lock()
_webgpu_provider: Optional[str] = None
_webgpu_disabled = False
_gpu_enabled = True


def _may_use_gpu() -> bool:
    return bool(APP_CONFIG.use_gpu and _gpu_enabled and not _webgpu_disabled)


def _ensure_webgpu_provider(ort: Any) -> Optional[str]:
    """Registers the WebGPU plugin once and returns its provider name, or None."""
    global _webgpu_provider
    if not _may_use_gpu():
        return None
    with _webgpu_lock:
        if _webgpu_provider is None:
            try:
                import onnxruntime_ep_webgpu as webgpu_ep

                name = webgpu_ep.get_ep_name()
                if not any(d.ep_name == name for d in ort.get_ep_devices()):
                    ort.register_execution_provider_library(name, webgpu_ep.get_library_path())
                _webgpu_provider = name
            except Exception:
                logger.debug("WebGPU execution provider unavailable; ML AWB runs on CPU", exc_info=True)
                _webgpu_provider = ""
        return _webgpu_provider or None


def _disable_webgpu() -> None:
    global _webgpu_disabled
    _webgpu_disabled = True


def _cpu_threads() -> int:
    return max(2, (os.cpu_count() or 4) // 2)


def _session_options(ort: Any, use_webgpu: bool) -> Any:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = _cpu_threads()
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    if use_webgpu:
        opts.add_session_config_entry("ep.webgpuexecutionprovider.dawnCacheInterface", str(ctypes.addressof(_DAWN_CACHE)))
        # Retains the Dawn device and compiled pipelines across idle weight releases.
        opts.add_session_config_entry("ep.webgpuexecutionprovider.preserveDevice", "1")
    return opts


def white_model_ready() -> bool:
    try:
        return os.path.getsize(_model_path()) == MODEL_BYTES
    except OSError:
        return False


def download_white_model(
    on_progress: Optional[Callable[[int, int], None]] = None,
    is_cancelled: Optional[Callable[[], bool]] = None,
) -> None:
    """Fetches the model and builds its GPU shader cache when available. `on_progress(done, total)`
    reports bytes. Raises ModelDownloadError."""
    os.makedirs(os.path.dirname(_model_path()), exist_ok=True)
    done = 0

    def advance(count: int) -> None:
        nonlocal done
        done += count
        if on_progress is not None:
            on_progress(done, MODEL_BYTES)

    download_file(MODEL_URL, _model_path(), advance, is_cancelled, MODEL_SHA256)
    run_white_model_again()
    if is_cancelled is None or not is_cancelled():
        _MODEL.prepare_gpu_cache()


def _degrees_between(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1.0, 1.0))))


class WhiteModel:
    """One shared instance. CPU reads share a bounded thread pool; GPU reads run one pass at a time so
    canvas redraws interleave on the shared GPU."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._gpu_lock = threading.Lock()
        self._session = None
        self._on_gpu = False
        self._wanted_gpu: Optional[bool] = None
        self._warming = False
        self._in_flight = 0
        self._idle: Optional[threading.Timer] = None
        self._lights: OrderedDict[bytes, np.ndarray] = OrderedDict()
        self.runs = 0

    def _stale_device(self) -> bool:
        return self._wanted_gpu is not None and self._wanted_gpu != _may_use_gpu()

    def sync_gpu_preference(self) -> None:
        """Drops an idle session whose device no longer matches the GPU preference."""
        with self._lock:
            if self._session is not None and self._in_flight == 0 and self._stale_device():
                if self._idle is not None:
                    self._idle.cancel()
                    self._idle = None
                self._session = None
                self._on_gpu = False
                self._wanted_gpu = None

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
        with self._lock:
            if self._session is not None or self._warming:
                return
            self._warming = True
        threading.Thread(target=self._warm, name="white-model", daemon=True).start()

    def prepare_gpu_cache(self) -> None:
        """Compiles and caches the WebGPU shaders once right after download, leaving the session warm."""
        if not _may_use_gpu():
            return
        try:
            import onnxruntime as ort

            if _ensure_webgpu_provider(ort) is None:
                return
            session, on_gpu = self._begin_run()
        except Exception:
            logger.debug("ML AWB GPU shader cache did not load after download", exc_info=True)
            return
        try:
            if on_gpu:
                with self._gpu_lock:
                    session.run(None, {"image": np.zeros((1, 3, SCENE_SIZE, SCENE_SIZE), dtype=np.float32)})
        except Exception:
            logger.warning("ML AWB GPU shader warmup failed; falling back to CPU", exc_info=True)
            _disable_webgpu()
            with self._lock:
                if self._session is session:
                    self._session = None
                    self._on_gpu = False
                    self._wanted_gpu = None
        finally:
            self._end_run()

    def _warm(self) -> None:
        with self._lock:
            try:
                self._load()
            except Exception:
                logger.debug("ML AWB model did not load ahead; the read reports it", exc_info=True)
                return
            finally:
                self._warming = False
            if self._in_flight == 0:
                self._release_when_idle()

    def _load(self) -> "InferenceSession":
        """The session, loaded on first use. Call with the lock held."""
        if self._session is None:
            import onnxruntime as ort

            wanted_gpu = _may_use_gpu()
            gpu = _ensure_webgpu_provider(ort) if wanted_gpu else None
            opts = _session_options(ort, gpu is not None)
            providers = [gpu, "CPUExecutionProvider"] if gpu else ["CPUExecutionProvider"]
            session = ort.InferenceSession(_model_path(), sess_options=opts, providers=providers)
            get_providers = getattr(session, "get_providers", None)
            if gpu and get_providers is not None and gpu not in get_providers():
                _disable_webgpu()
                wanted_gpu = False
                self._on_gpu = False
            else:
                self._on_gpu = bool(gpu and get_providers is not None)
            self._wanted_gpu = wanted_gpu
            self._session = session
        return self._session

    def _begin_run(self) -> tuple["InferenceSession", bool]:
        with self._lock:
            if self._session is not None and self._in_flight == 0 and self._stale_device():
                self._session = None
                self._on_gpu = False
                self._wanted_gpu = None
            session = self._load()
            on_gpu = self._on_gpu
            self._in_flight += 1
            if self._idle is not None:
                self._idle.cancel()
                self._idle = None
            return session, on_gpu

    def _end_run(self) -> None:
        with self._lock:
            self._in_flight -= 1
            if self._in_flight == 0 and self._session is not None:
                if self._stale_device():
                    self._session = None
                    self._on_gpu = False
                    self._wanted_gpu = None
                else:
                    self._release_when_idle()

    def _run(self, image: np.ndarray) -> np.ndarray:
        session, on_gpu = self._begin_run()
        try:
            if on_gpu:
                try:
                    with self._gpu_lock:
                        out = session.run(None, {"image": image})[0]
                except Exception:
                    logger.warning("ML AWB GPU run failed; falling back to CPU", exc_info=True)
                    _disable_webgpu()
                    with self._lock:
                        if self._session is session:
                            self._session = None
                            self._on_gpu = False
                            self._wanted_gpu = None
                        cpu_session = self._load()
                    out = cpu_session.run(None, {"image": image})[0]
            else:
                out = session.run(None, {"image": image})[0]
        finally:
            self._end_run()
        return np.asarray(out)[0]

    def _release_when_idle(self) -> None:
        """Call with the lock held."""
        if self._idle is not None:
            self._idle.cancel()
        self._idle = threading.Timer(_IDLE_SECONDS, self._release)
        self._idle.daemon = True
        self._idle.start()

    def _release(self) -> None:
        with self._lock:
            if self._in_flight == 0:
                self._session = None
                self._on_gpu = False
                self._wanted_gpu = None


_MODEL = WhiteModel()


def set_white_model_gpu_enabled(enabled: bool) -> None:
    """Syncs the GPU Acceleration preference with ML AWB inference."""
    global _gpu_enabled
    _gpu_enabled = bool(enabled)
    _MODEL.sync_gpu_preference()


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
