"""Shared ONNX Runtime sessions with WebGPU acceleration and a persistent Dawn shader cache.

One Dawn cache interface serves every WebGPU session in the process, because ONNX Runtime's default
WebGPU context binds a single cache pointer and rejects later sessions that supply another."""

from __future__ import annotations

import ctypes
import hashlib
import os
import threading
import weakref
from typing import TYPE_CHECKING, Any, Optional, Sequence

import numpy as np

from negpy.kernel.system.config import APP_CONFIG
from negpy.kernel.system.logging import get_logger

if TYPE_CHECKING:
    from onnxruntime import InferenceSession

logger = get_logger(__name__)

# ONNX Runtime sends usage data to Microsoft unless this is set before its first import.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

_IDLE_SECONDS = 60.0
_MAX_SHADER_KEY_BYTES = 64 * 1024
_MAX_SHADER_BLOB_BYTES = 64 * 1024 * 1024


def _shader_cache_dir() -> str:
    return os.path.join(APP_CONFIG.cache_dir, "onnx_shaders")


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
_GPU_LOCK = threading.Lock()
_webgpu_provider: Optional[str] = None
_webgpu_disabled = False
_gpu_enabled = True
_sessions: weakref.WeakSet["OnnxSession"] = weakref.WeakSet()


def _may_use_gpu() -> bool:
    return bool(APP_CONFIG.use_gpu and _gpu_enabled and not _webgpu_disabled)


def _ensure_webgpu_provider(ort: Any, label: str = "ONNX model") -> Optional[str]:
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
                logger.debug("WebGPU execution provider unavailable; %s runs on CPU", label, exc_info=True)
                _webgpu_provider = ""
        return _webgpu_provider or None


def _disable_webgpu() -> None:
    global _webgpu_disabled
    _webgpu_disabled = True


def _default_cpu_threads() -> int:
    return max(2, (os.cpu_count() or 4) // 2)


def _session_options(ort: Any, use_webgpu: bool, cpu_threads: Optional[int] = None) -> Any:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = _default_cpu_threads() if cpu_threads is None else max(1, int(cpu_threads))
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    if use_webgpu:
        opts.add_session_config_entry("ep.webgpuexecutionprovider.dawnCacheInterface", str(ctypes.addressof(_DAWN_CACHE)))
        # Retains the Dawn device and compiled pipelines across idle weight releases.
        opts.add_session_config_entry("ep.webgpuexecutionprovider.preserveDevice", "1")
    return opts


class _Loaded:
    def __init__(self, path: str, session: "InferenceSession", on_gpu: bool, wanted_gpu: bool) -> None:
        self.path = path
        self.session = session
        self.on_gpu = on_gpu
        self.wanted_gpu = wanted_gpu
        self.in_flight = 0


class OnnxSession:
    """Lazy ONNX session with WebGPU preference sync, CPU fallback, and idle weight release.
    CPU runs share the session across worker threads; GPU passes serialize on one shared lock
    so canvas redraws interleave on the GPU."""

    def __init__(
        self,
        label: str,
        *,
        cpu_threads: Optional[int] = None,
        idle_seconds: float = _IDLE_SECONDS,
    ) -> None:
        self._label = label
        self._cpu_threads = cpu_threads
        self._idle_seconds = idle_seconds
        self._lock = threading.Lock()
        self._loaded: Optional[_Loaded] = None
        self._warming = False
        self._idle: Optional[threading.Timer] = None
        _sessions.add(self)

    def _cancel_idle_locked(self) -> None:
        if self._idle is not None:
            self._idle.cancel()
            self._idle = None

    def cancel_idle(self) -> None:
        with self._lock:
            self._cancel_idle_locked()

    def sync_gpu_preference(self) -> None:
        """Drops an idle session whose device does not match the GPU preference."""
        with self._lock:
            if self._loaded is not None and self._loaded.in_flight == 0 and self._loaded.wanted_gpu != _may_use_gpu():
                self._cancel_idle_locked()
                self._loaded = None

    def _load_locked(self, path: str) -> _Loaded:
        wanted_gpu = _may_use_gpu()
        if self._loaded is not None and (self._loaded.path != path or self._loaded.wanted_gpu != wanted_gpu):
            self._cancel_idle_locked()
            self._loaded = None
        if self._loaded is None:
            import onnxruntime as ort

            gpu = _ensure_webgpu_provider(ort, self._label) if wanted_gpu else None
            opts = _session_options(ort, gpu is not None, self._cpu_threads)
            providers = [gpu, "CPUExecutionProvider"] if gpu else ["CPUExecutionProvider"]
            session = ort.InferenceSession(path, sess_options=opts, providers=providers)
            get_providers = getattr(session, "get_providers", None)
            if gpu and get_providers is not None and gpu not in get_providers():
                _disable_webgpu()
                wanted_gpu = False
                on_gpu = False
            else:
                on_gpu = bool(gpu and get_providers is not None)
            self._loaded = _Loaded(path, session, on_gpu, wanted_gpu)
        return self._loaded

    def _begin_run(self, path: str) -> _Loaded:
        with self._lock:
            loaded = self._load_locked(path)
            loaded.in_flight += 1
            self._cancel_idle_locked()
            return loaded

    def _end_run(self, loaded: _Loaded) -> None:
        with self._lock:
            loaded.in_flight -= 1
            if self._loaded is loaded and loaded.in_flight == 0:
                if loaded.wanted_gpu != _may_use_gpu():
                    self._loaded = None
                else:
                    self._release_when_idle_locked()

    def run(self, path: str, feed: dict[str, np.ndarray]) -> Sequence[Any]:
        loaded = self._begin_run(path)
        try:
            if loaded.on_gpu:
                try:
                    with _GPU_LOCK:
                        return loaded.session.run(None, feed)
                except Exception:
                    logger.warning("%s GPU run failed; falling back to CPU", self._label, exc_info=True)
                    _disable_webgpu()
                    with self._lock:
                        if self._loaded is loaded:
                            self._loaded = None
                    cpu_loaded = self._begin_run(path)
                    try:
                        return cpu_loaded.session.run(None, feed)
                    finally:
                        self._end_run(cpu_loaded)
            return loaded.session.run(None, feed)
        finally:
            self._end_run(loaded)

    def prepare_gpu_cache(self, path: str, feed: dict[str, np.ndarray]) -> None:
        """Compiles and caches WebGPU shaders once after download, leaving the session warm."""
        if not _may_use_gpu():
            return
        try:
            import onnxruntime as ort

            if _ensure_webgpu_provider(ort, self._label) is None:
                return
            loaded = self._begin_run(path)
        except Exception:
            logger.debug("%s GPU shader cache did not load after download", self._label, exc_info=True)
            return
        try:
            if loaded.on_gpu:
                with _GPU_LOCK:
                    loaded.session.run(None, feed)
        except Exception:
            logger.warning("%s GPU shader warmup failed; falling back to CPU", self._label, exc_info=True)
            _disable_webgpu()
            with self._lock:
                if self._loaded is loaded:
                    self._loaded = None
        finally:
            self._end_run(loaded)

    def warm(self, path: str) -> None:
        """Loads *path* on a background thread so a frame being decoded does not wait for it."""
        with self._lock:
            if (self._loaded is not None and self._loaded.path == path and self._loaded.wanted_gpu == _may_use_gpu()) or self._warming:
                return
            self._warming = True
        threading.Thread(target=self._warm, args=(path,), name=f"{self._label.lower().replace(' ', '-')}-warm", daemon=True).start()

    def _warm(self, path: str) -> None:
        with self._lock:
            try:
                loaded = self._load_locked(path)
            except Exception:
                logger.debug("%s model did not load ahead; the next run reports it", self._label, exc_info=True)
                return
            finally:
                self._warming = False
            if self._loaded is loaded and loaded.in_flight == 0:
                self._release_when_idle_locked()

    def _release_when_idle_locked(self) -> None:
        self._cancel_idle_locked()
        self._idle = threading.Timer(self._idle_seconds, self._release)
        self._idle.daemon = True
        self._idle.start()

    def _release(self) -> None:
        with self._lock:
            if self._loaded is not None and self._loaded.in_flight == 0:
                self._loaded = None
                self._idle = None


def set_onnx_gpu_enabled(enabled: bool) -> None:
    """Syncs the GPU Acceleration preference with ONNX Runtime sessions."""
    global _gpu_enabled
    _gpu_enabled = bool(enabled)
    for session in list(_sessions):
        session.sync_gpu_preference()
