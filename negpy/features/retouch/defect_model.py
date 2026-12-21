"""Neural optical dust and scratch detector, Beer-Lambert translucent spot unmixer, and
PatchMatch plus MeanFlow structure refiner on linear transmittance."""

from __future__ import annotations

import hashlib
import math
import os
import shutil
import sys
import tempfile
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Tuple

import negpy_core
import numpy as np

from negpy.domain.types import LUMA_B, LUMA_G, LUMA_R, ImageBuffer
from negpy.features.retouch.heal import _prepare_stroke
from negpy.features.retouch.models import HEAL_SIZE_MAX, HEAL_SIZE_MIN, HEAL_SIZE_REF
from negpy.kernel.image.logic import get_luminance
from negpy.kernel.system.config import APP_CONFIG
from negpy.kernel.system.i18n import tr
from negpy.kernel.system.paths import get_resource_path
from negpy.kernel.system.version import get_app_version

ML_DETECT_MAX = 4096
ML_DETECT_MAX_CPU = 2240
ML_COARSE_HAIR_EDGE = 1344
ML_RADON_MIN_EDGE = 1600
_DEFAULT_SLIDER = 0.66
_PROB_LOOSE = 0.16
_PROB_DEFAULT = 0.50
_PROB_TIGHT = 0.97
_LOG_FLOOR = 1.0e-5
_LOG_CEIL = 64.0
_DENS_MIN = np.float32(-math.log10(_LOG_CEIL))
_DENS_MAX = np.float32(4.2)

MODEL_VERSION = "defect_model_v0.2.0-alpha"
_DEFAULT_BASE_URL = f"https://github.com/woodychow/NegPy/releases/download/{MODEL_VERSION}"
MASK_FILE = "defect_mask_v0.2.0-alpha.onnx"
DINO_FILE = "defect_dino_ctx_v0.2.0-alpha.onnx"
FLOW_FILE = "defect_flow_refiner_v0.2.0-alpha.onnx"
# (published path, local filename, expected bytes, expected sha256)
_ASSETS: Tuple[Tuple[str, str, int, str], ...] = (
    (
        MASK_FILE,
        MASK_FILE,
        47_629_913,
        "00d69183236ef916873020b811f20c99b536e21b9997c3e825c7171f54866ecf",
    ),
    (
        DINO_FILE,
        DINO_FILE,
        44_259_610,
        "b76faaadbfa031e7d999457410f423d94f2a54b1beef1e7dd713a8826db49696",
    ),
    (
        FLOW_FILE,
        FLOW_FILE,
        19_707_439,
        "0d95a6574faf96a92b0bd07485cb40f23609f4f41e6688504a1fedae5e422015",
    ),
)
_USER_AGENT = f"NegPy/{get_app_version()} (+https://github.com/marcinz606/NegPy)"
_CHUNK = 256 * 1024

_MODEL_REL_PATH = f"negpy/features/retouch/weights/{MASK_FILE}"
_DINO_MODEL_REL_PATH = f"negpy/features/retouch/weights/{DINO_FILE}"
_FLOW_MODEL_REL_PATH = f"negpy/features/retouch/weights/{FLOW_FILE}"
_DINO_INPUT_SIZE = 336
_HW_SINGLE_PASS_MAX = 1600
_HW_TILE_SMALL = 512
_HW_TILE_PREVIEW = 1600
_HW_TILE_EXPORT = 1600
_HW_TILE_BUCKETS = (_HW_TILE_SMALL, _HW_TILE_EXPORT)
_FLOW_HW_BATCH = 8

_session_lock = threading.RLock()
_mask_entry: Optional[Tuple[Any, str]] = None
_bg_mask_entry: Optional[Tuple[Any, str]] = None
_hw_sessions: Dict[Tuple[str, str, int, int], Any] = {}
_hw_fallback_forced: bool = False
_dino_input_cache: Dict[Tuple[str, int], bool] = {}

_dino_lock = threading.RLock()
_dino_entry: Optional[Tuple[Any, str, str]] = None
_bg_dino_entry: Optional[Tuple[Any, str]] = None

_flow_lock = threading.RLock()
_flow_entry: Optional[Tuple[Any, str, str, bool]] = None
_bg_flow_entry: Optional[Tuple[Any, str]] = None

_thread_local = threading.local()


def set_background_ml_thread(on: bool) -> None:
    """Mark the current thread for the background CPU thread budget."""
    _thread_local.background = bool(on)


def is_background_ml_thread() -> bool:
    return bool(getattr(_thread_local, "background", False))


def _cpu_session_threads(background: bool = False) -> int:
    cores = os.cpu_count() or 8
    if background:
        return max(2, cores // 4)
    return min(8, cores)


class DefectDownloadError(Exception):
    pass


def _model_dir() -> str:
    override = os.environ.get("NEGPY_DEFECT_MODEL_DIR")
    return override if override else os.path.join(APP_CONFIG.cache_dir, "defect_model", MODEL_VERSION)


def _model_path(filename: str) -> str:
    return os.path.join(_model_dir(), filename)


def _resolve_weight_path(env_var: str, filename: str, bundled_rel: str) -> str:
    override = os.environ.get(env_var)
    if override:
        return override
    cached = _model_path(filename)
    if os.path.isfile(cached):
        return cached
    bundled = get_resource_path(bundled_rel)
    if os.path.isfile(bundled):
        return bundled
    return cached


def defect_model_path() -> str:
    return _resolve_weight_path("NEGPY_DEFECT_MODEL_PATH", MASK_FILE, _MODEL_REL_PATH)


def dino_model_path() -> str:
    return _resolve_weight_path("NEGPY_DINO_MODEL_PATH", DINO_FILE, _DINO_MODEL_REL_PATH)


def flow_refiner_model_path() -> str:
    return _resolve_weight_path("NEGPY_FLOW_MODEL_PATH", FLOW_FILE, _FLOW_MODEL_REL_PATH)


def _expected_asset_bytes(filename: str) -> int:
    for _remote, name, expected_bytes, _sha in _ASSETS:
        if name == filename:
            return expected_bytes
    return 0


def _weight_file_valid(path: str, env_var: str, filename: str) -> bool:
    try:
        if not os.path.isfile(path):
            return False
        sz = os.path.getsize(path)
    except OSError:
        return False
    if os.environ.get(env_var):
        return sz > 0
    expected = _expected_asset_bytes(filename)
    return sz == expected if expected > 0 else sz > 0


def defect_model_ready() -> bool:
    """Return True when all three ONNX weight files are present and size-verified on disk."""
    return (
        _weight_file_valid(defect_model_path(), "NEGPY_DEFECT_MODEL_PATH", MASK_FILE)
        and _weight_file_valid(dino_model_path(), "NEGPY_DINO_MODEL_PATH", DINO_FILE)
        and _weight_file_valid(flow_refiner_model_path(), "NEGPY_FLOW_MODEL_PATH", FLOW_FILE)
    )


def _discard(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def _base_url() -> str:
    return (os.environ.get("NEGPY_DEFECT_MODEL_BASE_URL") or _DEFAULT_BASE_URL).rstrip("/")


def download_defect_model(
    on_progress: Optional[Callable[[int, int], None]] = None,
    is_cancelled: Optional[Callable[[], bool]] = None,
) -> None:
    """Download missing optical defect ONNX weights atomically into `APP_CONFIG.cache_dir`."""
    mdir = _model_dir()
    os.makedirs(mdir, exist_ok=True)
    base = _base_url()
    total = sum(expected_bytes for _remote, _name, expected_bytes, _sha in _ASSETS)
    done = 0
    for remote, name, expected_bytes, expected_sha in _ASSETS:
        dest = _model_path(name)
        if os.path.isfile(dest) and os.path.getsize(dest) == expected_bytes:
            done += expected_bytes
            if on_progress is not None:
                on_progress(done, total)
            continue
        fd, tmp = tempfile.mkstemp(dir=mdir, prefix=f".{name}.", suffix=".part")
        digest = hashlib.sha256()
        try:
            request = urllib.request.Request(f"{base}/{remote}", headers={"User-Agent": _USER_AGENT})
            with urllib.request.urlopen(request, timeout=30) as response, os.fdopen(fd, "wb") as out:
                fd = -1
                while True:
                    if is_cancelled is not None and is_cancelled():
                        raise DefectDownloadError(tr("Download cancelled."))
                    chunk = response.read(_CHUNK)
                    if not chunk:
                        break
                    out.write(chunk)
                    digest.update(chunk)
                    done += len(chunk)
                    if on_progress is not None:
                        on_progress(done, total)
            if expected_sha and digest.hexdigest() != expected_sha:
                raise DefectDownloadError(tr("Downloaded file failed checksum verification."))
        except DefectDownloadError:
            if fd >= 0:
                os.close(fd)
            _discard(tmp)
            raise
        except Exception as exc:
            if fd >= 0:
                os.close(fd)
            _discard(tmp)
            raise DefectDownloadError(tr("Download failed: {value}", value=exc)) from exc
        os.replace(tmp, dest)


def flow_default_steps() -> int:
    """Return 1 NFE for the distilled MeanFlow structure refiner."""
    return 1


def _coreml_runtime_usable() -> bool:
    """Return True when macOS Metal/ANE IOSurface events are accessible outside Seatbelt."""
    if sys.platform != "darwin":
        return False
    try:
        with open("/dev/null", "r+"):
            return True
    except OSError:
        return False


def _coreml_cache_dir(cache_tag: str, max_entries: int = 24) -> str:
    """Return a model- and shape-isolated, LRU-bounded CoreML plan cache directory."""
    override = os.environ.get("NEGPY_COREML_CACHE_DIR")
    root = override if override else os.path.join(APP_CONFIG.cache_dir, "onnx_coreml_v1")
    target = os.path.join(root, cache_tag)
    try:
        os.makedirs(target, exist_ok=True)
        os.utime(target, None)
        entries = [os.path.join(root, d) for d in os.listdir(root) if d != cache_tag and os.path.isdir(os.path.join(root, d))]
        if len(entries) >= max_entries:
            entries.sort(key=lambda p: os.path.getmtime(p))
            for stale in entries[: len(entries) - max_entries + 1]:
                shutil.rmtree(stale, ignore_errors=True)
        return target
    except OSError:
        fallback = os.path.join(tempfile.gettempdir(), "negpy_onnx_coreml_v1", cache_tag)
        os.makedirs(fallback, exist_ok=True)
        return fallback


def active_ml_backend() -> str:
    """Return the active ONNX Runtime backend (`cuda`, `rocm`, `dml`, `coreml`, or `cpu`)."""
    if _hw_fallback_forced:
        return "cpu"
    req = os.environ.get("NEGPY_ORT_PROVIDER", "auto").strip().lower()
    if req == "cpu":
        return "cpu"
    import onnxruntime as ort

    avail = set(ort.get_available_providers())
    if req in ("cuda", "auto") and "CUDAExecutionProvider" in avail:
        return "cuda"
    if req in ("rocm", "auto") and "ROCMExecutionProvider" in avail:
        return "rocm"
    if req in ("dml", "directml", "auto") and "DmlExecutionProvider" in avail:
        return "dml"
    if req in ("coreml", "auto") and "CoreMLExecutionProvider" in avail and _coreml_runtime_usable():
        return "coreml"
    return "cpu"


def _make_cpu_session(mpath: str, *, background: bool = False):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.intra_op_num_threads = _cpu_session_threads(background=background)
    return ort.InferenceSession(mpath, sess_options=opts, providers=["CPUExecutionProvider"])


def _make_hw_session(mpath: str, backend: str, free_dims: Tuple[Tuple[str, int], ...], cache_tag: str = "default"):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.intra_op_num_threads = _cpu_session_threads(background=is_background_ml_thread())
    for dim_name, dim_val in free_dims:
        opts.add_free_dimension_override_by_name(dim_name, int(dim_val))

    if backend == "cuda":
        providers: List[Any] = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    elif backend == "rocm":
        providers = ["ROCMExecutionProvider", "CPUExecutionProvider"]
    elif backend == "dml":
        providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
    elif backend == "coreml":
        m_stem = os.path.splitext(os.path.basename(mpath))[0]
        try:
            m_sig = f"{m_stem}_{int(os.path.getmtime(mpath))}_{cache_tag}"
        except OSError:
            m_sig = f"{m_stem}_{cache_tag}"
        providers = [
            (
                "CoreMLExecutionProvider",
                {
                    "ModelFormat": "MLProgram",
                    "MLComputeUnits": "CPUAndGPU",
                    "ModelCacheDirectory": _coreml_cache_dir(m_sig),
                },
            ),
            "CPUExecutionProvider",
        ]
    else:
        return _make_cpu_session(mpath, background=is_background_ml_thread())
    return ort.InferenceSession(mpath, sess_options=opts, providers=providers)


def ml_detect_max() -> int:
    """Detection long-edge cap for the active execution backend."""
    return ML_DETECT_MAX if active_ml_backend() != "cpu" else ML_DETECT_MAX_CPU


def ml_runtime_token() -> str:
    """Active backend, detection resolution cap, and model version, or empty when weights are absent."""
    if not defect_model_ready():
        return ""
    return f"{active_ml_backend()}{ml_detect_max()}_{MODEL_VERSION}"


def _get_flow_session() -> Tuple[Optional[Any], bool]:
    global _flow_entry, _bg_flow_entry, _hw_fallback_forced
    mpath = flow_refiner_model_path()
    if is_background_ml_thread():
        bg_ent = _bg_flow_entry
        if bg_ent is not None and bg_ent[1] == mpath:
            return bg_ent[0], False
        with _flow_lock:
            bg_ent = _bg_flow_entry
            if bg_ent is not None and bg_ent[1] == mpath:
                return bg_ent[0], False
            if not os.path.isfile(mpath):
                return None, False
            try:
                sess = _make_cpu_session(mpath, background=True)
            except Exception:
                return None, False
            _bg_flow_entry = (sess, mpath)
            return sess, False
    # CoreML compiles fixed-batch plans slowly for small per-frame patch counts, so only discrete GPUs use hardware here.
    hw = active_ml_backend()
    backend = hw if hw in ("cuda", "rocm", "dml") else "cpu"
    ent = _flow_entry
    if ent is not None and ent[1] == mpath and ent[2] == backend:
        return ent[0], ent[3]
    with _flow_lock:
        hw = active_ml_backend()
        backend = hw if hw in ("cuda", "rocm", "dml") else "cpu"
        ent = _flow_entry
        if ent is not None and ent[1] == mpath and ent[2] == backend:
            return ent[0], ent[3]
        if not os.path.isfile(mpath):
            return None, False
        if backend != "cpu":
            try:
                f_stem = os.path.splitext(os.path.basename(mpath))[0]
                sess = _make_hw_session(mpath, backend, (("B", _FLOW_HW_BATCH),), cache_tag=f"{f_stem}_b{_FLOW_HW_BATCH}")
                _flow_entry = (sess, mpath, backend, True)
                return sess, True
            except Exception:
                _hw_fallback_forced = True
        try:
            sess = _make_cpu_session(mpath)
        except Exception:
            return None, False
        _flow_entry = (sess, mpath, "cpu", False)
        return sess, False


def _get_dino_session():
    global _dino_entry, _bg_dino_entry, _hw_fallback_forced
    mpath = dino_model_path()
    if is_background_ml_thread():
        bg_ent = _bg_dino_entry
        if bg_ent is not None and bg_ent[1] == mpath:
            return bg_ent[0]
        with _dino_lock:
            bg_ent = _bg_dino_entry
            if bg_ent is None or bg_ent[1] != mpath:
                sess = _make_cpu_session(mpath, background=True)
                _bg_dino_entry = (sess, mpath)
                return sess
            return bg_ent[0]
    # DINOv2 runs once per frame; skip CoreML graph compilation overhead and accelerate on discrete GPUs only.
    hw = active_ml_backend()
    backend = hw if hw in ("cuda", "rocm", "dml") else "cpu"
    ent = _dino_entry
    if ent is not None and ent[1] == mpath and ent[2] == backend:
        return ent[0]
    with _dino_lock:
        hw = active_ml_backend()
        backend = hw if hw in ("cuda", "rocm", "dml") else "cpu"
        ent = _dino_entry
        if ent is not None and ent[1] == mpath and ent[2] == backend:
            return ent[0]
        if backend != "cpu":
            try:
                sess = _make_hw_session(mpath, backend, (("B", 1),))
                _dino_entry = (sess, mpath, backend)
                return sess
            except Exception:
                _hw_fallback_forced = True
        sess = _make_cpu_session(mpath)
        _dino_entry = (sess, mpath, "cpu")
        return sess


def _get_session():
    global _mask_entry, _bg_mask_entry
    mpath = defect_model_path()
    if is_background_ml_thread():
        bg_ent = _bg_mask_entry
        if bg_ent is not None and bg_ent[1] == mpath:
            return bg_ent[0]
        with _session_lock:
            bg_ent = _bg_mask_entry
            if bg_ent is None or bg_ent[1] != mpath:
                sess = _make_cpu_session(mpath, background=True)
                _bg_mask_entry = (sess, mpath)
                return sess
            return bg_ent[0]
    ent = _mask_entry
    if ent is not None and ent[1] == mpath:
        return ent[0]
    with _session_lock:
        ent = _mask_entry
        if ent is None or ent[1] != mpath:
            sess = _make_cpu_session(mpath)
            _mask_entry = (sess, mpath)
            return sess
        return ent[0]


def _mask_has_dino_input() -> bool:
    """Check whether the mask ONNX graph expects `dino_tile` without allocating an unused CPU session."""
    mpath = defect_model_path()
    try:
        sz = os.path.getsize(mpath)
        key = (mpath, sz)
        with _session_lock:
            cached = _dino_input_cache.get(key)
        if cached is not None:
            return cached
        with open(mpath, "rb") as fh:
            has_dino = b"dino_tile" in fh.read(65536)
            if not has_dino and sz > 65536:
                fh.seek(max(0, sz - 65536))
                has_dino = b"dino_tile" in fh.read(65536)
        with _session_lock:
            _dino_input_cache[key] = has_dino
        return has_dino
    except OSError:
        return "dino_tile" in {inp.name for inp in _get_session().get_inputs()}


def _get_hw_tile_session(tile_h: int, tile_w: Optional[int] = None):
    global _hw_fallback_forced
    backend = active_ml_backend()
    if backend == "cpu":
        return None
    th = int(tile_h)
    tw = th if tile_w is None else int(tile_w)
    mpath = defect_model_path()
    key = (mpath, backend, th, tw)
    with _session_lock:
        sess = _hw_sessions.get(key)
        if sess is not None:
            return sess
        gh, gw = max(1, th // 16), max(1, tw // 16)
        dims: Tuple[Tuple[str, int], ...] = (
            (("B", 1), ("H", th), ("W", tw), ("GH", gh), ("GW", gw)) if _mask_has_dino_input() else (("B", 1), ("H", th), ("W", tw))
        )
        try:
            m_stem = os.path.splitext(os.path.basename(mpath))[0]
            tag = f"{m_stem}_tile_{th}" if th == tw else f"{m_stem}_rect_{th}x{tw}"
            sess = _make_hw_session(mpath, backend, dims, cache_tag=tag)
            _hw_sessions[key] = sess
            return sess
        except Exception:
            _hw_fallback_forced = True
            return None


def _stats_for_session(sess, stats_b811: np.ndarray) -> np.ndarray:
    for inp in sess.get_inputs():
        if inp.name == "stats":
            ch = inp.shape[1] if len(inp.shape) >= 2 else 8
            if isinstance(ch, int) and ch == 6:
                return stats_b811[:, :6]
            return stats_b811
    return stats_b811


def _run_dino_batch(pos_rgb_b3hw: np.ndarray) -> np.ndarray:
    sess = _get_dino_session()
    out = sess.run(["dino_ctx"], {"pos_rgb": pos_rgb_b3hw})
    return np.asarray(out[0], dtype=np.float32)


def _run_onnx_batch(inp5_bchw: np.ndarray, stats_b811: np.ndarray, dino_tile: Optional[np.ndarray] = None) -> np.ndarray:
    global _hw_fallback_forced
    b, _, h, w = inp5_bchw.shape
    if (
        not is_background_ml_thread()
        and b == 1
        and h % 64 == 0
        and w % 64 == 0
        and max(h, w) <= _HW_TILE_EXPORT
        and active_ml_backend() != "cpu"
    ):
        hw_sess = _get_hw_tile_session(h, w)
        if hw_sess is not None:
            in_names = {inp.name for inp in hw_sess.get_inputs()}
            st_in = _stats_for_session(hw_sess, stats_b811)
            try:
                if "dino_tile" in in_names:
                    dt = np.zeros((1, 768, h // 16, w // 16), dtype=np.float32) if dino_tile is None else dino_tile
                    out = hw_sess.run(["logits"], {"inp5": inp5_bchw, "stats": st_in, "dino_tile": dt})
                else:
                    out = hw_sess.run(["logits"], {"inp5": inp5_bchw, "stats": st_in})
                return np.asarray(out[0], dtype=np.float32)
            except Exception:
                _hw_fallback_forced = True

    sess = _get_session()
    in_names = {inp.name for inp in sess.get_inputs()}
    st_in = _stats_for_session(sess, stats_b811)
    if "dino_tile" in in_names:
        if dino_tile is None:
            dino_tile = np.zeros((b, 768, max(1, h // 16), max(1, w // 16)), dtype=np.float32)
        out = sess.run(["logits"], {"inp5": inp5_bchw, "stats": st_in, "dino_tile": dino_tile})
    else:
        out = sess.run(["logits"], {"inp5": inp5_bchw, "stats": st_in})
    return np.asarray(out[0], dtype=np.float32)


def ml_prob_bar(slider: float) -> float:
    """UI threshold (higher = conservative, 1.0 = off) -> model probability cutoff."""
    s = float(np.clip(slider, 0.0, 1.0))
    if s >= 1.0:
        return math.inf
    if s <= _DEFAULT_SLIDER:
        return _PROB_LOOSE + (_PROB_DEFAULT - _PROB_LOOSE) * (s / _DEFAULT_SLIDER)
    t = (s - _DEFAULT_SLIDER) / (1.0 - _DEFAULT_SLIDER)
    return _PROB_DEFAULT + (_PROB_TIGHT - _PROB_DEFAULT) * t


def _box3x3_sub(plane: np.ndarray) -> np.ndarray:
    p = np.pad(plane, ((1, 1), (1, 1)), mode="edge")
    horiz = (p[:, :-2] + p[:, 1:-1] + p[:, 2:]) * np.float32(1.0 / 3.0)
    return (horiz[:-2, :] + horiz[1:-1, :] + horiz[2:, :]) * np.float32(1.0 / 3.0)


def _erode_dilate_2x2(plane: np.ndarray, passes: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    mn = plane
    mx = plane
    for i in range(passes):
        pad_spec = ((0, 1), (0, 1)) if i == 0 else ((1, 0), (1, 0))
        pmn = np.pad(mn, pad_spec, mode="edge")
        pmx = np.pad(mx, pad_spec, mode="edge")
        mn = np.minimum(np.minimum(pmn[:-1, :-1], pmn[:-1, 1:]), np.minimum(pmn[1:, :-1], pmn[1:, 1:]))
        mx = np.maximum(np.maximum(pmx[:-1, :-1], pmx[:-1, 1:]), np.maximum(pmx[1:, :-1], pmx[1:, 1:]))
    return mn, mx


def _resize_inp5(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    in_h, in_w = arr.shape[:2]
    if (in_h, in_w) == (out_h, out_w):
        return np.ascontiguousarray(arr, dtype=np.float32)
    rgb = negpy_core.resize_linear(np.ascontiguousarray(arr[:, :, :3], dtype=np.float32), (out_w, out_h))
    y0 = negpy_core.resize_linear(np.ascontiguousarray(arr[:, :, 3], dtype=np.float32), (out_w, out_h))
    y1 = negpy_core.resize_linear(np.ascontiguousarray(arr[:, :, 4], dtype=np.float32), (out_w, out_h))
    out = np.empty((out_h, out_w, 5), dtype=np.float32)
    out[:, :, :3] = rgb
    out[:, :, 3] = y0
    out[:, :, 4] = y1
    return out


def _sanitize_trans(arr: np.ndarray, floor: float = _LOG_FLOOR) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if not np.isfinite(a).all():
        a = np.nan_to_num(a, nan=floor, posinf=_LOG_CEIL, neginf=floor)
    return np.ascontiguousarray(np.clip(a, floor, _LOG_CEIL), dtype=np.float32)


def prepare_inp5(
    trans_rgb: np.ndarray,
    target_long_edge: int = ML_DETECT_MAX,
    min_pooled_rgb: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build `[sh, sw, 5]` float32 input `[R_area, G_area, B_area, Y_min, Y_max]`.

    When `trans_rgb` is already an area-averaged preview, `min_pooled_rgb` supplies the
    full-resolution min-pooled luminance peaks that area averaging smoothed away.
    """
    h, w = trans_rgb.shape[:2]
    if max(h, w) <= target_long_edge:
        t = _sanitize_trans(trans_rgb)
        y_luma = np.asarray(negpy_core.luminance(t), dtype=np.float32)
        out = np.empty((h, w, 5), dtype=np.float32)
        out[:, :, :3] = t
        if min_pooled_rgb is not None:
            mp = _sanitize_trans(min_pooled_rgb)
            y_mp = get_luminance(mp)
            if y_mp.shape != (h, w):
                y_mp = negpy_core.resize_linear(np.ascontiguousarray(y_mp, dtype=np.float32), (w, h))
            out[:, :, 3] = np.minimum(y_luma, y_mp)
        else:
            out[:, :, 3] = y_luma
        out[:, :, 4] = y_luma
        return out

    src = _sanitize_trans(trans_rgb)
    ratio = max(h, w) / float(target_long_edge)
    out_w = max(16, int(round(w / ratio)))
    out_h = max(16, int(round(h / ratio)))
    rgb_s = np.clip(np.asarray(negpy_core.resize_area(src, (out_w, out_h)), dtype=np.float32), _LOG_FLOOR, _LOG_CEIL)
    y_luma = np.asarray(negpy_core.luminance(src), dtype=np.float32)
    k_sz = 2 if ratio <= 2.1 else 3
    kern = np.ones((k_sz, k_sz), dtype=np.uint8)
    y_min = negpy_core.morphology_ex(y_luma, negpy_core.MORPH_ERODE, kern)
    y_max = negpy_core.morphology_ex(y_luma, negpy_core.MORPH_DILATE, kern)
    out = np.empty((out_h, out_w, 5), dtype=np.float32)
    out[:, :, :3] = rgb_s
    out[:, :, 3] = np.clip(np.asarray(negpy_core.resize_linear(y_min, (out_w, out_h)), dtype=np.float32), _LOG_FLOOR, _LOG_CEIL)
    out[:, :, 4] = np.clip(np.asarray(negpy_core.resize_linear(y_max, (out_w, out_h)), dtype=np.float32), _LOG_FLOOR, _LOG_CEIL)
    return out


def downsample_inp5(inp5: np.ndarray, target_long_edge: int) -> np.ndarray:
    """Downsample an existing `[H, W, 5]` `inp5` tensor without re-filtering the full-resolution source."""
    h, w = inp5.shape[:2]
    if max(h, w) <= target_long_edge:
        return np.ascontiguousarray(inp5, dtype=np.float32)
    ratio = max(h, w) / float(target_long_edge)
    out_w = max(16, int(round(w / ratio)))
    out_h = max(16, int(round(h / ratio)))
    rgb_s = np.clip(
        np.asarray(negpy_core.resize_area(np.ascontiguousarray(inp5[:, :, :3], dtype=np.float32), (out_w, out_h)), dtype=np.float32),
        1.0e-5,
        64.0,
    )
    k_sz = 2 if ratio <= 2.1 else 3
    kern = np.ones((k_sz, k_sz), dtype=np.uint8)
    y_min = negpy_core.morphology_ex(np.ascontiguousarray(inp5[:, :, 3], dtype=np.float32), negpy_core.MORPH_ERODE, kern)
    y_max = negpy_core.morphology_ex(np.ascontiguousarray(inp5[:, :, 4], dtype=np.float32), negpy_core.MORPH_DILATE, kern)
    out = np.empty((out_h, out_w, 5), dtype=np.float32)
    out[:, :, :3] = rgb_s
    out[:, :, 3] = np.clip(np.asarray(negpy_core.resize_linear(y_min, (out_w, out_h)), dtype=np.float32), 1.0e-5, 64.0)
    out[:, :, 4] = np.clip(np.asarray(negpy_core.resize_linear(y_max, (out_w, out_h)), dtype=np.float32), 1.0e-5, 64.0)
    return out


def infer_film_mode_codes(dens_sub: np.ndarray, process_mode: Optional[str] = None) -> Tuple[float, float]:
    """Return `(polarity_code, chroma_mode_code)`:
    `polarity_code`: `+1.0` for negative (`Color Negative`, `B&W Negative`), `-1.0` for positive (`Transparency`).
    `chroma_mode_code`: `+1.0` for C-41 color negative, `0.0` for color slide, `-1.0` for monochrome B&W.
    """
    rg_p90 = float(np.percentile(np.abs(dens_sub[:, :, 0] - dens_sub[:, :, 1]), 90.0))
    gb_p90 = float(np.percentile(np.abs(dens_sub[:, :, 1] - dens_sub[:, :, 2]), 90.0))
    is_mono_data = max(rg_p90, gb_p90) < 0.025

    if process_mode is not None:
        m = str(process_mode).strip().lower()
        if m in ("transparency", "e-6", "e6", "slide", "positive"):
            return -1.0, 0.0
        if m in ("b&w negative", "b&w", "bw", "monochrome"):
            return 1.0, -1.0
        if m in ("color negative", "c41", "c-41", "negative"):
            return 1.0, (-1.0 if is_mono_data else 1.0)

    if is_mono_data:
        return 1.0, -1.0

    p05 = np.percentile(dens_sub, 5.0, axis=(0, 1))
    med = np.median(dens_sub, axis=(0, 1))
    if (p05[2] - p05[0] >= 0.18 and p05[1] - p05[0] >= 0.06) or (med[2] - med[0] >= 0.14 and med[1] - med[0] >= 0.05):
        return 1.0, 1.0
    return -1.0, 0.0


def detect_live_film_rois(
    trans_rgb: np.ndarray,
) -> Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]:
    """Detect `(stats_roi, active_roi)` as `(y0, y1, x0, x1)` in `trans_rgb` pixel coordinates.
    `stats_roi` excludes holder and rebate margins from percentile statistics; `active_roi` bounds
    UNet tiling to the film area. Cropped scans and uniform buffers return the full frame."""
    h, w = trans_rgb.shape[:2]
    whole = (0, h, 0, w)
    if min(h, w) < 128:
        return whole, whole

    det_max = 512
    src = _sanitize_trans(trans_rgb[:, :, :3], floor=0.0)
    if max(h, w) > det_max:
        sc = det_max / float(max(h, w))
        dw = max(16, int(round(w * sc)))
        dh = max(16, int(round(h * sc)))
        det = np.asarray(negpy_core.resize_area(src, (dw, dh)), dtype=np.float32)
    else:
        det = src
        dh, dw = h, w

    fp = negpy_core.film_and_picture(np.ascontiguousarray(det, dtype=np.float32))
    film_roi: Optional[Tuple[int, int, int, int]] = None
    gate_roi: Tuple[int, int, int, int] = (0, dh, 0, dw)
    if fp is not None and fp[0] is not None:
        f_raw, g_raw = fp
        fy0, fy1, fx0, fx1 = [int(v) for v in f_raw]
        gy0, gy1, gx0, gx1 = [int(v) for v in g_raw]
        if fy1 - fy0 >= dh // 4 and fx1 - fx0 >= dw // 4:
            film_roi = (max(0, fy0), min(dh, fy1), max(0, fx0), min(dw, fx1))
            if gy1 - gy0 >= dh // 5 and gx1 - gx0 >= dw // 5:
                gate_roi = (max(0, gy0), min(dh, gy1), max(0, gx0), min(dw, gx1))
            else:
                gate_roi = film_roi

    # Walk inward past flat opaque holder masks (D > 2.1, low row/col spread) or flat raw backlight.
    # Runs hitting `max_trim` found no frame boundary (e.g. a uniform dark test frame) and trim 0.
    oy0, oy1, ox0, ox1 = film_roi if film_roi is not None else (0, dh, 0, dw)
    sub_lum = np.asarray(negpy_core.luminance(np.ascontiguousarray(det[oy0:oy1, ox0:ox1], dtype=np.float32)), dtype=np.float32)
    bh, bw = sub_lum.shape
    if bh >= 32 and bw >= 32:
        r_p10, r_p90 = np.percentile(sub_lum, [10.0, 90.0], axis=1)
        c_p10, c_p90 = np.percentile(sub_lum, [10.0, 90.0], axis=0)
        r_dark = ((sub_lum < 0.0085).mean(axis=1) >= 0.78) & ((r_p90 - r_p10) < 0.0085)
        c_dark = ((sub_lum < 0.0085).mean(axis=0) >= 0.78) & ((c_p90 - c_p10) < 0.0085)
        r_bright = ((sub_lum > 0.945).mean(axis=1) >= 0.78) & ((r_p90 - r_p10) < 0.030)
        c_bright = ((sub_lum > 0.945).mean(axis=0) >= 0.78) & ((c_p90 - c_p10) < 0.030)
        r_dead = r_dark | r_bright
        c_dead = c_dark | c_bright

        def _walk(mask_1d: np.ndarray, limit: int, from_start: bool) -> int:
            n = int(mask_1d.size)
            i = 0
            while i < limit and bool(mask_1d[i if from_start else n - 1 - i]):
                i += 1
            return 0 if i >= limit else i

        ly = max(1, int(round(0.28 * bh)))
        lx = max(1, int(round(0.28 * bw)))
        t_top = _walk(r_dead, ly, True)
        t_bot = _walk(r_dead, ly, False)
        t_left = _walk(c_dead, lx, True)
        t_right = _walk(c_dead, lx, False)
        hy0, hy1 = oy0 + t_top, oy1 - t_bot
        hx0, hx1 = ox0 + t_left, ox1 - t_right
    else:
        hy0, hy1, hx0, hx1 = oy0, oy1, ox0, ox1

    outer_det = (hy0, hy1, hx0, hx1)
    gate_det = (max(gate_roi[0], hy0), min(gate_roi[1], hy1), max(gate_roi[2], hx0), min(gate_roi[3], hx1))

    sy = h / float(dh)
    sx = w / float(dw)
    gy0_f = int(round(gate_det[0] * sy))
    gy1_f = int(round(gate_det[1] * sy))
    gx0_f = int(round(gate_det[2] * sx))
    gx1_f = int(round(gate_det[3] * sx))
    if (gy1_f - gy0_f) * (gx1_f - gx0_f) < int(0.20 * h * w) or gy1_f - gy0_f < 32 or gx1_f - gx0_f < 32:
        return whole, whole

    trimmed_gate = (gy1_f - gy0_f) < int(0.95 * h) or (gx1_f - gx0_f) < int(0.95 * w)
    if trimmed_gate:
        ins_y = int(round(0.01 * (gy1_f - gy0_f)))
        ins_x = int(round(0.01 * (gx1_f - gx0_f)))
        stats_roi = (
            max(0, gy0_f + ins_y),
            min(h, gy1_f - ins_y),
            max(0, gx0_f + ins_x),
            min(w, gx1_f - ins_x),
        )
    else:
        stats_roi = whole

    ay0_f = min(gy0_f, int(round(outer_det[0] * sy)))
    ay1_f = max(gy1_f, int(round(outer_det[1] * sy)))
    ax0_f = min(gx0_f, int(round(outer_det[2] * sx)))
    ax1_f = max(gx1_f, int(round(outer_det[3] * sx)))
    pad_y = int(round(0.025 * h))
    pad_x = int(round(0.025 * w))
    cand_active = (max(0, ay0_f - pad_y), min(h, ay1_f + pad_y), max(0, ax0_f - pad_x), min(w, ax1_f + pad_x))
    if (cand_active[1] - cand_active[0]) * (cand_active[3] - cand_active[2]) >= int(0.88 * h * w):
        active_roi = whole
    else:
        active_roi = cand_active
    return stats_roi, active_roi


def compute_frame_stats_vec(
    inp5_hwc: np.ndarray,
    film_scale_val: float = 1.0,
    process_mode: Optional[str] = None,
    stats_roi: Optional[Tuple[int, int, int, int]] = None,
) -> np.ndarray:
    """Compute `[8]` float32 conditioning vector `[p05_r, p05_g, p05_b, inv_span_y, grain_cap, scale_code, polarity_code, chroma_mode_code]`."""
    full_rgb = inp5_hwc[:, :, :3]
    if stats_roi is not None:
        sy0, sy1, sx0, sx1 = stats_roi
        if sy1 - sy0 >= 16 and sx1 - sx0 >= 16:
            trans_rgb = full_rgb[sy0:sy1, sx0:sx1]
        else:
            trans_rgb = full_rgb
    else:
        trans_rgb = full_rgb
    h, w = trans_rgb.shape[:2]
    stride = max(1, min(h, w) // 384)
    sub = _sanitize_trans(trans_rgb[::stride, ::stride])
    dens = -np.log10(sub)
    p05_rgb = np.percentile(dens, 5.0, axis=(0, 1)).astype(np.float32)
    dy = dens[:, :, 0] * np.float32(LUMA_R) + dens[:, :, 1] * np.float32(LUMA_G) + dens[:, :, 2] * np.float32(LUMA_B)
    p05_y, p95_y = np.percentile(dy, [5.0, 95.0])
    span_y = max(float(p95_y - p05_y), 0.30)
    inv_span = float(1.0 / span_y)

    ph, pw = min(h, 128), min(w, 128)
    ys = [h // 4 - ph // 2, (3 * h) // 4 - ph // 2] if h >= 256 else [0]
    xs = [w // 4 - pw // 2, (3 * w) // 4 - pw // 2] if w >= 256 else [0]
    g_vals = []
    for y0 in ys:
        for x0 in xs:
            y0c, x0c = max(0, y0), max(0, x0)
            patch = _sanitize_trans(trans_rgb[y0c : y0c + ph, x0c : x0c + pw])
            dp = -np.log10(patch)
            dyp = (dp[:, :, 0] * np.float32(LUMA_R) + dp[:, :, 1] * np.float32(LUMA_G) + dp[:, :, 2] * np.float32(LUMA_B)) * np.float32(
                inv_span
            )
            g_vals.append(np.abs(dyp - _box3x3_sub(dyp)).ravel())
    g_all = np.concatenate(g_vals)
    grain_med_norm = max(float(np.median(g_all)), 0.0035)
    grain_cap_norm = max(3.5 * grain_med_norm, 0.022)

    scale_code = float(np.clip(math.log2(max(float(film_scale_val), 0.25)), -2.0, 2.0))
    polarity_code, chroma_mode_code = infer_film_mode_codes(dens, process_mode=process_mode)
    return np.array(
        [p05_rgb[0], p05_rgb[1], p05_rgb[2], inv_span, grain_cap_norm, scale_code, polarity_code, chroma_mode_code],
        dtype=np.float32,
    )


def build_positive_dino_frame(
    trans_rgb: np.ndarray,
    polarity_code: float,
    out_size: int = _DINO_INPUT_SIZE,
    stats_rgb: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Convert raw transmittance `[H, W, 3]` into an upright positive `[3, out_size, out_size]`
    float32 tensor in `[0, 1]` for `DINOv2-Small-Reg4`."""
    t_f32 = _sanitize_trans(trans_rgb[:, :, :3])
    small_t = (
        t_f32
        if t_f32.shape[:2] == (out_size, out_size)
        else np.asarray(negpy_core.resize_linear(t_f32, (out_size, out_size)), dtype=np.float32)
    )
    dens = -np.log10(np.clip(small_t, _LOG_FLOOR, _LOG_CEIL))
    if stats_rgb is not None and stats_rgb.shape[0] >= 16 and stats_rgb.shape[1] >= 16:
        st_f32 = _sanitize_trans(stats_rgb[:, :, :3])
        st_small = np.asarray(
            negpy_core.resize_linear(st_f32, (min(out_size, st_f32.shape[1]), min(out_size, st_f32.shape[0]))), dtype=np.float32
        )
        st_dens = -np.log10(np.clip(st_small, _LOG_FLOOR, _LOG_CEIL))
        lo = np.percentile(st_dens, 2.5, axis=(0, 1)).astype(np.float32)
        hi = np.percentile(st_dens, 98.0, axis=(0, 1)).astype(np.float32)
    else:
        lo = np.percentile(dens, 2.5, axis=(0, 1)).astype(np.float32)
        hi = np.percentile(dens, 98.0, axis=(0, 1)).astype(np.float32)
    span = np.maximum(hi - lo, np.float32(0.28))
    norm_d = np.clip((dens - lo[None, None, :]) / span[None, None, :], 0.0, 1.0)
    pos = norm_d if polarity_code >= 0.0 else (np.float32(1.0) - norm_d)
    if polarity_code < 0.0:
        pos = np.clip(np.power(np.clip(pos, 0.0, 1.0), 0.85), 0.0, 1.0)
    return np.ascontiguousarray(np.moveaxis(pos.astype(np.float32), 2, 0))


def sample_dino_roi_np(
    dino_ctx_chw: np.ndarray,
    rx0: float,
    ry0: float,
    rx1: float,
    ry1: float,
    out_gh: int,
    out_gw: int,
) -> np.ndarray:
    """Exact `align_corners=False` bilinear RoI sampler on `[C, GH, GW]` -> `[C, out_gh, out_gw]`."""
    _, gh, gw = dino_ctx_chw.shape
    u = rx0 + (np.arange(out_gw, dtype=np.float32) + 0.5) / float(max(out_gw, 1)) * (rx1 - rx0)
    v = ry0 + (np.arange(out_gh, dtype=np.float32) + 0.5) / float(max(out_gh, 1)) * (ry1 - ry0)

    gx = np.clip(u * float(gw) - 0.5, 0.0, float(gw - 1))
    gy = np.clip(v * float(gh) - 0.5, 0.0, float(gh - 1))

    x0 = np.floor(gx).astype(np.int32)
    y0 = np.floor(gy).astype(np.int32)
    x1 = np.minimum(x0 + 1, gw - 1)
    y1 = np.minimum(y0 + 1, gh - 1)

    wx = (gx - x0).astype(np.float32)[None, None, :]
    wy = (gy - y0).astype(np.float32)[None, :, None]

    v_top = dino_ctx_chw[:, y0, :] * (1.0 - wy) + dino_ctx_chw[:, y1, :] * wy
    out = v_top[:, :, x0] * (1.0 - wx) + v_top[:, :, x1] * wx
    return np.ascontiguousarray(out, dtype=np.float32)


def compute_dino_context_pair(
    trans_rgb: np.ndarray,
    polarity_code: float,
    rot90_tta: bool = True,
    stats_rgb: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Compute whole-frame `DINOv2` `[768, 24, 24]` context at `336x336` and rotate it `90 deg` CCW for TTA."""
    pos0 = build_positive_dino_frame(trans_rgb, polarity_code=polarity_code, stats_rgb=stats_rgb)
    ctx0 = _run_dino_batch(pos0[None, ...])[0]
    if not rot90_tta:
        return ctx0, None
    ctx90 = np.ascontiguousarray(np.rot90(ctx0, 1, axes=(1, 2)))
    return ctx0, ctx90


def _hann_2d(tile_h: int, tile_w: int, overlap: int) -> np.ndarray:
    def ramp_1d(n: int) -> np.ndarray:
        w = np.ones(n, dtype=np.float32)
        ov = min(overlap, n // 2)
        if ov > 0:
            t = np.linspace(0.0, math.pi * 0.5, ov + 2, dtype=np.float32)[1:-1]
            r = np.sin(t) ** 2
            w[:ov] = r
            w[-ov:] = r[::-1]
        return w

    return np.outer(ramp_1d(tile_h), ramp_1d(tile_w)).astype(np.float32)


def _tile_starts(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile, stride))
    if not starts or starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def _sigmoid_logits(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logits.astype(np.float32, copy=False), -20.0, 20.0)))


def _call_batch_fn(
    run_batch_fn: Callable,
    inp_bchw: np.ndarray,
    stats_b811: np.ndarray,
    dino_tile: Optional[np.ndarray],
) -> np.ndarray:
    if run_batch_fn is _run_onnx_batch:
        return _run_onnx_batch(inp_bchw, stats_b811, dino_tile)
    try:
        return run_batch_fn(inp_bchw, stats_b811, dino_tile)
    except TypeError:
        return run_batch_fn(inp_bchw, stats_b811[:, :6])


def _pad_chw_to_min_hw(chw: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    _, h, w = chw.shape
    ph = max(0, target_h - h)
    pw = max(0, target_w - w)
    if ph == 0 and pw == 0:
        return chw
    mode = "reflect" if (ph < h and pw < w and h > 1 and w > 1) else "edge"
    return np.pad(chw, ((0, 0), (0, ph), (0, pw)), mode=mode)


def _decode_raw_output(raw_bchw: np.ndarray) -> np.ndarray:
    """Decode `[B, 3, H, W]` or `[B, 6, H, W]` model output: sigmoid on `[0:3]`, linear `dd_rgb` on `[3:6]`."""
    p3 = _sigmoid_logits(raw_bchw[:, :3])
    if raw_bchw.shape[1] >= 6:
        dd = np.asarray(raw_bchw[:, 3:6], dtype=np.float32)
        return np.concatenate([p3, dd], axis=1)
    return p3


def _predict_single_orientation(
    inp5_hwc: np.ndarray,
    svec: np.ndarray,
    run_batch_fn: Callable,
    dino_ctx_chw: Optional[np.ndarray] = None,
    tile_size: int = 2176,
    overlap: int = 64,
    batch_size: int = 2,
    on_batch_done: Optional[Callable[[int, int], None]] = None,
) -> np.ndarray:
    h, w = inp5_hwc.shape[:2]
    chw = np.ascontiguousarray(np.moveaxis(inp5_hwc.astype(np.float32, copy=False), 2, 0))
    sdim = int(svec.size)
    use_hw_buckets = run_batch_fn is _run_onnx_batch and active_ml_backend() != "cpu"

    if max(h, w) <= (_HW_SINGLE_PASS_MAX if use_hw_buckets else tile_size + 64):
        if use_hw_buckets:
            # Pad to one canonical square bucket (512 or 1600) so 0 deg, 90 deg TTA, 1344 px coarse
            # passes, and all aspect ratios share a single compiled CoreML/GPU graph.
            sq = _HW_TILE_SMALL if max(h, w) <= _HW_TILE_SMALL else _HW_SINGLE_PASS_MAX
            target_h, target_w = sq, sq
        else:
            target_h = ((max(h, 64) + 63) // 64) * 64
            target_w = ((max(w, 64) + 63) // 64) * 64
        inp = _pad_chw_to_min_hw(chw, target_h, target_w)[None, ...] if (target_h > h or target_w > w) else chw[None, ...]
        ih, iw = inp.shape[2], inp.shape[3]
        dt = (
            sample_dino_roi_np(dino_ctx_chw, 0.0, 0.0, iw / float(w), ih / float(h), ih // 16, iw // 16)[None, ...]
            if dino_ctx_chw is not None
            else None
        )
        raw = _call_batch_fn(run_batch_fn, inp, svec.reshape(1, sdim, 1, 1), dt)
        if on_batch_done is not None:
            on_batch_done(1, 1)
        return _decode_raw_output(raw[:, :, :h, :w])[0]

    if use_hw_buckets:
        tile_size = _HW_TILE_EXPORT
        batch_size = 1

    th = tile_size if use_hw_buckets else min(tile_size, ((max(h, 64) + 63) // 64) * 64)
    tw = tile_size if use_hw_buckets else min(tile_size, ((max(w, 64) + 63) // 64) * 64)
    if th > h or tw > w:
        chw = _pad_chw_to_min_hw(chw, max(h, th), max(w, tw))
    fh, fw = chw.shape[1], chw.shape[2]

    ys = _tile_starts(fh, th, max(16, th - overlap))
    xs = _tile_starts(fw, tw, max(16, tw - overlap))
    win = _hann_2d(th, tw, overlap)

    acc: Optional[np.ndarray] = None
    wsum = np.zeros((fh, fw), dtype=np.float32)

    coords = [(y0, x0) for y0 in ys for x0 in xs]
    total_batches = max(1, (len(coords) + batch_size - 1) // batch_size)
    for b_idx, b0 in enumerate(range(0, len(coords), batch_size), 1):
        chunk = coords[b0 : b0 + batch_size]
        batch_t = np.stack([chw[:, y0 : y0 + th, x0 : x0 + tw] for y0, x0 in chunk], axis=0)
        batch_s = np.broadcast_to(svec[None, :, None, None], (len(chunk), sdim, 1, 1)).copy()
        batch_d = (
            np.stack(
                [
                    sample_dino_roi_np(
                        dino_ctx_chw,
                        x0 / float(w),
                        y0 / float(h),
                        (x0 + tw) / float(w),
                        (y0 + th) / float(h),
                        th // 16,
                        tw // 16,
                    )
                    for y0, x0 in chunk
                ],
                axis=0,
            )
            if dino_ctx_chw is not None
            else None
        )
        dec = _decode_raw_output(_call_batch_fn(run_batch_fn, batch_t, batch_s, batch_d))
        if acc is None:
            acc = np.zeros((dec.shape[1], fh, fw), dtype=np.float32)
        for k, (y0, x0) in enumerate(chunk):
            acc[:, y0 : y0 + th, x0 : x0 + tw] += dec[k] * win[None, :, :]
            wsum[y0 : y0 + th, x0 : x0 + tw] += win
        if on_batch_done is not None:
            on_batch_done(b_idx, total_batches)

    assert acc is not None
    inv_w = 1.0 / np.maximum(wsum, 1.0e-6)
    return (acc * inv_w[None, :, :])[:, :h, :w].astype(np.float32)


def predict_defect_probabilities(
    inp5_hwc: np.ndarray,
    film_scale_val: float = 1.0,
    run_batch_fn: Callable = _run_onnx_batch,
    tile_size: int = 2176,
    overlap: int = 64,
    batch_size: int = 2,
    rot90_tta: bool = True,
    return_core: bool = False,
    process_mode: Optional[str] = None,
    dino_ctx_pair: Optional[Tuple[np.ndarray, Optional[np.ndarray]]] = None,
    return_dd: bool = False,
    on_fraction: Optional[Callable[[float], None]] = None,
    svec_override: Optional[np.ndarray] = None,
):
    """Run ONNX inference on `HxWx5` input, returning `(p_spot, p_hair)` (or with `p_core` / `dd_hwc`)."""
    svec = (
        np.asarray(svec_override, dtype=np.float32)
        if svec_override is not None
        else compute_frame_stats_vec(inp5_hwc, film_scale_val=film_scale_val, process_mode=process_mode)
    )
    ctx0: Optional[np.ndarray] = None
    ctx90: Optional[np.ndarray] = None
    if dino_ctx_pair is not None:
        ctx0, ctx90 = dino_ctx_pair
    elif run_batch_fn is _run_onnx_batch and _mask_has_dino_input():
        ctx0, ctx90 = compute_dino_context_pair(inp5_hwc[:, :, :3], polarity_code=float(svec[6]), rot90_tta=rot90_tta)

    was_hw = run_batch_fn is _run_onnx_batch and not is_background_ml_thread() and not _hw_fallback_forced and active_ml_backend() != "cpu"
    span0 = 0.5 if rot90_tta else 1.0
    cb0 = (lambda i, n: on_fraction(span0 * (i / float(n)))) if on_fraction is not None else None
    c0 = _predict_single_orientation(inp5_hwc, svec, run_batch_fn, ctx0, tile_size, overlap, batch_size, on_batch_done=cb0)
    if was_hw and _hw_fallback_forced:
        # Restart cleanly on CPU so tiles never mix hardware FP16 and CPU FP32 outputs.
        c0 = _predict_single_orientation(inp5_hwc, svec, run_batch_fn, ctx0, tile_size, overlap, batch_size, on_batch_done=cb0)
        was_hw = False
    if not rot90_tta:
        dd0 = np.ascontiguousarray(np.moveaxis(c0[3:6], 0, 2)) if c0.shape[0] >= 6 else None
        if return_dd:
            return (c0[0], c0[1], c0[2], dd0)
        return (c0[0], c0[1], c0[2]) if return_core else (c0[0], c0[1])

    inp_r = np.ascontiguousarray(np.rot90(inp5_hwc, 1, axes=(0, 1)))
    cb1 = (lambda i, n: on_fraction(0.5 + 0.5 * (i / float(n)))) if on_fraction is not None else None
    cr = _predict_single_orientation(inp_r, svec, run_batch_fn, ctx90, tile_size, overlap, batch_size, on_batch_done=cb1)
    if was_hw and _hw_fallback_forced:
        c0 = _predict_single_orientation(inp5_hwc, svec, run_batch_fn, ctx0, tile_size, overlap, batch_size, on_batch_done=cb0)
        cr = _predict_single_orientation(inp_r, svec, run_batch_fn, ctx90, tile_size, overlap, batch_size, on_batch_done=cb1)
    c1 = np.ascontiguousarray(np.rot90(cr, -1, axes=(1, 2)))

    ps = np.float32(0.5) * (c0[0] + c1[0])
    ph = np.float32(0.60) * np.float32(0.5) * (c0[1] + c1[1]) + np.float32(0.40) * np.maximum(c0[1], c1[1])
    pc = np.float32(0.5) * (c0[2] + c1[2])
    if return_dd:
        dd_hwc = np.ascontiguousarray(np.moveaxis(np.float32(0.5) * (c0[3:6] + c1[3:6]), 0, 2)) if c0.shape[0] >= 6 else None
        return (ps, ph, pc, dd_hwc)
    return (ps, ph, pc) if return_core else (ps, ph)


def _dilate3x3_bool(m: np.ndarray) -> np.ndarray:
    p = np.pad(m, ((1, 1), (1, 1)), mode="constant", constant_values=False)
    horiz = p[:, :-2] | p[:, 1:-1] | p[:, 2:]
    return horiz[:-2, :] | horiz[1:-1, :] | horiz[2:, :]


def _close_directional_gaps(m_hair: np.ndarray, p_hair: Optional[np.ndarray] = None, weak_bar: float = 0.10) -> np.ndarray:
    """Close 1-4 px collinear gaps unconditionally, plus up to 24 px tilted collinear gaps
    (slopes in {-2, -1, 0, 1, 2}, up to +-10 deg) along faint transport scratches where weak
    `p_hair >= weak_bar` bridges two segments."""
    if not m_hair.any():
        return m_hair
    b = m_hair > 0
    ph = np.pad(b, ((0, 0), (2, 2)), mode="constant", constant_values=False)
    dh = ph[:, :-4] | ph[:, 1:-3] | ph[:, 2:-2] | ph[:, 3:-1] | ph[:, 4:]
    ph2 = np.pad(dh, ((0, 0), (2, 2)), mode="constant", constant_values=False)
    ch = ph2[:, :-4] & ph2[:, 1:-3] & ph2[:, 2:-2] & ph2[:, 3:-1] & ph2[:, 4:]

    pv = np.pad(b, ((2, 2), (0, 0)), mode="constant", constant_values=False)
    dv = pv[:-4, :] | pv[1:-3, :] | pv[2:-2, :] | pv[3:-1, :] | pv[4:, :]
    pv2 = np.pad(dv, ((2, 2), (0, 0)), mode="constant", constant_values=False)
    cv = pv2[:-4, :] & pv2[1:-3, :] & pv2[2:-2, :] & pv2[3:-1, :] & pv2[4:, :]
    out = b | ch | cv

    if p_hair is not None:
        weak = p_hair >= np.float32(weak_bar)

        def _bridge_vertical(mask_in: np.ndarray, wk: np.ndarray) -> np.ndarray:
            mp = np.pad(mask_in, ((0, 0), (1, 1)), mode="constant", constant_values=False)
            m3 = mp[:, :-2] | mp[:, 1:-1] | mp[:, 2:]
            pad_v = np.pad(m3.astype(np.int32), ((13, 12), (2, 2)), mode="constant")
            cs = np.cumsum(pad_v, axis=0)
            h, w = mask_in.shape
            ab1 = (cs[13 : 13 + h, :] - cs[9 : 9 + h, :]) > 0
            ab2 = (cs[9 : 9 + h, :] - cs[5 : 5 + h, :]) > 0
            ab3 = (cs[5 : 5 + h, :] - cs[1 : 1 + h, :]) > 0
            bl1 = (cs[18 : 18 + h, :] - cs[14 : 14 + h, :]) > 0
            bl2 = (cs[22 : 22 + h, :] - cs[18 : 18 + h, :]) > 0
            bl3 = (cs[25 : 25 + h, :] - cs[22 : 22 + h, :]) > 0
            bridged = np.zeros_like(mask_in)
            for m in (-2, -1, 0, 1, 2):
                m_mid = 0 if m == 0 else (1 if m > 0 else -1)
                has_ab = ab1[:, 2 : 2 + w] | ab2[:, 2 - m_mid : 2 + w - m_mid] | ab3[:, 2 - m : 2 + w - m]
                has_bl = bl1[:, 2 : 2 + w] | bl2[:, 2 + m_mid : 2 + w + m_mid] | bl3[:, 2 + m : 2 + w + m]
                bridged |= has_ab & has_bl & wk
            return bridged

        out = out | _bridge_vertical(out, weak) | _bridge_vertical(out.T, weak.T).T

    return out.astype(np.uint8)


def _hysteresis_8(seed: np.ndarray, cand: np.ndarray, max_steps: int) -> np.ndarray:
    """8-connected hysteresis growth of `seed` within `cand` up to `max_steps` Chebyshev steps,
    using Rust connected components to discard unseeded components and resolve all `area <= max_steps + 1`
    components in one vectorized LUT pass."""
    cand_u8 = np.ascontiguousarray((cand | seed).astype(np.uint8))
    n_cc, lbls, st, _ = negpy_core.connected_components_with_stats(cand_u8, 8)
    if n_cc <= 1:
        return np.zeros(seed.shape, dtype=bool)
    seeded = np.zeros(n_cc, dtype=bool)
    seeded[lbls[seed]] = True
    seeded[0] = False
    cids = np.flatnonzero(seeded)
    if cids.size == 0:
        return np.zeros(seed.shape, dtype=bool)
    areas = st[cids, 4]
    small_cids = cids[areas <= max_steps + 1]
    large_cids = cids[areas > max_steps + 1]
    if small_cids.size > 0:
        lut = np.zeros(n_cc, dtype=bool)
        lut[small_cids] = True
        out = lut[lbls]
    else:
        out = np.zeros(seed.shape, dtype=bool)
    if large_cids.size > 0:
        k3 = np.ones((3, 3), dtype=np.uint8)
        for cid_i in large_cids:
            cid = int(cid_i)
            x0, y0, bw, bh, _ = [int(v) for v in st[cid]]
            sub_c = np.ascontiguousarray((lbls[y0 : y0 + bh, x0 : x0 + bw] == cid).astype(np.uint8))
            sc = np.ascontiguousarray((seed[y0 : y0 + bh, x0 : x0 + bw] & (sub_c > 0)).astype(np.uint8))
            for _ in range(max_steps):
                sn = np.asarray(negpy_core.morphology_ex(sc, negpy_core.MORPH_DILATE, k3), dtype=np.uint8) & sub_c
                if np.array_equal(sn, sc):
                    break
                sc = sn
            out[y0 : y0 + bh, x0 : x0 + bw] |= sc > 0
    return out


def project_coarse_hair_ridges(
    ph_coarse: np.ndarray,
    fine_h: int,
    fine_w: int,
    seed_bar: float = 0.80,
    grow_bar: float = 0.38,
) -> np.ndarray:
    """Grow coarse (`1344 px`) hair ridges via hysteresis, extract a 1-px ridge spine
    perpendicular to each filament's major axis, and project to `(fine_h, fine_w)`."""
    if not math.isfinite(seed_bar) or seed_bar >= 0.995:
        return np.zeros((fine_h, fine_w), dtype=np.uint8)
    seed = ph_coarse >= np.float32(seed_bar)
    if not seed.any():
        return np.zeros((fine_h, fine_w), dtype=np.uint8)
    cand = ph_coarse >= np.float32(grow_bar)
    cur = _hysteresis_8(seed, cand, 192)
    cur_u8 = _close_directional_gaps(cur.astype(np.uint8), p_hair=ph_coarse, weak_bar=0.22)
    n_cc, lbls, st, _ = negpy_core.connected_components_with_stats(np.ascontiguousarray(cur_u8), 8)
    ch, cw = ph_coarse.shape[:2]
    sx, sy = fine_w / float(cw), fine_h / float(ch)
    out = np.zeros((fine_h, fine_w), dtype=np.uint8)
    if n_cc <= 1:
        return out

    spans = np.hypot(st[1:, 2].astype(np.float64), st[1:, 3].astype(np.float64))
    keep_cc = np.flatnonzero((spans >= 22.0) & ((st[1:, 4] / np.maximum(spans, 1.0e-6)) <= 8.5)) + 1
    for c_i_np in keep_cc:
        c_i = int(c_i_np)
        x0, y0, bw, bh, _ = [int(v) for v in st[c_i]]
        sub_m = lbls[y0 : y0 + bh, x0 : x0 + bw] == c_i
        sub_p = np.where(sub_m, ph_coarse[y0 : y0 + bh, x0 : x0 + bw], np.float32(-1.0))
        if bh >= bw:
            p_pad = np.pad(sub_p, ((0, 0), (1, 1)), mode="constant", constant_values=-1.0)
            ridge = sub_m & (sub_p >= p_pad[:, :-2]) & (sub_p >= p_pad[:, 2:])
        else:
            p_pad = np.pad(sub_p, ((1, 1), (0, 0)), mode="constant", constant_values=-1.0)
            ridge = sub_m & (sub_p >= p_pad[:-2, :]) & (sub_p >= p_pad[2:, :])
        # Split into 1-px 8-connected chains so adjacent parallel scratches do not interleave.
        nr, r_lbls, r_st, _ = negpy_core.connected_components_with_stats(np.ascontiguousarray(ridge.astype(np.uint8)), 8)
        for r_i in range(1, nr):
            if int(r_st[r_i][4]) < 5:
                continue
            ys, xs = np.nonzero(r_lbls == r_i)
            fx = np.clip(np.round((x0 + xs + 0.5) * sx - 0.5).astype(np.int32), 0, fine_w - 1)
            fy = np.clip(np.round((y0 + ys + 0.5) * sy - 0.5).astype(np.int32), 0, fine_h - 1)
            order = np.argsort(fy if bh >= bw else fx)
            fx, fy = fx[order], fy[order]
            out[fy, fx] = 1
            for k in range(len(fx) - 1):
                dx_i = int(fx[k + 1] - fx[k])
                dy_i = int(fy[k + 1] - fy[k])
                if abs(dx_i) <= 6 and abs(dy_i) <= 6 and (abs(dx_i) + abs(dy_i)) > 1:
                    steps = max(abs(dx_i), abs(dy_i))
                    for s_i in range(1, steps):
                        out[int(round(fy[k] + dy_i * (s_i / steps))), int(round(fx[k] + dx_i * (s_i / steps)))] = 1
    return _dilate3x3_bool(out > 0).astype(np.uint8)


def _is_scene_peninsula_blob(
    labels: np.ndarray,
    lbl_id: int,
    m_spot: np.ndarray,
    m_hair: np.ndarray,
    x0: int,
    y0: int,
    bw: int,
    bh: int,
    trans_rgb: np.ndarray,
    k5: np.ndarray,
    k15: np.ndarray,
) -> bool:
    """Return True when a wide `only_spot` component is a non-attenuating chromatic scene
    peninsula connected to an unmasked one-sided stem rather than an isolated dust clump."""
    sh, sw = labels.shape
    th, tw = trans_rgb.shape[:2]
    pad = 9
    py0, py1 = max(0, y0 - pad), min(sh, y0 + bh + pad)
    px0, px1 = max(0, x0 - pad), min(sw, x0 + bw + pad)
    ph_w, pw_w = py1 - py0, px1 - px0
    if ph_w < 8 or pw_w < 8:
        return False

    win_m = labels[py0:py1, px0:px1] == lbl_id
    win_any = (m_spot[py0:py1, px0:px1] > 0) | (m_hair[py0:py1, px0:px1] > 0)
    m_u8 = np.ascontiguousarray(win_m.astype(np.uint8))
    dil_in = np.asarray(negpy_core.morphology_ex(m_u8, negpy_core.MORPH_DILATE, k5)) > 0
    dil_out = np.asarray(negpy_core.morphology_ex(m_u8, negpy_core.MORPH_DILATE, k15)) > 0

    neck_ring = dil_out & (~win_m) & (~win_any)
    outer_col = dil_out & (~dil_in) & (~win_any)
    n_outer = int(outer_col.sum())
    if n_outer < 24:
        return False

    if (th, tw) == (sh, sw):
        t_win = trans_rgb[py0:py1, px0:px1]
    else:
        sy_t = th / float(sh)
        sx_t = tw / float(sw)
        ty0 = max(0, int(math.floor(py0 * sy_t)))
        ty1 = min(th, max(ty0 + 2, int(math.ceil(py1 * sy_t))))
        tx0 = max(0, int(math.floor(px0 * sx_t)))
        tx1 = min(tw, max(tx0 + 2, int(math.ceil(px1 * sx_t))))
        t_crop = np.ascontiguousarray(trans_rgb[ty0:ty1, tx0:tx1], dtype=np.float32)
        t_win = t_crop if t_crop.shape[:2] == (ph_w, pw_w) else np.asarray(negpy_core.resize_linear(t_crop, (pw_w, ph_w)), dtype=np.float32)

    dw = -np.log10(np.clip(t_win, 1.0e-5, 64.0))
    lw = dw[:, :, 0] * np.float32(LUMA_R) + dw[:, :, 1] * np.float32(LUMA_G) + dw[:, :, 2] * np.float32(LUMA_B)
    cw = dw - lw[:, :, None]

    in_l = float(np.median(lw[win_m]))
    in_l_p85 = float(np.percentile(lw[win_m], 85.0))
    in_c = np.median(cw[win_m], axis=0)

    c_dist = np.sqrt(((cw - in_c[None, None, :]) ** 2).mean(axis=2))
    l_dist = np.abs(lw - in_l)
    stem_px = neck_ring & (c_dist < np.float32(0.035)) & (l_dist < np.float32(0.090))
    if not (stem_px & dil_in).any():
        return False

    stem_out = stem_px & outer_col
    n_sout = int(stem_out.sum())
    stem_frac = n_sout / float(n_outer)
    bg_px = outer_col & (~stem_px)
    if n_sout < 10 or not (0.05 <= stem_frac <= 0.36) or int(bg_px.sum()) < 20:
        return False

    my, mx = np.nonzero(win_m)
    cy_w, cx_w = float(my.mean()), float(mx.mean())
    sy, sx = np.nonzero(stem_out)
    angs = np.arctan2(sy - cy_w, sx - cx_w)
    ang_r = float(np.hypot(np.cos(angs).mean(), np.sin(angs).mean()))
    if ang_r < 0.72:
        return False

    stem_l_med = float(np.median(lw[stem_out]))
    stem_l_p85 = float(np.percentile(lw[stem_out], 85.0))
    excess_over_stem = max(in_l - stem_l_med, in_l_p85 - stem_l_p85)
    if abs(excess_over_stem) >= 0.055:
        return False

    bg_l = float(np.median(lw[bg_px]))
    if (in_l - bg_l) > 0.035:
        return False

    bg_c = np.median(cw[bg_px], axis=0)
    c_vs_bg = float(np.sqrt(((in_c - bg_c) ** 2).mean()))
    return c_vs_bg >= 0.045


def _extend_seeded_curved_hairs(
    m_hair: np.ndarray,
    p_hair: np.ndarray,
    p_spot: np.ndarray,
    trans_rgb: np.ndarray,
    thr_hair: float,
) -> np.ndarray:
    """Extend confirmed `m_hair` filaments along narrow optical ridges of matching polarity while
    rejecting step edges and wide soft-walled scene troughs."""
    sh, sw = m_hair.shape
    th, tw = trans_rgb.shape[:2]
    if sh < 16 or sw < 16 or th < 16 or tw < 16:
        return m_hair
    n_cc, lbls, stats, _ = negpy_core.connected_components_with_stats(np.ascontiguousarray(m_hair), 8)
    if n_cc <= 1:
        return m_hair

    f_sc = max(1.0, max(sh, sw) / 1600.0)
    pad = max(24, int(round(38.0 * f_sc)))
    r_in = max(2, int(round(1.6 * f_sc)))
    r_out = max(5, int(round(3.8 * f_sc)))
    d_step = max(2, int(round(1.4 * f_sc)))
    max_grow = max(18, int(round(44.0 * f_sc)))
    weak_ml = min(0.015, max(0.004, thr_hair * 0.04))
    k3 = np.ones((3, 3), dtype=np.uint8)
    out = m_hair.copy()

    for cid in range(1, n_cc):
        x0, y0, bw, bh, area = [int(v) for v in stats[cid]]
        if area < 4:
            continue
        py0, py1 = max(0, y0 - pad), min(sh, y0 + bh + pad)
        px0, px1 = max(0, x0 - pad), min(sw, x0 + bw + pad)
        ph_w, pw_w = py1 - py0, px1 - px0
        if ph_w <= 2 * d_step + 4 or pw_w <= 2 * d_step + 4:
            continue

        if (th, tw) == (sh, sw):
            t_win = np.ascontiguousarray(trans_rgb[py0:py1, px0:px1], dtype=np.float32)
        else:
            sy_t, sx_t = th / float(sh), tw / float(sw)
            ty0 = max(0, int(math.floor(py0 * sy_t)))
            ty1 = min(th, max(ty0 + 2, int(math.ceil(py1 * sy_t))))
            tx0 = max(0, int(math.floor(px0 * sx_t)))
            tx1 = min(tw, max(tx0 + 2, int(math.ceil(px1 * sx_t))))
            t_crop = np.ascontiguousarray(trans_rgb[ty0:ty1, tx0:tx1], dtype=np.float32)
            t_win = (
                t_crop if t_crop.shape[:2] == (ph_w, pw_w) else np.asarray(negpy_core.resize_linear(t_crop, (pw_w, ph_w)), dtype=np.float32)
            )

        dw = -np.log10(np.clip(t_win, 1.0e-5, 64.0))
        lw = (dw[:, :, 0] * np.float32(LUMA_R) + dw[:, :, 1] * np.float32(LUMA_G) + dw[:, :, 2] * np.float32(LUMA_B)).astype(np.float32)
        lw_s = np.float32(0.5) * lw + np.float32(0.5) * _box_mean_2d(lw, r=1)
        bg_in = _box_mean_2d(lw_s, r=r_in)
        bg_out = _box_mean_2d(lw_s, r=r_out)

        sub_seed = lbls[py0:py1, px0:px1] == cid
        seed_vals = (lw_s - bg_in)[sub_seed]
        if seed_vals.size < 4:
            continue
        p75 = float(np.percentile(seed_vals, 75.0))
        p25 = float(np.percentile(seed_vals, 25.0))
        sgn = np.float32(1.0 if abs(p75) >= abs(p25) else -1.0)
        seed_peak = float(np.percentile(sgn * seed_vals, 80.0))
        if seed_peak < 0.007:
            continue

        imp_n = sgn * (lw_s - bg_in)
        imp_w = np.maximum(np.float32(0.0), sgn * (bg_in - bg_out))
        sharp = imp_n - np.float32(0.85) * imp_w

        # Symmetric two-sided transverse prominence across 4 orientations rejects step edges (`|L - R|`).
        d = d_step
        dd = max(2, int(round(d / 1.4142)))
        ip = np.pad(imp_n, ((d, d), (d, d)), mode="edge")
        c = ip[d : d + ph_w, d : d + pw_w]
        prom = np.full((ph_w, pw_w), np.float32(-1.0), dtype=np.float32)
        for dy, dx in ((0, d), (d, 0), (dd, dd), (dd, -dd)):
            fl_a = ip[d - dy : d - dy + ph_w, d - dx : d - dx + pw_w]
            fl_b = ip[d + dy : d + dy + ph_w, d + dx : d + dx + pw_w]
            p_dir = c - np.float32(0.5) * (fl_a + fl_b) - np.float32(0.45) * np.abs(fl_a - fl_b)
            prom = np.maximum(prom, p_dir)

        hp_grain = (lw - _box_mean_2d(lw, r=2))[~sub_seed]
        if hp_grain.size < 32:
            continue
        med_g = float(np.median(hp_grain[::2]))
        mad = max(float(np.median(np.abs(hp_grain[::2] - med_g))) * 1.4826, 0.0022)

        p_sup = np.maximum(p_hair[py0:py1, px0:px1], np.float32(0.75) * p_spot[py0:py1, px0:px1])
        prom_bar = max(1.95 * mad, 0.16 * seed_peak, 0.0055)
        sharp_bar = max(1.45 * mad, 0.12 * seed_peak, 0.004)
        cand = ((prom >= prom_bar) & (sharp >= sharp_bar) & (p_sup >= weak_ml)) | (
            (prom >= max(2.45 * mad, 0.24 * seed_peak, 0.008))
            & (sharp >= max(1.85 * mad, 0.18 * seed_peak, 0.006))
            & (p_sup >= np.float32(0.0005))
        )
        if not cand.any():
            continue

        bridged = (
            np.asarray(
                negpy_core.morphology_ex(np.ascontiguousarray((cand | sub_seed).astype(np.uint8)), negpy_core.MORPH_CLOSE, k3),
                dtype=np.uint8,
            )
            > 0
        )
        grown = _hysteresis_8(sub_seed, bridged & (~sub_seed | cand), max_grow)
        added = grown & (~sub_seed)
        n_add = int(added.sum())
        if n_add < 3:
            continue

        # Enforce thin 1D filament geometry on each added branch so texture patches cannot flood-fill.
        n_ac, a_lbls, a_st, _ = negpy_core.connected_components_with_stats(np.ascontiguousarray(added.astype(np.uint8)), 8)
        keep_add = np.zeros(n_ac, dtype=bool)
        for ai in range(1, n_ac):
            _, _, abw, abh, aar = [int(v) for v in a_st[ai]]
            aspan = math.hypot(abw, abh)
            if aspan >= 2.5 and (aar / max(aspan, 1.0)) <= 2.8 * f_sc:
                keep_add[ai] = True
        valid_add = keep_add[a_lbls]
        if valid_add.any():
            thick_add = _dilate3x3_bool(valid_add) & ((imp_n >= sharp_bar * 0.65) | valid_add)
            out[py0:py1, px0:px1] |= thick_add.astype(np.uint8)

    return out


def threshold_ml_masks(
    p_spot: np.ndarray,
    p_hair: np.ndarray,
    spot_slider: float,
    hair_slider: float,
    p_hair_coarse: Optional[np.ndarray] = None,
    trans_rgb: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Threshold cached probability planes into `(spot_mask, hair_mask)` uint8 masks."""
    thr_spot_base = ml_prob_bar(spot_slider)
    thr_spot = min(0.985, thr_spot_base + 0.04) if math.isfinite(thr_spot_base) else math.inf
    thr_hair_base = ml_prob_bar(hair_slider)
    thr_hair = max(0.10, thr_hair_base - 0.03) if math.isfinite(thr_hair_base) else math.inf

    f_sc = max(1.0, max(p_spot.shape[:2]) / 1600.0)
    # Short curved micro-lint hooks split probability mass across `p_spot` and `p_hair`;
    # combine via gated noisy-OR only where both heads agree (`p_spot >= 0.16` and `p_hair >= 0.08`).
    dual_lint = (p_spot >= np.float32(0.16)) & (p_hair >= np.float32(0.08))
    p_eff_s = (
        np.where(
            dual_lint,
            np.float32(1.0) - (np.float32(1.0) - p_spot) * (np.float32(1.0) - p_hair),
            p_spot,
        )
        if dual_lint.any()
        else p_spot
    )

    if math.isfinite(thr_spot):
        seed_s = p_spot >= thr_spot
    else:
        seed_s = np.zeros(p_spot.shape, dtype=bool)

    arc_mask = np.zeros(p_spot.shape, dtype=bool)
    if dual_lint.any() and math.isfinite(thr_spot_base):
        thr_arc = max(0.14, min(0.985, thr_spot_base))
        seed_arc = dual_lint & (p_eff_s >= thr_arc)
        if seed_arc.any():
            cand_arc = (p_eff_s >= max(0.22, thr_arc * 0.48)) & (p_hair >= np.float32(0.07))
            grown_arc = _hysteresis_8(seed_arc, cand_arc, max(6, int(round(16.0 * f_sc))))
            n_ac, ac_lbls, ac_st, _ = negpy_core.connected_components_with_stats(np.ascontiguousarray(grown_arc.astype(np.uint8)), 8)
            if n_ac > 1:
                keep = np.zeros(n_ac, dtype=bool)
                for ci in range(1, n_ac):
                    bw_c, bh_c, area_c = int(ac_st[ci, 2]), int(ac_st[ci, 3]), int(ac_st[ci, 4])
                    # Require multi-pixel arc support (`>= 10 px`, span `>= 6 px`) unless already above 1-px `thr_spot`
                    if (area_c >= 10 and max(bw_c, bh_c) >= 6) or bool(seed_s[ac_lbls == ci].any()):
                        keep[ci] = True
                arc_mask = keep[ac_lbls]

    if seed_s.any() or arc_mask.any():
        cand_s = p_spot >= max(0.24, thr_spot * 0.58)
        cur_s = seed_s
        for _ in range(3):
            nxt = _dilate3x3_bool(cur_s) & cand_s
            if np.array_equal(nxt, cur_s):
                break
            cur_s = nxt
        m_spot = (cur_s | arc_mask).astype(np.uint8)
    else:
        m_spot = np.zeros(p_spot.shape, dtype=np.uint8)

    if math.isfinite(thr_hair):
        seed_h = p_hair >= thr_hair
    else:
        seed_h = np.zeros(p_hair.shape, dtype=bool)

    if seed_h.any():
        cand_h = p_hair >= max(0.16, thr_hair * 0.38)
        cur_h = _hysteresis_8(seed_h, cand_h, 256)
        m_hair = _close_directional_gaps(cur_h.astype(np.uint8), p_hair=p_hair)
    else:
        m_hair = np.zeros(p_hair.shape, dtype=np.uint8)

    if p_hair_coarse is not None and math.isfinite(thr_hair):
        c_seed = min(0.985, max(0.58, thr_hair + 0.22))
        c_grow = max(0.26, thr_hair * 0.64)
        c_proj = project_coarse_hair_ridges(p_hair_coarse, p_hair.shape[0], p_hair.shape[1], seed_bar=c_seed, grow_bar=c_grow)
        if c_proj.any():
            n_cp, cp_lbls, _, _ = negpy_core.connected_components_with_stats(np.ascontiguousarray(c_proj), 8)
            if n_cp > 1:
                keep_cp = np.zeros(n_cp, dtype=bool)
                fine_bar = max(0.14, thr_hair * 0.34)
                for ci in range(1, n_cp):
                    sub_cp = cp_lbls == ci
                    if bool(m_hair[sub_cp].any()) or float(np.percentile(p_hair[sub_cp], 90.0)) >= fine_bar:
                        keep_cp[ci] = True
                m_hair = m_hair | keep_cp[cp_lbls].astype(np.uint8)

    # Route wide spot clumps (> 7 px span) to PatchMatch while vetoing chromatic scene peninsulas.
    only_spot = ((m_spot > 0) & (m_hair == 0)).astype(np.uint8)
    if only_spot.any():
        k5: Optional[np.ndarray] = None
        k15: Optional[np.ndarray] = None
        f_sc = max(1.0, max(only_spot.shape[:2]) / 1600.0)
        max_blob_span = int(round(44.0 * f_sc))
        max_blob_area = int(round(420.0 * f_sc * f_sc))
        n_cc, labels, stats, _ = negpy_core.connected_components_with_stats(np.ascontiguousarray(only_spot), 8)
        if n_cc > 1:
            wide_ids = np.flatnonzero(np.maximum(stats[1:, 2], stats[1:, 3]) > 7) + 1
            for lbl_np in wide_ids:
                lbl = int(lbl_np)
                x0, y0, bw, bh, area = [int(v) for v in stats[lbl]]
                sub = (labels[y0 : y0 + bh, x0 : x0 + bw] == lbl).astype(np.uint8)
                # Sprawling low-fill networks above the scale cap are scene silhouettes, not compact dust flakes.
                if max(bw, bh) > max_blob_span or (area > max_blob_area and (area / float(max(bw * bh, 1))) < 0.38):
                    only_spot[y0 : y0 + bh, x0 : x0 + bw] &= 1 - sub
                    continue
                if not math.isfinite(thr_hair):
                    continue
                sub_seed = ((sub > 0) & seed_s[y0 : y0 + bh, x0 : x0 + bw]).astype(np.uint8)
                dt_seed = negpy_core.distance_transform(np.ascontiguousarray(np.pad(sub_seed, 1)), 2, 3)[1:-1, 1:-1]
                is_curved_arc = (area / float(max(bw * bh, 1))) < 0.52 and float(p_hair[y0 : y0 + bh, x0 : x0 + bw][sub > 0].max()) >= 0.08
                if float(dt_seed.max()) > 4.8 * f_sc or is_curved_arc:
                    veto = False
                    if trans_rgb is not None:
                        if k5 is None or k15 is None:
                            k5 = negpy_core.ellipse_kernel((5, 5))
                            k15 = negpy_core.ellipse_kernel((15, 15))
                        veto = _is_scene_peninsula_blob(labels, lbl, m_spot, m_hair, x0, y0, bw, bh, trans_rgb, k5, k15)
                    if veto:
                        only_spot[y0 : y0 + bh, x0 : x0 + bw] &= 1 - sub
                    else:
                        m_hair[y0 : y0 + bh, x0 : x0 + bw] |= sub
                        only_spot[y0 : y0 + bh, x0 : x0 + bw] &= 1 - sub

    if m_hair.any() and trans_rgb is not None and math.isfinite(thr_hair):
        m_hair = _extend_seeded_curved_hairs(m_hair, p_hair, p_spot, trans_rgb, thr_hair)
        only_spot = ((only_spot > 0) & (m_hair == 0)).astype(np.uint8)

    return only_spot, m_hair


def _box_sum_rows(mat: np.ndarray, win: int) -> np.ndarray:
    r = win // 2
    p = np.pad(mat, ((r + 1, r), (0, 0)), mode="edge")
    p[0, :] = 0.0
    cs = np.cumsum(p, axis=0, dtype=np.float64)
    return ((cs[win:, :] - cs[:-win, :]) * (1.0 / float(win))).astype(np.float32)


def _box_mean_2d(plane: np.ndarray, r: int) -> np.ndarray:
    k = 2 * r + 1
    return np.asarray(
        negpy_core.box_filter(np.ascontiguousarray(plane, dtype=np.float32), (k, k), True, negpy_core.BORDER_REPLICATE),
        dtype=np.float32,
    )


_box_mean_2d_local = _box_mean_2d


def _close_1d_vertical(mask_bool: np.ndarray, gap: int) -> np.ndarray:
    if gap <= 1 or not mask_bool.any():
        return mask_bool
    is_1d = mask_bool.ndim == 1
    m = mask_bool[:, None] if is_1d else mask_bool
    r = gap // 2
    k = 2 * r + 1
    p1 = np.pad(m.astype(np.int32), ((r + 1, r), (0, 0)), mode="constant")
    cs1 = np.cumsum(p1, axis=0)
    dil = (cs1[k:, :] - cs1[:-k, :]) > 0
    p2 = np.pad(dil.astype(np.int32), ((r + 1, r), (0, 0)), mode="edge")
    p2[0, :] = 0
    cs2 = np.cumsum(p2, axis=0)
    ero = (cs2[k:, :] - cs2[:-k, :]) == k
    return ero[:, 0] if is_1d else ero


def trace_ml_anchored_radon_scratches(
    trans_rgb: np.ndarray,
    m_hair_init: Optional[np.ndarray],
    p_hair_fine: np.ndarray,
    p_hair_coarse: Optional[np.ndarray],
    hair_slider: float,
    max_tilt_deg: float = 8.8,
    p_spot_fine: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Bridge faint near-axial transport scratches anchored by ML hair segments via cross-track
    Radon integration along the frame's consensus tilt, stopping at perpendicular scene edges."""
    fh, fw = p_hair_fine.shape[:2]
    if float(hair_slider) >= 1.0:
        return np.zeros((fh, fw), dtype=np.uint8)
    thr_h = ml_prob_bar(hair_slider)
    if not math.isfinite(thr_h):
        return np.zeros((fh, fw), dtype=np.uint8)
    sens = float(np.clip(thr_h / 0.50, 0.65, 1.85))

    th, tw = trans_rgb.shape[:2]
    if max(th, tw) < 240 or min(th, tw) < 64:
        return np.zeros((fh, fw), dtype=np.uint8)
    tgt = ML_COARSE_HAIR_EDGE
    if max(th, tw) > tgt:
        ratio = max(th, tw) / float(tgt)
        cw, ch = max(64, int(round(tw / ratio))), max(64, int(round(th / ratio)))
        t_small = negpy_core.resize_linear(np.ascontiguousarray(trans_rgb, dtype=np.float32), (cw, ch))
    else:
        ch, cw = th, tw
        t_small = np.ascontiguousarray(trans_rgb, dtype=np.float32)

    ph_s = (
        np.asarray(negpy_core.resize_linear(np.ascontiguousarray(p_hair_fine, dtype=np.float32), (cw, ch)), dtype=np.float32)
        if p_hair_fine.shape[:2] != (ch, cw)
        else p_hair_fine.astype(np.float32, copy=False)
    )
    if p_hair_coarse is not None:
        ph_c_s = (
            np.asarray(negpy_core.resize_linear(np.ascontiguousarray(p_hair_coarse, dtype=np.float32), (cw, ch)), dtype=np.float32)
            if p_hair_coarse.shape[:2] != (ch, cw)
            else p_hair_coarse.astype(np.float32, copy=False)
        )
        ph_map = np.maximum(ph_s, ph_c_s)
    else:
        ph_map = ph_s

    # Suppress compact spot peaks so round dust blobs do not act as linear scratch anchors.
    ps_s: Optional[np.ndarray] = None
    if p_spot_fine is not None:
        ps_s = (
            np.asarray(negpy_core.resize_linear(np.ascontiguousarray(p_spot_fine, dtype=np.float32), (cw, ch)), dtype=np.float32)
            if p_spot_fine.shape[:2] != (ch, cw)
            else p_spot_fine.astype(np.float32, copy=False)
        )
        ph_map = np.where(ps_s >= 0.80 * ph_map, np.float32(0.0), ph_map)

    mh_c = np.zeros((ch, cw), dtype=np.uint8)
    if m_hair_init is not None and m_hair_init.any():
        if m_hair_init.shape[:2] != (ch, cw):
            up_mh = negpy_core.resize_linear(np.ascontiguousarray(m_hair_init.astype(np.float32)), (cw, ch))
            mh_c = (np.asarray(up_mh) >= 0.25).astype(np.uint8)
        else:
            mh_c = (m_hair_init > 0).astype(np.uint8)
        if ps_s is not None:
            mh_c = np.where(ps_s >= np.maximum(0.25, 0.85 * ph_map), np.uint8(0), mh_c)

    dens = -np.log10(np.clip(t_small, 1.0e-5, 64.0))
    dy = dens[:, :, 0] * np.float32(LUMA_R) + dens[:, :, 1] * np.float32(LUMA_G) + dens[:, :, 2] * np.float32(LUMA_B)
    p05, p95 = np.percentile(dy[::4, ::4], [5.0, 95.0])
    dy_n = (dy - np.float32(p05)) * np.float32(1.0 / max(float(p95 - p05), 0.30))

    def _trace_vertical_axis(
        dy_plane: np.ndarray,
        ph_plane: np.ndarray,
        mh_plane: np.ndarray,
        out_h: int,
        out_w: int,
    ) -> np.ndarray:
        H, W = dy_plane.shape
        if H < 240 or W < 64:
            return np.zeros((out_h, out_w), dtype=np.uint8)

        yc_mid = (H - 1) * 0.5
        ml_seg_angles: List[Tuple[float, float, int]] = []
        if mh_plane.any():
            n_cc, lbls, st, _ = negpy_core.connected_components_with_stats(np.ascontiguousarray(mh_plane), 8)
            for c_i in range(1, n_cc):
                x0, y0, bw, bh, area = [int(v) for v in st[c_i]]
                if bh < 14 or bh < 2.2 * max(bw, 1) or (area / float(bh)) > 5.2:
                    continue
                ys, xs = np.nonzero(lbls[y0 : y0 + bh, x0 : x0 + bw] == c_i)
                yf = (ys + y0).astype(np.float64)
                xf = (xs + x0).astype(np.float64)
                ym, xm = float(yf.mean()), float(xf.mean())
                dv = yf - ym
                vy = float((dv * dv).sum())
                if vy < 30.0:
                    continue
                sl = float((dv * (xf - xm)).sum() / vy)
                ad = math.degrees(math.atan(sl))
                if abs(ad) <= max_tilt_deg:
                    rms = math.sqrt(float(((xf - (xm + sl * dv)) ** 2).mean()))
                    if rms <= 1.30:
                        ml_seg_angles.append((xm + sl * (yc_mid - ym), ad, bh))

        consensus_ang: Optional[float] = None
        if len(ml_seg_angles) >= 2 and sum(b for _, _, b in ml_seg_angles) >= 85:
            rep: List[float] = []
            for _, ad, bh in ml_seg_angles:
                rep.extend([ad] * max(1, bh // 10))
            med_a = float(np.median(rep))
            inliers = [(xm, ad, bh) for xm, ad, bh in ml_seg_angles if abs(ad - med_a) <= 1.25]
            # Require at least two parallel tracks or one long aligned span so isolated scuffs skip Radon tracing.
            distinct_tracks = len({int(round(xm / 5.0)) for xm, _, _ in inliers}) >= 2
            if sum(b for _, _, b in inliers) >= 85 and (distinct_tracks or sum(b for _, _, b in inliers) >= 130):
                consensus_ang = med_a

        if consensus_ang is None:
            return np.zeros((out_h, out_w), dtype=np.uint8)

        H8 = H // 8
        min_ph_bins = max(4, int(round(H8 * 0.10)))
        ph8 = ph_plane[: H8 * 8].reshape(H8, 8, W).max(axis=1)
        base_ph_thr = 0.08 * sens
        if int((ph8 >= base_ph_thr).any(axis=1).sum()) < min_ph_bins:
            return np.zeros((out_h, out_w), dtype=np.uint8)

        p = np.pad(dy_plane, ((0, 0), (4, 4)), mode="edge")
        c_mid = 0.5 * p[:, 4:-4] + 0.25 * (p[:, 3:-5] + p[:, 5:-3])
        bg_l = 0.5 * (p[:, 0:-8] + p[:, 1:-7])
        bg_r = 0.5 * (p[:, 7:-1] + p[:, 8:])
        lap = (c_mid - 0.5 * (bg_l + bg_r)).astype(np.float32)
        dip = np.abs(bg_l - bg_r).astype(np.float32)

        # Smoothed perpendicular gradient barrier stops continuation at sharp object borders without triggering on grain.
        dy_sm = _box_mean_2d_local(dy_plane, r=2)
        py3 = np.pad(dy_sm, ((3, 3), (0, 0)), mode="edge")
        perp_edge = np.abs(py3[6:, :] - py3[:-6, :]) > 0.18

        p_lap = np.pad(lap, ((0, 0), (8, 7)), mode="edge")
        p_lap[:, 0] = 0.0
        cs_x = np.cumsum(p_lap, axis=1, dtype=np.float64)
        lap_hp = lap - ((cs_x[:, 15:] - cs_x[:, :-15]) * (1.0 / 15.0)).astype(np.float32)

        # Floor local MAD so grainless or clipped highlights do not amplify quantization seams.
        mad_raw = _box_mean_2d_local(np.minimum(np.abs(lap_hp), 0.05), r=12) * np.float32(1.4826)
        mad_floor = max(0.0045, float(np.percentile(mad_raw[::4, ::4], 25.0)) * 0.40)
        mad = np.maximum(mad_raw, np.float32(mad_floor))
        z_raw = lap_hp / mad
        is_step = (dip / mad) > (1.85 * np.abs(z_raw) + 0.95)
        z_clamped = np.where(is_step, 0.0, np.clip(z_raw, -1.15, 1.15)).astype(np.float32)

        zp = np.pad(z_clamped, ((0, 0), (1, 1)), mode="edge")
        z_beam = (0.5 * zp[:, 1:-1] + 0.25 * (zp[:, :-2] + zp[:, 2:])).astype(np.float32)

        z8 = z_beam[: H8 * 8].reshape(H8, 8, W).mean(axis=1)
        dy8 = dy_plane[: H8 * 8].reshape(H8, 8, W).mean(axis=1)
        stp8 = is_step[: H8 * 8].reshape(H8, 8, W).mean(axis=1)
        cons_sgn = 1.0 if (not mh_plane.any() or float(z_beam[mh_plane > 0].mean()) >= -0.02) else -1.0

        ys8 = (np.arange(H8, dtype=np.float32)[:, None] + 0.5) * 8.0 - yc_mid
        xs_row = np.arange(W, dtype=np.float32)[None, :]
        rows8 = np.arange(H8)[:, None]
        bg_offs = (-28, -24, -20, -16, -12, -9, -6, 6, 9, 12, 16, 20, 24, 28)

        # Restrict the angle sweep to a narrow window around `consensus_ang`.
        coarse_angs = np.arange(
            max(-max_tilt_deg, consensus_ang - 0.9),
            min(max_tilt_deg, consensus_ang + 0.9) + 1e-6,
            0.20,
            dtype=np.float32,
        )

        best_zpk = np.zeros(W, dtype=np.float32)
        best_ang = np.zeros(W, dtype=np.float32)

        for ang in coarse_angs:
            sl = math.tan(math.radians(float(ang)))
            xi = np.rint(xs_row + ys8 * sl).astype(np.int32)
            valid = (xi >= 4) & (xi < W - 4)
            vcnt = valid.sum(axis=0).astype(np.float32)
            xc = np.clip(xi, 0, W - 1)

            in_cons = (consensus_ang is not None) and (abs(float(ang) - consensus_ang) <= 1.1)
            min_zpk = (4.8 if in_cons else 5.8) * sens
            min_ph_thr = (0.08 if in_cons else 0.14) * sens

            s_ray = np.where(valid, z8[rows8, xc], 0.0).sum(axis=0) / np.maximum(vcnt, 20.0)
            dy_ray = np.where(valid, dy8[rows8, xc], 0.5).sum(axis=0) / np.maximum(vcnt, 20.0)
            step_f = np.where(valid, stp8[rows8, xc], 1.0).sum(axis=0) / np.maximum(vcnt, 20.0)
            ph_hits = ((ph8[rows8, xc] >= min_ph_thr) & valid).sum(axis=0)

            sp30 = np.pad(s_ray, (30, 30), mode="edge")
            bg_stk = np.stack([sp30[30 + d : 30 + d + W] for d in bg_offs], axis=0)
            bg_part = np.partition(bg_stk, (1, 3, 6, 7, 10, 12), axis=0)
            bg_trim = bg_part[3:11]
            bg_med = 0.5 * (bg_part[6] + bg_part[7])
            abs_d = np.partition(np.abs(bg_trim - bg_med[None, :]), (3, 4), axis=0)
            bg_mad = np.maximum(0.5 * (abs_d[3] + abs_d[4]) * 1.4826, 0.010)

            s_centered = s_ray - bg_med
            dev = np.abs(s_centered)
            z_pk = dev / bg_mad
            dp2 = np.pad(dev, (2, 2), mode="constant")
            is_pk = (dev >= dp2[:-4]) & (dev >= dp2[1:-3]) & (dev >= dp2[3:-1]) & (dev >= dp2[4:])

            sc3 = np.pad(s_centered, (3, 3), mode="edge")
            dy4 = np.pad(dy_ray, (4, 4), mode="edge")
            dy_nb_max = np.maximum(dy_ray, np.maximum(dy4[:-8], dy4[8:]))
            dy_nb_min = np.minimum(dy_ray, np.minimum(dy4[:-8], dy4[8:]))
            sgn_r = np.where(s_centered >= 0.0, 1.0, -1.0)
            flank_min = np.minimum(sgn_r * sc3[:-6], sgn_r * sc3[6:])
            flank_avg = 0.5 * (sgn_r * sc3[:-6] + sgn_r * sc3[6:])
            is_thin_ridge = (flank_min <= 0.28 * dev) & (flank_avg <= 0.46 * dev) & (dy_nb_min > 0.035) & (dy_nb_max < 0.94)

            opp_max = np.where(sgn_r > 0, bg_med - bg_part[1], bg_part[12] - bg_med)
            not_grating = opp_max < (0.62 * dev + 0.015)

            # Reject opposite-polarity Mexican-hat side-lobes flanking a scratch.
            sc5 = np.pad(s_centered, (5, 5), mode="edge")
            max_opp_5 = np.zeros_like(s_centered)
            for d_sl in (-5, -4, -3, -2, 2, 3, 4, 5):
                max_opp_5 = np.maximum(max_opp_5, -sgn_r * sc5[5 + d_sl : 5 + d_sl + W])
            sl_ratio = np.where(sgn_r * cons_sgn < 0.0, 0.55, 1.35)
            not_sidelobe = max_opp_5 <= sl_ratio * dev

            ok = (
                (vcnt >= H8 * 0.55)
                & is_pk
                & is_thin_ridge
                & not_grating
                & not_sidelobe
                & (step_f <= 0.14)
                & (z_pk >= min_zpk)
                & (ph_hits >= min_ph_bins)
            )
            sc = np.where(ok, z_pk * (1.12 if in_cons else 1.0), 0.0)
            upd = sc > best_zpk
            best_zpk = np.where(upd, sc, best_zpk)
            best_ang = np.where(upd, ang, best_ang)

        mask_fine = np.zeros((out_h, out_w), dtype=np.uint8)
        kept_rays: List[Tuple[float, float]] = []
        ys_full = np.arange(H, dtype=np.float32) - yc_mid
        rows_full = np.arange(H)
        win = min(191, (H // 4) | 1)
        pad_w = win // 2

        # Exclude pixels already covered by `m_hair` so Radon bridges gaps without widening detected scratches.
        mhp2 = np.pad(mh_plane > 0, ((0, 0), (2, 2)), mode="constant", constant_values=False)
        mh_near2 = mhp2[:, :-4] | mhp2[:, 1:-3] | mhp2[:, 2:-2] | mhp2[:, 3:-1] | mhp2[:, 4:]
        _, mh_cc_lbls, _, _ = (
            negpy_core.connected_components_with_stats(np.ascontiguousarray(mh_plane), 8)
            if mh_plane.any()
            else (1, np.zeros((H, W), dtype=np.int32), None, None)
        )
        lbl_pad2 = np.pad(mh_cc_lbls, ((0, 0), (2, 2)), mode="constant", constant_values=0)
        sx_f = out_w / float(W)
        sy_f = out_h / float(H)
        fy_all = np.arange(out_h, dtype=np.float32)
        cy_of_fy = np.clip(((fy_all + np.float32(0.5)) / np.float32(sy_f)).astype(np.int32), 0, H - 1)
        cy_f_coord = (fy_all + np.float32(0.5)) / np.float32(sy_f) - np.float32(0.5) - np.float32(yc_mid)

        def _is_mexican_hat_sidelobe(xic_arr: np.ndarray, valid_b: np.ndarray, sgn_val: float) -> bool:
            ry = rows_full[valid_b]
            rx = xic_arr[valid_b]
            vc = float((sgn_val * z_beam[ry, rx]).mean())
            if vc <= 0.0:
                return True
            lim = (0.55 if (sgn_val * cons_sgn < 0.0) else 1.35) * vc
            for d_sl in (-5, -4, -3, -2, 2, 3, 4, 5):
                x_nb = np.clip(rx + d_sl, 1, W - 2)
                if float((-sgn_val * z_beam[ry, x_nb]).mean()) > lim:
                    return True
            return False

        def _stamp_gap_only_fine_ray(xm_c: float, ang_d: float, active_c: np.ndarray, xic_c: np.ndarray) -> bool:
            raw_gap = active_c & (~mh_near2[rows_full, xic_c])
            if int(raw_gap.sum()) < 6:
                return False
            # Skip internal runs whose endpoints belong to the same connected `m_hair` component.
            gap_c = raw_gap.copy()
            yi_g = 0
            while yi_g < H:
                if not gap_c[yi_g]:
                    yi_g += 1
                    continue
                ye_g = yi_g
                while ye_g < H and gap_c[ye_g]:
                    ye_g += 1
                if yi_g > 0 and ye_g < H:
                    xc_t = int(xic_c[yi_g - 1])
                    xc_b = int(xic_c[ye_g])
                    top_ids = set(int(v) for v in lbl_pad2[yi_g - 1, xc_t : xc_t + 5] if v > 0)
                    bot_ids = set(int(v) for v in lbl_pad2[ye_g, xc_b : xc_b + 5] if v > 0)
                    if top_ids and (top_ids & bot_ids):
                        gap_c[yi_g:ye_g] = False
                yi_g = ye_g
            if int(gap_c.sum()) < 6:
                return False
            # Overlap adjacent anchor tips by one coarse row so bridged segments connect.
            gp = np.pad(gap_c, (1, 1), mode="constant", constant_values=False)
            gap_ext = (gp[:-2] | gp[1:-1] | gp[2:]) & active_c
            on_f = gap_ext[cy_of_fy]
            if not on_f.any():
                return False
            sl_f = math.tan(math.radians(ang_d))
            cx_f = np.float32(xm_c) + cy_f_coord[on_f] * np.float32(sl_f)
            fx = np.rint((cx_f + np.float32(0.5)) * np.float32(sx_f) - np.float32(0.5)).astype(np.int32)
            valid_f = (fx >= 1) & (fx < out_w - 1)
            if not valid_f.any():
                return False
            fy_v = np.where(on_f)[0][valid_f]
            fx_v = fx[valid_f]
            # Stamp 3 fine pixels at `m_hair` scale to match `project_coarse_hair_ridges`.
            mask_fine[fy_v, fx_v - 1] = 1
            mask_fine[fy_v, fx_v] = 1
            mask_fine[fy_v, fx_v + 1] = 1
            return True

        def _sliding_mean_1d(arr1d: np.ndarray) -> np.ndarray:
            ap = np.pad(arr1d, (pad_w + 1, pad_w), mode="edge")
            ap[0] = 0.0
            cs = np.cumsum(ap, dtype=np.float64)
            return ((cs[win:] - cs[:-win]) / float(win)).astype(np.float32)

        cands = np.where(best_zpk > 0.0)[0]
        if cands.size > 0:
            order = cands[np.argsort(-best_zpk[cands])]
            for x0_int in order:
                if any(abs(float(x0_int) - kx) <= 3.2 for kx, _ in kept_rays):
                    continue
                a0 = float(best_ang[x0_int])
                fine_angs = (
                    np.arange(consensus_ang - 0.8, consensus_ang + 0.8 + 1e-6, 0.08, dtype=np.float32)
                    if (consensus_ang is not None and abs(a0 - consensus_ang) <= 1.5)
                    else np.arange(a0 - 0.6, a0 + 0.6 + 1e-6, 0.08, dtype=np.float32)
                )
                best_fval = -1.0
                best_fcfg = (float(x0_int), a0, 1.0)
                for fa in fine_angs:
                    bxf = ys_full * math.tan(math.radians(float(fa)))
                    for dx in (-1.0, -0.5, 0.0, 0.5, 1.0):
                        xi = np.rint(float(x0_int) + dx + bxf).astype(np.int32)
                        in_b = (xi >= 3) & (xi < W - 3)
                        if int(in_b.sum()) < int(H * 0.55):
                            continue
                        v = float(z_beam[rows_full[in_b], xi[in_b]].mean())
                        if abs(v) > best_fval:
                            best_fval = abs(v)
                            best_fcfg = (float(x0_int) + dx, float(fa), 1.0 if v >= 0.0 else -1.0)

                xm_opt, ang_opt, sgn = best_fcfg
                if any(abs(xm_opt - kx) <= 3.2 for kx, _ in kept_rays):
                    continue
                xi = np.rint(xm_opt + ys_full * math.tan(math.radians(ang_opt))).astype(np.int32)
                in_b = (xi >= 3) & (xi < W - 3)
                valid_rows = np.where(in_b)[0]
                if valid_rows.size < int(H * 0.55):
                    continue
                xic = np.clip(xi, 3, W - 4)
                if _is_mexican_hat_sidelobe(xic, in_b, sgn):
                    continue

                bg_vecs = []
                for d_off in bg_offs:
                    xo = np.clip(xic + d_off, 1, W - 2)
                    if float((ph_plane[valid_rows, xo[valid_rows]] >= 0.12).mean()) <= 0.10:
                        bg_vecs.append(sgn * z_beam[rows_full, xo] * in_b)
                if len(bg_vecs) < 6:
                    continue
                bg_mat = np.stack(bg_vecs, axis=0)
                ray_vec = sgn * z_beam[rows_full, xic] * in_b

                q_splits = np.array_split(valid_rows, 4)
                pos_quarters = 0
                q_zs = []
                for qr in q_splits:
                    rc_m = float(ray_vec[qr].mean())
                    b_ms = np.sort(bg_mat[:, qr].mean(axis=1))
                    b_tr = b_ms[1:-1] if len(b_ms) >= 5 else b_ms
                    bm = float(np.median(b_tr))
                    bs = max(float(np.median(np.abs(b_tr - bm))) * 1.4826, 0.018)
                    qz = (rc_m - bm) / bs
                    q_zs.append(qz)
                    if qz >= 1.65:
                        pos_quarters += 1

                has_aligned_ml = any(abs(mx - xm_opt) <= 2.5 and abs(ma - ang_opt) <= 1.6 and mb >= 18 for mx, ma, mb in ml_seg_angles)
                in_cons = (consensus_ang is not None) and (abs(ang_opt - consensus_ang) <= 1.1)

                if pos_quarters < 3 and not (pos_quarters >= 2 and has_aligned_ml and max(q_zs) >= 3.5):
                    continue
                if not has_aligned_ml and not in_cons:
                    ph_r = ph_plane[valid_rows, xic[valid_rows]]
                    if float(np.mean(q_zs)) < 3.4 * sens or float(np.percentile(ph_r, 90.0)) < 0.16 * sens:
                        continue

                m_c = _sliding_mean_1d(ray_vec)
                bg_sl = np.stack([_sliding_mean_1d(bv) for bv in bg_vecs], axis=0)
                sl_med = np.median(bg_sl, axis=0)
                sl_mad = np.maximum(np.median(np.abs(bg_sl - sl_med[None, :]), axis=0) * 1.4826, 0.020)
                loc_z = (m_c - sl_med) / sl_mad

                ray_perp = perp_edge[rows_full, xic] & (mh_plane[rows_full, xic] == 0) & (ph_plane[rows_full, xic] < 0.28 * sens)
                active = (
                    in_b
                    & (~ray_perp)
                    & ((loc_z >= 1.75 * sens) | (ph_plane[rows_full, xic] >= 0.20 * sens) | (mh_plane[rows_full, xic] > 0))
                )
                if int(active.sum()) < int(H * 0.30):
                    continue
                # Bridge gaps up to 240 px only when no perpendicular scene edge crosses the gap.
                closed = _close_1d_vertical(active, 240) & in_b
                if ray_perp.any():
                    ys_on_a = np.where(active)[0]
                    act_safe = active.copy()
                    for gi in np.where(np.diff(ys_on_a) > 1)[0]:
                        g0, g1 = int(ys_on_a[gi]) + 1, int(ys_on_a[gi + 1])
                        if (g1 - g0) <= 240 and not ray_perp[g0:g1].any():
                            act_safe[g0:g1] = True
                    active = act_safe
                else:
                    active = closed
                kept_rays.append((xm_opt, ang_opt))
                _stamp_gap_only_fine_ray(xm_opt, ang_opt, active, xic)

        stage_a_consensus: Optional[float] = None
        if len(kept_rays) >= 2:
            angs_a = np.array([a for _, a in kept_rays], dtype=np.float32)
            med_a = float(np.median(angs_a))
            if int((np.abs(angs_a - med_a) <= 1.0).sum()) >= 2:
                stage_a_consensus = med_a

        if stage_a_consensus is not None and mh_plane.any():
            mh_vert = np.zeros((H, W), dtype=bool)
            n_cc2, lbls2, st2, _ = negpy_core.connected_components_with_stats(np.ascontiguousarray(mh_plane), 8)
            for c_i in range(1, n_cc2):
                x0, y0, bw, bh, _area = [int(v) for v in st2[c_i]]
                if bh >= 8 and bh >= 1.8 * max(bw, 1):
                    mh_vert[y0 : y0 + bh, x0 : x0 + bw] |= lbls2[y0 : y0 + bh, x0 : x0 + bw] == c_i

            if mh_vert.any():
                w_hlf = min(111, (H // 6) | 1)
                sh_offs = (-24, -20, -16, -12, -9, -6, 6, 9, 12, 16, 20, 24)
                mh_al_p = np.pad(mh_vert, ((0, 0), (1, 1)), mode="constant", constant_values=False)
                mh_al3 = mh_al_p[:, :-2] | mh_al_p[:, 1:-1] | mh_al_p[:, 2:]

                sl_c0 = math.tan(math.radians(stage_a_consensus))
                u_grid = np.arange(W, dtype=np.float32)[None, :]
                xc0 = np.clip(np.rint(u_grid + ys_full[:, None] * sl_c0).astype(np.int32), 0, W - 1)
                v0 = (u_grid + ys_full[:, None] * sl_c0 >= 3) & (u_grid + ys_full[:, None] * sl_c0 < W - 3)
                pileup = (mh_al3[rows_full[:, None], xc0] & v0).sum(axis=0)
                cand_us = np.where(pileup >= 12)[0]
                seed_xms = [float(u) for u in cand_us[np.argsort(-pileup[cand_us])]]

                for xm_s in seed_xms:
                    if any(abs(xm_s - kx) <= 3.0 for kx, _ in kept_rays):
                        continue
                    best_ray = None
                    best_score_b = 0.0
                    for da in (-0.50, -0.25, 0.0, 0.25, 0.50):
                        ang_b = stage_a_consensus + da
                        bxf = ys_full * math.tan(math.radians(ang_b))
                        for du in (-1.0, 0.0, 1.0):
                            xi = np.rint(xm_s + du + bxf).astype(np.int32)
                            in_b = (xi >= 3) & (xi < W - 3)
                            if int(in_b.sum()) < int(H * 0.45):
                                continue
                            xic = np.clip(xi, 3, W - 4)
                            anc_p = mh_al3[rows_full, xic] & in_b
                            n_anc = int(anc_p.sum())
                            if n_anc < 11:
                                continue
                            zv = float(z_beam[anc_p, xic[anc_p]].mean())
                            sc_b = abs(zv) * math.sqrt(n_anc)
                            if abs(zv) >= 0.14 and sc_b > best_score_b:
                                best_score_b = sc_b
                                best_ray = (xm_s + du, ang_b, 1.0 if zv >= 0.0 else -1.0, xic, in_b, anc_p)

                    if best_ray is None:
                        continue
                    xm_b, ang_b, dom_sgn, xic, in_b, anc_primary = best_ray
                    if any(abs(xm_b - kx) <= 3.0 for kx, _ in kept_rays):
                        continue
                    if _is_mexican_hat_sidelobe(xic, in_b, dom_sgn) or _is_mexican_hat_sidelobe(xic, anc_primary, dom_sgn):
                        continue

                    cols_all = [dom_sgn * z_beam[rows_full, xic] * in_b]
                    for d_off in sh_offs:
                        xo = np.clip(xic + d_off, 1, W - 2)
                        cols_all.append(dom_sgn * z_beam[rows_full, xo] * in_b)
                    mat_13 = np.stack(cols_all, axis=1)
                    m91_13 = _box_sum_rows(mat_13, w_hlf)
                    m_c91 = m91_13[:, 0]
                    bg_s = np.sort(m91_13[:, 1:], axis=1)
                    bg_tr = bg_s[:, 3:-3]
                    med_91 = 0.5 * (bg_tr[:, 2] + bg_tr[:, 3])
                    mad_91 = np.maximum(np.median(np.abs(bg_tr - med_91[:, None]), axis=1) * 1.4826, 0.022)
                    z_col = (m_c91 - med_91) / mad_91

                    s91_c = _box_sum_rows((is_step[rows_full, xic] * in_b).astype(np.float32)[:, None], w_hlf)[:, 0]
                    ph_u3 = np.maximum(ph_plane[rows_full, xic], np.maximum(ph_plane[rows_full, xic - 1], ph_plane[rows_full, xic + 1]))
                    anc_y = (anc_primary | (ph_u3 >= 0.15 * sens)) & in_b

                    ray_perp_b = perp_edge[rows_full, xic] & (~anc_y)
                    walk_ok = in_b & (~ray_perp_b) & (s91_c <= 0.16) & ((z_col >= 2.10 * sens) | anc_y)
                    w_cl = _close_1d_vertical(walk_ok, 32) & (~ray_perp_b)
                    conn_y = np.zeros(H, dtype=bool)
                    yi = 0
                    while yi < H:
                        if not w_cl[yi]:
                            yi += 1
                            continue
                        ye = yi
                        while ye < H and w_cl[ye]:
                            ye += 1
                        if anc_y[yi:ye].any():
                            conn_y[yi:ye] = True
                        yi = ye

                    act_y = conn_y.copy()
                    ys_on = np.where(conn_y)[0]
                    if ys_on.size >= 2:
                        gaps = np.where(np.diff(ys_on) > 1)[0]
                        for gi in gaps:
                            g0, g1 = int(ys_on[gi]) + 1, int(ys_on[gi + 1])
                            if (
                                (g1 - g0) <= 240
                                and not ray_perp_b[g0:g1].any()
                                and float(z_col[g0:g1].mean()) >= 0.75
                                and float(s91_c[g0:g1].mean()) <= 0.18
                            ):
                                act_y[g0:g1] = True

                    if int((act_y & (~anc_primary)).sum()) < 8:
                        continue
                    kept_rays.append((xm_b, ang_b))
                    _stamp_gap_only_fine_ray(xm_b, ang_b, act_y, xic)

        return mask_fine

    # Film advances along one physical transport axis (vertical XOR horizontal, never both at once):
    # pick the axis with stronger straight-segment ML support so perpendicular scuffs never cross-fire.
    def _axis_support(mh_plane: np.ndarray) -> int:
        if not mh_plane.any():
            return 0
        n_cc0, _l0, st0, _ = negpy_core.connected_components_with_stats(np.ascontiguousarray(mh_plane), 8)
        tot = 0
        for ci in range(1, n_cc0):
            _x, _y, bw0, bh0, ar0 = [int(v) for v in st0[ci]]
            if bh0 >= 14 and bh0 >= 2.4 * max(bw0, 1) and (ar0 / float(bh0)) <= 5.2:
                tot += bh0
        return tot

    sup_v = _axis_support(mh_c)
    sup_h = _axis_support(np.ascontiguousarray(mh_c.T))
    if sup_v < 85 and sup_h < 85:
        return np.zeros((fh, fw), dtype=np.uint8)
    if sup_v >= sup_h:
        return _trace_vertical_axis(dy_n, ph_map, mh_c, fh, fw)
    return np.ascontiguousarray(
        _trace_vertical_axis(np.ascontiguousarray(dy_n.T), np.ascontiguousarray(ph_map.T), np.ascontiguousarray(mh_c.T), fw, fh).T
    )


def mask_to_heal_strokes(mask_u8: np.ndarray, target_h: int, target_w: int) -> List[Tuple]:
    """Convert a binary detection mask into normalized PatchMatch heal strokes, tiling
    filament components into 64x64 local segments and splitting branches so parallel or
    forked scratches stay thin and never bridge across clean film."""
    mh, mw = mask_u8.shape[:2]
    if mh < 2 or mw < 2 or not mask_u8.any():
        return []
    scale_up = max(target_w / mw, target_h / mh)
    scale_to_ref = HEAL_SIZE_REF / max(target_h, target_w)
    n_cc, labels, stats, centroids = negpy_core.connected_components_with_stats(np.ascontiguousarray((mask_u8 > 0).astype(np.uint8)), 8)
    strokes: List[Tuple] = []
    for lbl in range(1, n_cc):
        x0, y0, bw, bh, area = [int(v) for v in stats[lbl]]
        if area < 1:
            continue
        if max(bw, bh) <= 8:
            cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])
            r_px = max(2.5, (math.sqrt(area / math.pi) + 1.8) * scale_up)
            s_ref = float(np.clip(2.0 * r_px * scale_to_ref, HEAL_SIZE_MIN, HEAL_SIZE_MAX))
            strokes.append(([[((cx + 0.5) / mw), ((cy + 0.5) / mh)]], s_ref, 0.0, 0.0))
            continue

        sub = (labels[y0 : y0 + bh, x0 : x0 + bw] == lbl).astype(np.uint8)
        dt = negpy_core.distance_transform(np.ascontiguousarray(np.pad(sub, 1)), 2, 3)[1:-1, 1:-1]
        dt_vals = dt[sub > 0]
        dt_max = float(dt_vals.max())
        r_med = float(np.percentile(dt_vals, 65.0))
        aspect = max(bw, bh) / max(min(bw, bh), 1)
        elong = area / max(dt_max * dt_max * 4.0, 1.0)
        is_compact_blob = (aspect < 2.4 and elong < 3.2) or (dt_max > 5.0 and aspect < 3.0)
        if is_compact_blob:
            r_loc = max(float(np.percentile(dt_vals, 80.0)), min(dt_max, 8.5) * 0.85)
            r_px = float(np.clip((r_loc + 2.0) * scale_up, 3.5, 24.0))
            step = max(2.5, r_loc + 1.4)
        else:
            r_fil = min(r_med, 2.6)
            r_px = float(np.clip((r_fil + 1.8) * scale_up, 3.0, 12.0))
            step = max(2.2, r_fil + 1.2)
        s_ref = float(np.clip(2.0 * r_px * scale_to_ref, HEAL_SIZE_MIN, HEAL_SIZE_MAX))
        max_jump_sq = (step * 3.0) ** 2

        tile_c = 64
        for ty in range(0, bh, tile_c):
            for tx in range(0, bw, tile_c):
                tsub = sub[ty : min(bh, ty + tile_c + 2), tx : min(bw, tx + tile_c + 2)]
                ys, xs = np.nonzero(tsub)
                if len(xs) == 0:
                    continue
                rem = np.ones(len(xs), dtype=bool)
                pts: List[List[float]] = []
                cur = int(np.argmin(xs if (xs.max() - xs.min()) >= (ys.max() - ys.min()) else ys))
                while rem.any():
                    cx_i, cy_i = float(xs[cur]), float(ys[cur])
                    pts.append([(x0 + tx + cx_i + 0.5) / mw, (y0 + ty + cy_i + 0.5) / mh])
                    d2 = (xs - cx_i) ** 2 + (ys - cy_i) ** 2
                    rem &= d2 > step * step
                    if not rem.any():
                        break
                    cand = np.flatnonzero(rem)
                    nearest_rel = int(np.argmin(d2[cand]))
                    next_idx = int(cand[nearest_rel])
                    if float(d2[next_idx]) > max_jump_sq:
                        strokes.append((pts, s_ref, 0.0, 0.0))
                        pts = []
                    cur = next_idx
                if pts:
                    strokes.append((pts, s_ref, 0.0, 0.0))
    return strokes


def _gauss5x5_binomial(arr: np.ndarray) -> np.ndarray:
    """Separable `[1, 4, 6, 4, 1] / 16` 5x5 binomial smoothing filter."""
    pad_v = ((2, 2), (0, 0)) + ((0, 0),) * (arr.ndim - 2)
    pv = np.pad(arr.astype(np.float32, copy=False), pad_v, mode="reflect")
    v = (pv[:-4] + np.float32(4.0) * pv[1:-3] + np.float32(6.0) * pv[2:-2] + np.float32(4.0) * pv[3:-1] + pv[4:]) * np.float32(0.0625)
    pad_h = ((0, 0), (2, 2)) + ((0, 0),) * (arr.ndim - 2)
    ph = np.pad(v, pad_h, mode="reflect")
    return (
        ph[:, :-4] + np.float32(4.0) * ph[:, 1:-3] + np.float32(6.0) * ph[:, 2:-2] + np.float32(4.0) * ph[:, 3:-1] + ph[:, 4:]
    ) * np.float32(0.0625)


def _tent17x17_smooth(arr: np.ndarray) -> np.ndarray:
    """Two-pass `9x9` box mean (`17x17` tent filter) separating macro structure from grain and dye clouds."""
    b1 = negpy_core.box_filter(np.ascontiguousarray(arr, dtype=np.float32), (9, 9), True, negpy_core.BORDER_REPLICATE)
    return np.asarray(negpy_core.box_filter(b1, (9, 9), True, negpy_core.BORDER_REPLICATE), dtype=np.float32)


def _healed_diff_mask(trans_orig: np.ndarray, trans_healed: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Compute `(healed_bool, any_healed)` in 256-row L3-cache strips without a full-frame 3-channel diff copy."""
    h, w = trans_healed.shape[:2]
    healed = np.empty((h, w), dtype=bool)
    any_healed = False
    for ry0 in range(0, h, 256):
        ry1 = min(h, ry0 + 256)
        diff = np.abs(trans_healed[ry0:ry1] - trans_orig[ry0:ry1])
        m = np.maximum(np.maximum(diff[:, :, 0], diff[:, :, 1]), diff[:, :, 2]) > np.float32(1.0e-6)
        healed[ry0:ry1] = m
        if not any_healed and m.any():
            any_healed = True
    return healed, any_healed


def _merge_roi_boxes(boxes: List[Tuple[int, int, int, int]]) -> List[Tuple[int, int, int, int]]:
    """Merge overlapping or touching `(x0, y0, x1, y1)` bounding boxes."""
    merged = list(boxes)
    changed = True
    while changed and len(merged) > 1:
        changed = False
        nxt: List[Tuple[int, int, int, int]] = []
        used = [False] * len(merged)
        for i in range(len(merged)):
            if used[i]:
                continue
            ax0, ay0, ax1, ay1 = merged[i]
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                bx0, by0, bx1, by1 = merged[j]
                if ax0 <= bx1 and bx0 <= ax1 and ay0 <= by1 and by0 <= ay1:
                    ax0, ay0 = min(ax0, bx0), min(ay0, by0)
                    ax1, ay1 = max(ax1, bx1), max(ay1, by1)
                    used[j] = True
                    changed = True
            nxt.append((ax0, ay0, ax1, ay1))
        merged = nxt
    return merged


_merge_boxes = _merge_roi_boxes


def _resize_linear_roi(plane: np.ndarray, out_h: int, out_w: int, ry0: int, ry1: int, rx0: int, rx1: int) -> np.ndarray:
    """Half-pixel-aligned bilinear upsample of `plane` strictly onto `[ry0:ry1, rx0:rx1]` of `(out_h, out_w)`."""
    dh, dw = plane.shape[:2]
    fy = np.clip((np.arange(ry0, ry1, dtype=np.float64) + 0.5) * (dh / float(out_h)) - 0.5, 0.0, dh - 1.0)
    fx = np.clip((np.arange(rx0, rx1, dtype=np.float64) + 0.5) * (dw / float(out_w)) - 0.5, 0.0, dw - 1.0)
    iy0 = np.floor(fy).astype(np.int32)
    iy1 = np.minimum(iy0 + 1, dh - 1)
    ix0 = np.floor(fx).astype(np.int32)
    ix1 = np.minimum(ix0 + 1, dw - 1)
    wy = (fy - iy0).astype(np.float32)
    wx = (fx - ix0).astype(np.float32)
    if plane.ndim == 3:
        wy3 = wy[:, None, None]
        wx3 = wx[None, :, None]
        r0 = plane[iy0][:, ix0] * (np.float32(1.0) - wx3) + plane[iy0][:, ix1] * wx3
        r1 = plane[iy1][:, ix0] * (np.float32(1.0) - wx3) + plane[iy1][:, ix1] * wx3
        return np.ascontiguousarray(r0 * (np.float32(1.0) - wy3) + r1 * wy3, dtype=np.float32)
    wy2 = wy[:, None]
    wx2 = wx[None, :]
    r0 = plane[iy0][:, ix0] * (np.float32(1.0) - wx2) + plane[iy0][:, ix1] * wx2
    r1 = plane[iy1][:, ix0] * (np.float32(1.0) - wx2) + plane[iy1][:, ix1] * wx2
    return np.ascontiguousarray(r0 * (np.float32(1.0) - wy2) + r1 * wy2, dtype=np.float32)


_resize_linear_roi_dm = _resize_linear_roi


def _diff_mask_crop(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    diff = np.abs(b - a)
    return np.maximum(np.maximum(diff[:, :, 0], diff[:, :, 1]), diff[:, :, 2]) > np.float32(1.0e-6)


def apply_flow_structure_refiner(
    trans_before: ImageBuffer,
    trans_pm: ImageBuffer,
    *,
    steps: Optional[int] = None,
    max_patches: int = 24,
    min_grad: float = 0.016,
    dirty_boxes: Optional[List[Tuple[int, int, int, int]]] = None,
    in_place: bool = False,
    out_dirty_boxes: Optional[List[Tuple[int, int, int, int]]] = None,
) -> ImageBuffer:
    """Refine PatchMatch-healed cores across high-contrast boundaries with a 1-step `128x128`
    MeanFlow pass in normalized optical density, transferring only `17x17`-smoothed macro deltas."""
    eff_steps = flow_default_steps() if steps is None else int(steps)
    h, w = trans_pm.shape[:2]
    if h < 128 or w < 128 or eff_steps <= 0 or max_patches <= 0:
        return trans_pm
    if dirty_boxes is not None and not dirty_boxes:
        return trans_pm
    flow_res = _get_flow_session()
    if isinstance(flow_res, tuple):
        sess, uses_fixed_batch = flow_res
    else:
        sess, uses_fixed_batch = flow_res, False
    if sess is None:
        return trans_pm

    healed_b: Optional[np.ndarray] = None
    if dirty_boxes is None:
        healed_b, any_healed = _healed_diff_mask(trans_before, trans_pm)
        if not any_healed:
            return trans_pm

    ys = list(range(0, max(1, h - 128 + 1), 64))
    if ys[-1] != h - 128:
        ys.append(h - 128)
    xs = list(range(0, max(1, w - 128 + 1), 64))
    if xs[-1] != w - 128:
        xs.append(w - 128)

    if dirty_boxes is not None:
        active_wins: List[Tuple[int, int]] = []
        for y0 in ys:
            cy0_w, cy1_w = y0 + 24, y0 + 104
            row_boxes = [b for b in dirty_boxes if b[1] < cy1_w and cy0_w < b[3]]
            if not row_boxes:
                continue
            for x0 in xs:
                cx0_w, cx1_w = x0 + 24, x0 + 104
                if any(b[0] < cx1_w and cx0_w < b[2] for b in row_boxes):
                    active_wins.append((y0, x0))
    else:
        active_wins = [(y0, x0) for y0 in ys for x0 in xs]

    cands = []
    for y0, x0 in active_wins:
        if healed_b is not None:
            if not healed_b[y0 + 24 : y0 + 104, x0 + 24 : x0 + 104].any():
                continue
            m_win = healed_b[y0 : y0 + 128, x0 : x0 + 128].astype(np.uint8)
        else:
            m_bool = _diff_mask_crop(trans_before[y0 : y0 + 128, x0 : x0 + 128], trans_pm[y0 : y0 + 128, x0 : x0 + 128])
            if not m_bool[24:104, 24:104].any():
                continue
            m_win = m_bool.astype(np.uint8)
        core_px = int(m_win[24:104, 24:104].sum())
        tot_m = int(m_win.sum())
        if core_px < 10 or tot_m > int(0.55 * 128 * 128):
            continue
        unm = m_win == 0
        if int(unm.sum()) < 256:
            continue
        p_pm = trans_pm[y0 : y0 + 128, x0 : x0 + 128]
        # Fast linear span pre-check: if 4x4-averaged transmittance across the 128x128 patch spans
        # < 1.08x (< 0.033 D total), a 17x17 tent-smoothed gradient cannot reach min_grad (0.016 D/px).
        if min_grad >= 0.010:
            b4 = p_pm.reshape(32, 4, 32, 4, 3).mean(axis=(1, 3))
            b4_min = max(float(b4.min()), 1.0e-5)
            if float(b4.max()) < b4_min * 1.08:
                continue
        d_pm = -np.log10(np.clip(p_pm, 1.0e-5, 64.0)).astype(np.float32)
        # Gate on `17x17` tent-smoothed macro gradients above the unmasked background floor so flat grain skips refinement.
        d_macro = _tent17x17_smooth(d_pm)
        mp = np.pad(m_win > 0, 3, mode="constant")
        dil = mp[:-6, 3:-3] | mp[6:, 3:-3] | mp[3:-3, :-6] | mp[3:-3, 6:] | mp[1:-5, 1:-5] | mp[5:-1, 5:-1]
        collar = dil & unm
        if int(collar.sum()) < 16:
            continue
        dx_m = np.abs(d_macro[:, 1:] - d_macro[:, :-1])
        dy_m = np.abs(d_macro[1:, :] - d_macro[:-1, :])
        gx = (dx_m[:, :, 0] + dx_m[:, :, 1] + dx_m[:, :, 2]) * np.float32(1.0 / 3.0)
        gy = (dy_m[:, :, 0] + dy_m[:, :, 1] + dy_m[:, :, 2]) * np.float32(1.0 / 3.0)
        gmag = np.zeros((128, 128), dtype=np.float32)
        gmag[:, :-1] += gx
        gmag[:-1, :] += gy
        score_g = float(np.percentile(gmag[collar], 85.0))
        bg_g_floor = max(float(np.percentile(gmag[unm], 55.0)), 0.0045)
        if score_g >= min_grad and score_g >= 2.6 * bg_g_floor:
            cands.append((score_g, y0, x0, m_win, d_pm))

    if not cands:
        return trans_pm
    cands.sort(key=lambda t: t[0], reverse=True)
    cands = cands[:max_patches]

    n = len(cands)
    x0_all = np.empty((n, 3, 128, 128), dtype=np.float32)
    cond8_all = np.empty((n, 8, 128, 128), dtype=np.float32)
    metas = []
    for idx, (_sg, y0, x0, m_win, d_pm) in enumerate(cands):
        ctx_px = d_pm[m_win == 0]
        mu = ctx_px.mean(axis=0).astype(np.float32)
        sig = max(float(ctx_px.std()), 0.06)
        x_pm = np.clip((d_pm - mu[None, None, :]) * (1.0 / sig), -4.5, 4.5).astype(np.float32)
        x_pm_low = _gauss5x5_binomial(x_pm)
        m_f = m_win.astype(np.float32)
        dt = negpy_core.distance_transform(np.ascontiguousarray(np.pad(m_win, 1)), 2, 3)[1:-1, 1:-1]
        m_dist = np.clip(np.asarray(dt, dtype=np.float32) * np.float32(0.1), np.float32(0.0), np.float32(1.0))

        x0_hwc = x_pm * (np.float32(1.0) - m_f[:, :, None]) + x_pm_low * m_f[:, :, None]
        x_ctx_hwc = x_pm * (np.float32(1.0) - m_f[:, :, None])
        x0_all[idx] = np.moveaxis(x0_hwc, 2, 0)
        cond8_all[idx, 0:3] = np.moveaxis(x_pm_low, 2, 0)
        cond8_all[idx, 3:6] = np.moveaxis(x_ctx_hwc, 2, 0)
        cond8_all[idx, 6] = m_f
        cond8_all[idx, 7] = m_dist
        metas.append((y0, x0, m_win, d_pm, mu, sig))

    x_cur = x0_all.copy()
    dt_step = 1.0 / float(eff_steps)
    for b0 in range(0, n, _FLOW_HW_BATCH):
        b1 = min(n, b0 + _FLOW_HW_BATCH)
        chunk_n = b1 - b0
        xb = x_cur[b0:b1]
        cb = cond8_all[b0:b1]
        mb = cb[:, 6:7]
        for s in range(eff_steps):
            t_val = (float(s) + 0.5) * dt_step if eff_steps <= 2 else float(s) * dt_step
            inp11 = np.concatenate([xb, cb], axis=1)
            if uses_fixed_batch and chunk_n < _FLOW_HW_BATCH:
                pad_b = _FLOW_HW_BATCH - chunk_n
                inp11_run = np.pad(inp11, ((0, pad_b), (0, 0), (0, 0), (0, 0)), mode="edge")
                tb_run = np.full((_FLOW_HW_BATCH, 1, 1, 1), t_val, dtype=np.float32)
                vel = np.asarray(sess.run(["vel"], {"inp11": inp11_run, "t": tb_run})[0], dtype=np.float32)[:chunk_n]
            else:
                tb = np.full((chunk_n, 1, 1, 1), t_val, dtype=np.float32)
                vel = np.asarray(sess.run(["vel"], {"inp11": inp11, "t": tb})[0], dtype=np.float32)
            xb = xb + np.float32(dt_step) * vel * mb
        x_cur[b0:b1] = xb

    rim = np.zeros(128, dtype=np.float32)
    rim[16:112] = 1.0
    t_ramp = np.linspace(0.0, 1.0, 16, dtype=np.float32)
    rim[16:32] = t_ramp
    rim[96:112] = t_ramp[::-1]
    win2d = np.outer(rim, rim)

    # Cluster overlapping 128x128 windows so accumulation buffers stay local instead of full-frame.
    visited = [False] * n
    clusters: List[List[int]] = []
    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        comp = [i]
        q = [i]
        while q:
            u = q.pop()
            uy, ux = metas[u][0], metas[u][1]
            for v in range(n):
                if not visited[v] and abs(metas[v][0] - uy) < 128 and abs(metas[v][1] - ux) < 128:
                    visited[v] = True
                    comp.append(v)
                    q.append(v)
        clusters.append(comp)

    out: Optional[np.ndarray] = trans_pm if in_place else None
    patches_to_apply: List[Tuple[int, int, int, int, np.ndarray, np.ndarray]] = []
    for comp in clusters:
        cy0 = min(metas[idx][0] for idx in comp)
        cy1 = max(metas[idx][0] for idx in comp) + 128
        cx0 = min(metas[idx][1] for idx in comp)
        cx1 = max(metas[idx][1] for idx in comp) + 128
        ch_c, cw_c = cy1 - cy0, cx1 - cx0
        d_acc = np.zeros((ch_c, cw_c, 3), dtype=np.float32)
        w_acc = np.zeros((ch_c, cw_c), dtype=np.float32)
        for idx in comp:
            y0, x0, m_win, d_pm, mu, sig = metas[idx]
            x1_hwc = np.moveaxis(x_cur[idx], 0, 2)
            d_flow_gf = mu[None, None, :] + sig * x1_hwc
            d_struct_delta = _tent17x17_smooth(d_flow_gf - d_pm)
            d_target = d_pm + d_struct_delta
            wt = win2d * m_win.astype(np.float32)
            ry, rx = y0 - cy0, x0 - cx0
            d_acc[ry : ry + 128, rx : rx + 128] += d_target * wt[:, :, None]
            w_acc[ry : ry + 128, rx : rx + 128] += wt
        nz = w_acc > np.float32(1.0e-3)
        if not nz.any():
            continue
        pm_crop = trans_pm[cy0:cy1, cx0:cx1]
        d_orig = -np.log10(np.clip(pm_crop[nz], 1.0e-5, 64.0))
        w_b = np.minimum(w_acc[nz], np.float32(1.0))[:, None]
        d_fin = (np.float32(1.0) - w_b) * d_orig + w_b * (d_acc[nz] / w_acc[nz, None])
        new_vals = np.power(np.float32(10.0), -np.clip(d_fin, _DENS_MIN, _DENS_MAX))
        patches_to_apply.append((cy0, cy1, cx0, cx1, nz, new_vals))
        if out_dirty_boxes is not None:
            out_dirty_boxes.append((cx0, cy0, cx1, cy1))

    if not patches_to_apply:
        return trans_pm
    if out is None:
        out = np.array(trans_pm, dtype=np.float32, copy=True)
    for cy0, cy1, cx0, cx1, nz, new_vals in patches_to_apply:
        out[cy0:cy1, cx0:cx1][nz] = new_vals
    return out


def _dilate3x3_u8(mask_u8: np.ndarray) -> np.ndarray:
    """1-pixel `3x3` max-filter in pure NumPy."""
    p = np.pad((mask_u8 > 0).astype(np.uint8), 1, mode="edge")
    v = np.maximum(p[:-2], np.maximum(p[1:-1], p[2:]))
    return np.maximum(v[:, :-2], np.maximum(v[:, 1:-1], v[:, 2:]))


def extract_ml_halo_avoid(
    probs: Optional[Tuple],
    score: Optional[np.ndarray] = None,
    hair_mask: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Build a detection-scale donor-exclusion mask (`uint8`) covering unrepaired sub-threshold
    optical scatter skirts and faint neighboring defects (`max(p_spot, p_hair) >= 0.20`) without
    expanding any inpaint write mask or masking pixels already repaired by `repair_components`."""
    if probs is None or len(probs) < 2 or probs[0] is None or probs[1] is None:
        return None
    p_union = np.maximum(np.asarray(probs[0], dtype=np.float32), np.asarray(probs[1], dtype=np.float32))
    cond = p_union >= np.float32(0.20)
    if score is not None and score.shape[:2] == cond.shape[:2]:
        cond = cond & (score >= np.float32(0.85))
    if hair_mask is not None and hair_mask.shape[:2] == cond.shape[:2]:
        cond = cond & (hair_mask == 0)
    halo = cond.astype(np.uint8)
    return halo if halo.any() else None


def _boxes_overlap(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _heal_ml_strokes(
    img: ImageBuffer,
    strokes: List[Tuple],
    *,
    halo_avoid: Optional[np.ndarray] = None,
    out_dirty_boxes: Optional[List[Tuple[int, int, int, int]]] = None,
) -> ImageBuffer:
    """Heal ML strokes while excluding unhealed sibling filaments and sub-threshold scatter
    skirts (`halo_avoid`) from overlapping PatchMatch donor regions."""
    out = np.array(img, dtype=np.float32, copy=True, order="C")
    h, w = out.shape[:2]
    preps: List[Tuple[Tuple[int, int, int, int], np.ndarray, int]] = []
    write_boxes: List[Tuple[int, int, int, int]] = []
    avoid_boxes: List[Tuple[int, int, int, int, int]] = []
    filament_boxes: List[Optional[Tuple[int, int, int, int, int]]] = []

    for st in strokes:
        prep = _prepare_stroke(st[0], float(st[1]), w, h)
        if prep is None:
            continue
        (x0, y0, x1, y1), path, brush = prep
        px_min = int(path[:, 0].min()) + x0
        py_min = int(path[:, 1].min()) + y0
        px_max = int(path[:, 0].max()) + x0
        py_max = int(path[:, 1].max()) + y0
        r_w = int(brush + 1)
        wbox = (max(x0, px_min - r_w), max(y0, py_min - r_w), min(x1, px_max + r_w + 1), min(y1, py_max + r_w + 1))
        r_av = int(brush + max(1, min(4, brush // 8)))
        abox = (
            max(0, px_min - r_av),
            max(0, py_min - r_av),
            min(w, px_max + r_av + 1),
            min(h, py_max + r_av + 1),
            r_av,
        )
        span = max(px_max - px_min, py_max - py_min)
        fbox: Optional[Tuple[int, int, int, int, int]] = abox if span >= 9 else None
        preps.append(prep)
        write_boxes.append(wbox)
        avoid_boxes.append(abox)
        filament_boxes.append(fbox)

    m = len(preps)
    if m == 0:
        return out

    has_halo = halo_avoid is not None and halo_avoid.any()
    halo_crops: List[Optional[np.ndarray]] = [None] * m
    if has_halo and halo_avoid is not None:
        dh, dw = halo_avoid.shape[:2]
        same_scale = (dh, dw) == (h, w)
        sy = dh / float(h)
        sx = dw / float(w)
        for i, ((x0, y0, x1, y1), path, brush) in enumerate(preps):
            ch, cw = y1 - y0, x1 - x0
            # Keep `avoid=None` on >131K-px long strokes so `heal.rs` preserves `subdivide_long_stroke`.
            if ch * cw > 131_072:
                continue
            if same_scale:
                av_h = (halo_avoid[y0:y1, x0:x1] > 0).astype(np.uint8)
            else:
                ys_d = np.clip(((np.arange(y0, y1, dtype=np.float32) + np.float32(0.5)) * np.float32(sy)).astype(np.int32), 0, dh - 1)
                xs_d = np.clip(((np.arange(x0, x1, dtype=np.float32) + np.float32(0.5)) * np.float32(sx)).astype(np.int32), 0, dw - 1)
                av_h = (halo_avoid[ys_d[:, None], xs_d[None, :]] > 0).astype(np.uint8)
            if not av_h.any():
                continue
            # Preserve the stroke's immediate `brush + 2` Dirichlet boundary collar untouched while
            # masking exterior sub-threshold scatter rims, faint scuffs, and unhealed neighbor specks.
            r_clear = int(brush + 2)
            self_clear = negpy_core.stroke_cover((ch, cw), [(path, r_clear, max(1, 2 * r_clear))])
            av_h[self_clear > 0] = 0
            if not av_h.any():
                continue
            ext_px = int((self_clear == 0).sum())
            if ext_px >= 64 and int(av_h.sum()) <= int(ext_px * 0.25):
                halo_crops[i] = np.ascontiguousarray(av_h)

    fil_entries: List[Tuple[int, Tuple[int, int, int, int, int]]] = [(j, fb) for j, fb in enumerate(filament_boxes) if fb is not None]
    if not fil_entries and not any(hc is not None for hc in halo_crops):
        negpy_core.heal_strokes(out, preps)
        if out_dirty_boxes is not None:
            out_dirty_boxes.extend(_merge_boxes(write_boxes))
        return out

    # Strokes whose donor `rect` overlaps no sibling filament and carries no exterior halo skirt
    # run in one parallel `heal_strokes` call; strokes needing donor `avoid` masks use wave scheduling.
    isolated: List[Tuple[Tuple[int, int, int, int], np.ndarray, int]] = []
    clustered_idx: List[int] = []
    for i in range(m):
        ri = preps[i][0]
        if halo_crops[i] is not None or any(j != i and _boxes_overlap(ri, fb[:4]) for j, fb in fil_entries):
            clustered_idx.append(i)
        else:
            isolated.append(preps[i])

    if isolated:
        negpy_core.heal_strokes(out, isolated)
    if not clustered_idx:
        if out_dirty_boxes is not None:
            out_dirty_boxes.extend(_merge_boxes(write_boxes))
        return out

    # Peel outer strokes (fewest close filament neighbors within +-24 px) inward so interior
    # bands of a multi-scratch bundle always inherit freshly healed film on their outer side.
    def _close_fil_count(i: int) -> Tuple[int, int, int]:
        wx0, wy0, wx1, wy1 = write_boxes[i]
        pad_box = (wx0 - 24, wy0 - 24, wx1 + 24, wy1 + 24)
        cnt = sum(1 for j, fb in fil_entries if j != i and _boxes_overlap(pad_box, fb[:4]))
        return (cnt, wx0, wy0)

    clustered_idx.sort(key=_close_fil_count)
    nc = len(clustered_idx)
    wave_of = [0] * nc
    max_wave = 0
    for pos in range(nc):
        idx = clustered_idx[pos]
        rk = preps[idx][0]
        wk = write_boxes[idx]
        forbidden = set()
        for prev_pos in range(pos):
            p_idx = clustered_idx[prev_pos]
            if _boxes_overlap(write_boxes[p_idx], rk) or _boxes_overlap(preps[p_idx][0], wk):
                forbidden.add(wave_of[prev_pos])
        wv = 0
        while wv in forbidden:
            wv += 1
        wave_of[pos] = wv
        if wv > max_wave:
            max_wave = wv

    waves: List[List[int]] = [[] for _ in range(max_wave + 1)]
    for pos, wv in enumerate(wave_of):
        waves[wv].append(pos)

    def _run_small(task: Tuple[int, np.ndarray, np.ndarray, np.ndarray, int, Optional[np.ndarray]]):
        idx, orig_crop, work_crop, path, brush, av_opt = task
        ch, cw = work_crop.shape[:2]
        negpy_core.heal_stroke(work_crop, (0, 0, cw, ch), path, brush, av_opt)
        return idx, work_crop, (work_crop != orig_crop).any(axis=2)

    bg_mode = is_background_ml_thread()
    n_workers = max(2, (os.cpu_count() or 4) // 4) if bg_mode else min(6, os.cpu_count() or 4)

    def _init_heal_worker() -> None:
        negpy_core.set_background_thread(True)
        set_background_ml_thread(True)

    pool = ThreadPoolExecutor(max_workers=n_workers, initializer=_init_heal_worker if bg_mode else None)
    try:
        for wv, positions in enumerate(waves):
            small_tasks = []
            large_tasks = []
            for pos in positions:
                idx = clustered_idx[pos]
                (x0, y0, x1, y1), path, brush = preps[idx]
                ch, cw = y1 - y0, x1 - x0
                future_bands = []
                for other_pos in range(nc):
                    if other_pos == pos or wave_of[other_pos] < wv:
                        continue
                    o_idx = clustered_idx[other_pos]
                    ab = avoid_boxes[o_idx]
                    if _boxes_overlap((x0, y0, x1, y1), ab[:4]):
                        ox0, oy0, _, _ = preps[o_idx][0]
                        shifted = preps[o_idx][1] + np.array([ox0 - x0, oy0 - y0], dtype=np.int32)
                        future_bands.append((np.ascontiguousarray(shifted), ab[4], max(1, 2 * ab[4])))
                av_opt = None
                hc = halo_crops[idx]
                if future_bands:
                    av = negpy_core.stroke_cover((ch, cw), future_bands)
                    r_clear = int(brush + 2)
                    self_clear = negpy_core.stroke_cover((ch, cw), [(path, r_clear, max(1, 2 * r_clear))])
                    av[self_clear > 0] = 0
                    if hc is not None:
                        comb = av | hc
                        ext_px = int((self_clear == 0).sum())
                        if ext_px >= 64 and int(comb.sum()) <= int(ext_px * 0.45):
                            av = comb
                    if av.any():
                        av_opt = np.ascontiguousarray(av)
                elif hc is not None:
                    av_opt = hc
                orig_crop = out[y0:y1, x0:x1].copy()
                work_crop = orig_crop.copy()
                item = (idx, orig_crop, work_crop, path, brush, av_opt)
                # Under 64K pixels (`py::detach` `SMALL`), `heal_stroke` runs on the calling
                # thread; >= 64K enters `negpy_core`'s all-core pool and must run uncontended.
                if ch * cw < 65_536:
                    small_tasks.append(item)
                else:
                    large_tasks.append(item)

            results = list(pool.map(_run_small, small_tasks)) if len(small_tasks) > 1 else [_run_small(t) for t in small_tasks]
            for t in large_tasks:
                results.append(_run_small(t))
            results.sort(key=lambda r: r[0])
            for idx, work_crop, changed in results:
                if changed.any():
                    x0, y0, x1, y1 = preps[idx][0]
                    out[y0:y1, x0:x1][changed] = work_crop[changed]
    finally:
        pool.shutdown(wait=True)

    if out_dirty_boxes is not None:
        out_dirty_boxes.extend(_merge_boxes(write_boxes))
    return out


def _grad_max_2d(arr3: np.ndarray) -> np.ndarray:
    ch, cw = arr3.shape[:2]
    dx = np.abs(arr3[:, 1:] - arr3[:, :-1])
    dy = np.abs(arr3[1:, :] - arr3[:-1, :])
    gx = np.maximum(np.maximum(dx[:, :, 0], dx[:, :, 1]), dx[:, :, 2])
    gy = np.maximum(np.maximum(dy[:, :, 0], dy[:, :, 1]), dy[:, :, 2])
    g = np.zeros((ch, cw), dtype=np.float32)
    g[:, :-1] = gx
    g[:-1, :] = np.maximum(g[:-1, :], gy)
    return g


def _grad_mean_2d(arr3: np.ndarray) -> np.ndarray:
    ch, cw = arr3.shape[:2]
    dx = np.abs(arr3[:, 1:] - arr3[:, :-1])
    dy = np.abs(arr3[1:, :] - arr3[:-1, :])
    third = np.float32(1.0 / 3.0)
    gx = (dx[:, :, 0] + dx[:, :, 1] + dx[:, :, 2]) * third
    gy = (dy[:, :, 0] + dy[:, :, 1] + dy[:, :, 2]) * third
    gf = np.zeros((ch, cw), dtype=np.float32)
    gf[:, :-1] = gx
    gf[:-1, :] += gy
    return gf


def _halo_crop_bool(halo_avoid: Optional[np.ndarray], h_full: int, w_full: int, y0: int, y1: int, x0: int, x1: int) -> Optional[np.ndarray]:
    if halo_avoid is None:
        return None
    dh, dw = halo_avoid.shape[:2]
    if (dh, dw) == (h_full, w_full):
        sub = halo_avoid[y0:y1, x0:x1] > 0
    else:
        ys_d = np.clip(
            ((np.arange(y0, y1, dtype=np.float32) + np.float32(0.5)) * np.float32(dh / float(h_full))).astype(np.int32), 0, dh - 1
        )
        xs_d = np.clip(
            ((np.arange(x0, x1, dtype=np.float32) + np.float32(0.5)) * np.float32(dw / float(w_full))).astype(np.int32), 0, dw - 1
        )
        sub = halo_avoid[ys_d[:, None], xs_d[None, :]] > 0
    return sub if sub.any() else None


def _collect_donor_patches_block16(
    mask_ok: np.ndarray,
    res_orig: np.ndarray,
    luma_base_orig: np.ndarray,
    *,
    off_y: int = 0,
    off_x: int = 0,
    max_tiles: int = 512,
) -> List[Tuple[int, int, float, float, np.ndarray]]:
    """Collect `(global_y, global_x, mean_density, res_std, centered_patch_48x48x3)` via 16x16 block prefiltering."""
    B = 48
    ch, cw = mask_ok.shape[:2]
    nby, nbx = ch // 16, cw // 16
    if nby < 3 or nbx < 3:
        return []
    h16, w16 = nby * 16, nbx * 16
    bok = np.asarray(mask_ok[:h16, :w16].reshape(nby, 16, nbx, 16).all(axis=(1, 3)), dtype=bool)
    ok_h = bok[:, :-2] & bok[:, 1:-1] & bok[:, 2:]
    tile_ok = ok_h[:-2, :] & ok_h[1:-1, :] & ok_h[2:, :]
    by_arr, bx_arr = np.nonzero(tile_ok)
    if by_arr.size == 0:
        return []
    if by_arr.size > max_tiles:
        sel = np.linspace(0, by_arr.size - 1, max_tiles, dtype=np.int32)
        by_arr = by_arr[sel]
        bx_arr = bx_arr[sel]

    tiles: List[Tuple[int, int, float, float, np.ndarray]] = []
    for k in range(by_arr.size):
        dy0 = int(by_arr[k]) * 16
        dx0 = int(bx_arr[k]) * 16
        tile_r = res_orig[dy0 : dy0 + B, dx0 : dx0 + B]
        if float(np.abs(tile_r).max()) < 0.42:
            r_std = float(np.std(tile_r))
            md = float(luma_base_orig[dy0 + 16 : dy0 + 32, dx0 + 16 : dx0 + 32].mean())
            pm = tile_r.mean(axis=(0, 1), keepdims=True)
            tiles.append((off_y + dy0, off_x + dx0, md, r_std, np.ascontiguousarray(tile_r - pm, dtype=np.float32)))
    return tiles


def _grid_starts_1d(length: int, block: int, step: int) -> List[int]:
    starts = list(range(0, length - block + 1, step))
    if not starts or starts[-1] != length - block:
        starts.append(length - block)
    return starts


def transplant_clean_film_texture(
    trans_orig: ImageBuffer,
    trans_healed: ImageBuffer,
    *,
    halo_avoid: Optional[np.ndarray] = None,
    dirty_boxes: Optional[List[Tuple[int, int, int, int]]] = None,
    in_place: bool = False,
) -> ImageBuffer:
    """Quilt density-matched `48x48` clean film residual patches with Hann weights over non-edge
    PatchMatch-healed corridors."""
    h, w = trans_healed.shape[:2]
    if h < 64 or w < 64:
        return trans_healed
    if dirty_boxes is not None and not dirty_boxes:
        return trans_healed

    healed: Optional[np.ndarray] = None
    if h * w <= 400_000 or dirty_boxes is None:
        healed, any_healed = _healed_diff_mask(trans_orig, trans_healed)
        if not any_healed:
            return trans_healed

    B = 48
    S = 24
    has_halo = halo_avoid is not None and bool(halo_avoid.any())
    t_ramp = (np.arange(B, dtype=np.float32) + np.float32(0.5)) / np.float32(B)
    w1 = np.float32(0.5) - np.float32(0.5) * np.cos(np.float32(2.0 * math.pi) * t_ramp)
    w2 = np.outer(w1, w1).astype(np.float32)
    w2_sq = w2 * w2

    ys_g = _grid_starts_1d(h, B, S)
    xs_g = _grid_starts_1d(w, B, S)

    if h * w <= 400_000:
        assert healed is not None
        d_orig = -np.log10(np.clip(trans_orig, 1.0e-5, 64.0)).astype(np.float32)
        d_heal = -np.log10(np.clip(trans_healed, 1.0e-5, 64.0)).astype(np.float32)

        base_orig = _tent17x17_smooth(d_orig)
        base_heal = _tent17x17_smooth(d_heal)
        g5_orig = _gauss5x5_binomial(d_orig)
        g5_heal = _gauss5x5_binomial(d_heal)
        res_orig = d_orig - base_orig
        res_heal = d_heal - base_heal

        g_orig = _grad_max_2d(base_orig)
        g_heal = _grad_max_2d(base_heal)
        gf_orig = _grad_mean_2d(g5_orig)
        gf_heal = _grad_mean_2d(g5_heal)

        bad_f = _box_mean_2d_local(healed.astype(np.float32), r=5) > 0.0
        edge_floor = max(float(np.percentile(g_orig[::2, ::2], 55.0)) * 2.4, 0.012)
        edge_bad = _box_mean_2d_local((g_orig > edge_floor).astype(np.float32), r=6) > 0.0
        base_clean_px = (~bad_f) & (~edge_bad)
        if int(base_clean_px.sum()) < 2048:
            return trans_healed
        clean_px = base_clean_px
        if has_halo:
            halo_full = _halo_crop_bool(halo_avoid, h, w, 0, h, 0, w)
            if halo_full is not None:
                strict_clean = base_clean_px & (~halo_full)
                if int(strict_clean.sum()) >= 2048:
                    clean_px = strict_clean

        luma_base_orig = np.asarray(negpy_core.luminance(base_orig), dtype=np.float32)
        luma_base_heal = np.asarray(negpy_core.luminance(base_heal), dtype=np.float32)

        raw_tiles = _collect_donor_patches_block16(clean_px, res_orig, luma_base_orig, max_tiles=1024)
        if len(raw_tiles) < 8 and clean_px is not base_clean_px:
            clean_px = base_clean_px
            raw_tiles = _collect_donor_patches_block16(clean_px, res_orig, luma_base_orig, max_tiles=1024)
        if len(raw_tiles) < 8:
            return trans_healed

        r_stds = np.array([t[3] for t in raw_tiles], dtype=np.float32)
        if float(np.percentile(r_stds, 75.0)) < 0.0020:
            return trans_healed

        don_yx_arr = np.array([(p[0], p[1]) for p in raw_tiles], dtype=np.int32)
        don_d_arr = np.array([p[2] for p in raw_tiles], dtype=np.float32)
        don_rstd_arr = r_stds
        don_patches = [p[4] for p in raw_tiles]

        synth_num = np.zeros((h, w, 3), dtype=np.float32)
        synth_w2 = np.zeros((h, w), dtype=np.float32)
        rng = np.random.default_rng(1337 + h * 31 + w)
        for y0 in ys_g:
            for x0 in xs_g:
                if not healed[y0 : y0 + B, x0 : x0 + B].any():
                    continue
                tgt_d = float(luma_base_heal[y0 + 16 : y0 + 32, x0 + 16 : x0 + 32].mean())
                wy0, wy1 = max(0, y0 - 48), min(h, y0 + B + 48)
                wx0, wx1 = max(0, x0 - 48), min(w, x0 + B + 48)
                loc_cln = clean_px[wy0:wy1, wx0:wx1]
                tgt_rstd = float(np.std(res_orig[wy0:wy1, wx0:wx1][loc_cln])) if int(loc_cln.sum()) >= 128 else -1.0
                dist2 = (don_yx_arr[:, 0] - y0) ** 2 + (don_yx_arr[:, 1] - x0) ** 2
                ddiff = np.abs(don_d_arr - tgt_d)
                sdiff = np.abs(don_rstd_arr - tgt_rstd) * np.float32(12.0) if tgt_rstd >= 0.0 else np.float32(0.0)
                cost = (
                    ddiff * np.float32(5.5)
                    + sdiff
                    + np.sqrt(dist2.astype(np.float32)) * np.float32(1.0 / 320.0)
                    + np.where(dist2 < 36 * 36, np.float32(10.0), np.float32(0.0))
                )
                k_top = min(8, len(cost))
                top_k = np.argpartition(cost, k_top - 1)[:k_top] if len(cost) > k_top else np.arange(len(cost))
                pick = int(top_k[int(rng.integers(0, len(top_k)))])
                patch = don_patches[pick]
                if int(rng.integers(0, 2)) == 1:
                    patch = patch[::-1, ::-1]
                synth_num[y0 : y0 + B, x0 : x0 + B] += patch * w2[:, :, None]
                synth_w2[y0 : y0 + B, x0 : x0 + B] += w2_sq

        valid_s = healed & (synth_w2 > 1.0e-6)
        if not valid_s.any():
            return trans_healed

        res_synth = np.zeros_like(res_heal)
        res_synth[valid_s] = synth_num[valid_s] / np.sqrt(synth_w2[valid_s])[:, None]

        loc_gf_bar = np.maximum(_box_mean_2d_local(gf_orig, r=20) * np.float32(2.8), np.float32(0.042))
        dt_h = negpy_core.distance_transform(np.ascontiguousarray(np.pad(healed.astype(np.uint8), 1)), 2, 3)[1:-1, 1:-1]
        rim_a = np.clip((np.asarray(dt_h, dtype=np.float32) - np.float32(0.15)) / np.float32(1.05), np.float32(0.0), np.float32(1.0))
        macro_damp = np.clip(
            np.float32(1.0) - np.maximum(g_heal - edge_floor * np.float32(0.85), np.float32(0.0)) / max(edge_floor * 0.9, 0.008),
            np.float32(0.0),
            np.float32(1.0),
        )
        fine_damp = np.clip(
            np.float32(1.0)
            - np.maximum(gf_heal - loc_gf_bar, np.float32(0.0)) / np.maximum(loc_gf_bar * np.float32(0.8), np.float32(0.015)),
            np.float32(0.0),
            np.float32(1.0),
        )
        alpha = rim_a * macro_damp * fine_damp * valid_s.astype(np.float32)
        active_h = healed & (alpha > np.float32(1.0e-6))
        if not active_h.any():
            return trans_healed

        w_heal = np.sqrt(np.maximum(np.float32(1.0) - alpha * alpha, np.float32(0.0)))
        res_final = w_heal[active_h, None] * res_heal[active_h] + alpha[active_h, None] * res_synth[active_h]
        d_out_act = base_heal[active_h] + res_final
        out = trans_healed if in_place else np.array(trans_healed, dtype=np.float32, copy=True)
        out[active_h] = np.power(np.float32(10.0), -np.clip(d_out_act, _DENS_MIN, _DENS_MAX))
        return out

    # Large-frame path (> 400K px): sample a global clean 48x48 donor pool from 256x256 windows
    # and run density filters only on 512x512 tiles that contain healed pixels.
    sw_win = min(256, h, w)
    ny_s = 4 if h >= w else 6
    nx_s = 6 if w >= h else 4
    sy_starts = np.unique(np.linspace(0, h - sw_win, ny_s, dtype=np.int32))
    sx_starts = np.unique(np.linspace(0, w - sw_win, nx_s, dtype=np.int32))

    sample_crops = []
    g_samples = []
    for cy0_i in sy_starts:
        cy0 = int(cy0_i)
        cy1 = cy0 + sw_win
        for cx0_i in sx_starts:
            cx0 = int(cx0_i)
            cx1 = cx0 + sw_win
            d_c = -np.log10(np.clip(trans_orig[cy0:cy1, cx0:cx1], 1.0e-5, 64.0)).astype(np.float32)
            base_c = _tent17x17_smooth(d_c)
            res_c = d_c - base_c
            g_c = _grad_max_2d(base_c)
            healed_c = (
                healed[cy0:cy1, cx0:cx1]
                if healed is not None
                else _diff_mask_crop(trans_orig[cy0:cy1, cx0:cx1], trans_healed[cy0:cy1, cx0:cx1])
            )
            bad_c = _box_mean_2d_local(healed_c.astype(np.float32), r=5) > 0.0
            g_int = g_c[16:-16:2, 16:-16:2] if sw_win > 64 else g_c[::2, ::2]
            g_samples.append(g_int.ravel())
            sample_crops.append((cy0, cy1, cx0, cx1, base_c, res_c, g_c, bad_c))

    edge_floor = max(float(np.percentile(np.concatenate(g_samples), 55.0)) * 2.4, 0.012)
    strict_donors: List[Tuple[int, int, float, float, np.ndarray]] = []
    base_donors: List[Tuple[int, int, float, float, np.ndarray]] = []
    trim = 16 if sw_win >= 112 else 0
    per_crop_cap = max(16, 640 // max(1, len(sample_crops)))
    for cy0, cy1, cx0, cx1, base_c, res_c, g_c, bad_c in sample_crops:
        edge_bad_c = _box_mean_2d_local((g_c > edge_floor).astype(np.float32), r=6) > 0.0
        b_cln = (~bad_c) & (~edge_bad_c)
        s1 = slice(trim, sw_win - trim) if trim else slice(None)
        luma_c = np.asarray(negpy_core.luminance(base_c), dtype=np.float32)[s1, s1]
        res_sub = res_c[s1, s1]
        b_sub = b_cln[s1, s1]
        if b_sub.any():
            base_donors.extend(
                _collect_donor_patches_block16(b_sub, res_sub, luma_c, off_y=cy0 + trim, off_x=cx0 + trim, max_tiles=per_crop_cap)
            )
            if has_halo:
                hc = _halo_crop_bool(halo_avoid, h, w, cy0 + trim, cy1 - trim, cx0 + trim, cx1 - trim)
                s_sub = b_sub & (~hc) if hc is not None else b_sub
                if s_sub.any():
                    strict_donors.extend(
                        _collect_donor_patches_block16(s_sub, res_sub, luma_c, off_y=cy0 + trim, off_x=cx0 + trim, max_tiles=per_crop_cap)
                    )
    del sample_crops

    raw_tiles = strict_donors if (has_halo and len(strict_donors) >= 8) else base_donors
    use_strict_halo = has_halo and len(strict_donors) >= 8
    if len(raw_tiles) < 8:
        return trans_healed

    r_stds = np.array([t[3] for t in raw_tiles], dtype=np.float32)
    if float(np.percentile(r_stds, 75.0)) < 0.0020:
        return trans_healed

    don_yx_arr = np.array([(p[0], p[1]) for p in raw_tiles], dtype=np.int32)
    don_d_arr = np.array([p[2] for p in raw_tiles], dtype=np.float32)
    don_rstd_arr = r_stds
    don_patches = [p[4] for p in raw_tiles]

    ys_g_arr = np.asarray(ys_g, dtype=np.int32)
    xs_g_arr = np.asarray(xs_g, dtype=np.int32)
    tile_core = 512
    pad_tight = 96  # Encloses every overlapping 48x48 synthesis cell plus its +-48 px clean-std window and r=20 filter reach
    base_seed = 1337 + h * 31 + w
    tile_updates: List[Tuple[int, int, int, int, np.ndarray, np.ndarray]] = []

    for ty0 in range(0, h, tile_core):
        ty1 = min(h, ty0 + tile_core)
        if dirty_boxes is not None:
            row_dirty = [b for b in dirty_boxes if b[1] < ty1 and ty0 < b[3]]
            if not row_dirty:
                continue
        else:
            row_dirty = None
        for tx0 in range(0, w, tile_core):
            tx1 = min(w, tx0 + tile_core)
            if row_dirty is not None and not any(b[0] < tx1 and tx0 < b[2] for b in row_dirty):
                continue
            if healed is not None:
                core_m = healed[ty0:ty1, tx0:tx1]
            else:
                core_m = _diff_mask_crop(trans_orig[ty0:ty1, tx0:tx1], trans_healed[ty0:ty1, tx0:tx1])
            if not core_m.any():
                continue

            # Crop to the tight active sub-box inside `[ty0:ty1, tx0:tx1]` while keeping the filter padding margin.
            rows_on = np.flatnonzero(core_m.any(axis=1))
            cols_on = np.flatnonzero(core_m.any(axis=0))
            aty0, aty1 = ty0 + int(rows_on[0]), ty0 + int(rows_on[-1]) + 1
            atx0, atx1 = tx0 + int(cols_on[0]), tx0 + int(cols_on[-1]) + 1

            ry0, ry1 = max(0, aty0 - pad_tight), min(h, aty1 + pad_tight)
            rx0, rx1 = max(0, atx0 - pad_tight), min(w, atx1 + pad_tight)
            rh, rw = ry1 - ry0, rx1 - rx0

            healed_roi = (
                healed[ry0:ry1, rx0:rx1]
                if healed is not None
                else _diff_mask_crop(trans_orig[ry0:ry1, rx0:rx1], trans_healed[ry0:ry1, rx0:rx1])
            )
            d_orig_r = -np.log10(np.clip(trans_orig[ry0:ry1, rx0:rx1], 1.0e-5, 64.0)).astype(np.float32)
            d_heal_r = -np.log10(np.clip(trans_healed[ry0:ry1, rx0:rx1], 1.0e-5, 64.0)).astype(np.float32)

            base_orig_r = _tent17x17_smooth(d_orig_r)
            base_heal_r = _tent17x17_smooth(d_heal_r)
            g5_orig_r = _gauss5x5_binomial(d_orig_r)
            g5_heal_r = _gauss5x5_binomial(d_heal_r)
            res_orig_r = d_orig_r - base_orig_r
            res_heal_r = d_heal_r - base_heal_r

            g_orig_r = _grad_max_2d(base_orig_r)
            g_heal_r = _grad_max_2d(base_heal_r)
            gf_orig_r = _grad_mean_2d(g5_orig_r)
            gf_heal_r = _grad_mean_2d(g5_heal_r)

            bad_r = _box_mean_2d_local(healed_roi.astype(np.float32), r=5) > 0.0
            edge_bad_r = _box_mean_2d_local((g_orig_r > edge_floor).astype(np.float32), r=6) > 0.0
            clean_r = (~bad_r) & (~edge_bad_r)
            if use_strict_halo:
                hc_r = _halo_crop_bool(halo_avoid, h, w, ry0, ry1, rx0, rx1)
                if hc_r is not None:
                    strict_r = clean_r & (~hc_r)
                    if int(strict_r.sum()) >= 128:
                        clean_r = strict_r

            luma_heal_r = np.asarray(negpy_core.luminance(base_heal_r), dtype=np.float32)
            cln_f = np.ascontiguousarray(clean_r, dtype=np.float32)
            res_sq_cln = np.ascontiguousarray((res_orig_r * res_orig_r).mean(axis=2) * cln_f, dtype=np.float32)
            win_std = min(144, rh, rw)
            if win_std >= 3:
                c_map = np.asarray(negpy_core.box_filter(cln_f, (win_std, win_std), True, negpy_core.BORDER_REPLICATE), dtype=np.float32)
                s_map = np.asarray(
                    negpy_core.box_filter(res_sq_cln, (win_std, win_std), True, negpy_core.BORDER_REPLICATE), dtype=np.float32
                )
                min_frac = float(128.0 / max(1, win_std * win_std))
                rstd_map = np.where(c_map >= min_frac, np.sqrt(np.maximum(s_map / np.maximum(c_map, 1.0e-6), 0.0)), np.float32(-1.0))
            else:
                rstd_map = np.full((rh, rw), -1.0, dtype=np.float32)
            synth_num_r = np.zeros((rh, rw, 3), dtype=np.float32)
            synth_w2_r = np.zeros((rh, rw), dtype=np.float32)

            # Evaluate every global S=24 synthesis cell overlapping [aty0:aty1, atx0:atx1].
            gy_sub = ys_g_arr[(ys_g_arr + B > aty0) & (ys_g_arr < aty1)]
            gx_sub = xs_g_arr[(xs_g_arr + B > atx0) & (xs_g_arr < atx1)]
            for gy0_i in gy_sub:
                gy0 = int(gy0_i)
                ly0 = gy0 - ry0
                cy_mid = min(rh - 1, max(0, ly0 + 24))
                for gx0_i in gx_sub:
                    gx0 = int(gx0_i)
                    lx0 = gx0 - rx0
                    if not healed_roi[ly0 : ly0 + B, lx0 : lx0 + B].any():
                        continue
                    tgt_d = float(luma_heal_r[ly0 + 16 : ly0 + 32, lx0 + 16 : lx0 + 32].mean())
                    tgt_rstd = float(rstd_map[cy_mid, min(rw - 1, max(0, lx0 + 24))])
                    dist2 = (don_yx_arr[:, 0] - gy0) ** 2 + (don_yx_arr[:, 1] - gx0) ** 2
                    ddiff = np.abs(don_d_arr - tgt_d)
                    sdiff = np.abs(don_rstd_arr - tgt_rstd) * np.float32(12.0) if tgt_rstd >= 0.0 else np.float32(0.0)
                    cost = (
                        ddiff * np.float32(5.5)
                        + sdiff
                        + np.sqrt(dist2.astype(np.float32)) * np.float32(1.0 / 320.0)
                        + np.where(dist2 < 36 * 36, np.float32(10.0), np.float32(0.0))
                    )
                    n_cost = len(cost)
                    k_top = min(8, n_cost)
                    top_k = np.argpartition(cost, k_top - 1)[:k_top] if n_cost > k_top else np.arange(n_cost)
                    # Per-global-cell deterministic SplitMix32 hash guarantees seam-free overlap with zero RNG object overhead.
                    h32 = (base_seed ^ (gy0 * 131071 + gx0 * 524287)) & 0xFFFFFFFF
                    h32 = ((h32 ^ (h32 >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
                    h32 = ((h32 ^ (h32 >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
                    h32 = (h32 ^ (h32 >> 16)) & 0xFFFFFFFF
                    pick = int(top_k[int(h32 % len(top_k))])
                    patch = don_patches[pick]
                    if ((h32 >> 17) & 1) == 1:
                        patch = patch[::-1, ::-1]
                    synth_num_r[ly0 : ly0 + B, lx0 : lx0 + B] += patch * w2[:, :, None]
                    synth_w2_r[ly0 : ly0 + B, lx0 : lx0 + B] += w2_sq

            cy_s = slice(aty0 - ry0, aty1 - ry0)
            cx_s = slice(atx0 - rx0, atx1 - rx0)
            core_healed = healed_roi[cy_s, cx_s]
            core_w2 = synth_w2_r[cy_s, cx_s]
            valid_c = core_healed & (core_w2 > 1.0e-6)
            if not valid_c.any():
                continue

            loc_gf_bar_r = np.maximum(_box_mean_2d_local(gf_orig_r, r=20) * np.float32(2.8), np.float32(0.042))
            dt_r = negpy_core.distance_transform(np.ascontiguousarray(np.pad(healed_roi.astype(np.uint8), 1)), 2, 3)[1:-1, 1:-1]

            rim_c = np.clip(
                (np.asarray(dt_r[cy_s, cx_s], dtype=np.float32) - np.float32(0.15)) / np.float32(1.05), np.float32(0.0), np.float32(1.0)
            )
            macro_c = np.clip(
                np.float32(1.0)
                - np.maximum(g_heal_r[cy_s, cx_s] - edge_floor * np.float32(0.85), np.float32(0.0)) / max(edge_floor * 0.9, 0.008),
                np.float32(0.0),
                np.float32(1.0),
            )
            loc_bar_c = loc_gf_bar_r[cy_s, cx_s]
            fine_c = np.clip(
                np.float32(1.0)
                - np.maximum(gf_heal_r[cy_s, cx_s] - loc_bar_c, np.float32(0.0))
                / np.maximum(loc_bar_c * np.float32(0.8), np.float32(0.015)),
                np.float32(0.0),
                np.float32(1.0),
            )
            alpha_grid = rim_c * macro_c * fine_c
            valid_c = valid_c & (alpha_grid > np.float32(1.0e-6))
            if not valid_c.any():
                continue
            alpha_c = alpha_grid[valid_c]
            w_heal_c = np.sqrt(np.maximum(np.float32(1.0) - alpha_c * alpha_c, np.float32(0.0)))

            res_synth_v = synth_num_r[cy_s, cx_s][valid_c] / np.sqrt(core_w2[valid_c])[:, None]
            res_heal_v = res_heal_r[cy_s, cx_s][valid_c]
            d_out_v = base_heal_r[cy_s, cx_s][valid_c] + w_heal_c[:, None] * res_heal_v + alpha_c[:, None] * res_synth_v
            new_rgb = np.power(np.float32(10.0), -np.clip(d_out_v, _DENS_MIN, _DENS_MAX))
            tile_updates.append((aty0, aty1, atx0, atx1, valid_c, new_rgb))

    if not tile_updates:
        return trans_healed
    out = trans_healed if in_place else np.array(trans_healed, dtype=np.float32, copy=True)
    for aty0, aty1, atx0, atx1, valid_c, new_rgb in tile_updates:
        out[aty0:aty1, atx0:atx1][valid_c] = new_rgb
    return out


def apply_ml_hair_heal(
    img: ImageBuffer,
    hair_masks: List[np.ndarray],
    *,
    refine_flow: bool = True,
    halo_avoid: Optional[np.ndarray] = None,
    on_pct: Optional[Callable[[int], None]] = None,
) -> ImageBuffer:
    """Heal ML-detected hairs, scratches, and wide clumps via multi-scale PatchMatch melding
    (with unhealed sibling-stroke and optical-scatter donor masking), local `128x128` Flow
    structure refinement, and 2D density-matched clean dye-cloud texture restoration."""
    masks = [hm for hm in hair_masks if hm is not None and hm.any()]
    if not masks:
        return img
    h, w = img.shape[:2]
    ref_h, ref_w = masks[0].shape[:2]
    union = np.zeros((ref_h, ref_w), dtype=np.uint8)
    for hm in masks:
        if hm.shape[:2] == (ref_h, ref_w):
            union |= (hm > 0).astype(np.uint8)
        else:
            r = negpy_core.resize_linear(np.ascontiguousarray(hm, dtype=np.float32), (ref_w, ref_h))
            union |= (np.asarray(r) > 0.5).astype(np.uint8)
    strokes = mask_to_heal_strokes(union, h, w)
    if not strokes:
        return img
    if on_pct is not None:
        on_pct(86)
    dirty_boxes: List[Tuple[int, int, int, int]] = []
    out_pm = _heal_ml_strokes(img, strokes, halo_avoid=halo_avoid, out_dirty_boxes=dirty_boxes)
    if refine_flow:
        if on_pct is not None:
            on_pct(93)
        flow_boxes: List[Tuple[int, int, int, int]] = []
        out_struct = apply_flow_structure_refiner(img, out_pm, dirty_boxes=dirty_boxes, in_place=True, out_dirty_boxes=flow_boxes)
        if flow_boxes:
            dirty_boxes = _merge_boxes(dirty_boxes + flow_boxes)
    else:
        out_struct = out_pm
    if on_pct is not None:
        on_pct(97)
    return transplant_clean_film_texture(img, out_struct, halo_avoid=halo_avoid, dirty_boxes=dirty_boxes, in_place=True)


def apply_ml_translucent_spot_unmix(
    img_orig: ImageBuffer,
    img_filled: ImageBuffer,
    score: Optional[np.ndarray],
    probs: Optional[Tuple],
    *,
    in_place: bool = False,
) -> ImageBuffer:
    """Subtract predicted Beer-Lambert optical density residuals `dd_rgb` on translucent specks
    (`score < 0.85`, `p_core < 0.48`), clamped within the local clean perimeter envelope."""
    if score is None or probs is None or len(probs) < 6 or probs[4] is None or probs[5] is None:
        return img_filled
    p_core = np.asarray(probs[4], dtype=np.float32)
    dd_det = np.asarray(probs[5], dtype=np.float32)
    if dd_det.ndim != 3 or dd_det.shape[2] != 3 or score.shape[:2] != p_core.shape[:2] or score.shape[:2] != dd_det.shape[:2]:
        return img_filled

    dd_mag = np.abs(dd_det).max(axis=2)
    w_trans = np.clip((np.float32(0.48) - p_core) * np.float32(1.0 / 0.30), np.float32(0.0), np.float32(1.0))
    w_act = np.clip((np.float32(0.85) - score) * np.float32(1.0 / 0.45), np.float32(0.0), np.float32(1.0))
    w_det = np.where((dd_mag >= np.float32(0.014)) & (dd_mag <= np.float32(0.24)), np.float32(0.65) * w_trans * w_act, np.float32(0.0))
    if not (w_det > np.float32(0.02)).any():
        return img_filled

    h, w = img_orig.shape[:2]
    dh, dw = score.shape[:2]
    shifts = (
        (-3, 0),
        (3, 0),
        (0, -3),
        (0, 3),
        (-8, 0),
        (8, 0),
        (0, -8),
        (0, 8),
        (-6, -6),
        (-6, 6),
        (6, -6),
        (6, 6),
    )

    if (dh, dw) != (h, w) and h * w > 4_000_000:
        act_det = np.ascontiguousarray((w_det > np.float32(0.015)).astype(np.uint8))
        n_cc, _lbls, stats, _ = negpy_core.connected_components_with_stats(act_det, 8)
        if n_cc > 1:
            sx = w / float(dw)
            sy = h / float(dh)
            pad_px = int(math.ceil(max(sx, sy) * 2.0)) + 2
            raw_boxes: List[Tuple[int, int, int, int]] = []
            for ci in range(1, n_cc):
                dx0, dy0, dbw, dbh, _ = [int(v) for v in stats[ci]]
                rx0 = max(0, int(math.floor((dx0 - 1) * sx)) - pad_px)
                ry0 = max(0, int(math.floor((dy0 - 1) * sy)) - pad_px)
                rx1 = min(w, int(math.ceil((dx0 + dbw + 1) * sx)) + pad_px)
                ry1 = min(h, int(math.ceil((dy0 + dbh + 1) * sy)) + pad_px)
                if rx1 > rx0 and ry1 > ry0:
                    raw_boxes.append((rx0, ry0, rx1, ry1))
            rois = _merge_boxes(raw_boxes)
            updates: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            for rx0, ry0, rx1, ry1 in rois:
                w_r = _resize_linear_roi_dm(w_det, h, w, ry0, ry1, rx0, rx1)
                sc_r = _resize_linear_roi_dm(score, h, w, ry0, ry1, rx0, rx1)
                w_r = np.where(sc_r < np.float32(0.85), w_r, np.float32(0.0))
                nz_r = w_r > np.float32(0.02)
                if not nz_r.any():
                    continue
                dd_r = _resize_linear_roi_dm(dd_det, h, w, ry0, ry1, rx0, rx1)
                lys, lxs = np.nonzero(nz_r)
                ys = lys + ry0
                xs = lxs + rx0
                d_orig = -np.log10(np.clip(img_orig[ys, xs], np.float32(1.0e-5), np.float32(64.0)))
                d_fill = -np.log10(np.clip(img_filled[ys, xs], np.float32(1.0e-5), np.float32(64.0)))
                t_hi = img_filled[ys, xs].copy()
                t_lo = t_hi.copy()
                for dy_s, dx_s in shifts:
                    ts = img_filled[np.clip(ys + dy_s, 0, h - 1), np.clip(xs + dx_s, 0, w - 1)]
                    np.maximum(t_hi, ts, out=t_hi)
                    np.minimum(t_lo, ts, out=t_lo)
                d_loc_min = -np.log10(np.clip(t_hi, np.float32(1.0e-5), np.float32(64.0)))
                d_loc_max = -np.log10(np.clip(t_lo, np.float32(1.0e-5), np.float32(64.0)))
                abs_delta = np.abs(d_orig - d_fill).max(axis=1)
                d_raw_unmix = d_orig - dd_r[lys, lxs]
                excess_out = np.maximum(np.float32(0.0), np.maximum(d_raw_unmix - d_loc_max, d_loc_min - d_raw_unmix)).max(axis=1)
                w_consist = np.clip((np.float32(0.045) - excess_out) * np.float32(1.0 / 0.025), np.float32(0.0), np.float32(1.0)) * np.clip(
                    (np.float32(0.21) - abs_delta) * np.float32(1.0 / 0.05), np.float32(0.0), np.float32(1.0)
                )
                d_unmix = np.clip(d_raw_unmix, d_loc_min - np.float32(0.025), d_loc_max + np.float32(0.025))
                wb_1d = w_r[lys, lxs] * w_consist
                act_u = wb_1d > np.float32(1.0e-5)
                if not act_u.any():
                    continue
                wb = wb_1d[act_u, None]
                d_fin = (np.float32(1.0) - wb) * d_fill[act_u] + wb * d_unmix[act_u]
                updates.append((ys[act_u], xs[act_u], np.power(np.float32(10.0), -np.clip(d_fin, _DENS_MIN, _DENS_MAX))))
            if not updates:
                return img_filled
            out = img_filled if in_place else np.array(img_filled, dtype=np.float32, copy=True)
            for ys, xs, vals in updates:
                out[ys, xs] = vals
            return out

    if (dh, dw) == (h, w):
        w_up = w_det
        dd_up = dd_det
    else:
        w_up = np.asarray(negpy_core.resize_linear(np.ascontiguousarray(w_det, dtype=np.float32), (w, h)), dtype=np.float32)
        dd_up = np.asarray(negpy_core.resize_linear(np.ascontiguousarray(dd_det, dtype=np.float32), (w, h)), dtype=np.float32)
        if score.shape[:2] != (h, w):
            sc_up = np.asarray(negpy_core.resize_linear(np.ascontiguousarray(score, dtype=np.float32), (w, h)), dtype=np.float32)
            w_up = np.where(sc_up < np.float32(0.85), w_up, np.float32(0.0))

    nz = w_up > np.float32(0.02)
    if not nz.any():
        return img_filled

    ys, xs = np.nonzero(nz)
    d_orig = -np.log10(np.clip(img_orig[ys, xs], np.float32(1.0e-5), np.float32(64.0)))
    d_fill = -np.log10(np.clip(img_filled[ys, xs], np.float32(1.0e-5), np.float32(64.0)))
    t_hi = img_filled[ys, xs].copy()
    t_lo = t_hi.copy()
    for dy_s, dx_s in shifts:
        ts = img_filled[np.clip(ys + dy_s, 0, h - 1), np.clip(xs + dx_s, 0, w - 1)]
        np.maximum(t_hi, ts, out=t_hi)
        np.minimum(t_lo, ts, out=t_lo)
    d_loc_min = -np.log10(np.clip(t_hi, np.float32(1.0e-5), np.float32(64.0)))
    d_loc_max = -np.log10(np.clip(t_lo, np.float32(1.0e-5), np.float32(64.0)))

    abs_delta = np.abs(d_orig - d_fill).max(axis=1)
    d_raw_unmix = d_orig - dd_up[ys, xs]
    excess_out = np.maximum(np.float32(0.0), np.maximum(d_raw_unmix - d_loc_max, d_loc_min - d_raw_unmix)).max(axis=1)
    w_consist = np.clip((np.float32(0.045) - excess_out) * np.float32(1.0 / 0.025), np.float32(0.0), np.float32(1.0)) * np.clip(
        (np.float32(0.21) - abs_delta) * np.float32(1.0 / 0.05), np.float32(0.0), np.float32(1.0)
    )
    d_unmix = np.clip(d_raw_unmix, d_loc_min - np.float32(0.025), d_loc_max + np.float32(0.025))
    wb_1d = w_up[ys, xs] * w_consist
    act_u = wb_1d > np.float32(1.0e-5)
    if not act_u.any():
        return img_filled
    wb = wb_1d[act_u, None]
    d_fin = (np.float32(1.0) - wb) * d_fill[act_u] + wb * d_unmix[act_u]
    new_vals_full = np.power(np.float32(10.0), -np.clip(d_fin, _DENS_MIN, _DENS_MAX))
    out = img_filled if in_place else np.array(img_filled, dtype=np.float32, copy=True)
    out[ys[act_u], xs[act_u]] = new_vals_full
    return out
