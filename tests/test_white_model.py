"""The ML AWB model's download and reads. The ONNX session is faked; nothing touches the network."""

import ctypes
import hashlib
import io
import os
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from negpy.kernel.system.paths import get_resource_path
from negpy.services.assets import white_model as wm
from negpy.services.assets.model_download import ModelDownloadError

DATA = b"weights" * 1000


@pytest.fixture(autouse=True)
def _sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(wm.APP_CONFIG, "cache_dir", str(tmp_path))
    monkeypatch.setattr(wm, "MODEL_BYTES", len(DATA))
    monkeypatch.setattr(wm, "MODEL_SHA256", hashlib.sha256(DATA).hexdigest())
    monkeypatch.setattr(wm, "_webgpu_disabled", False)
    monkeypatch.setattr(wm, "_gpu_enabled", True)
    model = wm.WhiteModel()
    monkeypatch.setattr(wm, "_MODEL", model)
    yield
    if model._idle is not None:
        model._idle.cancel()


class _Response(io.BytesIO):
    def __exit__(self, *a):
        return False


def _download(data, **kwargs):
    with patch.object(urllib.request, "urlopen", side_effect=lambda request, timeout=None: _Response(data)):
        wm.download_white_model(**kwargs)


class _Session:
    """Reads a fixed share of the light left in the picture, as a pass of the model does."""

    def __init__(self):
        self.runs = 0

    def run(self, _outputs, feed):
        self.runs += 1
        image = feed["image"]
        assert image.shape == (1, 3, 8, 8) and image.dtype == np.float32
        assert 0.0 <= image.min() and image.max() <= 1.0
        return [np.sqrt(image.mean(axis=(2, 3)))]


def _model(session=None):
    model = wm.WhiteModel()
    model._session = session or _Session()
    return model


def _picture(light=(1.0, 0.8, 0.5)):
    return np.broadcast_to(np.asarray(light, dtype=np.float32), (8, 8, 3)).copy()


def test_a_checked_download_makes_the_model_ready():
    assert not wm.white_model_ready() and wm.light_reader() is None
    seen = []

    _download(DATA, on_progress=lambda done, total: seen.append((done, total)))

    assert wm.white_model_ready() and wm.light_reader() is not None
    assert seen[-1] == (len(DATA), len(DATA))


@pytest.mark.parametrize("data", [DATA[:-1], b"x" * len(DATA)])
def test_a_short_or_changed_download_is_refused(data, tmp_path):
    with pytest.raises(ModelDownloadError):
        _download(data)

    assert not wm.white_model_ready()
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]


def test_a_cancelled_download_leaves_nothing(tmp_path):
    with pytest.raises(ModelDownloadError):
        _download(DATA, is_cancelled=lambda: True)

    assert not [p for p in tmp_path.rglob("*") if p.is_file()]


def test_the_passes_multiply_into_the_light():
    model = _model()

    light = model.read_light(_picture())

    assert light.sum() == pytest.approx(1.0)
    # Each pass takes the square root of what is left, so three leave an eighth root of the cast.
    want = np.array([1.0, 0.8, 0.5]) ** (1 - 0.5**3)
    assert light == pytest.approx(want / want.sum(), abs=1e-5)


def test_the_same_picture_is_read_once():
    session = _Session()
    model = _model(session)

    first, again = model.read_light(_picture()), model.read_light(_picture())
    model.read_light(_picture((0.5, 0.8, 1.0)))

    assert np.array_equal(first, again)
    assert session.runs == 2 * wm._PASSES


def test_a_command_makes_the_model_read_the_same_picture_again(monkeypatch):
    session = _Session()
    model = _model(session)
    monkeypatch.setattr(wm, "_MODEL", model)
    first, runs, count = model.read_light(_picture()), session.runs, wm.white_model_runs()

    wm.run_white_model_again()

    assert model.read_light(_picture()) == pytest.approx(first)
    assert session.runs == 2 * runs and wm.white_model_runs() == count + 1


def test_photos_are_read_at_the_same_time_on_one_session(monkeypatch):
    """A roll's strip pictures waited for each other here, which took most of their time."""
    import onnxruntime

    both = threading.Barrier(2, timeout=10)

    class _Together(_Session):
        def run(self, *args):
            both.wait()  # breaks unless the other photo is being read too
            return super().run(*args)

    loads = []
    monkeypatch.setattr(onnxruntime, "InferenceSession", lambda path, **_: loads.append(path) or _Together())
    model = wm.WhiteModel()

    with ThreadPoolExecutor(2) as pool:
        lights = list(pool.map(model.read_light, [_picture(), _picture((0.5, 0.8, 1.0))]))
    model._idle.cancel()

    assert len(loads) == 1
    assert lights[0][0] > lights[0][2] and lights[1][0] < lights[1][2]


def test_a_light_that_settled_skips_the_last_pass():
    """Two passes leave a quarter root of a cast: under a degree here, so the third would not show."""
    session = _Session()
    cast = (1.0, 0.95, 0.92)

    light = _model(session).read_light(_picture(cast))

    assert session.runs == 2
    want = np.array(cast) ** (1 - 0.5**2)
    assert light == pytest.approx(want / want.sum(), abs=1e-5)


def test_a_warm_model_is_loaded_before_the_first_read(monkeypatch):
    import onnxruntime

    loads = []
    monkeypatch.setattr(onnxruntime, "InferenceSession", lambda path, **_: loads.append(path) or _Session())
    model = wm.WhiteModel()

    model.warm()
    for thread in [t for t in threading.enumerate() if t.name == "white-model"]:
        thread.join(10)
    assert len(loads) == 1 and model._idle is not None

    model.read_light(_picture())
    model.warm()
    assert len(loads) == 1
    model._idle.cancel()


def test_a_warm_up_that_fails_leaves_the_read_to_report_it(monkeypatch):
    import onnxruntime

    monkeypatch.setattr(onnxruntime, "InferenceSession", MagicMock(side_effect=RuntimeError("bad file")))
    model = wm.WhiteModel()

    model._warm()

    assert model._session is None and model._idle is None
    assert model.read_light(_picture()) is None


def test_onnx_runtime_usage_reports_are_off_before_it_loads():
    code = "import os, sys; from negpy.services.assets import white_model; print(os.environ.get('ORT_DISABLE_TELEMETRY'), 'onnxruntime' in sys.modules)"
    env = {name: value for name, value in os.environ.items() if name != "ORT_DISABLE_TELEMETRY"}

    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)

    assert done.stdout.split() == ["1", "False"]


def test_a_model_that_fails_gives_no_light():
    class _Broken:
        def run(self, *_):
            raise RuntimeError("bad file")

    assert _model(_Broken()).read_light(_picture()) is None


def test_an_idle_model_leaves_memory(monkeypatch):
    model = _model()
    model.read_light(_picture())
    assert model._session is not None and model._idle is not None

    model._idle.cancel()
    model._release()

    assert model._session is None


def test_the_license_ships_with_the_app():
    text = Path(get_resource_path(wm.MODEL_LICENSE)).read_text(encoding="utf-8")

    assert text.startswith("# DINOv3 License")


def test_the_shader_cache_stores_and_reads_compiled_blobs(tmp_path):
    key = ctypes.create_string_buffer(b"pipeline-key-1", 14)
    blob = b"compiled-metal-shader-binary"
    src = ctypes.create_string_buffer(blob, len(blob))

    assert wm._dawn_load(ctypes.addressof(key), 14, 0, 0, 0) == 0
    assert wm._dawn_load(0, 0, 0, 0, 0) == 0
    wm._dawn_store(0, 0, ctypes.addressof(src), len(blob), 0)

    wm._dawn_store(ctypes.addressof(key), 14, ctypes.addressof(src), len(blob), 0)

    files = list((tmp_path / "white_model" / "shaders").iterdir())
    assert len(files) == 1 and not files[0].name.endswith(".part")
    assert wm._dawn_load(ctypes.addressof(key), 14, 0, 0, 0) == len(blob)

    wrong = ctypes.create_string_buffer(len(blob) - 1)
    assert wm._dawn_load(ctypes.addressof(key), 14, ctypes.addressof(wrong), len(wrong), 0) == 0

    dst = ctypes.create_string_buffer(len(blob))
    assert wm._dawn_load(ctypes.addressof(key), 14, ctypes.addressof(dst), len(dst), 0) == len(blob)
    assert dst.raw == blob

    # Oversized 64-bit lengths (including 0xFFFFFFFF -> -1 in 32-bit c_int) are rejected safely.
    for bad in (wm._MAX_SHADER_KEY_BYTES + 1, 0xFFFFFFFF, 1 << 33):
        assert wm._dawn_load(ctypes.addressof(key), bad, 0, 0, None) == 0
        wm._dawn_store(ctypes.addressof(key), bad, ctypes.addressof(src), len(blob), None)
    for bad in (wm._MAX_SHADER_BLOB_BYTES + 1, 0xFFFFFFFF, 1 << 33):
        assert wm._dawn_load(ctypes.addressof(key), 14, ctypes.addressof(dst), bad, None) == 0
        wm._dawn_store(ctypes.addressof(key), 14, ctypes.addressof(src), bad, None)


def test_session_options_bound_cpu_threads_and_attach_the_shader_cache():
    class _FakeOptions:
        def __init__(self):
            self.intra_op_num_threads = 0
            self.inter_op_num_threads = 0
            self.entries = {}

        def add_session_config_entry(self, key, value):
            self.entries[key] = value

    class _FakeOrt:
        SessionOptions = _FakeOptions

    cpu_opts = wm._session_options(_FakeOrt, use_webgpu=False)
    assert cpu_opts.intra_op_num_threads == wm._cpu_threads()
    assert cpu_opts.inter_op_num_threads == 1
    assert cpu_opts.entries == {"session.intra_op.allow_spinning": "0"}

    gpu_opts = wm._session_options(_FakeOrt, use_webgpu=True)
    assert gpu_opts.entries["ep.webgpuexecutionprovider.dawnCacheInterface"] == str(ctypes.addressof(wm._DAWN_CACHE))
    assert gpu_opts.entries["ep.webgpuexecutionprovider.preserveDevice"] == "1"


def test_gpu_reads_run_one_pass_at_a_time(monkeypatch):
    import onnxruntime

    lock = threading.Lock()
    in_flight = 0
    peak = 0

    class _GpuSession(_Session):
        def get_providers(self):
            return ["WebGpuExecutionProvider", "CPUExecutionProvider"]

        def run(self, *args):
            nonlocal in_flight, peak
            with lock:
                in_flight += 1
                peak = max(peak, in_flight)
            time.sleep(0.01)
            try:
                return super().run(*args)
            finally:
                with lock:
                    in_flight -= 1

    seen_providers = []
    monkeypatch.setattr(wm, "_webgpu_provider", "WebGpuExecutionProvider")
    monkeypatch.setattr(
        onnxruntime,
        "InferenceSession",
        lambda _path, **kw: seen_providers.append(kw.get("providers")) or _GpuSession(),
    )
    model = wm.WhiteModel()

    with ThreadPoolExecutor(3) as pool:
        lights = list(pool.map(model.read_light, [_picture(), _picture((0.5, 0.8, 1.0)), _picture((0.7, 1.0, 0.6))]))
    model._idle.cancel()

    assert seen_providers == [["WebGpuExecutionProvider", "CPUExecutionProvider"]]
    assert peak == 1 and len(lights) == 3

    monkeypatch.setattr(wm.APP_CONFIG, "use_gpu", False)
    assert wm._ensure_webgpu_provider(onnxruntime) is None


def test_downloading_the_model_builds_the_gpu_shader_cache(monkeypatch):
    import onnxruntime

    shapes = []

    class _GpuSession:
        def get_providers(self):
            return ["WebGpuExecutionProvider", "CPUExecutionProvider"]

        def run(self, _outputs, feed):
            shapes.append(feed["image"].shape)
            return [np.ones((1, 3), dtype=np.float32)]

    model = wm.WhiteModel()
    monkeypatch.setattr(wm, "_MODEL", model)
    monkeypatch.setattr(wm, "_webgpu_provider", "WebGpuExecutionProvider")
    monkeypatch.setattr(onnxruntime, "InferenceSession", lambda _path, **_kw: _GpuSession())

    _download(DATA)
    if model._idle is not None:
        model._idle.cancel()

    assert shapes == [(1, 3, wm.SCENE_SIZE, wm.SCENE_SIZE)]
    assert len(model._lights) == 0
    assert wm.white_model_runs() == 1


def test_gpu_preference_switches_between_gpu_and_cpu(monkeypatch):
    import onnxruntime

    class _GpuSession(_Session):
        def get_providers(self):
            return ["WebGpuExecutionProvider", "CPUExecutionProvider"]

    class _CpuSession(_Session):
        def get_providers(self):
            return ["CPUExecutionProvider"]

    seen = []
    monkeypatch.setattr(wm, "_webgpu_provider", "WebGpuExecutionProvider")
    monkeypatch.setattr(
        onnxruntime,
        "InferenceSession",
        lambda _p, **kw: seen.append(kw["providers"]) or (_GpuSession() if "WebGpuExecutionProvider" in kw["providers"] else _CpuSession()),
    )

    wm._MODEL.read_light(_picture())
    assert wm._MODEL._on_gpu

    wm.set_white_model_gpu_enabled(False)
    assert wm._MODEL._session is None
    wm._MODEL.read_light(_picture((0.5, 0.8, 1.0)))
    assert not wm._MODEL._on_gpu

    wm.set_white_model_gpu_enabled(True)
    assert wm._MODEL._session is None
    assert seen == [["WebGpuExecutionProvider", "CPUExecutionProvider"], ["CPUExecutionProvider"]]


def test_a_gpu_run_failure_retries_on_cpu_and_stays_there(monkeypatch):
    import onnxruntime

    class _LostGpuSession:
        def get_providers(self):
            return ["WebGpuExecutionProvider", "CPUExecutionProvider"]

        def run(self, *_args):
            raise RuntimeError("WebGPU device lost")

    class _CpuSession(_Session):
        def get_providers(self):
            return ["CPUExecutionProvider"]

    seen = []
    monkeypatch.setattr(wm, "_webgpu_provider", "WebGpuExecutionProvider")
    monkeypatch.setattr(
        onnxruntime,
        "InferenceSession",
        lambda _p, **kw: (
            seen.append(kw["providers"]) or (_LostGpuSession() if "WebGpuExecutionProvider" in kw["providers"] else _CpuSession())
        ),
    )
    model = wm.WhiteModel()

    light = model.read_light(_picture())
    second = model.read_light(_picture((0.5, 0.8, 1.0)))
    if model._idle is not None:
        model._idle.cancel()

    assert light is not None and second is not None
    assert not model._on_gpu
    assert seen == [["WebGpuExecutionProvider", "CPUExecutionProvider"], ["CPUExecutionProvider"]]


def test_an_idle_timer_does_not_drop_an_in_flight_session():
    model = _model()
    session, _ = model._begin_run()
    try:
        model._release()
        assert model._session is session
    finally:
        model._end_run()
    assert model._idle is not None
    model._idle.cancel()
    model._release()
    assert model._session is None


def test_cpu_fallback_disables_webgpu_for_later_loads(monkeypatch):
    import onnxruntime

    class _CpuFallbackSession(_Session):
        def get_providers(self):
            return ["CPUExecutionProvider"]

    seen_providers = []
    monkeypatch.setattr(wm, "_webgpu_provider", "WebGpuExecutionProvider")
    monkeypatch.setattr(
        onnxruntime,
        "InferenceSession",
        lambda _path, **kw: seen_providers.append(kw.get("providers")) or _CpuFallbackSession(),
    )
    model = wm.WhiteModel()

    model.read_light(_picture())
    assert not model._on_gpu
    model._idle.cancel()
    model._release()

    model.read_light(_picture((0.5, 0.8, 1.0)))
    model._idle.cancel()
    assert seen_providers == [["WebGpuExecutionProvider", "CPUExecutionProvider"], ["CPUExecutionProvider"]]


def _minimal_relu_add_onnx() -> bytes:
    def varint(n: int) -> bytes:
        out = bytearray()
        while True:
            b = n & 0x7F
            n >>= 7
            if n:
                out.append(b | 0x80)
            else:
                out.append(b)
                return bytes(out)

    def field_bytes(num: int, data: bytes) -> bytes:
        return varint((num << 3) | 2) + varint(len(data)) + data

    def field_varint(num: int, val: int) -> bytes:
        return varint((num << 3) | 0) + varint(val)

    def value_info(name: str, dims: list[int]) -> bytes:
        shape = b"".join(field_bytes(1, field_varint(1, d)) for d in dims)
        tensor = field_varint(1, 1) + field_bytes(2, shape)
        return field_bytes(1, name.encode()) + field_bytes(2, field_bytes(1, tensor))

    node1 = field_bytes(1, b"image") + field_bytes(2, b"h") + field_bytes(4, b"Relu")
    node2 = field_bytes(1, b"h") + field_bytes(1, b"image") + field_bytes(2, b"light") + field_bytes(4, b"Add")
    graph = (
        field_bytes(1, node1)
        + field_bytes(1, node2)
        + field_bytes(2, b"g")
        + field_bytes(11, value_info("image", [1, 3, 8, 8]))
        + field_bytes(12, value_info("light", [1, 3, 8, 8]))
    )
    return field_varint(1, 8) + field_bytes(7, graph) + field_bytes(8, field_varint(2, 18))


def test_webgpu_persists_compiled_shaders_across_processes(tmp_path):
    pytest.importorskip("onnxruntime_ep_webgpu")
    model_file = tmp_path / "tiny.onnx"
    model_file.write_bytes(_minimal_relu_add_onnx())
    script = (
        "import os, sys, numpy as np, onnxruntime as ort; "
        "from negpy.services.assets import white_model as wm; "
        "wm.APP_CONFIG.cache_dir = sys.argv[1]; "
        "gpu = wm._ensure_webgpu_provider(ort); "
        "opts = wm._session_options(ort, gpu is not None); "
        "sess = ort.InferenceSession(sys.argv[2], sess_options=opts, providers=[gpu, 'CPUExecutionProvider']); "
        "sess.run(None, {'image': np.ones((1, 3, 8, 8), dtype=np.float32)}); "
        "print('WebGpuExecutionProvider' in sess.get_providers())"
    )
    first = subprocess.run([sys.executable, "-c", script, str(tmp_path), str(model_file)], capture_output=True, text=True, check=True)
    if first.stdout.strip() != "True":
        pytest.skip("No hardware WebGPU adapter available in this environment")

    shaders_dir = tmp_path / "white_model" / "shaders"
    before = {p.name: p.stat().st_mtime_ns for p in shaders_dir.iterdir()}
    assert before

    second = subprocess.run([sys.executable, "-c", script, str(tmp_path), str(model_file)], capture_output=True, text=True, check=True)
    assert second.stdout.strip() == "True"
    after = {p.name: p.stat().st_mtime_ns for p in shaders_dir.iterdir()}
    assert after == before
