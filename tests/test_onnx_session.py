"""Shared ONNX Runtime WebGPU/CPU sessions, Dawn shader cache, and Auto Orient inference."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
import subprocess
import sys
import threading
import time
from unittest.mock import MagicMock

import numpy as np
from photo_upright import MODELS
import pytest

from conftest import FakeRepo
from negpy.desktop import headless, main
from negpy.desktop.session import DesktopSessionManager
from negpy.domain.models import WorkspaceConfig
from negpy.features.geometry import orient
from negpy.features.process.models import ProcessMode
from negpy.infrastructure.storage.repository import StorageRepository
from negpy.kernel.system.override import OverrideConfig
from negpy.services.assets import onnx_session as ox
from negpy.services.assets import orient_model as om


@pytest.fixture(autouse=True)
def _sandbox_onnx(tmp_path, monkeypatch):
    monkeypatch.setattr(ox.APP_CONFIG, "cache_dir", str(tmp_path / "cache"))
    monkeypatch.setattr(ox.APP_CONFIG, "use_gpu", True)
    monkeypatch.setattr(ox.APP_CONFIG, "orient_model", "full")
    monkeypatch.setattr(ox, "_webgpu_disabled", False)
    monkeypatch.setattr(ox, "_gpu_enabled", True)
    session = ox.OnnxSession("Auto Orient", cpu_threads=2)
    monkeypatch.setattr(om, "_SESSION", session)
    yield
    session.cancel_idle()


class _OrientFakeSession:
    def __init__(self, logits: np.ndarray | None = None) -> None:
        self.calls: list[tuple[int, ...]] = []
        self._logits = (
            np.asarray(
                [[4.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 4.0], [0.0, 0.0, 4.0, 0.0], [0.0, 4.0, 0.0, 0.0]],
                dtype=np.float32,
            )
            if logits is None
            else logits
        )

    def run(self, _outputs, feed):
        batch = feed["pixel_values"]
        self.calls.append(batch.shape)
        return [self._logits[: batch.shape[0]]]


def test_onnx_runtime_usage_reports_are_off_before_it_loads() -> None:
    code = (
        "import os, sys; from negpy.services.assets import orient_model; "
        "print(os.environ.get('ORT_DISABLE_TELEMETRY'), 'onnxruntime' in sys.modules)"
    )
    env = {name: value for name, value in __import__("os").environ.items() if name != "ORT_DISABLE_TELEMETRY"}

    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)

    assert done.stdout.split() == ["1", "False"]


def test_the_shader_cache_stores_and_reads_compiled_blobs(tmp_path) -> None:
    key = ctypes.create_string_buffer(b"pipeline-key-1", 14)
    blob = b"compiled-metal-shader-binary"
    src = ctypes.create_string_buffer(blob, len(blob))

    assert ox._dawn_load(ctypes.addressof(key), 14, 0, 0, 0) == 0
    assert ox._dawn_load(0, 0, 0, 0, 0) == 0
    ox._dawn_store(0, 0, ctypes.addressof(src), len(blob), 0)

    ox._dawn_store(ctypes.addressof(key), 14, ctypes.addressof(src), len(blob), 0)

    files = list((tmp_path / "cache" / "onnx_shaders").iterdir())
    assert len(files) == 1 and not files[0].name.endswith(".part")
    assert ox._dawn_load(ctypes.addressof(key), 14, 0, 0, 0) == len(blob)

    wrong = ctypes.create_string_buffer(len(blob) - 1)
    assert ox._dawn_load(ctypes.addressof(key), 14, ctypes.addressof(wrong), len(wrong), 0) == 0

    dst = ctypes.create_string_buffer(len(blob))
    assert ox._dawn_load(ctypes.addressof(key), 14, ctypes.addressof(dst), len(dst), 0) == len(blob)
    assert dst.raw == blob

    for bad in (ox._MAX_SHADER_KEY_BYTES + 1, 0xFFFFFFFF, 1 << 33):
        assert ox._dawn_load(ctypes.addressof(key), bad, 0, 0, None) == 0
        ox._dawn_store(ctypes.addressof(key), bad, ctypes.addressof(src), len(blob), None)
    for bad in (ox._MAX_SHADER_BLOB_BYTES + 1, 0xFFFFFFFF, 1 << 33):
        assert ox._dawn_load(ctypes.addressof(key), 14, ctypes.addressof(dst), bad, None) == 0
        ox._dawn_store(ctypes.addressof(key), 14, ctypes.addressof(src), bad, None)


def test_session_options_bound_cpu_threads_and_attach_the_shader_cache() -> None:
    class _FakeOptions:
        def __init__(self) -> None:
            self.intra_op_num_threads = 0
            self.inter_op_num_threads = 0
            self.entries: dict[str, str] = {}

        def add_session_config_entry(self, key: str, value: str) -> None:
            self.entries[key] = value

    class _FakeOrt:
        SessionOptions = _FakeOptions

    cpu_opts = ox._session_options(_FakeOrt, use_webgpu=False, cpu_threads=2)
    assert cpu_opts.intra_op_num_threads == 2
    assert cpu_opts.inter_op_num_threads == 1
    assert cpu_opts.entries == {"session.intra_op.allow_spinning": "0"}

    default_opts = ox._session_options(_FakeOrt, use_webgpu=False)
    assert default_opts.intra_op_num_threads == ox._default_cpu_threads()

    gpu_opts = ox._session_options(_FakeOrt, use_webgpu=True, cpu_threads=2)
    assert gpu_opts.entries["ep.webgpuexecutionprovider.dawnCacheInterface"] == str(ctypes.addressof(ox._DAWN_CACHE))
    assert gpu_opts.entries["ep.webgpuexecutionprovider.preserveDevice"] == "1"


def test_auto_orient_scales_logits_by_each_models_temperature_and_reloads_on_model_switch(monkeypatch, tmp_path) -> None:
    import onnxruntime

    loaded_paths: list[str] = []
    raw_logits = _OrientFakeSession()._logits
    monkeypatch.setattr(ox, "_webgpu_provider", "")
    monkeypatch.setattr(
        onnxruntime,
        "InferenceSession",
        lambda path, **_kw: loaded_paths.append(path) or _OrientFakeSession(raw_logits),
    )

    batch = np.zeros(om._ORIENT_BATCH_SHAPE, dtype=np.float32)
    full_path = om.orient_model_path("full")
    lite_path = om.orient_model_path("lite")

    full_out = om.run_orient_logits(batch, model="full", path=full_path)
    assert full_out == pytest.approx(raw_logits / MODELS["full"].temperature)

    lite_out = om.run_orient_logits(batch, model="lite", path=lite_path)
    assert lite_out == pytest.approx(raw_logits / MODELS["lite"].temperature)
    assert loaded_paths == [full_path, lite_path]

    # predict_upright_linear uses orient_model.run_orient_logits by default when run_logits is omitted.
    rng = np.random.default_rng(3)
    neg = rng.uniform(0.1, 0.9, (96, 128, 3)).astype(np.float32)
    monkeypatch.setattr(orient.APP_CONFIG, "orient_model", "full")
    pred = orient.predict_upright_linear(neg, WorkspaceConfig().geometry, ProcessMode.C41.value)
    assert not pred.unsure and pred.turns_ccw == 0


def test_downloading_an_orient_model_builds_its_gpu_shader_cache(monkeypatch) -> None:
    import onnxruntime

    shapes: list[tuple[int, ...]] = []

    class _GpuSession(_OrientFakeSession):
        def get_providers(self):
            return ["WebGpuExecutionProvider", "CPUExecutionProvider"]

        def run(self, _outputs, feed):
            shapes.append(feed["pixel_values"].shape)
            return super().run(_outputs, feed)

    monkeypatch.setattr(ox, "_webgpu_provider", "WebGpuExecutionProvider")
    monkeypatch.setattr(onnxruntime, "InferenceSession", lambda _path, **_kw: _GpuSession())
    monkeypatch.setattr(om, "download_file", lambda _url, dest, _on_bytes, _cancelled, _sha: open(dest, "wb").close())

    om.download_orient_model("full")

    assert shapes == [om._ORIENT_BATCH_SHAPE]


def test_cpu_runs_share_one_session_concurrently_while_gpu_runs_serialize(monkeypatch) -> None:
    import onnxruntime

    batch = np.zeros((4, 6, 8, 8), dtype=np.float32)

    # CPU: two frames run at the same time on one loaded session.
    both = threading.Barrier(2, timeout=5)

    class _CpuTogether(_OrientFakeSession):
        def get_providers(self):
            return ["CPUExecutionProvider"]

        def run(self, _outputs, feed):
            both.wait()
            return super().run(_outputs, feed)

    loads: list[str] = []
    monkeypatch.setattr(ox, "_webgpu_provider", "")
    monkeypatch.setattr(onnxruntime, "InferenceSession", lambda path, **_kw: loads.append(path) or _CpuTogether())
    cpu_session = ox.OnnxSession("Auto Orient", cpu_threads=2)
    try:
        with ThreadPoolExecutor(2) as pool:
            out = list(pool.map(lambda _: cpu_session.run("m.onnx", {"pixel_values": batch}), range(2)))
        assert len(loads) == 1 and len(out) == 2
    finally:
        cpu_session.cancel_idle()

    # GPU: passes serialize across all OnnxSession instances in the process.
    lock = threading.Lock()
    in_flight = 0
    peak = 0

    class _GpuSerial(_OrientFakeSession):
        def get_providers(self):
            return ["WebGpuExecutionProvider", "CPUExecutionProvider"]

        def run(self, _outputs, feed):
            nonlocal in_flight, peak
            with lock:
                in_flight += 1
                peak = max(peak, in_flight)
            time.sleep(0.01)
            try:
                return super().run(_outputs, feed)
            finally:
                with lock:
                    in_flight -= 1

    monkeypatch.setattr(ox, "_webgpu_provider", "WebGpuExecutionProvider")
    monkeypatch.setattr(onnxruntime, "InferenceSession", lambda _path, **_kw: _GpuSerial())
    s1 = ox.OnnxSession("Auto Orient", cpu_threads=2)
    s2 = ox.OnnxSession("Other Model", cpu_threads=2)
    try:
        with ThreadPoolExecutor(3) as pool:
            futures = [pool.submit(s.run, "m.onnx", {"pixel_values": batch}) for s in (s1, s2, s1)]
            for f in futures:
                f.result()
        assert peak == 1
    finally:
        s1.cancel_idle()
        s2.cancel_idle()


def test_gpu_preference_switches_sessions_between_gpu_and_cpu(monkeypatch, tmp_path) -> None:
    import onnxruntime

    class _GpuSession(_OrientFakeSession):
        def get_providers(self):
            return ["WebGpuExecutionProvider", "CPUExecutionProvider"]

    class _CpuSession(_OrientFakeSession):
        def get_providers(self):
            return ["CPUExecutionProvider"]

    seen: list[list[str]] = []
    monkeypatch.setattr(ox, "_webgpu_provider", "WebGpuExecutionProvider")
    monkeypatch.setattr(
        onnxruntime,
        "InferenceSession",
        lambda _p, **kw: seen.append(kw["providers"]) or (_GpuSession() if "WebGpuExecutionProvider" in kw["providers"] else _CpuSession()),
    )

    batch = np.zeros((4, 6, 8, 8), dtype=np.float32)
    om.run_orient_logits(batch, model="full", path="full.onnx")
    assert om._SESSION._loaded is not None and om._SESSION._loaded.on_gpu

    mgr = DesktopSessionManager(FakeRepo(gpu_enabled=False))
    assert not mgr.state.gpu_enabled
    assert om._SESSION._loaded is None

    om.run_orient_logits(batch, model="full", path="full.onnx")
    assert om._SESSION._loaded is not None and not om._SESSION._loaded.on_gpu

    mgr.set_gpu_enabled(True)
    assert om._SESSION._loaded is None
    assert seen == [["WebGpuExecutionProvider", "CPUExecutionProvider"], ["CPUExecutionProvider"]]

    # Headless --render also applies the saved gpu_enabled preference.
    for key in ("edits_db_path", "settings_db_path"):
        monkeypatch.setattr(main.APP_CONFIG, key, str(tmp_path / f"{key}.db"))
    repo = StorageRepository(main.APP_CONFIG.edits_db_path, main.APP_CONFIG.settings_db_path)
    repo.initialize()
    repo.save_global_setting("gpu_enabled", False)
    monkeypatch.setattr("PyQt6.QtCore.QCoreApplication", MagicMock())
    seen_headless: list[bool] = []
    monkeypatch.setattr(headless, "run_render", lambda _launch: seen_headless.append(ox._gpu_enabled) or 0)
    assert main._run_headless_render(None, OverrideConfig()) == 0
    assert seen_headless == [False]


def test_gpu_failures_fall_back_to_cpu_and_idle_timers_spare_in_flight_runs(monkeypatch) -> None:
    import onnxruntime

    class _LostGpuSession:
        def get_providers(self):
            return ["WebGpuExecutionProvider", "CPUExecutionProvider"]

        def run(self, *_args):
            raise RuntimeError("WebGPU device lost")

    class _CpuSession(_OrientFakeSession):
        def get_providers(self):
            return ["CPUExecutionProvider"]

    seen: list[list[str]] = []
    monkeypatch.setattr(ox, "_webgpu_provider", "WebGpuExecutionProvider")
    monkeypatch.setattr(
        onnxruntime,
        "InferenceSession",
        lambda _p, **kw: (
            seen.append(kw["providers"]) or (_LostGpuSession() if "WebGpuExecutionProvider" in kw["providers"] else _CpuSession())
        ),
    )

    batch = np.zeros((4, 6, 8, 8), dtype=np.float32)
    first = om.run_orient_logits(batch, model="full", path="full.onnx")
    second = om.run_orient_logits(batch, model="full", path="full.onnx")
    assert first.shape == (4, 4) and second.shape == (4, 4)
    assert om._SESSION._loaded is not None and not om._SESSION._loaded.on_gpu
    assert seen == [["WebGpuExecutionProvider", "CPUExecutionProvider"], ["CPUExecutionProvider"]]

    loaded = om._SESSION._begin_run("full.onnx")
    try:
        om._SESSION._release()
        assert om._SESSION._loaded is loaded
    finally:
        om._SESSION._end_run(loaded)
    om._SESSION.cancel_idle()
    om._SESSION._release()
    assert om._SESSION._loaded is None


def test_provider_creation_fallback_disables_webgpu_for_later_loads(monkeypatch) -> None:
    import onnxruntime

    class _CpuFallbackSession(_OrientFakeSession):
        def get_providers(self):
            return ["CPUExecutionProvider"]

    seen: list[list[str]] = []
    monkeypatch.setattr(ox, "_webgpu_provider", "WebGpuExecutionProvider")
    monkeypatch.setattr(
        onnxruntime,
        "InferenceSession",
        lambda _p, **kw: seen.append(kw["providers"]) or _CpuFallbackSession(),
    )

    batch = np.zeros((4, 6, 8, 8), dtype=np.float32)
    om.run_orient_logits(batch, model="full", path="full.onnx")
    assert om._SESSION._loaded is not None and not om._SESSION._loaded.on_gpu
    om._SESSION.cancel_idle()
    om._SESSION._release()

    om.run_orient_logits(batch, model="full", path="full.onnx")
    assert seen == [["WebGpuExecutionProvider", "CPUExecutionProvider"], ["CPUExecutionProvider"]]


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

    node1 = field_bytes(1, b"pixel_values") + field_bytes(2, b"h") + field_bytes(4, b"Relu")
    node2 = field_bytes(1, b"h") + field_bytes(1, b"pixel_values") + field_bytes(2, b"logits") + field_bytes(4, b"Add")
    graph = (
        field_bytes(1, node1)
        + field_bytes(1, node2)
        + field_bytes(2, b"g")
        + field_bytes(11, value_info("pixel_values", [4, 6, 8, 8]))
        + field_bytes(12, value_info("logits", [4, 6, 8, 8]))
    )
    return field_varint(1, 8) + field_bytes(7, graph) + field_bytes(8, field_varint(2, 18))


def test_webgpu_persists_compiled_shaders_across_processes(tmp_path) -> None:
    pytest.importorskip("onnxruntime_ep_webgpu")
    model_file = tmp_path / "tiny.onnx"
    model_file.write_bytes(_minimal_relu_add_onnx())
    script = (
        "import sys, numpy as np; "
        "from negpy.services.assets import onnx_session as ox; "
        "ox.APP_CONFIG.cache_dir = sys.argv[1]; "
        "s = ox.OnnxSession('Test', cpu_threads=2); "
        "s.run(sys.argv[2], {'pixel_values': np.ones((4, 6, 8, 8), dtype=np.float32)}); "
        "on_gpu = bool(s._loaded and s._loaded.on_gpu); "
        "s.cancel_idle(); "
        "print(on_gpu)"
    )
    first = subprocess.run([sys.executable, "-c", script, str(tmp_path), str(model_file)], capture_output=True, text=True, check=True)
    if first.stdout.strip() != "True":
        pytest.skip("No hardware WebGPU adapter available in this environment")

    shaders_dir = tmp_path / "onnx_shaders"
    before = {p.name: p.stat().st_mtime_ns for p in shaders_dir.iterdir()}
    assert before

    second = subprocess.run([sys.executable, "-c", script, str(tmp_path), str(model_file)], capture_output=True, text=True, check=True)
    assert second.stdout.strip() == "True"
    after = {p.name: p.stat().st_mtime_ns for p in shaders_dir.iterdir()}
    assert after == before
