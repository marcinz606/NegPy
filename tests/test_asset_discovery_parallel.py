"""Discovery's per-file passes run in parallel without disturbing asset order.

Order is what the filmstrip shows, so a faster pass that reorders assets is a
regression, not a win.
"""

import threading
import time
import unittest
from unittest.mock import patch

from PIL import Image
from PyQt6.QtCore import QCoreApplication, QEventLoop, QObject, QThread, QTimer, pyqtSignal

from negpy.desktop.workers.render import AssetDiscoveryWorker, ThumbnailWorker
from negpy.desktop.workers import render as render_workers


class _ThumbnailEmitter(QObject):
    generate = pyqtSignal(list)
    requested = pyqtSignal(list)


class _Recorder:
    """Stands in for a pyqtSignal on a worker built without a QObject parent."""

    def __init__(self) -> None:
        self.calls: list = []

    def emit(self, *args) -> None:
        self.calls.append(args)


def _worker() -> AssetDiscoveryWorker:
    worker = AssetDiscoveryWorker.__new__(AssetDiscoveryWorker)
    worker.progress = _Recorder()
    return worker


class TestMapFiles(unittest.TestCase):
    def test_results_keep_input_order(self):
        import time

        paths = [f"f{i}" for i in range(20)]

        def _fn(path: str) -> str:
            # Descending sleeps: completions come back roughly reversed.
            time.sleep(0.002 * (len(paths) - paths.index(path)))
            return path

        self.assertEqual(_worker()._map_files(paths, _fn, str, 4), paths)

    def test_pass_is_actually_concurrent(self):
        """Serial execution can never let two files sit in the barrier at once."""
        barrier = threading.Barrier(2, timeout=5)

        def _fn(path: str) -> str:
            barrier.wait()
            return path

        out = _worker()._map_files(["a", "b"], _fn, str, 2)
        self.assertEqual(out, ["a", "b"])

    def test_progress_counts_every_file(self):
        worker = _worker()
        worker._map_files([f"f{i}" for i in range(6)], lambda p: p, str, 4)
        counts = [c[0] for c in worker.progress.calls]
        self.assertEqual(sorted(counts), [1, 2, 3, 4, 5, 6])
        self.assertTrue(all(c[1] == 6 for c in worker.progress.calls))

    def test_a_failing_file_becomes_none_and_the_rest_survive(self):
        def _fn(path: str) -> str:
            if path == "bad":
                raise OSError("unreadable")
            return path.upper()

        out = _worker()._map_files(["a", "bad", "c"], _fn, str, 4)
        self.assertEqual(out, ["A", None, "C"])

    def test_single_file_skips_the_pool(self):
        out = _worker()._map_files(["only"], lambda p: p.upper(), str, 8)
        self.assertEqual(out, ["ONLY"])

    def test_rgb_grouping_preserves_timestamps_when_non_raw_probe_raises(self):
        import numpy as np

        from negpy.desktop.workers.render import AssetDiscoveryWorker
        from negpy.features.rgbscan.logic import BLUE, GREEN, RED, FrameProbe

        worker = AssetDiscoveryWorker()
        assets = [
            {"name": "c_b.arw", "path": "/tmp/c_b.arw", "hash": "hb"},
            {"name": "a_r.arw", "path": "/tmp/a_r.arw", "hash": "hr"},
            {"name": "b_g.arw", "path": "/tmp/b_g.arw", "hash": "hg"},
            {"name": "z_note.jpg", "path": "/tmp/z_note.jpg", "hash": "hj"},
            {"name": "z_bad.arw", "path": "/tmp/z_bad.arw", "hash": "hx"},
        ]
        stamps = {
            "/tmp/a_r.arw": "2026:11:22 10:00:01",
            "/tmp/b_g.arw": "2026:11:22 10:00:02",
            "/tmp/c_b.arw": "2026:11:22 10:00:03",
            "/tmp/z_note.jpg": "2026:11:22 10:00:04",
            "/tmp/z_bad.arw": "2026:11:22 10:00:05",
        }
        sig = np.ones(64, dtype=np.float32)

        probed: list[str] = []

        def fake_probe(path: str):
            probed.append(path)
            if path.endswith("z_bad.arw"):
                raise RuntimeError("unreadable raw")
            means = {"a_r.arw": (10.0, 1.0, 1.0), "b_g.arw": (1.0, 10.0, 1.0), "c_b.arw": (1.0, 1.0, 10.0)}[path.split("/")[-1]]
            return FrameProbe(means=means, signature=sig)

        with (
            patch("negpy.features.rgbscan.logic.capture_timestamp", side_effect=stamps.__getitem__),
            patch("negpy.features.rgbscan.logic.probe_frame", side_effect=fake_probe),
        ):
            grouped = worker._group_rgb_triplets(assets)
        self.assertEqual(len(grouped), 3)
        self.assertEqual(grouped[0]["path"], "/tmp/a_r.arw")
        self.assertEqual((grouped[0]["green_path"], grouped[0]["blue_path"]), ("/tmp/b_g.arw", "/tmp/c_b.arw"))
        self.assertEqual((RED, GREEN, BLUE), (0, 1, 2))
        self.assertEqual(sorted(probed), ["/tmp/a_r.arw", "/tmp/b_g.arw", "/tmp/c_b.arw", "/tmp/z_bad.arw"])  # the JPEG holds no mosaic


class TestThumbnailStreaming(unittest.TestCase):
    """The filmstrip queue yields between files and can be cancelled."""

    def _run(self, count: int):
        worker = ThumbnailWorker(None)
        partial: list[dict] = []
        activity: list[str] = []
        worker.partial.connect(partial.append)
        worker.activity.connect(activity.append)

        files = [{"name": f"f{i}", "path": f"/tmp/f{i}.arw", "hash": f"h{i}"} for i in range(count)]
        with patch(
            "negpy.services.assets.thumbnails.get_thumbnail_worker",
            lambda *a, **k: Image.new("RGB", (4, 4)),
        ):
            worker.generate(files)
            worker._next_timer.stop()
            while worker._active:
                worker._process_next()
                worker._next_timer.stop()
        return worker, partial, activity

    def test_each_completed_thumbnail_streams_before_the_next_source(self):
        _worker, partial, activity = self._run(3)
        self.assertEqual([len(chunk) for chunk in partial], [1, 1, 1])
        self.assertEqual(activity, ["h0-v3", "h1-v3", "h2-v3", ""])

    def test_real_worker_thread_drains_the_timer_queue(self):
        worker = ThumbnailWorker(None)
        thread = QThread()
        emitter = _ThumbnailEmitter()
        loop = QEventLoop()
        streamed: list[dict] = []
        activity: list[str] = []
        timed_out = False

        def record_activity(key: str) -> None:
            activity.append(key)
            if not key:
                loop.quit()

        def timeout() -> None:
            nonlocal timed_out
            timed_out = True
            loop.quit()

        worker.moveToThread(thread)
        emitter.requested.connect(worker.generate)
        worker.partial.connect(streamed.append)
        worker.activity.connect(record_activity)
        watchdog = QTimer()
        watchdog.setSingleShot(True)
        watchdog.timeout.connect(timeout)
        files = [{"name": f"f{i}", "path": f"/tmp/f{i}.arw", "hash": f"h{i}"} for i in range(3)]

        thread.start()
        try:
            with patch(
                "negpy.services.assets.thumbnails.get_thumbnail_worker",
                lambda *a, **k: Image.new("RGB", (4, 4)),
            ):
                emitter.requested.emit(files)
                watchdog.start(2000)
                loop.exec()
        finally:
            watchdog.stop()
            worker.cancel_pending()
            thread.quit()
            thread.wait()

        self.assertFalse(timed_out, "the queued timer stopped before the batch finished")
        self.assertEqual([len(result) for result in streamed], [1, 1, 1])
        self.assertEqual(activity, ["h0-v3", "h1-v3", "h2-v3", ""])

    def test_cancel_stops_before_the_next_file(self):
        worker = ThumbnailWorker(None)
        activity: list[str] = []
        worker.activity.connect(activity.append)
        files = [{"name": f"f{i}", "path": f"/tmp/f{i}.arw", "hash": f"h{i}"} for i in range(3)]
        calls: list[str] = []

        with patch(
            "negpy.services.assets.thumbnails.get_thumbnail_worker",
            side_effect=lambda path, *a, **k: calls.append(path) or Image.new("RGB", (4, 4)),
        ):
            worker.generate(files)
            worker._next_timer.stop()
            worker._process_next()
            worker._next_timer.stop()
            worker.cancel_pending()
            worker._process_next()

        self.assertEqual(calls, ["/tmp/f0.arw"])
        self.assertEqual(activity, ["h0-v3", ""])

    def test_a_file_is_made_as_it_stands(self):
        """And one that Auto Orient looked at says so, whatever it found."""
        worker = ThumbnailWorker(None)
        files = [{"name": f"f{i}", "path": f"/tmp/f{i}.arw", "hash": f"h{i}"} for i in range(3)]
        files[1] |= {"orientation": (1, True, False), "upright": 1}
        files[2] |= {"orientation": (0, False, False), "upright": None}
        calls: list[tuple] = []

        with patch(
            "negpy.services.assets.thumbnails.get_thumbnail_worker",
            side_effect=lambda path, *a, orientation, looked_at, **k: calls.append((path, orientation, looked_at))
            or Image.new("RGB", (4, 4)),
        ):
            worker.generate(files)
            for _ in files:
                worker._next_timer.stop()
                worker._process_next()

        want = [
            ("/tmp/f0.arw", (0, False, False), False),
            ("/tmp/f1.arw", (1, True, False), True),
            ("/tmp/f2.arw", (0, False, False), True),
        ]
        self.assertEqual(calls, want)

    def test_quick_sources_finish_before_slow_fallbacks(self):
        worker = ThumbnailWorker(None)
        files = [{"name": f"f{i}", "path": f"/tmp/f{i}.dng", "hash": f"h{i}"} for i in range(2)]
        calls: list[tuple[str, bool]] = []

        def generate(path, *args, fast_only=False, **kwargs):
            calls.append((path, fast_only))
            return None if fast_only else Image.new("RGB", (4, 4))

        with patch("negpy.services.assets.thumbnails.get_thumbnail_worker", side_effect=generate):
            worker.generate(files)
            worker._next_timer.stop()
            while worker._active:
                worker._process_next()
                worker._next_timer.stop()

        self.assertEqual(
            calls,
            [
                ("/tmp/f0.dng", True),
                ("/tmp/f1.dng", True),
                ("/tmp/f0.dng", False),
                ("/tmp/f1.dng", False),
            ],
        )

    def test_scheduler_is_created_in_the_worker_thread(self):
        app = QCoreApplication.instance() or QCoreApplication([])
        worker = ThumbnailWorker(None)
        thread = QThread()
        emitter = _ThumbnailEmitter()
        worker.moveToThread(thread)
        emitter.generate.connect(worker.generate)
        thread.start()
        try:
            files = [{"name": "f", "path": "/tmp/f.arw", "hash": "h"}]
            with patch(
                "negpy.services.assets.thumbnails.get_thumbnail_worker",
                return_value=Image.new("RGB", (4, 4)),
            ):
                emitter.generate.emit(files)
                deadline = time.monotonic() + 5
                while worker._next_timer is None and time.monotonic() < deadline:
                    time.sleep(0.01)
            self.assertIsNotNone(worker._next_timer)
            self.assertIs(worker._next_timer.thread(), thread)
            self.assertIsNotNone(app)
        finally:
            thread.quit()
            thread.wait()

    def test_thumbnail_decode_waits_for_foreground_memory_gate(self):
        worker = ThumbnailWorker(None)
        worker._files = [{"name": "f", "path": "/tmp/f.arw", "hash": "h"}]
        worker._total = 1
        worker._active = True
        entered = threading.Event()

        def thumbnail(*_args, **_kwargs):
            entered.set()
            worker._cancel_requested.set()
            return Image.new("RGB", (4, 4))

        with patch("negpy.services.assets.thumbnails.get_thumbnail_worker", side_effect=thumbnail):
            thread = threading.Thread(target=worker._process_next)
            with render_workers._DECODE_MEMORY_GATE.hold("foreground", "/tmp/selected.arw"):
                thread.start()
                self.assertFalse(entered.wait(0.1), "thumbnail decode crossed the foreground gate")
            self.assertTrue(entered.wait(5))
            thread.join(5)
        self.assertFalse(thread.is_alive())

    def test_triplet_thumbnails_yield_gate_per_frame_and_preempt_on_cancel(self):
        worker = ThumbnailWorker(None)
        partial: list[dict] = []
        activity: list[str] = []
        worker.partial.connect(partial.append)
        worker.activity.connect(activity.append)
        files = [
            {"name": f"f{i}", "path": f"/tmp/r{i}.arw", "green_path": f"/tmp/g{i}.arw", "blue_path": f"/tmp/b{i}.arw", "hash": f"h{i}"}
            for i in range(4)
        ]
        decoded: list[str] = []

        def generate(path, *_args, **_kwargs):
            decoded.append(path)
            # Simulate a user frame click mid-import after the first triplet starts:
            # the gate must release after this single triplet rather than running all 4 (12 files).
            worker.cancel_pending()
            return Image.new("RGB", (4, 4))

        with patch("negpy.services.assets.thumbnails.get_thumbnail_worker", side_effect=generate):
            worker.generate(files)
            worker._next_timer.stop()
            while worker._active:
                worker._process_next()
                worker._next_timer.stop()

        self.assertEqual(decoded, ["/tmp/r0.arw"])
        self.assertEqual([list(chunk.keys()) for chunk in partial], [["h0-rgb-v3"]])
        self.assertEqual(activity, ["h0-rgb-v3", ""])

    def test_worker_caps_deferred_thumbnails_and_batch_cache_cleanup(self):
        import runpy
        import tempfile
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        import negpy_core
        import numpy as np

        from negpy.desktop.controller import AppController
        from negpy.desktop.session import DesktopSessionManager
        from negpy.desktop.workers import library as library_workers
        from negpy.desktop.workers.render import (
            BatchAutoCropInput,
            BatchAutoCropTask,
            BatchAutoCropWorker,
            NormalizationInput,
            NormalizationTask,
            NormalizationWorker,
            ThumbnailRenderInput,
            ThumbnailRenderTask,
            ThumbnailRenderWorker,
        )
        from negpy.domain.models import WorkspaceConfig
        from negpy.infrastructure.loaders import helpers
        from negpy.infrastructure.storage.repository import StorageRepository
        from negpy.kernel.system.config import APP_CONFIG
        from negpy.services.assets.thumbnails import asset_thumbnail_key
        from negpy.services.rendering.preview_manager import PreviewManager

        with patch.object(APP_CONFIG, "max_workers", 32):
            r32, l32, h32 = (
                runpy.run_path(render_workers.__file__),
                runpy.run_path(library_workers.__file__),
                runpy.run_path(helpers.__file__),
            )
        self.assertEqual(
            (r32["_HASH_WORKERS"], l32["_HASH_WORKERS"], r32["_DECODE_WORKERS"], r32["_THUMBNAIL_WORKERS"], h32["_PREVIEW_DECODE_WORKERS"]),
            (8, 8, 8, 4, 4),
        )

        cfg = WorkspaceConfig()
        fg_cores = negpy_core.pool_threads()
        expected_bg = min(fg_cores, max(2, fg_cores // 4))
        norm_inputs = [NormalizationInput({"name": f"n{i}.arw", "path": f"/tmp/n{i}.arw", "hash": f"hn{i}"}, cfg) for i in range(8)]
        lock, active, peak, bg_flags = threading.Lock(), 0, 0, []

        def fake_bg_decode(*_a, **_kw):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
                bg_flags.append((bool(getattr(threading.current_thread(), "_negpy_background", False)), negpy_core.pool_threads()))
            time.sleep(0.015)
            with lock:
                active -= 1
            return np.full((8, 8, 3), 0.5, dtype=np.float32), {}

        with (
            patch.object(render_workers.APP_CONFIG, "max_workers", 32),
            patch.object(render_workers, "available_system_memory_bytes", return_value=64 * 1024**3),
            patch.object(render_workers, "_peek_asset_preview_with_meta", return_value=None),
            patch.object(render_workers, "_decode_asset_preview_with_meta", side_effect=fake_bg_decode),
        ):
            NormalizationWorker(SimpleNamespace()).process(
                NormalizationTask(frames=norm_inputs, workspace_color_space="Adobe RGB", background=True)
            )
        self.assertTrue(2 <= peak <= 3 and all(f and c == expected_bg for f, c in bg_flags))

        # Pause defers embedding/dotted passes when the last thumbnail lands mid-click, and resume triggers them.
        with tempfile.TemporaryDirectory() as tmp:
            repo = StorageRepository(f"{tmp}/edits.db", f"{tmp}/settings.db")
            repo.initialize()
            session = DesktopSessionManager(repo)
            with (
                patch("negpy.desktop.controller.RenderWorker", return_value=MagicMock()),
                patch("negpy.desktop.controller.PreviewManager", return_value=MagicMock(spec=PreviewManager)),
            ):
                ctrl = AppController(session)
            try:
                asset = {"name": "f0.arw", "path": f"{tmp}/f0.arw", "hash": "h0"}
                session.state.uploaded_files = [asset]
                ctrl._thumbnail_queue_active = ctrl._dotted_refresh_waiting = True
                emb, dot = [], []
                ctrl.generate_missing_embeddings, ctrl._refresh_dotted_thumbnails = (lambda: emb.append(1)), (lambda: dot.append(1))
                ctrl._pause_background_thumbnails()
                session.state.thumbnails[asset_thumbnail_key(asset)] = object()
                ctrl._on_thumbnail_activity("")
                self.assertEqual((emb, dot), ([], []))
                ctrl._resume_background_thumbnails()
                self.assertEqual((emb, dot), ([1], [1]))
            finally:
                for val in vars(ctrl).values():
                    if isinstance(val, QTimer):
                        val.stop()
                    elif isinstance(val, QThread) and val.isRunning():
                        val.quit()
                        val.wait()

        # Private batch preview caches clear across pre-start cancellation and worker exceptions.
        ac_frame = BatchAutoCropInput({"name": "a.arw", "path": "/tmp/a.arw", "hash": "ha"}, cfg, ("fp", 0))
        tr_frame = ThumbnailRenderInput({"name": "t.arw", "path": "/tmp/t.arw", "hash": "ht"}, cfg, "ht-v3")
        ac_cache, tr_cache = MagicMock(), MagicMock()
        ac_w, tr_w = BatchAutoCropWorker(SimpleNamespace(_cache=ac_cache)), ThumbnailRenderWorker(SimpleNamespace(_cache=tr_cache))
        ac_w.cancel(1)
        ac_w.process(BatchAutoCropTask(frames=[ac_frame], workspace_color_space="Adobe RGB", generation=1))
        with patch.object(tr_w, "_render_one", side_effect=RuntimeError("boom")):
            tr_w.process(ThumbnailRenderTask(frames=[tr_frame], workspace_color_space="Adobe RGB", generation=1))
        ac_cache.clear.assert_called_once()
        tr_cache.clear.assert_called_once()


if __name__ == "__main__":
    unittest.main()
