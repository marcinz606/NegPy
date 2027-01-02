import threading
import unittest
from unittest.mock import MagicMock

import numpy as np

from negpy.desktop.workers.render import _DecodeGate, PreviewLoadState, PreviewLoadTask, PreviewLoadWorker


def _enters_promptly(gate: _DecodeGate, kind: str, path: object, timeout: float = 5.0) -> bool:
    trying = threading.Event()
    entered = threading.Event()
    abandon = threading.Event()

    def attempt() -> None:
        trying.set()
        with gate.hold(kind, path, abandoned=abandon.is_set) as ok_hold:
            if ok_hold:
                entered.set()

    thread = threading.Thread(target=attempt, daemon=True)
    thread.start()
    try:
        assert trying.wait(5.0), "gate probe thread failed to start"
        return entered.wait(timeout)
    finally:
        abandon.set()
        with gate._cond:
            gate._cond.notify_all()
        thread.join(5.0)
        assert not thread.is_alive(), "gate probe thread leaked"


class TestDecodeGate(unittest.TestCase):
    def test_foreground_enters_alongside_a_prefetch_of_another_file(self):
        gate = _DecodeGate()
        with gate.hold("prefetch", "/neighbor.arw"):
            self.assertTrue(_enters_promptly(gate, "foreground", "/clicked.arw"))

    def test_distinct_prefetch_files_enter_concurrently_while_same_file_serializes(self):
        gate = _DecodeGate()
        with gate.hold("prefetch", "/neighbor_a.arw"):
            self.assertTrue(_enters_promptly(gate, "prefetch", "/neighbor_b.arw"))
            self.assertFalse(_enters_promptly(gate, "prefetch", "/neighbor_a.arw", timeout=0.1))

    def test_foreground_waits_for_a_prefetch_of_the_same_file(self):
        gate = _DecodeGate()
        with gate.hold("prefetch", "/clicked.arw"):
            self.assertFalse(_enters_promptly(gate, "foreground", "/clicked.arw", timeout=0.1))
        self.assertTrue(_enters_promptly(gate, "foreground", "/clicked.arw"))

    def test_prefetch_waits_for_a_foreground_decode(self):
        gate = _DecodeGate()
        with gate.hold("foreground", "/clicked.arw"):
            self.assertFalse(_enters_promptly(gate, "prefetch", "/neighbor.arw", timeout=0.1))
        self.assertTrue(_enters_promptly(gate, "prefetch", "/neighbor.arw"))

    def test_thumbnail_waits_even_for_an_abandoned_prefetch(self):
        gate = _DecodeGate()
        with gate.hold("prefetch", "/neighbor.arw"):
            self.assertFalse(_enters_promptly(gate, "thumbnail", "", timeout=0.1))
        self.assertTrue(_enters_promptly(gate, "thumbnail", ""))

    def test_a_parked_foreground_wait_gives_up_once_its_task_is_stale(self):
        gate = _DecodeGate()
        with gate.hold("prefetch", "/clicked.arw"):
            with gate.hold("foreground", "/clicked.arw", abandoned=lambda: True) as entered:
                self.assertFalse(entered)
        # Giving up held nothing; the gate stays reusable.
        with gate.hold("foreground", "/clicked.arw") as entered:
            self.assertTrue(entered)


def _foreground_task(path: str, generation: int) -> PreviewLoadTask:
    return PreviewLoadTask(
        file_path=path,
        workspace_color_space="Adobe RGB",
        use_camera_wb=True,
        generation=generation,
        use_splash=False,
    )


def _prefetch_task(path: str, generation: int) -> PreviewLoadTask:
    return PreviewLoadTask(
        file_path=path,
        workspace_color_space="Adobe RGB",
        use_camera_wb=True,
        generation=generation,
        use_splash=False,
        for_cache_warm=True,
        file_hash="neighbor-hash",
    )


class TestForegroundOverlapsPrefetch(unittest.TestCase):
    def test_click_completes_while_a_prefetch_decode_is_still_running(self):
        state = PreviewLoadState()
        prefetch_started = threading.Event()
        release_prefetch = threading.Event()

        prefetch_service = MagicMock()

        def blocked_prefetch(*_args, **_kwargs):
            prefetch_started.set()
            if not release_prefetch.wait(10):
                raise AssertionError("prefetch was never released")
            return True

        prefetch_service.prefetch_linear_preview.side_effect = blocked_prefetch
        prefetch_worker = PreviewLoadWorker(prefetch_service, state=state)

        foreground_service = MagicMock()
        buf = np.ones((4, 4, 3), dtype=np.float32)
        foreground_service.load_linear_preview.return_value = (buf, (4, 4), {})
        foreground_worker = PreviewLoadWorker(foreground_service, state=state)

        state.expect_generation(1)
        prefetch_thread = threading.Thread(target=prefetch_worker.process, args=(_prefetch_task("/neighbor.arw", 1),), daemon=True)
        prefetch_thread.start()
        self.assertTrue(prefetch_started.wait(5))

        # The click, while the prefetch is stuck mid-read.
        state.expect_generation(2, "/clicked.arw")
        state.cancel_prefetch(1)
        finished = threading.Event()
        foreground_worker.finished.connect(lambda *_: finished.set())
        try:
            foreground_worker.process(_foreground_task("/clicked.arw", 2))
            self.assertTrue(finished.is_set(), "foreground load did not complete")
            self.assertTrue(prefetch_thread.is_alive(), "the test prefetch finished early; overlap was not exercised")
            foreground_service.load_linear_preview.assert_called_once()
        finally:
            release_prefetch.set()
            prefetch_thread.join(5)
        self.assertFalse(prefetch_thread.is_alive())

    def test_click_on_the_prefetched_file_waits_and_reuses_the_decode(self):
        state = PreviewLoadState()
        prefetch_started = threading.Event()
        release_prefetch = threading.Event()

        prefetch_service = MagicMock()

        def blocked_prefetch(*_args, **_kwargs):
            prefetch_started.set()
            release_prefetch.wait(10)
            return True

        prefetch_service.prefetch_linear_preview.side_effect = blocked_prefetch
        prefetch_worker = PreviewLoadWorker(prefetch_service, state=state)

        foreground_service = MagicMock()
        buf = np.ones((4, 4, 3), dtype=np.float32)
        foreground_service.load_linear_preview.return_value = (buf, (4, 4), {})
        foreground_service.peek_linear_preview.return_value = None
        foreground_worker = PreviewLoadWorker(foreground_service, state=state)

        state.expect_generation(1)
        prefetch_thread = threading.Thread(target=prefetch_worker.process, args=(_prefetch_task("/neighbor.arw", 1),), daemon=True)
        prefetch_thread.start()
        self.assertTrue(prefetch_started.wait(5))

        state.expect_generation(2, "/neighbor.arw")
        entering_gate = threading.Event()
        done = threading.Event()
        orig_hold = render_workers_gate = None
        from negpy.desktop.workers import render as render_mod

        render_workers_gate = render_mod._DECODE_MEMORY_GATE
        orig_hold = render_workers_gate.hold

        def tracked_hold(kind: str, path: object = "", abandoned=None):
            if kind == "foreground":
                entering_gate.set()
            return orig_hold(kind, path, abandoned=abandoned)

        def click() -> None:
            foreground_worker.process(_foreground_task("/neighbor.arw", 2))
            done.set()

        with unittest.mock.patch.object(render_workers_gate, "hold", side_effect=tracked_hold):
            click_thread = threading.Thread(target=click, daemon=True)
            click_thread.start()
            self.assertTrue(entering_gate.wait(5))
            self.assertFalse(done.wait(0.08), "the click crossed the gate while its own file was still decoding")
            release_prefetch.set()
            self.assertTrue(done.wait(5))
        prefetch_thread.join(5)
        click_thread.join(5)

    def test_shutdown_prevents_late_enqueue_from_reopening_prefetch_pool(self):
        worker = PreviewLoadWorker(MagicMock(), state=PreviewLoadState())
        worker.shutdown()
        worker.enqueue_prefetch(_prefetch_task("/late.arw", 1))
        self.assertIsNone(worker._prefetch_pool)

    def test_prefetch_caps_heavy_serialization_multipath_gate_and_roll_hydration(self):
        from dataclasses import replace
        import runpy
        import tempfile
        from types import SimpleNamespace
        from unittest.mock import patch

        import negpy_core
        from PyQt6.QtCore import QThread, QTimer

        from negpy.desktop.controller import AppController
        from negpy.desktop.session import DesktopSessionManager
        from negpy.desktop.workers import render as render_mod
        from negpy.domain.models import WorkspaceConfig
        from negpy.features.hdr.models import HdrConfig
        from negpy.features.process.models import DemosaicMode
        from negpy.features.rgbscan.models import RgbScanConfig
        from negpy.features.stitch.models import StitchConfig
        from negpy.infrastructure.storage.repository import StorageRepository
        from negpy.kernel.system.config import APP_CONFIG
        from negpy.services.assets.half_frame import HalfGeometry
        from negpy.services.rendering.preview_manager import PreviewManager

        with patch.object(APP_CONFIG, "max_workers", 32):
            self.assertEqual(runpy.run_path(render_mod.__file__)["PREFETCH_WORKERS"], 2)

        with tempfile.TemporaryDirectory() as tmp:
            repo = StorageRepository(f"{tmp}/edits.db", f"{tmp}/settings.db")
            repo.initialize()
            session = DesktopSessionManager(repo)
            with (
                patch("negpy.desktop.controller.RenderWorker", return_value=MagicMock()),
                patch("negpy.desktop.controller.PreviewManager") as mock_pm_cls,
            ):
                mock_pm_cls.return_value = MagicMock(spec=PreviewManager)
                mock_pm_cls.return_value.load_linear_preview.return_value = (None, (0, 0), {})
                ctrl = AppController(session)

            try:
                emitted: list[str] = []
                ctrl.prefetch_load_requested.disconnect()
                ctrl.prefetch_load_requested.connect(lambda t: emitted.append(t.file_hash or t.file_path))

                # Heavy trichrome and full-size prefetches run one at a time; half-frames sharing file_path do not double-decode.
                rgb_cfg = RgbScanConfig(enabled=True, green_path="/g.arw", blue_path="/b.arw", align=True)
                t_rgb = PreviewLoadTask("/r.arw", "Adobe RGB", False, generation=ctrl._prefetch_gen, for_cache_warm=True, rgbscan=rgb_cfg)
                t_hq = PreviewLoadTask(
                    "/hq.arw", "Adobe RGB", True, generation=ctrl._prefetch_gen, for_cache_warm=True, full_resolution=True
                )
                h1 = PreviewLoadTask("/scan.arw", "Adobe RGB", True, generation=ctrl._prefetch_gen, file_hash="s#1")
                h2 = PreviewLoadTask("/scan.arw", "Adobe RGB", True, generation=ctrl._prefetch_gen, file_hash="s#2")
                ctrl._neighbor_prefetch_queue = [t_rgb, h1, h2, t_hq]
                ctrl._start_next_neighbor_prefetch()
                self.assertEqual(emitted, ["/r.arw"])
                ctrl._on_neighbor_prefetch_finished(ctrl._prefetch_gen, "/r.arw")
                self.assertEqual(emitted, ["/r.arw", "s#1"])
                ctrl._on_neighbor_prefetch_finished(ctrl._prefetch_gen, "/scan.arw")
                self.assertEqual(emitted, ["/r.arw", "s#1", "s#2"])
                ctrl._on_neighbor_prefetch_finished(ctrl._prefetch_gen, "/scan.arw")
                self.assertEqual(emitted, ["/r.arw", "s#1", "s#2", "/hq.arw"])
                ctrl._on_neighbor_prefetch_finished(ctrl._prefetch_gen, "/hq.arw")

                # load_file sets _foreground_sig synchronously on the UI thread, invalidating a prefetch of the same file decoded another way.
                ctrl.preview_load_requested.disconnect()
                session.state.uploaded_files = [{"name": "c.arw", "path": f"{tmp}/c.arw", "hash": "hc"}]
                open(f"{tmp}/c.arw", "wb").write(b"raw")
                same = PreviewLoadTask(f"{tmp}/c.arw", session.state.workspace_color_space, True, generation=ctrl._prefetch_gen)
                other = replace(same, demosaic=DemosaicMode.DCB)
                prev_gen = ctrl._prefetch_gen
                ctrl.load_file(f"{tmp}/c.arw")
                for task, current in ((same, True), (other, False), (replace(same, full_resolution=True), False)):
                    sig = render_mod._task_decode_sig(task)
                    self.assertEqual(ctrl.preview_load_state.prefetch_is_current(prev_gen, f"{tmp}/c.arw", sig), current)
            finally:
                ctrl.prefetch_load_worker.shutdown()
                for val in vars(ctrl).values():
                    if isinstance(val, QTimer):
                        val.stop()
                    elif isinstance(val, QThread) and val.isRunning():
                        val.quit()
                        val.wait()

        # Background pool uses _init_background_worker (quarter-core Rayon), and multi-path gate blocks companion /g.arw.
        st = PreviewLoadState()
        st.expect_generation(1)
        started, release, fg_entering, fg_done = (threading.Event() for _ in range(4))
        seen_bg: list[tuple[bool, int]] = []
        svc_pf, svc_fg = MagicMock(), MagicMock()
        svc_fg.load_linear_preview.return_value = (np.ones((4, 4, 3), np.float32), (4, 4), {})
        svc_fg.peek_linear_preview.return_value = None

        def hold_rgb(*_a, **_kw):
            seen_bg.append((bool(getattr(threading.current_thread(), "_negpy_background", False)), negpy_core.pool_threads()))
            started.set()
            release.wait(5.0)
            return True

        svc_pf.prefetch_linear_preview_rgb.side_effect = hold_rgb
        w_pf, w_fg = PreviewLoadWorker(svc_pf, state=st), PreviewLoadWorker(svc_fg, state=st)
        orig_hold = render_mod._DECODE_MEMORY_GATE.hold
        try:
            w_pf.enqueue_prefetch(PreviewLoadTask("/r.arw", "Adobe RGB", False, generation=1, for_cache_warm=True, rgbscan=rgb_cfg))
            self.assertTrue(started.wait(5.0))
            fg_cores = negpy_core.pool_threads()
            self.assertEqual(seen_bg, [(True, min(fg_cores, max(2, fg_cores // 4)))])
            st.expect_generation(2, "/g.arw")
            with patch.object(
                render_mod._DECODE_MEMORY_GATE,
                "hold",
                side_effect=lambda k, p="", abandoned=None: (
                    fg_entering.set() if k == "foreground" else None,
                    orig_hold(k, p, abandoned=abandoned),
                )[1],
            ):
                fg_t = threading.Thread(target=lambda: (w_fg.process(_foreground_task("/g.arw", 2)), fg_done.set()), daemon=True)
                fg_t.start()
                self.assertTrue(fg_entering.wait(5.0))
                self.assertFalse(fg_done.wait(0.06))
                release.set()
                self.assertTrue(fg_done.wait(5.0))
                fg_t.join(5.0)
        finally:
            release.set()
            w_pf.shutdown()

        # A photo in the cache needs no decode, so it waits for none.
        for cached in (True, False):
            svc_fg.peek_linear_preview.return_value = (np.ones((4, 4, 3), np.float32), (4, 4), {}) if cached else None
            st.expect_generation(3, "/c.arw")
            with patch.object(render_mod._DECODE_MEMORY_GATE, "hold") as hold, patch.object(w_fg, "_process_locked") as read:
                w_fg.process(_foreground_task("/c.arw", 3))
            self.assertEqual((hold.called, read.called), (not cached, True))

        # Composite decode paths + Roll/diptych neighbor task hydration.
        comp = PreviewLoadTask(
            "/s1.arw",
            "Adobe RGB",
            True,
            stitch=StitchConfig(
                stitch_enabled=True, stitch_paths=("/s2.arw",), stitch_triplets=(("/g1.arw", "/b1.arw"), ("/g2.arw", "/b2.arw"))
            ),
            hdr=HdrConfig(hdr_enabled=True, hdr_paths=("/h2.arw",)),
        )
        self.assertEqual(render_mod._task_decode_paths(comp), ("/s1.arw", "/s2.arw", "/g1.arw", "/b1.arw", "/g2.arw", "/b2.arw", "/h2.arw"))
        roll_cfg = replace(
            WorkspaceConfig(), process=replace(WorkspaceConfig().process, linear_raw=True, demosaic_preview=DemosaicMode.DCB)
        )
        dip_slice = (0, 0.5, (0.1, 0.1, 0.8, 0.8), 0.02, "x")
        stub = SimpleNamespace(
            state=SimpleNamespace(gpu_enabled=False, workspace_color_space="Adobe RGB", config=WorkspaceConfig()),
            _half_slice_for_asset=lambda _p, _h: None,
            diptych_pair=lambda _a: ("d1", "d2"),
            _saved_half_geometry=lambda _h: HalfGeometry(crop_rect=(0.1, 0.1, 0.8, 0.8), split_x=0.5, gutter_thickness=0.02),
            session=SimpleNamespace(config_for_asset=lambda _a: roll_cfg, repo=SimpleNamespace(load_file_settings=lambda _h: None)),
            film_base_for=lambda _a, _p: None,
        )
        nt = AppController._neighbor_prefetch_task(stub, {"path": "/dip.arw", "hash": "dh"}, 7, ())
        assert nt is not None
        self.assertEqual((nt.half_slice, nt.use_camera_wb, nt.demosaic), (dip_slice, False, DemosaicMode.DCB))


if __name__ == "__main__":
    unittest.main()
