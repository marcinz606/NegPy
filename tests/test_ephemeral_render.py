"""Splash (ephemeral) renders must not share an engine cache identity with the real
linear render of the same file — otherwise the embedded-JPEG analysis leaks into (and
gets persisted from) the linear render, leaving a wrong color cast."""

import unittest
from unittest.mock import patch

import numpy as np

from negpy.domain.models import WorkspaceConfig


class TestEphemeralRenderCacheIsolation(unittest.TestCase):
    def _run(self, *tasks):
        with patch("negpy.desktop.workers.render.ImageProcessor") as MockIP:
            from negpy.desktop.workers.render import RenderTask, RenderWorker

            proc = MockIP.return_value
            proc.run_pipeline.return_value = (np.zeros((2, 2, 3), np.float32), {})
            worker = RenderWorker()
            for t in tasks:
                worker.process(t)
            return [c.args[2] for c in proc.run_pipeline.call_args_list], RenderTask

    def test_splash_render_gets_isolated_source_hash(self):
        from negpy.desktop.workers.render import RenderTask

        common = dict(buffer=np.zeros((2, 2, 3), np.float32), config=WorkspaceConfig(), preview_size=512.0)
        hashes, _ = self._run(
            RenderTask(source_hash="f1", ephemeral=False, **common),
            RenderTask(source_hash="f1", ephemeral=True, **common),
        )
        self.assertEqual(hashes[0], "f1")  # the real render keeps the file's cache identity
        self.assertNotEqual(hashes[1], hashes[0])  # the splash must not collide with it

    def test_non_ephemeral_keeps_source_hash_unchanged(self):
        from negpy.desktop.workers.render import RenderTask

        common = dict(buffer=np.zeros((2, 2, 3), np.float32), config=WorkspaceConfig(), preview_size=512.0)
        hashes, _ = self._run(RenderTask(source_hash="abc", ephemeral=False, **common))
        self.assertEqual(hashes[0], "abc")

    def test_ephemeral_gpu_texture_reads_back_to_host_rgb_array(self):
        from unittest.mock import MagicMock
        from negpy.desktop.workers.render import RenderTask, RenderWorker
        from negpy.infrastructure.gpu.resources import GPUTexture

        tex = MagicMock(spec=GPUTexture)
        tex.readback.return_value = np.ones((4, 6, 4), dtype=np.float32) * 0.5
        with patch("negpy.desktop.workers.render.ImageProcessor") as MockIP:
            MockIP.return_value.run_pipeline.return_value = (tex, {})
            worker = RenderWorker()
            emitted = []
            worker.finished.connect(lambda res, m: emitted.append((res, m)))
            worker.process(
                RenderTask(
                    buffer=np.zeros((4, 6, 3), np.float32),
                    config=WorkspaceConfig(),
                    source_hash="f1",
                    preview_size=512.0,
                    ephemeral=True,
                )
            )
        self.assertEqual(len(emitted), 1)
        res, metrics = emitted[0]
        self.assertIsInstance(res, np.ndarray)
        self.assertEqual(res.shape, (4, 6, 3))
        self.assertIs(metrics["base_positive"], res)

    def test_preview_loaded_dispatches_unretouched_first_paint_before_slow_dust_bake(self):
        from dataclasses import replace
        from unittest.mock import MagicMock
        from negpy.desktop.controller import AppController
        from negpy.desktop.session import AppState
        from negpy.features.retouch.models import RetouchConfig

        ctrl = MagicMock()
        ctrl.state = AppState()
        ctrl.state.current_file_hash = "h1"
        ctrl.state.config = replace(ctrl.state.config, retouch=RetouchConfig(dust_remove=True))
        ctrl._requested_file_path = "scan.arw"
        ctrl._is_stale_preview.return_value = False
        ctrl._split_active_half.side_effect = lambda r, d: (r, d)
        ctrl._needs_unretouched_first_paint = lambda: AppController._needs_unretouched_first_paint(ctrl)

        raw = np.full((64, 96, 3), 0.25, dtype=np.float32)
        AppController._on_preview_loaded(ctrl, "scan.arw", raw, (96, 64), "Adobe RGB", None, "")

        self.assertEqual(ctrl.request_render.call_count, 2)
        first_call, second_call = ctrl.request_render.call_args_list
        self.assertTrue(first_call.kwargs.get("ephemeral"))
        self.assertFalse(first_call.kwargs["config_override"].retouch.dust_remove)
        self.assertEqual(second_call.kwargs, {})

    def test_release_gpu_texture_preserves_host_ndarray_buffer_and_dims(self):
        from unittest.mock import MagicMock
        from negpy.desktop.session import AppState
        from negpy.desktop.view.canvas.widget import ImageCanvas
        from negpy.infrastructure.gpu.resources import GPUTexture

        dummy = MagicMock()
        dummy.state = AppState()
        dummy.gpu_widget = MagicMock()
        dummy.overlay = MagicMock()
        host_buf = np.zeros((100, 200, 3), dtype=np.float32)
        dummy._last_buffer = host_buf

        ImageCanvas.release_gpu_texture(dummy)
        self.assertIs(dummy._last_buffer, host_buf)
        self.assertEqual(ImageCanvas._image_dims(dummy), (200, 100))

        dummy._last_buffer = MagicMock(spec=GPUTexture)
        ImageCanvas.release_gpu_texture(dummy)
        self.assertIsNone(dummy._last_buffer)

    def test_ephemeral_first_paint_drops_when_superseded_by_edit(self):
        from dataclasses import replace
        from unittest.mock import MagicMock
        from negpy.desktop.controller import AppController
        from negpy.desktop.session import AppState
        from negpy.features.retouch.models import RetouchConfig

        ctrl = MagicMock()
        ctrl.state = AppState()
        ctrl.state.current_file_hash = "h1"
        ctrl.state.preview_raw = np.full((32, 48, 3), 0.25, dtype=np.float32)
        ctrl.state.config = replace(ctrl.state.config, retouch=RetouchConfig(dust_remove=True))
        ctrl._prefetch_gen = 3
        ctrl._is_rendering = True
        ctrl._pending_first_paint = None
        ctrl._pending_render_task = None
        ctrl._thumb_config = None
        ctrl._render_memo_key.return_value = "k1"
        ctrl._effective_cam_xyz.return_value = (None, None)
        ctrl.active_diptych.return_value = None
        ctrl._preview_gain_slices.return_value = ()
        ctrl.film_base.return_value = None

        AppController.request_render(
            ctrl,
            readback_metrics=False,
            config_override=replace(ctrl.state.config, retouch=RetouchConfig()),
            ephemeral=True,
        )
        AppController.request_render(ctrl)
        self.assertIsNotNone(ctrl._pending_first_paint)

        # User edits config before the in-flight worker completes: stale first paint must be dropped.
        ctrl.state.config = replace(ctrl.state.config, retouch=RetouchConfig(dust_remove=False))
        AppController.request_render(ctrl)
        self.assertIsNone(ctrl._pending_first_paint)
        self.assertTrue(AppController._renders_another_frame(ctrl, {"source_hash": "h1", "ephemeral": True, "memo_key": ""}))


if __name__ == "__main__":
    unittest.main()
