"""A display transform change (soft proof or display profile) repaints the frame on screen at
once, after the render it also starts. Never a frame the canvas does not show."""

import inspect
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PyQt6.QtWidgets import QApplication

from negpy.desktop.controller import AppController
from negpy.desktop.session import AppState, DesktopSessionManager
from negpy.desktop.view.main_window import MainWindow
from negpy.desktop.view.sidebar.export import ExportSidebar
from negpy.domain.models import ProofCondition
from negpy.infrastructure.gpu.resources import GPUTexture
from negpy.services.rendering.preview_manager import PreviewManager

if not QApplication.instance():
    _app = QApplication(sys.argv)


class _ControllerCase(unittest.TestCase):
    def setUp(self):
        session = MagicMock(spec=DesktopSessionManager)
        session.state = AppState()
        session.repo = MagicMock()
        with (
            patch("negpy.desktop.controller.RenderWorker") as worker_class,
            patch("negpy.desktop.controller.PreviewManager") as preview_class,
        ):
            worker_class.return_value = MagicMock()
            preview_class.return_value = MagicMock(spec=PreviewManager)
            preview_class.return_value.load_linear_preview.return_value = (None, (0, 0), {})
            self.controller = AppController(session)
        self.state = self.controller.state
        self.repaints: list = []
        self.controller.display_transform_changed.connect(lambda: self.repaints.append(True))

    def tearDown(self):
        for thread in (
            self.controller.render_thread,
            self.controller.export_thread,
            self.controller.thumb_thread,
            self.controller.norm_thread,
            self.controller.discovery_thread,
            self.controller.preview_load_thread,
            self.controller.prefetch_load_thread,
            self.controller.scan_thread,
        ):
            if thread is not None and thread.isRunning():
                thread.quit()
                thread.wait()


class TestDisplayChangesRepaint(_ControllerCase):
    def _order(self, change) -> list:
        order: list = []
        self.controller.display_transform_changed.connect(lambda: order.append("repaint"))
        with patch.object(self.controller, "request_render", side_effect=lambda *a, **k: order.append("render")):
            change()
        return order

    def test_every_display_control_renders_then_repaints(self):
        self.state.proof_conditions = [{"name": "Matte", "icc": None}]
        for label, change in (
            ("Gamut Warning", lambda: self.controller.set_proof_field("proof_gamut_warning", not self.state.proof_gamut_warning)),
            ("Profile", lambda: self.controller.set_proof_field("proof_icc_path", "/paper.icc")),
            ("Proof on Screen", lambda: self.controller.set_soft_proof(not self.state.soft_proof_enabled)),
            ("Preset", lambda: self.controller.apply_proof_condition("Matte")),
            ("None preset", self.controller.reset_proof_condition),
            ("Display profile", lambda: self.controller.set_monitor_detected(b"display")),
        ):
            with self.subTest(control=label):
                self.assertEqual(self._order(change), ["render", "repaint"])

    def test_an_unchanged_proof_field_does_nothing(self):
        value = self.state.proof_gamut_warning
        self.assertEqual(self._order(lambda: self.controller.set_proof_field("proof_gamut_warning", value)), [])


class TestSharedOutputTexture(_ControllerCase):
    """The render thread runs edit renders, compare captures, test strips and Pick Better in
    order, and all of them write one output texture. A repaint reads that texture, so it must
    wait while the texture holds, or is about to hold, a frame that is not the one on screen."""

    def setUp(self):
        super().setUp()
        self.state.current_file_hash = "frame"
        self.state.uploaded_files = [{"path": "/x/a.tif", "hash": "frame"}]
        self.state.preview_raw = np.zeros((4, 4, 3), np.float32)
        self.shown = MagicMock(spec=GPUTexture)
        self.sent: list = []
        self.controller.render_requested.connect(self.sent.append)

    def _send_edit(self):
        self.controller.request_render()
        return self.sent[-1]

    def _send_compare(self):
        self.controller.request_render(readback_metrics=False, config_override=self.state.config, compare_capture=True)

    def _finish(self, task, source_hash=None, memo_key=None):
        """Land `task` with the metrics the render worker echoes from it."""
        self.controller._on_render_finished(
            None,
            {
                "base_positive": self.shown,
                "source_hash": source_hash or task.source_hash,
                "memo_key": memo_key or task.memo_key,
                "compare": task.compare,
                "pool_stamp": task.pool_stamp,
                "turn_gen": task.turn_gen,
            },
        )

    def _land_edit(self):
        self._finish(self._send_edit())

    def _repaints_now(self) -> bool:
        self.repaints.clear()
        self.controller.repaint_display()
        return bool(self.repaints)

    def test_a_shown_edit_frame_repaints(self):
        self._land_edit()
        self.assertTrue(self._repaints_now())

    def test_a_compare_capture_holds_the_texture_until_the_edit_lands_again(self):
        self._land_edit()
        self._send_compare()
        self.assertFalse(self._repaints_now())
        self._finish(self.sent[-1])
        self.assertFalse(self._repaints_now())
        # The controller prints the edit again once the capture lands.
        self.assertFalse(self.sent[-1].compare)
        self._finish(self.sent[-1])
        self.assertTrue(self._repaints_now())

    def test_an_hq_frame_repaints_during_a_compare_capture(self):
        """Its texture is its own, so the capture does not write into it."""
        self.shown.pooled = False
        self._land_edit()
        self._send_compare()
        self.assertTrue(self._repaints_now())

    def test_a_compare_capture_queued_behind_an_edit_holds_the_texture(self):
        self.state.compare_mode = True
        edit = self._send_edit()
        self._send_compare()
        self._finish(edit)
        self.assertTrue(self.sent[-1].compare, "the queued capture is now running")
        self.assertFalse(self._repaints_now())

    def test_a_dropped_frame_holds_the_texture(self):
        self._land_edit()
        self._finish(self._send_edit(), source_hash="another frame")
        self.assertFalse(self._repaints_now())

    def test_a_dropped_frame_in_the_other_texture_leaves_the_picture_alone(self):
        self._land_edit()
        dropped, on_screen, self.shown = self._send_edit(), self.shown, MagicMock(spec=GPUTexture)
        self._finish(dropped, source_hash="another frame")
        self.assertIs(self.state.last_metrics["base_positive"], on_screen)
        self.assertTrue(self._repaints_now())

    def test_an_earlier_edit_of_the_photo_leaves_its_texture_usable(self):
        """It has the same crop and angle, so the canvas can turn it."""
        self._land_edit()
        self.state.last_metrics["source_hash"] = self.state.current_file_hash
        self.controller._expected_render_key = "a later edit"
        self._finish(self._send_edit(), source_hash=self.state.current_file_hash, memo_key="an earlier edit")
        self.assertTrue(self.controller.picture_is_whole())

    def _start_strip(self):
        self.controller.toggle_test_strip(force=True)
        self.assertIsNotNone(self.state.proof)

    def _start_pick_better(self):
        self.controller.toggle_pick_better(force=True)
        self.assertIsNotNone(self.state.proof)

    def test_a_proof_job_holds_the_texture(self):
        for label, start in (("Test strip", self._start_strip), ("Pick Better", self._start_pick_better)):
            with self.subTest(job=label):
                self._land_edit()
                start()
                self.assertFalse(self._repaints_now())

    def test_a_proof_job_sent_behind_an_edit_holds_the_texture_after_the_edit_lands(self):
        for label, start in (("Test strip", self._start_strip), ("Pick Better", self._start_pick_better)):
            with self.subTest(job=label):
                edit = self._send_edit()
                start()
                self._finish(edit)
                self.assertFalse(self._repaints_now())
                # Only an edit sent after the job overwrites it again.
                self._land_edit()
                self.assertTrue(self._repaints_now())

    def test_a_turned_frame_waits_for_its_render(self):
        turns = {
            "rotate": lambda: self.controller.rotate_active_display(1),
            "flip": lambda: self.controller.flip_active_display(True),
            # Back the right way round, but the first flip's render may be in the texture.
            "flip twice": lambda: (self.controller.flip_active_display(True), self.controller.flip_active_display(True)),
        }
        for shown in (self.shown, np.zeros((2, 3, 3), np.float32)):
            self.shown = shown
            for label, turn in turns.items():
                with self.subTest(turn=label, buffer=type(shown).__name__):
                    self._land_edit()
                    self.assertTrue(self._repaints_now())
                    in_flight = self._send_edit()
                    turn()
                    self.assertFalse(self._repaints_now())
                    self._finish(in_flight)
                    self.assertFalse(self._repaints_now(), "a render from before the turn is dropped")
                    self._land_edit()
                    self.assertTrue(self._repaints_now())

    def test_a_host_buffer_is_never_overwritten(self):
        self.state.last_metrics["base_positive"] = np.zeros((2, 2, 3), np.float32)
        self.controller._shown_pool_stamp = None
        self.assertTrue(self._repaints_now())


class TestMainWindowRepaint(unittest.TestCase):
    """The real repaint and image handlers, on a window with a mock canvas."""

    def _window(self, *, on_canvas=True, export_view=False):
        state = AppState()
        state.uploaded_files = [{"path": "/x/a.tif", "hash": "frame"}]
        state.gpu_enabled = True
        state.last_metrics["base_positive"] = np.zeros((40, 60, 3), np.float32)
        if export_view:
            state.peek_frame = {"base_positive": np.zeros((400, 600, 3), np.float32), "export_view": True}
        canvas = MagicMock()
        canvas.display_size.return_value = (60, 40) if on_canvas else None
        controller = MagicMock()
        controller.display_transform_params.return_value = ("Adobe RGB", None, ProofCondition(None, "/paper.icc"))
        controller.sharp_viewer.on_cpu_view.return_value = False
        window = types.SimpleNamespace(
            state=state,
            controller=controller,
            canvas=canvas,
            empty_state=MagicMock(),
            _export_size_shape=None,
            _refresh_image_info=MagicMock(),
            _shown_rotation=lambda *_a: (None, (0.5, 0.5)),
            _sharp_place=lambda *_a: None,
        )
        window._on_image_updated = types.MethodType(MainWindow._on_image_updated, window)
        return window

    def test_the_frame_on_screen_repaints_through_the_new_proof(self):
        window = self._window()
        MainWindow._on_display_transform_changed(window)
        window.canvas.update_buffer.assert_called_once()
        self.assertEqual(window.canvas.update_buffer.call_args.kwargs["proof"], ProofCondition(None, "/paper.icc"))
        window._refresh_image_info.assert_called_once_with()

    def test_a_cleared_canvas_stays_clear(self):
        window = self._window(on_canvas=False)
        MainWindow._on_display_transform_changed(window)
        window.canvas.update_buffer.assert_not_called()

    def test_leaving_export_size_view_keeps_the_zoom(self):
        window = self._window(export_view=True)
        window.state.export_size_view = False
        MainWindow._on_display_transform_changed(window)
        window.canvas.update_buffer.assert_called_once()
        window.canvas.zoom_to_percent.assert_not_called()

    def test_a_new_export_frame_still_opens_at_100_percent(self):
        window = self._window(export_view=True)
        window.state.export_size_view = True
        window._on_image_updated()
        window.canvas.zoom_to_percent.assert_called_once_with(100.0)

    def test_the_window_listens_for_display_changes(self):
        source = inspect.getsource(MainWindow)
        self.assertIn("display_transform_changed.connect(self._on_display_transform_changed)", source)


class TestExportProfileRepaint(unittest.TestCase):
    """The proof follows the export profile until one is picked."""

    def _persist(self, proofs, input_icc_after="/same.icc"):
        state = AppState()
        state.icc_input_path = "/same.icc"
        values = MagicMock()
        values.__getitem__.side_effect = lambda key: input_icc_after if key == "icc_input_path" else None
        controller = MagicMock()
        controller.proof_profiles.side_effect = list(proofs)
        sidebar = types.SimpleNamespace(
            form=MagicMock(values=MagicMock(return_value=values)),
            state=state,
            controller=controller,
            update_config_section=MagicMock(),
            sidecars_enabled_btn=MagicMock(),
        )
        ExportSidebar._persist_all_export_settings(sidebar)
        return controller.repaint_display.called

    def test_a_new_export_profile_repaints_the_proof(self):
        self.assertTrue(self._persist([ProofCondition(None, "/srgb.icc"), ProofCondition(None, "/adobe.icc")]))

    def test_an_unchanged_proof_does_not_repaint(self):
        same = ProofCondition(None, "/srgb.icc")
        self.assertFalse(self._persist([same, same]))

    def test_a_new_input_profile_waits_for_the_render(self):
        before, after = ProofCondition("/old.icc", "/srgb.icc"), ProofCondition("/new.icc", "/srgb.icc")
        self.assertFalse(self._persist([before, after], input_icc_after="/new.icc"))


if __name__ == "__main__":
    unittest.main()
